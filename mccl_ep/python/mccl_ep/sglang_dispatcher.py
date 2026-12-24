# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang dispatcher adapter for the MUSA MCCL EP implementation.

This is intentionally a small HT/Flat adapter.  It keeps the MCCL EP handle
alive from dispatch through combine and exposes the same normal dispatch
contract as SGLang's DeepEP dispatcher.  CUDA-graph capture, overlap and LL
mode are deliberately left out of this first integration step.
"""

from __future__ import annotations

import ctypes
import os
from typing import Any, Optional

import torch

from .mccl_wrapper import (
    MCCL_EP_AUTO,
    MCCL_EP_MAGIC,
    MCCL_EP_TENSOR_MAGIC,
    MCCL_EP_API_VERSION,
    MCCLLibrary,
    mcclDataTypeEnum,
    mcclEpAlgorithm_t,
    mcclEpDispatchConfig_t,
    mcclEpDispatchInput_t,
    mcclEpDispatchOutput_t,
    mcclEpGroupConfig_t,
    mcclEpHandleConfig_t,
    mcclEpLayoutInfo_t,
    mcclEpLayout_t,
    mcclEpTensorFlags_t,
    mcclEpTensorTag_t,
    mcclEpTensor_t,
    mcclEpCombineConfig_t,
    mcclEpCombineInput_t,
    mcclEpCombineOutput_t,
    get_mccl_comm_from_group,
)


def _load_musa_runtime():
    rt = ctypes.CDLL("libmusart.so.5")
    rt.musaHostAlloc.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint
    ]
    rt.musaHostAlloc.restype = ctypes.c_int
    rt.musaFreeHost.argtypes = [ctypes.c_void_p]
    rt.musaFreeHost.restype = ctypes.c_int
    rt.musaStreamSynchronize.argtypes = [ctypes.c_void_p]
    rt.musaStreamSynchronize.restype = ctypes.c_int
    return rt


_MUSA_RT = None


def _musa_rt():
    global _MUSA_RT
    if _MUSA_RT is None:
        _MUSA_RT = _load_musa_runtime()
    return _MUSA_RT


def _stream_handle() -> ctypes.c_void_p:
    stream = torch.musa.current_stream()
    return ctypes.c_void_p(int(stream.musa_stream))


def _check_bf16(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype != torch.bfloat16:
        raise NotImplementedError(
            f"MCCL EP HT adapter currently supports BF16 {name}, got {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _tensor_desc(
    tensor: torch.Tensor,
    datatype: int,
    tag: int,
    *,
    flags: int = mcclEpTensorFlags_t.MCCL_EP_TENSOR_FLAG_NONE,
    data: Optional[int] = None,
    shape: Optional[tuple[int, ...]] = None,
) -> tuple[mcclEpTensor_t, Any]:
    """Build a descriptor and retain its sizes allocation with it."""
    shape = tuple(int(x) for x in (shape or tuple(tensor.shape)))
    sizes = (ctypes.c_size_t * len(shape))(*shape)
    desc = mcclEpTensor_t()
    desc.size = ctypes.sizeof(mcclEpTensor_t)
    desc.magic = MCCL_EP_TENSOR_MAGIC
    desc.ndim = len(shape)
    desc.datatype = datatype
    desc.data = ctypes.c_void_p(int(data if data is not None else tensor.data_ptr()))
    desc.win_hdl = None
    desc.win_offset = 0
    desc.sizes = ctypes.cast(sizes, ctypes.POINTER(ctypes.c_size_t))
    desc.flags = flags
    # The C API does not carry the tag in mcclEpTensor_t.  The tag is used by
    # the compatibility wrapper/owned tensor path; descriptor roles are
    # selected by the containing dispatch structure here.
    _ = tag
    return desc, sizes


def _layout_info() -> mcclEpLayoutInfo_t:
    info = mcclEpLayoutInfo_t()
    info.size = ctypes.sizeof(mcclEpLayoutInfo_t)
    info.magic = MCCL_EP_MAGIC
    return info


class MCCLEPDispatcher:
    """SGLang normal/HT dispatcher backed by MUSA MCCL EP."""

    def __init__(
        self,
        group,
        router_topk: int,
        permute_fusion: bool = False,
        num_experts: int = None,
        num_local_experts: int = None,
        hidden_size: int = None,
        params_dtype: torch.dtype = None,
        deepep_mode=None,
        async_finish: bool = False,
        return_recv_hook: bool = False,
    ):
        del permute_fusion, params_dtype, deepep_mode, return_recv_hook
        if async_finish:
            raise NotImplementedError("MCCL EP adapter does not support overlap yet")
        if num_experts is None or num_local_experts is None or hidden_size is None:
            raise ValueError("MCCL EP requires num_experts/local_experts/hidden_size")

        self.group = group
        self.router_topk = int(router_topk)
        self.num_experts = int(num_experts)
        self.num_local_experts = int(num_local_experts)
        self.hidden_size = int(hidden_size)
        self.max_dispatch_tokens_per_rank = int(
            os.getenv("MCCL_EP_MAX_DISPATCH_TOKENS_PER_RANK", "256")
        )
        self.block_m = int(os.getenv("MCCL_EP_BLOCK_M", "256"))
        self.quantize_output_fp8 = os.getenv("MCCL_EP_QUANTIZE_OUTPUT_FP8", "0") == "1"
        if self.max_dispatch_tokens_per_rank <= 0:
            raise ValueError("MCCL_EP_MAX_DISPATCH_TOKENS_PER_RANK must be positive")
        self.rank = torch.distributed.get_rank(group)
        self.world_size = torch.distributed.get_world_size(group)
        if self.num_experts % self.world_size != 0:
            raise ValueError("num_experts must divide MCCL EP world size")
        if self.num_local_experts != self.num_experts // self.world_size:
            raise ValueError("num_local_experts does not match num_experts/world_size")

        self.mccl = MCCLLibrary()
        self.comm = get_mccl_comm_from_group(group, self.mccl)
        self.ep_group = self._create_group()
        self.handle = None
        self._host_counter_ptr = None
        self._handle_refs = None
        self._last_dispatch_tokens = None
        self.quant_config = {}

    def _create_group(self):
        config = mcclEpGroupConfig_t()
        config.size = ctypes.sizeof(mcclEpGroupConfig_t)
        config.magic = MCCL_EP_MAGIC
        config.version = MCCL_EP_API_VERSION
        config.algorithm = mcclEpAlgorithm_t.MCCL_EP_ALGO_HIGH_THROUGHPUT
        config.num_experts = self.num_experts
        config.num_experts_per_rank = self.num_local_experts
        config.num_ranks_per_node = self.world_size
        config.num_nodes = 1
        # The current MUSA port requires a positive HT max_dispatch value;
        # AUTO/dynamic HT allocation is not supported by mcclEpCreateGroup.
        config.max_dispatch_tokens_per_rank = self.max_dispatch_tokens_per_rank
        config.max_recv_tokens_per_rank = MCCL_EP_AUTO
        config.max_token_bytes = self.hidden_size * 2
        config.rdma_buffer_size = MCCL_EP_AUTO
        config.num_qp_per_rank = MCCL_EP_AUTO
        config.num_channels = MCCL_EP_AUTO
        config.max_num_sms = MCCL_EP_AUTO
        return self.mccl.mcclEpCreateGroup(self.comm, config)

    def _new_host_counter(self):
        ptr = ctypes.c_void_p()
        rc = _musa_rt().musaHostAlloc(
            ctypes.byref(ptr), self.num_local_experts * 4, 0
        )
        if rc != 0:
            raise RuntimeError(f"musaHostAlloc failed: {rc}")
        ctypes.memset(ptr, 0, self.num_local_experts * 4)
        return ptr

    def _destroy_handle(self):
        if self.handle is not None:
            self.mccl.mcclEpHandleDestroy(self.handle)
            self.handle = None
        if self._host_counter_ptr is not None:
            _musa_rt().musaFreeHost(self._host_counter_ptr)
            self._host_counter_ptr = None
        self._handle_refs = None

    def _make_handle(self, topk_idx: torch.Tensor, stream):
        self._destroy_handle()
        self._host_counter_ptr = self._new_host_counter()

        topk_desc, topk_sizes = _tensor_desc(
            topk_idx,
            mcclDataTypeEnum.mcclInt64,
            mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_IDX,
        )
        counter_desc = mcclEpTensor_t()
        counter_sizes = (ctypes.c_size_t * 1)(self.num_local_experts)
        counter_desc.size = ctypes.sizeof(mcclEpTensor_t)
        counter_desc.magic = MCCL_EP_TENSOR_MAGIC
        counter_desc.ndim = 1
        counter_desc.datatype = mcclDataTypeEnum.mcclInt32
        counter_desc.data = self._host_counter_ptr
        counter_desc.win_hdl = None
        counter_desc.win_offset = 0
        counter_desc.sizes = ctypes.cast(counter_sizes, ctypes.POINTER(ctypes.c_size_t))
        counter_desc.flags = mcclEpTensorFlags_t.MCCL_EP_TENSOR_FLAG_HOST

        info = _layout_info()
        info.expert_counters = ctypes.pointer(counter_desc)
        handle_config = mcclEpHandleConfig_t()
        handle_config.size = ctypes.sizeof(mcclEpHandleConfig_t)
        handle_config.magic = MCCL_EP_MAGIC
        handle_config.dispatch_output_per_expert_alignment = 1
        handle_config.use_fp8 = 0
        handle_config.pass_direction = 0

        handle = self.mccl.mcclEpCreateHandle(
            self.ep_group,
            mcclEpLayout_t.MCCL_EP_LAYOUT_FLAT,
            topk_desc,
            info,
            handle_config,
            stream,
        )
        _musa_rt().musaStreamSynchronize(stream)
        self.handle = handle
        self._handle_refs = (topk_desc, topk_sizes, counter_desc, counter_sizes, info, handle_config)

    def dispatch(self, hidden_states: torch.Tensor, topk_output):
        _check_bf16(hidden_states, "hidden_states")
        topk_idx = topk_output.topk_ids.to(torch.int64).contiguous()
        topk_weights = topk_output.topk_weights.float().contiguous()
        if topk_idx.ndim != 2 or topk_idx.shape[1] != self.router_topk:
            raise ValueError("unexpected topk_idx shape")
        if hidden_states.shape[0] > self.max_dispatch_tokens_per_rank:
            raise ValueError(
                "MCCL EP batch exceeds MCCL_EP_MAX_DISPATCH_TOKENS_PER_RANK: "
                f"{hidden_states.shape[0]} > {self.max_dispatch_tokens_per_rank}"
            )

        stream = _stream_handle()
        self._last_dispatch_tokens = int(hidden_states.shape[0])
        self._make_handle(topk_idx, stream)
        # The MUSA HT implementation reserves max_dispatch tokens per local
        # expert, so the Flat tensor capacity is local_experts * max_dispatch.
        max_recv_tokens = self.num_local_experts * self.max_dispatch_tokens_per_rank
        if max_recv_tokens == 0:
            return self._empty_dispatch(hidden_states, topk_idx, topk_weights)

        recv_tokens = torch.empty(
            (max_recv_tokens, self.hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        recv_topk_idx = torch.empty(
            (max_recv_tokens, self.router_topk), dtype=torch.int64, device=hidden_states.device
        )
        recv_topk_weights = torch.empty(
            (max_recv_tokens, self.router_topk), dtype=torch.float32, device=hidden_states.device
        )

        input_tokens, in_tokens_sizes = _tensor_desc(
            hidden_states, mcclDataTypeEnum.mcclBfloat16, mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS
        )
        input_weights, in_weights_sizes = _tensor_desc(
            topk_weights, mcclDataTypeEnum.mcclFloat32, mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS
        )
        output_tokens, out_tokens_sizes = _tensor_desc(
            recv_tokens, mcclDataTypeEnum.mcclBfloat16, mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS
        )
        output_weights, out_weights_sizes = _tensor_desc(
            recv_topk_weights, mcclDataTypeEnum.mcclFloat32, mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS
        )
        output_idx, out_idx_sizes = _tensor_desc(
            recv_topk_idx, mcclDataTypeEnum.mcclInt64, mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOPK_IDX
        )

        dispatch_input = mcclEpDispatchInput_t()
        dispatch_input.size = ctypes.sizeof(mcclEpDispatchInput_t)
        dispatch_input.magic = MCCL_EP_MAGIC
        dispatch_input.tokens = ctypes.pointer(input_tokens)
        dispatch_input.topk_weights = ctypes.pointer(input_weights)
        dispatch_output = mcclEpDispatchOutput_t()
        dispatch_output.size = ctypes.sizeof(mcclEpDispatchOutput_t)
        dispatch_output.magic = MCCL_EP_MAGIC
        dispatch_output.tokens = ctypes.pointer(output_tokens)
        dispatch_output.topk_weights = ctypes.pointer(output_weights)
        dispatch_output.topk_idx = ctypes.pointer(output_idx)
        dispatch_config = mcclEpDispatchConfig_t()
        dispatch_config.size = ctypes.sizeof(mcclEpDispatchConfig_t)
        dispatch_config.magic = MCCL_EP_MAGIC
        dispatch_config.send_only = 0
        dispatch_config.round_scales = 0
        dispatch_config.pass_direction = 0

        self.mccl.mcclEpDispatch(
            self.handle, dispatch_input, dispatch_output, None, dispatch_config, stream
        )
        self.mccl.mcclEpComplete(self.handle, None, stream)
        _musa_rt().musaStreamSynchronize(stream)
        counter = (ctypes.c_int32 * self.num_local_experts).from_address(
            int(self._host_counter_ptr.value)
        )
        counts = [int(counter[i]) for i in range(self.num_local_experts)]
        # DeepGEMM's normal scatter path consumes expert-major blocks.  The
        # SGLang runner requires each non-empty expert segment to be padded to
        # block_m, while MCCL EP's counter reports the unpadded assignment.
        counts = [
            ((count + self.block_m - 1) // self.block_m) * self.block_m if count else 0
            for count in counts
        ]
        num_recv_tokens = sum(counts)
        self._handle_refs = self._handle_refs + (
            input_tokens, in_tokens_sizes, input_weights, in_weights_sizes,
            output_tokens, out_tokens_sizes, output_weights, out_weights_sizes,
            output_idx, out_idx_sizes, dispatch_input, dispatch_output, dispatch_config,
        )
        dispatch_scale = None
        if self.quantize_output_fp8:
            from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

            recv_tokens, dispatch_scale = per_token_group_quant_fp8(
                recv_tokens, 128, dtype=torch.float8_e4m3fn
            )
        return self._make_dispatch_output(
            recv_tokens, recv_topk_idx, recv_topk_weights, counts, dispatch_scale
        )

    def _empty_dispatch(self, hidden_states, topk_idx, topk_weights):
        return self._make_dispatch_output(
            hidden_states.new_empty((0, self.hidden_size)),
            topk_idx.new_empty((0, self.router_topk)),
            topk_weights.new_empty((0, self.router_topk)),
            [0] * self.num_local_experts,
            None,
        )

    @staticmethod
    def _make_dispatch_output(tokens, topk_idx, topk_weights, counts, scale=None):
        from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPNormalDispatchOutput

        return DeepEPNormalDispatchOutput(tokens, scale, topk_idx, topk_weights, counts)

    def combine(self, combine_input):
        if self.handle is None:
            raise RuntimeError("MCCL EP combine called without a matching dispatch")
        hidden_states, topk_ids, topk_weights = combine_input
        _check_bf16(hidden_states, "combine hidden_states")
        stream = _stream_handle()
        output = torch.empty(
            (self._last_dispatch_tokens, self.hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        in_tokens, in_tokens_sizes = _tensor_desc(
            hidden_states, mcclDataTypeEnum.mcclBfloat16, mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS
        )
        # HT forward combine uses the routing stored in the handle; topk
        # weights are only supplied for backward combine.
        in_weights = None
        in_weights_sizes = None
        out_tokens, out_tokens_sizes = _tensor_desc(
            output, mcclDataTypeEnum.mcclBfloat16, mcclEpTensorTag_t.MCCL_EP_TENSOR_TAG_TOKENS
        )
        combine_input_desc = mcclEpCombineInput_t()
        combine_input_desc.size = ctypes.sizeof(mcclEpCombineInput_t)
        combine_input_desc.magic = MCCL_EP_MAGIC
        combine_input_desc.tokens = ctypes.pointer(in_tokens)
        combine_input_desc.topk_weights = None
        combine_output_desc = mcclEpCombineOutput_t()
        combine_output_desc.size = ctypes.sizeof(mcclEpCombineOutput_t)
        combine_output_desc.magic = MCCL_EP_MAGIC
        combine_output_desc.tokens = ctypes.pointer(out_tokens)
        combine_output_desc.topk_weights = None
        combine_config = mcclEpCombineConfig_t()
        combine_config.size = ctypes.sizeof(mcclEpCombineConfig_t)
        combine_config.magic = MCCL_EP_MAGIC
        combine_config.send_only = 0
        combine_config.pass_direction = 0
        self.mccl.mcclEpCombine(
            self.handle, combine_input_desc, combine_output_desc, combine_config, stream
        )
        self.mccl.mcclEpComplete(self.handle, None, stream)
        _musa_rt().musaStreamSynchronize(stream)
        self._handle_refs = self._handle_refs + (
            in_tokens, in_tokens_sizes,
            out_tokens, out_tokens_sizes, combine_input_desc, combine_output_desc,
            combine_config,
        )
        self._destroy_handle()
        return output

    def set_quant_config(self, quant_config: dict):
        self.quant_config = quant_config or {}
        if self.quant_config.get("use_per_token_fp8_comm"):
            raise NotImplementedError("MCCL EP adapter does not support FP8 communication yet")

    def set_overlap_args(self, *args, **kwargs):
        raise NotImplementedError("MCCL EP adapter does not support overlap yet")

    def clear_overlap_args(self):
        return None

    def __del__(self):
        try:
            self._destroy_handle()
            if getattr(self, "ep_group", None) is not None:
                self.mccl.mcclEpGroupDestroy(self.ep_group)
                self.ep_group = None
        except Exception:
            pass
