# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""8-rank smoke test for the SGLang MCCL EP adapter."""

import os
from collections import namedtuple

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401

from mccl_ep.sglang_dispatcher import MCCLEPDispatcher


TopK = namedtuple("TopK", ["topk_ids", "topk_weights"])
Combine = namedtuple("Combine", ["hidden_states", "topk_ids", "topk_weights"])


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")
    group = dist.group.WORLD

    batch, hidden, topk, experts = 16, 7168, 8, 256
    x = torch.randn((batch, hidden), device="musa", dtype=torch.bfloat16)
    ids = (torch.arange(batch * topk, device="musa", dtype=torch.int64) % experts).view(batch, topk)
    weights = torch.full((batch, topk), 1.0 / topk, device="musa", dtype=torch.float32)

    dispatcher = MCCLEPDispatcher(
        group=group,
        router_topk=topk,
        num_experts=experts,
        num_local_experts=experts // dist.get_world_size(),
        hidden_size=hidden,
        params_dtype=torch.bfloat16,
    )
    output = dispatcher.dispatch(x, TopK(ids, weights))
    assert output.hidden_states.shape[1] == hidden
    assert output.topk_ids.shape[1] == topk
    assert len(output.num_recv_tokens_per_expert) == experts // dist.get_world_size()
    assert sum(output.num_recv_tokens_per_expert) <= output.hidden_states.shape[0]

    combined = dispatcher.combine(
        Combine(output.hidden_states, output.topk_ids, output.topk_weights)
    )
    assert combined.shape == x.shape
    dist.barrier()
    if dist.get_rank() == 0:
        print("MCCL EP SGLang adapter smoke passed", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
