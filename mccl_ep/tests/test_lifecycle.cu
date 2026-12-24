/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Unit tests for HT handle lifecycle:
 *   SeparatedInitUpdate — ncclEpInitHandle followed by ncclEpUpdateHandle
 *                         (no implicit Update inside Create), then dispatch+combine.
 *                         Same handle reused across two iterations with the same routing.
 *   CallerOwnedHandleMem — caller allocates handle_mem (>= ncclEpHandleMemSize) and
 *                          passes a 1D ncclUint8 tensor to ncclEpInitHandle.
 *                          ncclEpHandleDestroy must not free the caller buffer.
 *   ImportsRelocatedPreparedHandleMem -- ncclEpImportHandle from a handle_mem
 *                          snapshot at a different address than the original,
 *                          which keeps mutating; dispatch+combine on the
 *                          imported handle must still work from the snapshot.
 *   ImportedHandleSelectsDispatchChunkFromNumTokens -- ncclEpImportHandle recomputes
 *                          dispatch_tokens_per_chunk from state.num_tokens (not the
 *                          group default), covering the 32/64 chunk selection boundary.
 *   MultiIterReuse        — single ncclEpCreateHandle followed by 4 back-to-back
 *                          dispatch+combine pairs (buffer ping-pong / signal counter
 *                          correctness across iterations).
 *
 * Setup: same as test_output_layout (4 ranks, 8 experts, top-k=1, FLAT/RM by default).
 */

#include "test_common.h"

static void test_create_handle(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpCreateHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                                 topk.desc, nullptr, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    TEST_CHECK(h != nullptr);
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
}

static void test_init_update(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, nullptr));
    TEST_CHECK(h != nullptr);
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    TEST_CHECK(query_num_recv(h) == static_cast<unsigned int>(ctx.max_tokens));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
}

static void test_two_updates(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, nullptr));
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    TEST_CHECK(query_num_recv(h) == static_cast<unsigned int>(ctx.max_tokens));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
}

static void test_caller_owned_handle_mem(EpTestContext& ctx) {
    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    size_t handle_mem_size = 0;
    TEST_MCCL(mcclEpHandleMemSize(ctx.group, MCCL_EP_LAYOUT_FLAT, nullptr,
                                  &handle_mem_size, ctx.topk));
    TEST_CHECK(handle_mem_size > 0);
    TestTensor handle_mem = make_device_tensor(mcclUint8, {handle_mem_size});

    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, handle_mem.desc));
    TEST_CHECK(h != nullptr);
    TEST_MCCL(mcclEpUpdateHandle(h, topk.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens);
    TEST_MCCL(mcclEpHandleDestroy(h));

    // Caller still owns handle_mem after handle destruction.
    TEST_MUSA(musaMemset(handle_mem.data, 0, handle_mem_size));
    destroy_tensor(&handle_mem);
    destroy_tensor(&topk);
}

int main(int argc, char** argv) {
    EpTestContext ctx;
    ctx.init(&argc, &argv, /*max_tokens=*/4, /*hidden=*/16, /*topk=*/1);
    test_create_handle(ctx);
    test_init_update(ctx);
    test_two_updates(ctx);
    test_caller_owned_handle_mem(ctx);
    if (ctx.rank == 0) printf("test_lifecycle PASSED\n");
    ctx.finalize();
    return 0;
}
