/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Regression test for the HT global_routing_map stale-tail bug.
 *
 *   Introduced by commit a22f699b7 ("HT handle memory optimization") which moved
 *   global_routing_map to a group-scoped allocation and removed the per-iteration
 *   cudaMemsetAsync in ncclEpUpdateHandle. The convert_topk_to_routing_map kernel
 *   only writes rows 0..num_tokens-1 of the local routing map, but the subsequent
 *   ncclAllGather (in ncclEpUpdateHandle) ships the full max_dispatch_tokens_per_rank
 *   rows per rank to peers. Tail rows num_tokens..max_dispatch_tokens_per_rank-1
 *   retain stale bits from the previous iteration. Peers interpret those stale bits
 *   as live routing and the HT dispatch kernel follows them to out-of-range token
 *   slots, producing CUDA_ERROR_ILLEGAL_ADDRESS on the second iteration's dispatch.
 *
 *   Fixed by commit 12b2607b4 — a single cudaMemsetAsync on the local routing
 *   send pointer in ncclEpUpdateHandle before the convert kernel, clearing the
 *   tail rows so AllGather doesn't ship stale data.
 *
 * Test recipe:
 *   1. ncclEpInitHandle (HT FLAT, kTopK=1, kNumExperts=8, max_tokens=kNumTokens=4).
 *   2. Iteration 1: ncclEpUpdateHandle with num_tokens=kNumTokens=4 and a topk_idx
 *      that touches every expert across ranks. Run forward dispatch + combine once
 *      so the rest of the handle state is consistent; this also forces the routing
 *      map for rows 0..3 to be fully populated on every rank's local send-region.
 *   3. Iteration 2: ncclEpUpdateHandle with num_tokens=1 and a topk_idx that routes
 *      the single token only to expert 0. The convert kernel writes row 0 only;
 *      rows 1..3 retain iter-1 routing. AllGather ships those stale rows to peers.
 *   4. ncclEpDispatch on iter-2 inputs. Without the fix, the HT dispatch kernel
 *      follows the stale tail bits and writes/reads past the recv-buffer end —
 *      cudaStreamSynchronize returns a non-success CUDA error (typically
 *      cudaErrorIllegalAddress / cudaErrorMisalignedAddress). With the fix, the
 *      tail rows are zeroed, dispatch completes cleanly, and the synchronize
 *      returns cudaSuccess.
 *
 * The test asserts that the second-iteration dispatch + sync succeed. Running this
 * test on origin/master is expected to fail (illegal address). Running it with the
 * one-liner fix applied is expected to pass.
 */

#include "test_common.h"

int main(int argc, char** argv) {
    EpTestContext ctx;
    ctx.init(&argc, &argv, /*max_tokens=*/4, /*hidden=*/16, /*topk=*/1);

    TestTensor topk_full = make_topk_idx(ctx, 4);
    TestTensor topk_one = make_topk_idx(ctx, 1);

    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpInitHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                               nullptr, ctx.topk, nullptr));
    TEST_CHECK(h != nullptr);

    TEST_MCCL(mcclEpUpdateHandle(h, topk_full.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    unsigned int first_recv = query_num_recv(h);
    TEST_CHECK(first_recv > 1u);
    run_ht_roundtrip(ctx, h, topk_full, 4);

    TEST_MCCL(mcclEpUpdateHandle(h, topk_one.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    unsigned int num_recv = query_num_recv(h);
    if (num_recv == 0u || num_recv >= first_recv) {
        fprintf(stderr, "Rank %d stale routing check failed: first recv=%u second recv=%u\n",
                ctx.rank, first_recv, num_recv);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    run_ht_roundtrip(ctx, h, topk_one, 1);

    TEST_MCCL(mcclEpUpdateHandle(h, topk_full.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    run_ht_roundtrip(ctx, h, topk_full, 4, false, true);
    TEST_MCCL(mcclEpUpdateHandle(h, topk_one.desc, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));
    run_ht_roundtrip(ctx, h, topk_one, 1, false, true);
    run_ht_roundtrip(ctx, h, topk_one, 1);

    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk_one);
    destroy_tensor(&topk_full);

    if (ctx.rank == 0) printf("test_ht_stale_routing_map PASSED\n");
    ctx.finalize();
    return 0;
}
