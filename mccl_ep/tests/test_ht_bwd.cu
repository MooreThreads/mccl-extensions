/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Unit tests for HT backward-flow paths:
 *
 *   HT_CombineWithGrad_* — ncclEpCombine with topk_weights input
 *                          (backward_combine=true). Reduces grad-recv tokens
 *                          and grad-recv topk_weights back to grad-tokens and
 *                          topk_weight_grad at the source.
 *                          Outputs: combined_x, combined_topk_weights.
 *
 *   HT_DispatchScatter_* — ncclEpDispatch with no topk_idx/topk_weights
 *                          (forward_dispatch=false). Pure token scatter to
 *                          per-expert positions; no weight handling.
 *
 * Both are covered for RM (FLAT, rank-major) and EM (expert-major) layouts.
 *
 *   ImportedHandleSupportsBackwardExpertMajor — forward update+dispatch, snapshot
 *                          handle_mem post-forward, mutate the original buffer,
 *                          ncclEpImportHandle from the snapshot, then BWD dispatch +
 *                          BWD combine on the imported handle must reproduce the
 *                          forward routing and topk-weight grads for both layouts.
 */

#include "test_common.h"

int main(int argc, char** argv) {
    EpTestContext ctx;
    ctx.init(&argc, &argv, /*max_tokens=*/4, /*hidden=*/16, /*topk=*/1);

    TestTensor topk = make_topk_idx(ctx, ctx.max_tokens);
    mcclEpHandle_t h = nullptr;
    TEST_MCCL(mcclEpCreateHandle(&h, ctx.group, MCCL_EP_LAYOUT_FLAT,
                                 topk.desc, nullptr, nullptr, ctx.stream));
    TEST_MUSA(musaStreamSynchronize(ctx.stream));

    run_ht_roundtrip(ctx, h, topk, ctx.max_tokens, /*backward_combine=*/true);

    TEST_MCCL(mcclEpHandleDestroy(h));
    destroy_tensor(&topk);
    if (ctx.rank == 0) printf("test_ht_bwd PASSED\n");
    ctx.finalize();
    return 0;
}
