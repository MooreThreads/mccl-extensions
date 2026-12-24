// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <musa_runtime.h>

namespace mccl_ep { namespace ll_layout {
// Adapt the native expert transport to the public rank-major representation.
struct Shape { int ranks, tokens, hidden, topk, experts, rank; };
musaError_t pack(const Shape&, const int64_t* routes, const float* weights,
                 const int* sources, const int64_t* ranges,
                 const void* expert_tokens, const float* expert_scales,
                 void* rank_tokens, float* rank_scales, int* indices,
                 float* rank_weights, int* counters, int* row_map, musaStream_t);
musaError_t expand(const Shape&, const int* sources, const int64_t* ranges,
                   const int* row_map, const void* rank_tokens,
                   void* expert_tokens, musaStream_t);
musaError_t reset_mask(int* mask, int* requested, int ranks, musaStream_t);
musaError_t check_mask_errors(const int* mask, const int* requested, int* error, int ranks, musaStream_t);
musaError_t unit_weights(const Shape&, const int64_t* local_routes,
                         float* weights, int num_tokens, musaStream_t);
} }
