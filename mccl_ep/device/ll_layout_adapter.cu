// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ll_layout_adapter.cuh"

namespace mccl_ep { namespace ll_layout {
// Token order in each source slice is stable. Missing/padded source tokens have
// no routes, hence no slot. The inverse map is retained for Combine.
__global__ void map_rows(Shape s, const int64_t* routes, const float* weights,
                         int* indices, float* out_weights, int* counters, int* map) {
    const int source = blockIdx.x;
    if (threadIdx.x != 0) return;
    int count = 0;
    for (int token = 0; token < s.tokens; ++token) {
        const size_t in = (size_t(source) * s.tokens + token) * s.topk;
        bool present = false;
        for (int k = 0; k < s.topk; ++k)
            present |= routes[in + k] >= int64_t(s.rank) * s.experts &&
                       routes[in + k] < int64_t(s.rank + 1) * s.experts;
        map[source * s.tokens + token] = present ? count : -1;
        if (!present) continue;
        const size_t out = (size_t(source) * s.tokens + count++) * s.topk;
        for (int k = 0; k < s.topk; ++k) {
            const int64_t e = routes[in + k];
            if (indices) indices[out + k] = e >= int64_t(s.rank) * s.experts &&
                e < int64_t(s.rank + 1) * s.experts ? int(e % s.experts) : -1;
            if (out_weights) out_weights[out + k] = weights[in + k];
        }
    }
    if (counters) counters[source] = count;
}

__global__ void pack_tokens(Shape s, const int64_t* routes, const int* sources,
                            const int64_t* ranges, const void* expert_tokens,
                            const float* expert_scales, void* rank_tokens,
                            float* rank_scales, const int* map) {
    const int source = blockIdx.x, token = blockIdx.y;
    const int slot = map[source * s.tokens + token];
    if (slot < 0) return;
    __shared__ int expert, expert_row;
    const int capacity = s.ranks * s.tokens;
    if (threadIdx.x == 0) {
        expert = -1; expert_row = -1;
        const size_t route = (size_t(source) * s.tokens + token) * s.topk;
        for (int k = 0; k < s.topk; ++k) {
            const int64_t e = routes[route + k];
            if (e >= int64_t(s.rank) * s.experts && e < int64_t(s.rank + 1) * s.experts) {
                expert = int(e % s.experts); break;
            }
        }
        if (expert >= 0) {
            // LL packs count in the low 32 bits and offset in the high 32 bits.
            const uint64_t range = ranges[expert * s.ranks + source];
            const int count = int(uint32_t(range)), offset = int(range >> 32);
            for (int i = offset; i < offset + count; ++i)
                if (sources[expert * capacity + i] == token) { expert_row = i; break; }
        }
    }
    __syncthreads();
    if (expert_row < 0) return;
    const size_t src = size_t(expert) * capacity + expert_row;
    const size_t dst = size_t(source) * s.tokens + slot;
    const int bytes = s.hidden * (expert_scales ? 1 : 2);
    for (int i = threadIdx.x; i < bytes; i += blockDim.x)
        static_cast<unsigned char*>(rank_tokens)[dst * bytes + i] =
            static_cast<const unsigned char*>(expert_tokens)[src * bytes + i];
    if (expert_scales) {
        const int scales = s.hidden / 128;
        for (int i = threadIdx.x; i < scales; i += blockDim.x)
            // Native LL scale columns are transposed within each expert.
            rank_scales[dst * scales + i] = expert_scales[
                size_t(expert) * capacity * scales + size_t(i) * capacity + expert_row];
    }
}

__global__ void expand_tokens(Shape s, const int* sources, const int64_t* ranges,
                              const int* map, const void* rank_tokens, void* expert_tokens) {
    const int expert = blockIdx.x, source = blockIdx.y, item = blockIdx.z;
    const uint64_t range = ranges[expert * s.ranks + source];
    if (item >= int(uint32_t(range))) return;
    const int row = int(range >> 32) + item, capacity = s.ranks * s.tokens;
    const int token = sources[expert * capacity + row];
    const int slot = map[source * s.tokens + token];
    if (slot < 0) return;
    const size_t src = (size_t(source) * s.tokens + slot) * s.hidden;
    const size_t dst = (size_t(expert) * capacity + row) * s.hidden;
    for (int i = threadIdx.x; i < s.hidden; i += blockDim.x)
        static_cast<uint16_t*>(expert_tokens)[dst + i] = static_cast<const uint16_t*>(rank_tokens)[src + i];
}

__global__ void make_unit_weights(Shape s, const int64_t* routes, float* weights, int tokens) {
    const int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= tokens) return;
    for (int k = 0; k < s.topk; ++k) {
        const int64_t e = routes[token * s.topk + k];
        bool first = e >= 0;
        for (int j = 0; j < k && first; ++j)
            if (routes[token * s.topk + j] >= 0 && routes[token * s.topk + j] / s.experts == e / s.experts)
                first = false;
        // Rank-major inputs already contain the expert/weight reduction. Count
        // each destination rank once, even when several experts are on it.
        weights[token * s.topk + k] = first ? 1.0f : 0.0f;
    }
}

musaError_t pack(const Shape& s, const int64_t* routes, const float* weights,
                 const int* sources, const int64_t* ranges, const void* expert_tokens,
                 const float* expert_scales, void* rank_tokens, float* rank_scales,
                 int* indices, float* rank_weights, int* counters, int* map, musaStream_t stream) {
    map_rows<<<s.ranks, 1, 0, stream>>>(s, routes, weights, indices, rank_weights, counters, map);
    pack_tokens<<<dim3(s.ranks, s.tokens), 256, 0, stream>>>(s, routes, sources, ranges,
        expert_tokens, expert_scales, rank_tokens, rank_scales, map);
    return musaGetLastError();
}
musaError_t expand(const Shape& s, const int* sources, const int64_t* ranges,
                   const int* map, const void* rank_tokens, void* expert_tokens, musaStream_t stream) {
    expand_tokens<<<dim3(s.experts, s.ranks, s.tokens), 256, 0, stream>>>(
        s, sources, ranges, map, rank_tokens, expert_tokens);
    return musaGetLastError();
}
__global__ void reset_mask_kernel(int* mask, int* requested, int ranks) {
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank < ranks) mask[rank] = requested[rank] = 1;
}
__global__ void check_mask_errors_kernel(const int* mask, const int* requested, int* error, int ranks) {
    const int rank = blockIdx.x * blockDim.x + threadIdx.x;
    if (rank < ranks && requested[rank] != 0 && mask[rank] == 0) {
        atomicExch(error, 1);
        __threadfence_system();
    }
}
musaError_t reset_mask(int* mask, int* requested, int ranks, musaStream_t stream) {
    reset_mask_kernel<<<(ranks + 255) / 256, 256, 0, stream>>>(mask, requested, ranks);
    return musaGetLastError();
}
musaError_t check_mask_errors(const int* mask, const int* requested, int* error, int ranks, musaStream_t stream) {
    check_mask_errors_kernel<<<(ranks + 255) / 256, 256, 0, stream>>>(mask, requested, error, ranks);
    return musaGetLastError();
}
musaError_t unit_weights(const Shape& s, const int64_t* routes, float* weights, int tokens, musaStream_t stream) {
    if (tokens) make_unit_weights<<<(tokens + 255) / 256, 256, 0, stream>>>(s, routes, weights, tokens);
    return musaGetLastError();
}
} }
