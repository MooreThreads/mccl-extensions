// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ll_layout_adapter.cuh"
#include <musa_runtime.h>
#include <chrono>
#include <cstdio>
#include <thread>

#define CHECK(call) do { auto rc = (call); if (rc != musaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, musaGetErrorString(rc)); return 1; \
} } while (0)

int main() {
    constexpr int ranks = 8;
    int *mask = nullptr, *requested = nullptr, *error_host = nullptr, *error_device = nullptr;
    musaStream_t stream = nullptr;
    CHECK(musaSetDevice(0));
    CHECK(musaStreamCreate(&stream));
    CHECK(musaMalloc(reinterpret_cast<void**>(&mask), ranks * sizeof(int)));
    CHECK(musaMalloc(reinterpret_cast<void**>(&requested), ranks * sizeof(int)));
    CHECK(musaHostAlloc(reinterpret_cast<void**>(&error_host), sizeof(int), musaHostAllocMapped));
    CHECK(musaHostGetDevicePointer(reinterpret_cast<void**>(&error_device), error_host, 0));
    __atomic_store_n(error_host, 0, __ATOMIC_RELEASE);
    CHECK(mccl_ep::ll_layout::reset_mask(mask, requested, ranks, stream));
    int observed[ranks] = {};
    CHECK(musaMemcpyAsync(observed, mask, sizeof(observed), musaMemcpyDeviceToHost, stream));
    CHECK(musaStreamSynchronize(stream));
    for (int value : observed) if (value != 1) return 2;

    // A peer that was requested active but became masked must publish an error
    // to the host without a stream/device synchronization in the polling path.
    CHECK(musaMemsetAsync(mask + 3, 0, sizeof(int), stream));
    CHECK(mccl_ep::ll_layout::check_mask_errors(mask, requested, error_device, ranks, stream));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (__atomic_load_n(error_host, __ATOMIC_ACQUIRE) == 0 &&
           std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool asynchronous_error_visible = __atomic_load_n(error_host, __ATOMIC_ACQUIRE) == 1;
    CHECK(musaStreamSynchronize(stream));
    if (!asynchronous_error_visible) {
        std::fprintf(stderr, "mapped async error was not visible before synchronization\n");
        return 3;
    }

    // Clearing the flag must stay clear for an explicitly masked peer.
    __atomic_store_n(error_host, 0, __ATOMIC_RELEASE);
    CHECK(musaMemsetAsync(requested + 3, 0, sizeof(int), stream));
    CHECK(mccl_ep::ll_layout::check_mask_errors(mask, requested, error_device, ranks, stream));
    CHECK(musaStreamSynchronize(stream));
    if (__atomic_load_n(error_host, __ATOMIC_ACQUIRE) != 0) return 4;
    CHECK(musaFreeHost(error_host));
    CHECK(musaFree(mask));
    CHECK(musaFree(requested));
    CHECK(musaStreamDestroy(stream));
    std::puts("PASS: reset mask, mapped async error visibility, clear, explicit mask suppression");
    return 0;
}
