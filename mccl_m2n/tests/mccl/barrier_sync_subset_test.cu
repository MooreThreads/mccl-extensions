// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kIterations = 1000;

#define MUSA_CHECK(call)                                                                  \
  do {                                                                                    \
    musaError_t error_ = (call);                                                          \
    if (error_ != musaSuccess) {                                                          \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,         \
                   musaGetErrorString(error_));                                           \
      return false;                                                                       \
    }                                                                                     \
  } while (0)

__global__ void subsetBarrierKernel(int firstThread, int participants, int barrierId,
                                    int iterations, int* result) {
  extern __shared__ volatile int values[];
  const int tid = static_cast<int>(threadIdx.x);
  const bool participating = tid >= firstThread && tid < firstThread + participants;

  if (!participating) {
    atomicAdd(&result[1], 1);
    return;
  }

  for (int iteration = 0; iteration < iterations; ++iteration) {
    values[tid] = iteration ^ (tid * 17 + 3);
    __barrier_sync_count(barrierId, participants);

    if (tid == firstThread) {
      for (int peer = firstThread; peer < firstThread + participants; ++peer) {
        const int expected = iteration ^ (peer * 17 + 3);
        if (values[peer] != expected) {
          atomicAdd(&result[0], 1);
          break;
        }
      }
    }

    // Prevent the next iteration from overwriting shared memory while the
    // leader is still checking the current generation.
    __barrier_sync_count(barrierId, participants);
  }
}

__global__ void fourIndependentGroupsKernel(int iterations, int* result) {
  extern __shared__ volatile int values[];
  const int tid = static_cast<int>(threadIdx.x);
  const int group = tid / 64;
  const int firstThread = group * 64;
  const int barrierId = 2 + group;

  for (int iteration = 0; iteration < iterations; ++iteration) {
    values[tid] = iteration ^ (tid * 31 + 7);
    __barrier_sync_count(barrierId, 64);

    if (tid == firstThread) {
      for (int peer = firstThread; peer < firstThread + 64; ++peer) {
        const int expected = iteration ^ (peer * 31 + 7);
        if (values[peer] != expected) {
          atomicAdd(&result[0], 1);
          break;
        }
      }
    }

    __barrier_sync_count(barrierId, 64);
  }
}

__global__ void ctaBarrierControlKernel(int iterations, int* result) {
  extern __shared__ volatile int values[];
  const int tid = static_cast<int>(threadIdx.x);
  for (int iteration = 0; iteration < iterations; ++iteration) {
    values[tid] = iteration ^ (tid * 13 + 5);
    __syncthreads();
    if (tid == 0) {
      for (int peer = 0; peer < static_cast<int>(blockDim.x); ++peer) {
        if (values[peer] != (iteration ^ (peer * 13 + 5))) {
          atomicAdd(&result[0], 1);
          break;
        }
      }
    }
    __syncthreads();
  }
}

bool runSubsetCase(const char* name, int blockThreads, int firstThread,
                   int participants, int barrierId) {
  int* deviceResult = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceResult), 2 * sizeof(int)));
  MUSA_CHECK(musaMemset(deviceResult, 0, 2 * sizeof(int)));

  subsetBarrierKernel<<<1, blockThreads, blockThreads * sizeof(int)>>>(
      firstThread, participants, barrierId, kIterations, deviceResult);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  int hostResult[2] = {-1, -1};
  MUSA_CHECK(musaMemcpy(hostResult, deviceResult, sizeof(hostResult), musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceResult));

  const int expectedNonParticipants = blockThreads - participants;
  const bool passed = hostResult[0] == 0 && hostResult[1] == expectedNonParticipants;
  std::printf("case=%s status=%s errors=%d nonparticipants=%d expected_nonparticipants=%d\n",
              name, passed ? "PASS" : "FAIL", hostResult[0], hostResult[1],
              expectedNonParticipants);
  return passed;
}

bool runIndependentGroupsCase() {
  constexpr int blockThreads = 256;
  int* deviceResult = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceResult), 2 * sizeof(int)));
  MUSA_CHECK(musaMemset(deviceResult, 0, 2 * sizeof(int)));

  fourIndependentGroupsKernel<<<1, blockThreads, blockThreads * sizeof(int)>>>(
      kIterations, deviceResult);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  int hostResult[2] = {-1, -1};
  MUSA_CHECK(musaMemcpy(hostResult, deviceResult, sizeof(hostResult), musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceResult));

  const bool passed = hostResult[0] == 0;
  std::printf("case=direct-type6-four-groups status=%s errors=%d\n",
              passed ? "PASS" : "FAIL", hostResult[0]);
  return passed;
}

bool runCtaControlCase() {
  constexpr int blockThreads = 256;
  int* deviceResult = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceResult), 2 * sizeof(int)));
  MUSA_CHECK(musaMemset(deviceResult, 0, 2 * sizeof(int)));

  ctaBarrierControlKernel<<<1, blockThreads, blockThreads * sizeof(int)>>>(
      kIterations, deviceResult);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  int hostResult[2] = {-1, -1};
  MUSA_CHECK(musaMemcpy(hostResult, deviceResult, sizeof(hostResult), musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceResult));
  const bool passed = hostResult[0] == 0;
  std::printf("case=cta-control status=%s errors=%d\n", passed ? "PASS" : "FAIL", hostResult[0]);
  return passed;
}

bool initializeDevice() {
  int deviceCount = 0;
  MUSA_CHECK(musaGetDeviceCount(&deviceCount));
  if (deviceCount < 1) {
    std::fprintf(stderr, "no MUSA device available\n");
    return false;
  }
  MUSA_CHECK(musaSetDevice(0));
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (!initializeDevice()) return EXIT_FAILURE;

  const char* selected = argc == 1 ? "all" : argv[1];
  bool passed = true;
  std::printf("selected_case=%s iterations=%d\n", selected, kIterations);
  if (std::strcmp(selected, "all") == 0 || std::strcmp(selected, "cta-control") == 0)
    passed &= runCtaControlCase();
  if (std::strcmp(selected, "all") == 0 || std::strcmp(selected, "direct-type1") == 0)
    passed &= runSubsetCase("direct-type1-8-warps", 384, 0, 256, 1);
  if (std::strcmp(selected, "all") == 0 || std::strcmp(selected, "pipe-pack-unpack") == 0)
    passed &= runSubsetCase("pipe-pack-unpack-16-warps", 544, 32, 512, 1);
  if (std::strcmp(selected, "all") == 0 || std::strcmp(selected, "direct-type6") == 0)
    passed &= runIndependentGroupsCase();

  const bool known = std::strcmp(selected, "all") == 0 || std::strcmp(selected, "cta-control") == 0 ||
                     std::strcmp(selected, "direct-type1") == 0 ||
                     std::strcmp(selected, "pipe-pack-unpack") == 0 ||
                     std::strcmp(selected, "direct-type6") == 0;
  if (!known) {
    std::fprintf(stderr, "unknown case: %s\n", selected);
    return EXIT_FAILURE;
  }

  std::printf("barrier_sync_subset_test=%s iterations=%d\n",
              passed ? "PASS" : "FAIL", kIterations);
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
