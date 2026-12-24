// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>

#include "nccl_m2n_subset_barrier_compat.h"

namespace {

constexpr int kIterations = 2000;

#define MUSA_CHECK(call)                                                               \
  do {                                                                                 \
    musaError_t error_ = (call);                                                       \
    if (error_ != musaSuccess) {                                                       \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,    \
                   musaGetErrorString(error_));                                        \
      return false;                                                                    \
    }                                                                                  \
  } while (0)

__global__ void softwareSubsetKernel(int firstThread, int participants,
                                     int barrierId, int iterations, int* result) {
  extern __shared__ volatile int values[];
  __shared__ M2nMusaSubsetBarrierStorage barriers;
  const int tid = static_cast<int>(threadIdx.x);
  m2n_musa_subset_barrier_init(&barriers);

  const bool participating = tid >= firstThread && tid < firstThread + participants;
  if (!participating) {
    atomicAdd(&result[1], 1);
    return;
  }

  for (int iteration = 0; iteration < iterations; ++iteration) {
    /* Deliberately skew arrivals so the last participant changes over time. */
    const unsigned long long until = clock64() + static_cast<unsigned long long>((tid + iteration) & 31);
    while (clock64() < until) {}
    values[tid] = iteration ^ (tid * 17 + 3);
    m2n_musa_subset_barrier_wait(&barriers, barrierId, participants);

    if (tid == firstThread) {
      for (int peer = firstThread; peer < firstThread + participants; ++peer) {
        if (values[peer] != (iteration ^ (peer * 17 + 3))) {
          atomicAdd(&result[0], 1);
          break;
        }
      }
    }

    /* Prevent generation N+1 from overwriting data while the leader checks N. */
    m2n_musa_subset_barrier_wait(&barriers, barrierId, participants);
  }
}

__global__ void softwareIndependentGroupsKernel(int iterations, int* result) {
  extern __shared__ volatile int values[];
  __shared__ M2nMusaSubsetBarrierStorage barriers;
  const int tid = static_cast<int>(threadIdx.x);
  const int group = tid / 64;
  const int firstThread = group * 64;
  const int barrierId = 2 + group;
  m2n_musa_subset_barrier_init(&barriers);

  for (int iteration = 0; iteration < iterations; ++iteration) {
    values[tid] = iteration ^ (tid * 31 + 7);
    m2n_musa_subset_barrier_wait(&barriers, barrierId, 64);
    if (tid == firstThread) {
      for (int peer = firstThread; peer < firstThread + 64; ++peer) {
        if (values[peer] != (iteration ^ (peer * 31 + 7))) {
          atomicAdd(&result[0], 1);
          break;
        }
      }
    }
    m2n_musa_subset_barrier_wait(&barriers, barrierId, 64);
  }
}

bool runSubsetCase(const char* name, int blockThreads, int firstThread,
                   int participants, int barrierId) {
  int* deviceResult = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceResult), 2 * sizeof(int)));
  MUSA_CHECK(musaMemset(deviceResult, 0, 2 * sizeof(int)));
  softwareSubsetKernel<<<1, blockThreads, blockThreads * sizeof(int)>>>(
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
  softwareIndependentGroupsKernel<<<1, blockThreads, blockThreads * sizeof(int)>>>(
      kIterations, deviceResult);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  int hostResult[2] = {-1, -1};
  MUSA_CHECK(musaMemcpy(hostResult, deviceResult, sizeof(hostResult), musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceResult));
  const bool passed = hostResult[0] == 0;
  std::printf("case=direct-type6-four-groups-software status=%s errors=%d\n",
              passed ? "PASS" : "FAIL", hostResult[0]);
  return passed;
}

bool initializeDevice() {
  int deviceCount = 0;
  MUSA_CHECK(musaGetDeviceCount(&deviceCount));
  if (deviceCount < 1) return false;
  MUSA_CHECK(musaSetDevice(0));
  return true;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (!initializeDevice()) return EXIT_FAILURE;
  bool passed = true;
  passed &= runSubsetCase("direct-type1-8-warps-software", 384, 0, 256, 1);
  passed &= runSubsetCase("pipe-pack-unpack-16-warps-software", 544, 32, 512, 1);
  passed &= runIndependentGroupsCase();
  std::printf("subset_barrier_software_test=%s iterations=%d\n",
              passed ? "PASS" : "FAIL", kIterations);
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
