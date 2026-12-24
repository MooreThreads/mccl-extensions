// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "nccl_m2n_tma_lsu_compat.h"

namespace {

constexpr int kThreads = 64;
constexpr int kConsumerStart = 32;
constexpr int kConsumers = kThreads - kConsumerStart;
constexpr int kSlots = 2;
constexpr int kTileBytes = 4096;
constexpr int kIterations = 257;

#define MUSA_CHECK(call)                                                               \
  do {                                                                                 \
    musaError_t error_ = (call);                                                       \
    if (error_ != musaSuccess) {                                                       \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,     \
                   musaGetErrorString(error_));                                        \
      return false;                                                                    \
    }                                                                                  \
  } while (0)

__host__ __device__ unsigned char pattern(int iteration, int byte) {
  unsigned int value = static_cast<unsigned int>(iteration + 1) * 0x9e3779b9u;
  value ^= static_cast<unsigned int>(byte + 17) * 0x85ebca6bu;
  value ^= value >> 13;
  return static_cast<unsigned char>(value);
}

__global__ void tileCopyContractKernel(const unsigned char* source, unsigned char* output,
                                       int iterations, int bytes) {
  __shared__ __align__(128) unsigned char tiles[kSlots][kTileBytes];
  __shared__ __align__(8) uint64_t states[kSlots];

  if (threadIdx.x < kSlots) m2n_musa_tma_lsu_init(&states[threadIdx.x], 1);
  if (threadIdx.x == 0) m2n_musa_tma_lsu_fence_init();
  __syncthreads();

  for (int iteration = 0; iteration < iterations; ++iteration) {
    const int slot = iteration % kSlots;
    const size_t offset = static_cast<size_t>(iteration) * static_cast<size_t>(bytes);
    if (threadIdx.x == 0) {
      m2n_musa_tma_lsu_expect(&states[slot], bytes);
      m2n_musa_tma_lsu_load(tiles[slot], source + offset, &states[slot], bytes);
    }
    if (threadIdx.x == kConsumerStart) m2n_musa_tma_lsu_wait(&states[slot]);
    __syncthreads();

    if (threadIdx.x >= kConsumerStart) {
      const int consumer = static_cast<int>(threadIdx.x) - kConsumerStart;
      for (int byte = consumer; byte < bytes; byte += kConsumers) {
        output[offset + static_cast<size_t>(byte)] = tiles[slot][byte];
      }
    }
    __syncthreads();
  }
}

bool runSize(int bytes) {
  const size_t totalBytes = static_cast<size_t>(kIterations) * static_cast<size_t>(bytes);
  std::vector<unsigned char> input(totalBytes);
  for (int iteration = 0; iteration < kIterations; ++iteration) {
    for (int byte = 0; byte < bytes; ++byte) {
      input[static_cast<size_t>(iteration) * bytes + byte] = pattern(iteration, byte);
    }
  }

  unsigned char* deviceInput = nullptr;
  unsigned char* deviceOutput = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceInput), totalBytes));
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceOutput), totalBytes));
  MUSA_CHECK(musaMemcpy(deviceInput, input.data(), totalBytes, musaMemcpyHostToDevice));
  MUSA_CHECK(musaMemset(deviceOutput, 0xa5, totalBytes));
  tileCopyContractKernel<<<1, kThreads>>>(deviceInput, deviceOutput, kIterations, bytes);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  std::vector<unsigned char> output(totalBytes);
  MUSA_CHECK(musaMemcpy(output.data(), deviceOutput, totalBytes, musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceOutput));
  MUSA_CHECK(musaFree(deviceInput));
  const bool passed = output == input;
  std::printf("backend=musa-sync-lsu bytes=%d iterations=%d status=%s\n",
              bytes, kIterations, passed ? "PASS" : "FAIL");
  return passed;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  bool passed = true;
  for (int bytes : {1, 15, 16, 255, 256, 4080, 4095, 4096}) passed &= runSize(bytes);
  std::printf("tma_lsu_contract_test=%s\n", passed ? "PASS" : "FAIL");
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
