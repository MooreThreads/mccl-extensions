// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kControlThreads = 32;
constexpr int kCopyThreads = 16 * 32;
constexpr int kThreads = kControlThreads + kCopyThreads;
constexpr size_t kBytes = 64 * 1024;

#define MUSA_CHECK(call)                                                               \
  do {                                                                                 \
    musaError_t error_ = (call);                                                       \
    if (error_ != musaSuccess) {                                                       \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,    \
                   musaGetErrorString(error_));                                        \
      return false;                                                                    \
    }                                                                                  \
  } while (0)

__host__ __device__ unsigned char payloadValue(size_t byte) {
  return static_cast<unsigned char>((byte * 131U + 17U) ^ (byte >> 7));
}

/* Kept byte-for-byte equivalent to the vectorized branch used by
 * pipe_copy_aligned().  The test passes a generic char pointer derived from
 * dynamic shared memory to check the shared-to-global copy path. */
__device__ __forceinline__ void copyAligned16(char* dst, const char* src, size_t bytes) {
  uintptr_t align = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst);
  if ((align & 0xF) == 0 && bytes >= 16) {
    size_t n16 = bytes / 16;
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    for (size_t p = 0; p < n16; ++p) d[p] = s[p];
    for (size_t byte = n16 * 16; byte < bytes; ++byte) dst[byte] = src[byte];
  } else {
    for (size_t byte = 0; byte < bytes; ++byte) dst[byte] = src[byte];
  }
}

template <bool SharedSource>
__global__ __launch_bounds__(kThreads, 1) void sharedVectorAddressSpaceKernel(
    const unsigned char* input, unsigned char* output) {
  extern __shared__ __align__(128) unsigned char dynamicShared[];

  for (size_t byte = static_cast<size_t>(threadIdx.x); byte < kBytes; byte += blockDim.x) {
    dynamicShared[byte] = input[byte];
  }
  __syncthreads();

  if (threadIdx.x >= kControlThreads) {
    const int copyThread = static_cast<int>(threadIdx.x) - kControlThreads;
    const char* source = reinterpret_cast<const char*>(SharedSource ? dynamicShared : input);
    for (size_t offset = static_cast<size_t>(copyThread) * 16; offset < kBytes;
         offset += static_cast<size_t>(kCopyThreads) * 16) {
      copyAligned16(reinterpret_cast<char*>(output) + offset, source + offset, 16);
    }
  }
}

bool runCase(bool sharedSource) {
  std::vector<unsigned char> input(kBytes);
  for (size_t byte = 0; byte < kBytes; ++byte) input[byte] = payloadValue(byte);

  unsigned char* deviceInput = nullptr;
  unsigned char* deviceOutput = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceInput), kBytes));
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceOutput), kBytes));
  MUSA_CHECK(musaMemcpy(deviceInput, input.data(), kBytes, musaMemcpyHostToDevice));
  MUSA_CHECK(musaMemset(deviceOutput, 0, kBytes));

  if (sharedSource) {
    sharedVectorAddressSpaceKernel<true><<<1, kThreads, kBytes>>>(deviceInput, deviceOutput);
  } else {
    sharedVectorAddressSpaceKernel<false><<<1, kThreads, kBytes>>>(deviceInput, deviceOutput);
  }
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  std::vector<unsigned char> output(kBytes);
  MUSA_CHECK(musaMemcpy(output.data(), deviceOutput, kBytes, musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceOutput));
  MUSA_CHECK(musaFree(deviceInput));

  size_t mismatches = 0;
  for (size_t byte = 0; byte < kBytes; ++byte) {
    if (output[byte] != input[byte]) ++mismatches;
  }
  std::printf("shared_vector_address_space case=%s status=%s threads=%d bytes=%zu mismatches=%zu\n",
              sharedSource ? "dynamic-shared-source" : "global-source",
              mismatches == 0 ? "PASS" : "FAIL", kThreads, kBytes, mismatches);
  return mismatches == 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 2 || (std::strcmp(argv[1], "global") != 0 && std::strcmp(argv[1], "shared") != 0)) {
    std::fprintf(stderr, "usage: %s global|shared\n", argv[0]);
    return EXIT_FAILURE;
  }
  const musaError_t setDevice = musaSetDevice(0);
  if (setDevice != musaSuccess) {
    std::fprintf(stderr, "musaSetDevice failed: %s\n", musaGetErrorString(setDevice));
    return EXIT_FAILURE;
  }
  return runCase(std::strcmp(argv[1], "shared") == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
