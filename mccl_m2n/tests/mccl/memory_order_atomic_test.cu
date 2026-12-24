// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "generated/nccl_m2n_atomic_primitives.h"

namespace {

constexpr int kIterations = 20000;
constexpr int kPayloadWords = 8;

struct alignas(64) SpscState {
  uint64_t payload[kPayloadWords];
  uint64_t sequence;
  uint64_t acknowledge;
  uint64_t errors;
};

#define MUSA_CHECK(call)                                                                  \
  do {                                                                                    \
    musaError_t error_ = (call);                                                          \
    if (error_ != musaSuccess) {                                                          \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,         \
                   musaGetErrorString(error_));                                           \
      return false;                                                                       \
    }                                                                                     \
  } while (0)

__host__ __device__ uint64_t payloadValue(uint64_t iteration, int word) {
  return (iteration * 0x9e3779b97f4a7c15ULL) ^
         (static_cast<uint64_t>(word) * 0xd1b54a32d192ed03ULL);
}

__device__ __forceinline__ uint64_t acquireFlag(const uint64_t* ptr, bool systemScope) {
  return systemScope ? m2n_musa_ld_acquire_sys_u64(ptr)
                     : m2n_musa_ld_acquire_gpu_u64(ptr);
}

__device__ __forceinline__ void releaseFlag(uint64_t* ptr, uint64_t value,
                                            bool systemScope) {
  if (systemScope) {
    m2n_musa_st_release_sys_u64(ptr, value);
  } else {
    m2n_musa_st_release_gpu_u64(ptr, value);
  }
}

__global__ void sameGpuSpscKernel(SpscState* state, int iterations, bool systemScope) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    for (uint64_t iteration = 1; iteration <= static_cast<uint64_t>(iterations); ++iteration) {
      while (acquireFlag(&state->acknowledge, systemScope) != iteration - 1) {}
      for (int word = 0; word < kPayloadWords; ++word) {
        state->payload[word] = payloadValue(iteration, word);
      }
      releaseFlag(&state->sequence, iteration, systemScope);
    }
  } else if (tid == 32) {
    for (uint64_t iteration = 1; iteration <= static_cast<uint64_t>(iterations); ++iteration) {
      while (acquireFlag(&state->sequence, systemScope) != iteration) {}
      for (int word = 0; word < kPayloadWords; ++word) {
        if (state->payload[word] != payloadValue(iteration, word)) {
          ++state->errors;
          break;
        }
      }
      releaseFlag(&state->acknowledge, iteration, systemScope);
    }
  }
}

__global__ void peerProducerKernel(SpscState* state, int iterations) {
  for (uint64_t iteration = 1; iteration <= static_cast<uint64_t>(iterations); ++iteration) {
    while (m2n_musa_ld_acquire_sys_u64(&state->acknowledge) != iteration - 1) {}
    for (int word = 0; word < kPayloadWords; ++word) {
      state->payload[word] = payloadValue(iteration, word);
    }
    m2n_musa_st_release_sys_u64(&state->sequence, iteration);
  }
}

__global__ void peerConsumerKernel(SpscState* state, int iterations) {
  for (uint64_t iteration = 1; iteration <= static_cast<uint64_t>(iterations); ++iteration) {
    while (m2n_musa_ld_acquire_sys_u64(&state->sequence) != iteration) {}
    for (int word = 0; word < kPayloadWords; ++word) {
      if (state->payload[word] != payloadValue(iteration, word)) {
        ++state->errors;
        break;
      }
    }
    m2n_musa_st_release_sys_u64(&state->acknowledge, iteration);
  }
}

bool verifyState(const char* name, const SpscState& state) {
  const bool passed = state.errors == 0 && state.sequence == kIterations &&
                      state.acknowledge == kIterations;
  std::printf("case=%s status=%s errors=%llu sequence=%llu acknowledge=%llu iterations=%d\n",
              name, passed ? "PASS" : "FAIL",
              static_cast<unsigned long long>(state.errors),
              static_cast<unsigned long long>(state.sequence),
              static_cast<unsigned long long>(state.acknowledge), kIterations);
  return passed;
}

bool runSameGpu(bool systemScope) {
  MUSA_CHECK(musaSetDevice(0));
  SpscState* deviceState = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceState), sizeof(SpscState)));
  MUSA_CHECK(musaMemset(deviceState, 0, sizeof(SpscState)));

  sameGpuSpscKernel<<<1, 64>>>(deviceState, kIterations, systemScope);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  SpscState hostState{};
  MUSA_CHECK(musaMemcpy(&hostState, deviceState, sizeof(hostState), musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceState));
  return verifyState(systemScope ? "system-scope-same-gpu" : "device-scope-cross-warp",
                     hostState);
}

bool runPeerGpu(bool* skipped) {
  *skipped = false;
  int deviceCount = 0;
  MUSA_CHECK(musaGetDeviceCount(&deviceCount));
  if (deviceCount < 2) {
    std::printf("case=system-scope-peer-gpu status=SKIP reason=device-count-%d\n", deviceCount);
    *skipped = true;
    return true;
  }

  constexpr int owner = 0;
  constexpr int consumer = 1;
  int canAccess = 0;
  MUSA_CHECK(musaDeviceCanAccessPeer(&canAccess, consumer, owner));
  if (!canAccess) {
    std::printf("case=system-scope-peer-gpu status=SKIP reason=peer-access-disabled\n");
    *skipped = true;
    return true;
  }

  MUSA_CHECK(musaSetDevice(owner));
  SpscState* state = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&state), sizeof(SpscState)));
  MUSA_CHECK(musaMemset(state, 0, sizeof(SpscState)));
  musaStream_t producerStream = nullptr;
  MUSA_CHECK(musaStreamCreateWithFlags(&producerStream, musaStreamNonBlocking));

  MUSA_CHECK(musaSetDevice(consumer));
  MUSA_CHECK(musaDeviceEnablePeerAccess(owner, 0));
  musaStream_t consumerStream = nullptr;
  MUSA_CHECK(musaStreamCreateWithFlags(&consumerStream, musaStreamNonBlocking));

  MUSA_CHECK(musaSetDevice(owner));
  peerProducerKernel<<<1, 1, 0, producerStream>>>(state, kIterations);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaSetDevice(consumer));
  peerConsumerKernel<<<1, 1, 0, consumerStream>>>(state, kIterations);
  MUSA_CHECK(musaGetLastError());

  MUSA_CHECK(musaStreamSynchronize(consumerStream));
  MUSA_CHECK(musaSetDevice(owner));
  MUSA_CHECK(musaStreamSynchronize(producerStream));

  SpscState hostState{};
  MUSA_CHECK(musaMemcpy(&hostState, state, sizeof(hostState), musaMemcpyDeviceToHost));
  MUSA_CHECK(musaSetDevice(consumer));
  MUSA_CHECK(musaStreamDestroy(consumerStream));
  MUSA_CHECK(musaDeviceDisablePeerAccess(owner));
  MUSA_CHECK(musaSetDevice(owner));
  MUSA_CHECK(musaStreamDestroy(producerStream));
  MUSA_CHECK(musaFree(state));
  return verifyState("system-scope-peer-gpu", hostState);
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const char* selected = argc == 1 ? "all" : argv[1];
  bool passed = true;
  bool skipped = false;

  if (std::strcmp(selected, "all") == 0 || std::strcmp(selected, "device") == 0)
    passed &= runSameGpu(false);
  if (std::strcmp(selected, "all") == 0 || std::strcmp(selected, "system-local") == 0)
    passed &= runSameGpu(true);
  if (std::strcmp(selected, "all") == 0 || std::strcmp(selected, "system-peer") == 0)
    passed &= runPeerGpu(&skipped);

  const bool known = std::strcmp(selected, "all") == 0 || std::strcmp(selected, "device") == 0 ||
                     std::strcmp(selected, "system-local") == 0 ||
                     std::strcmp(selected, "system-peer") == 0;
  if (!known) {
    std::fprintf(stderr, "unknown case: %s\n", selected);
    return EXIT_FAILURE;
  }

  std::printf("memory_order_atomic_test=%s peer_case_skipped=%d\n",
              passed ? "PASS" : "FAIL", skipped ? 1 : 0);
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
