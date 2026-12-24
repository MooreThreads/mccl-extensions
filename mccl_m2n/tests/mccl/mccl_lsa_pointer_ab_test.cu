// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <mccl.h>
#include <mccl_device.h>
#include <musa_runtime.h>

#include <pthread.h>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kWorld = 8;
constexpr size_t kWindowBytes = 64 * 1024;
constexpr size_t kProbeOffsets[] = {0x2400, 0x6400};

#define CHECK_MUSA(call)                                                        \
  do {                                                                          \
    musaError_t status_ = (call);                                                \
    if (status_ != musaSuccess) {                                                \
      fprintf(stderr, "MUSA failure %s:%d: %s\n", __FILE__, __LINE__,          \
              musaGetErrorString(status_));                                     \
      return reinterpret_cast<void*>(static_cast<uintptr_t>(1));                 \
    }                                                                           \
  } while (0)

#define CHECK_MCCL(call)                                                        \
  do {                                                                          \
    mcclResult_t status_ = (call);                                               \
    if (status_ != mcclSuccess) {                                                \
      fprintf(stderr, "MCCL failure %s:%d: %s\n", __FILE__, __LINE__,          \
              mcclGetErrorString(status_));                                     \
      return reinterpret_cast<void*>(static_cast<uintptr_t>(1));                 \
    }                                                                           \
  } while (0)

__global__ void localControlKernel(mcclWindow_t window, const char* raw,
                                   size_t offset, uint64_t* output) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    output[0] = *reinterpret_cast<const volatile uint64_t*>(raw + offset);
    const char* local = static_cast<const char*>(mcclGetLocalPointer(window, offset));
    output[1] = *reinterpret_cast<const volatile uint64_t*>(local);
  }
}

__global__ void remoteProbeKernel(mcclWindow_t window, size_t offset, int peer,
                                  uint64_t* output) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const char* remote = static_cast<const char*>(mcclGetLsaPointer(window, offset, peer));
    output[0] = *reinterpret_cast<const volatile uint64_t*>(remote);
  }
}

uint64_t patternForRank(int rank) {
  return UINT64_C(0x4d43434c00000000) | static_cast<uint64_t>(rank);
}

struct Shared {
  pthread_barrier_t barrier;
  std::vector<mcclComm_t> comms;
  std::vector<int> failed;
};

struct ThreadArg {
  Shared* shared;
  int rank;
};

void* runRank(void* opaque) {
  ThreadArg* arg = static_cast<ThreadArg*>(opaque);
  Shared* shared = arg->shared;
  const int rank = arg->rank;
  void* buffer = nullptr;
  uint64_t* output = nullptr;
  mcclWindow_t window = nullptr;

  CHECK_MUSA(musaSetDevice(rank));
  CHECK_MCCL(mcclMemAlloc(&buffer, kWindowBytes));
  CHECK_MUSA(musaMalloc(&output, 2 * sizeof(uint64_t)));
  CHECK_MUSA(musaMemset(buffer, 0, kWindowBytes));
  for (size_t offset : kProbeOffsets) {
    const uint64_t pattern = patternForRank(rank) ^ static_cast<uint64_t>(offset);
    CHECK_MUSA(musaMemcpy(static_cast<char*>(buffer) + offset, &pattern,
                          sizeof(pattern), musaMemcpyHostToDevice));
  }

  pthread_barrier_wait(&shared->barrier);
  CHECK_MCCL(mcclCommWindowRegister(shared->comms[rank], buffer, kWindowBytes,
                                    &window, MCCL_WIN_COLL_SYMMETRIC));
  pthread_barrier_wait(&shared->barrier);

  for (size_t offset : kProbeOffsets) {
    const uint64_t pattern = patternForRank(rank) ^ static_cast<uint64_t>(offset);
    localControlKernel<<<1, 1>>>(window, static_cast<const char*>(buffer), offset, output);
    CHECK_MUSA(musaDeviceSynchronize());
    uint64_t local[2] = {};
    CHECK_MUSA(musaMemcpy(local, output, sizeof(local), musaMemcpyDeviceToHost));
    if (local[0] != pattern || local[1] != pattern) {
      fprintf(stderr,
              "MCCL_LSA_AB_LOCAL_FAIL rank=%d offset=%#zx raw=%#llx window=%#llx expected=%#llx\n",
              rank, offset, static_cast<unsigned long long>(local[0]),
              static_cast<unsigned long long>(local[1]), static_cast<unsigned long long>(pattern));
      shared->failed[rank] = 1;
    }
  }

  pthread_barrier_wait(&shared->barrier);
  if (rank == 0) {
    printf("MCCL_LSA_AB_LOCAL_PASS world=%d offsets=2\n", kWorld);
    fflush(stdout);
  }
  pthread_barrier_wait(&shared->barrier);

  for (int peer = 0; peer < kWorld; ++peer) {
    for (size_t offset : kProbeOffsets) {
      remoteProbeKernel<<<1, 1>>>(window, offset, peer, output);
      CHECK_MUSA(musaDeviceSynchronize());
      uint64_t remote = 0;
      CHECK_MUSA(musaMemcpy(&remote, output, sizeof(remote), musaMemcpyDeviceToHost));
      const uint64_t expected = patternForRank(peer) ^ static_cast<uint64_t>(offset);
      if (remote != expected) {
        fprintf(stderr,
                "MCCL_LSA_AB_REMOTE_FAIL rank=%d peer=%d offset=%#zx got=%#llx expected=%#llx\n",
                rank, peer, offset, static_cast<unsigned long long>(remote),
                static_cast<unsigned long long>(expected));
        shared->failed[rank] = 1;
      }
    }
  }

  pthread_barrier_wait(&shared->barrier);
  CHECK_MCCL(mcclCommWindowDeregister(shared->comms[rank], window));
  CHECK_MUSA(musaFree(output));
  CHECK_MCCL(mcclMemFree(buffer));
  return nullptr;
}

}  // namespace

int main() {
  int deviceCount = 0;
  if (musaGetDeviceCount(&deviceCount) != musaSuccess || deviceCount < kWorld) {
    fprintf(stderr, "MCCL_LSA_AB_SKIP need=%d found=%d\n", kWorld, deviceCount);
    return 2;
  }

  Shared shared{};
  shared.comms.resize(kWorld, nullptr);
  shared.failed.assign(kWorld, 0);
  std::vector<int> devices(kWorld);
  for (int rank = 0; rank < kWorld; ++rank) devices[rank] = rank;
  mcclResult_t status = mcclCommInitAll(shared.comms.data(), kWorld, devices.data());
  if (status != mcclSuccess) {
    fprintf(stderr, "MCCL_LSA_AB_INIT_FAIL: %s\n", mcclGetErrorString(status));
    return 1;
  }

  pthread_barrier_init(&shared.barrier, nullptr, kWorld);
  std::vector<pthread_t> threads(kWorld);
  std::vector<ThreadArg> args(kWorld);
  for (int rank = 0; rank < kWorld; ++rank) {
    args[rank] = ThreadArg{&shared, rank};
    if (pthread_create(&threads[rank], nullptr, runRank, &args[rank]) != 0) return 2;
  }
  bool threadFailed = false;
  for (pthread_t thread : threads) {
    void* result = nullptr;
    pthread_join(thread, &result);
    threadFailed = threadFailed || result != nullptr;
  }
  pthread_barrier_destroy(&shared.barrier);
  for (mcclComm_t comm : shared.comms) mcclCommDestroy(comm);

  for (int failed : shared.failed) threadFailed = threadFailed || failed != 0;
  if (threadFailed) return 1;
  printf("MCCL_LSA_AB_REMOTE_PASS world=%d peers=%d offsets=2\n", kWorld, kWorld);
  return 0;
}
