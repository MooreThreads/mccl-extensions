// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <musa_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "nccl_m2n_backend.h"
#include "nccl_m2n_memory_order_compat.h"

namespace {

/* Match the production PIPE generator's control + unpack shape.  The extra
 * producer warp stands in for the remote LSA leader which is outside the
 * production generator CTA. */
constexpr int kProducerThreads = 32;
constexpr int kControlThreads = 32;
constexpr int kUnpackThreads = 16 * 32;
constexpr int kUnpackStart = kProducerThreads + kControlThreads;
constexpr int kThreads = kUnpackStart + kUnpackThreads;
constexpr int kQueueDepth = 2;
constexpr int kRingSlots = 2;
constexpr int kTileBytes = 4096;
constexpr int kChunkBytes = 2 * kTileBytes + 1001;
constexpr int kChunks = 65;
constexpr int kTilesPerChunk = 3;
constexpr int kTotalTiles = kChunks * kTilesPerChunk;
constexpr int kStridedInner = 73;
constexpr int kStridedPitch = 96;

struct PipeQueueDesc {
  size_t byteStart;
  int bytes;
  int tileSlot;
  int lastTile;
};

struct PipeState {
  uint64_t tail;
  uint64_t head;
};

#define MUSA_CHECK(call)                                                               \
  do {                                                                                 \
    musaError_t error_ = (call);                                                       \
    if (error_ != musaSuccess) {                                                       \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,    \
                   musaGetErrorString(error_));                                        \
      return false;                                                                    \
    }                                                                                  \
  } while (0)

__host__ __device__ unsigned char payloadValue(size_t logicalByte) {
  unsigned long long value = (static_cast<unsigned long long>(logicalByte) + 17ULL) *
                             0x9e3779b97f4a7c15ULL;
  value ^= value >> 29;
  value *= 0xbf58476d1ce4e5b9ULL;
  return static_cast<unsigned char>(value ^ (value >> 31));
}

__device__ __forceinline__ size_t outputOffset(size_t logicalByte, bool strided) {
  if (!strided) return logicalByte;
  return (logicalByte / kStridedInner) * kStridedPitch + logicalByte % kStridedInner;
}

__global__ void pipeMemoryTmaKernel(const unsigned char* source,
                                    unsigned char* remoteStaging,
                                    unsigned char* output,
                                    PipeState* state,
                                    bool strided) {
  __shared__ __align__(128) unsigned char tiles[kQueueDepth][kTileBytes];
  __shared__ __align__(8) uint64_t tileReady[kQueueDepth];
  __shared__ PipeQueueDesc queue[kQueueDepth];
  __shared__ PipeQueueDesc current;
  __shared__ volatile unsigned int qTail;
  __shared__ volatile unsigned int qDone;
  __shared__ volatile unsigned int qDoneChunks;
  __shared__ M2nMusaSubsetBarrierStorage subsetBarriers;

  if (threadIdx.x == 0) {
    qTail = 0;
    qDone = 0;
    qDoneChunks = 0;
    state->tail = 0;
    state->head = 0;
  }
  if (threadIdx.x < kQueueDepth) m2n_musa_tma_lsu_init(&tileReady[threadIdx.x], 1);
  if (threadIdx.x == kProducerThreads) m2n_musa_tma_lsu_fence_init();
  m2n_musa_subset_barrier_init(&subsetBarriers);

  /* Mocked remote LSA leader.  Payload is written before tail release; the
   * generator must acquire tail before reading the ring slot. */
  if (threadIdx.x == 0) {
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      while (static_cast<uint64_t>(chunk) - ld_acquire_gpu(&state->head) >= kRingSlots) {}
      const int ringSlot = chunk % kRingSlots;
      const size_t chunkBase = static_cast<size_t>(chunk) * kChunkBytes;
      unsigned char* ringDst = remoteStaging + static_cast<size_t>(ringSlot) * kChunkBytes;
      for (int byte = 0; byte < kChunkBytes; ++byte) ringDst[byte] = source[chunkBase + byte];
      st_release_gpu(&state->tail, static_cast<uint64_t>(chunk + 1));
    }
  }

  /* Production-shaped generator control lane: acquire the remote tail, pull
   * each chunk through the TMA-shaped LSU facade, publish q_desc/qTail, then
   * release ring credit only after all unpack workers finish the chunk. */
  if (threadIdx.x == kProducerThreads) {
    unsigned int tilesIssued = 0;
    for (int chunk = 0; chunk < kChunks; ++chunk) {
      while (ld_acquire_gpu(&state->tail) < static_cast<uint64_t>(chunk + 1)) {}
      const int ringSlot = chunk % kRingSlots;
      const unsigned char* ringSrc = remoteStaging + static_cast<size_t>(ringSlot) * kChunkBytes;
      for (int tile = 0; tile < kTilesPerChunk; ++tile) {
        while (tilesIssued - qDone >= static_cast<unsigned int>(kQueueDepth)) {}
        const int queueSlot = static_cast<int>(tilesIssued % kQueueDepth);
        const int tileOffset = tile * kTileBytes;
        const int remaining = kChunkBytes - tileOffset;
        const int bytes = remaining < kTileBytes ? remaining : kTileBytes;

        m2n_musa_tma_lsu_expect(&tileReady[queueSlot], bytes);
        m2n_musa_tma_lsu_load(tiles[queueSlot], ringSrc + tileOffset,
                              &tileReady[queueSlot], bytes);
        queue[queueSlot].byteStart = static_cast<size_t>(chunk) * kChunkBytes + tileOffset;
        queue[queueSlot].bytes = bytes;
        queue[queueSlot].tileSlot = queueSlot;
        queue[queueSlot].lastTile = tile == kTilesPerChunk - 1;
        __threadfence_block();
        qTail = ++tilesIssued;
      }
      while (qDoneChunks < static_cast<unsigned int>(chunk + 1)) {}
      st_release_gpu(&state->head, static_cast<uint64_t>(chunk + 1));
    }
  }

  /* Production-shaped unpack side using the same software partial-CTA barrier
   * selected by the MCCL capability shim. */
  if (threadIdx.x >= kUnpackStart) {
    const int worker = static_cast<int>(threadIdx.x) - kUnpackStart;
    for (unsigned int tile = 0; tile < static_cast<unsigned int>(kTotalTiles); ++tile) {
      if (worker == 0) {
        while (qTail <= tile) {}
        __threadfence_block();
        current = queue[tile % kQueueDepth];
        m2n_musa_tma_lsu_wait(&tileReady[current.tileSlot]);
      }
      m2n_musa_subset_barrier_wait(&subsetBarriers, 1, kUnpackThreads);
      for (int byte = worker; byte < current.bytes; byte += kUnpackThreads) {
        output[outputOffset(current.byteStart + static_cast<size_t>(byte), strided)] =
          tiles[current.tileSlot][byte];
      }
      m2n_musa_subset_barrier_wait(&subsetBarriers, 1, kUnpackThreads);
      if (worker == 0) {
        __threadfence_block();
        if (current.lastTile) qDoneChunks = qDoneChunks + 1;
        qDone = tile + 1;
      }
    }
  }
}

bool runCase(bool strided) {
  const size_t logicalBytes = static_cast<size_t>(kChunks) * kChunkBytes;
  const size_t outputBytes = strided
    ? ((logicalBytes + kStridedInner - 1) / kStridedInner) * kStridedPitch
    : logicalBytes;
  std::vector<unsigned char> input(logicalBytes);
  for (size_t byte = 0; byte < logicalBytes; ++byte) input[byte] = payloadValue(byte);

  unsigned char* deviceInput = nullptr;
  unsigned char* deviceStaging = nullptr;
  unsigned char* deviceOutput = nullptr;
  PipeState* deviceState = nullptr;
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceInput), logicalBytes));
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceStaging),
                        static_cast<size_t>(kRingSlots) * kChunkBytes));
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceOutput), outputBytes));
  MUSA_CHECK(musaMalloc(reinterpret_cast<void**>(&deviceState), sizeof(PipeState)));
  MUSA_CHECK(musaMemcpy(deviceInput, input.data(), logicalBytes, musaMemcpyHostToDevice));
  MUSA_CHECK(musaMemset(deviceStaging, 0xa5, static_cast<size_t>(kRingSlots) * kChunkBytes));
  MUSA_CHECK(musaMemset(deviceOutput, 0xcd, outputBytes));
  MUSA_CHECK(musaMemset(deviceState, 0, sizeof(PipeState)));

  pipeMemoryTmaKernel<<<1, kThreads>>>(deviceInput, deviceStaging, deviceOutput, deviceState, strided);
  MUSA_CHECK(musaGetLastError());
  MUSA_CHECK(musaDeviceSynchronize());

  std::vector<unsigned char> output(outputBytes);
  PipeState state{};
  MUSA_CHECK(musaMemcpy(output.data(), deviceOutput, outputBytes, musaMemcpyDeviceToHost));
  MUSA_CHECK(musaMemcpy(&state, deviceState, sizeof(state), musaMemcpyDeviceToHost));
  MUSA_CHECK(musaFree(deviceState));
  MUSA_CHECK(musaFree(deviceOutput));
  MUSA_CHECK(musaFree(deviceStaging));
  MUSA_CHECK(musaFree(deviceInput));

  size_t mismatches = 0;
  for (size_t byte = 0; byte < logicalBytes; ++byte) {
    if (output[strided ? (byte / kStridedInner) * kStridedPitch + byte % kStridedInner : byte] != input[byte]) {
      if (mismatches < 4) std::printf("mismatch logical_byte=%zu\n", byte);
      ++mismatches;
    }
  }
  if (strided) {
    const size_t rows = (logicalBytes + kStridedInner - 1) / kStridedInner;
    for (size_t row = 0; row < rows; ++row) {
      const size_t valid = (row + 1) * kStridedInner <= logicalBytes
        ? kStridedInner : logicalBytes - row * kStridedInner;
      for (size_t byte = valid; byte < static_cast<size_t>(kStridedPitch); ++byte) {
        if (output[row * kStridedPitch + byte] != 0xcd) ++mismatches;
      }
    }
  }
  const bool passed = mismatches == 0 && state.tail == kChunks && state.head == kChunks;
  std::printf("case=%s status=%s chunks=%d tiles=%d queue_depth=%d threads=%d "
              "tail=%llu head=%llu mismatches=%zu\n",
              strided ? "strided-unpack" : "contiguous", passed ? "PASS" : "FAIL",
              kChunks, kTotalTiles, kQueueDepth, kThreads,
              static_cast<unsigned long long>(state.tail),
              static_cast<unsigned long long>(state.head), mismatches);
  return passed;
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const musaError_t setDevice = musaSetDevice(0);
  if (setDevice != musaSuccess) {
    std::fprintf(stderr, "musaSetDevice failed: %s\n", musaGetErrorString(setDevice));
    return EXIT_FAILURE;
  }
  bool passed = runCase(false);
  passed &= runCase(true);
  std::printf("pipe_memory_tma_integration_test=%s\n", passed ? "PASS" : "FAIL");
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
