// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define MCCL_M2N_NO_GTEST 1

#include <pthread.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "basic_api_test_core.h"

#if defined(M2N_RUNTIME_SMOKE_DIRECT) == defined(M2N_RUNTIME_SMOKE_PIPE)
#error "select exactly one runtime smoke mode"
#endif

namespace {

constexpr int kWorldSize = 8;

struct LocalCtx {
  pthread_barrier_t barrier;
  std::vector<int> aggregate;
};

struct ThreadArg {
  int rank;
  ncclComm_t comm;
  mcclM2nHandle_t handle;
  const TestCase* testCase;
  size_t bufferBytes;
  LocalCtx* ctx;
  CaseStatus status = CASE_FAIL;
  char reason[192] = {};
};

void localBarrier(TestEnv* env) {
  pthread_barrier_wait(&static_cast<LocalCtx*>(env->ctx)->barrier);
}

int localAllreduceMinInt(TestEnv* env, int local) {
  LocalCtx* ctx = static_cast<LocalCtx*>(env->ctx);
  ctx->aggregate[env->rank] = local;
  pthread_barrier_wait(&ctx->barrier);
  int result = ctx->aggregate[0];
  for (int rank = 1; rank < env->worldSize; ++rank) {
    if (ctx->aggregate[rank] < result) result = ctx->aggregate[rank];
  }
  pthread_barrier_wait(&ctx->barrier);
  return result;
}

bool rankZero(TestEnv* env) { return env->rank == 0; }

void* threadMain(void* opaque) {
  ThreadArg* arg = static_cast<ThreadArg*>(opaque);
  TEST_CUDACHECK(cudaSetDevice(arg->rank));

  cudaStream_t stream = nullptr;
  void* buffer = nullptr;
  TEST_CUDACHECK(cudaStreamCreate(&stream));
  TEST_CUDACHECK(cudaMalloc(&buffer, arg->bufferBytes));

  TestEnv env{};
  env.rank = arg->rank;
  env.worldSize = kWorldSize;
  env.device = arg->rank;
  env.comm = arg->comm;
  env.stream = stream;
  env.m2nHandle = arg->handle;
  env.copyBuffer = buffer;
  env.copyBufferBytes = arg->bufferBytes;
  env.apiKind = ApiKind::Default;
  env.expectPack = false;
  env.verbose = true;
  env.barrier = localBarrier;
  env.allreduceMinInt = localAllreduceMinInt;
  env.isRank0Printer = rankZero;
  env.ctx = arg->ctx;

  const CaseResult result = runOneCase(*arg->testCase, &env);
  arg->status = result.status;
  const char* reason = result.failReason != nullptr ? result.failReason : result.skipReason;
  if (reason != nullptr) snprintf(arg->reason, sizeof(arg->reason), "%s", reason);

  TEST_CUDACHECK(cudaStreamSynchronize(stream));
  pthread_barrier_wait(&arg->ctx->barrier);
  TEST_CUDACHECK(cudaFree(buffer));
  TEST_CUDACHECK(cudaStreamDestroy(stream));
  return nullptr;
}

const TestCase* selectCase(const std::vector<TestCase>& cases) {
  for (const TestCase& testCase : cases) {
#if defined(M2N_RUNTIME_SMOKE_PIPE)
    if (testCase.group == "pipe_lsa_fanout_reuse") return &testCase;
#else
    if (testCase.group == "full_sharding" && testCase.srcShardDim == 0 &&
        testCase.dstShardDim == 1 && testCase.elementSize == 2) {
      return &testCase;
    }
#endif
  }
  return nullptr;
}

} // namespace

int main() {
  int deviceCount = 0;
  TEST_CUDACHECK(cudaGetDeviceCount(&deviceCount));
  if (deviceCount < kWorldSize) {
    fprintf(stderr, "FAIL: runtime-ready smoke requires %d devices, found %d\n", kWorldSize, deviceCount);
    return 2;
  }

#if defined(M2N_RUNTIME_SMOKE_PIPE)
  testSetEnv("MCCL_RESHARD_COPY_ALGORITHM", "PIPE");
  const char* mode = "PIPE_LSA_LSU_FALLBACK";
#else
  testSetEnv("MCCL_RESHARD_COPY_ALGORITHM", "DIRECT");
  const char* mode = "DIRECT";
#endif
  testSetEnv("MCCL_RESHARD_ALGORITHM", "RING");
  testSetEnv("MCCL_RESHARD_LB_MODE", "UNIFORM");
  testSetEnv("MCCL_RESHARD_LOG_LEVEL", "INFO");

  const std::vector<TestCase> cases = buildAllTestCases();
  const TestCase* testCase = selectCase(cases);
  if (testCase == nullptr) {
    fprintf(stderr, "FAIL: acceptance case not found\n");
    return 2;
  }
  const size_t bufferBytes = computeMaxBufferBytes({*testCase}, kWorldSize);
  printf("M2N_RUNTIME_READY_BEGIN mode=%s world=%d case=%s buffer=%zu\n", mode, kWorldSize,
         testCase->name.c_str(), bufferBytes);
  fflush(stdout);

  std::vector<int> devices(kWorldSize);
  std::vector<ncclComm_t> comms(kWorldSize, nullptr);
  std::vector<mcclM2nHandle_t> handles(kWorldSize, nullptr);
  for (int rank = 0; rank < kWorldSize; ++rank) devices[rank] = rank;
  TEST_NCCLCHECK(ncclCommInitAll(comms.data(), kWorldSize, devices.data()));
  for (int rank = 0; rank < kWorldSize; ++rank) TEST_NCCLCHECK(mcclM2nInit(&handles[rank], nullptr));

  LocalCtx ctx{};
  ctx.aggregate.assign(kWorldSize, 0);
  pthread_barrier_init(&ctx.barrier, nullptr, kWorldSize);
  std::vector<pthread_t> threads(kWorldSize);
  std::vector<ThreadArg> args(kWorldSize);
  for (int rank = 0; rank < kWorldSize; ++rank) {
    args[rank].rank = rank;
    args[rank].comm = comms[rank];
    args[rank].handle = handles[rank];
    args[rank].testCase = testCase;
    args[rank].bufferBytes = bufferBytes;
    args[rank].ctx = &ctx;
    const int rc = pthread_create(&threads[rank], nullptr, threadMain, &args[rank]);
    if (rc != 0) {
      fprintf(stderr, "FAIL: pthread_create rank=%d rc=%d\n", rank, rc);
      return 2;
    }
  }
  for (pthread_t thread : threads) pthread_join(thread, nullptr);
  pthread_barrier_destroy(&ctx.barrier);

  bool passed = true;
  for (const ThreadArg& arg : args) {
    if (arg.status != CASE_PASS) {
      fprintf(stderr, "FAIL: rank=%d status=%d reason=%s\n", arg.rank, static_cast<int>(arg.status), arg.reason);
      passed = false;
    }
  }

  for (int rank = 0; rank < kWorldSize; ++rank) TEST_NCCLCHECK(mcclM2nFinalize(handles[rank]));
  for (int rank = 0; rank < kWorldSize; ++rank) TEST_NCCLCHECK(ncclCommDestroy(comms[rank]));

  if (!passed) return 1;
  printf("M2N_RUNTIME_READY_PASS mode=%s world=%d case=%s\n", mode, kWorldSize, testCase->name.c_str());
  return 0;
}
