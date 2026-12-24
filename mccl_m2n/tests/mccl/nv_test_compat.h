// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/* Test-only mechanical aliases used by the unchanged NVIDIA test sources.
 * Production dependencies remain in the generated compatibility facade. */
#ifndef CUDART_CB
#define CUDART_CB
#endif

#define cudaErrorNotReady musaErrorNotReady
#define cudaEventQuery musaEventQuery
#define cudaGetDeviceCount musaGetDeviceCount
#define cudaGraphDestroy musaGraphDestroy
#define cudaGraph_t musaGraph_t
#define cudaLaunchHostFunc musaLaunchHostFunc
#define cudaMemcpy musaMemcpy
#define cudaMemsetAsync musaMemsetAsync
#define cudaStreamBeginCapture musaStreamBeginCapture
#define cudaStreamCaptureModeGlobal musaStreamCaptureModeGlobal
#define cudaStreamCreate musaStreamCreate
#define cudaStreamEndCapture musaStreamEndCapture
#define cudaStreamPerThread musaStreamPerThread

#define ncclCommFinalize mcclCommFinalize
#define ncclCommInitAll mcclCommInitAll
#define ncclCommInitRank mcclCommInitRank
#define ncclGetUniqueId mcclGetUniqueId
#define ncclUniqueId mcclUniqueId
