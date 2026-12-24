// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Additional runtime aliases used only by the benchmark drivers.
#define cudaGetDeviceCount musaGetDeviceCount
#define cudaDeviceSynchronize musaDeviceSynchronize
#define cudaStreamCreate musaStreamCreate
#define cudaEventCreate musaEventCreate
#define cudaEventElapsedTime musaEventElapsedTime
#define cudaMemcpy musaMemcpy
#define cudaMemsetAsync musaMemsetAsync
#define ncclGetUniqueId mcclGetUniqueId
#define ncclUniqueId mcclUniqueId
#define ncclCommInitRank mcclCommInitRank
