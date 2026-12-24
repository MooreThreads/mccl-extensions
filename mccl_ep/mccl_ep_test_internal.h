/*************************************************************************
 * This file has been modified by Moore Threads Technology Co., Ltd.
 * Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
 ************************************************************************/

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mccl_ep.h"
#include <stdint.h>

const int32_t* mcclEpHandle_test_getSparseToDenseMap(mcclEpHandle_t handle);
int mcclEpHandle_test_getNumTopk(mcclEpHandle_t handle);
int mcclEpHandle_test_getMaxTokensPerRank(mcclEpHandle_t handle);
int mcclEpHandle_test_getNRanksPerNode(mcclEpHandle_t handle);
int mcclEpHandle_test_getExpertsPerRank(mcclEpHandle_t handle);
mcclResult_t mcclEpHandle_test_getNumRecvTokens(mcclEpHandle_t handle, unsigned int* num_recv_tokens);
void mcclEpHandle_test_clearTopkIdx(mcclEpHandle_t handle);
