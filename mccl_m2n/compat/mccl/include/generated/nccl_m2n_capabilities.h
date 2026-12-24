// Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
/* Compatibility capability defaults for the MCCL/MUSA M2N build; override with -D only after validation. */

#ifndef M2N_MCCL_CAP_DEVICE_TRAP
#define M2N_MCCL_CAP_DEVICE_TRAP 0
#endif

#ifndef M2N_MCCL_CAP_FENCED_BARRIER
#define M2N_MCCL_CAP_FENCED_BARRIER 0
#endif

#ifndef M2N_MCCL_CAP_LAUNCH_COMPLETION_EVENT
#define M2N_MCCL_CAP_LAUNCH_COMPLETION_EVENT 0
#endif

#ifndef M2N_MCCL_CAP_PIPE_LSA_RUNTIME_READY
#define M2N_MCCL_CAP_PIPE_LSA_RUNTIME_READY 1
#endif

#ifndef M2N_MCCL_CAP_SUBSET_BARRIER
#define M2N_MCCL_CAP_SUBSET_BARRIER 0
#endif

#ifndef M2N_MCCL_CAP_TMA
#define M2N_MCCL_CAP_TMA 0
#endif
