/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information.
 ************************************************************************/

#ifndef MCCL_M2N_HANDLE_H_
#define MCCL_M2N_HANDLE_H_

#include <memory>

#include "mccl_m2n.h"

/* Shared process-epoch runtime state.  All handles created in the same
 * init/finalize epoch hold a shared_ptr to one runtime; the final release
 * tears down process-global caches and resets config-derived state. */
struct mcclM2nRuntime {
  mcclM2nConfig_t firstConfig = MCCL_M2N_CONFIG_INITIALIZER;
  ~mcclM2nRuntime();
};

/* Internal state owned by the handle table. Public mcclM2nHandle_t values are
 * opaque monotonic tokens and are never dereferenced. */
struct mcclM2nHandleState {
  mcclM2nConfig_t config = MCCL_M2N_CONFIG_INITIALIZER;
  std::shared_ptr<mcclM2nRuntime> runtime;
};

#endif /* MCCL_M2N_HANDLE_H_ */
