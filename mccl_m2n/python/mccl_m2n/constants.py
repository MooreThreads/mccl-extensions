# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""Constants mirrored from ``mccl_m2n.h``."""

from __future__ import annotations

from . import _bindings as _m2n_bindings

MAX_TENSOR_DIMS = _m2n_bindings.MAX_TENSOR_DIMS
MESH_NDIMS = _m2n_bindings.MESH_NDIMS
REPLICATE = _m2n_bindings.REPLICATE
API_VERSION = _m2n_bindings.API_VERSION

# Library release version (mccl_m2n.h); kept in sync with MCCL_M2N_{MAJOR,MINOR,PATCH}.
VERSION_MAJOR = 0
VERSION_MINOR = 2
VERSION_PATCH = 0
VERSION_CODE = VERSION_MAJOR * 10000 + VERSION_MINOR * 100 + VERSION_PATCH


def shard(dim: int) -> int:
    """Return the placement integer for ``MCCL_RESHARD_SHARD(dim)``."""

    if dim < 0:
        raise ValueError(f"shard dimension must be non-negative, got {dim}")
    return dim


__all__ = [
    "API_VERSION",
    "MAX_TENSOR_DIMS",
    "MESH_NDIMS",
    "REPLICATE",
    "VERSION_CODE",
    "VERSION_MAJOR",
    "VERSION_MINOR",
    "VERSION_PATCH",
    "shard",
]
