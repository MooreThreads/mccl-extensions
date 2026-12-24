# This file has been modified by Moore Threads Technology Co., Ltd.
# Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information.

"""MCCL M2N ctypes API; MCCL and MUSA are external runtime dependencies."""

from ._bindings import McclReshardError
from ._types import McclDataType, McclInvalid
from mccl_m2n.api import (
    finalize,
    get_last_error,
    init,
    reshard,
    reshard_with_window,
    xdtensor_reshard,
)
from mccl_m2n.config import Config
from mccl_m2n.constants import (
    API_VERSION,
    MAX_TENSOR_DIMS,
    MESH_NDIMS,
    REPLICATE,
    VERSION_CODE,
    VERSION_MAJOR,
    VERSION_MINOR,
    VERSION_PATCH,
)
from mccl_m2n.group import group, group_abort, group_end, group_start
from mccl_m2n.handle import Handle
from mccl_m2n.mesh import Mesh
from mccl_m2n.placement import Replicate, Shard
from mccl_m2n.tensor import DistTensor

__all__ = [
    "API_VERSION",
    "MAX_TENSOR_DIMS",
    "MESH_NDIMS",
    "REPLICATE",
    "VERSION_CODE",
    "VERSION_MAJOR",
    "VERSION_MINOR",
    "VERSION_PATCH",
    "Config",
    "DistTensor",
    "Handle",
    "Mesh",
    "McclReshardError",
    "McclDataType",
    "McclInvalid",
    "Replicate",
    "Shard",
    "finalize",
    "get_last_error",
    "group",
    "group_abort",
    "group_end",
    "group_start",
    "init",
    "reshard",
    "reshard_with_window",
    "xdtensor_reshard",
]
