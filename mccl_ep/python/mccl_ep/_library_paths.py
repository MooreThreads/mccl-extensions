# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes.util
import os
from pathlib import Path
import warnings


def explicit_file(variable):
    value = os.environ.get(variable)
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f"{variable} does not name an existing library: {path}")
        return str(path)
    return None


def root_library(variable, names, required=False):
    value = os.environ.get(variable)
    if not value:
        return None
    root = Path(value).expanduser().resolve()
    for directory in ("lib", "lib64"):
        for name in names:
            path = root / directory / name
            if path.is_file():
                return str(path)
    if required:
        raise RuntimeError(f"{variable} contains no matching library: {root}")
    return None


def find_ep_library():
    library = explicit_file("MCCL_EP_LIBRARY")
    if library:
        return library
    for variable in ("MCCL_EP_ROOT", "MCCL_EP_BUILDDIR"):
        library = root_library(variable, ("libmccl_ep.so", "libmccl_ep.so.0"), required=True)
        if library:
            return library
    library = root_library("MCCL_HOME", ("libmccl_ep.so", "libmccl_ep.so.0"))
    if library:
        return library
    bundled = Path(__file__).resolve().parent / "lib/libmccl_ep.so"
    if bundled.is_file():
        return str(bundled)
    library = ctypes.util.find_library("mccl_ep")
    if library:
        return library
    if os.environ.get("MCCL_EP_ALLOW_LEGACY_COMBINED") == "1":
        library = root_library("MCCL_HOME", ("libmccl.so.2", "libmccl.so"))
        if library:
            warnings.warn("Loading EP from libmccl.so is a legacy configuration", DeprecationWarning)
            return library
    raise RuntimeError("MCCL EP not found in the Python package or external roots. Set MCCL_EP_ROOT, MCCL_EP_BUILDDIR or MCCL_EP_LIBRARY independently of MCCL_ROOT.")


def find_base_library(ep_library):
    library = explicit_file("MCCL_LIBRARY")
    if library:
        return library
    library = root_library("MCCL_ROOT", ("libmccl.so.2", "libmccl.so"), required=True)
    if library:
        return library
    library = root_library("MCCL_HOME", ("libmccl.so.2", "libmccl.so"))
    if library:
        return library
    for name in ("libmccl.so.2", "libmccl.so"):
        path = Path(ep_library).resolve().parent / name
        if path.is_file():
            return str(path)
    for name in ("mccl.2", "mccl"):
        library = ctypes.util.find_library(name)
        if library:
            return library
    raise RuntimeError("Base MCCL not found. Set MCCL_ROOT or MCCL_LIBRARY; it need not be colocated with EP.")
