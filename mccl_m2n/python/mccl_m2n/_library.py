# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy, deterministic discovery of M2N and its external MCCL/MUSA runtimes."""
import ctypes
import ctypes.util
import os
from pathlib import Path


def _explicit(variable):
    value = os.environ.get(variable)
    if value:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f"{variable} does not name an existing library: {path}")
        return str(path)
    return None


def _root(variable, names):
    value = os.environ.get(variable)
    if not value:
        return None
    root = Path(value).expanduser().resolve()
    for directory in ("lib", "lib64", ""):
        for name in names:
            path = root / directory / name
            if path.is_file():
                return str(path)
    raise RuntimeError(f"{variable} contains none of {names}: {root}")


def find_m2n_library():
    library = _explicit("MCCL_M2N_LIBRARY")
    if library:
        return library
    names = ("libmccl_m2n.so", "libmccl_m2n.so.0")
    for variable in ("MCCL_M2N_ROOT", "MCCL_M2N_BUILDDIR"):
        library = _root(variable, names)
        if library:
            return library
    bundled = Path(__file__).resolve().parent / "lib/libmccl_m2n.so"
    if bundled.is_file():
        return str(bundled)
    library = ctypes.util.find_library("mccl_m2n")
    if library:
        return library
    for root in ("/usr/local/musa/lib", "/usr/local/musa/lib64"):
        for name in names:
            path = Path(root) / name
            if path.is_file():
                return str(path)
    raise RuntimeError("MCCL M2N not found; install the binary wheel or set MCCL_M2N_LIBRARY/MCCL_M2N_ROOT")


def _dependency(explicit, roots, names, lookup):
    library = _explicit(explicit)
    if library:
        return library
    for variable in roots:
        library = _root(variable, names)
        if library:
            return library
    library = ctypes.util.find_library(lookup)
    if library:
        return library
    for root in ("/usr/local/musa/lib", "/usr/local/musa/lib64"):
        for name in names:
            path = Path(root) / name
            if path.is_file():
                return str(path)
    # Let the dynamic loader honor LD_LIBRARY_PATH as well.
    return names[0]


def load():
    """Keep dependency CDLLs alive and preload MCCL for M2N's DT_NEEDED."""
    m2n_path = find_m2n_library()
    runtime_path = _dependency("MUSA_RUNTIME_LIBRARY", ("MUSA_HOME", "MUSA_ROOT"),
                               ("libmusart.so.5", "libmusart.so"), "musart")
    mccl_path = _dependency("MCCL_LIBRARY", ("MCCL_ROOT", "MCCL_HOME"),
                            ("libmccl.so.2", "libmccl.so"), "mccl")
    try:
        runtime = ctypes.CDLL(runtime_path, mode=ctypes.RTLD_GLOBAL)
        mccl = ctypes.CDLL(mccl_path, mode=ctypes.RTLD_GLOBAL)
        library = ctypes.CDLL(m2n_path)
    except OSError as exc:
        raise RuntimeError(f"Cannot load MCCL M2N ({m2n_path}); MCCL={mccl_path}, "
                           f"MUSA runtime={runtime_path}: {exc}") from exc
    library._dependencies = (runtime, mccl)
    return library
