# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ctypes definitions for mccl_m2n.h API v2. Arrays own their backing storage."""
import ctypes as C

from ._library import load
from ._runtime import NATIVE_CALL_LOCK

API_VERSION = 2
API_MAGIC = 0x4D324E32
MAX_TENSOR_DIMS = 3
MESH_NDIMS = 2
REPLICATE = -1


class _Descriptor(C.Structure):
    @property
    def ptr(self):
        return C.addressof(self)


class Mesh(_Descriptor):
    _fields_ = [("size", C.c_size_t), ("version", C.c_uint),
                ("ndims", C.c_int), ("_dims", C.POINTER(C.c_int)),
                ("startRank", C.c_int)]

    def __init__(self):
        super().__init__()
        self.size, self.version = C.sizeof(self), API_VERSION

    @property
    def dims(self):
        return tuple(self._dims[i] for i in range(self.ndims))

    @dims.setter
    def dims(self, values):
        self._dims_owner = (C.c_int * len(values))(*values)
        self.ndims, self._dims = len(values), self._dims_owner


class DistTensor(_Descriptor):
    _fields_ = [("size", C.c_size_t), ("version", C.c_uint),
                ("dataPtr", C.c_void_p), ("_localShape", C.POINTER(C.c_size_t)),
                ("ndims", C.c_int), ("dtype", C.c_int),
                ("mesh", C.c_void_p), ("_placements", C.POINTER(C.c_int))]

    def __init__(self):
        super().__init__()
        self.size, self.version = C.sizeof(self), API_VERSION

    @property
    def localShape(self):
        return tuple(self._localShape[i] for i in range(self.ndims))

    @localShape.setter
    def localShape(self, values):
        self._shape_owner = (C.c_size_t * len(values))(*values)
        self._localShape = self._shape_owner

    @property
    def placements(self):
        return tuple(self._placements_owner)

    @placements.setter
    def placements(self, values):
        self._placements_owner = (C.c_int * len(values))(*values)
        self._placements = self._placements_owner


class Config(_Descriptor):
    _fields_ = [("size", C.c_size_t), ("magic", C.c_uint),
                ("version", C.c_uint), ("maxCta", C.c_int)]

    def __init__(self):
        super().__init__()
        self.size, self.magic, self.version = C.sizeof(self), API_MAGIC, API_VERSION
        self.maxCta = -(2**31)


class McclReshardError(RuntimeError):
    def __init__(self, code, function, detail):
        self.code, self.function, self.detail = int(code), function, detail
        super().__init__(f"{function} failed (MCCL status {code}): {detail}")


_library = None


def library():
    global _library
    with NATIVE_CALL_LOCK:
        if _library is None:
            lib = load()
            signatures = {
                "mcclM2nInit": ([C.POINTER(C.c_void_p), C.c_void_p], C.c_int),
                "mcclM2nFinalize": ([C.c_void_p], C.c_int),
                "mcclM2nGetLastError": ([], C.c_char_p),
                "mcclM2nGroupStart": ([], C.c_int),
                "mcclM2nGroupEnd": ([], C.c_int),
                "mcclM2nGroupAbort": ([], C.c_int),
                "mcclReshard": ([C.c_void_p] * 5, C.c_int),
                "mcclReshardWithWindow": ([C.c_void_p] * 6, C.c_int),
            }
            for name, (args, result) in signatures.items():
                function = getattr(lib, name)
                function.argtypes, function.restype = args, result
            _library = lib
        return _library


def _call(name, *args):
    with NATIVE_CALL_LOCK:
        lib = library()
        code = getattr(lib, name)(*args)
        if code:
            detail = (lib.mcclM2nGetLastError() or b"").decode("utf-8", errors="replace")
            raise McclReshardError(code, name, detail)


def init(config_ptr=0):
    handle = C.c_void_p()
    _call("mcclM2nInit", C.byref(handle), config_ptr)
    return handle.value


def finalize(handle=0):
    _call("mcclM2nFinalize", handle)


def get_last_error():
    with NATIVE_CALL_LOCK:
        return (library().mcclM2nGetLastError() or b"").decode("utf-8", errors="replace")


def group_start():
    _call("mcclM2nGroupStart")


def group_end():
    _call("mcclM2nGroupEnd")


def group_abort():
    _call("mcclM2nGroupAbort")


def reshard(handle, comm, src, dst, stream):
    _call("mcclReshard", handle, comm, src, dst, stream)


def reshard_with_window(handle, comm, window, src, dst, stream):
    _call("mcclReshardWithWindow", handle, comm, window, src, dst, stream)
