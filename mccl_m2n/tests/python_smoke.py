# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One/two-GPU ctypes smoke test; run against the installed binary wheel."""
import argparse
import ctypes as C
import multiprocessing as mp

import mccl_m2n as m
from mccl_m2n import _bindings as b


class UniqueId(C.Structure):
    _fields_ = [("internal", C.c_byte * 128)]


def run(device, rank=0, world=1, unique_id=None):
    runtime, core = b.library()._dependencies

    def function(library, name, args):
        fn = getattr(library, name)
        fn.argtypes, fn.restype = args, C.c_int
        def checked(*values):
            code = fn(*values)
            if code:
                raise RuntimeError(f"{name} failed: {code}")
        return checked

    ptr = C.c_void_p
    set_device = function(runtime, "musaSetDevice", [C.c_int])
    stream_create = function(runtime, "musaStreamCreate", [C.POINTER(ptr)])
    stream_sync = function(runtime, "musaStreamSynchronize", [ptr])
    stream_destroy = function(runtime, "musaStreamDestroy", [ptr])
    malloc = function(runtime, "musaMalloc", [C.POINTER(ptr), C.c_size_t])
    free = function(runtime, "musaFree", [ptr])
    copy = function(runtime, "musaMemcpy", [ptr, ptr, C.c_size_t, C.c_int])
    init_all = function(core, "mcclCommInitAll", [C.POINTER(ptr), C.c_int, C.POINTER(C.c_int)])
    init_rank = function(core, "mcclCommInitRank", [C.POINTER(ptr), C.c_int, UniqueId, C.c_int])
    destroy = function(core, "mcclCommDestroy", [ptr])
    mem_alloc = function(core, "mcclMemAlloc", [C.POINTER(ptr), C.c_size_t])
    mem_free = function(core, "mcclMemFree", [ptr])
    register = function(core, "mcclCommWindowRegister", [ptr, ptr, C.c_size_t, C.POINTER(ptr), C.c_int])
    deregister = function(core, "mcclCommWindowDeregister", [ptr, ptr])
    set_device(device)
    comm, stream, source, destination, window = ptr(), ptr(), ptr(), ptr(), ptr()
    n = 256
    host = (C.c_float * n)(*[float(i) for i in range(n)])
    observed = (C.c_float * n)()
    zero = (C.c_float * n)()
    try:
        if world == 1:
            init_all(C.byref(comm), 1, (C.c_int * 1)(device))
        else:
            init_rank(C.byref(comm), world, UniqueId.from_buffer_copy(unique_id), rank)
        stream_create(C.byref(stream))
        malloc(C.byref(source), C.sizeof(host))
        mem_alloc(C.byref(destination), 4096)
        register(comm, destination, 4096, C.byref(window), 1)
        copy(source, C.addressof(host), C.sizeof(host), 1)
        src_ptr = source.value if rank == 0 else 0
        dst_rank = world - 1
        dst_ptr = destination.value if rank == dst_rank else 0
        metadata = dict(src_mesh=m.Mesh((1,), 0), dst_mesh=m.Mesh((1,), dst_rank),
                        src_placements=[m.Replicate()], dst_placements=[m.Replicate()],
                        src_local_shape=(n,), dst_local_shape=(n,),
                        src_dtype="float32", dst_dtype="float32")
        with m.init(m.Config(max_cta=4)) as handle:
            for mode in ("direct", "group", "window", "default_stream", "default_handle"):
                copy(destination, C.addressof(zero), C.sizeof(zero), 1)
                options = dict(metadata, handle=handle)
                if mode == "window":
                    m.reshard_with_window(src_ptr, dst_ptr, comm.value,
                                          window.value, stream.value, **options)
                elif mode == "group":
                    with m.group():
                        with m.group():
                            m.reshard(src_ptr, dst_ptr, comm.value, stream.value, **options)
                else:
                    if mode == "default_handle":
                        options.pop("handle")
                    m.reshard(src_ptr, dst_ptr, comm.value,
                              None if mode == "default_stream" else stream.value, **options)
                stream_sync(stream)
                # Blocking device-to-host copy observes default-stream work too.
                copy(C.addressof(observed), destination, C.sizeof(observed), 2)
                if rank == dst_rank:
                    assert list(observed) == list(host), mode
                print(f"PASS: rank={rank}/{world} {mode} replicated FP32 copy", flush=True)
            m.finalize()
            try:
                m.group_end()
            except m.McclReshardError as exc:
                assert exc.code == 5 and exc.detail
                print("PASS: native error propagation", flush=True)
            else:
                raise AssertionError("group_end without group did not fail")
            try:
                with m.group():
                    raise ValueError("abort this group")
            except ValueError:
                pass
            with m.group():
                pass
            print("PASS: abort and empty-group recovery", flush=True)
    finally:
        if stream.value:
            stream_sync(stream)
        if window.value:
            deregister(comm, window)
        if destination.value:
            mem_free(destination)
        if source.value:
            free(source)
        if stream.value:
            stream_destroy(stream)
        if comm.value:
            destroy(comm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--ranks", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.ranks == 1:
        run(args.device)
    else:
        unique = UniqueId()
        core = b.library()._dependencies[1]
        core.mcclGetUniqueId.argtypes = [C.POINTER(UniqueId)]
        core.mcclGetUniqueId.restype = C.c_int
        assert core.mcclGetUniqueId(C.byref(unique)) == 0
        context = mp.get_context("spawn")
        processes = [context.Process(target=run, args=(args.device + rank, rank, 2, bytes(unique)))
                     for rank in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join()
        if any(process.exitcode for process in processes):
            raise SystemExit("two-rank smoke failed")
