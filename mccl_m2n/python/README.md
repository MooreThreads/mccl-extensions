# MCCL M2N Python API

Install the unified `mccl-extensions` binary wheel. It provides `mccl_ep` and
`mccl_m2n` and bundles both extension libraries. Python 3.8+ is supported;
mccl4py, PyTorch and NumPy are not required. The matching MCCL core library and
MUSA runtime must be installed separately.

```bash
export MCCL_ROOT=/path/to/mccl
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$MCCL_ROOT/lib:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
python3 -m pip install mccl_extensions-*.whl
```

M2N loads lazily on the first native call. Its library lookup order is
`MCCL_M2N_LIBRARY`, `MCCL_M2N_ROOT` / `MCCL_M2N_BUILDDIR`, the bundled library,
the system loader, then `/usr/local/musa`. External MCCL is selected using
`MCCL_LIBRARY`, `MCCL_ROOT` / `MCCL_HOME`, then system locations. The runtime
uses `MUSA_RUNTIME_LIBRARY`, `MUSA_HOME` / `MUSA_ROOT`, then system locations.
An explicit invalid override raises an error. These settings must be selected
before the first native call and remain fixed in a process.

The module wraps all eight M2N C entry points with API-v2 descriptors.
`McclReshardError` exposes the native `code`, `function` and thread-local
`detail`. Native initialization and submission are serialized within this
Python module; callers must also coordinate external users of the C library.

```python
import mccl_m2n as m2n

# Illustrative two-rank transfer: rank 0 owns source, rank 1 owns destination.
# comm_ptr is a caller-owned mcclComm_t address, stream_ptr a musaStream_t.
# src_ptr is 0 on rank 1; dst_ptr is 0 on rank 0. Supply identical metadata
# on both ranks, including the inactive side's local shape and dtype.
src = m2n.DistTensor(src_ptr, (1024, 128), "bfloat16",
                     mesh=m2n.Mesh((1,), start_rank=0),
                     placements=[m2n.Replicate()])
dst = m2n.DistTensor(dst_ptr, (1024, 128), "bfloat16",
                     mesh=m2n.Mesh((1,), start_rank=1),
                     placements=[m2n.Replicate()])
handle = m2n.init(m2n.Config(max_cta=8))
with m2n.group():
    handle.reshard(comm_ptr, src, dst, stream=stream_ptr)
# Synchronize the caller's MUSA stream before finalizing the handle.
# Keep tensors, buffers, stream, communicator and window alive until completion.
synchronize_stream(stream_ptr)  # Supplied by the caller's MUSA runtime wrapper.
handle.destroy()
```

`Mesh` accepts one or two dimensions (one dimension is represented as `(N, 1)`)
and contiguous rank intervals. `Mesh.from_ranks()` and `Mesh.from_device_mesh()`
convert rank grids. `Replicate()` and `Shard(dim)` describe placements. The
current native implementation accepts up to three tensor dimensions and one
sharded mesh axis; source and destination meshes must be disjoint for
communicators larger than one rank.

`DistTensor` accepts raw device pointer integers, `None` for an inactive side,
contiguous MUSA tensors exposing `data_ptr()`, `shape` and `dtype`, or the
`__musa_array_interface__` protocol. Raw pointers and inactive sides require
explicit shape/dtype. A descriptor retains its Python buffer, but callers
must retain the descriptor or buffer until asynchronous device work completes.
Metadata arrays remain owned by Python until the C call has copied/consumed them.

The convenience functions `reshard(src, dst, comm, ...)` and
`reshard_with_window(src, dst, comm, window, ...)` accept buffers with explicit
`src_mesh`, `src_placements`, `dst_mesh`, and `dst_placements` keywords.
`xdtensor_reshard()` also accepts DTensor-like objects with `device_mesh`,
`placements` and `to_local()`; it does not create a process group or communicator.
Communicators/windows may be raw integers or wrappers exposing integer `.ptr`
and `.handle`; streams may be integers or wrappers exposing `.musa_stream`.
`None` selects the default stream. The caller-provided window follows the
native C API contract and currently does not guarantee a different transport.

Nested groups are supported. A Python exception inside `group()` aborts the
thread's entire pending group. All participating ranks must record matching
calls in matching order. Buffers must obey the alias and lifetime requirements
documented in `mccl_m2n.h`; grouping does not synchronize device work.

CPU checks:

```bash
python3 -m unittest discover -s mccl_m2n/tests -p 'test_python_api.py' -v
```

Installed-wheel GPU smoke tests (FP32 copy, groups, window path, default
handle/stream and native error propagation; not performance benchmarks):

```bash
python3 mccl_m2n/tests/python_smoke.py --device 0
python3 mccl_m2n/tests/python_smoke.py --device 0 --ranks 2
```
