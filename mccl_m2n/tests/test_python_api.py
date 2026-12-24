# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks of Python descriptors, C header ABI and facade argument routing."""
import ctypes as C
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mccl_m2n/python"))
import mccl_m2n as m
from mccl_m2n import _bindings as b, api, _library


class Buffer:
    shape = (4, 8)
    dtype = "float32"

    def data_ptr(self):
        return 4096

    def is_contiguous(self):
        return True


class PythonApiTests(unittest.TestCase):
    def test_mesh_rank_mapping(self):
        self.assertEqual(m.Mesh.from_ranks([2, 3]).dims, (2, 1))
        self.assertEqual(m.Mesh.from_ranks([[2, 3], [4, 5]]).start_rank, 2)
        for ranks in ([0, 2], [[0, 1], [3, 2]], []):
            with self.subTest(ranks=ranks), self.assertRaises(ValueError):
                m.Mesh.from_ranks(ranks)

    def test_pointer_arrays_and_owners_survive_collection(self):
        mesh = m.Mesh((2, 4), 3)
        tensor = m.DistTensor(4096, (8, 16), "bfloat16", mesh=mesh,
                              placements=[m.Shard(0), m.Replicate()])
        prepared = tensor.as_binding()
        del tensor, mesh
        gc.collect()
        self.assertEqual(prepared.mesh.dims, (2, 4))
        self.assertEqual(prepared.struct.localShape, (8, 16))
        self.assertEqual(prepared.struct.placements, (0, -1))
        self.assertEqual(prepared.struct.size, C.sizeof(b.DistTensor))
        self.assertEqual(prepared.struct.version, 2)
        self.assertEqual(C.cast(prepared.struct.mesh, C.POINTER(b.Mesh)).contents.startRank, 3)

    def test_config_defaults(self):
        cfg = m.Config().to_binding()
        self.assertEqual((cfg.size, cfg.magic, cfg.version, cfg.maxCta),
                         (C.sizeof(b.Config), 0x4D324E32, 2, -(2**31)))
        for value in (0, -1, 2**31, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                m.Config(value)

    def test_buffer_inference_and_rejected_metadata(self):
        kwargs = dict(mesh=m.Mesh((1,)), placements=[m.Replicate()])
        tensor = m.DistTensor(Buffer(), **kwargs)
        self.assertEqual(tensor.local_shape, (4, 8))
        self.assertEqual(int(tensor.dtype), 7)
        for metadata in (dict(local_shape=(8, 8)), dict(dtype="float16")):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                m.DistTensor(Buffer(), **kwargs, **metadata)
        with self.assertRaises(ValueError):
            m.DistTensor(None, **kwargs)
        with self.assertRaises(ValueError):
            m.DistTensor(0, (2,), "float32", mesh=m.Mesh((2,)), placements=[m.Shard(1)])

    def test_cpu_or_noncontiguous_tensor_rejected(self):
        kwargs = dict(mesh=m.Mesh((1,)), placements=[m.Replicate()])
        buffer = Buffer()
        buffer.device = type("Device", (), {"type": "cpu"})()
        with self.assertRaisesRegex(ValueError, "MUSA"):
            m.DistTensor(buffer, **kwargs)
        buffer = Buffer()
        buffer.is_contiguous = lambda: False
        with self.assertRaisesRegex(ValueError, "contiguous"):
            m.DistTensor(buffer, **kwargs)

    def test_musa_array_interface_without_numpy(self):
        class Array:
            __musa_array_interface__ = {"shape": (4, 8), "typestr": "<f4",
                                        "strides": (32, 4), "data": (4096, False)}
        import builtins
        original = builtins.__import__
        def without_numpy(name, *args, **kwargs):
            if name == "numpy":
                raise ImportError("numpy deliberately unavailable")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", without_numpy):
            tensor = m.DistTensor(Array(), mesh=m.Mesh((1,)), placements=[m.Replicate()])
        self.assertEqual(tensor.dtype, m.McclDataType.FLOAT32)

    def test_facade_and_dtensor_routing(self):
        mesh = m.Mesh((1,))
        with patch.object(api, "_reshard_with_handle") as call:
            m.reshard(Buffer(), Buffer(), 123, src_mesh=mesh, dst_mesh=mesh,
                      src_placements=[m.Replicate()], dst_placements=[m.Replicate()])
            self.assertEqual(call.call_args.args[:2], (0, 123))
            self.assertEqual(call.call_args.args[2].local_shape, (4, 8))
            class DTensor:
                shape = (4, 8)
                device_mesh = type("DeviceMesh", (), {"mesh": [0]})()
                placements = [m.Replicate()]
                def to_local(self):
                    return Buffer()
            m.xdtensor_reshard(DTensor(), DTensor(), 123)
            self.assertEqual(call.call_args.args[3].data_ptr, 4096)

    def test_window_routing(self):
        mesh = m.Mesh((1,))
        with patch.object(api, "_reshard_with_window_with_handle") as call:
            m.reshard_with_window(Buffer(), Buffer(), 123, 456,
                src_mesh=mesh, dst_mesh=mesh, src_placements=[m.Replicate()],
                dst_placements=[m.Replicate()])
            self.assertEqual(call.call_args.args[:3], (0, 123, 456))

    def test_loader_explicit_overrides_are_strict(self):
        with patch.dict(os.environ, {"MCCL_M2N_LIBRARY": "/missing/libmccl_m2n.so"}):
            with self.assertRaisesRegex(RuntimeError, "MCCL_M2N_LIBRARY"):
                _library.find_m2n_library()

    def test_binding_error_detail_and_no_double_finalize(self):
        class Fake:
            def mcclM2nGroupEnd(self): return 5
            def mcclM2nGetLastError(self): return b"no active group"
        with patch.object(b, "_library", Fake()):
            with self.assertRaises(m.McclReshardError) as error:
                m.group_end()
            self.assertEqual(error.exception.code, 5)
            self.assertIn("no active group", str(error.exception))
        with patch.object(b, "init", return_value=7), patch.object(b, "finalize") as finalize:
            h = m.init()
            h.destroy()
            h.destroy()
            finalize.assert_called_once_with(7)
            with self.assertRaises(ValueError):
                _ = h.ptr

    def test_group_abort_on_python_exception(self):
        with patch.object(b, "group_start"), patch.object(b, "group_end") as end, patch.object(b, "group_abort") as abort:
            with self.assertRaisesRegex(RuntimeError, "body failed"):
                with m.group():
                    raise RuntimeError("body failed")
            abort.assert_called_once_with()
            end.assert_not_called()

    def test_ctypes_layout_matches_compiled_public_header(self):
        compiler = shutil.which("c++")
        mccl = Path(os.environ.get("MCCL_ROOT", "/usr/local/musa"))
        musa = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
        if not compiler or not (mccl / "include/mccl.h").is_file() or not (musa / "include/musa_runtime_api.h").is_file():
            self.skipTest("requires C++ compiler and MCCL/MUSA headers")
        structs = [("mcclMesh_t", b.Mesh, ["size", "version", "ndims", "_dims", "startRank"]),
                   ("mcclDistTensor_t", b.DistTensor, ["size", "version", "dataPtr", "_localShape", "ndims", "dtype", "mesh", "_placements"]),
                   ("mcclM2nConfig_t", b.Config, ["size", "magic", "version", "maxCta"])]
        source = '#include <cstdio>\n#include <cstddef>\n#include "mccl_m2n.h"\nint main() {\n'
        expected = []
        for ctype, pytype, fields in structs:
            source += f'printf("%zu ", sizeof({ctype}));\n'
            expected.append(C.sizeof(pytype))
            for field in fields:
                source += f'printf("%zu ", offsetof({ctype}, {field.lstrip("_")}));\n'
                expected.append(getattr(pytype, field).offset)
        source += 'printf("%u %u %d %d %d", MCCL_M2N_API_VERSION, MCCL_M2N_API_MAGIC, MCCL_M2N_VERSION_CODE, MCCL_RESHARD_MAX_MESH_DIMS, MCCL_RESHARD_MAX_TENSOR_DIMS);\n}'
        expected.extend([b.API_VERSION, b.API_MAGIC, m.VERSION_CODE, b.MESH_NDIMS, b.MAX_TENSOR_DIMS])
        with tempfile.TemporaryDirectory() as directory:
            src, executable = Path(directory) / "abi.cpp", Path(directory) / "abi"
            src.write_text(source)
            subprocess.run([compiler, str(src), "-I" + str(ROOT / "mccl_m2n/src"),
                            "-I" + str(mccl / "include"), "-I" + str(musa / "include"),
                            "-o", str(executable)], check=True, capture_output=True)
            observed = [int(value) for value in subprocess.check_output([str(executable)], text=True).split()]
        self.assertEqual(observed, expected)


if __name__ == "__main__":
    unittest.main()
