# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


MODULE_PATH = Path(__file__).resolve().parents[1] / "python/mccl_ep/_library_paths.py"
SPEC = importlib.util.spec_from_file_location("ep_library_paths", MODULE_PATH)
paths = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(paths)


class LibraryPathTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.system_search = patch.object(paths.ctypes.util, "find_library", return_value=None)
        self.system_search.start()
        self.addCleanup(self.system_search.stop)
        location = patch.object(paths, "__file__", str(self.root / "wheel/mccl_ep/_library_paths.py"))
        location.start()
        self.addCleanup(location.stop)

    def library(self, prefix, name, directory="lib"):
        path = self.root / prefix / directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return str(path)

    def test_separate_ep_and_core_prefixes(self):
        ep_library = self.library("ep", "libmccl_ep.so")
        base_library = self.library("core", "libmccl.so.2")
        os.environ.update(MCCL_EP_ROOT=str(self.root / "ep"), MCCL_ROOT=str(self.root / "core"))
        self.assertEqual(paths.find_ep_library(), ep_library)
        self.assertEqual(paths.find_base_library(ep_library), base_library)

    def test_explicit_library_overrides_prefix(self):
        ep_library = self.library("chosen", "libmccl_ep.so")
        os.environ.update(MCCL_EP_LIBRARY=ep_library, MCCL_EP_ROOT="/missing")
        self.assertEqual(paths.find_ep_library(), ep_library)

    def test_explicit_core_overrides_same_directory(self):
        ep_library = self.library("ep", "libmccl_ep.so")
        self.library("ep", "libmccl.so.2")
        base_library = self.library("chosen", "libmccl.so.2")
        os.environ["MCCL_LIBRARY"] = base_library
        self.assertEqual(paths.find_base_library(ep_library), base_library)

    def test_invalid_explicit_path_does_not_fall_back(self):
        os.environ["MCCL_EP_LIBRARY"] = "/missing/libmccl_ep.so"
        with self.assertRaisesRegex(RuntimeError, "MCCL_EP_LIBRARY"):
            paths.find_ep_library()

    def test_invalid_explicit_prefix_does_not_fall_back(self):
        os.environ["MCCL_ROOT"] = "/missing"
        ep_library = self.library("ep", "libmccl_ep.so")
        self.library("ep", "libmccl.so.2")
        with self.assertRaisesRegex(RuntimeError, "MCCL_ROOT"):
            paths.find_base_library(ep_library)

    def test_lib64_and_versioned_soname(self):
        ep_library = self.library("ep", "libmccl_ep.so.0", "lib64")
        os.environ["MCCL_EP_BUILDDIR"] = str(self.root / "ep")
        self.assertEqual(paths.find_ep_library(), ep_library)

    def test_legacy_mccl_home_still_loads_separate_ep(self):
        ep_library = self.library("legacy", "libmccl_ep.so")
        os.environ["MCCL_HOME"] = str(self.root / "legacy")
        self.assertEqual(paths.find_ep_library(), ep_library)

    def test_bundled_ep_precedes_system_library(self):
        bundled = self.library("wheel/mccl_ep", "libmccl_ep.so")
        with patch.object(paths.ctypes.util, "find_library", return_value="system-ep.so"):
            self.assertEqual(paths.find_ep_library(), bundled)

    def test_explicit_ep_root_precedes_bundled_library(self):
        self.library("wheel/mccl_ep", "libmccl_ep.so")
        external = self.library("chosen", "libmccl_ep.so")
        os.environ["MCCL_EP_ROOT"] = str(self.root / "chosen")
        self.assertEqual(paths.find_ep_library(), external)

    def test_invalid_explicit_ep_root_does_not_fall_back_to_bundle(self):
        self.library("wheel/mccl_ep", "libmccl_ep.so")
        os.environ["MCCL_EP_ROOT"] = "/missing"
        with self.assertRaisesRegex(RuntimeError, "MCCL_EP_ROOT"):
            paths.find_ep_library()

    def test_combined_library_requires_explicit_legacy_mode(self):
        base_library = self.library("legacy", "libmccl.so")
        os.environ["MCCL_HOME"] = str(self.root / "legacy")
        with self.assertRaises(RuntimeError):
            paths.find_ep_library()
        os.environ["MCCL_EP_ALLOW_LEGACY_COMBINED"] = "1"
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(paths.find_ep_library(), base_library)


if __name__ == "__main__":
    unittest.main()
