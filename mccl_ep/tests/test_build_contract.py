# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("check_ep_dependencies", ROOT / "scripts/check_ep_dependencies.py")
dependencies = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dependencies)


class BuildContractTests(unittest.TestCase):
    def test_native_and_python_versions_match(self):
        tree = ast.parse((ROOT / "mccl_ep/python/mccl_ep/_version.py").read_text())
        version = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets))
        self.assertEqual(version, (ROOT / "mccl_ep/VERSION").read_text().strip())

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.core = self.root / "core"
        self.toolkit = self.root / "toolkit"
        for path in (self.core / "include/mccl.h", self.core / "include/mccl_device.h",
                     self.core / "include/mccl_device/core.h", self.core / "lib/libmccl.so",
                     self.toolkit / "bin/mcc", self.toolkit / "include/musa_runtime.h",
                     self.toolkit / "lib/libmusart.so"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def test_complete_external_package(self):
        dependencies.check(self.core, self.toolkit, self.root / "output")

    def test_output_cannot_overlap_dependency(self):
        for output in (self.core, self.core / "build"):
            with self.assertRaisesRegex(ValueError, "outside"):
                dependencies.check(self.core, self.toolkit, output)

    def test_missing_device_api_is_not_filled_from_another_root(self):
        (self.core / "include/mccl_device/core.h").unlink()
        with self.assertRaisesRegex(ValueError, "core.h"):
            dependencies.check(self.core, self.toolkit, self.root / "output")

    def test_lib64_dependency(self):
        (self.core / "lib").rename(self.core / "lib64")
        dependencies.check(self.core, self.toolkit, self.root / "output")


if __name__ == "__main__":
    unittest.main()
