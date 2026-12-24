# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ManifestTests(unittest.TestCase):
    def test_source_archive_without_migration_docs_keeps_build_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository = root / "source"
            core = root / "core"
            toolkit = root / "toolkit"
            build = root / "output"
            files = {
                repository / "mccl_ep/VERSION": "0.1.0\n",
                repository / "mccl_ep/device/example.cu": "// EP source\n",
                core / "include/mccl.h": (
                    "#define MCCL_MAJOR 2\n#define MCCL_MINOR 30\n#define MCCL_PATCH 4\n"
                ),
                core / "include/mccl_device.h": "",
                core / "include/mccl_device/core.h": "",
                core / "lib/libmccl.so": "external MCCL library",
                toolkit / "include/musa_runtime.h": "",
                toolkit / "lib/libmusart.so": "external MUSA runtime",
                toolkit / "bin/mcc": "#!/bin/sh\nprintf 'manifest-test-mcc\\n'\n",
                build / "lib/libmccl_ep.so": "shared EP library",
                build / "lib/libmccl_ep_static.a": "static EP library",
            }
            for path, text in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            (toolkit / "bin/mcc").chmod(0o755)
            scripts = repository / "scripts"
            scripts.mkdir()
            for name in ("ep_manifest.py", "check_ep_dependencies.py"):
                shutil.copy2(ROOT / "scripts" / name, scripts / name)
            environment = os.environ.copy()
            for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
                environment.pop(variable, None)

            def generate():
                subprocess.run(
                    [sys.executable, str(scripts / "ep_manifest.py"),
                     "--build-dir", str(build), "--mccl-root", str(core),
                     "--musa-home", str(toolkit), "--arch=--cuda-gpu-arch=mp_31"],
                    cwd=repository, env=environment, check=True, capture_output=True, text=True,
                )
                return json.loads((build / "manifest.json").read_text())

            self.assertFalse((repository / "docs").exists())
            manifest = generate()
            self.assertNotIn("migration_source", manifest)
            self.assertEqual(manifest["package"], "mccl-ep")
            self.assertEqual(manifest["version"], "0.1.0")
            self.assertEqual(manifest["ep_git_commit"], "source-archive")
            self.assertIsNone(manifest["ep_dirty"])
            self.assertEqual(manifest["mccl_version"], "2.30.4")
            self.assertEqual(manifest["mcc_version"], "manifest-test-mcc")
            self.assertEqual(manifest["gpu_arch"], "--cuda-gpu-arch=mp_31")
            self.assertEqual(manifest["mccl_lib_sha256"],
                             hashlib.sha256((core / "lib/libmccl.so").read_bytes()).hexdigest())
            self.assertEqual(manifest["artifacts_sha256"]["libmccl_ep.so"],
                             hashlib.sha256((build / "lib/libmccl_ep.so").read_bytes()).hexdigest())
            source = repository / "mccl_ep/device/example.cu"
            source.write_text("// updated EP source\n")
            (build / "lib/libmccl_ep.so").write_text("updated shared EP library")
            updated = generate()
            self.assertNotEqual(manifest["source_files_sha256"]["mccl_ep/device/example.cu"],
                                updated["source_files_sha256"]["mccl_ep/device/example.cu"])
            self.assertNotEqual(manifest["artifacts_sha256"]["libmccl_ep.so"],
                                updated["artifacts_sha256"]["libmccl_ep.so"])


if __name__ == "__main__":
    unittest.main()
