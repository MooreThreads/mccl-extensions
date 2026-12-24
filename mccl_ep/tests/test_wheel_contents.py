# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("verify_wheel_contents", ROOT / "scripts/verify_wheel_contents.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class WheelContentsTests(unittest.TestCase):
    def add_notices(self, archive, overrides=None):
        files = {name: (ROOT / "mccl_ep" / name).read_text() for name in MODULE.LICENSE_FILES}
        files.update(overrides or {})
        for name, content in files.items():
            if content is not None:
                archive.writestr("mccl_ep-0.1.0.dist-info/licenses/" + name, content)
        archive.writestr("mccl_ep-0.1.0.dist-info/METADATA",
                         "Metadata-Version: 2.4\nLicense-Expression: Apache-2.0 AND MIT\n"
                         + "".join(f"License-File: {name}\n" for name in MODULE.LICENSE_FILES))

    def check_wheel(self, names, notices=None):
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "test.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                self.add_notices(archive, notices)
                for name in names:
                    archive.writestr(name, "")
            MODULE.verify(wheel)

    def test_source_package_is_accepted(self):
        self.check_wheel(["mccl_ep/__init__.py", "mccl_ep/mccl_wrapper.py"])

    def test_incomplete_or_missing_license_notices_are_rejected(self):
        for notices in ({"LICENSE.txt": "Most of this project is Apache-2.0\n"},
                        {"NOTICE": None}, {"ThirdPartyNotices.txt": "DeepEP uses MIT"}):
            with self.subTest(notices=notices), self.assertRaises(ValueError):
                self.check_wheel(["mccl_ep/__init__.py"], notices=notices)

    def test_generated_and_native_files_are_rejected(self):
        for name in ("mccl_ep/__pycache__/module.pyc", "mccl_ep/module.pyc",
                     "mccl_ep/libmccl.so", "mccl_ep/libmccl.so.2", "mccl_ep/libmccl.a"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.check_wheel(["mccl_ep/__init__.py", name])

    def test_missing_package_is_rejected(self):
        with self.assertRaises(ValueError):
            self.check_wheel(["other/__init__.py"])

    def check_native(self, tag="py3-none-linux_x86_64", machine=62, purelib="false", digest=None):
        library = bytearray(64)
        library[:6] = b"\x7fELF\x02\x01"
        library[18:20] = machine.to_bytes(2, "little")
        manifest = {"artifacts_sha256": {"libmccl_ep.so": digest or hashlib.sha256(library).hexdigest()}}
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / f"mccl_ep-0.1.0-{tag}.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                self.add_notices(archive)
                archive.writestr("mccl_ep/__init__.py", "")
                archive.writestr(MODULE.NATIVE_LIBRARY, library)
                archive.writestr("mccl_ep/lib/manifest.json", json.dumps(manifest))
                archive.writestr("mccl_ep-0.1.0.dist-info/WHEEL",
                                 f"Wheel-Version: 1.0\nRoot-Is-Purelib: {purelib}\nTag: {tag}\n")
            MODULE.verify(wheel, require_native=True)

    def test_native_linux_architectures_are_accepted(self):
        self.check_native()
        self.check_native(tag="py3-none-linux_aarch64", machine=183)

    def test_native_any_or_wrong_architecture_is_rejected(self):
        for kwargs in ({"tag": "py3-none-any"}, {"machine": 183}, {"purelib": "true"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.check_native(**kwargs)

    def test_native_library_must_match_manifest(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.check_native(digest="incorrect")

    def test_release_verifier_requires_native_library(self):
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "source-only.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("mccl_ep/__init__.py", "")
            with self.assertRaisesRegex(ValueError, "missing the bundled"):
                MODULE.verify(wheel, require_native=True)


if __name__ == "__main__":
    unittest.main()
