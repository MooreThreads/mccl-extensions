# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU integration checks for combined payload ownership and binary wheel guards."""
import hashlib
import json
import os
import shlex
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import package_m2n
import package_mccl_extensions
from verify_wheel_contents import verify, LICENSE_FILES


@unittest.skipUnless(all(shutil.which(tool) for tool in ("cc", "nm", "readelf", "bash")),
                     "requires compiler, binutils and Bash")
class ReleasePackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ep, self.m2n = self.root / "ep", self.root / "m2n"
        (self.ep / "lib").mkdir(parents=True)
        self.m2n.mkdir()
        version = package_m2n.release_version()
        self.m2n_library = self.m2n / f"libmccl_m2n.so.{version}"
        source = self.root / "fixture.c"
        source.write_text("\n".join(f"int {symbol}(void) {{ return 0; }}"
                                    for symbol in sorted(package_m2n.PUBLIC_SYMBOLS)))
        subprocess.run(["cc", "-shared", "-fPIC", str(source), "-Wl,-soname,libmccl_m2n.so.0",
                        "-o", str(self.m2n_library)], check=True)
        ep_library = self.ep / "lib/libmccl_ep.so"
        shutil.copy2(self.m2n_library, ep_library)
        (self.ep / "lib/libmccl_ep_static.a").write_bytes(b"fixture")
        sdk = self.root / "sdk"
        (sdk / "lib").mkdir(parents=True)
        for name in ("libmccl.so", "libmusart.so"):
            (sdk / "lib" / name).touch()
        manifest = {"version": "0.1.0", "mccl_root": str(sdk), "musa_home": str(sdk),
                    "artifacts_sha256": {"libmccl_ep.so": hashlib.sha256(ep_library.read_bytes()).hexdigest()}}
        (self.ep / "manifest.json").write_text(json.dumps(manifest))
        self.payload = package_mccl_extensions.stage(self.ep, self.m2n, self.root / "payload", "0.1.0")
        self.prefix = self.root / "sdk with spaces"
        self.env = dict(os.environ)
        self.env.pop("DESTDIR", None)

    def installer(self, *args, env=None):
        return subprocess.run([str(self.payload / "install.sh"), "--prefix", str(self.prefix), *args],
                              cwd="/", env=env or self.env, check=True, capture_output=True, text=True)

    def test_combined_install_upgrade_and_uninstall_preserve_external_sdk(self):
        sentinel = self.prefix / "lib/libmccl.so.2"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("external MCCL")
        self.installer()
        self.installer("--verify")
        self.installer()  # upgrade
        self.installer("--uninstall")
        self.assertEqual(sentinel.read_text(), "external MCCL")
        self.assertFalse((self.prefix / "lib/libmccl_ep.so").exists())
        self.assertFalse((self.prefix / "include/mccl_m2n.h").exists())

    def test_destdir_keeps_runtime_prefix_and_dry_run_does_not_write(self):
        self.installer("--dry-run")
        self.assertFalse(self.prefix.exists())
        self.prefix = Path("/opt/mccl extensions")
        env = self.env | {"DESTDIR": str(self.root / "rootfs")}
        self.installer(env=env)
        self.installer("--verify", env=env)
        installed = self.root / "rootfs/opt/mccl extensions"
        self.assertNotIn(str(self.root), (installed / "lib/pkgconfig/mccl-m2n.pc").read_text())
        self.assertNotIn(str(self.root), (installed / "lib/pkgconfig/mccl-ep.pc").read_text())
        self.installer("--uninstall", env=env)
        self.assertFalse((installed / "include/mccl_ep.h").exists())

    @unittest.skipUnless(shutil.which("pkg-config"), "requires pkg-config")
    def test_both_pkgconfig_files_use_selected_dependency_roots(self):
        self.installer("--mccl-prefix", "/opt/mccl sdk", "--musa-prefix", "/opt/musa sdk")
        for component in ("mccl-ep", "mccl-m2n"):
            output = subprocess.check_output(["pkg-config", "--cflags", "--libs", component], text=True,
                        env=self.env | {"PKG_CONFIG_PATH": str(self.prefix / "lib/pkgconfig")})
            flags = shlex.split(output)
            self.assertIn("-I/opt/mccl sdk/include", flags)
            self.assertIn("-L/opt/musa sdk/lib", flags)

    def wheel(self, changes=None):
        ep = (self.ep / "lib/libmccl_ep.so").read_bytes()
        m2n = self.m2n_library.read_bytes()
        dist = "mccl_extensions-0.1.0.dist-info/"
        files = {
            "mccl_ep/__init__.py": "", "mccl_m2n/__init__.py": "",
            "mccl_ep/lib/libmccl_ep.so": ep, "mccl_m2n/lib/libmccl_m2n.so": m2n,
            "mccl_ep/lib/manifest.json": (self.ep / "manifest.json").read_text(),
            "mccl_m2n/lib/manifest.json": (self.payload / "components/mccl-m2n/share/mccl-m2n/manifest.json").read_text(),
            dist + "METADATA": "Metadata-Version: 2.4\nName: mccl-extensions\nVersion: 0.1.0\nLicense-Expression: Apache-2.0 AND MIT\n"
                               + "".join(f"License-File: {name}\n" for name in LICENSE_FILES),
            dist + "WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-linux_x86_64\n",
        }
        for name in LICENSE_FILES:
            text = (ROOT / "mccl_ep" / name).read_text()
            if name == "NOTICE":
                text += (ROOT / "mccl_m2n/NOTICE").read_text()
            files[dist + "licenses/" + name] = text
        files.update(changes or {})
        wheel = self.root / "mccl_extensions-0.1.0-py3-none-linux_x86_64.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, content in files.items():
                if content is not None:
                    archive.writestr(name, content)
        return wheel

    @unittest.skipUnless(os.uname().machine == "x86_64", "fixture tag is x86_64")
    def test_complete_combined_wheel_and_missing_or_corrupted_m2n(self):
        verify(self.wheel(), require_native=True, require_m2n=True)
        for changes in ({"mccl_m2n/__init__.py": None},
                        {"mccl_m2n/lib/libmccl_m2n.so": None},
                        {"mccl_m2n/lib/manifest.json": None},
                        {"mccl_m2n/lib/libmccl_m2n.so": b"corrupt"},
                        {"mccl_m2n/lib/libmccl.so.2": b"unwanted dependency"}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                verify(self.wheel(changes), require_native=True, require_m2n=True)


if __name__ == "__main__":
    unittest.main()
