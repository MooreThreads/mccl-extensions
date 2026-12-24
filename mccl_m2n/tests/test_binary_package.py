# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU integration tests for the binary payload installer and public ABI guard."""
import importlib.util
import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("package_m2n", ROOT / "scripts/package_m2n.py")
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


@unittest.skipUnless(all(shutil.which(tool) for tool in ("cc", "nm", "readelf", "bash")),
                     "requires a host C compiler, binutils and Bash")
class BinaryPackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="m2n-payload-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.build = self.root / "build"
        self.build.mkdir()
        self.version = PACKAGE.release_version()
        self.library = self.build / ("libmccl_m2n.so." + self.version)
        source = self.root / "fixture.c"
        source.write_text("\n".join(f"int {symbol}(void) {{ return 0; }}"
                                    for symbol in sorted(PACKAGE.PUBLIC_SYMBOLS)))
        subprocess.run(["cc", "-shared", "-fPIC", str(source),
                        "-Wl,-soname,libmccl_m2n.so." + self.version.split(".")[0],
                        "-o", str(self.library)], check=True)
        self.payload = PACKAGE.stage(self.build, self.root / "payload")
        self.installer = self.payload / "install.sh"
        self.prefix = self.root / "install with spaces"
        self.env = os.environ.copy()
        self.env.pop("DESTDIR", None)

    def run_installer(self, *args, check=True, env=None):
        return subprocess.run([str(self.installer), *args, "--prefix", str(self.prefix)],
                              cwd="/", env=env or self.env, check=check,
                              capture_output=True, text=True)

    def test_binary_payload_install_verify_and_owned_file_uninstall(self):
        # Only package payload is available to the installer; no build artifacts remain.
        shutil.rmtree(self.build)
        self.run_installer("--mccl-prefix", "/opt/mccl-sdk", "--musa-prefix", "/opt/musa")
        self.run_installer("--verify")
        self.assertEqual((self.prefix / "include/mccl_m2n.h").read_bytes(),
                         (ROOT / "mccl_m2n/src/mccl_m2n.h").read_bytes())
        self.assertFalse((self.prefix / "include/nccl_m2n.h").exists())
        self.assertFalse((self.prefix / "include/mccl_m2n/compat").exists())
        self.assertEqual(os.readlink(self.prefix / "lib/libmccl_m2n.so"), "libmccl_m2n.so.0")
        env_file = self.prefix / "share/mccl-m2n/env.sh"
        environment = subprocess.check_output(
            ["bash", "-c", 'unset MCCL_HOME MUSA_HOME; source "$1"; printf "%s\\n" "$MCCL_HOME" "$MUSA_HOME"',
             "bash", str(env_file)], env=self.env, text=True)
        self.assertEqual(environment.splitlines(), ["/opt/mccl-sdk", "/opt/musa"])
        marker = self.prefix / "include/unrelated.h"
        marker.write_text("not owned by M2N")
        self.run_installer("--uninstall")
        self.assertTrue(marker.is_file())
        self.assertFalse((self.prefix / "include/mccl_m2n.h").exists())
        self.assertFalse((self.prefix / "lib/libmccl_m2n.so").is_symlink())

    @unittest.skipUnless(shutil.which("pkg-config"), "requires pkg-config")
    def test_pkg_config_keeps_prefixes_with_spaces_as_single_arguments(self):
        self.run_installer("--mccl-prefix", "/opt/mccl sdk", "--musa-prefix", "/opt/musa sdk")
        flags = subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "mccl-m2n"],
            env=self.env | {"PKG_CONFIG_PATH": str(self.prefix / "lib/pkgconfig")}, text=True)
        args = shlex.split(flags)
        self.assertIn("-I/opt/mccl sdk/include", args)
        self.assertIn("-L/opt/musa sdk/lib", args)
        self.assertEqual(Path(next(x[2:] for x in args if x.startswith("-I")
                                   and str(self.prefix) in x)).resolve(),
                         self.prefix / "include")

    def test_install_does_not_need_python_make_or_compilers(self):
        tool_bin = self.root / "runtime-tools"
        tool_bin.mkdir()
        for tool in ("bash", "dirname", "cp", "mkdir", "grep", "rm", "cat"):
            (tool_bin / tool).symlink_to(shutil.which(tool))
        self.run_installer(env=self.env | {"PATH": str(tool_bin)})
        self.assertTrue((self.prefix / "include/mccl_m2n.h").is_file())
        self.assertTrue((self.prefix / "share/mccl-m2n/env.sh").is_file())

    def test_upgrade_removes_only_obsolete_m2n_owned_headers(self):
        old_header = self.prefix / "include/nccl_m2n.h"
        old_header.parent.mkdir(parents=True)
        old_header.write_text("old NCCL-named facade")
        other = self.prefix / "include/another-project.h"
        other.write_text("not an M2N file")
        manifest = self.prefix / "share/mccl-m2n/install-manifest.txt"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("include/nccl_m2n.h\nshare/mccl-m2n/install-manifest.txt\n")
        self.run_installer()
        self.run_installer("--verify")
        self.assertFalse(old_header.exists())
        self.assertTrue((self.prefix / "include/mccl_m2n.h").is_file())
        self.assertTrue(other.is_file())

    def test_destdir_does_not_leak_staging_root_into_runtime_metadata(self):
        self.prefix = Path("/usr/local/musa")
        env = self.env | {"DESTDIR": str(self.root / "rootfs")}
        self.run_installer(env=env)
        self.run_installer("--verify", env=env)
        installed = self.root / "rootfs/usr/local/musa"
        for name in ("lib/pkgconfig/mccl-m2n.pc", "share/mccl-m2n/env.sh"):
            self.assertNotIn(str(self.root / "rootfs"), (installed / name).read_text())
        self.run_installer("--uninstall", env=env)
        self.assertFalse((installed / "include/mccl_m2n.h").exists())

    def test_dry_run_and_missing_payload_do_not_install(self):
        self.run_installer("--dry-run")
        self.assertFalse(self.prefix.exists())
        (self.payload / "lib" / self.library.name).unlink()
        result = self.run_installer(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incomplete binary package", result.stderr)
        self.assertFalse(self.prefix.exists())

    def test_package_rejects_old_nccl_named_or_extra_exports(self):
        source = self.root / "fixture-old.c"
        source.write_text("int ncclM2nInit(void) { return 0; }")
        subprocess.run(["cc", "-shared", "-fPIC", str(source),
                        "-Wl,-soname,libmccl_m2n.so.0", "-o", str(self.library)], check=True)
        with self.assertRaisesRegex(ValueError, "Unexpected public ABI"):
            PACKAGE.stage(self.build, self.root / "bad-payload")


if __name__ == "__main__":
    unittest.main()
