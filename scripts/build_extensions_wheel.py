# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one binary wheel containing MCCL EP and MCCL M2N from native builds."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile

from package_m2n import release_version, stage as stage_m2n
from verify_wheel_contents import verify

REPOSITORY = Path(__file__).resolve().parents[1]


def literal_assignments(path):
    values = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = value
    return values


def build(ep_build, m2n_build, output, version, no_isolation=False):
    ep_manifest = json.loads((ep_build / "manifest.json").read_text())
    ep_version = (REPOSITORY / "mccl_ep/VERSION").read_text().strip()
    tree = ast.parse((REPOSITORY / "mccl_ep/python/mccl_ep/_version.py").read_text())
    python_version = next(ast.literal_eval(node.value) for node in tree.body
                          if isinstance(node, ast.Assign) and any(
                              isinstance(target, ast.Name) and target.id == "__version__"
                              for target in node.targets))
    if ep_manifest["version"] != ep_version or python_version != ep_version:
        raise ValueError("EP manifest, source and Python versions must match")
    versions = literal_assignments(REPOSITORY / "mccl_m2n/python/mccl_m2n/constants.py")
    if ".".join(str(versions["VERSION_" + part]) for part in ("MAJOR", "MINOR", "PATCH")) != release_version():
        raise ValueError("M2N native and Python release versions must match")
    ep_library = ep_build / "lib/libmccl_ep.so"
    if hashlib.sha256(ep_library.read_bytes()).hexdigest() != ep_manifest["artifacts_sha256"]["libmccl_ep.so"]:
        raise ValueError("EP library does not match its manifest")
    with tempfile.TemporaryDirectory(prefix="mccl-extensions-wheel-") as directory:
        stage = Path(directory) / "source"
        stage.mkdir()
        for name in ("pyproject.toml", "setup.py"):
            shutil.copy2(REPOSITORY / "python" / name, stage / name)
        metadata = (stage / "pyproject.toml").read_text()
        if not version or not all(part.isdigit() for part in version.split(".")) or len(version.split(".")) != 3:
            raise ValueError("Release version must be MAJOR.MINOR.PATCH")
        metadata = metadata.replace('version = "0.1.0"', f'version = "{version}"')
        (stage / "pyproject.toml").write_text(metadata)
        shutil.copy2(REPOSITORY / "README.md", stage / "README.md")
        shutil.copy2(REPOSITORY / "mccl_ep/LICENSE.txt", stage / "LICENSE.txt")
        for name in ("NOTICE", "ThirdPartyNotices.txt"):
            (stage / name).write_text("\n\n".join(
                (REPOSITORY / component / name).read_text()
                for component in ("mccl_ep", "mccl_m2n")))
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "lib")
        for component in ("mccl_ep", "mccl_m2n"):
            shutil.copytree(REPOSITORY / component / "python" / component,
                            stage / component, ignore=ignore)
        m2n = stage_m2n(m2n_build, Path(directory) / "m2n-payload")
        native = stage / "mccl_ep/lib"
        native.mkdir()
        shutil.copy2(ep_library, native / "libmccl_ep.so")
        shutil.copy2(ep_build / "manifest.json", native)
        native = stage / "mccl_m2n/lib"
        native.mkdir()
        shutil.copy2(m2n / "lib/libmccl_m2n.so", native / "libmccl_m2n.so")
        shutil.copy2(m2n / "share/mccl-m2n/manifest.json", native)
        expected = {"x86_64": 62, "aarch64": 183}.get(platform.machine().lower())
        for path in stage.glob("*/lib/*.so"):
            header = path.read_bytes()[:20]
            if (sys.platform != "linux" or expected is None or len(header) < 20
                    or header[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", header, 18)[0] != expected):
                raise ValueError(f"Build on Linux with the same CPU architecture as {path.name}")
        wheels = Path(directory) / "wheels"
        command = [sys.executable, "-m", "build", "--wheel", str(stage), "--outdir", str(wheels)]
        if no_isolation:
            command.append("--no-isolation")
        subprocess.run(command, check=True)
        wheel, = wheels.glob("*.whl")
        verify(wheel, require_native=True, require_m2n=True)
        output.mkdir(parents=True, exist_ok=True)
        destination = output / wheel.name
        shutil.copy2(wheel, destination)
    print(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-build-dir", type=Path, required=True)
    parser.add_argument("--m2n-build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--no-isolation", action="store_true")
    args = parser.parse_args()
    build(args.ep_build_dir.resolve(), args.m2n_build_dir.resolve(), args.output_dir.resolve(),
          args.version, args.no_isolation)
