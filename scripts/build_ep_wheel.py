# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a binary wheel from an existing EP build without modifying the source tree."""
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

from verify_wheel_contents import LICENSE_FILES, verify, verify_license_texts


def build_wheel(build_dir, output_dir, no_isolation=False):
    repository = Path(__file__).resolve().parents[1]
    build_dir, output_dir = Path(build_dir).resolve(), Path(output_dir).resolve()
    library = build_dir / "lib/libmccl_ep.so"
    manifest = json.loads((build_dir / "manifest.json").read_text())
    version = (repository / "mccl_ep/VERSION").read_text().strip()
    tree = ast.parse((repository / "mccl_ep/python/mccl_ep/_version.py").read_text())
    python_version = next(ast.literal_eval(node.value) for node in tree.body
                          if isinstance(node, ast.Assign) and any(
                              isinstance(target, ast.Name) and target.id == "__version__"
                              for target in node.targets))
    if manifest["version"] != version or python_version != version:
        raise ValueError("Native build, Python package, and source versions must match")
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    if digest != manifest["artifacts_sha256"]["libmccl_ep.so"]:
        raise ValueError("EP library does not match its build manifest; regenerate the manifest")
    with library.open("rb") as stream:
        header = stream.read(20)
    if len(header) != 20 or header[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected a little-endian 64-bit ELF EP library")
    machine = struct.unpack_from("<H", header, 18)[0]
    expected_machine = {"x86_64": 62, "aarch64": 183}.get(platform.machine().lower())
    if sys.platform != "linux" or expected_machine is None or machine != expected_machine:
        raise ValueError("Build the wheel on Linux with the same CPU architecture as the EP library")
    output_dir.mkdir(parents=True, exist_ok=True)
    notice_texts = {name: (repository / "mccl_ep" / name).read_text() for name in LICENSE_FILES}
    verify_license_texts(notice_texts)
    # The standalone Python package preserves its corresponding upstream license.
    # Binary wheels carry the native component's notices alongside the native code.
    verify_license_texts({name: (repository / "mccl_ep/python" / name).read_text()
                          for name in LICENSE_FILES})
    with tempfile.TemporaryDirectory(prefix="mccl-ep-wheel-") as directory:
        stage = Path(directory) / "source"
        shutil.copytree(repository / "mccl_ep/python", stage,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.egg-info",
                                                     "build", "dist", "lib"))
        for name, text in notice_texts.items():
            (stage / name).write_text(text)
        native_dir = stage / "mccl_ep/lib"
        native_dir.mkdir()
        shutil.copy2(library, native_dir / "libmccl_ep.so")
        shutil.copy2(build_dir / "manifest.json", native_dir)
        wheels = Path(directory) / "wheels"
        command = [sys.executable, "-m", "build", "--wheel", str(stage), "--outdir", str(wheels)]
        if no_isolation:
            command.append("--no-isolation")
        subprocess.run(command, check=True)
        wheel, = wheels.glob("*.whl")
        verify(wheel, require_native=True)
        destination = output_dir / wheel.name
        shutil.copy2(wheel, destination)
    print(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-isolation", action="store_true",
                        help="Use build tools installed in the current Python environment")
    options = parser.parse_args()
    build_wheel(options.build_dir, options.output_dir, options.no_isolation)
