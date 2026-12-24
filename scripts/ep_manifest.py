# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from check_ep_dependencies import check


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command_output(arguments, cwd=None):
    result = subprocess.run(arguments, cwd=cwd, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def generate(build_dir, mccl_root, musa_home, arch):
    check(mccl_root, musa_home, build_dir)
    repository = Path(__file__).resolve().parents[1]
    mccl_root = Path(mccl_root).resolve()
    musa_home = Path(musa_home).resolve()
    build_dir = Path(build_dir).resolve()
    library = next(mccl_root / directory / "libmccl.so" for directory in ("lib", "lib64")
                   if (mccl_root / directory / "libmccl.so").is_file())
    header = (mccl_root / "include/mccl.h").read_text()
    version_parts = [re.search(rf"#define\s+MCCL_{part}\s+(\d+)", header) for part in ("MAJOR", "MINOR", "PATCH")]
    version = ".".join(match.group(1) for match in version_parts) if all(version_parts) else "unknown"
    inputs = {}
    for directory in ("mccl_ep", "makefiles", "scripts"):
        for path in sorted((repository / directory).rglob("*")):
            if path.is_file() and not set(path.parts).intersection({"__pycache__", "build", "dist"}) and not any(part.endswith(".egg-info") for part in path.parts) and not path.name.endswith(".pyc"):
                inputs[str(path.relative_to(repository))] = sha256(path)
    try:
        revision = command_output(["git", "rev-parse", "HEAD"], repository)
        dirty = bool(command_output(["git", "status", "--porcelain", "--", "mccl_ep", "makefiles", "scripts"], repository))
    except subprocess.CalledProcessError:
        revision, dirty = "source-archive", None
    manifest = {
        "package": "mccl-ep",
        "version": (repository / "mccl_ep/VERSION").read_text().strip(),
        "ep_git_commit": revision,
        "ep_dirty": dirty,
        "source_files_sha256": inputs,
        "mccl_root": str(mccl_root),
        "mccl_version": version,
        "mccl_lib_sha256": sha256(library),
        "musa_home": str(musa_home),
        "mcc_version": command_output([str(musa_home / "bin/mcc"), "--version"]),
        "gpu_arch": arch,
        "artifacts_sha256": {name: sha256(build_dir / "lib" / name) for name in ("libmccl_ep.so", "libmccl_ep_static.a")},
    }
    baseline = mccl_root / "baseline.json"
    if baseline.is_file():
        manifest["mccl_baseline"] = json.loads(baseline.read_text())
    (build_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--mccl-root", required=True)
    parser.add_argument("--musa-home", required=True)
    parser.add_argument("--arch", required=True)
    options = parser.parse_args()
    generate(options.build_dir, options.mccl_root, options.musa_home, options.arch)
