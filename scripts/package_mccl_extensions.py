#!/usr/bin/env python3
# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build one combined MCCL EP/M2N C API binary archive."""
import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([str(arg) for arg in args], cwd=REPOSITORY, check=True)


def copy_tree(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir() and not item.is_symlink():
            shutil.copytree(item, target, symlinks=True, dirs_exist_ok=True)
        else:
            if target.exists() or target.is_symlink():
                target.unlink()
            shutil.copy2(item, target, follow_symlinks=False)


def stage(ep_build_dir, m2n_build_dir, destination, version):
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Package staging directory must be empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mccl-extensions-components-") as temp:
        temp = Path(temp)
        ep_stage = temp / "mccl-ep"
        m2n_stage = temp / "mccl-m2n"
        run(sys.executable, REPOSITORY / "scripts/package_ep.py",
            "--build-dir", ep_build_dir, "--prefix", ep_stage)
        run(sys.executable, REPOSITORY / "scripts/package_m2n.py",
            "--build-dir", m2n_build_dir, "--stage-dir", m2n_stage)

        components = destination / "components"
        copy_tree(ep_stage, components / "mccl-ep")
        copy_tree(m2n_stage, components / "mccl-m2n")
        share = destination / "share/mccl-extensions"
        share.mkdir(parents=True)
        for name in ("LICENSE.txt", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(REPOSITORY / name, share / name)
        shutil.copy2(REPOSITORY / "README.md", share / "README.md")
        shutil.copy2(REPOSITORY / "scripts/install_mccl_extensions.sh",
                     destination / "install.sh")
        (destination / "install.sh").chmod(0o755)
        manifests = {}
        for component, manifest_path in (
                ("mccl-ep", components / "mccl-ep/share/doc/mccl-ep/manifest.json"),
                ("mccl-m2n", components / "mccl-m2n/share/mccl-m2n/manifest.json")):
            if manifest_path.is_file():
                manifests[component] = json.loads(manifest_path.read_text())
        payload_files = sorted(str(path.relative_to(destination))
                               for path in destination.rglob("*")
                               if path.is_file() or path.is_symlink())
        combined = {
            "format_version": 1,
            "name": "mccl-extensions-capi",
            "version": version,
            "components": manifests,
            "public_headers": ["include/mccl_ep.h", "include/mccl_m2n.h"],
            "component_payloads": payload_files,
            "install_script": "install.sh",
        }
        (share / "manifest.json").write_text(json.dumps(combined, indent=2) + "\n")
        files = sorted(str(path.relative_to(destination)) for path in destination.rglob("*")
                       if path.is_file() or path.is_symlink())
        (share / "install-manifest.txt").write_text("\n".join(files) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-build-dir", type=Path, required=True)
    parser.add_argument("--m2n-build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", default="0.1.0")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = f"mccl-extensions-capi-{args.version}"
    with tempfile.TemporaryDirectory(prefix="mccl-extensions-capi-") as temp:
        payload = stage(args.ep_build_dir.resolve(), args.m2n_build_dir.resolve(),
                        Path(temp) / name, args.version)
        archive = args.output_dir / f"{name}.tar.xz"
        with tarfile.open(archive, "w:xz") as tar:
            tar.add(payload, arcname=name)
    print(archive)


if __name__ == "__main__":
    main()
