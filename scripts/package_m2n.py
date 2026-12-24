#!/usr/bin/env python3
# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage or archive a self-contained MCCL M2N binary installation package."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
COMPONENT = REPOSITORY / "mccl_m2n"
PUBLIC_SYMBOLS = {
    "mcclM2nInit", "mcclM2nFinalize", "mcclM2nGetLastError",
    "mcclM2nGroupStart", "mcclM2nGroupEnd", "mcclM2nGroupAbort",
    "mcclReshard", "mcclReshardWithWindow",
}


def release_version():
    header = (COMPONENT / "src/mccl_m2n.h").read_text()
    return ".".join(re.search(rf"^#define MCCL_M2N_{part} (\d+)$", header,
                              re.MULTILINE).group(1)
                    for part in ("MAJOR", "MINOR", "PATCH"))


def inspect_library(library, version):
    dynamic = subprocess.check_output(["readelf", "-d", str(library)], text=True)
    soname = "libmccl_m2n.so." + version.split(".")[0]
    if f"[{soname}]" not in dynamic:
        raise ValueError(f"Expected SONAME {soname}: {library}")
    if re.search(r"lib(?:nccl|cudart)\.so", dynamic):
        raise ValueError("MCCL M2N must not depend on NVIDIA NCCL/CUDA runtimes")
    output = subprocess.check_output(["nm", "-D", "--defined-only", str(library)], text=True)
    symbols = {line.split()[-1].split("@")[0] for line in output.splitlines()
               if len(line.split()) >= 3 and line.split()[-2].upper() != "A"}
    if symbols != PUBLIC_SYMBOLS:
        raise ValueError(f"Unexpected public ABI; missing={PUBLIC_SYMBOLS - symbols}, "
                         f"extra={symbols - PUBLIC_SYMBOLS}")
    return soname, sorted(symbols), re.findall(r"NEEDED.*?\[(.*?)\]", dynamic)


def stage(build_dir, destination):
    version = release_version()
    library = build_dir / f"libmccl_m2n.so.{version}"
    if not library.is_file():
        raise FileNotFoundError(f"Missing {library}; build MCCL M2N first")
    soname, symbols, needed = inspect_library(library, version)
    if destination.exists() and any(destination.iterdir()):
        manifest = destination / "share/mccl-m2n/manifest.json"
        if not manifest.is_file() or json.loads(manifest.read_text()).get("name") != "mccl-m2n":
            raise ValueError(f"Refusing to replace a non-package directory: {destination}")
        # Only a previously generated M2N package directory may be replaced.
        shutil.rmtree(destination)
    lib = destination / "lib"
    include = destination / "include"
    share = destination / "share/mccl-m2n"
    for directory in (lib, include, share):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(library, lib / library.name)
    (lib / soname).symlink_to(library.name)
    (lib / "libmccl_m2n.so").symlink_to(soname)
    shutil.copy2(COMPONENT / "src/mccl_m2n.h", include / "mccl_m2n.h")
    for name in ("README.md", "LICENSE.txt", "NOTICE", "ThirdPartyNotices.txt"):
        shutil.copy2(COMPONENT / name, share / name)
    for directory in (destination, share):
        shutil.copy2(COMPONENT / "install.sh", directory / "install.sh")
    (share / "VERSION").write_text(version + "\n")
    manifest = {
        "format_version": 1, "name": "mccl-m2n", "version": version,
        "soname": soname, "public_header": "include/mccl_m2n.h",
        "public_symbols": symbols, "needed_libraries": needed,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }
    (share / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    owned = sorted(str(path.relative_to(destination)) for directory in (lib, include, share)
                   for path in directory.rglob("*") if path.is_file() or path.is_symlink())
    owned += ["lib/pkgconfig/mccl-m2n.pc", "share/mccl-m2n/env.sh",
              "share/mccl-m2n/install-manifest.txt"]
    (share / "install-manifest.txt").write_text("\n".join(sorted(set(owned))) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--stage-dir", type=Path)
    target.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    build = args.build_dir.resolve()
    if args.stage_dir:
        destination = args.stage_dir.resolve()
        # Never erase the source tree, build root or one of their ancestors.
        if REPOSITORY.is_relative_to(destination) or build.is_relative_to(destination):
            parser.error("The package directory must not contain the source/build root")
        print(stage(build, destination))
    else:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        name = "mccl-m2n-" + release_version()
        with tempfile.TemporaryDirectory(prefix="mccl-m2n-package-") as directory:
            payload = stage(build, Path(directory) / name)
            archive = output / (name + ".tar.xz")
            with tarfile.open(archive, "w:xz") as tar:
                tar.add(payload, arcname=name)
        print(archive)


if __name__ == "__main__":
    main()
