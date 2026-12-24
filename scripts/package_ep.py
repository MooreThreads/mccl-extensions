# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from verify_wheel_contents import LICENSE_FILES, verify_license_texts


def install(build_dir, prefix):
    repository = Path(__file__).resolve().parents[1]
    verify_license_texts({name: (repository / "mccl_ep" / name).read_text()
                          for name in LICENSE_FILES})
    build_dir, prefix = Path(build_dir), Path(prefix)
    manifest = json.loads((build_dir / "manifest.json").read_text())
    version = manifest["version"]
    library_dir = prefix / "lib"
    include_dir = prefix / "include"
    config_dir = library_dir / "cmake/MCCLEP"
    pkgconfig_dir = library_dir / "pkgconfig"
    doc_dir = prefix / "share/doc/mccl-ep"
    for directory in (library_dir, include_dir, config_dir, pkgconfig_dir, doc_dir):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(build_dir / "lib/libmccl_ep.so", library_dir / f"libmccl_ep.so.{version}")
    shutil.copy2(build_dir / "lib/libmccl_ep_static.a", library_dir)
    for name, destination in ((f"libmccl_ep.so.{version.split('.')[0]}", f"libmccl_ep.so.{version}"),
                              ("libmccl_ep.so", f"libmccl_ep.so.{version.split('.')[0]}")):
        path = library_dir / name
        path.unlink(missing_ok=True)
        path.symlink_to(destination)
    shutil.copy2(repository / "mccl_ep/include/mccl_ep.h", include_dir)
    values = {"MCCL_EP_VERSION": version, "CMAKE_INSTALL_LIBDIR": "lib", "CMAKE_INSTALL_INCLUDEDIR": "include",
              "MCCL_ROOT": manifest["mccl_root"], "MUSA_HOME": manifest["musa_home"]}
    for root_key, library, output_key in (("mccl_root", "libmccl.so", "MCCL_LIB_SUBDIR"),
                                          ("musa_home", "libmusart.so", "MUSA_LIB_SUBDIR")):
        values[output_key] = next(directory for directory in ("lib", "lib64")
                                  if (Path(manifest[root_key]) / directory / library).is_file())
    for source, destination in (("cmake/MCCLEPConfig.cmake.in", config_dir / "MCCLEPConfig.cmake"),
                                ("cmake/MCCLEPConfigVersion.cmake.in", config_dir / "MCCLEPConfigVersion.cmake"),
                                ("pkg/mccl-ep.pc.in", pkgconfig_dir / "mccl-ep.pc")):
        text = (repository / "mccl_ep" / source).read_text()
        for key, value in values.items():
            text = text.replace(f"@{key}@", value)
        destination.write_text(text)
    for source in ("mccl_ep/README.md", "mccl_ep/RELEASE.md", "mccl_ep/LICENSE.txt",
                   "mccl_ep/NOTICE", "THIRD_PARTY_NOTICES.md", "mccl_ep/ThirdPartyNotices.txt"):
        shutil.copy2(repository / source, doc_dir)
    shutil.copy2(build_dir / "manifest.json", doc_dir)
    shutil.copy2(repository / "mccl_ep/pkg/install.sh", prefix / "install.sh")
    (prefix / "install.sh").chmod(0o755)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prefix")
    group.add_argument("--output-dir")
    options = parser.parse_args()
    if options.prefix:
        install(options.build_dir, options.prefix)
        return
    version = json.loads((Path(options.build_dir) / "manifest.json").read_text())["version"]
    name = f"mccl-ep-{version}"
    output = Path(options.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mccl-ep-package-") as staging:
        root = Path(staging) / name
        install(options.build_dir, root)
        archive_path = output / f"{name}.tar.xz"
        with tarfile.open(archive_path, "w:xz") as archive:
            archive.add(root, arcname=name)
    print(archive_path)


if __name__ == "__main__":
    main()
