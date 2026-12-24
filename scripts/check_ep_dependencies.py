# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path


def check(mccl_root, musa_home, build_dir):
    mccl_root = Path(mccl_root).resolve()
    musa_home = Path(musa_home).resolve()
    build_dir = Path(build_dir).resolve()
    if build_dir == mccl_root or mccl_root in build_dir.parents:
        raise ValueError("MCCL_EP_BUILDDIR must be outside the MCCL dependency root")
    for header in ("mccl.h", "mccl_device.h", "mccl_device/core.h"):
        if not (mccl_root / "include" / header).is_file():
            raise ValueError(f"Incomplete MCCL_ROOT: missing include/{header}")
    if not any((mccl_root / directory / "libmccl.so").is_file() for directory in ("lib", "lib64")):
        raise ValueError("Incomplete MCCL_ROOT: missing lib/libmccl.so or lib64/libmccl.so")
    if not (musa_home / "bin/mcc").is_file() or not (musa_home / "include/musa_runtime.h").is_file():
        raise ValueError("MUSA_HOME must contain a complete matching compiler and toolkit")
    if not any((musa_home / directory / "libmusart.so").is_file() for directory in ("lib", "lib64")):
        raise ValueError("MUSA_HOME is missing libmusart.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mccl-root", required=True)
    parser.add_argument("--musa-home", required=True)
    parser.add_argument("--build-dir", required=True)
    arguments = parser.parse_args()
    try:
        check(arguments.mccl_root, arguments.musa_home, arguments.build_dir)
    except ValueError as error:
        parser.exit(1, f"Dependency error: {error}\n")
