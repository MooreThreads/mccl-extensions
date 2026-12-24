# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from email.parser import Parser
import hashlib
import json
import re
from pathlib import Path
import struct
import tempfile
import zipfile


NATIVE_LIBRARY = "mccl_ep/lib/libmccl_ep.so"


LICENSE_FILES = ("LICENSE.txt", "NOTICE", "ThirdPartyNotices.txt")


def verify_license_texts(texts):
    """Check the content, not just the existence, of distributed notices."""
    license_text = texts["LICENSE.txt"]
    if ("Apache License" not in license_text or "Version 2.0" not in license_text
            or "END OF TERMS AND CONDITIONS" not in license_text
            or "APPENDIX:" not in license_text
            or not all(re.search(rf"^   {i}\. ", license_text, re.MULTILINE)
                       for i in range(1, 10))):
        raise ValueError("LICENSE.txt must contain the complete Apache-2.0 text and appendix")
    if not all(name in texts["NOTICE"] for name in ("NVIDIA", "DeepSeek", "Moore Threads")):
        raise ValueError("NOTICE must retain EP upstream and Moore Threads attribution")
    third_party = texts["ThirdPartyNotices.txt"]
    if not all(text in third_party for text in (
            "Copyright (c) 2025 DeepSeek", "Permission is hereby granted, free of charge",
            'THE SOFTWARE IS PROVIDED "AS IS"')):
        raise ValueError("ThirdPartyNotices.txt must retain the DeepEP MIT license")


def verify(path, require_native=False, require_m2n=False):
    with zipfile.ZipFile(path) as archive:
        m2n_library = "mccl_m2n/lib/libmccl_m2n.so"
        combined = "mccl_m2n/__init__.py" in archive.namelist()
        if require_m2n and not combined:
            raise ValueError("Missing mccl_m2n Python package")
        if not combined and m2n_library in archive.namelist():
            raise ValueError("M2N library requires its Python package")
        invalid = [name for name in archive.namelist()
                   if "__pycache__" in Path(name).parts
                   or (".so" in Path(name).suffixes and name not in (NATIVE_LIBRARY, m2n_library))
                   or name.endswith((".pyc", ".pyo", ".a"))]
        if invalid:
            raise ValueError(f"Unexpected generated/native files in wheel: {invalid}")
        if "mccl_ep/__init__.py" not in archive.namelist():
            raise ValueError("Missing mccl_ep package")
        native = NATIVE_LIBRARY in archive.namelist()
        if require_native and not native:
            raise ValueError("Release wheel is missing the bundled EP library")
        texts = {}
        for filename in LICENSE_FILES:
            candidates = [name for name in archive.namelist()
                          if name.endswith(".dist-info/licenses/" + filename)]
            if len(candidates) != 1:
                raise ValueError(f"Missing or ambiguous license file: {filename}")
            texts[filename] = archive.read(candidates[0]).decode("utf-8")
        verify_license_texts(texts)
        metadata_files = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise ValueError("Missing or ambiguous METADATA")
        package_metadata = Parser().parsestr(archive.read(metadata_files[0]).decode())
        if combined and package_metadata.get("Name") != "mccl-extensions":
            raise ValueError("Combined wheel must use distribution name mccl-extensions")
        if (package_metadata.get("License-Expression") != "Apache-2.0 AND MIT"
                or set(package_metadata.get_all("License-File", [])) != set(LICENSE_FILES)):
            raise ValueError("Wheel license metadata must declare Apache-2.0 AND MIT and all notices")
        if native:
            wheel_metadata = [name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")]
            if len(wheel_metadata) != 1:
                raise ValueError("Missing or ambiguous WHEEL metadata")
            metadata = Parser().parsestr(archive.read(wheel_metadata[0]).decode())
            library = archive.read(NATIVE_LIBRARY)
            if len(library) < 20 or library[:6] != b"\x7fELF\x02\x01":
                raise ValueError("Bundled EP library is not a little-endian 64-bit ELF file")
            machine = struct.unpack_from("<H", library, 18)[0]
            platform = {62: "linux_x86_64", 183: "linux_aarch64"}.get(machine)
            tag = f"py3-none-{platform}"
            if (platform is None or metadata.get("Root-Is-Purelib", "").lower() != "false"
                    or metadata.get_all("Tag") != [tag]
                    or not Path(path).name.endswith(f"-{tag}.whl")):
                raise ValueError("Native wheel tags must match the ELF CPU architecture and use platlib")
            manifest_name = "mccl_ep/lib/manifest.json"
            if manifest_name not in archive.namelist():
                raise ValueError("Native wheel is missing its build manifest")
            manifest = json.loads(archive.read(manifest_name))
            if hashlib.sha256(library).hexdigest() != manifest["artifacts_sha256"]["libmccl_ep.so"]:
                raise ValueError("Bundled EP library does not match its build manifest")
        if combined or require_m2n:
            if not native or m2n_library not in archive.namelist():
                raise ValueError("Combined wheel must contain both native libraries")
            manifest_name = "mccl_m2n/lib/manifest.json"
            if manifest_name not in archive.namelist():
                raise ValueError("Missing M2N build manifest")
            m2n = archive.read(m2n_library)
            if len(m2n) < 20 or m2n[:6] != b"\x7fELF\x02\x01" or m2n[18:20] != library[18:20]:
                raise ValueError("M2N must be a 64-bit ELF for the same CPU architecture as EP")
            manifest = json.loads(archive.read(manifest_name))
            if hashlib.sha256(m2n).hexdigest() != manifest["library_sha256"]:
                raise ValueError("Bundled M2N library does not match its manifest")
            from package_m2n import inspect_library
            with tempfile.TemporaryDirectory(prefix="mccl-wheel-verify-") as directory:
                candidate = Path(directory) / "libmccl_m2n.so"
                candidate.write_bytes(m2n)
                soname, symbols, needed = inspect_library(candidate, manifest["version"])
                if (soname != manifest["soname"] or symbols != manifest["public_symbols"]
                        or needed != manifest["needed_libraries"]):
                    raise ValueError("M2N ABI does not match its manifest")
            if "MCCL M2N" not in texts["NOTICE"]:
                raise ValueError("Combined wheel is missing M2N attribution")
    print(f"PASS: {'native' if native else 'source-only'} wheel {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--require-m2n", action="store_true")
    options = parser.parse_args()
    verify(options.wheel, options.require_native, options.require_m2n)
