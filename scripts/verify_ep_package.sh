#!/usr/bin/env bash
# Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${MCCL_ROOT:?Set MCCL_ROOT to an external MCCL package}"
: "${MCCL_EP_BUILDDIR:?Set MCCL_EP_BUILDDIR to the EP build output}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
BUILD_SYSTEM="${BUILD_SYSTEM:-make}"
WORK="$(mktemp -d "${MCCL_EP_BUILDDIR}/package-check.XXXXXX")"
PREFIX="${WORK}/installed"
if [[ "${BUILD_SYSTEM}" == cmake ]]; then
  cmake --install "${MCCL_EP_BUILDDIR}" --prefix "${PREFIX}"
  cpack --config "${MCCL_EP_BUILDDIR}/CPackConfig.cmake" -B "${WORK}/cpack"
  ARCHIVES=("${WORK}/cpack/"*.tar.xz)
  ARCHIVE="${ARCHIVES[0]}"
else
  make -C "${ROOT}/mccl_ep" install package MCCL_EP_BUILDDIR="${MCCL_EP_BUILDDIR}" MCCL_ROOT="${MCCL_ROOT}" MUSA_HOME="${MUSA_HOME}" PREFIX="${PREFIX}"
  read -r VERSION < "${ROOT}/mccl_ep/VERSION"
  ARCHIVE="${MCCL_EP_BUILDDIR}/pkg/mccl-ep-${VERSION}.tar.xz"
fi
mkdir "${WORK}/archive"
tar -xJf "${ARCHIVE}" --strip-components=1 -C "${WORK}/archive"
bash "${WORK}/archive/install.sh" --prefix "${WORK}/archive-installed"
for DIRECTORY in include lib share; do
  diff -r --no-dereference "${PREFIX}/${DIRECTORY}" "${WORK}/archive-installed/${DIRECTORY}"
done
mv "${PREFIX}" "${WORK}/relocated"
PREFIX="${WORK}/relocated"
test ! -e "${PREFIX}/include/common.hpp"
test "$(readlink "${PREFIX}/lib/libmccl_ep.so")" = libmccl_ep.so.0
readelf -dW "${PREFIX}/lib/libmccl_ep.so" 2>/dev/null > "${WORK}/dynamic.txt"
grep -q 'SONAME.*libmccl_ep.so.0' "${WORK}/dynamic.txt"
if grep -Eq '\((RUNPATH|RPATH)\)' "${WORK}/dynamic.txt"; then
  echo "Unexpected embedded runtime path" >&2
  exit 1
fi
python3 - "${PREFIX}" "${WORK}/api-symbols.json" <<'PY'
import json
from pathlib import Path
import re
import subprocess
import sys

prefix = Path(sys.argv[1])
header = (prefix / "include/mccl_ep.h").read_text()
expected = set(re.findall(r"mcclResult_t\s+(mcclEp\w+)\s*\(", header))
symbols = subprocess.check_output(
    ["nm", "-D", "--defined-only", str(prefix / "lib/libmccl_ep.so")], text=True)
exported = {line.split()[-1].split("@")[0] for line in symbols.splitlines() if line.split()}
missing = expected - exported
if not expected or missing:
    raise SystemExit(f"Invalid public C API exports: missing={sorted(missing)}")
Path(sys.argv[2]).write_text(json.dumps({"public_api": sorted(expected)}, indent=2) + "\n")
print(f"PASS: all {len(expected)} public C API functions are exported")
PY
export LD_LIBRARY_PATH="${PREFIX}/lib:${MCCL_ROOT}/lib:${MCCL_ROOT}/lib64:${MUSA_HOME}/lib:${MUSA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
for KIND in shared static; do
  STATIC=OFF
  [[ "${KIND}" != static ]] || STATIC=ON
  cmake -S "${ROOT}/mccl_ep/tests/package_consumer" -B "${WORK}/consumer-${KIND}" -DCMAKE_PREFIX_PATH="${PREFIX}" -DMCCL_ROOT="${MCCL_ROOT}" -DMUSA_HOME="${MUSA_HOME}" -DMCCL_EP_CONSUMER_STATIC="${STATIC}"
  cmake --build "${WORK}/consumer-${KIND}" -j2
  "${WORK}/consumer-${KIND}/mccl_ep_package_smoke"
done
PKG_CONFIG_PATH="${PREFIX}/lib/pkgconfig" pkg-config --cflags --libs mccl-ep > "${WORK}/pkgconfig.txt"
read -ra PACKAGE_FLAGS < "${WORK}/pkgconfig.txt"
"${CXX:-c++}" "${ROOT}/mccl_ep/tests/package_consumer/main.cpp" "${PACKAGE_FLAGS[@]}" -o "${WORK}/pkgconfig-consumer"
"${WORK}/pkgconfig-consumer"
python3 -m venv "${WORK}/venv"
mkdir "${WORK}/python-source"
cp "${ROOT}/mccl_ep/python/"{pyproject.toml,setup.py,README.md,LICENSE.txt,NOTICE,ThirdPartyNotices.txt} "${WORK}/python-source/"
cp "${ROOT}/mccl_ep/"{LICENSE.txt,NOTICE,ThirdPartyNotices.txt} "${WORK}/python-source/"
cp -a "${ROOT}/mccl_ep/python/mccl_ep" "${WORK}/python-source/"
python3 -m build --wheel "${WORK}/python-source" --outdir "${WORK}/wheels"
python3 "${ROOT}/scripts/verify_wheel_contents.py" "${WORK}"/wheels/*.whl
"${WORK}/venv/bin/python" -m pip install --no-deps "${WORK}"/wheels/*.whl
MCCL_EP_ROOT="${PREFIX}" MCCL_ROOT="${MCCL_ROOT}" "${WORK}/venv/bin/python" - <<'PY'
import os
from pathlib import Path
import tempfile

from mccl_ep import MCCLLibrary

library = MCCLLibrary()
print("EP:", library.so_file, "core:", library._mccl_base_lib_path,
      "EP version:", library.mcclEpGetVersion(), "MCCL version:", library.mcclGetVersion())
assert library.ep_available
assert library.mcclEpGetVersion() > 0
assert all(part.isdigit() for part in library.mcclGetVersion().split("."))
assert MCCLLibrary().lib is library.lib
original_core_override = os.environ.get("MCCL_LIBRARY")
with tempfile.TemporaryDirectory() as directory:
    alternate_core = Path(directory) / "libmccl.so"
    alternate_core.touch()
    os.environ["MCCL_LIBRARY"] = str(alternate_core)
    try:
        MCCLLibrary()
    except RuntimeError as error:
        assert "Cannot switch base MCCL" in str(error), str(error)
    else:
        raise AssertionError("Cached EP ignored the explicitly changed core library")
    finally:
        if original_core_override is None:
            del os.environ["MCCL_LIBRARY"]
        else:
            os.environ["MCCL_LIBRARY"] = original_core_override
assert MCCLLibrary().lib is library.lib
print("PASS: cached EP rejects switching core dependency without loading it")
PY
python3 "${ROOT}/scripts/build_ep_wheel.py" --build-dir "${MCCL_EP_BUILDDIR}" --output-dir "${WORK}/native-wheels"
"${WORK}/venv/bin/python" -m pip install --no-deps --force-reinstall "${WORK}"/native-wheels/*.whl
env -u MCCL_EP_LIBRARY -u MCCL_EP_ROOT -u MCCL_EP_BUILDDIR -u MCCL_HOME \
  MCCL_ROOT="${MCCL_ROOT}" "${WORK}/venv/bin/python" - <<'PY'
from pathlib import Path
import mccl_ep
from mccl_ep import MCCLLibrary

library = MCCLLibrary()
expected = Path(mccl_ep.__file__).resolve().parent / "lib/libmccl_ep.so"
assert Path(library.so_file).resolve() == expected
assert library.ep_available
assert library.mcclEpGetVersion() > 0
print("PASS: installed binary wheel loads bundled EP:", library.so_file,
      "EP version:", library.mcclEpGetVersion(), "MCCL:", library.mcclGetVersion())
PY
printf 'PASS: archive installer parity, relocated shared/static consumers, SONAME, pkg-config, source-only and native wheel loading\nArtifacts: %s\n' "${WORK}"
