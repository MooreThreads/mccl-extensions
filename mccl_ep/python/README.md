# MCCL EP Python bindings

The Python interface uses ctypes directly and does not depend on mccl4py or
nccl4py. Binary wheels bundle `libmccl_ep.so`; the matching core MCCL and MUSA
runtime remain external dependencies. Torch is optional for low-level loading
and is needed for the Torch/SGLang integration paths.

Install a release wheel with:

```bash
python3 -m pip install /path/to/mccl_ep-0.1.0-py3-none-linux_x86_64.whl
export MCCL_ROOT=/path/to/installed/mccl
export MUSA_HOME=/usr/local/musa
export LD_LIBRARY_PATH="$MCCL_ROOT/lib:$MCCL_ROOT/lib64:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
python3 -c 'from mccl_ep import MCCLLibrary; lib=MCCLLibrary(); print(lib.so_file, lib.mcclEpGetVersion(), lib.mcclGetVersion())'
```

No EP prefix is needed for the binary wheel: it loads the library from
`site-packages/mccl_ep/lib/`. The wheel does not install into `/usr/local/musa`.
The native archive remains available for C/C++ headers, static libraries, and
system-wide installation.

For development, `pip install ./mccl_ep/python` installs the source-only ctypes
interface and uses an external EP library. This keeps `import mccl_ep` and keeps the `mccl_ep` import path.

```bash
export MCCL_EP_ROOT=/path/to/installed/ep
export MCCL_ROOT=/path/to/installed/mccl
export MUSA_HOME=/path/to/musa
export LD_LIBRARY_PATH="$MCCL_EP_ROOT/lib:$MCCL_ROOT/lib:$MUSA_HOME/lib:${LD_LIBRARY_PATH:-}"
python3 -c 'from mccl_ep import MCCLLibrary; library=MCCLLibrary(); print(library.mcclEpGetVersion(), library.mcclGetVersion())'
```

## Library discovery

EP lookup priority: explicit `MCCL_EP_LIBRARY` file, `MCCL_EP_ROOT`,
`MCCL_EP_BUILDDIR`, legacy `MCCL_HOME` EP library, the bundled wheel library,
then the system EP library.
The prefix variables support `lib/` and `lib64/` and SONAME links.

Core lookup priority: explicit `MCCL_LIBRARY` file, `MCCL_ROOT`, legacy
`MCCL_HOME`, the EP library's directory, then the system core library.
An explicitly configured missing library/prefix is an error, not a reason to
silently pick an unrelated system library. A Python process cannot switch its
already-loaded base MCCL library to a different path.

`MCCL_EP_ALLOW_LEGACY_COMBINED=1` explicitly enables historical combined
`MCCL_HOME/lib/libmccl.so` installations that exported EP symbols. It is off by
default so an ordinary core-only MCCL library is not mistaken for an EP build.

The EP and core prefixes may differ. `LD_PRELOAD` is not required just to load
these bindings; PyTorch communicator interoperability still requires PyTorch to
use a matching MCCL/runtime, configured before importing Torch if necessary.
Torch is optional for basic library loading and version queries. MUSA-enabled
Torch/torch_musa are needed for the framework and SGLang integration paths.

## Development and tests

Build the release wheel from an existing native build (Make or CMake):

```bash
python3 -m pip install build 'setuptools>=77' wheel
python3 scripts/build_ep_wheel.py \
  --build-dir /absolute/path/to/ep-build \
  --output-dir /absolute/path/to/wheels
# Offline build with the required build tools already installed:
# Add --no-isolation to the command above.
```

The build directory must contain `lib/libmccl_ep.so` and `manifest.json` with
matching version and library hash. Make's `wheel` target generates these first.
The script stages Python files and the library in a temporary copy, leaving the
source tree untouched. It builds on Linux for the same CPU architecture as the
library, producing a `py3-none-linux_x86_64` or `py3-none-linux_aarch64` wheel.
These are platform wheels for compatible deployment environments, not audited
manylinux wheels. GPU architecture and dependency details are retained in the
bundled build manifest; Python wheel tags do not encode the MUSA GPU target.

Run CPU tests, or build a source-only development wheel:

```bash
python3 -m unittest discover -s mccl_ep/tests -p 'test_*.py' -v
python3 -m build --wheel mccl_ep/python
```

The CPU tests check independent roots, explicit overrides, lib64, strict errors,
legacy discovery, bundled loading precedence, and dependency/output separation.
Package validation loads both the source-only and binary wheels against an
external core MCCL dependency.

Apache-2.0. Original attribution and the full MIT/other third-party notices are
retained in `LICENSE.txt` and `ThirdPartyNotices.txt`.

## License and repository boundary

This package is maintained in mccl-extensions, separately from MCCL core.
The ctypes wrappers use Apache-2.0 and the bundled EP library contains
Apache-2.0 and DeepEP-derived MIT portions. `Apache-2.0 AND MIT` in wheel
metadata describes the combined distribution. Each wheel, including a
source-only wheel, carries LICENSE.txt, NOTICE and ThirdPartyNotices.txt.
The same three files are distributed with native EP packages.
MCCL core and MUSA are external dependencies, not included in the wheel.
