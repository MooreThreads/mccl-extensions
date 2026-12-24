<!--
This file has been modified by Moore Threads Technology Co., Ltd.
Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
-->

# MCCL Extensions

Moore Threads communication extensions for MUSA GPUs, built against an external
MCCL package with Host and Device APIs.

Project repository: https://github.com/MooreThreads/mccl-extensions

Use the [issue tracker](https://github.com/MooreThreads/mccl-extensions/issues)
for public bug reports and feature proposals.

| Component | Description | Build and usage |
|---|---|---|
| MCCL EP | MoE dispatch/combine, LL and HT, native C API and ctypes Python wheel | [mccl_ep](mccl_ep/README.md) |
| MCCL M2N | Tensor redistribution between process groups | [M2N](mccl_m2n/README.md) |

## Dependencies

Use a matching MUSA toolkit and a complete MCCL package including Device API
headers and `libmccl.so`. The M2N compiler requirement is MUSA 5.3 or newer.
MPI and GoogleTest are needed for the relevant tests and benchmarks.
MCCL and the MUSA toolkit/runtime are external dependencies, not bundled here.

```bash
export MUSA_HOME=/usr/local/musa
export MCCL_ROOT=/path/to/mccl
export MCCL_HOME="$MCCL_ROOT"

# EP library and tests. Use mp_31 for the validated S5000 configuration.
make -C mccl_ep all ep_unit_tests MPI=1 -j8 MCC_GENCODE=--cuda-gpu-arch=mp_31
# M2N library, tests and benchmarks.
make m2n-mccl -j8
make m2n-mccl-tests -j8
make -C mccl_m2n bench -j8
```

Each component installs under `/usr/local/musa` by default; pass `PREFIX` for a
writable alternate prefix. EP provides both native archives and binary wheels;
see its [Python guide](mccl_ep/python/README.md). M2N provides a standalone binary
installation archive and a public C/C++ header. The unified wheel also provides
the `mccl_m2n` ctypes Python API without an mccl4py dependency.

## Release artifacts

The repository release entry point produces one Python wheel and one combined
C API archive:

```bash
python3 -m pip install build 'setuptools>=77'
# The default isolated wheel build also requires python3-venv.
# With build tools preinstalled, use WHEEL_BUILD_FLAGS=--no-isolation.
make package \
  MCCL_ROOT=/path/to/mccl MCCL_HOME=/path/to/mccl \
  MUSA_HOME=/usr/local/musa MCC_GENCODE=--cuda-gpu-arch=mp_31 \
  RELEASE_OUTPUT_DIR="$PWD/dist"
```

The wheel is named `mccl_extensions-<version>-py3-none-linux_<arch>.whl`.
It provides `import mccl_ep` and `import mccl_m2n`, and bundles
`libmccl_ep.so`, `libmccl_m2n.so`, component build manifests and license notices.
MCCL core and MUSA runtimes remain external dependencies. See the
[M2N Python guide](mccl_m2n/python/README.md) for descriptors and examples.
The archive is named `mccl-extensions-capi-<version>.tar.xz`; it contains both
EP and M2N public headers/libraries, metadata, licenses and a top-level
`install.sh`. The default installation prefix is `/usr/local/musa`.
Installing the archive does not require the source tree, Python, Make or a compiler.

```bash
python3 -m pip install dist/mccl_extensions-*.whl
# Or install the C API archive after extracting it:
./install.sh --prefix /usr/local/musa --mccl-prefix /path/to/mccl --musa-prefix /usr/local/musa
```

Build only the wheel with `make wheel`, or only the C API archive with
`make capi-package`. `make ep-wheel` preserves the standalone EP wheel target.
The unified wheel replaces the standalone `mccl_ep` distribution; uninstall an
existing `mccl_ep` wheel before installing it because they share `mccl_ep/` files.
Component versions remain independent of the distribution version:
EP is currently 0.1.0 and M2N is 0.2.0; `RELEASE_VERSION` sets the unified release.

The release framework keeps the two build directories separate and packages
only already-built artifacts. `make wheel` builds the wheel alone and
`make capi-package` builds the combined C API archive alone.

## Compatibility

MCCL M2N lives in the `mccl_m2n/` source directory. Its public
header is `mccl_m2n.h`, exported APIs use `mcclM2n*`/`mcclReshard*`, and runtime
settings use `MCCL_RESHARD_*`. Previous NCCL-named M2N consumers must migrate
and recompile. Neither MUSA component links NVIDIA NCCL or CUDA runtimes.

The standalone NCCL EP, NCCL Python package and NCCL submodule are excluded.
Original upstream copyright and license notices remain in derived sources.
Component-specific tests live under `mccl_ep/tests/` and `mccl_m2n/tests/`;
M2N test builds use an external GoogleTest installation.
M2N benchmarks retain [nlohmann/json](mccl_m2n/third_party/nlohmann/LICENSE.MIT).

## License

This project is licensed under the Apache License, Version 2.0 — see
[LICENSE.txt](LICENSE.txt) for details.
