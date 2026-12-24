# MCCL M2N

MCCL M2N redistributes tensors between process groups with different sharding or
replication layouts on MUSA GPUs. It links external MCCL and MUSA. The source
directory is `mccl_m2n/`; the supported public API uses MCCL
names and the installed header is `mccl_m2n.h`.

## Build and create a binary package

Requires MUSA 5.3+, C++17, GNU Make, Python 3.10+, binutils, and a matching MCCL
package with Device API headers. MPI is needed for tests/benchmarks. GoogleTest
is an external test dependency. Base MCCL and MUSA are not bundled.

```bash
export MUSA_HOME=/usr/local/musa
export MCCL_HOME=/path/to/mccl
export LD_LIBRARY_PATH="$MCCL_HOME/lib:$MCCL_HOME/lib64:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
make -C mccl_m2n -j8 package MCC_GENCODE=--cuda-gpu-arch=mp_31
```

The archive is `mccl_m2n/build/mccl/pkg/mccl-m2n-0.2.0.tar.xz`. Set `BUILDDIR`
(absolute path) and `PACKAGE_OUTPUT_DIR` as needed. `make m2n-mccl-package` is the
root-level equivalent. `make -C mccl_m2n stage` creates an unpacked payload.
Package generation verifies the public symbols, SONAME, and runtime dependencies.

The archive contains:

```text
mccl-m2n-0.2.0/
  install.sh
  lib/libmccl_m2n.so -> libmccl_m2n.so.0 -> libmccl_m2n.so.0.2.0
  include/mccl_m2n.h
  share/mccl-m2n/{VERSION,manifest.json,install-manifest.txt,install.sh,
                 LICENSE.txt,NOTICE,ThirdPartyNotices.txt,README.md}
```

## Install from the binary package

```bash
tar -xf mccl-m2n-0.2.0.tar.xz
cd mccl-m2n-0.2.0
./install.sh --prefix "$HOME/mccl-m2n" \
  --mccl-prefix /path/to/mccl --musa-prefix /usr/local/musa
./install.sh --verify --prefix "$HOME/mccl-m2n"
source "$HOME/mccl-m2n/share/mccl-m2n/env.sh"
```

The installer copies only package payload files, generates pkg-config/runtime
metadata for the chosen dependency paths, and does not compile or read a source
tree. It requires Bash and standard shell utilities; `--verify` additionally
uses binutils. A compiler and Python are not needed to install. Default prefix
is `/usr/local/musa`; the script never invokes sudo. Use `DESTDIR` for packaging
and `--dry-run` to preview. Dependency headers/libraries must be available to
compile/run consumers. Keep the selected MCCL SDK before the toolkit in the
library search path, since a toolkit may contain another MCCL build.

```bash
DESTDIR="$PWD/rootfs" ./install.sh --prefix /usr/local/musa
./install.sh --uninstall --prefix "$HOME/mccl-m2n"
```

Uninstall removes only paths in the M2N manifest. Upgrading removes obsolete
M2N-owned files such as the old `nccl_m2n.h`, while preserving other projects. An installed copy of the
installer remains under `share/mccl-m2n/install.sh` for verification/uninstallation.
From a source checkout, `make -C mccl_m2n install PREFIX=/absolute/prefix` first
builds and stages the same binary payload, then invokes its installer. Running
the source `install.sh` with `--install` directly is no longer supported.

## Compile a consumer

```cpp
#include <mccl_m2n.h>
int main() {
    mcclM2nHandle_t handle = nullptr;
    if (mcclM2nInit(&handle, nullptr) != mcclSuccess) return 1;
    return mcclM2nFinalize(handle) == mcclSuccess ? 0 : 2;
}
```

```bash
c++ consumer.cpp $(pkg-config --cflags --libs mccl-m2n) -o consumer
```

Only `mcclM2n*`, `mcclReshard` and `mcclReshardWithWindow` are exported as the
public library ABI. Public descriptors are `mcclMesh_t`, `mcclDistTensor_t` and
`mcclM2n*`; macros use `MCCL_M2N_*`. The installed header is a direct MCCL/MUSA
host header, requiring no internal compatibility or Device API headers.
Previous consumers using `ncclM2n*`/`ncclReshard*` or `nccl_m2n.h` must update
names and recompile. No old `nccl*` binary aliases are provided. Struct layouts,
API struct version 2, release version 0.2.0 and SONAME `.so.0` are retained.
The unified `mccl-extensions` wheel includes a pure Python ctypes M2N API and
`libmccl_m2n.so`. Use `import mccl_m2n`; no mccl4py is required. See the
[Python guide](python/README.md) for usage and runtime requirements.

## CMake, tests and benchmarks

CMake delegates to the same Make backend, including the binary package installer:

```bash
cmake -S mccl_m2n -B build/m2n-cmake \
  -DMUSA_HOME="$MUSA_HOME" -DMCCL_HOME="$MCCL_HOME"
cmake --build build/m2n-cmake
cmake --build build/m2n-cmake --target mccl_m2n_package
cmake --install build/m2n-cmake --prefix "$PWD/_install"
make -C mccl_m2n tests -j8
make -C mccl_m2n bench -j8
python3 -m unittest discover -s mccl_m2n/tests -p 'test_*.py' -v
```

The `tests/` and `docs/` links below refer to the source checkout; these developer
files are not included in the binary payload.

Enable `MCCL_M2N_BUILD_TESTS`/`MCCL_M2N_BUILD_BENCH` for CMake test/benchmark
builds. [tests/README.md](tests/README.md) describes GPU test runners.
Runtime controls use `MCCL_RESHARD_*`, including
`MCCL_RESHARD_COPY_ALGORITHM=PACK|DIRECT|PIPE`; update old NCCL-prefixed settings.
Feature gates and MUSA fallback boundaries are in [docs/MCCL_PORT.md](docs/MCCL_PORT.md).
Complete streams before releasing buffers or communicators. Build success is
not a claim of multi-node support or performance validation on every GPU.

## License

[Apache-2.0](LICENSE.txt), with original NVIDIA and Moore Threads notices in
[NOTICE](NOTICE) and individual source files retained. Benchmark JSON parsing
uses [nlohmann/json MIT](third_party/nlohmann/LICENSE.MIT); complete notices are
in [ThirdPartyNotices.txt](ThirdPartyNotices.txt).
