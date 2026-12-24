<!--
Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MCCL M2N contrib extension

This directory ports the upstream NCCL M2N reshard extension to MCCL/MUSA.
The original host and kernel implementation stays in `src/`; a forced-include
compatibility facade in `compat/mccl/include/` provides mechanical NCCL-to-MCCL
and CUDA-to-MUSA mappings plus narrow capability fallbacks.

## Build

Use MUSA 5.3 or newer and a complete prebuilt MCCL package containing the
public headers, Device API headers, and shared library:

```bash
make -f Makefile.mccl MCCL_HOME=/path/to/mccl/package
```

The result is `build/mccl/libmccl_m2n.so`, dynamically linked with MCCL and
the MUSA runtime.

## Backend compatibility

The compatibility headers in `compat/mccl/include/generated/` are the
reviewable source of truth for this contrib snapshot. Capability macros in
`compat/mccl/include/generated/nccl_m2n_capabilities.h` select native paths or
fallbacks; override them with `-D` only after validating the corresponding
runtime behavior.

| Area | Current behavior |
| --- | --- |
| Device PIPE/LSA | Enabled by default; shared-tile unpack uses scalar copies while other copy paths stay vectorized where eligible. |
| Partial-CTA barrier | Software warp-aggregated barrier fallback when the native capability is disabled. |
| TMA-shaped tile copy | Synchronous lane-0 LSU copy fallback; native TMA remains gated. |
| Fenced barrier | Explicit GIN flush before the final barrier when the native capability is disabled. |
| Launch completion | CUDA launch-completion ordering is disabled for MCCL. |
| Device trap | Native MTX trap remains gated; timeout diagnostics print without a device trap on MCCL. |

The original M2N test suite and MCCL/MUSA regression tests are delivered in
`tests/`.

## Tests

The original NVIDIA M2N test sources and parameter matrix are retained under
`tests/`; only their CUDA/NCCL repository Make infrastructure is replaced.
`make -f Makefile.mccl tests MCCL_HOME=/path/to/mccl/package` builds the local and MPI GoogleTest
binaries through the MCCL/MUSA compatibility facade, a test-instrumented plugin,
and the primitive tests. The build image must provide GoogleTest and MPI.
`make -f Makefile.mccl runtime-smoke MCCL_HOME=/path/to/mccl/package` additionally builds the eight-GPU DIRECT and PIPE
runtime-ready binaries. The PIPE regression covers fanout/reuse topology and
requires byte-exact output.
