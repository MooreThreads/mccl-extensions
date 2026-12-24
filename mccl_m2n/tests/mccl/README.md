<!--
Copyright (c) 2026-2026, Moore Threads Technology Co., Ltd. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MCCL/MUSA compatibility unit tests

Build the MCCL/MUSA tests with:

```bash
make -f Makefile.mccl tests MCCL_HOME=/path/to/mccl/package
make -f Makefile.mccl runtime-smoke MCCL_HOME=/path/to/mccl/package
```

The first command builds the local and MPI GoogleTest binaries together with
the primitive tests described below. The runtime-smoke target also builds the
eight-GPU DIRECT and PIPE runtime checks plus the LSA pointer and shared-vector
address-space A/B programs. GoogleTest and MPI must be available at build time.

Set a bounded MUSA execution timeout for every runtime test. A broken barrier or
release/acquire handshake can otherwise leave a kernel resident indefinitely.
All binaries in this directory exit with a nonzero status on failure.

## Barriers

`barrier_sync_subset_test` executes the MUSA `__barrier_sync_count(id, count)`
builtin with the thread layouts used by M2N's DIRECT and PIPE staging kernels.
It checks repeated named-barrier reuse, shared-memory visibility, excluded-thread
progress, and four independent two-warp barriers. The optional argument selects
one case: `cta-control`, `direct-type1`, `pipe-pack-unpack`, `direct-type6`, or
`all` (the default).

`subset_barrier_software_test` validates the correctness-first fallback selected
while `M2N_MCCL_CAP_SUBSET_BARRIER=0`. Each barrier ID owns a shared arrival
counter and generation word. Because a per-thread publish/poll branch can
self-deadlock under lockstep SIMT execution, arrivals are aggregated by warp:
all participating threads fence and synchronize their warp, then only lane 0
does the atomic arrival and generation poll. The last warp leader resets the
counter before publishing the next generation.

The native PTX and MUSA `__barrier_sync_count` branches remain guarded by the
native capability. The software fallback contract is limited to the complete,
32-thread-aligned warp groups used by M2N and is not a performance-equivalent
implementation of the hardware barrier.

## Acquire/release atomic mapping

`memory_order_atomic_test` exercises the generated `musa::atomic_ref` facade
for the four PTX operations used by M2N. The optional argument selects one case:
`device`, `system-local`, `system-peer`, or `all` (the default). The `device`
case runs a repeated producer/consumer handshake across two warps on one GPU.
`system-local` uses the system-scope facade on one GPU. `system-peer` places
the state on GPU 0 and runs the consumer on GPU 1 through peer access; it
reports `SKIP` if the machine cannot provide that topology.

The peer case must use asynchronous host launches; forcing
`MUSA_LAUNCH_BLOCKING=1` waits for the producer before the consumer is
submitted and creates a test-induced deadlock.

## TMA-shaped LSU tile-copy fallback

`tma_lsu_contract_test` exercises the MCCL compatibility facade used by the
production `staging_tma_*` wrappers. Producer lane 0 performs a synchronous
global-to-shared LSU copy and publishes software completion; a consumer in a
different warp waits for completion and copies the tile to the result. The test
reuses two shared-memory slots for 257 iterations and covers both aligned and
unaligned tail sizes. It validates functional completion and CTA visibility,
not TMA overlap or throughput.

## PIPE memory-order + TMA/LSU kernel contract

`pipe_memory_tma_integration_test` composes the two primitive mappings into a
bounded GPU-kernel PIPE. Its flow-control calls use the same production
`st_release_gpu` / `ld_acquire_gpu` wrapper names as `staging_primitives.cuh`.
It runs one mocked remote-producer warp, one generator control warp, and the
production-sized 16-warp/512-thread unpack group. The producer publishes a
two-slot global staging ring with the generated device-scope release/acquire
facade. The control lane pulls each tile through the TMA-shaped LSU compatibility
facade, publishes a two-entry shared queue, and does not release input credit
until all unpack workers complete the logical chunk.

The test covers 65 logical chunks, three tiles per chunk (two aligned 4096-byte
tiles plus a 1001-byte tail), 195 queue entries, repeated double-buffer reuse,
contiguous output, and a 73-byte-inner/96-byte-pitch strided unpack. The strided
padding remains poisoned and is checked to catch overwrite errors.

This is a kernel-contract integration test, not a real `mcclReshard` E2E. It
mocks the remote LSA leader with a producer warp and a global-memory ring; it
does not create an MCCL communicator or call `ncclGetLsaPointer`. It validates
the software partial-CTA barrier together with memory ordering, tile-copy
completion, queue/credit protocol, double-buffer reuse, and unpack results,
while leaving the real kernel and LSA/MCCL integration to the runtime smoke
tests.

## Runtime smoke and address-space checks

`runtime_ready_direct_smoke` and `runtime_ready_pipe_smoke` exercise the
production plugin with eight local GPU ranks. The PIPE regression covers
fanout/reuse topology and requires byte-exact output. The compatibility layer
uses scalar copies only for the PIPE shared-to-global unpack; other vector-copy
paths remain vectorized where eligible.

`shared_vector_address_space_ab` runs the vectorized copy path with `global` or
`shared` source storage to check both address spaces. It does not replace the
full PIPE regression because the production compilation context differs from the
standalone copy helper.

`runtime_ready_mccl_lsa_pointer_ab` checks MCCL LSA peer and offset pointer
mapping across the communicator.
