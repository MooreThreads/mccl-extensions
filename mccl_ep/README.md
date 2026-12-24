<!--
This file has been modified by Moore Threads Technology Co., Ltd.
Modifications for MCCL Extensions are Copyright (c) 2026-2026 Moore Threads Technology Co., Ltd.
-->

# MCCL EP: standalone MUSA expert parallelism

## Dependencies and configuration

Use one external MCCL package containing `include/mccl.h`, `mccl_device.h`,
`mccl_device/` and `lib/libmccl.so` (or `lib64`). The headers and shared library
must match; mixing individual headers from another source tree is unsupported.
No source-tree header override or automatic MCCL build is used.

| Variable | Meaning | Default |
| --- | --- | --- |
| `MCCL_ROOT` | External MCCL dependency prefix | `/usr/local/musa` |
| `MUSA_HOME` | Matching mcc compiler, headers and runtime | `/usr/local/musa` |
| `MCCL_EP_BUILDDIR` | EP output, independent of MCCL | `<extensions>/build/mccl_ep` for Make; CMake binary directory for CMake |
| `MCC_GENCODE` | Make GPU architecture switches | `--cuda-gpu-arch=mp_31` |
| `MCCL_EP_GPU_ARCH` | CMake GPU architecture | `mp_31` |

Make accepts `MCCL_HOME` as a legacy alias for the core prefix and
`BUILDDIR` as an output alias. Prefer the three canonical variables above.
`libmusart`, the MUSA driver, C++17, Python 3.9+ build tools and Make are needed.
CMake additionally needs CMake 3.18+ and Ninja. MPI/OpenMPI is needed for
tests/benchmarks, not for a library-only Make build. MUPTI is optional and is
neither linked nor initialized by the default benchmark.
Supported source architecture checks accept mp_22+; hardware validation is
reported per architecture, not inferred from compilation. The generated
`manifest.json` records the source revision, dependency and compiler versions,
GPU architecture, and source/artifact hashes for the package.

## Make

Run from the extensions repository root:

```bash
export MCCL_ROOT=/path/to/mccl-package
export MUSA_HOME=/path/to/musa-toolkit
export MCCL_EP_BUILDDIR="$PWD/build/mccl_ep"
make -C mccl_ep -j4
make -C mccl_ep all ep_unit_tests MPI=1 -j4
make -C mccl_ep install PREFIX=/path/to/ep-prefix
make -C mccl_ep package
# Also build a Python wheel containing the EP shared library:
# Requires Python's build package and setuptools>=77.
make -C mccl_ep wheel
```

The library-only build does not require MPI. `make clean` removes EP outputs,
not the MCCL dependency. Only `mccl_ep.h` is installed publicly; `common.hpp`
and kernel headers remain private.

For development, `_MCCL_EP_LSA_TEAM_SIZE_MIN`, `_MCCL_EP_LSA_TEAM_SIZE_MAX`
and `_MCCL_EP_NUM_LSA_TEAMS_LIST` can restrict instantiation. Release validation
uses the full defaults (4..32, counts 1/2/3/4/8). Optional device experiment
flags remain available via `MCCL_EP_EXTRA_MTMUFLAGS`, including
`-DMCCL_EP_HT_DIRECT_BLOCK_SIZE=128`.

## HT zero-copy token buffers

For single-node HT, flat layout and BF16, run `ep_bench --algorithm ht
--ht-zero-copy` to skip staging the dispatch token output and the combine
token input. This does not remove routing, metadata or expert computation.
Without the option the benchmark uses independent allocations as before.

Call `mcclEpEnableHTZeroCopy(handle, &dispatch_output, &combine_input,
&capacity_rows)` on **every rank** before the first dispatch, with the group
idle. This enables reuse barriers for the entire group until its destruction.
Do not enable it on only some ranks. The returned pointers are distinct,
group-owned device allocations: never free them or pass an offset pointer.
Use `mcclEpTensorAlloc` for contiguous BF16 descriptors of shape
`[received_rows, hidden]`, then set their `data` fields to the returned
pointers. `capacity_rows` is an upper bound, not the current receive count.
After updating routing, query `mcclEpHandleGetNumRecvTokens` again and
adjust the descriptors. The pointers remain valid for the group's lifetime.

Use `dispatch_output` as `mcclEpDispatchOutputs_t.tokens->data`, read it
directly in the expert operation and write the expert result directly into
`combine_input`, used as `mcclEpCombineInputs_t.tokens->data`. Serialize all
handles using the group on one stream (or supply equivalent event dependencies).
Finish reading the dispatch buffer before the next dispatch; do not overwrite
the combine buffer until the prior combine completes on the stream. Synchronize
before destroying the group. Applications requiring overlapping iterations
should retain separate storage instead.

## CMake

```bash
cmake -G Ninja -S mccl_ep -B build/cmake-ep \
  -DMCCL_ROOT="$MCCL_ROOT" -DMUSA_HOME="$MUSA_HOME" \
  -DMCCL_EP_GPU_ARCH=mp_31 -DMCCL_EP_BUILD_TESTS=ON
cmake --build build/cmake-ep -j4
cmake --install build/cmake-ep --prefix /path/to/ep-prefix
cpack --config build/cmake-ep/CPackConfig.cmake -G TXZ
```

Make and CMake use the same version, public headers, SONAME, CMake config and
pkg-config templates. The shared library is versioned with SONAME
`libmccl_ep.so.0`; the static library is `libmccl_ep_static.a`. Neither shared
library embeds a build-tree RPATH. Packages contain a manifest with source and
library fingerprints, compiler version, dependency version and GPU architecture.

The archive's `install.sh`, Make install, and fresh CMake configurations default
to `/usr/local/musa`, matching MCCL. To install an extracted archive:

```bash
sudo bash install.sh --install
# Override the default when needed:
bash install.sh --install --prefix /path/to/ep-prefix
```

Make accepts `PREFIX=...`; CMake accepts `-DCMAKE_INSTALL_PREFIX=...` at configure
time or `cmake --install ... --prefix ...`. Existing CMake caches retain their
configured prefix. Make `DESTDIR` and CMake's `DESTDIR` environment variable can
stage installation without writing to the system prefix.

An installed consumer needs no MUSA CMake language module:

```cmake
find_package(MCCLEP CONFIG REQUIRED)
target_link_libraries(your_application PRIVATE MCCLEP::MCCLEP)
```

Pass `-DCMAKE_PREFIX_PATH=/path/to/ep-prefix -DMCCL_ROOT=... -DMUSA_HOME=...`.
For static linkage use `MCCLEP::mccl_ep_static`. With pkg-config, external
prefixes can be overridden using `--define-variable=mccl_root=...` and
`--define-variable=musa_home=...`.

## Runtime and tests

```bash
export LD_LIBRARY_PATH="$MCCL_EP_BUILDDIR/lib:$MCCL_ROOT/lib:$MCCL_ROOT/lib64:$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
bash mccl_ep/tests/run_tests.sh 8
NP=8 ALGORITHM=ll TOKENS=128 HIDDEN=7168 bash scripts/run_ep_perf.sh
NP=8 ALGORITHM=ht TOKENS=128 HIDDEN=7168 bash scripts/run_ep_perf.sh
```

LL supports expert-major and rank-major forward layouts. Rank-major dispatch
outputs tokens `[ranks, max_dispatch_tokens_per_rank, hidden]`, int32 local
expert indices and float weights `[ranks, max_dispatch_tokens_per_rank, topk]`,
and int32 source counters `[ranks]`. FP8 scales have row-major shape
`[ranks, max_dispatch_tokens_per_rank, hidden / 128]`. Only counter-valid slots
are defined. The adapter gathers routing metadata and converts the native
expert transport using handle-owned scratch storage; its extra communication,
memory and conversion costs are included in dispatch/combine timing.
Rank-major combine takes the caller's weighted local expert reduction, then
sums each destination rank's contribution once. Dispatch must finish before
combine; updating routing invalidates this state until the next dispatch.
The caller must keep tensor payloads alive until stream completion.

HT `max_recv_tokens_per_rank` must cover expert-major expansion, including
alignment padding. The dense communication row bound remains
`ranks * max_dispatch_tokens_per_rank`; the combine staging budget also honors
an explicitly larger receive capacity. Updates may shrink top-k and restore it
up to the handle's initial top-k capacity; larger updates return an error.

The runner retains per-suite logs, applies an external timeout and stops at the
first failure so driver health can be checked before more GPU work. Reserve the
GPUs before running. For cross-node execution supply the MPI hosts/network and
GIN/RDMA configuration appropriate for the installed MCCL baseline; a local
pass does not prove cross-node readiness.

The output-layout and handle-map fixtures encode a fixed four-rank/eight-expert
topology, so the runner always launches those two suites with four ranks. The
remaining four suites use the requested GPU count (at least four). The LL/HT
`ep_test` and benchmarks use their separately requested MPI rank count; an
eight-GPU runner invocation does not imply that the fixed-layout fixtures were
validated with eight ranks.

Ordinary benchmarks use MUSA events. Kernel-only sampling requires both an
explicit build option (`MCCL_EP_ENABLE_MUPTI=1` for Make, or
`-DMCCL_EP_ENABLE_MUPTI=ON` for CMake) and the runtime flag `--kernel-timing`.
`--profile` controls a separate profiler-range pass; it does not enable MUPTI.
Do not enable sampling on a host with blocked trace-discovery ioctls.
An external timeout cannot reap a task
blocked in uninterruptible driver sleep.

To check a built and installed package, including prefix relocation, shared and
static CMake consumers, Python wheel loading and SONAME:

```bash
BUILD_SYSTEM=make bash scripts/verify_ep_package.sh
```

For a CMake build set `BUILD_SYSTEM=cmake` and `MCCL_EP_BUILDDIR` to its binary
directory. EP unit and package tests are under `mccl_ep/tests/`.

## Python

Binary wheels contain the ctypes interface, `libmccl_ep.so`, and the native
build manifest. They do not depend on mccl4py; core MCCL and MUSA remain external.
Use `make -C mccl_ep wheel` after configuring the dependencies above, or the
standalone `scripts/build_ep_wheel.py` with an existing Make/CMake build.
Wheels install the EP library inside the Python environment; the archive and
Make/CMake installation continue to use the system prefix. See the
[Python guide](python/README.md) for release builds and runtime configuration.

```bash
python3 -m pip install ./mccl_ep/python
export MCCL_EP_ROOT=/path/to/ep-prefix
export MCCL_ROOT=/path/to/mccl-package
python3 -c 'from mccl_ep import MCCLLibrary; print(MCCLLibrary().mcclEpGetVersion())'
```

The source-only wheel contains Python bindings and notices; the release binary
wheel also contains libmccl_ep.so. Neither bundles MCCL core or MUSA.
See [Python library discovery](python/README.md). The optional SGLang adapter is
preserved in `python/mccl_ep/sglang_dispatcher.py`; integrating or validating a
specific SGLang checkout is separate from the standalone library acceptance.

## C API reference

The following reference is retained from the source checkout. C API declarations
and LL/HT implementations are unchanged; see `include/mccl_ep.h` for the exact
versioned declarations and `RELEASE.md` for limitations.

# Core Concepts

## Key Data Structures

### `mcclNDTensor_t` - Opaque Multi-dimensional Tensor Handle

An opaque handle that encapsulates tensor metadata and data layout information.
Tensors are created with `mcclEpTensorCreate` and accessed through getter functions.
Pass `data=nullptr` for library-managed memory, or a non-null pointer for user-managed memory.

```c
typedef struct mcclNDTensor* mcclNDTensor_t;

// Access tensor properties:
mcclEpTensorGetData(tensor, &data);          // Get data pointer
mcclEpTensorGetSizes(tensor, &sizes, &ndim); // Get dimensions
```

### `mcclEpGroup_t` - EP Group Configuration

Created from an MCCL communicator, manages the distributed EP configuration across all ranks in the group:

```c
typedef struct {
    unsigned int version;           // Structure version (set to 1)
    mcclEpAlgorithm_t algorithm;   // HT or LL mode
    unsigned int num_experts;       // Total experts across all ranks
    unsigned int max_tokens_per_rank;  // Max tokens per rank
    unsigned int token_size_bytes;  // Maximum token size
    unsigned int rdma_buffer_size;  // RDMA buffer size (0=auto)
    unsigned int num_qp_per_rank;   // Queue pairs per rank (0=auto)
    unsigned int num_channels;      // Channels per rank (0=auto)
} mcclEpGroupConfig_t;
```

### `mcclEpHandle_t` - Operation Handle

Maintains state for a sequence of related MoE operations, i.e. dispatch and combine pairs for forward and (optionally) backward passes. The handle encapsulates routing metadata and communication buffers.

## Algorithm-related configurations

**High Throughput (HT)**:
- Output tokens must have 2D format: `[num_recv_tokens x hidden]` where `num_recv_tokens = num_ranks * max_tokens_per_rank`
- Supports dynamic `max_tokens_per_rank` (set to `MCCL_EP_AUTO`)

**Low Latency (LL)**:
- Output tokens must have 3D format: `[num_experts x max_tokens x hidden]`
- Expert-major data layout for efficient expert processing
- Supports `send_only` parameter to enable computation/communication overlapping
- Does not support dynamic `max_tokens_per_rank` detection

## Custom Allocators

The API supports custom memory allocators for custom buffer management. This enables integration with memory pools, custom allocation strategies, or framework-specific allocators.

### Function Signatures

```c
typedef musaError_t (*mcclEpAllocFn_t)(void** ptr, size_t size);
typedef musaError_t (*mcclEpFreeFn_t)(void* ptr);
```

Allocators must match the `musaMalloc`/`musaFree` signatures and return `musaSuccess` on success.

### Example

```c
// Custom allocator using a memory pool
musaError_t my_alloc(void** ptr, size_t size) {
    *ptr = myMemoryPool.allocate(size);
    return (*ptr != nullptr) ? musaSuccess : musaErrorMemoryAllocation;
}

musaError_t my_free(void* ptr) {
    myMemoryPool.deallocate(ptr);
    return musaSuccess;
}

// Pass to mcclEpCreateGroup
mcclEpCreateGroup(&ep_group, comm, &config, stream, my_alloc, my_free);
```

If `NULL` is passed for both allocator functions, the default `musaMalloc`/`musaFree` are used.


## API Reference

### Group Management

#### `mcclEpCreateGroup()`

```c
// Create an EP group from an MCCL communicator
//   This call is collective and must be invoked by all ranks in the group.
//
// Arguments:
//   ep_group   - [OUT] Pointer to newly created EP group
//   comm       - [IN]  Existing MCCL communicator
//   config     - [IN]  Pointer to EP configuration structure
//   stream     - [IN]  MUSA stream
//   alloc_fn   - [IN]  Optional custom allocator function (NULL for default musaMalloc)
//   free_fn    - [IN]  Optional custom free function (NULL for default musaFree)
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpCreateGroup(
    mcclEpGroup_t* ep_group,
    mcclComm_t comm,
    const mcclEpGroupConfig_t* config,
    musaStream_t stream,
    mcclEpAllocFn_t alloc_fn,
    mcclEpFreeFn_t free_fn
);
```

#### `mcclEpGroupDestroy()`

```c
// Destroy an EP group and release associated resources.
//
// Arguments:
//   ep_group     - [IN]  EP group to destroy
//   stream       - [IN]  MUSA stream on which the group is being destroyed
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpGroupDestroy(
    mcclEpGroup_t ep_group,
    musaStream_t stream
);
```

### Tensor Management

#### `mcclEpTensorCreate()`

```c
// Create a tensor with the given dimensions and data type.
//   Contiguous in memory (strides set to 1 for all dimensions).
//
//   data = nullptr : memory is allocated using the EP group's allocator (freed on destroy).
//   data != nullptr: wraps the user-provided pointer (NOT freed on destroy).
//
// Arguments:
//   ep_group     - [IN]  EP group to create the tensor for
//   tensor       - [OUT] Pointer to the newly created tensor
//   ndim         - [IN]  Number of dimensions
//   datatype     - [IN]  Data type
//   tag          - [IN]  Tensor identification tag
//   data         - [IN]  nullptr = library allocates, non-null = user-managed pointer
//   size0..size4 - [IN]  Dimension sizes
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpTensorCreate(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t* tensor,
    unsigned int ndim,
    mcclDataType_t datatype,
    mcclEpTensorTag_t tag,
    void* data,
    unsigned int size0,
    unsigned int size1 = 1,
    unsigned int size2 = 1,
    unsigned int size3 = 1,
    unsigned int size4 = 1
);
```

#### `mcclEpTensorDestroy()`

```c
// Destroy a tensor and free its handle.
//   If the tensor owns its data (created with data=nullptr), the data is freed
//   using the group's allocator. Otherwise only the handle is freed.
//
// Arguments:
//   ep_group     - [IN]  EP group the tensor belongs to
//   tensor       - [IN]  Tensor handle to destroy
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpTensorDestroy(
    mcclEpGroup_t ep_group,
    mcclNDTensor_t tensor
);
```

#### Tensor Accessors

```c
// Get data pointer
mcclResult_t mcclEpTensorGetData(mcclNDTensor_t tensor, void** data);

// Get sizes and dimensions
mcclResult_t mcclEpTensorGetSizes(mcclNDTensor_t tensor, const unsigned int** sizes, unsigned int* ndim);
```

### Handle Management

#### `mcclEpCreateHandle()`

```c
// Create and initialize an EP handle.
//   Performs dispatch setup and (in HT mode only) metadata exchange.
//   This call is collective and must be invoked by all ranks in the group.
//
// Arguments:
//   handle              - [OUT] Pointer to newly created and initialized EP handle
//   ep_group            - [IN]  A valid EP group
//   topk_idx            - [IN]  Tensor holding top-K expert indices (routing information)
//   local_tensors       - [IN/OUT, optional] Array of pointers to local tensors.
//                         HT: accepts optional RECV_EXPERT_COUNTER tensor (1D, mcclInt32, size=num_local_experts)
//                         with tag MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST (pinned+mapped) or _DEVICE.
//                         Required when max_tokens_per_rank is MCCL_EP_AUTO.
//                         LL mode: does not accept local tensors (num_local_tensors must be 0).
//   num_local_tensors   - [IN]  Number of local tensors.
//   config              - [IN]  Reserved for future options (should be set to NULL)
//   stream              - [IN]  MUSA stream
//   use_fp8             - [IN]  Enable FP8 for dispatch (default: false)
//
// Notes:
//   - If max_tokens_per_rank in mcclEpGroupConfig_t was set to MCCL_EP_AUTO,
//     this call may block as the host allocates memory for the actual number
//     of received tokens.
//   - The config argument is reserved; must be set to NULL for now.
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpCreateHandle(
    mcclEpHandle_t* handle,
    mcclEpGroup_t ep_group,
    mcclNDTensor_t topk_idx,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    const mcclEpHandleConfig_t* config,  // Reserved, should be set to NULL
    musaStream_t stream,
    bool use_fp8 = false
);
```

#### `mcclEpHandleDestroy()`

```c
// Destroy an EP handle and release all associated resources.
//
// Arguments:
//   handle         - [IN]  EP handle to destroy
//
// Returns: mcclResult_t error code

mcclResult_t mcclEpHandleDestroy(
    mcclEpHandle_t handle
);
```

#### `mcclEpHandleGetNumRecvTokens()` (HT mode only)

```c
// Query the number of received tokens that will be received after a call to EP dispatch (HT mode only).
//
// Arguments:
//   handle           - [IN]   A valid EP handle.
//   num_recv_tokens  - [OUT]  Pointer to int, will be set to the actual number of tokens expected to be received on this rank
//
// Notes:
//   - This API is only supported in HIGH_THROUGHPUT (HT) mode.
//
// Returns:
//   mcclResult_t error code (e.g., mcclInvalidArgument if called in LL mode)

mcclResult_t mcclEpHandleGetNumRecvTokens(
    mcclEpHandle_t handle,
    unsigned int* num_recv_tokens
);
```

### Communication Operations

#### `mcclEpDispatch()`

Perform EP dispatch: send tokens to experts according to routing decisions.

```c
// Perform EP dispatch
//   * Sends tokens and metadata to the experts according to routing decisions.
//   * This call is collective and must be invoked by all ranks in the group.
//   * All tensors are tagged using tags with `MCCL_EP_TENSOR_TAG` prefix
//     to indicate the types of tensor (i.e., tokens, topK indices, weights, etc.)
//
// Arguments:
//   handle        - [IN,OUT] EP handle
//   inputs        - [IN]     Array of pointers to input tensors;
//                            all must be 2D [num_tokens x data_size].
//                            The number of tokens must be equal across all tensors, but data_size may vary.
//                            Tensors are used to describe distinct pieces of data exchanged with experts.
//                            Must include token tensor (MCCL_EP_TENSOR_TAG_TOKENS) and
//                            (depending on the algorithm) may optionally be extended with metadata tensors
//                            (i.e., topK indices, weights, scales, etc.).
//   num_inputs    - [IN]     Number of input tensors
//   outputs       - [IN,OUT] Array of pointers to preallocated output tensors, provided in the same order
//                            as input tensors;
//                            If the datatypes of input and output token tensors are diffent,
//                            then the additional output tensor for scaling factors must be supplied (MCCL_EP_TENSOR_TAG_SCALES).
//
//                            Scaling will be applied during the collective and the output tensor will be scaled.
//                            For HT: the dimensions of output tensors are [num_recv_tokens x data_size] (2D),
//                                    where num_recv_tokens = num_ranks * max_tokens_per_rank.
//                            For LL: the dimensions of output tensors are
//                                    [local_experts x num_recv_tokens x data_size] (3D, expert-major).
//                                    The dimensions of the scaling factors tensor are:
//                                    [local_experts x num_recv_tokens x (hidden / 128)] (3D, mcclFloat32)
//                                    where num_recv_tokens = num_ranks * max_tokens_per_rank.
//   num_outputs   - [IN]     Number of output tensors (equal to num_inputs plus number of scaling tensors)
//   local_tensors - [IN,OUT] Array of pointers to preallocated tensors, with information that is local to the rank.
//                            LL mode: accepts 1 optional local tensor:
//                                    NUM_TOKENS_PER_EXPERTS: [OUT] a 1D tensor of unsigned int [num_experts]
//                                    that contains the number of tokens received by each expert on this rank.
//   num_local_tensors - [IN] Number of local tensors.
//   send_only     - [IN]     If true, the dispatch kernel will only initiate data transfers and
//                            release GPU resources before the data is received.
//                            When set, a blocking `mcclEpComplete` call must be used to complete the operation.
//                            Not supported in HT mode.
//                            Note that the output tensors must be preallocated even when send_only is set.
//   config        - [IN]     Dispatch configuration.
//   stream        - [IN]     MUSA stream. If mcclEpDispatch is called on a different stream than the stream used in
//                            `mcclEpCreateHandle`,
//                            it is the responsibility of the user to synchronize between streams to ensure correctness.
//
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpDispatch(
    mcclEpHandle_t handle,
    const mcclNDTensor_t* inputs,
    unsigned int num_inputs,
    const mcclNDTensor_t* outputs,
    unsigned int num_outputs,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    unsigned int send_only,
    const mcclEpDispatchConfig_t* config,
    musaStream_t stream
);
```

#### `mcclEpCombine()`

Perform EP combine: gather expert outputs and return in original token order.

```c
// Perform EP combine
//   * Gathers outputs from experts and returns them to their source in original token order.
//   * This call is collective and must be invoked by all ranks in the group.
//   * All tensors are tagged using tags with `MCCL_EP_TENSOR_TAG` prefix
//     to indicate the types of tensor (i.e., tokens, topK indices, weights, etc.)
//   This call is collective and must be invoked by all ranks in the group.
//
// Arguments:
//   handle           - [IN,OUT] EP handle that was used for `mcclEpDispatch()` operation
//   inputs           - [IN]     Array of pointers to input tensors, each containing expert outputs.
//                               For HT: inputs are [num_recv_tokens x data_size] (2D),
//                                       where num_recv_tokens = num_ranks * max_tokens_per_rank.
//                               For LL: inputs are [local_experts x num_recv_tokens x data_size] (3D, expert-major),
//                                       where num_recv_tokens = num_ranks * max_tokens_per_rank.
//   num_inputs       - [IN]     Number of input tensors
//   outputs          - [IN,OUT] Array of pointers to preallocated output nd tensors, same number & order as inputs.
//                               All must be 2D [num_tokens x data_size]; tokens and metadata are restored to original order.
//   num_outputs      - [IN]     Number of output tensors (must equal num_inputs)
//   local_tensors    - [IN,OUT] Array of pointers to preallocated tensors, with information that is local to the rank.
//                               LL mode: accepts 1 optional local tensor:
//                                       TOP_K_WEIGHTS - IN [num_tokens x top_k] - top-k weights for each token.
//   num_local_tensors - [IN]    Number of local tensors.
//   send_only        - [IN]     If true, the combine will only initiate data transfers and immediately
//                               release GPU resources (without waiting for the data to be received).
//                               When set, a blocking `mcclEpComplete()` must be used to complete the operation.
//                               Note:
//                                 - Supported for LL mode only.
//                                 - The output tensors must still be preallocated even when send_only is set.
//   config           - [IN]     Reserved for future options (must be NULL).
//   stream           - [IN]     MUSA stream. If `mcclEpCombine()` is called on a different stream than the stream
//                               used in `mcclEpCreateHandle()`, it is the responsibility of the user to synchronize
//                               between streams to ensure correctness.
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpCombine(
    mcclEpHandle_t handle,
    const mcclNDTensor_t* inputs,
    unsigned int num_inputs,
    const mcclNDTensor_t* outputs,
    unsigned int num_outputs,
    const mcclNDTensor_t* local_tensors,
    unsigned int num_local_tensors,
    unsigned int send_only,
    const mcclEpCombineConfig_t* config,
    musaStream_t stream
);
```

#### `mcclEpComplete()` (LL mode only)

```c
// Continues a staged EP operation to completion.
//   * This should be called after a prior `mcclEpDispatch()` or `mcclEpCombine()` call with `send_only` flag set.
//
// Arguments:
//   handle     - [IN,OUT] EP handle used in the preceding staged operation
//   config     - [IN]     Reserved for future options (must be NULL).
//   stream     - [IN]     MUSA stream
//
// Notes:
//   - If `mcclEpComplete()` is called on a different stream than the operation initiation call
//     (i.e., `mcclEpDispatch()` or `mcclEpCombine()`), it is the responsibility of the user to
//     synchronize between streams to ensure correctness.
//   - Only LL mode is supported.
//
// Returns:
//   mcclResult_t error code

mcclResult_t mcclEpComplete(
    mcclEpHandle_t handle,
    const mcclEpCompleteConfig_t* config,
    musaStream_t stream
);
```

# Execution Modes

Both `mcclEpDispatch()` and `mcclEpCombine()` operations support synchronous and staged semantics.

## Synchronous Mode (Default)

Corresponds to a synchronous version of an operation where GPU resources are allocated during the whole operation execution
including the time to wait for the data to be received. This mode doesn't allow for
computation/communication overlap.

```c
int send_only = false;
mcclEpDispatch(handle, inputs, num_inputs, outputs, num_outputs,
                NULL, 0, send_only, NULL, stream);
// Dispatch is complete when this returns
```

## Staged Mode (Low Latency Only)

In this mode, the operation is split into the send and receive phases enabling computation computation/communication overlap:
  * The operation is invoked with `send_only = true` flag
  * In this case, after all data transfers are initiated, the corresponding GPU resources are released
  * This enables an application to utilize all avaialble GPU resources for computation while offloaded data transfers are performed.
  * To complete the operation, the `mcclEpComplete()` primitive is used.

This mode is particularly beneficial for inference with multiple micro-batches.

```c
// Stage 1: Post send requests without waiting for completion
int send_only = true;
mcclEpDispatch(handle, inputs, num_inputs, outputs, num_outputs,
                NULL, 0, send_only, NULL, stream);
// Returns after initiating the operations

// Stage 2: Continue other computations...

// Stage 3: Wait for actual completion
mcclEpCompleteConfig_t continue_config;
mcclEpComplete(handle, &continue_config, stream);
// Now all data is actually sent/received
```

# Usage Examples

> **Note:** For a complete working example, see `ep_test.cu` which demonstrates both LL and HT modes with all API calls.

## Example 1: High Throughput Mode - Forward and Backward Pass

```c
#include "mccl.h"
#include "mccl_ep.h"
#include "musa_runtime.h"

// Initialize MCCL communicator
mcclComm_t comm;
mcclCommInitRank(&comm, nRanks, id, myRank);

musaStream_t stream;
musaStreamCreate(&stream);

unsigned int top_k = 8;
unsigned int hidden = 4096;

// Configure for High Throughput mode
mcclEpGroupConfig_t config;
config.version = 1;
config.algorithm = MCCL_EP_ALGO_HIGH_THROUGHPUT;
config.num_experts = 256;
config.max_tokens_per_rank = 4;  // Or MCCL_EP_AUTO for dynamic sizing
config.token_size_bytes = hidden * 2;  // bfloat16
config.rdma_buffer_size = MCCL_EP_AUTO;     // Auto-size
config.num_qp_per_rank = MCCL_EP_AUTO;      // Auto-size
config.num_channels = MCCL_EP_AUTO;         // Auto-size

mcclEpGroup_t ep_group;
mcclEpCreateGroup(&ep_group, comm, &config, stream, my_alloc, my_free);

mcclNDTensor_t topk_idx;
mcclEpTensorCreate(ep_group, &topk_idx, 2, mcclInt64,
                    MCCL_EP_TENSOR_TAG_TOPK_IDX,
                    nullptr, num_tokens, top_k);

// Create recv_expert_counter local tensor for mcclEpCreateHandle (optional, for HT mode)
// This tensor will receive the number of tokens per expert after metadata exchange
mcclNDTensor_t recv_expert_counter = nullptr;
mcclNDTensor_t local_tensors[1] = {nullptr};
unsigned int num_local_tensors = 0;
if (config.max_tokens_per_rank == MCCL_EP_AUTO) {
    void* recv_counter_data;
    musaHostAlloc(&recv_counter_data, num_local_experts * sizeof(int), musaHostAllocMapped);
    mcclEpTensorCreate(ep_group, &recv_expert_counter, 1, mcclInt32,
                        MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_HOST,
                        recv_counter_data, num_local_experts);
    local_tensors[0] = recv_expert_counter;
    num_local_tensors = 1;
}

// Create EP handle (can be reused for forward and backward)
mcclEpHandle_t handle;
mcclEpCreateHandle(&handle, ep_group, topk_idx, local_tensors, num_local_tensors, NULL, stream);

// max_tokens_per_rank is the per-rank dispatch count.
// num_recv_tokens is the max tokens this rank can receive (nRanks * max_tokens_per_rank).
unsigned int num_recv_tokens;
if (config.max_tokens_per_rank == MCCL_EP_AUTO) {
    mcclEpHandleGetNumRecvTokens(handle, &num_recv_tokens);
} else {
    num_recv_tokens = config.max_tokens_per_rank * nRanks;
}

// === FORWARD PASS ===

// Create input tensors (HT mode uses 3 inputs)
mcclNDTensor_t input_tokens;
mcclEpTensorCreate(ep_group, &input_tokens, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t topk_weights;
mcclEpTensorCreate(ep_group, &topk_weights, 2, mcclFloat32,
                    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
                    nullptr, num_tokens, top_k);

mcclNDTensor_t forward_inputs[3] = {input_tokens, topk_weights, topk_idx};

// Create output tensors (HT mode: 3 outputs, all 2D)
mcclNDTensor_t output_tokens;
mcclEpTensorCreate(ep_group, &output_tokens, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_recv_tokens, hidden);

mcclNDTensor_t recv_topk_weights;
mcclEpTensorCreate(ep_group, &recv_topk_weights, 2, mcclFloat32,
                    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
                    nullptr, num_recv_tokens, top_k);

mcclNDTensor_t recv_topk_idx;
mcclEpTensorCreate(ep_group, &recv_topk_idx, 2, mcclInt64,
                    MCCL_EP_TENSOR_TAG_TOPK_IDX,
                    nullptr, num_recv_tokens, top_k);

mcclNDTensor_t forward_outputs[3] = {output_tokens, recv_topk_weights, recv_topk_idx};

// Local tensors for dispatch
unsigned int num_local_experts = config.num_experts / nRanks;
mcclNDTensor_t tokens_per_expert;
mcclEpTensorCreate(ep_group, &tokens_per_expert, 1, mcclInt32,
                    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE,
                    nullptr, num_local_experts);

mcclNDTensor_t dispatch_local_tensors[1] = {tokens_per_expert};

// Dispatch tokens to experts
mcclEpDispatchConfig_t dispatch_config;
mcclEpDispatch(handle, forward_inputs, 3, forward_outputs, 3,
                dispatch_local_tensors, 1, 0, &dispatch_config, stream);

// Expert forward computation
// ... process output_tokens using tokens_per_expert counts ...

// Create expert output tensor
mcclNDTensor_t expert_outputs;
mcclEpTensorCreate(ep_group, &expert_outputs, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_recv_tokens, hidden);

mcclNDTensor_t combined_output;
mcclEpTensorCreate(ep_group, &combined_output, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t combine_inputs[1] = {expert_outputs};
mcclNDTensor_t combine_outputs[1] = {combined_output};

mcclEpCombine(handle, combine_inputs, 1, combine_outputs, 1,
               nullptr, 0, 0, nullptr, stream);

// === BACKWARD PASS ===
// Use the same handle - routing information is reused

mcclNDTensor_t backward_dispatch_inputs[1] = {grad_combined};
mcclNDTensor_t backward_dispatch_outputs[1] = {grad_at_experts};

mcclEpDispatch(handle, backward_dispatch_inputs, 1, backward_dispatch_outputs, 1,
                nullptr, 0, 0, &dispatch_config, stream);

// Expert backward computation
// ... compute gradients for each expert ...

// Combine gradients
mcclNDTensor_t backward_combine_inputs[2] = {grad_expert_outputs, combine_topk_weights_input};
mcclNDTensor_t backward_combine_outputs[2] = {grad_tokens, combine_topk_weights_output};

mcclEpCombine(handle, backward_combine_inputs, 2, backward_combine_outputs, 2,
               nullptr, 0, 0, nullptr, stream);

// Cleanup
mcclEpHandleDestroy(handle);
mcclEpGroupDestroy(ep_group, stream);
mcclCommDestroy(comm);
musaStreamDestroy(stream);
```

## Example 2: Low Latency Mode - Forward Pass

```c
#include "mccl.h"
#include "mccl_ep.h"
#include "musa_runtime.h"

// Initialize MCCL communicator
mcclComm_t comm;
mcclCommInitRank(&comm, nRanks, id, myRank);

musaStream_t stream;
musaStreamCreate(&stream);

unsigned int top_k = 8;
unsigned int hidden = 4096;
unsigned int num_local_experts = config.num_experts / nRanks;

// Configure for Low Latency mode
mcclEpGroupConfig_t config;
config.version = 1;
config.algorithm = MCCL_EP_ALGO_LOW_LATENCY;
config.num_experts = 256;
config.max_tokens_per_rank = 128;  // Must be set for LL mode
config.token_size_bytes = hidden * 2;  // bfloat16
config.rdma_buffer_size = MCCL_EP_AUTO;     // Auto-size
config.num_qp_per_rank = MCCL_EP_AUTO;      // Auto-size (or specify for LL)
config.num_channels = MCCL_EP_AUTO;         // Auto-size

mcclEpGroup_t ep_group;
mcclEpCreateGroup(&ep_group, comm, &config, stream, my_alloc, my_free);

// Create routing tensor (topk_idx)
mcclNDTensor_t topk_idx;
mcclEpTensorCreate(ep_group, &topk_idx, 2, mcclInt64,
                    MCCL_EP_TENSOR_TAG_TOPK_IDX,
                    nullptr, num_tokens, top_k);

// Create EP handle
mcclEpHandle_t handle;
mcclEpCreateHandle(&handle, ep_group, topk_idx, NULL, 0, NULL, stream);

// === FORWARD PASS ===

// Create input tensor (LL mode uses 1 input)
mcclNDTensor_t input_tokens;
mcclEpTensorCreate(ep_group, &input_tokens, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t dispatch_inputs[1] = {input_tokens};

// Create output tensor (LL mode: 3D format [num_local_experts, nRanks * max_tokens, hidden])
mcclNDTensor_t output_tokens;
mcclEpTensorCreate(ep_group, &output_tokens, 3, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_local_experts, nRanks * config.max_tokens_per_rank, hidden);

mcclNDTensor_t dispatch_outputs[1] = {output_tokens};

// Create local tensors for LL mode
mcclNDTensor_t tokens_per_expert;
mcclEpTensorCreate(ep_group, &tokens_per_expert, 1, mcclInt32,
                    MCCL_EP_TENSOR_TAG_RECV_EXPERT_COUNTER_DEVICE,
                    nullptr, num_local_experts);

mcclNDTensor_t local_tensors[1] = {tokens_per_expert};

// Dispatch tokens to experts (staged execution for overlap)
mcclEpDispatchConfig_t dispatch_config;
dispatch_config.round_scales = 0;

mcclEpDispatch(handle, dispatch_inputs, 1, dispatch_outputs, 1,
                local_tensors, 1, 1 /* send_only */, &dispatch_config, stream);

// Overlap with other computation...
// doOtherWork(stream);

// Wait for dispatch to complete
mcclEpComplete(handle, nullptr, stream);
musaStreamSynchronize(stream);

// Expert forward computation
// Process output_tokens in 3D layout [experts x tokens x hidden]
// Use tokens_per_expert to know how many valid tokens per expert
// ... expertCompute(output_tokens, expert_outputs, tokens_per_expert, stream) ...

// Create expert output tensor (also 3D in LL mode)
mcclNDTensor_t expert_outputs;
mcclEpTensorCreate(ep_group, &expert_outputs, 3, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_local_experts, nRanks * config.max_tokens_per_rank, hidden);

// Create topk_weights for combine
mcclNDTensor_t topk_weights;
mcclEpTensorCreate(ep_group, &topk_weights, 2, mcclFloat32,
                    MCCL_EP_TENSOR_TAG_TOPK_WEIGHTS,
                    nullptr, num_tokens, top_k);

mcclNDTensor_t combine_local_tensors[1] = {topk_weights};

// Combine expert outputs back to original token order
mcclNDTensor_t combined_output;
mcclEpTensorCreate(ep_group, &combined_output, 2, mcclBfloat16,
                    MCCL_EP_TENSOR_TAG_TOKENS,
                    nullptr, num_tokens, hidden);

mcclNDTensor_t combine_inputs[1] = {expert_outputs};
mcclNDTensor_t combine_outputs[1] = {combined_output};

mcclEpCombine(handle, combine_inputs, 1, combine_outputs, 1,
               combine_local_tensors, 1, 0 /* send_only */, nullptr, stream);

mcclEpComplete(handle, nullptr, stream);
musaStreamSynchronize(stream);

// Cleanup
mcclEpHandleDestroy(handle);
mcclEpGroupDestroy(ep_group, stream);
mcclCommDestroy(comm);
musaStreamDestroy(stream);
```
