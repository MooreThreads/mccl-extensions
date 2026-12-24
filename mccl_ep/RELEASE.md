# MCCL EP (Expert Parallelism) - Release Notes
MCCL EP is a high-performance MCCL API extension for efficient Mixture-of-Experts (MoE) communication.
It provides optimized dispatch and combine primitives for Expert Parallelism (EP) across distributed GPU systems
implemented on top of MCCL Device API: Load-Store Accessible (LSA) and GPU-Initiated Networking (GIN) operations.


## Standalone packaging 0.1.0

- Independent Make/CMake builds against one external MCCL package and MUSA toolkit.
- Versioned shared/static libraries, relocatable CMake package targets and pkg-config.
- Separate EP/core Python discovery while preserving the existing C and Python APIs.
- LL/HT kernel implementations and PTX/MTX compatibility shims are preserved unchanged.
- Local S5000/mp_31 acceptance covers both toolchains, all six native UT suites,
  and validated LL/HT paths at four/eight ranks, including default benchmarks.
  Fixed layout/map fixtures retain their defined four-rank topology.
- Benchmark kernel sampling is now an explicit build/runtime opt-in; ordinary
  event timing does not initialize MUPTI. LL ep_test descriptors and teardown
  ordering are corrected without changing the C API or kernels.
- Binary wheels bundle the ctypes interface, EP shared library, and native build
  manifest without depending on mccl4py. Core MCCL and MUSA stay external.
  Source-only development wheels remain supported with an external EP library.
- The generated `manifest.json` identifies each package's build inputs and
  artifacts; it does not establish additional hardware or QA coverage.

## Known Limitations

This release has the following limitations:

| Limitation                       | Description |
|----------------------------------|-------------|
| **Limited QA coverage**          | This release is considered experimental and had limited Quality Assurance (QA) testing |
| **FP8 coverage** | Support is path-specific; validate the selected algorithm, layout and scales mode on the target system |
| **Fabric selection**             | Current version of API does not provide a way to force RDMA-only communication |
| **Multi-node validation** | Single-node validation does not establish multi-node support; validate the target GIN/transport separately |
| **Up to 8 ranks per node**       | Only up to 8 GPUs per node is supported |
| **max_tokens_per_rank required** | `MCCL_EP_AUTO` is not yet supported; `max_tokens_per_rank` must be set to the per-rank batch size (max tokens any single rank will dispatch) |
| **Max Num Tokens Support**       | Currently implementation of HT kernels is using a define variable configured in `include/common.hpp` as `MAX_SUPPORTED_TOKENS_PER_RANK` |
| **HT mode performance**          |  HT mode is currently being tuned for performance and may demonstrate sub-optimal results in this release |


## References

- [GPU-Initiated Networking Paper](https://arxiv.org/abs/2511.15076)
- [MCCL EP Readme](README.md)

## License

See [LICENSE.txt](LICENSE.txt), [NOTICE](NOTICE) and
[ThirdPartyNotices.txt](ThirdPartyNotices.txt). Apache-2.0 and MIT apply to their
respective portions. Native packages and wheels include these notices.
