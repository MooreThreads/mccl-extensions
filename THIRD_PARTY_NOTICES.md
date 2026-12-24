# Third-party software

| Component | License | Notices |
|---|---|---|
| NCCL EP/M2N derived sources | Apache-2.0 | Original NVIDIA notices in the source and [LICENSE.txt](LICENSE.txt) |
| DeepSeek DeepEP portions in MCCL EP | MIT | [EP notices](mccl_ep/ThirdPartyNotices.txt) |
| nlohmann/json for M2N benchmarks | MIT | [license](mccl_m2n/third_party/nlohmann/LICENSE.MIT), [M2N notices](mccl_m2n/ThirdPartyNotices.txt) |

The native EP package and binary Python wheel include EP third-party notices.
The M2N installer includes its third-party notices. The base MCCL, MUSA
toolkit/runtime, MPI, external GoogleTest, and optional Torch/torch_musa installations are external
dependencies and are not bundled by these packages.

Removing independent NCCL reference directories does not remove the attribution
requirements for the derived MCCL implementations.
