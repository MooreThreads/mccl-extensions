# SGLang integration patch

## Target checkout assessment

The target checkout `/path/to/workspace` is currently:

```text
branch: musa/0.5.12.post1
commit: a5cdd4828a08c06f1a8a6bf3dccf2546297717ef
```

The container experiment was run against `sglang 0.5.17.dev776+g06826c49c`.
The files under `sglang_mccl_ep_patch/` are snapshots from that experiment,
not a patch that can be applied directly to this checkout.  Do not copy them
over the target tree wholesale.

The target checkout has the same high-level DeepEP stage machine, but its
exact backend enum, factory and DeepSeek integration points differ.  The
MCCL EP adapter must be ported against this pinned commit and then compiled
from the source checkout.

This directory records the SGLang-side changes used by the MCCL EP adapter.
The tested container baseline is:

```text
sglang 0.5.17.dev776+g06826c49c
```

The adapter itself lives in:

```text
../python/mccl_ep/sglang_dispatcher.py
```

The following SGLang changes are required:

1. Add `mccl_ep` to `MoeA2ABackend` and the `--moe-a2a-backend` choices at the
   target checkout's actual enum/argument locations.
2. Make `is_deepep_class_backend()` and DeepSeek's direct `is_deepep()` checks
   include `mccl_ep`, or introduce a generic `is_ep_backend()` helper.
3. Add an `mccl_ep` branch to the target `fused_moe_triton/layer.py` factory.
4. Add `srt/layers/moe/token_dispatcher/mccl_ep.py`:

   ```python
   from mccl_ep.sglang_dispatcher import MCCLEPDispatcher
   ```

5. Add `mccl_ep` to any DeepSeek-V4 backend validation present in the target
   checkout.  The old experiment modified `arg_groups/deepseek_v4_hook.py`,
   but that exact whitelist is not present at every SGLang revision.
6. Run the first integration with:

   ```text
   --disable-cuda-graph
   --deepep-dispatcher-output-dtype bf16
   MCCL_EP_QUANTIZE_OUTPUT_FP8=1
   ```

The current adapter communicates BF16 through MCCL EP and quantizes the
received dispatch buffer for DeepGEMM after communication. CUDA Graph and
overlap require a later graph-safe counter/handle implementation.

The adapter must implement the target checkout's full dispatcher contract,
not only a one-shot `dispatch()`/`combine()` pair.  In particular, the current
DeepEP dispatcher exposes `dispatch_a`, `dispatch_b`, `combine_a`, and
`combine_b`, with an internal stage machine.  The MCCL EP implementation must
either subclass that contract or provide an equivalent wrapper.

For a source checkout, apply the changes above against the pinned SGLang
commit, then run:

```bash
PYTHONPATH=/path/to/mccl-extensions/mccl_ep/python:$PYTHONPATH \
MCCL_HOME=/path/to/mccl/build \
MCCL_EP_MAX_DISPATCH_TOKENS_PER_RANK=256 \
MCCL_EP_BLOCK_M=256 \
MCCL_EP_QUANTIZE_OUTPUT_FP8=1
```
