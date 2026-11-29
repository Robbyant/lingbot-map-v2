# MI210 ROCm deployment (optional qualified candidate)

## Status and boundary

This route is **optional and experimental**. The stable full-stream **10 FPS gate was
rejected**: replicated median-equivalent throughput approached 10 FPS, but pooled
mean throughput did not, and retained latency spikes prevent a stable-10-FPS
claim. Do not describe this as the default ROCm path or as a production 10 FPS
result.

`--attention-backend auto` remains the supported default: it resolves to **AITER
on ROCm** and **FlashInfer on CUDA**. This guide is only for the explicitly
selected `--attention-backend vllm` qualified candidate. Its project-owned
partitioned specialization is gated to physical `gfx90a`; all other architectures
use the upstream vLLM fallback rather than launching the MI210 kernel.

## Immutable binding

[`deploy/mi210/runtime-manifest.json`](../../deploy/mi210/runtime-manifest.json)
binds the candidate to all of the following:

- image `vllm/vllm-openai-rocm@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1`;
- PyTorch `2.13.0+rocm10.0.0` and HIP `7.15.26333`;
- exactly one visible `gfx90a` GPU;
- the complete approved executable source set applied to upstream base commit
  `603cbfb6ef8d18d35d900eea87df63a7adbfe1bc`;
- cache schema 2: 24,649 files, 738,959,635 bytes, aggregate SHA-256
  `a942ce02f2feaa20a92c76b27c36899d8ae09fffffa5f9e66d7465750c25aeac`;
- requested and resolved attention backend `vllm`.

The cache aggregate covers two trees, with `inductor/` and `triton/` prefixes,
using sorted `path\0decimal-size\0file-sha256\n` records. The cache embeds the
qualified container paths `/eval/cache-maxauto`, `/eval/triton-maxauto`, and
`/workspace`; the launcher preserves them.

No host cache location is asserted by this repository. You **must** supply both
immutable lower-tree paths. The launcher copies only the approved executable
source files and both cache trees into private snapshots, verifies the snapshots
actually mounted into the container, and never exposes the verified lower trees
to runtime autotuning.

## Install choices

Install the backend that matches the runtime; do not install FlashInfer as an
unconditional ROCm dependency.

```bash
# CUDA default (after installing a compatible CUDA PyTorch):
pip install -e '.[cuda]'

# ROCm default (after installing a compatible ROCm PyTorch):
pip install -e '.[rocm-aiter]'

# Explicit ROCm vLLM when a qualified vLLM wheel index is configured:
pip install -e '.[rocm-vllm]'
```

The pinned-image route below already supplies its qualified ROCm vLLM runtime.
It requires Docker access to `/dev/kfd` and `/dev/dri`, and the exact pinned image
must be present locally.

## Verify without launching a GPU workload

```bash
deploy/mi210/launch.sh \
  --source-root /data/Repo/lingbot-map-v2 \
  --inductor-cache /path/to/immutable/cache-maxauto \
  --triton-cache /path/to/immutable/triton-maxauto \
  --verify-only
```

Verification is fail-closed for the image digest, source contents, cache file
set/content aggregate, byte count, and file count. Neither cache path has a
default.

## Launch the known local model layout

The local model artifact layout is
`/data/Models/lingbot-map-v2/base-streaming/{model_weights.pt,config.json}`.
Supply a physical GPU index; the container sees that device as its sole GPU.
The output path must not already exist. The wrapper mounts only a private staging
directory writable, verifies the completed manifest, then atomically renames the
run into the requested output path; sibling files are never visible in-container.

```bash
deploy/mi210/launch.sh \
  --source-root /data/Repo/lingbot-map-v2 \
  --inductor-cache /path/to/immutable/cache-maxauto \
  --triton-cache /path/to/immutable/triton-maxauto \
  --model-dir /data/Models/lingbot-map-v2/base-streaming \
  --images /path/to/ordered/rgb \
  --output /path/to/new/output/run-001 \
  --gpu 2
```

The wrapper always launches `infer.py --attention-backend vllm`. The in-container
entrypoint independently rejects a Torch/HIP mismatch, more or fewer than one
visible GPU, or a non-`gfx90a` device before inference starts. Run manifests and
benchmark receipts record both requested/resolved backends and only the runtime
package versions applicable to that resolved backend; resume rejects any such
identity mismatch.
