# Experimental MI300X streaming profile

This profile targets AMD Instinct MI300X (gfx942) with 512 × 288 RGB input and a
64-frame attention window. The benchmark explicitly enables `mi300x_fast` and
HIP Graph replay. The standard loader and FlashInfer path remain the defaults.

The experiment builds the Triton paged-attention specialization from source and
applies scoped wave priority through the PV phase. It verifies the gfx942 ISA and
executable ELF text, then checks the code object actually loaded by each replay.
A source-keyed launch profile pins matching compiler choices, including the
prefix Q/K LayerNorm configurations. The optional camera graph uses a dedicated
FP32 projection for pose modulation. See [VALIDATION.md](VALIDATION.md) for the
cold-cache replay and numerical comparisons.

## Reproduce

Use a ROCm environment with PyTorch `2.10.0+rocm7.0`, Triton `3.6.0`, the
model's Python dependencies, and the ROCm HIP compiler and LLVM tools. The
benchmark uses Triton for paged attention. Run it from a source checkout.

Supply the model-only `model_weights.pt` and matching `config.json` in the
checkpoint directory. Place the 286-frame Courthouse and 324-frame University
inputs in `courthouse` and `university` subdirectories. The reference directory
supplies the earlier Triton depth snapshots as
`target40-integrated-courthouse-0.npz` and
`target40-integrated-university-0.npz`.

```bash
python experiments/mi300x_priority/run.py \
  --output /path/to/new-validation-directory \
  --checkpoint-dir /path/to/checkpoints/base-streaming \
  --input-root /path/to/lingbot-map-v2-examples \
  --depth-reference-dir /path/to/depth-references
```

Use `--include-dir` for any HIP or Python development headers outside the
compiler's include path. Use `--hipcc` and `--objcopy` for non-default ROCm tool
locations.

Each invocation creates new Triton and Inductor caches. After building the
priority specialization, the runner replays both complete sequences twice. It
measures throughput from frame index 80 onward and requires at least 47 FPS in
each run. Validation compares the sampled depth to the supplied references and
requires zero pixels above 1% relative error. See [VALIDATION.md](VALIDATION.md)
for the environment and results.

Pass `--capture-all` to save complete depth, pose, and intrinsics arrays as
`*.complete.npz` files alongside the timed results.
