# Experimental MI300X streaming profile

This profile targets AMD Instinct MI300X (gfx942) with 512 × 288 RGB input and a
64-frame attention window. The benchmark explicitly enables `mi300x_fast` and
HIP Graph replay. The standard loader and FlashInfer path remain the defaults.

The experiment builds the Triton paged-attention specialization from source and
applies scoped wave priority through the PV phase. It verifies the gfx942 ISA and
executable ELF text, then checks the code object actually loaded by each replay.
A source-keyed launch profile pins matching compiler choices, including the
prefix Q/K LayerNorm configurations. The optional camera graph uses dedicated
FP32 projections for pose conditioning, modulation, and output. See [VALIDATION.md](VALIDATION.md) for the
cold-cache replay and numerical comparisons.

## Reproduce from public inputs

Use an MI300X with ROCm driver access, a ROCm HIP compiler and LLVM tools,
and Python development headers matching your Python interpreter. The
validated host used Ubuntu 24.04 and Python 3.12. On Ubuntu 24.04, install
`build-essential` and `python3.12-dev` for compiler runtime extensions.
Run the experiment directly from the source checkout.

Install the ROCm PyTorch wheel in a Python 3.12 virtual environment. The
launch policy checks PyTorch `2.10.0+rocm7.0`, its build-time HIP version
`7.0.51831`, and ROCm Triton `3.6.0`.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/rocm7.0 \
  'torch==2.10.0+rocm7.0' 'triton-rocm==3.6.0'
python -m pip install 'numpy==1.26.4' Pillow 'opencv-python==4.11.0.86' \
  einops 'huggingface_hub>=1.0' 'safetensors>=0.4.3'
```

Download the published checkpoint and both full input sequences. The checkpoint
loader verifies the model SHA-256. These archives contain 286 Courthouse frames
and 324 University frames. The benchmark processes all of them in filename
order.

```bash
assets="$PWD/mi300x-inputs"
hf download robbyant/lingbot-map-v2-base-streaming config.json model_weights.pt \
  --revision b089a8a9a0899aadfcff2a632effd4abe78913aa --local-dir "$assets/model"
hf download robbyant/lingbot-map-v2-examples courthouse.tar university.tar \
  --repo-type dataset --revision 77831cf5b9ec3ff960d5e0833275d0a03e8bb258 \
  --local-dir "$assets"
(
  set -e
  cd "$assets"
  sha256sum -c <<'SHA256'
12432e3c26e5ce50a367506dc2f2b56eff6dac34696d8e4c1613cfbebf54d1aa  courthouse.tar
d01fce1120e34f0912b43ea206b2890f9cac7fdc5692ae93480ee770f4b64acb  university.tar
SHA256
  tar -xf courthouse.tar
  tar -xf university.tar
)
```

Choose an output directory that does not exist. The following command uses
the public checkpoint and input frames.

```bash
python experiments/mi300x_priority/run.py \
  --output "$PWD/mi300x-validation" \
  --checkpoint-dir "$assets/model" \
  --input-root "$assets" \
  --capture-all
```

Use `--include-dir` for development headers located outside the compiler's
search path. Use `--hipcc` and `--objcopy` for non-default ROCm tool locations.

Each invocation creates an empty Triton cache and an empty Inductor cache.
The runner warms up on the first 33 Courthouse frames to build the priority
specialization, then uses those caches for both repeats of each full sequence.
It requires at least 47 FPS in each run from frame index 80 onward and checks
every frame for finite outputs. By default, sampled depth in repeat two is
compared with repeat one for each sequence, with a 1% relative-error threshold.
Results are written to `validation.json`. The `--capture-all` flag also saves depth,
camera-to-world poses, and intrinsics for every frame in `*.complete.npz`.

To compare both repeats with the historical depth baseline used in the
[original validation](VALIDATION.md), pass `--depth-reference-dir` with
`target40-integrated-courthouse-0.npz` and
`target40-integrated-university-0.npz`. The full-depth and pose table in that
report uses the downstream frozen replay outputs as an additional reference.

## Full-length Bund check

After completing the cold-cache validation above, download the pinned Bund
archive into the same input directory. This check commits each of the 480
frames with the same 64-frame window and keeps complete depth and pose outputs.

```bash
hf download robbyant/lingbot-map-v2-examples bund.tar \
  --repo-type dataset --revision 77831cf5b9ec3ff960d5e0833275d0a03e8bb258 \
  --local-dir "$assets"
(
  set -e
  cd "$assets"
  printf '%s  %s\n' ef6eb839c63e1c511965304fb6df36fa67626954240478665b6867389bd7219e bund.tar \
    | sha256sum -c -
  tar -xf bund.tar
)

out="$PWD/mi300x-validation"
(
  set -e
  for repeat in 1 2; do
    PYTHONPATH="$PWD" TRITON_CACHE_DIR="$out/triton" TORCHINDUCTOR_CACHE_DIR="$out/inductor" \
      TRITON_KERNEL_OVERRIDE=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
      python experiments/mi300x_priority/benchmark.py \
        --checkpoint-dir "$assets/model" --input-root "$assets" \
        --scene bund --output "$out/bund-r$repeat.json" --capture-all \
        --pacer "$out/encoder_pacing.so" --code-stage priority \
        --code-manifest "$out/priority-code.json"
  done
)
```

For development headers outside the toolchain's default search path, set
`CPATH` to the same directories supplied to the cold runner with
`--include-dir`. Review Bund's repeat-to-repeat output in
`bund-r1.complete.npz` and `bund-r2.complete.npz`.

## Streaming API

Load the checkpoint and its config with
`load_model(weights_path, config=config_path, mi300x_fast=True)` and opt in
to graph replay with `model.create_stream(hip_graph=True)`. For a model loaded
with `compile=False`, call `model.compile(mode="default")` before opening the
stream if you want compilation. The captured INT8 camera path requires CPU
outputs and a temporal capacity at most 1024. The benchmark applies additional
encoder scheduling and attention specialization to measure the 48 FPS
configuration.
