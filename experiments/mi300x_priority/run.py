"""Build and validate the MI300X priority freeze from fresh compiler caches."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from depth import compare_depth
from priority import materialize


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SCENES = ("courthouse", "university")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for caches, logs and results")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--depth-reference-dir", type=Path,
                        help="Use historical depth snapshots for an additional parity check")
    parser.add_argument("--include-dir", type=Path, action="append", default=[])
    parser.add_argument("--hipcc", default="/opt/rocm/bin/hipcc")
    parser.add_argument("--objcopy", default="/opt/rocm/llvm/bin/llvm-objcopy")
    parser.add_argument("--capture-all", action="store_true",
                        help="Export complete depth, pose and intrinsics arrays")
    parser.add_argument("--reference-inductor-cache", type=Path,
                        help="Isolate a copy of the original validated Inductor cache")

    args = parser.parse_args()
    option_paths = ("output", "checkpoint_dir", "input_root")
    for name in option_paths:
        setattr(args, name, getattr(args, name).resolve())
    depth_refs = {}
    if args.depth_reference_dir is not None:
        directory = args.depth_reference_dir.resolve()
        depth_refs = {
            scene: directory / f"target40-integrated-{scene}-0.npz" for scene in SCENES
        }
    required = [*depth_refs.values(), args.checkpoint_dir / "config.json",
                args.checkpoint_dir / "model_weights.pt", *(args.input_root / scene for scene in SCENES), *args.include_dir]
    for path in required:
        if not path.exists():
            parser.error(f"Missing input {path}")
    args.output.mkdir(parents=True, exist_ok=False)

    triton_cache = args.output / "triton"
    inductor_cache = args.output / "inductor"
    for cache in (triton_cache, inductor_cache):
        cache.mkdir()
    reference_inductor = args.reference_inductor_cache is not None
    if reference_inductor:
        source = args.reference_inductor_cache.resolve()
        if not (source / "fxgraph").is_dir():
            parser.error("The reference Inductor cache does not contain FX graphs")
        subprocess.run(["cp", "-a", "--reflink=auto", f"{source}/.", str(inductor_cache)], check=True)

    env = os.environ.copy()
    for name in tuple(env):
        if name.startswith(("TRITON_KERNEL_", "PYTORCH_TUNABLEOP_", "TORCHINDUCTOR_")):
            env.pop(name)
    env.pop("TRITON_ALWAYS_COMPILE", None)
    env.update(PYTHONPATH=str(REPO), TRITON_CACHE_DIR=str(triton_cache),
               TORCHINDUCTOR_CACHE_DIR=str(inductor_cache), TRITON_KERNEL_OVERRIDE="0",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    if args.include_dir:
        env["CPATH"] = os.pathsep.join(str(v.resolve()) for v in args.include_dir)
    pacer = args.output / "encoder_pacing.so"
    subprocess.run([args.hipcc, "--offload-arch=gfx942", "-O3", "-fPIC", "-shared",
                    str(HERE / "encoder_pacing.hip"), "-o", str(pacer)], check=True, env=env, cwd=REPO)
    manifest = args.output / "priority-code.json"

    def benchmark(scene, label, stage, frames=None):
        f = args.output / (label + ".json")
        cmd = [sys.executable, str(HERE / "benchmark.py"),
               "--checkpoint-dir", str(args.checkpoint_dir), "--input-root", str(args.input_root),
               "--scene", scene, "--output", str(f), "--pacer", str(pacer), "--code-stage", stage]
        if args.capture_all:
            cmd.append("--capture-all")
        if stage == "priority":
            cmd += ["--code-manifest", str(manifest)]
        if frames is not None:
            cmd += ["--build-frames", str(frames)]
        print(f"Running {label}", flush=True)
        with f.with_suffix(".log").open("w") as log:
            subprocess.run(cmd, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        return f, json.loads(f.read_text())

    _, warm = benchmark("courthouse", "build-vanilla", "vanilla", 33)
    code = materialize(triton_cache, warm, manifest, args.objcopy)
    print(f"Verified gfx942 priority ISA {code['priority']['isa_sha256']}", flush=True)
    runs = []
    first_snapshots = {}
    for repeat in (1, 2):
        for scene in SCENES:
            f, run = benchmark(scene, f"{scene}-r{repeat}", "priority")
            snapshot = f.with_suffix(".npz")
            reference = depth_refs.get(scene, first_snapshots.get(scene))
            depth = compare_depth(reference, snapshot, scene) if reference is not None else None
            first_snapshots.setdefault(scene, snapshot)
            metrics = {k: run[k] for k in ("committed_frames", "steady_start_frame", "steady_samples", "steady_fps",
                                           "steady_ms", "steady_p95_ms")}
            row = dict(scene=scene, repeat=repeat, **metrics, depth=depth)
            runs.append(row)
            print(f"{scene} r{repeat} {run['steady_fps']:.3f} FPS P95 {run['steady_p95_ms']:.3f} ms", flush=True)
    passed = all(v["steady_fps"] >= 47 for v in runs)
    compared = [v["depth"] for v in runs if v["depth"] is not None]
    depth_review = dict(
        reference="historical" if depth_refs else "first_repeat",
        max_relative_percent=max(v["depth_delta_percent"]["100"] for v in compared),
        prior_outlier_max_relative_percent=max(v["previous_worst_pixel"]["relative_percent"] for v in compared),
        samples_above_one_percent=sum(v["outlier_counts"]["1"] for v in compared),
    )
    depth_passed = depth_review["samples_above_one_percent"] == 0
    report = dict(geometry=warm["geometry"], encoder_lookahead_frames=1, backbone_precision="BF16",
                  caches_created_empty=["triton"] if reference_inductor else ["triton", "inductor"],
                  reference_inductor=reference_inductor, fps_requirement=47,
                  performance_passed=passed, depth_passed=depth_passed,
                  runtime={k:warm[k] for k in ("torch", "hip", "device")},
                  code=code, depth_review=depth_review, runs=runs)
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise SystemExit("At least one full-window run was below 47 FPS")
    if not depth_passed:
        raise SystemExit("Depth exceeded the one-percent comparison threshold")


if __name__ == "__main__":
    main()
