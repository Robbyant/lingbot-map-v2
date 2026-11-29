import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_artifact_verifier():
    path = Path(__file__).parents[1] / "deploy/mi210/verify_artifacts.py"
    spec = importlib.util.spec_from_file_location("mi210_verify_artifacts", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_output_publisher():
    path = Path(__file__).parents[1] / "deploy/mi210/publish_output.py"
    spec = importlib.util.spec_from_file_location("mi210_publish_output", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_deployment_snapshot_excludes_unverified_python_and_is_immutable(tmp_path):
    verifier = _load_artifact_verifier()
    source = tmp_path / "source"
    for directory in ("lingbot_map2", "benchmark", "deploy/mi210"):
        (source / directory).mkdir(parents=True, exist_ok=True)
    for relative in (
        "lingbot_map2/model.py",
        "benchmark/run.py",
        "infer.py",
        "demo.py",
        "download_model.py",
        "pyproject.toml",
        "deploy/mi210/entrypoint.sh",
        "deploy/mi210/launch.sh",
        "deploy/mi210/verify_artifacts.py",
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    (source / "sitecustomize.py").write_text("raise RuntimeError('unverified')")
    inductor = tmp_path / "inductor"
    triton = tmp_path / "triton"
    inductor.mkdir()
    triton.mkdir()
    (inductor / "kernel.bin").write_bytes(b"inductor")
    (triton / "kernel.bin").write_bytes(b"triton")

    snapshot = tmp_path / "snapshot"
    verifier.snapshot_artifacts(source, inductor, triton, snapshot)

    assert not (snapshot / "source/sitecustomize.py").exists()
    assert (snapshot / "source/lingbot_map2/model.py").read_text() == (
        "lingbot_map2/model.py"
    )
    (source / "lingbot_map2/model.py").write_text("mutated")
    (inductor / "kernel.bin").write_bytes(b"mutated")
    assert (snapshot / "source/lingbot_map2/model.py").read_text() != "mutated"
    assert (snapshot / "inductor/kernel.bin").read_bytes() == b"inductor"


def test_deployment_launcher_mounts_only_snapshots_and_dedicated_output_staging():
    launcher = (Path(__file__).parents[1] / "deploy/mi210/launch.sh").read_text()

    assert '"$SCRATCH/source:/workspace:ro"' in launcher
    assert '"$SCRATCH/inductor:/eval/cache-maxauto"' in launcher
    assert '"$SCRATCH/triton:/eval/triton-maxauto"' in launcher
    assert '"$OUTPUT_STAGING:/output"' in launcher
    assert "--entrypoint /bin/sh" in launcher
    assert '--user "$(id -u):$(id -g)"' in launcher
    assert "--read-only" in launcher
    assert '--device="$RENDER_NODE"' in launcher
    assert "--device=/dev/dri" not in launcher
    assert "ROCR_VISIBLE_DEVICES" not in launcher
    assert "HIP_VISIBLE_DEVICES" not in launcher
    assert "publish_output.py" in launcher
    assert 'mv "$OUTPUT_STAGING/$OUTPUT_NAME" "$OUTPUT"' not in launcher
    assert (
        '"$SCRATCH/source/deploy/mi210/entrypoint.sh:/mi210-entrypoint.sh:ro"'
        in launcher
    )
    assert '"$SOURCE_ROOT:/workspace:ro"' not in launcher
    assert '"$OUTPUT_PARENT:/output"' not in launcher


def test_output_publication_is_atomic_and_never_replaces_existing_target(tmp_path):
    publisher = _load_output_publisher()
    staging = tmp_path / ".staging"
    source = staging / "run"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text("source")
    target = tmp_path / "run"
    target.mkdir()
    (target / "owner").write_text("existing")

    with pytest.raises(FileExistsError):
        publisher.publish(source, target)
    assert source.is_dir()
    assert (target / "owner").read_text() == "existing"

    (target / "owner").unlink()
    target.rmdir()
    publisher.publish(source, target)
    assert not source.exists()
    assert (target / "manifest.json").read_text() == "source"


def test_infer_cli_forwards_attention_backend_and_records_requested_backend(
    monkeypatch, tmp_path
):
    from lingbot_map2.utils import cli

    image = tmp_path / "frame.png"
    image.write_bytes(b"not decoded by this test")
    checkpoint = tmp_path / "model.pt"
    config = tmp_path / "config.json"
    checkpoint.write_bytes(b"weights")
    config.write_text("{}")
    output = tmp_path / "output"
    seen = {}

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def online(self, _path, *, persistent):
            assert persistent
            import numpy as np

            return {"poses_c2w": np.zeros((1, 4, 4))}

    class Model:
        width = 512
        height = 288
        config = SimpleNamespace(scale_frames=1)
        metadata = {
            "attention_backend_requested": "vllm",
            "attention_backend_resolved": "vllm",
        }

        def create_stream(self):
            return Stream()

    monkeypatch.setattr(cli, "image_paths", lambda *_args: [image])
    monkeypatch.setattr(cli, "checkpoint_paths", lambda *_args: (checkpoint, config))
    monkeypatch.setattr(
        cli.CheckpointConfig,
        "read",
        lambda _path: SimpleNamespace(scale_frames=1, max_frames=2),
    )

    def fake_load_model(*args, **kwargs):
        seen.update(kwargs)
        return Model()

    monkeypatch.setattr(cli, "load_model", fake_load_model)
    cli.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--images",
            str(tmp_path),
            "--output",
            str(output),
            "--attention-backend",
            "vllm",
            "--no-compile",
        ]
    )

    assert seen["attention_backend"] == "vllm"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["attention_backend_requested"] == "vllm"
    assert manifest["attention_backend_resolved"] == "vllm"


def test_low_level_benchmark_cli_forwards_attention_backend(monkeypatch, tmp_path):
    from benchmark import run

    plan = {
        "protocol": {"kind": "pose", "name": "test", "input_wh": [1, 1]},
        "scenes": [{"name": "scene"}],
        "plan_id": "plan",
    }
    seen = {}
    monkeypatch.setattr(run, "load_plan", lambda _path: plan)
    monkeypatch.setattr(run, "source_identity", lambda: "source")
    monkeypatch.setattr(run, "run_scene", lambda *_args: None)

    def fake_load_model(*args, **kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(run, "load_model", fake_load_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark/run.py",
            "--plan",
            "plan.json",
            "--checkpoint",
            "model.pt",
            "--output",
            str(tmp_path / "predictions"),
            "--attention-backend",
            "aiter",
            "--no-compile",
        ],
    )
    run.main()
    assert seen["attention_backend"] == "aiter"


def test_method_config_exposes_attention_backend(tmp_path):
    yaml = pytest.importorskip("yaml")
    from benchmark.benchmark.core.config import read_configs

    (tmp_path / "methods").mkdir()
    (tmp_path / "datasets").mkdir()
    (tmp_path / "base.yaml").write_text(
        yaml.safe_dump(
            {
                "workspace": "work",
                "datasets": ["kitti"],
                "methods": ["lingbot_map2"],
            }
        )
    )
    (tmp_path / "methods/lingbot_map2.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "GCRStream",
                "_mode": "online",
                "_checkpoint": None,
                "_config": None,
                "_attention_backend": "vllm",
            }
        )
    )
    (tmp_path / "datasets/kitti.yaml").write_text(
        yaml.safe_dump(
            {
                "protocol": "kitti_trajectory",
                "raw_data_root": "raw",
                "reference_root": None,
            }
        )
    )
    config = read_configs(tmp_path / "base.yaml")[0]
    assert config["attention_backend"] == "vllm"


@pytest.mark.parametrize(
    ("requested", "hip", "resolved", "backend_package"),
    [
        ("auto", None, "flashinfer", "flashinfer-python"),
        ("auto", "7.15", "aiter", "kernels"),
        ("vllm", "7.15", "vllm", "vllm"),
    ],
)
def test_runtime_metadata_is_backend_specific_after_resolution(
    monkeypatch, requested, hip, resolved, backend_package
):
    from lingbot_map2.models import gcr_stream

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(gcr_stream.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(
        gcr_stream.importlib.metadata,
        "version",
        lambda name: f"version:{name}",
    )
    model = gcr_stream.GCRStream(
        SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cuda:0")])),
        SimpleNamespace(width=512, height=288),
        {},
        attention_backend=requested,
    )

    assert model.metadata["attention_backend_requested"] == requested
    assert model.metadata["attention_backend_resolved"] == resolved
    assert model.metadata["versions"] == {
        "torch": "version:torch",
        "numpy": "version:numpy",
        backend_package: f"version:{backend_package}",
    }


def test_runtime_identity_rejects_requested_or_resolved_backend_mismatch():
    from benchmark.benchmark.core.config import verify_runtime_identity

    expected = {
        "attention_backend_requested": "vllm",
        "attention_backend_resolved": "vllm",
        "versions": {"torch": "2", "numpy": "2", "vllm": "1"},
    }
    verify_runtime_identity(dict(expected), expected)
    for key, value in (
        ("attention_backend_requested", "auto"),
        ("attention_backend_resolved", "aiter"),
        ("versions", {"torch": "2", "numpy": "2", "vllm": "other"}),
    ):
        actual = dict(expected)
        actual[key] = value
        with pytest.raises(ValueError, match="backend/runtime"):
            verify_runtime_identity(actual, expected)


def _import_partition_module_without_vllm(monkeypatch):
    fake_tl = SimpleNamespace(constexpr=lambda value: value)
    fake_triton = SimpleNamespace(jit=lambda function: function)
    package = types.ModuleType("vllm")
    triton_utils = types.ModuleType("vllm.triton_utils")
    triton_utils.tl = fake_tl
    triton_utils.triton = fake_triton
    monkeypatch.setitem(sys.modules, "vllm", package)
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", triton_utils)
    sys.modules.pop("lingbot_map2.layers.rocm_partitioned_attention", None)
    from lingbot_map2.layers import rocm_partitioned_attention

    return rocm_partitioned_attention


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("gfx90a", True),
        ("gfx90a:sramecc+:xnack-", True),
        ("gfx942", False),
        ("", False),
    ],
)
def test_partition_specialization_architecture_gate(monkeypatch, arch, expected):
    module = _import_partition_module_without_vllm(monkeypatch)
    properties = SimpleNamespace(gcnArchName=arch)
    assert module._is_gfx90a("cuda:0", lambda _device: properties) is expected


def test_partition_eligibility_falls_back_before_shape_checks_off_gfx90a(monkeypatch):
    module = _import_partition_module_without_vllm(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "7.15")
    monkeypatch.setattr(module, "_is_gfx90a", lambda _device: False)
    workspace = SimpleNamespace(device=torch.device("cuda:0"))
    assert not module.is_eligible(
        object(), object(), object(), None, None, None, workspace
    )
