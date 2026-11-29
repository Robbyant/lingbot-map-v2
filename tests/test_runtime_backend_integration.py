import json
from types import SimpleNamespace

import pytest
import torch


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
