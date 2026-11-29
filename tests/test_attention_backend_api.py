import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from lingbot_map2.layers.flashinfer_cache import PagedKVCache
from lingbot_map2.models.gcr_stream import GCRStream, load_model


class _Native:
    def __init__(self, device="cuda"):
        self._parameter = SimpleNamespace(device=torch.device(device))

    def parameters(self):
        yield self._parameter


def _config():
    return SimpleNamespace(width=512, height=288)


def test_gcr_stream_rejects_unknown_attention_backend_first():
    with pytest.raises(ValueError, match="attention_backend"):
        GCRStream(None, None, attention_backend="unknown")


def test_load_model_rejects_unknown_attention_backend_first():
    with pytest.raises(ValueError, match="attention_backend"):
        load_model(
            "/checkpoint/does/not/exist.pt",
            attention_backend="unknown",
            compile=False,
        )


def test_cuda_explicit_vllm_rejects_before_partition_module_import(monkeypatch):
    module = "lingbot_map2.layers.rocm_partitioned_attention"
    sys.modules.pop(module, None)
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="requires ROCm"):
        PagedKVCache(
            layers=1,
            heads=1,
            dim=1,
            patches=1,
            scale=1,
            window=1,
            capacity=1,
            device="cpu",
            attention_backend="vllm",
        )
    assert module not in sys.modules


def test_rocm_auto_resolves_to_aiter_and_fails_at_construction_without_kernels(
    monkeypatch,
):
    monkeypatch.setattr(torch.version, "hip", "6.4")
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "kernels" else real_find_spec(name),
    )
    with pytest.raises(
        RuntimeError,
        match=r"auto.*aiter.*Hugging Face kernels.*install.*kernels",
    ):
        GCRStream(_Native(), _config(), attention_backend="auto")


@pytest.mark.parametrize(
    ("backend", "missing", "message"),
    [
        ("aiter", "kernels", r"aiter.*Hugging Face kernels.*install.*kernels"),
        ("vllm", "vllm", r"vllm.*ROCm vLLM.*install"),
    ],
)
def test_explicit_rocm_backend_dependency_fails_at_construction(
    monkeypatch, backend, missing, message
):
    monkeypatch.setattr(torch.version, "hip", "6.4")
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == missing else real_find_spec(name),
    )
    with pytest.raises(RuntimeError, match=message):
        GCRStream(_Native(), _config(), attention_backend=backend)


def test_cuda_flashinfer_dependency_fails_without_importing_rocm_partition(
    monkeypatch,
):
    module = "lingbot_map2.layers.rocm_partitioned_attention"
    sys.modules.pop(module, None)
    monkeypatch.setattr(torch.version, "hip", None)
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "flashinfer" else real_find_spec(name),
    )
    with pytest.raises(RuntimeError, match=r"flashinfer.*install.*flashinfer-python"):
        GCRStream(_Native(), _config(), attention_backend="flashinfer")
    assert module not in sys.modules


def test_load_model_preflights_backend_before_checkpoint_access(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.4")
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: None if name == "kernels" else real_find_spec(name),
    )

    with pytest.raises(RuntimeError, match=r"aiter.*Hugging Face kernels"):
        load_model(
            "/checkpoint/does/not/exist.pt",
            attention_backend="auto",
            compile=False,
        )
