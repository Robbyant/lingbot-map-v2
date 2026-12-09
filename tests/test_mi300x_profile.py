import sys

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from lingbot_map2.layers.flashinfer_cache import PagedKVCache
from lingbot_map2.models import gcr_stream


def test_hub_loading_still_defaults_to_cpu(monkeypatch, tmp_path):
    weights = tmp_path / "model.safetensors"
    config = tmp_path / "config.json"
    monkeypatch.setattr(gcr_stream, "hub_checkpoint", lambda *args, **kwargs: (weights, config))
    monkeypatch.setattr(
        gcr_stream, "load_model", lambda checkpoint, **kwargs: (checkpoint, kwargs)
    )
    checkpoint, options = gcr_stream.GCRStream.from_pretrained("example/checkpoint")
    assert checkpoint == weights
    assert options == {"config": config, "device": "cpu", "compile": False}


def test_experimental_cache_rejects_non_rocm_without_importing_triton(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setitem(sys.modules, "lingbot_map2.layers.rocm_paged_attention", None)
    with pytest.raises(RuntimeError, match="requires ROCm"):
        PagedKVCache(
            layers=1, heads=16, dim=64, patches=576, device="cpu", attention_backend="triton"
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA and FlashInfer",
)
def test_default_cuda_cache_matches_sdpa():
    import flashinfer

    cache = PagedKVCache(
        layers=1, heads=16, dim=64, patches=576, scale=1, window=2, capacity=3
    )
    assert cache.attention_backend == "flashinfer"
    assert isinstance(cache.wrapper, flashinfer.BatchPrefillWithPagedKVCacheWrapper)
    generator = torch.Generator(device="cuda").manual_seed(42)
    keys, values = [], []
    for _ in range(3):
        query, key, value = [
            torch.randn((581, 16, 64), device="cuda", dtype=torch.bfloat16, generator=generator)
            for _ in range(3)
        ]
        keys.append(key)
        values.append(value)
        cache.begin()
        cache.write(0, key, value)
        output = cache.run(0, query)
        expected = scaled_dot_product_attention(
            query.transpose(0, 1)[None],
            torch.cat(keys).transpose(0, 1)[None],
            torch.cat(values).transpose(0, 1)[None],
        )[0].transpose(0, 1)
        torch.testing.assert_close(output, expected, atol=0.005, rtol=0)
        cache.commit()
    assert cache.count == 3
    assert "lingbot_map2.layers.rocm_paged_attention" not in sys.modules
