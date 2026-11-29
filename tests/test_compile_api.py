from types import SimpleNamespace

import pytest
import torch

from lingbot_map2.heads.camera_head import CameraBlock
from lingbot_map2.models.gcr_stream import GCRStream


class _Block:
    def forward(self, value=None):
        return value


class _DepthHead:
    training = False

    def _apply_pos_embed(self, x, width, height, ratio=0.1):
        return x

    def _forward_impl(self, value=None):
        return value


class _Native:
    def __init__(self):
        self.aggregator = SimpleNamespace(
            frame_blocks=[_Block()],
            patch_embed=SimpleNamespace(blocks=[_Block()], rope_embed=None),
            global_blocks=[_Block()],
        )
        self.depth_head = _DepthHead()
        self.camera_head = SimpleNamespace(trunk=[CameraBlock(8, 2)])
        self._parameter = SimpleNamespace(device=torch.device("cuda"))

    def parameters(self):
        yield self._parameter


def _model(native):
    backend = "vllm" if torch.version.hip is not None else "flashinfer"
    return GCRStream(
        native,
        SimpleNamespace(width=512, height=288),
        attention_backend=backend,
    )


def test_compile_compiles_fixed_shape_dpt_once_and_eager_construction_is_unchanged(
    monkeypatch,
):
    calls = []

    def fake_compile(function, **options):
        calls.append((function, options))

        def compiled(*args, **kwargs):
            return function(*args, **kwargs)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    native = _Native()
    original_dpt = native.depth_head._forward_impl
    model = _model(native)

    assert native.depth_head._forward_impl == original_dpt
    assert calls == []

    assert model.compile() is model
    dpt_calls = [options for function, options in calls if function == original_dpt]
    assert dpt_calls == [{"mode": "max-autotune-no-cudagraphs", "dynamic": False}]
    compiled_dpt = native.depth_head._forward_impl

    assert model.compile() is model
    assert native.depth_head._forward_impl is compiled_dpt
    assert (
        len([function for function, _options in calls if function == original_dpt]) == 1
    )


def test_compile_compiles_each_complete_dynamic_camera_tensor_path_once(monkeypatch):
    calls = []

    def fake_compile(function, **options):
        calls.append((function, options))
        return function

    monkeypatch.setattr(torch, "compile", fake_compile)
    native = _Native()
    block = native.camera_head.trunk[0]
    original = block._forward_tensor
    model = _model(native)

    assert block._compiled_forward is None
    model.compile()
    assert [
        (function, options) for function, options in calls if function == original
    ] == [(original, {"mode": "max-autotune-no-cudagraphs", "dynamic": True})]
    compiled = block._compiled_forward

    model.compile()
    assert block._compiled_forward is compiled
    assert len([function for function, _options in calls if function == original]) == 1


def test_camera_block_first_cache_is_eager_then_complete_tensor_path_is_compiled():
    torch.manual_seed(7)
    block = CameraBlock(8, 2).eval()
    reference = CameraBlock(8, 2).eval()
    reference.load_state_dict(block.state_dict())
    compiled_calls = []

    def compiled(*args):
        compiled_calls.append(args)
        return block._forward_tensor(*args)

    block._compiled_forward = compiled
    x = torch.randn(1, 3, 8)
    bank = {}
    eager_bank = {}
    first = block(x, bank, 0)
    expected_first = reference(x, eager_bank, 0)
    torch.testing.assert_close(first, expected_first)
    torch.testing.assert_close(bank["k_0"], eager_bank["k_0"])
    assert compiled_calls == []

    second = block(x, bank, 0)
    expected_second = reference(x, eager_bank, 0)
    torch.testing.assert_close(second, expected_second)
    torch.testing.assert_close(bank["k_0"], eager_bank["k_0"])
    assert len(compiled_calls) == 1


def test_camera_compiled_cache_publication_is_transactional_on_failure():
    block = CameraBlock(8, 2).eval()
    x = torch.randn(1, 3, 8)
    bank = {}
    block(x, bank, 0)
    before = dict(bank)

    def fail(*_args):
        raise RuntimeError("compiled camera failure")

    block._compiled_forward = fail
    with pytest.raises(RuntimeError, match="compiled camera failure"):
        block(x, bank, 0)

    assert bank == before
    assert bank["k_0"] is before["k_0"]
    assert bank["v_0"] is before["v_0"]
