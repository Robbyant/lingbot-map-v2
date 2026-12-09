# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Public API for the pure causal LingBot-Map2 streaming release."""

import importlib.util
from dataclasses import replace
from functools import partial
from pathlib import Path
import numpy as np
import torch

from ..utils.checkpoint import hub_checkpoint, resolve_checkpoint
from ..utils.compilation import _cached_encoder_rope, _cached_depth_position
from ..utils.load_fn import cover_resize, load_images


class GCRStream:
    """Online reconstruction model with one active stream."""

    def __init__(
        self, native, config, metadata=None, *, width=None, height=None, mi300x_fast=False
    ):
        self._native = native
        self.config = config
        self.metadata = metadata or {}
        self.width = config.width if width is None else width
        self.height = config.height if height is None else height
        if any(
            type(x) is not int or x <= 0 or x % 16 for x in (self.width, self.height)
        ):
            raise ValueError("width and height must be positive multiples of 16")
        self._stream = None
        self._compiled = None
        self._compile_mode = None
        self._mi300x_fast = mi300x_fast
        self.attention_backend = "triton" if mi300x_fast else "flashinfer"

    @staticmethod
    def from_pretrained(
        repo_id, *, revision=None, cache_dir=None, local_files_only=False, **kwargs
    ):
        """Load Hub Safetensors on CPU by default, ready for .to("cuda").eval()."""
        weights, config = hub_checkpoint(
            repo_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        kwargs.setdefault("device", "cpu")
        kwargs.setdefault("compile", False)
        return load_model(weights, config=config, **kwargs)

    def to(self, device):
        """Move the model before opening a stream or compiling it."""
        target = _model_device(device)
        if self._mi300x_fast and target.type == "cuda":
            _require_mi300x(target)
        if target != self.device:
            if self._stream is not None or self._compiled is not None:
                raise RuntimeError(
                    "move the model before compiling it or opening a stream"
                )
            self._native.to(target)
            self._native.aggregator.position_getter.position_cache.clear()
        return self

    def eval(self):
        """Use evaluation mode for all model components."""
        self._native.eval()
        return self

    @property
    def device(self):
        return next(self._native.parameters()).device

    def prepare(self, frames):
        """Paths, one uint8 HWC RGB array, or already preprocessed float32 CHW tensors.

        Tensors must already have the configured geometry. No implicit resize,
        range conversion, EXIF rotation or layout conversion is applied to them.
        """
        if isinstance(frames, (str, Path)):
            frames = [frames]
        if isinstance(frames, np.ndarray):
            if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[-1] != 3:
                raise ValueError("array input must be one uint8 HWC RGB frame")
            rgb = cover_resize(frames.astype(np.float32), (self.width, self.height))
            frames = (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255)[None, None]
        elif not torch.is_tensor(frames):
            frames = load_images(list(frames), self.width, self.height)
        if frames.ndim == 3:
            frames = frames[None, None]
        elif frames.ndim == 4:
            frames = frames[None]
        if (
            frames.ndim != 5
            or frames.shape[0] != 1
            or frames.shape[2] != 3
            or tuple(frames.shape[-2:]) != (self.height, self.width)
            or frames.shape[1] == 0
            or frames.dtype != torch.float32
        ):
            raise ValueError(
                "expected float32 [1, N, 3, height, width] at configured geometry"
            )
        if self._mi300x_fast and frames.device.type == "cpu":
            # Reductions propagate NaN, and both infinity signs fail the range check.
            values = frames.detach().numpy()
            valid = values.min() >= np.float32(-1e-6) and values.max() <= np.float32(
                1 + 1e-6
            )
        else:
            valid = (
                torch.isfinite(frames).all()
                & (frames.min() >= -1e-6)
                & (frames.max() <= 1 + 1e-6)
            )
        if not bool(valid):
            raise ValueError("expected finite RGB in [0, 1]")
        return frames

    def _output_device(self, output_device):
        target = self.device if output_device is None else torch.device(output_device)
        if (
            target.type == "cuda"
            and target.index is None
            and self.device.type == "cuda"
        ):
            target = self.device
        if target.type != "cpu" and target != self.device:
            raise ValueError("output_device must be cpu or the model device")
        return target

    def compile(self, *, mode="reduce-overhead"):
        """Compile pure streaming compute; page transactions remain explicit."""
        if self._stream is not None:
            raise RuntimeError("close the active stream before enabling compilation")
        if self.device.type != "cuda":
            raise ValueError("compilation requires a CUDA model")
        if self._compiled is not None:
            return self
        from ..aggregator.stream import prepare_global
        from ..aggregator.base import finish_global

        agg = self._native.aggregator
        for block in [*agg.frame_blocks, *agg.patch_embed.blocks]:
            block.forward = torch.compile(block.forward, mode=mode)
        if self._mi300x_fast:
            for block in self._native.camera_head.trunk:
                block._compiled_forward = torch.compile(
                    block._forward_tensor, mode="max-autotune-no-cudagraphs", dynamic=True
                )
        if agg.patch_embed.rope_embed is not None:
            rope = agg.patch_embed.rope_embed
            rope.forward = _cached_encoder_rope(rope)
        if self._native.depth_head is not None:
            head = self._native.depth_head
            head._apply_pos_embed = _cached_depth_position(head)
            if self._mi300x_fast:
                head._forward_impl = torch.compile(
                    head._forward_impl, mode="max-autotune-no-cudagraphs", dynamic=False
                )
        self._compiled = [
            (
                torch.compile(partial(prepare_global, block), mode=mode),
                torch.compile(partial(finish_global, block), mode=mode),
            )
            for block in agg.global_blocks
        ]
        self._compile_mode = mode
        self.metadata["compile"] = (
            "reduce-overhead; lazy shape-dependent capture"
            if mode == "reduce-overhead"
            else f"{mode}; lazy shape-dependent compilation"
        )
        return self

    def create_stream(
        self, *, output_device="cpu", offload_kv=False, depth_chunk_size=None, hip_graph=False
    ):
        from ..aggregator.stream import Stream

        if self.device.type != "cuda":
            raise RuntimeError('move the model to a BF16-capable CUDA GPU with .to("cuda")')
        if self._stream is not None:
            raise RuntimeError("close the active stream before creating another")
        if self._mi300x_fast:
            _require_mi300x(self.device)
            if offload_kv:
                raise ValueError("the experimental MI300X profile does not offload KV")
        if hip_graph and not self._mi300x_fast:
            raise ValueError("HIP graph replay requires the experimental MI300X profile")
        if hip_graph and self._compile_mode not in (None, "default", "max-autotune-no-cudagraphs"):
            raise ValueError(
                "HIP graph replay requires compilation without Inductor graphs. "
                "Reload with compile=False or mi300x_fast=True and the default compile options."
            )
        stream = Stream(
            self,
            output_device=output_device,
            hip_graph=hip_graph,
            offload_kv=offload_kv,
            depth_chunk_size=depth_chunk_size,
        )
        self._stream = stream
        if self._mi300x_fast:
            self.metadata.update(
                mi300x_fast_active=False, camera_trunk_weights="fp32", hip_graph_active=False
            )
        return stream

    def warmup(self, frames, *, output_device="cpu", depth_chunk_size=None):
        """Use disposable streams on real geometry before measuring throughput."""
        if self._stream is not None:
            raise RuntimeError("close the active stream before warmup")
        images = self.prepare(frames).to(self.device)
        if not self.config.scale_frames < images.shape[1] <= self.config.max_frames:
            raise ValueError(
                "warmup needs the full prefix plus at least one online frame"
            )
        passes = 3 if self._compiled is not None else 1
        for _ in range(passes):
            with self.create_stream(
                output_device=output_device, depth_chunk_size=depth_chunk_size
            ) as stream:
                for frame in images[0]:
                    stream.online(frame)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.metadata["last_warmup"] = {
            "frames": images.shape[1],
            "passes": passes,
            "input_wh": [self.width, self.height],
        }

def _model_device(device):
    target = torch.device(device)
    if target.type == "cpu":
        return torch.device("cpu")
    if target.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("streaming inference requires a BF16-capable CUDA GPU")
    with torch.cuda.device(target):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("this model requires BF16 support")
        return torch.device("cuda", torch.cuda.current_device())


def _require_mi300x(device):
    if torch.version.hip is None or importlib.util.find_spec("triton") is None:
        raise RuntimeError("the experimental MI300X profile requires ROCm PyTorch and Triton")
    arch = torch.cuda.get_device_properties(device).gcnArchName
    if arch.split(":")[0] != "gfx942" or torch.get_default_dtype() != torch.float32:
        raise ValueError("the experimental MI300X profile requires gfx942 and FP32 default dtype")


def load_model(
    checkpoint,
    *,
    config=None,
    device="cuda:0",
    depth=True,
    width=None,
    height=None,
    compile=True,
    max_frames=None,
    backbone_bf16=False,
    mi300x_fast=False,
):
    """Load the published causal weights/config pair. No default weights exist."""
    path, spec, config_path = resolve_checkpoint(checkpoint, config)
    target = _model_device(device)
    if mi300x_fast:
        geometry = (
            spec.width if width is None else width,
            spec.height if height is None else height,
            spec.sliding_window,
        )
        if geometry != (512, 288, 64) or spec.scale_frames != 8 or not depth:
            raise ValueError("the experimental MI300X profile requires 512x288, a 64-frame window and depth")
        if target.type == "cuda":
            _require_mi300x(target)
        backbone_bf16 = True
    if compile and target.type != "cuda":
        raise ValueError("compilation requires a CUDA model")
    for value in (width, height):
        if value is not None and (type(value) is not int or value <= 0 or value % 16):
            raise ValueError("width and height must be positive multiples of 16")
    from .gcr_base import NativeModel

    capacity = spec.max_frames if max_frames is None else max_frames
    if type(capacity) is not int or capacity < spec.scale_frames:
        raise ValueError("max_frames must accommodate the initialization prefix")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        checkpoint_data = torch.load(
            path, map_location="cpu", mmap=True, weights_only=True
        )
        if not isinstance(checkpoint_data, dict):
            raise ValueError("expected a model state dictionary or a model-only export")
        if checkpoint_data.get("training_mode", "causal") != "causal":
            raise ValueError("checkpoint metadata contradicts the causal configuration")
        state = checkpoint_data.get("model", checkpoint_data)
        del checkpoint_data
    native = NativeModel(spec.spatial_rope, max_frames=capacity)
    native.load_state_dict(state, strict=True)
    del state
    # Audit every head before applying an explicitly requested pose-only option.
    if not depth:
        native.depth_head = None
    if backbone_bf16:
        # Cast only Linear/Conv2d backbone weights to BF16 before moving to GPU:
        # autocast already executes these ops in BF16 while keeping norms/RoPE/heads in FP32.
        for module in native.aggregator.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                module.to(dtype=torch.bfloat16)
    native.eval().to(target)
    metadata = {
        "release": "LingBot-Map2 Streaming (causal-only)",
        "checkpoint_sha256": spec.sha256,
        "checkpoint_config": spec.to_dict(),
        "checkpoint_config_path": str(config_path),
        "temporal_capacity": capacity,
        "depth_enabled": depth,
        "attention": "SDPA initialization/frame attention; FlashInfer FA2 paged online",
        "precision": (
            "BF16 backbone Linear/Conv2d weights; FP32 norms, Camera4 and DPT"
            if backbone_bf16
            else "BF16 backbone; FP32 Camera4 and DPT"
        ),
        "compile": False,
    }
    if mi300x_fast:
        native.depth_head.to(memory_format=torch.channels_last)
        metadata.update(
            mi300x_fast_requested=True,
            attention="SDPA initialization/frame attention; experimental ROCm Triton paged online",
            attention_backend_requested="triton",
        )
    model = GCRStream(
        native, replace(spec, max_frames=capacity), metadata,
        width=width, height=height, mi300x_fast=mi300x_fast,
    )
    if compile:
        return model.compile(mode="default") if mi300x_fast else model.compile()
    return model
