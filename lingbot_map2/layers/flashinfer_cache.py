# Copyright 2026 The Robbyant Team Authors. All rights reserved.

"""Paged patch/special KV storage for the native Map2 streaming runtime."""

import collections
import math

import torch


class PagedKVCache:
    """An all-layer append transaction with prefix, window and special-token pages.

    One physical page per frame's patch tokens; all chronological special tokens
    occupy a packed tail. Only page IDs change on eviction or rollback. One free
    patch page and uncommitted special slots protect live state from failed heads.
    Metadata and one attention plan are shared across all layers.
    """

    def __init__(
        self,
        *,
        layers,
        heads,
        dim,
        patches,
        special=5,
        scale=8,
        window=64,
        capacity=1024,
        device="cuda",
        dtype=torch.bfloat16,
        offload_kv=False,
        attention_backend="flashinfer",
    ):
        if min(layers, heads, dim, patches, special, scale, window) <= 0:
            raise ValueError(
                "paged cache dimensions, prefix and window must be positive"
            )
        if capacity < scale:
            raise ValueError("capacity must accommodate the initialization prefix")
        self.layers, self.heads, self.dim = layers, heads, dim
        self.patches, self.special, self.scale, self.window = (
            patches,
            special,
            scale,
            window,
        )
        self.capacity = capacity
        self.device = torch.device(device)
        self.dtype = dtype
        self.offload_kv = bool(offload_kv)
        # One extra patch page makes failed/transient steps independent of eviction.
        self.patch_pages = min(scale + window, capacity) + 1
        self.special_pages = math.ceil((capacity + 1) * special / patches)
        self.total_pages = self.patch_pages + self.special_pages
        layer_shape = (self.total_pages, 2, patches, heads, dim)
        self.attention_backend = attention_backend
        self.attention_kernel = None
        allocate_pool = torch.empty
        if attention_backend == "triton":
            if self.device.type != "cuda" or torch.version.hip is None:
                raise RuntimeError("the experimental Triton cache requires ROCm")
            arch = torch.cuda.get_device_properties(self.device).gcnArchName
            if (
                arch.split(":")[0] != "gfx942"
                or (patches, special, heads, dim) != (576, 5, 16, 64)
                or dtype != torch.bfloat16
                or self.offload_kv
            ):
                raise ValueError("unsupported KV layout for the experimental MI300X profile")
            from .rocm_paged_attention import PagedAttention

            self.attention_kernel = PagedAttention(self.total_pages, self.device)
            allocate_pool = self.attention_kernel.pool
        elif attention_backend != "flashinfer":
            raise ValueError(f"unsupported attention backend {attention_backend!r}")
        if self.offload_kv:
            try:
                self.cpu_pool = [
                    torch.empty(layer_shape, device="cpu", dtype=dtype, pin_memory=True)
                    for _ in range(layers)
                ]
            except RuntimeError:
                self.cpu_pool = [
                    torch.empty(layer_shape, device="cpu", dtype=dtype)
                    for _ in range(layers)
                ]
            self.gpu_buf = torch.empty(layer_shape, device=device, dtype=dtype)
            self.pool = None
        else:
            self.cpu_pool = None
            self.gpu_buf = None
            self.pool = [
                allocate_pool(layer_shape, device=device, dtype=dtype)
                for _ in range(layers)
            ]
        self.active = collections.deque()
        self.free = list(range(self.patch_pages - 1, -1, -1))
        self.count = 0
        self.pending = None
        if attention_backend == "flashinfer":
            import flashinfer

            self.workspace = torch.empty(64 << 20, dtype=torch.uint8, device=device)
            self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, kv_layout="NHD", backend="fa2"
            )

    def begin(self, *, host_page_table=False):
        if self.pending is not None:
            raise RuntimeError("nested append")
        if self.count >= self.capacity:
            raise ValueError("keyframe capacity reached")
        page = self.free[-1]
        active = list(self.active) + [(self.count, page)]
        active = [
            (i, p)
            for i, p in active
            if i < self.scale or i >= max(self.scale, self.count + 1 - self.window)
        ]
        tokens = (self.count + 1) * self.special
        pages = [p for _, p in active] + list(
            range(self.patch_pages, self.patch_pages + math.ceil(tokens / self.patches))
        )
        if host_page_table and self.attention_backend != "triton":
            raise ValueError("host page tables require the experimental Triton backend")
        self.pending = {"page": page, "active": active, "written": set()}
        if self.attention_backend == "triton":
            self.pending.update(
                page_ids=pages if host_page_table else torch.tensor(
                    pages, dtype=torch.int32, device=self.device
                ),
                page_count=len(pages),
                last_len=tokens % self.patches or self.patches,
            )
            return
        self.wrapper.plan(
            torch.tensor(
                [0, self.patches + self.special], dtype=torch.int32, device=self.device
            ),
            torch.tensor([0, len(pages)], dtype=torch.int32, device=self.device),
            torch.tensor(pages, dtype=torch.int32, device=self.device),
            torch.tensor(
                [tokens % self.patches or self.patches],
                dtype=torch.int32,
                device=self.device,
            ),
            self.heads,
            self.heads,
            self.dim,
            self.patches,
            causal=False,
            pos_encoding_mode="NONE",
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )

    def write(self, layer, k, v):
        """[patches+special, heads, dim], specials first, post-RoPE K."""
        if self.pending is None or layer in self.pending["written"]:
            raise RuntimeError("invalid write")
        if k.dtype != self.dtype or v.dtype != self.dtype:
            raise TypeError("no silent KV conversion")
        target_pool = self.cpu_pool[layer] if self.offload_kv else self.pool[layer]
        page = self.pending["page"]
        for bank, x in enumerate((k, v)):
            target_pool[page, bank].copy_(x[self.special :])
            start = self.count * self.special
            done = 0
            while done < self.special:
                p, off = divmod(start + done, self.patches)
                take = min(self.special - done, self.patches - off)
                target_pool[self.patch_pages + p, bank, off : off + take].copy_(
                    x[done : done + take]
                )
                done += take
        self.pending["written"].add(layer)

    def run(self, layer, q):
        if layer not in self.pending["written"]:
            raise RuntimeError("query before write")
        if q.dtype != self.dtype:
            raise TypeError("query dtype mismatch")
        if self.attention_backend == "triton":
            return self.attention_kernel.run(
                q.contiguous(),
                self.pool[layer],
                self.pending["page_ids"],
                self.pending["page_count"],
                self.pending["last_len"],
            )
        if self.offload_kv:
            pool_l = self.cpu_pool[layer]
            used_patch_max = max(p for _, p in self.pending["active"]) + 1
            used_spec = math.ceil((self.count + 1) * self.special / self.patches)
            self.gpu_buf[:used_patch_max].copy_(
                pool_l[:used_patch_max], non_blocking=True
            )
            self.gpu_buf[self.patch_pages : self.patch_pages + used_spec].copy_(
                pool_l[self.patch_pages : self.patch_pages + used_spec],
                non_blocking=True,
            )
            return self.wrapper.run(q.contiguous(), self.gpu_buf)
        return self.wrapper.run(q.contiguous(), self.pool[layer])

    def commit(self):
        if self.pending is None or len(self.pending["written"]) != self.layers:
            raise RuntimeError("incomplete append")
        page = self.free.pop()
        assert page == self.pending["page"]
        self.active.append((self.count, page))
        self.count += 1
        while len(self.active) > self.scale + self.window:
            index, page = self.active[self.scale]
            del self.active[self.scale]
            self.free.append(page)
        self.pending = None

    def rollback(self):
        # Writes affected only a free patch page and invisible special tail slots.
        self.pending = None
