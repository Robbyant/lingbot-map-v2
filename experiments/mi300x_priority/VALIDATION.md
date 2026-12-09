# MI300X profile validation

## Upstream candidate based on 6d38be3

Single MI300X (gfx942), PyTorch 2.10.0+rocm7.0, and Triton 3.6.0.
The benchmark used 512 × 288 inputs, a 64-frame window, BF16 backbone and
encoder, and one-frame encoder lookahead. Both Triton and Inductor caches
started empty. Each run checked the priority kernel's live gfx942 code object.

The first independent rebuild stopped during Courthouse because a packed
prediction was non-finite. A second independent rebuild completed all four
runs and met the throughput target. One run failed the depth threshold.

| Sequence | Repeat | Frames | Full-window FPS | P95 frame time | Maximum sampled depth error | Sampled pixels above 1% |
|---|---:|---:|---:|---:|---:|---:|
| Courthouse | 1 | 286 | 48.048 | 21.042 ms | 0.1141% | 0 |
| University | 1 | 324 | 47.853 | 21.133 ms | 153.1487% | 92,707 |
| Courthouse | 2 | 286 | 47.786 | 21.094 ms | 0.0968% | 0 |
| University | 2 | 324 | 47.912 | 21.039 ms | 0.1571% | 0 |

The worst observed error was in University's last frame (zero-based frame
323, row 92, column 108). The reference value was 1.570708 and the candidate
value was 3.976227. The corresponding University repeat passed the depth
threshold. Full-window FPS measures frame index 80 onward.

The ROCm tests passed four cases, including tail pages and KV rollback.
The NVIDIA-only case was skipped. On an NVIDIA GB10, the CUDA default cache
path rebuilt FlashInfer from an empty cache. The three-frame BF16 comparison
against SDPA had the same maximum absolute error (0.001953125) as upstream
main on that device. Three CUDA tests passed and two ROCm tests were skipped.
With the GPU hidden, two CPU tests passed and three GPU tests were skipped.
The GB10 test did not include a full checkpoint replay.

Serializing the camera head onto the main GPU stream was a separate
diagnostic on the warmed retry caches. It passed the depth threshold on
three full runs at 45.959–45.981 FPS. These runs used experimental diagnostic
code and did not meet the throughput target.

The earlier downstream freeze passed separate cold-cache validation.
Those results apply to the downstream source tree and are independent of
the upstream candidate studied here.
