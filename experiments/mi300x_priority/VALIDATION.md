# MI300X profile validation

## Cold-cache validation of the pose modulation fix

A serial versus parallel replay used the same camera token, frame index,
and historical KV at University frame 112 (zero-based). The input, token
normalization, embedding and SiLU output matched exactly. The first
difference was in the first refinement's FP32 pose modulation projection.
Its 16 outputs at offsets 192–207 differed, with maximum absolute error
0.2939856. The fix runs that single-token linear projection with a Triton
FP32 matrix-vector kernel in the opt-in camera graph.

Triton and Inductor both started empty. Each of the four runs loaded the
verified gfx942 priority code object. Single MI300X ran 512 × 288 with a
64-frame window, BF16 backbone and encoder, and one-frame lookahead.
Throughput and P95 use frame index 80 onward. All depth pixels and all
camera-to-world matrices were compared with the accepted downstream
48 FPS run. The four replays covered 1,220 frames and 179,896,320 depth
pixels. Every output was finite.

| Sequence | Repeat | Frames | Full-window FPS | P95 frame time | Max full-depth relative error | Max pose matrix absolute error |
|---|---:|---:|---:|---:|---:|---:|
| Courthouse | 1 | 286 | 48.027 | 21.060 ms | 0.1800% | 2.98e-07 |
| Courthouse | 2 | 286 | 48.068 | 21.037 ms | 0.1857% | 2.98e-07 |
| University | 1 | 324 | 47.839 | 21.084 ms | 0.3754% | 4.77e-07 |
| University | 2 | 324 | 47.897 | 21.061 ms | 0.2647% | 4.77e-07 |

No depth pixel exceeded 1% relative error. The largest error at a prior
outlier location was 0.0156%. Maximum translation and rotation differences
were 5.36e-07 model units and 1.75e-05 degrees.

The ROCm suite passed four tests, including tail-page and KV rollback
coverage. One NVIDIA-only test was skipped. On GB10, the CUDA default
FlashInfer path rebuilt from an empty cache and matched upstream main's
SDPA comparison (maximum absolute error 0.001953125 over three BF16 frames).
Three CUDA tests passed and two ROCm tests were skipped. Two tests passed
with the GPU hidden. A small synthetic checkpoint exercised strict loading
and the eager CameraHead on CPU and CUDA.

## Earlier upstream candidate before the pose modulation fix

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

On the retry caches, moving the depth head to a side stream and running
the camera head on the main stream still produced non-finite intrinsics. Using persistent buffers for the camera token, frame index,
and pose did not pass either. Three runs reported non-finite intrinsics
and the completed University run had a maximum sampled depth error of
116.99%. The diagnostic saw a zero FoV directly in the emitted pose
encoding on failed frames, yielding an infinite focal length.

The original concurrent graph was also replayed three times after detecting
a bad University frame, before advancing the stream or committing its KV
slot. The three replays produced different pose vectors with finite output.
Their maximum absolute depth differences from the failed replay were under
0.00047. This shows that a finite-only check would miss the pose instability.

A separate source-only trial recovered 48 compiler launch decisions by
matching generated Triton bodies, argument signatures and size hints.
This raised coverage from 79 to 127 of 130 observed tuner identities.
The cold rebuild verified the expected attention code object and then
stopped in the first Courthouse repeat with a non-finite prediction.

The earlier downstream freeze passed separate cold-cache validation.
Those results apply to the downstream source tree and are independent of
the upstream candidate studied here.
