# MI300X profile validation

## Full-length Bund follow-up

The 480-frame Bund replay exposed another unstable FP32 camera projection
under parallel HIP Graph replay. At zero-based frame 14, a same-input,
same-KV serial/parallel comparison matched through trunk LayerNorm. The
first difference was in the first refinement's pose MLP input projection.
Its first 64 outputs differed, with maximum absolute error 2.3721.
The opt-in graph now uses the FP32 Triton projection for the remaining
conditioning and pose MLP linear operations.

This source rebuild started with empty Triton and Inductor caches. All six
replays verified the expected gfx942 attention code object. Every Bund
input was committed in order. FPS and P95 use frame index 80 onward.

| Sequence | Repeat | Frames | Full-window FPS | P95 frame time |
|---|---:|---:|---:|---:|
| Courthouse | 1 | 286 | 48.222 | 20.945 ms |
| Courthouse | 2 | 286 | 48.466 | 20.883 ms |
| University | 1 | 324 | 48.415 | 20.885 ms |
| University | 2 | 324 | 48.421 | 20.893 ms |
| Bund | 1 | 480 | 47.571 | 21.337 ms |
| Bund | 2 | 480 | 47.465 | 21.430 ms |

The full Courthouse and University outputs were compared with the accepted
downstream frozen replay. The maximum relative depth error was 0.2807%,
the largest difference at a prior outlier position was 0.0258%, and the
maximum absolute pose matrix difference was 9.54e-07.

Bund P99 frame times were 21.446, 21.546 ms. The two Bund runs matched bit-for-bit
on camera-to-world matrices, encoded poses, and intrinsics. Across
70,778,880 paired depth pixels, the largest repeat-to-repeat
relative error was 0.2134%. No depth pixel
exceeded 1% in any of the comparisons above, and all outputs were finite.

## Public-input reproduction with 07509ea

A fresh source export on Ubuntu 24.04 and Python 3.12 used the pinned public
checkpoint and frame archives from the README. The run checked their SHA-256
digests and extracted both frame archives into the new input directory. A new
output directory provided empty Triton and Inductor caches. The run enabled
full output capture and used repeat one as its depth reference for each scene.

| Sequence | Repeat | Full-window FPS | P95 frame time |
|---|---:|---:|---:|
| Courthouse | 1 | 48.372 | 20.878 ms |
| Courthouse | 2 | 48.449 | 20.889 ms |
| University | 1 | 48.268 | 20.907 ms |
| University | 2 | 48.167 | 20.999 ms |

The maximum sampled depth difference between repeats was 0.1483%.
A separate full comparison against the previously accepted frozen replay
covered all 1,220 frames. Maximum depth relative error was 0.2667%,
maximum absolute pose matrix error was 4.77e-07, and the largest error at
a previously reported outlier location was 0.0257%. Every output was finite,
with zero depth pixels above 1%.

The direct MI300X API also loaded the published checkpoint with default
compilation and enabled HIP Graph replay. Two transient attempts kept
both the stream frame count and KV count unchanged. Committing the same
frame advanced both counts by one. The transient and committed outputs
had identical poses and intrinsics, with a maximum relative depth
difference of 0.0725%.

The ROCm suite passed five tests, including a rollback and retry over an
unpublished KV page. The NVIDIA GB10 run rebuilt FlashInfer in an empty cache.
Its three BF16 outputs matched upstream main byte-for-byte, and both had
a maximum absolute error of 0.001953125 against SDPA. A small synthetic
checkpoint covered strict loading, default CPU Hub and CUDA local loading,
and eager camera outputs. The CUDA suite passed three tests and skipped
three ROCm cases. With the GPU hidden, two CPU tests passed.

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

The ROCm suite passed four tests, including tail-page coverage. One NVIDIA-only test was skipped. On GB10, the CUDA default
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

The ROCm tests passed four cases, including tail-page coverage.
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
