#!/bin/sh
set -eu

expected_torch='2.13.0+rocm10.0.0'
expected_hip='7.15.26333'

python - "$expected_torch" "$expected_hip" <<'PY'
import sys
import torch

expected_torch, expected_hip = sys.argv[1:]
if torch.__version__ != expected_torch:
    raise SystemExit(f"torch mismatch: expected {expected_torch}, got {torch.__version__}")
if torch.version.hip != expected_hip:
    raise SystemExit(f"HIP mismatch: expected {expected_hip}, got {torch.version.hip}")
if torch.cuda.device_count() != 1:
    raise SystemExit(f"exactly one visible GPU required, got {torch.cuda.device_count()}")
arch = torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0]
if arch != "gfx90a":
    raise SystemExit(f"gfx90a required, got {arch}")
PY

[ "$#" -gt 0 ] || { echo 'no launch command supplied' >&2; exit 2; }
exec "$@"
