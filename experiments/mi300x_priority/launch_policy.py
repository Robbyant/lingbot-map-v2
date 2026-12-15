"""Select source-identified Triton configurations for the MI300X replay."""

from hashlib import sha256
import json
from pathlib import Path

import torch
import triton
from torch._inductor.runtime.triton_heuristics import CachingAutotuner


def _kernel_key(tuner):
    fn = tuner.fn
    source = getattr(fn, "src", None)
    if not isinstance(source, str):
        return None
    signature = dict(
        source_sha256=sha256(source.encode()).hexdigest(),
        name=fn.__name__,
        signature=tuner.triton_meta.get("signature"),
        size_hints=tuner.size_hints,
    )
    return sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()


def _describe(config):
    return dict(
        kwargs=dict(config.kwargs),
        num_warps=config.num_warps,
        num_stages=config.num_stages,
        num_ctas=getattr(config, "num_ctas", 1),
        maxnreg=getattr(config, "maxnreg", None),
    )


def install(path=None):
    path = Path(path) if path else Path(__file__).with_name("launch-configs.json")
    data = json.loads(path.read_text())
    runtime = (str(torch.__version__), torch.version.hip, triton.__version__)
    if runtime != tuple(data["runtime"]):
        raise RuntimeError("The MI300X source launch policy requires its recorded PyTorch, HIP and Triton versions")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    if arch.split(":")[0] != "gfx942":
        raise RuntimeError("The MI300X source launch policy requires gfx942")

    # Async compile workers instantiate their own autotuners. Keep
    # compilation in the benchmark process so source choices apply there.
    from torch._inductor import config as inductor_config
    inductor_config.compile_threads = 1

    entries = data["kernels"]
    initialize = CachingAutotuner.__init__
    launch = CachingAutotuner.run
    matched = set()
    unmatched = {}
    verified = set()

    def configure(tuner, *args, **kwargs):
        initialize(tuner, *args, **kwargs)
        key = _kernel_key(tuner)
        entry = entries.get(key)
        if entry is None:
            unmatched[key or tuner.filename] = str(getattr(tuner.fn, "__name__", tuner.filename))
            return
        config = triton.Config(**entry["config"])
        config.found_by_coordesc = True
        tuner.configs = [config]
        tuner.inductor_meta["coordinate_descent_tuning"] = False
        tuner.inductor_meta["dynamic_scale_rblock"] = False
        tuner._mi300x_source_launch = (key, entry["config"])
        matched.add(key)

    def verify(tuner, *args, **kwargs):
        result = launch(tuner, *args, **kwargs)
        chosen = getattr(tuner, "_mi300x_source_launch", None)
        if chosen is not None and chosen[0] not in verified:
            if len(tuner.launchers) != 1 or _describe(tuner.launchers[0].config) != chosen[1]:
                raise RuntimeError(f"Unexpected launcher for {tuner.fn.__name__}")
            verified.add(chosen[0])
        return result

    CachingAutotuner.__init__ = configure
    CachingAutotuner.run = verify

    def report():
        return dict(matched=len(matched), verified=len(verified), unmatched=dict(unmatched))

    return report
