"""Load full PAFFH checkpoints or the encoder parts of a unimodal checkpoint."""
import inspect

import torch


def load_state(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    options = {
        "weights_only": True
    } if "weights_only" in inspect.signature(torch.load).parameters else {}
    state = torch.load(path, map_location="cpu", **options)
    for key in ("model_state_dict", "state_dict"):
        if key in state:
            return state[key]
    return state


def load_part(module, state, prefix, source):
    weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not weights or not set(module.state_dict()).intersection(weights):
        raise ValueError(f"No {prefix} weights in {source}")
    missing, extra = module.load_state_dict(weights, strict=False)
    if missing or extra:
        print(f"{source.name} {prefix} | missing {len(missing)} keys, unused {len(extra)} keys")
