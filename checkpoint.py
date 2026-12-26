"""Load the paper weights or a full training checkpoint for inference."""
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file

import config
from model import SaliencyModel


ENCODER_PREFIX = "backbone.backbone."
EVA_SHA256 = "1b54182f1f92613b96bc9e325f3795bde38bd1708233bb77a07d5c52eed2d638"


def check_backbone():
    path = Path(config.local_eva02_weight_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing EVA-02 at {path}. See README or set EVA02_WEIGHTS.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != EVA_SHA256:
        raise ValueError("EVA-02 SHA-256 mismatch. Check the backbone file in the README.")


def task_state(state):
    # Keep all buffers, including the running statistics of the fusion layers.
    return {k: v for k, v in state.items() if not k.startswith(ENCODER_PREFIX)}


def load_model(path, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".safetensors":
        check_backbone()
        model = SaliencyModel()
        task = load_file(str(path), device="cpu")
        state = model.state_dict()
        expected = task_state(state).keys()
        if task.keys() != expected:
            raise ValueError(f"Unexpected task weights: missing {expected - task.keys()}, "
                             f"extra {task.keys() - expected}")
        state.update(task)
    else:
        checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if checkpoint.get("exp_name", config.EXP_NAME) != config.EXP_NAME:
            raise ValueError(f"Wrong experiment: {checkpoint['exp_name']}")
        state = checkpoint.get("model", checkpoint)
        model = SaliencyModel()
        print("Checkpoint epoch", checkpoint.get("epoch"))
    model.load_state_dict(state, strict=True)
    print("Loaded", path)
    return model.to(device).eval()
