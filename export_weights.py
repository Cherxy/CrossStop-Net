"""Extract the model learned on COD, verifying that the frozen encoder is unchanged."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

import config
from checkpoint import ENCODER_PREFIX, check_backbone, task_state
from model import SaliencyModel


def export(source, target):
    if target.suffix != ".safetensors" or target.exists():
        raise ValueError("Choose a new .safetensors file.")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if (checkpoint["exp_name"], checkpoint["epoch"]) != (config.EXP_NAME, config.EPOCHS):
        raise ValueError(f"Expected {config.EXP_NAME} at epoch {config.EPOCHS}.")
    check_backbone()
    model = SaliencyModel()
    full = checkpoint["model"]
    initial = model.state_dict()
    if full.keys() != initial.keys():
        raise ValueError("Checkpoint keys differ from the model.")
    for key, tensor in full.items():
        if tensor.shape != initial[key].shape or tensor.dtype != initial[key].dtype:
            raise ValueError(f"Shape or dtype mismatch for {key}")
        if key.startswith(ENCODER_PREFIX) and not torch.equal(tensor, initial[key]):
            raise ValueError(f"Encoder changed during training at {key}")
    task = task_state(full)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(task, str(target), metadata={"experiment": config.EXP_NAME,
                                         "epoch": str(checkpoint["epoch"])})
    print(f"Saved {len(task)} tensors to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.source, args.target)
