"""Recompute selected frozen blocks during backprop, without changing weights or module names."""
from functools import wraps
import torch
from torch.utils.checkpoint import checkpoint

def recompute_in_train(block):
    forward = block.forward

    @wraps(forward)
    def run(*args, **kwargs):
        if not block.training or not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        return checkpoint(forward, *args, use_reentrant=False, **kwargs)
    block.forward = run

def enable_recompute(model):
    # Frozen blocks are deterministic (no dropout, no running statistics).
    for block in model.backbone.backbone.blocks[1:11]:
        recompute_in_train(block)
