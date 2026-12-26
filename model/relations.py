"""Adjacent pairs stored once (east and south). No wrapping at image borders."""
import torch
from torch import nn
import torch.nn.functional as F


def endpoints(x):
    return ((x[..., :-1], x[..., 1:]), (x[..., :-1, :], x[..., 1:, :]))


def combine(messages):
    # Per-edge contributions to the first and second endpoints.
    (left, right), (top, bottom) = messages
    return (F.pad(left, (0,1)) + F.pad(right, (1,0)) +
            F.pad(top, (0,0,0,1)) + F.pad(bottom, (0,0,1,0)))


def degree(x):
    one = torch.ones_like(x[:1,:1])
    return combine(endpoints(one))


class Relations(nn.Module):
    """One instance per six blocks. FF attracts, cross repels, BB damps."""
    def __init__(self, dim):
        super().__init__()
        self.pair = nn.Sequential(nn.Conv2d(2*dim, dim, 1), nn.GELU(), nn.Conv2d(dim, 3, 1))
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, z, grid):
        x = z.transpose(1,2).reshape(z.size(0),z.size(2),*grid)
        scores, messages = [], []
        for a,b in endpoints(x):
            logits = self.pair(torch.cat(((a+b)*0.5, (a-b).abs()),1)).float()
            scores.append(logits)
            ff, cross, bb = logits.softmax(1).split(1,1)
            diff = (ff-cross)*(b-a)
            messages.append((diff-bb*a, -diff-bb*b))
        update = combine(messages)/degree(x)
        return z + (self.gain.tanh()*update.flatten(2).transpose(1,2)).to(z.dtype), scores


class DirectionalDecoder(nn.Module):
    """Pixel residual and directed transition scores on one shared feature grid."""
    def __init__(self, dim):
        super().__init__()
        self.expand = nn.Conv2d(dim, 7*196, 1)
        nn.init.zeros_(self.expand.weight[:196])
        nn.init.zeros_(self.expand.bias[:196])
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, h, coarse):
        raw = F.pixel_shuffle(self.expand(h),14).float()
        base = coarse.float() + raw[:,0:1]
        edges = (raw[:,1:4,:,:-1], raw[:,4:7,:-1,:])
        probs = [e.softmax(1).split(1,1) for e in edges]
        z, deg = base, degree(base)
        for _ in range(2):
            p = z.sigmoid()
            msgs = []
            for (a,b),(keep,enter,exit_) in zip(endpoints(p),probs):
                # In reverse, enter and exit swap. Conditional expected foreground.
                msgs.append((keep*b + exit_, keep*a + enter))
            z = base + 4*self.gain.tanh()*(combine(msgs)/deg-p)
        return z, edges
