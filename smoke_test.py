"""CPU checks for CRA, DTD and CTC using synthetic inputs only."""

import torch

from model.adapter import CamouflageRelationAdapter
from model.relations import DirectionalDecoder
from objectives import competition, losses


def check_competition():
    # The contour lies at edge 7. A stronger texture edge lies inside the mask.
    mask = torch.zeros(1, 1, 1, 16)
    mask[..., :8] = 1
    rgb = torch.zeros(1, 3, 1, 16)
    rgb[..., 4:] = 1
    for direction, channel, texture in [(0, 2, 3), (1, 1, 11)]:
        scores = torch.zeros(1, 3, 1, 15, requires_grad=True)
        terms = competition(scores, mask, rgb, 0.5)
        assert terms[direction][1] == 1 and terms[1 - direction][1] == 0
        terms[direction][0].backward()
        grad = scores.grad[0, channel, 0]
        assert grad[7] < 0 and grad[texture] > 0
        mask, rgb = mask.flip(-1), rgb.flip(-1)


@torch.no_grad()
def check_transition_direction():
    decoder = DirectionalDecoder(1)
    decoder.expand.weight.zero_()
    bias = decoder.expand.bias.view(7, 14, 14)
    bias.zero_()
    bias[2].fill_(10)  # Enter to the right.
    bias[5].fill_(10)  # Enter downwards.
    decoder.gain.fill_(0.25)
    logits, _ = decoder(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 28, 28))
    assert logits[0, 0, 0, 0] < 0 < logits[0, 0, -1, -1]


def check_forward_backward():
    # One CLS token and four patch tokens. Run one adapter from each stage.
    adapters = [CamouflageRelationAdapter(64) for _ in range(4)]
    decoder = DirectionalDecoder(64)
    tokens = torch.randn(2, 5, 64)
    stages = []
    for adapter in adapters:
        previous_cls = tokens[:, 0]
        tokens, scores = adapter(tokens, 1, torch.ones(1), (2, 2))
        torch.testing.assert_close(tokens[:, 0], previous_cls)
        stages.append(scores)

    features = tokens[:, 1:].transpose(1, 2).reshape(2, 64, 2, 2)
    coarse = torch.randn(2, 1, 28, 28)
    logits, edges = decoder(features, coarse)
    torch.testing.assert_close(logits, coarse)  # Zero residual and gain at init.
    assert edges[0].shape == (2, 3, 28, 27)
    assert edges[1].shape == (2, 3, 27, 28)

    # Horizontal and vertical transects, each with a single hard pair per line.
    mask = torch.zeros_like(coarse)
    mask[0, :, :, :14] = 1
    mask[1, :, 14:, :] = 1
    images = torch.zeros(2, 3, 28, 28)
    images[0, :, :, :10] = 1
    images[1, :, 18:, :] = 1
    output = logits, stages, edges
    with torch.no_grad():
        empty_loss, parts = losses(output, torch.zeros_like(mask), images)
        assert torch.isfinite(empty_loss) and parts[3] == 0 and parts[4] == 0
    loss, parts = losses(output, mask, images)
    assert torch.isfinite(loss) and torch.isfinite(parts).all()
    assert parts[3] > 0 and parts[4] == 56
    loss.backward()
    for module in [*adapters, decoder]:
        for name, param in module.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), name
    assert all(a.cra.pair[-1].weight.grad.abs().sum() > 0 for a in adapters)
    assert decoder.expand.weight.grad.abs().sum() > 0


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    check_competition()
    check_transition_direction()
    check_forward_backward()
    print("PASS: CRA, DTD, bidirectional CTC, empty mask and loss backpropagation")
