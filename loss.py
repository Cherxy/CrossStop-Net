import torch
import torch.nn as nn


class BinaryIoULoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred_logits)
        inter = (pred * target).sum(dim=(2, 3))
        union = (pred + target - pred * target).sum(dim=(2, 3))
        iou = (inter + self.eps) / (union + self.eps)
        return 1.0 - iou.mean()


class SaliencyLoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, iou_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.iou = BinaryIoULoss()
        self.bce_weight = bce_weight
        self.iou_weight = iou_weight

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_logits = pred_logits.float()
        return self.bce_weight * self.bce(pred_logits, target) + self.iou_weight * self.iou(pred_logits, target)
