"""Loss functions for IS-Net fine-tuning.

The combined BCE + Dice loss is the standard training objective for binary
foreground segmentation. ``isnet_multiscale_loss`` applies it to all six
deeply-supervised side maps produced by :class:`model.ISNetDIS`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation. Inputs are raw logits."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        # Reduce over all spatial dims and channels, keep the batch axis.
        dims = tuple(range(1, probs.ndim))
        intersection = (probs * targets).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Weighted sum of BCE-with-logits and soft Dice loss."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, pos_weight: float | None = None):
        super().__init__()
        pw = torch.tensor([pos_weight]) if pos_weight is not None else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.dice = DiceLoss()
        self.bce_w = bce_weight
        self.dice_w = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_w * self.bce(logits, targets) + self.dice_w * self.dice(logits, targets)


def isnet_multiscale_loss(
    side_outputs: list[torch.Tensor],
    target: torch.Tensor,
    criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``criterion`` to every side output and sum.

    Returns the total loss (used for backprop) and the loss of the primary
    side output ``side_outputs[0]`` (used for logging / model selection).
    """
    losses = [criterion(s, target) for s in side_outputs]
    total = torch.stack(losses).sum()
    return total, losses[0].detach()
