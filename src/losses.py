"""R0 loss: soft Dice over NCR, ED and ET plus cross-entropy over all 4 classes (SegGuidedNet eq. 4-5)."""
import torch
import torch.nn.functional as F


def soft_dice_loss(logits, target, eps=1e-5):
    """logits (B,4,D,H,W), target (B,1,D,H,W) with classes 0..3. Background is left out."""
    p = logits.float().softmax(dim=1)[:, 1:]
    t = F.one_hot(target[:, 0].long(), logits.shape[1]).movedim(-1, 1)[:, 1:].float()
    axes = (2, 3, 4)
    dice = (2 * (p * t).sum(axes) + eps) / (p.sum(axes) + t.sum(axes) + eps)
    return 1 - dice.mean()


def dice_ce_loss(logits, target):
    # Computed in 32-bit: sums over millions of voxels overflow 16-bit floats.
    with torch.autocast(logits.device.type, enabled=False):
        logits = logits.float()
        return soft_dice_loss(logits, target) + F.cross_entropy(logits, target[:, 0].long())
