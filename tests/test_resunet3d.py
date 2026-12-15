import numpy as np
import pytest
import torch

from src.losses import dice_ce_loss, soft_dice_loss
from src.models.resunet3d import ResConvBlock, ResUNet3D, count_parameters


def test_output_shape_and_gradients_reach_every_parameter():
    net = ResUNet3D(widths=(4, 8, 16, 32), bottleneck=40, dropout=0.0)
    x = torch.randn(2, 4, 32, 32, 32)
    out = net(x)
    assert out.shape == (2, 4, 32, 32, 32)
    dice_ce_loss(out, torch.randint(0, 4, (2, 1, 32, 32, 32))).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_parameter_count_of_the_published_layout():
    # Hand count of the layout in SegGuidedNet Section 3.2.2 (two 3x3x3 convs per block, concatenated
    # skips). The paper's table says about 7.8 M; see reports/r0-spec.md for this disagreement.
    assert count_parameters(ResUNet3D()) == pytest.approx(16.85e6, rel=0.01)


def test_projection_only_when_channels_change():
    assert isinstance(ResConvBlock(8, 8, 0.0).project, torch.nn.Identity)
    assert isinstance(ResConvBlock(8, 16, 0.0).project, torch.nn.Conv3d)


def test_size_must_be_divisible_by_16():
    with pytest.raises(ValueError):
        ResUNet3D(widths=(2, 4, 8, 16), bottleneck=20)(torch.randn(1, 4, 24, 32, 32))


def test_loss_perfect_wrong_and_background_ignored():
    y = torch.zeros(1, 1, 8, 8, 8, dtype=torch.long)
    y[0, 0, :2], y[0, 0, 2:4], y[0, 0, 4:6] = 1, 2, 3
    perfect = torch.nn.functional.one_hot(y[:, 0], 4).movedim(-1, 1).float() * 40
    assert dice_ce_loss(perfect, y).item() == pytest.approx(0, abs=1e-4)
    all_background = torch.zeros_like(perfect)
    all_background[:, 0] = 40
    assert soft_dice_loss(all_background, y).item() == pytest.approx(1, abs=1e-3)


def test_loss_matches_monai():
    from monai.losses import DiceCELoss
    torch.manual_seed(0)
    logits, y = torch.randn(2, 4, 12, 12, 12), torch.randint(0, 4, (2, 1, 12, 12, 12))
    ref = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, smooth_nr=1e-5, smooth_dr=1e-5)
    assert dice_ce_loss(logits, y).item() == pytest.approx(ref(logits, y).item(), abs=1e-5)
