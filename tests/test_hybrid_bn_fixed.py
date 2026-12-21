"""Check BN buffers and head gradients, without downloading model weights."""
import pytest
import torch
from torch import nn

from treeheight.models.hybrid import HybridHeightNet


@pytest.mark.parametrize('fixed', [False, True])
def test_bn_buffers_across_train_eval_cycles(fixed):
    model = HybridHeightNet.__new__(HybridHeightNet)
    nn.Module.__init__(model)
    model.app_bn_fixed = fixed
    model.app = nn.Module()
    model.app.backbone = nn.Sequential(nn.BatchNorm2d(3))
    model.app.head = nn.Linear(3, 1)
    model.stereo = nn.BatchNorm2d(3)
    model.gate = nn.Linear(3, 1)
    bn = model.app.backbone[0]
    for param in model.app.backbone.parameters():
        param.requires_grad_(False)
    original = {name: value.clone() for name, value in bn.named_buffers()}
    for _ in range(2):
        model.eval()
        assert not model.app.head.training
        assert model.train() is model
        assert model.app.head.training and model.gate.training and model.stereo.training
        assert bn.training is (not fixed)
        features = model.app.backbone(torch.randn(4, 3, 8, 8) + 5).mean((2, 3))
        model.app.head(features).sum().backward()
    assert model.app.head.weight.grad is not None
    assert model.app.head.weight.grad.abs().sum() > 0
    for name, value in bn.named_buffers():
        assert torch.equal(original[name], value) is fixed


def test_default_preserves_historical_behavior():
    from treeheight.config import ModelConfig
    assert ModelConfig().app_bn_fixed is False
