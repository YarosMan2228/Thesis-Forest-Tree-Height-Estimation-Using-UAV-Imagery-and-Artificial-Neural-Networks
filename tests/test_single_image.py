import torch

from treeheight.config import Config
from treeheight.losses import build_criterion
from treeheight.models import build_model
from treeheight.models.single_image import SingleImageHeightNet, SingleImageLoss


def test_single_image_forward_and_loss():
    net = SingleImageHeightNet(backbone="resnet18", pretrained=False)
    a = torch.rand(2, 3, 128, 128)
    out = net(a, torch.rand(2, 3, 128, 128))
    assert out["height"].shape == (2,)
    cfg = Config()
    loss, comps = SingleImageLoss(cfg.loss)(out, {"height_m": torch.tensor([10.0, 20.0])})
    loss.backward()
    assert torch.isfinite(loss) and comps["h_pred"].shape == (2,) and float(comps["z0"].sum()) == 0.0
    assert net.head.query.grad is not None


def test_build_model_and_criterion_by_kind():
    cfg = Config()
    cfg.model.kind = "single"
    cfg.model.backbone = "resnet18"
    cfg.model.pretrained = ""
    model = build_model(cfg.model)
    assert isinstance(model, SingleImageHeightNet)
    crit = build_criterion(cfg)
    assert isinstance(crit, SingleImageLoss)
    cfg.model.kind = "joint"
    assert not isinstance(build_criterion(cfg), SingleImageLoss)
