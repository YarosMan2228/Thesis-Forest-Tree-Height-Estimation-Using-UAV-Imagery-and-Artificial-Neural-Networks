import torch
import pytest

from treeheight.config import Config
from treeheight.losses import JointLoss
from treeheight.models import Corr1DBlock


def test_corr1d_matches_bruteforce():
    torch.manual_seed(0)
    b, c, h, w = 2, 8, 4, 16
    f1, f2 = torch.randn(b, c, h, w), torch.randn(b, c, h, w)
    block = Corr1DBlock(num_levels=2, radius=1)
    block.build_pyramid(f1, f2)
    coords = torch.full((b, 1, h, w), 5.0)  # integer hypothesis x2 = 5 for every pixel
    feats = block.index_pyramid(coords)  # (b, 2*3, h, w): level0 offsets -1,0,+1 then level1
    assert feats.shape == (b, block.out_channels, h, w)
    brute = torch.einsum("bchx,bchy->bhxy", f1, f2) / (c**0.5)  # (b,h,w1,w2)
    for dx, k in ((-1, 0), (0, 1), (1, 2)):
        assert torch.allclose(feats[:, k], brute[..., 5 + dx], atol=1e-4)


def test_joint_model_shapes_and_gradients(small_model):
    torch.manual_seed(0)
    a, b = torch.rand(2, 3, 128, 128), torch.rand(2, 3, 128, 128)
    out = small_model(a, b)
    assert len(out["flow"]) == 2 and len(out["disp"]) == 2
    assert out["flow"][-1].shape == (2, 2, 128, 128)
    assert out["disp"][-1].shape == (2, 1, 128, 128)
    cfg = Config()
    batch = {"patch_a": a, "patch_b": b, "height_m": torch.tensor([12.0, 20.0]), "bbox_px": torch.tensor([[40.0, 40.0, 90.0, 90.0], [30.0, 50.0, 100.0, 110.0]])}
    loss, comps = JointLoss(cfg.loss, cfg.geometry)(out, batch)
    small_model.zero_grad()
    loss.backward()
    assert torch.isfinite(loss)
    enc = next(small_model.feature_encoder.parameters())
    disp_head = small_model.disp_update.flow_head.conv2.weight
    assert enc.grad is not None and enc.grad.abs().sum() > 0
    assert disp_head.grad is not None and disp_head.grad.abs().sum() > 0
    assert comps["h_pred"].shape == (2,)


def test_iteration_override_and_freeze(small_model):
    a, b = torch.rand(1, 3, 128, 128), torch.rand(1, 3, 128, 128)
    out = small_model(a, b, iters_flow=0, iters_disp=3)
    assert out["flow"] == [] and len(out["disp"]) == 3
    small_model.set_encoder_frozen(True)
    assert not next(small_model.feature_encoder.parameters()).requires_grad
    small_model.set_encoder_frozen(False)
    assert next(small_model.feature_encoder.parameters()).requires_grad


def test_hybrid_forward_loss_and_gate():
    import torch

    from treeheight.config import Config
    from treeheight.geometry import ScaleCalibration
    from treeheight.losses import build_criterion
    from treeheight.models import build_model

    cfg = Config.from_yaml(None, ["model.kind=hybrid", "model.variant=small", "model.pretrained=", "model.app_backbone=resnet18",
                                  "model.app_pretrained=", "model.iters_flow=1", "model.iters_disp=2", "geometry.z0_mode=zero"])
    torch.manual_seed(0)
    model = build_model(cfg.model, progress=False)
    crit = build_criterion(cfg, ScaleCalibration.from_config(cfg.geometry))
    batch = {
        "patch_a": torch.rand(2, 3, 128, 128), "patch_b": torch.rand(2, 3, 128, 128), "height_m": torch.tensor([12.0, 20.0]),
        "bbox_px": torch.tensor([[40.0, 40.0, 80.0, 80.0], [32.0, 32.0, 96.0, 96.0]]), "altitude_m": torch.tensor([1000.0, 1000.0]),
        "baseline_m": torch.tensor([300.0, 300.0]), "gsd_m": torch.tensor([0.1, 0.1]), "disp_offset_px": torch.tensor([36.0, 36.0]),
    }
    out = model(batch["patch_a"], batch["patch_b"])
    assert out["height"].shape == (2,) and "disp" in out and callable(out["fuse"])
    total, comps = crit(out, batch)
    assert comps["h_pred"].shape == (2,) and 0.0 < float(comps["alpha"]) < 1.0
    assert abs(float(comps["alpha"]) - 0.5) < 1e-4  # zero-initialised gate = plain average
    total.backward()
    assert model.gate[-1].weight.grad is not None and any(p.grad is not None for p in model.stereo.disp_update.parameters())
    assert all(p.grad is None for p in model.app.backbone.parameters())  # frozen appearance backbone


def test_perspective_appearance_initialization_uses_effective_pair_scale():
    from types import SimpleNamespace
    from treeheight.geometry import ScaleCalibration
    from treeheight.models.hybrid import HybridHeightNet

    cal = ScaleCalibration(model="perspective", altitude_m=50, baseline_m=5, gsd_m=0.1, offset_height_m=12)
    fake = SimpleNamespace(calib=cal)
    batch = {"altitude_m": torch.tensor([50., 50.]), "baseline_m": torch.tensor([5., 5.]),
             "gsd_m": torch.tensor([0.1, 0.2])}
    h = torch.tensor([15., 15.])
    expected = torch.tensor([5.639097744, 2.819548872])
    assert torch.allclose(HybridHeightNet.initial_disparity(fake, h, batch), expected, atol=1e-5)
    batch["disp_offset_px"] = cal.height_to_disparity(torch.full_like(h, 12.),
        altitude_m=batch["altitude_m"], baseline_m=batch["baseline_m"], gsd_m=batch["gsd_m"])
    assert torch.allclose(HybridHeightNet.initial_disparity(fake, h, batch), expected, atol=1e-5)
    assert torch.isfinite(HybridHeightNet.initial_disparity(fake, torch.tensor([50., 70.]), batch)).all()
    cal.offset_height_m = 0
    assert HybridHeightNet.initial_disparity(fake, torch.tensor([15.]), None).item() == pytest.approx(500*5/35)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_appearance_start_is_finite_in_amp_and_inside_the_patch(dtype):
    from torch import nn
    from treeheight.geometry import ScaleCalibration
    from treeheight.models.hybrid import HybridHeightNet

    class App(nn.Module):
        def tokens(self, a):
            return a.mean((2, 3)).unsqueeze(1)

        def head(self, tokens):
            return torch.tensor([50., 70., 49.], dtype=dtype)

    class Stereo(nn.Module):
        def forward(self, a, b, **kwargs):
            start = kwargs["disp_init"].to(dtype)
            assert torch.isfinite(start).all()
            assert (start.abs() <= a.shape[-1] - 1).all()
            return {}

    net = HybridHeightNet.__new__(HybridHeightNet)
    nn.Module.__init__(net)
    net.app, net.stereo, net.feat_reduce = App(), Stereo(), nn.Identity()
    net.app_freeze, net.disp_init, net.conf = True, "appearance", None
    net.calib = ScaleCalibration(model="perspective", altitude_m=50., baseline_m=5., gsd_m=.1, offset_height_m=12.)
    out = net(torch.zeros(3, 3, 32, 32, dtype=dtype), torch.zeros(3, 3, 32, 32, dtype=dtype))
    assert torch.equal(out["disp_init_px"][:2], torch.zeros(2))  # invalid appearance heights use the zero start


def test_hybrid_appearance_disparity_init_changes_start_point():
    import torch

    from treeheight.config import Config
    from treeheight.geometry import ScaleCalibration
    from treeheight.losses import build_criterion
    from treeheight.models import build_model

    ov = ["model.kind=hybrid", "model.variant=small", "model.pretrained=", "model.app_backbone=resnet18", "model.app_pretrained=",
          "model.iters_flow=1", "model.iters_disp=1", "geometry.z0_mode=zero", "model.disp_init=appearance"]
    cfg = Config.from_yaml(None, ov)
    calib = ScaleCalibration.from_config(cfg.geometry)
    torch.manual_seed(0)
    model = build_model(cfg.model, progress=False, calib=calib).eval()
    batch = {"patch_a": torch.rand(2, 3, 128, 128), "patch_b": torch.rand(2, 3, 128, 128), "height_m": torch.tensor([12.0, 30.0]),
             "bbox_px": torch.tensor([[40.0, 40.0, 80.0, 80.0], [32.0, 32.0, 96.0, 96.0]]), "altitude_m": torch.tensor([1000.0, 1000.0]),
             "baseline_m": torch.tensor([300.0, 400.0]), "gsd_m": torch.tensor([0.1, 0.1]), "disp_offset_px": torch.tensor([36.0, 48.0])}
    with torch.no_grad():
        out = model(batch["patch_a"], batch["patch_b"], batch=batch)
        d0 = out["disp_init_px"]
        h_app = out["height"]
        # d0 must invert our height formula for each pair's own calibration, minus the pre-shift
        expect = batch["baseline_m"] * h_app.clamp(min=0) / ((batch["altitude_m"] - h_app.clamp(min=0)) * batch["gsd_m"]) - batch["disp_offset_px"]
        assert torch.allclose(d0, expect, atol=1e-4)
        model.disp_init = "zero"
        out0 = model(batch["patch_a"], batch["patch_b"], batch=batch)
    assert not torch.allclose(out["disp"][-1], out0["disp"][-1])  # the start point changes the result
    crit = build_criterion(cfg, calib)
    model.disp_init = "appearance"; model.train()
    total, comps = crit(model(batch["patch_a"], batch["patch_b"], batch=batch), batch)
    total.backward()
    assert model.app.head.query.grad is not None  # appearance head still trains (through its own loss / the gate)


def test_mol_loss_matches_l1_when_narrow_and_is_lower_for_confident_errors():
    """A4: with alpha -> 1 the MoL NLL is |e| + log 2 (an L1 loss in metres); a large error costs less when the head
    admits uncertainty (small alpha, large beta2) than when it claims confidence."""
    import math

    from treeheight.losses.mol import mol_nll, mol_params, mol_sigma

    pred, target = torch.tensor([10.0, 20.0]), torch.tensor([11.0, 26.0])
    a1, b1 = mol_params(torch.tensor([[20.0, 0.0], [20.0, 0.0]]))  # alpha ~ 1, beta2 = 0
    l1 = mol_nll(pred, target, a1, b1)
    assert abs(float(l1) - ((1.0 + 6.0) / 2 + math.log(2.0))) < 1e-3
    a2, b2 = mol_params(torch.tensor([[20.0, 0.0], [-3.0, 3.0]]))  # second tree: wide component, b2 = e^3 m
    assert float(mol_nll(pred, target, a2, b2)) < float(l1)
    sig = mol_sigma(a2, b2)
    assert float(sig[0]) < 1.05 and float(sig[1]) > 10.0
    assert float(b2.max()) <= 4.0  # clamp


def test_hybrid_confidence_head_gives_sigma_and_trains_with_mol():
    import math

    from treeheight.config import Config
    from treeheight.geometry import ScaleCalibration
    from treeheight.losses import build_criterion
    from treeheight.models import build_model

    cfg = Config.from_yaml(None, ["model.kind=hybrid", "model.variant=small", "model.pretrained=", "model.app_backbone=resnet18",
                                  "model.app_pretrained=", "model.iters_flow=1", "model.iters_disp=2", "geometry.z0_mode=zero",
                                  "model.confidence=true", "loss.height_loss=mol"])
    torch.manual_seed(0)
    model = build_model(cfg.model, progress=False)
    crit = build_criterion(cfg, ScaleCalibration.from_config(cfg.geometry))
    batch = {
        "patch_a": torch.rand(2, 3, 128, 128), "patch_b": torch.rand(2, 3, 128, 128), "height_m": torch.tensor([12.0, 20.0]),
        "bbox_px": torch.tensor([[40.0, 40.0, 80.0, 80.0], [32.0, 32.0, 96.0, 96.0]]), "altitude_m": torch.tensor([1000.0, 1000.0]),
        "baseline_m": torch.tensor([300.0, 300.0]), "gsd_m": torch.tensor([0.1, 0.1]), "disp_offset_px": torch.tensor([36.0, 36.0]),
    }
    out = model(batch["patch_a"], batch["patch_b"])
    assert callable(out["confidence"])
    total, comps = crit(out, batch)
    assert comps["sigma_m"].shape == (2,) and torch.isfinite(total)
    # zero-initialised head: alpha = sigmoid(2), beta2 = 1 -> sigma = alpha + (1 - alpha) e for every tree
    a = 1 / (1 + math.exp(-2.0))
    assert torch.allclose(comps["sigma_m"], torch.full((2,), a + (1 - a) * math.e), atol=1e-4)
    total.backward()
    assert model.conf[-1].weight.grad is not None and model.gate[-1].weight.grad is not None
    # a checkpoint without the head still evaluates: BerHu path, no sigma
    cfg2 = Config.from_yaml(None, ["model.kind=hybrid", "model.variant=small", "model.pretrained=", "model.app_backbone=resnet18",
                                   "model.app_pretrained=", "model.iters_flow=1", "model.iters_disp=2", "geometry.z0_mode=zero"])
    _, comps2 = build_criterion(cfg2, ScaleCalibration.from_config(cfg2.geometry))(build_model(cfg2.model, progress=False)(batch["patch_a"], batch["patch_b"]), batch)
    assert "sigma_m" not in comps2
