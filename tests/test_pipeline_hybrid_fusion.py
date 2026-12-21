"""The inference pipeline returns the hybrid's fused height, as HybridLoss and evaluate-drone do (journal 448; before,
predict_batch returned the stereo branch alone, which predict-drone, the demo and the site app showed as T2)."""
import numpy as np
import torch
import pandas as pd
import pytest
from types import SimpleNamespace
from torch import nn

from treeheight.config import Config
from treeheight.geometry import tree_height
from treeheight.inference.pipeline import TreeHeightPipeline


class FakeHybrid(nn.Module):
    kind = "hybrid"

    def __init__(self, alpha=0.25, h_app=7.0):
        super().__init__()
        self.alpha, self.h_app = alpha, h_app
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, a, b, batch=None, **kw):
        n, _, h, w = a.shape
        disp = torch.linspace(0.0, 30.0, h * w).view(1, 1, h, w).repeat(n, 1, 1, 1)
        return {"disp": [disp], "flow": [], "height": torch.full((n,), self.h_app), "app_feat": torch.zeros(n, 4),
                "fuse": lambda hs, ha, f: (self.alpha * hs + (1 - self.alpha) * ha, torch.full_like(hs, self.alpha))}


class FakeStereo(FakeHybrid):
    kind = "joint"

    def forward(self, a, b, batch=None, **kw):
        out = super().forward(a, b)
        return {"disp": out["disp"], "flow": []}


def run(model):
    cfg = Config()
    cfg.train.amp = False
    pipe = TreeHeightPipeline(model, cfg, device="cpu")
    a = np.zeros((2, 3, 64, 64), np.float32)
    box = np.array([[16, 16, 48, 48]] * 2, np.float32)
    kw = dict(altitude_m=[1000.0] * 2, baseline_m=[300.0] * 2, gsd_m=[0.1] * 2, disp_offset_px=[0.0] * 2)
    return pipe, pipe.predict_batch(a, a, box, **kw), box, kw


def test_hybrid_height_is_the_gate_fusion():
    pipe, res, box, kw = run(FakeHybrid(alpha=0.25, h_app=7.0))
    assert {"height_stereo", "height_app", "alpha"} <= set(res)
    assert np.allclose(res["alpha"], 0.25) and np.allclose(res["height_app"], 7.0)
    assert np.allclose(res["height"], 0.25 * res["height_stereo"] + 0.75 * 7.0, atol=1e-5)
    assert not np.allclose(res["height"], res["height_stereo"])


def test_stereo_height_is_the_one_the_loss_fuses():
    """height_stereo is tree_height of the last disparity with the configured geometry, i.e. HybridLoss's h_st."""
    pipe, res, box, kw = run(FakeHybrid())
    g = pipe.cfg.geometry
    disp = FakeHybrid()(torch.zeros(2, 3, 64, 64), None)["disp"][-1]
    t = {k: torch.as_tensor(np.asarray(v, np.float32)) for k, v in kw.items()}
    h, _, _ = tree_height(disp, torch.as_tensor(box), pipe.calib, z1_region=g.z1_region, top_fraction=g.top_fraction,
                          top_percentile=g.top_percentile, ring_px=g.ring_px, z0_mode=getattr(g, "z0_mode", "ring_median"),
                          ring_percentile=getattr(g, "ring_percentile", 10.0), altitude_m=t["altitude_m"], baseline_m=t["baseline_m"],
                          gsd_m=t["gsd_m"], offset_px=t["disp_offset_px"])
    assert np.allclose(res["height_stereo"], h.numpy(), atol=1e-5)


def test_models_without_a_gate_keep_the_stereo_height():
    _, res, _, _ = run(FakeStereo())
    assert "alpha" not in res and "height_stereo" not in res


class FakeSingle(nn.Module):
    kind = "single"

    def forward(self, a, b):
        return {"height": torch.full((len(a),), 12.5)}


def test_single_image_pipeline_returns_height_without_spatial_maps():
    _, result, _, _ = run(FakeSingle())
    assert np.allclose(result["height"], 12.5)
    assert np.allclose(result["z1"], 12.5) and np.allclose(result["z0"], 0)
    assert all(result[k] is None for k in ("disp", "flow", "height_map"))


def test_show_single_image_checkpoint_renders_without_disparity(tmp_path, monkeypatch):
    from treeheight.cli.main import cmd_show
    from treeheight.data.instances import Instance, save_instance

    instance = Instance(patch_a=torch.zeros(3, 32, 32), patch_b=torch.zeros(3, 32, 32),
        height_m=12., plot_id="p", centroid_utm=(0., 0.), altitude_m=50., bbox_px=(8., 8., 24., 24.),
        gsd_m=.1, baseline_m=5.)
    path = save_instance(tmp_path / "tree.pt", instance)
    pipe, _, _, _ = run(FakeSingle())
    monkeypatch.setattr(TreeHeightPipeline, "from_checkpoint", lambda *a: pipe)
    out = tmp_path / "figure.png"
    cmd_show(SimpleNamespace(instance=path, checkpoint="single.pt", device="cpu", out=out))
    assert out.stat().st_size > 1000


def _drone_inputs(monkeypatch, direction):
    from treeheight.inference import drone
    from treeheight.geometry import ScaleCalibration

    meta = SimpleNamespace(to_dict=lambda: {})
    monkeypatch.setattr(drone, "read_drone_meta", lambda p: meta)
    monkeypatch.setattr(drone, "load_rgb", lambda p: np.full((1024, 1024, 3), 100, dtype=np.uint8))
    monkeypatch.setattr(drone, "sift_matches", lambda *a: None)
    geom = drone.DronePairGeometry(focal_px=500.0, altitude_m=50.0, baseline_m=5.0,
        ground_disparity_px=50.0, direction_xy=direction, n_matches=100, source="test")
    monkeypatch.setattr(drone, "solve_pair_geometry", lambda *a: geom)
    monkeypatch.setattr(drone, "dominant_translation", lambda *a: (None, None, None, None))
    monkeypatch.setattr(drone, "keypoint_baseline", lambda boxes, *a: boxes)
    cfg = Config()
    cfg.data.patch_size = 256
    model = FakeHybrid()
    model.calib = ScaleCalibration()
    return drone, TreeHeightPipeline(model, cfg, "cpu")


@pytest.mark.parametrize("angle", [0, 90, 22])
def test_drone_predict_uses_the_saved_dataset_bbox_and_keeps_base_calibration(monkeypatch, angle):
    direction = (float(np.cos(np.deg2rad(angle))), float(np.sin(np.deg2rad(angle))))
    drone, pipe = _drone_inputs(monkeypatch, direction)
    original = pipe.model.calib
    seen = {}

    def predict(self, a, b, bbox, **kw):
        seen.update(bbox=bbox, calib=self.model.calib)
        return {"height": np.ones(len(a)), "z1": np.ones(len(a)), "z0": np.zeros(len(a))}

    monkeypatch.setattr(TreeHeightPipeline, "predict_batch", predict)
    boxes = pd.DataFrame([{"x0": 462., "y0": 502., "x1": 562., "y1": 522., "score": 1.}])
    result, _ = drone.run_drone_pair(pipe, "a.jpg", "b.jpg", boxes=boxes, log=lambda *a: None)
    ext = 0.5 * np.hypot(100., 20.) / result.scale.iloc[0]
    assert np.allclose(seen["bbox"][0], [128-ext, 128-ext, 128+ext, 128+ext])
    assert seen["calib"].model == "perspective"
    assert seen["calib"].focal_px is None  # per-pair effective GSD determines focal length
    assert pipe.model.calib is original and pipe.calib.model == "ortho_dtm"


def test_drone_without_detected_crowns_returns_an_empty_table(monkeypatch):
    drone, pipe = _drone_inputs(monkeypatch, (1., 0.))
    monkeypatch.setattr(drone, "detect_crowns_green", lambda *a: pd.DataFrame(columns=["x0", "y0", "x1", "y1", "score"]))
    result, info = drone.run_drone_pair(pipe, "a.jpg", "b.jpg", log=lambda *a: None)
    assert result.empty and info["n_boxes"] == 0
    assert {"height_pred_m", "in_frame", "z1", "z0"} <= set(result.columns)
