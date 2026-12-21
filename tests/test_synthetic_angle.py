"""Baseline-angle mechanism on the synthetic bench (journal 211, audit critic item M7; registry A4a).

Real L1 pairs keep a residual baseline angle after the transpose/flip alignment (median 22 deg, p90 41 deg, journal 206).
The pre-shift of window B follows the full baseline vector, so a crown apex of height h keeps an unmatched residual shift
(d(h) - d0) * sin(theta) along y that a 1-D correlation along x cannot see.  Until 15.09 the synthetic renderer produced only
axis-aligned baselines (SyntheticParams.random_baseline_axis), so the earlier synthetic validation could not show the defect.

The measurement uses the EXACT height maps of both views (the renderer's seen_h), cut with the pipeline's own window
extraction and aligned/rotated by the pipeline's own code: (a) apex displacement between patch A and patch B, (b) the height a
row-wise (1-D) reader sees in patch B on the apex row of patch A - the stereo branch's view of the pair.  Texture matching is
deliberately not used: in DTM-orthorectified views a crown is smeared along the baseline (base fixed, apex displaced), so a
rigid patch matcher is biased regardless of the angle."""
from __future__ import annotations

import numpy as np
import pytest

from treeheight.data.synthetic import SyntheticParams, extract_instances, make_textures, render_view
from treeheight.geometry import ScaleCalibration

CALIB = ScaleCalibration(altitude_m=1000, gsd_m=0.1, baseline_m=370)
APEX = 30.0


def _scene(theta_deg: float, seed: int = 3) -> tuple[dict, SyntheticParams, np.ndarray]:
    rng = np.random.default_rng(seed)
    p = SyntheticParams(scene_px=640, ray_steps=160, blur_sigma=0.0, noise_std=0.0, baseline_angle_deg=theta_deg)
    s = p.scene_px
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    r, cx, cy = 24, 330.0, 300.0
    d = np.hypot(xx - cx, yy - cy) / r
    hf = (APEX * np.sqrt(np.clip(1 - d**2, 0, 1))).astype(np.float32)
    tid = np.where(d < 1, 0, -1).astype(np.int32)
    trees = [{"id": 0, "cx": cx, "cy": cy, "r": r, "h": APEX, "kind": "dome", "color": [0.2, 0.5, 0.15]}]
    ground, crown = make_textures(rng, hf, tid, trees, p)
    b_px = CALIB.baseline_m / CALIB.gsd_m
    th = np.radians(theta_deg)
    na = (250.0, 250.0)
    nb = (na[0] + b_px * float(np.cos(th)), na[1] + b_px * float(np.sin(th)))
    va, ha, ia = render_view(hf, tid, ground, crown, na, CALIB, p, rng)
    vb, hb, _ = render_view(hf, tid, ground, crown, nb, CALIB, p, rng)
    scene = {"hf": hf, "tid": tid, "trees": trees, "view_a": va, "view_b": vb, "seen_h_a": ha, "seen_id_a": ia,
             "nadir_a": na, "nadir_b": nb}
    return scene, p, hb


def _instance(theta: float, rotate: bool):
    scene, p, hb = _scene(theta)
    (inst,) = extract_instances(scene, p, CALIB, "t", rotate_to_baseline=rotate, view_b_maps={"hmap": hb})
    return inst


def _apex(hm: np.ndarray) -> tuple[int, int]:
    y, x = np.unravel_index(int(np.argmax(hm)), hm.shape)
    return int(y), int(x)


@pytest.mark.parametrize("theta", [0.0, 22.0])
def test_align_only_leaves_residual_y_shift_proportional_to_sin_theta(theta):
    inst = _instance(theta, rotate=False)
    ha, hb = inst.height_map.numpy(), inst.extra["maps"]["hmap_b"]
    (ya, xa), (yb, xb) = _apex(ha), _apex(hb)
    d_res = float(CALIB.height_to_disparity(APEX)) - inst.disp_offset_px   # ~69 px: residual after the 12 m pre-shift
    th = np.radians(theta)
    assert abs((xb - xa) + d_res * np.cos(th)) <= 3, (theta, xb - xa, d_res)
    assert abs((yb - ya) + d_res * np.sin(th)) <= 3, (theta, yb - ya, d_res)
    if theta > 0:
        assert (ya - yb) >= 20   # a 30 m apex at 22 deg sits ~26 px off its row - more than the crown radius (24 px)


@pytest.mark.parametrize("theta", [0.0, 22.0])
def test_rotate_to_baseline_puts_the_apex_on_the_same_row(theta):
    inst = _instance(theta, rotate=True)
    assert inst.orientation.startswith("R") and abs(inst.baseline_vec_m[1]) < 1e-6
    ha, hb = inst.height_map.numpy(), inst.extra["maps"]["hmap_b"]
    (ya, xa), (yb, xb) = _apex(ha), _apex(hb)
    d_res = float(CALIB.height_to_disparity(APEX)) - inst.disp_offset_px
    assert abs(yb - ya) <= 2, (theta, yb - ya)
    assert abs((xa - xb) - d_res) <= 4, (theta, xa - xb, d_res)
    # the crown box keeps its size after rotation (journal 210) and still contains the apex
    x0, y0, x1, y1 = inst.bbox_px
    assert x0 <= xa <= x1 and y0 <= ya <= y1


def test_row_reader_underestimates_tall_tree_with_align_only_but_not_with_rotation():
    """What a 1-D (row-wise) correlation can see: the height present in patch B on the apex row of patch A."""
    seen = {}
    for theta in (0.0, 22.0):
        for rot in (False, True):
            inst = _instance(theta, rot)
            ha, hb = inst.height_map.numpy(), inst.extra["maps"]["hmap_b"]
            ya, _ = _apex(ha)
            seen[(theta, rot)] = float(hb[ya].max())
    print("height visible on the apex row of patch B (theta, rotate):", seen)
    assert seen[(0.0, False)] > APEX - 1.0
    assert seen[(22.0, True)] > APEX - 1.0
    assert seen[(22.0, False)] < APEX - 5.0, seen   # align-only at 22 deg: the apex is off the row, the reader sees a lower flank
