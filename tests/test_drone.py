import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

from treeheight.inference.drone import (  # noqa: E402
    DroneFrameMeta,
    detect_crowns_green,
    dominant_translation,
    extract_aligned_patch,
    keypoint_baseline,
    sift_matches,
    solve_pair_geometry,
)


def _texture(rng, h=600, w=800):
    """SIFT-friendly synthetic ground: smooth multi-scale noise plus sharp random discs."""
    from treeheight.data.synthetic import smooth_noise

    base = smooth_noise(rng, max(h, w), scales=(4, 16, 64))[:h, :w]
    img = np.stack([base * 120 + 60, base * 140 + 70, base * 90 + 40], axis=-1).astype(np.uint8)
    for _ in range(250):
        cx, cy, r = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10)), int(rng.integers(3, 12))
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(img, (cx, cy), r, col, -1)
    return img


def test_sift_recovers_known_shift():
    rng = np.random.default_rng(0)
    a = _texture(rng)
    b = np.roll(a, shift=(7, -35), axis=(0, 1))  # b(x, y) = a(x + 35, y - 7)  -> A->B displacement (-35, +7)
    m = sift_matches(a, b, max_dim=800)
    dx, dy, n, inl = dominant_translation(m)
    assert n > 50 and abs(dx + 35) < 1.0 and abs(dy - 7) < 1.0
    meta = DroneFrameMeta(path="a", width=800, height=600, focal_px=2000.0, relative_altitude_m=50.0)
    g = solve_pair_geometry(meta, meta, m)
    assert abs(g.ground_disparity_px - np.hypot(35, 7)) < 1.0
    assert abs(g.baseline_m - g.ground_disparity_px * 50.0 / 2000.0) < 1e-6 and g.source == "ground_disparity"
    # baseline direction = opposite to the A->B translation of ground points
    assert g.direction_xy[0] > 0.97


def test_extract_aligned_patch_rotation_and_scale():
    img = np.zeros((300, 300, 3), np.uint8)
    img[150, 200] = 255  # marker 50 px to the right of the centre
    # +x axis pointing "down" in the image (angle 90 deg): the marker should appear 50 px *above* the centre... no:
    # patch x-axis = image direction (0,1); marker offset (50,0) in image = (0,-50)?  compute via the map instead
    p = extract_aligned_patch(img, (150, 150), np.pi / 2, 1.0, 128)
    ys, xs = np.nonzero(p[0] > 0.5)
    assert len(xs) >= 1
    # image offset (50, 0) expressed in patch axes: x' = dot(offset, (cos, sin)) = 0, y' = dot(offset, (-sin, cos)) = -50
    assert abs(xs.mean() - 64) < 1.5 and abs(ys.mean() - (64 - 50)) < 1.5
    p2 = extract_aligned_patch(img, (150, 150), 0.0, 2.0, 128)  # scale 2: marker at +25 px
    ys2, xs2 = np.nonzero(p2[0] > 0.1)
    assert abs(xs2.mean() - (64 + 25)) < 1.5 and abs(ys2.mean() - 64) < 1.5


def test_green_detector_finds_blobs():
    img = np.full((400, 400, 3), 200, np.uint8)  # snow
    for cx, cy in ((100, 100), (300, 250)):
        cv2.circle(img, (cx, cy), 30, (40, 140, 40), -1)
    boxes = detect_crowns_green(img, downscale=2, min_area_px=200)
    assert len(boxes) == 2 and set(boxes.columns) >= {"x0", "y0", "x1", "y1", "score"}
    assert all((boxes.x1 - boxes.x0).between(50, 70))


def test_keypoint_baseline_math():
    geom = solve_pair_geometry.__wrapped__ if hasattr(solve_pair_geometry, "__wrapped__") else None
    from treeheight.inference.drone import DronePairGeometry

    g = DronePairGeometry(focal_px=2000.0, altitude_m=50.0, baseline_m=5.0, ground_disparity_px=200.0, direction_xy=(1.0, 0.0), n_matches=10, source="argument")
    # ground points move by -200 px (A->B), a 10 m crown top by -f*B/(H-h) = -250 px
    inl = pd.DataFrame({"xa": [10, 20, 30, 40, 100], "ya": [10, 20, 30, 40, 100], "dx": [-200, -200, -200, -200, -250], "dy": [0, 0, 0, 0, 0]})
    boxes = pd.DataFrame([{"x0": 90, "y0": 90, "x1": 110, "y1": 110, "score": 1.0}])
    res = keypoint_baseline(boxes, inl, g, ring_px=100)
    assert abs(res["height_keypoints_m"].iloc[0] - 10.0) < 1e-6
