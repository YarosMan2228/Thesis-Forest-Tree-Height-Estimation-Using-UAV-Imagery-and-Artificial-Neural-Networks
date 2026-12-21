"""treeheight.data.lgia (D2, journal 416): CHM from classified points and from LAS, the scan year, the ray-DSM top and the
reference height of a tree seen by a posed camera, with the NEON flags."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from treeheight.data import lgia

F, W, H_IMG = 1000.0, 1280, 720
K = np.array([[F, 0.0, (W - 1) / 2.0], [0.0, F, (H_IMG - 1) / 2.0], [0.0, 0.0, 1.0]])
R_NADIR = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # Z-up map -> camera looking down


def _scene(rng, density=6.0, tree=(20.0, 20.0, 15.0, 3.0), neighbour=None, extent=40.0):
    """Ground z = 100 + 0.02 x (class 2) and one cone tree (class 5) of height h and radius r at (tx, ty)."""
    n = int(extent * extent * density)
    x, y = rng.uniform(0, extent, n), rng.uniform(0, extent, n)
    g = 100.0 + 0.02 * x
    z, cls = g.copy(), np.full(n, 2)
    for t in [tree] + ([neighbour] if neighbour else []):
        tx, ty, h, r = t
        d = np.hypot(x - tx, y - ty)
        cone = np.clip(h * (1 - d / r), 0, None)
        m = cone > 0.5
        z[m], cls[m] = g[m] + cone[m], 5
    return x, y, z, cls


def test_rasters_from_points_chm_and_noise():
    rng = np.random.default_rng(0)
    x, y, z, cls = _scene(rng)
    x, y, z, cls = np.r_[x, 20.2], np.r_[y, 20.2], np.r_[z, 500.0], np.r_[cls, 7]   # a noise point far above
    r = lgia.rasters_from_points(x, y, z, cls, res=1.0, bounds=(0, 0, 40, 40))
    assert r.chm.shape == (40, 40) and np.nanmax(r.chm) == pytest.approx(15.0, abs=1.0) and np.nanmax(r.chm) < 20
    assert r.dtm[20, 30] == pytest.approx(100.0 + 0.02 * 30.5, abs=0.1)
    assert r.sample("chm", [5.0], [5.0])[0] == pytest.approx(0.0, abs=0.05)


def test_gps_time_and_las_roundtrip(tmp_path):
    laspy = pytest.importorskip("laspy")
    when = dt.datetime(2023, 6, 15, 12, 0, tzinfo=dt.timezone.utc)
    t = (when - lgia.GPS_EPOCH).total_seconds() - 1e9
    assert lgia.gps_time_to_datetime(t, True).year == 2023
    # journal 612: a value outside one GPS week is adjusted time even with the flag clear; week time has no date
    assert lgia.gps_time_to_datetime(t, False).year == 2023 and lgia.gps_time_to_datetime(3600.0, False) is None
    rng = np.random.default_rng(1)
    x, y, z, cls = _scene(rng, density=30.0)  # dense enough that the apex cell holds a point near the true top
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets = [0.0, 0.0, 0.0]
    header.scales = [0.01, 0.01, 0.01]
    header.global_encoding.gps_time_type = laspy.header.GpsTimeType.STANDARD
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.classification = cls.astype(np.uint8)
    las.gps_time = np.full(len(x), t)
    p = tmp_path / "tile.las"
    las.write(str(p))
    r = lgia.rasters_from_las([p], res=1.0)
    assert r.scan_year == 2023 and r.year_source == "gps_time" and np.nanmax(r.chm) == pytest.approx(15.0, abs=1.0)
    r.save(tmp_path / "out")
    assert json.loads((tmp_path / "out" / "lidar_meta.json").read_text(encoding="utf-8"))["scan_year"] == 2023


def _pose_and_click(c, top, box_half_m=2.5):
    cam = (np.asarray(top) - c) @ R_NADIR.T
    px = cam[:2] / cam[2] * F + K[:2, 2]
    corners = []
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = (np.array([top[0] + dx * box_half_m, top[1] + dy * box_half_m, top[2]]) - c) @ R_NADIR.T
        corners.append(p[:2] / p[2] * F + K[:2, 2])
    corners = np.array(corners)
    return px, corners.min(0), corners.max(0)


def test_tree_reference_from_a_posed_frame():
    rng = np.random.default_rng(2)
    x, y, z, cls = _scene(rng, density=10.0)
    r = lgia.rasters_from_points(x, y, z, cls, res=1.0, bounds=(0, 0, 40, 40))
    c = np.array([14.0, 10.0, 100.0 + 0.02 * 14 + 50.0])                   # 50 m up, the tree off-nadir
    top = np.array([20.0, 20.0, 100.0 + 0.02 * 20 + 15.0])
    px, lo, hi = _pose_and_click(c, top)
    labels = pd.DataFrame({"frame": ["f1.jpg", "f2.jpg"], "tree_id": ["t1", "t2"], "x": [px[0], px[0]], "y": [px[1], px[1]],
                           "x0": [lo[0], lo[0]], "y0": [lo[1], lo[1]], "x1": [hi[0], hi[0]], "y1": [hi[1], hi[1]]})
    poses = {"f1.jpg": {"R_world_to_camera": R_NADIR.tolist(), "C_map": c.tolist()}}
    ref = lgia.tree_reference(labels, poses, K, r).set_index("tree_id")
    ok = ref.loc["t1"]
    assert ok.status == "ok" and ok.ref_lgia_m == pytest.approx(14.0, abs=1.5) and ok.max_lgia_m <= 15.5
    assert np.hypot(ok.top_x - 20.0, ok.top_y - 20.0) < 1.0                 # the ray grazes the under-sampled lidar top
    assert ok.top_kind in ("hit", "near_miss")
    assert not ok.taller_neighbour and not ok.hole_in_box and ok.ref_source == "lidar_lgia"
    assert ref.loc["t2", "status"] == "no pose for the frame"


def test_ray_hit_and_near_miss():
    rng = np.random.default_rng(5)
    x, y, z, cls = _scene(rng, density=10.0)
    r = lgia.rasters_from_points(x, y, z, cls, res=1.0, bounds=(0, 0, 40, 40))
    c = np.array([14.0, 10.0, 150.4])
    through_crown = np.array([20.0, 20.0, 110.0]) - c                       # 5 m below the top: a plain hit on the crown
    p, kind = lgia.ray_dsm_hit(c, through_crown, r)
    assert kind == "hit" and np.hypot(p[0] - 20.0, p[1] - 20.0) < 2.5 and p[2] > 105
    above = np.array([20.0, 20.0, 116.0]) - c                               # 0.6 m above the true top: passes over the lidar crown
    p2, kind2 = lgia.ray_dsm_hit(c, above, r)
    assert kind2 == "near_miss" and np.hypot(p2[0] - 20.0, p2[1] - 20.0) < 1.5
    assert lgia.ray_dsm_hit(c, np.array([0.0, 0.0, 1.0]), r) == (None, "")  # pointing up: nothing


def test_taller_neighbour_flag():
    rng = np.random.default_rng(3)
    x, y, z, cls = _scene(rng, density=10.0, tree=(20.0, 20.0, 8.0, 2.0), neighbour=(23.5, 20.0, 18.0, 3.0))
    r = lgia.rasters_from_points(x, y, z, cls, res=1.0, bounds=(0, 0, 40, 40))
    c = np.array([20.0, 20.0, 160.0])
    top = np.array([20.0, 20.0, 100.0 + 0.4 + 8.0])
    px, lo, hi = _pose_and_click(c, top, box_half_m=1.2)
    labels = pd.DataFrame({"frame": ["f1.jpg"], "tree_id": ["t1"], "x": [px[0]], "y": [px[1]], "x0": [lo[0]], "y0": [lo[1]], "x1": [hi[0]], "y1": [hi[1]]})
    ref = lgia.tree_reference(labels, {"f1.jpg": {"R_world_to_camera": R_NADIR.tolist(), "C_map": c.tolist()}}, K, r).iloc[0]
    assert ref.status == "ok" and ref.taller_neighbour and ref.ring_max_m > ref.ref_lgia_m + 3


def test_header_date_is_not_the_scan_year(tmp_path):
    """Journal 609: without adjusted GPS time the file creation date (a re-delivery year) must not become the scan year."""
    laspy = pytest.importorskip("laspy")
    rng = np.random.default_rng(2)
    x, y, z, cls = _scene(rng, density=4.0)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets, header.scales = [0.0, 0.0, 0.0], [0.01, 0.01, 0.01]
    header.global_encoding.gps_time_type = laspy.header.GpsTimeType.WEEK_TIME
    header.creation_date = dt.date(2026, 3, 1)
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.classification = cls.astype(np.uint8)
    las.gps_time = np.full(len(x), 3600.0)
    p = tmp_path / "tile.las"
    las.write(str(p))
    r = lgia.rasters_from_las([p], res=1.0)
    assert r.scan_year is None and r.year_source == "unknown (file created 2026)"


def test_adjusted_time_with_clear_flag_gives_the_scan_year(tmp_path):
    """Journal 612: the LĢIA tiles leave global encoding bit 0 clear but store adjusted standard time (6 May 2023)."""
    laspy = pytest.importorskip("laspy")
    rng = np.random.default_rng(3)
    x, y, z, cls = _scene(rng, density=4.0)
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.offsets, header.scales = [0.0, 0.0, 0.0], [0.01, 0.01, 0.01]
    header.global_encoding.gps_time_type = laspy.header.GpsTimeType.WEEK_TIME
    header.creation_date = dt.date(2026, 9, 23)
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.classification = cls.astype(np.uint8)
    when = dt.datetime(2023, 5, 6, 8, 0, tzinfo=dt.timezone.utc)
    las.gps_time = np.full(len(x), (when - lgia.GPS_EPOCH).total_seconds() - 1e9)
    p = tmp_path / "tile.las"
    las.write(str(p))
    r = lgia.rasters_from_las([p], res=1.0)
    assert r.scan_year == 2023 and r.year_source == "gps_time"
