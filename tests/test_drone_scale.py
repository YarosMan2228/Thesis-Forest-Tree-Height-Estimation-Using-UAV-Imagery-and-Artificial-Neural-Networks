"""treeheight.inference.scale (D1 per the accepted D4, journals 412, 416): tape height, S1 anchors (PnP, outliers,
acceptance), QGIS .points, transfer along a series with closure, pose transfer, the choice of the source and the command."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from treeheight.inference import scale as sc

F, W, H_IMG = 1000.0, 1280, 720
K = np.array([[F, 0.0, (W - 1) / 2.0], [0.0, F, (H_IMG - 1) / 2.0], [0.0, 0.0, 1.0]])


def _rot(roll_deg, pitch_deg, yaw_deg):
    return cv2.Rodrigues(np.radians([roll_deg, pitch_deg, yaw_deg]))[0]


# a nadir camera in a Z-up map: camera x = east, camera y = south, camera z = down
R_NADIR = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def _camera(tilt_deg=0.0, yaw_deg=0.0):
    """World -> camera rotation of a camera looking down, tilted about its x axis and turned about the vertical."""
    yaw = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(yaw_deg)]))[0]
    return _rot(tilt_deg, 0.0, 0.0) @ R_NADIR @ yaw.T


def _project_world(pts, r_w2c, c):
    cam = (pts - c) @ r_w2c.T
    return np.c_[cam[:, 0] / cam[:, 2], cam[:, 1] / cam[:, 2]] * F + K[:2, 2]


def _gcps(rng, c, r_w2c, n=10, relief=0.0):
    """Ground points visible in the frame: map X/Y around the camera, Z = small relief, projected pixels."""
    pts = []
    while len(pts) < n:
        x, y = c[0] + rng.uniform(-30, 30), c[1] + rng.uniform(-16, 16)
        z = relief * np.sin(0.2 * x) + 100.0
        p = _project_world(np.array([[x, y, z]]), r_w2c, c)[0]
        if 20 < p[0] < W - 20 and 20 < p[1] < H_IMG - 20:
            pts.append((x, y, z, p[0], p[1]))
    a = np.array(pts)
    return pd.DataFrame({"map_x": a[:, 0], "map_y": a[:, 1], "z": a[:, 2], "px": a[:, 3], "py": a[:, 4]})


# ----------------------------------------------------------------------------- S2
def test_nadir_tape_height_is_f_times_length_over_pixels():
    p1, p2 = (300.0, 400.0), (900.0, 400.0)  # 600 px apart
    assert sc.height_from_tape(p1, p2, 30.0, K) == pytest.approx(F * 30.0 / 600.0)
    with pytest.raises(ValueError):
        sc.height_from_tape(p1, p1, 30.0, K)
    with pytest.raises(ValueError):
        sc.height_from_tape(p1, p2, 0.0, K)


@pytest.mark.parametrize("tilt_deg", [3.0, 6.0, 10.0])
def test_tilted_frame_needs_the_plane_normal(tilt_deg):
    H = 50.0
    r = _rot(tilt_deg, 0.0, 0.0)  # camera -> world
    world = np.array([[-6.0, 3.0, H], [5.0, -4.0, H]])
    cam = world @ r
    px = np.c_[cam[:, 0] / cam[:, 2], cam[:, 1] / cam[:, 2]] * F + K[:2, 2]
    n_cam = r.T @ np.array([0.0, 0.0, 1.0])
    L = float(np.linalg.norm(world[0] - world[1]))
    assert sc.height_from_tape(px[0], px[1], L, K, n_cam) == pytest.approx(H, rel=1e-6)
    err_nadir = abs(sc.height_from_tape(px[0], px[1], L, K, None) - H) / H
    assert err_nadir > 0.0004 * tilt_deg


# ----------------------------------------------------------------------------- S1
@pytest.mark.parametrize("tilt_deg,yaw_deg", [(0.0, 0.0), (4.0, 30.0), (9.0, -70.0)])
def test_anchor_recovers_height_and_pose(tilt_deg, yaw_deg):
    rng = np.random.default_rng(1)
    c = np.array([500.0, 800.0, 150.0])  # 50 m above the ground at z = 100
    r_w2c = _camera(tilt_deg, yaw_deg)
    g = _gcps(rng, c, r_w2c, n=10, relief=0.3)
    a = sc.anchor_from_points("f", g, g.z.to_numpy(), K)
    assert a.accepted and a.n_used == 10
    assert a.H_m == pytest.approx(50.0, rel=3e-3)          # distance to the plane fitted to the points (relief +-0.3 m)
    assert np.allclose(a.C, c, atol=0.05)
    assert a.rms_ground_m < 0.01 and a.loo_spread < 0.005
    flat = _gcps(np.random.default_rng(1), c, r_w2c, n=10, relief=0.0)
    b = sc.anchor_from_points("f", flat, flat.z.to_numpy(), K)
    assert b.H_m == pytest.approx(50.0, rel=1e-5) and b.tilt_deg == pytest.approx(tilt_deg, abs=0.02)
    assert b.n_used == 10  # residuals of 1e-7 m: the 0.1 m floor keeps exact points (journal 420)


def test_anchor_drops_an_outlier_and_applies_the_acceptance_rules():
    rng = np.random.default_rng(2)
    c = np.array([0.0, 0.0, 150.0])
    r_w2c = _camera(3.0, 10.0)
    g = _gcps(rng, c, r_w2c, n=10)
    noisy = g.copy()
    noisy[["map_x", "map_y"]] += rng.normal(0, 0.1, (10, 2))
    bad = noisy.copy()
    bad.loc[3, "map_x"] += 15.0                              # one gross outlier
    a = sc.anchor_from_points("f", bad, bad.z.to_numpy(), K)
    assert a.n_used == 9 and a.accepted and a.H_m == pytest.approx(50.0, rel=0.01)
    few = sc.anchor_from_points("f", g.iloc[:5], g.z.to_numpy()[:5], K)
    assert not few.accepted and any("points after outliers" in r for r in few.reasons)
    sloppy = g.copy()
    sloppy[["map_x", "map_y"]] += rng.normal(0, 1.5, (10, 2))
    s = sc.anchor_from_points("f", sloppy, sloppy.z.to_numpy(), K)
    assert not s.accepted and any("RMS ground residual" in r for r in s.reasons)


def test_read_points_qgis3_and_qgis2(tmp_path):
    p3 = tmp_path / "a.jpg.points"
    p3.write_text("#CRS: PROJCRS[\"LKS-92 / Latvia TM\"]\nmapX,mapY,sourceX,sourceY,enable,dX,dY,residual\n"
                  "512000.5,312000.25,100.5,-200.25,1,0,0,0\n512010,312005,300,-50,0,0,0,0\n", encoding="utf-8")
    d = sc.read_points(p3)
    assert len(d) == 1 and d.px.iloc[0] == 100.5 and d.py.iloc[0] == 200.25 and d.map_x.iloc[0] == 512000.5
    p2 = tmp_path / "b.points"
    p2.write_text("mapX,mapY,pixelX,pixelY,enable\n1,2,3,4,1\n5,6,7,8,1\n", encoding="utf-8")
    d2 = sc.read_points(p2)
    assert list(d2.py) == [4.0, 8.0]
    (tmp_path / "c.points").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sc.read_points(tmp_path / "c.points")


# ----------------------------------------------------------------------------- transfer
def test_transfer_with_closure_distribution_and_failure():
    true = [50.0, 50.5, 51.0, 50.8, 50.2]
    ratios = [true[i + 1] / true[i] for i in range(4)]
    out = sc.transfer_heights(5, {0: 50.0, 4: 50.2}, ratios)
    assert [o["kind"] for o in out] == ["known", "transfer", "transfer", "transfer", "known"]
    assert np.allclose([o["H"] for o in out], true) and abs(out[2]["closure"]) < 1e-12
    off = list(ratios)
    off[1] *= 1.02                                           # 2 % drift: closes within 3 %, spread over the chain
    out2 = sc.transfer_heights(5, {0: 50.0, 4: 50.2}, off)
    assert out2[2]["closure"] == pytest.approx(0.02) and out2[3]["H"] < true[3] * 1.02
    bad = list(ratios)
    bad[1] *= 1.05                                           # 5 % -> the frames between the anchors are dropped
    out3 = sc.transfer_heights(5, {0: 50.0, 4: 50.2}, bad)
    assert [o["kind"] for o in out3] == ["known", "none", "none", "none", "known"] and "closure" in out3[2]["reason"]


def test_transfer_one_sided_and_broken_chain():
    out = sc.transfer_heights(4, {1: 50.0}, [1.0, 1.1, None])
    assert out[0]["H"] == pytest.approx(50.0) and out[2]["H"] == pytest.approx(55.0) and np.isnan(out[3]["H"])
    assert out[0]["reason"] == "no closure (one side)" and "broken" in out[3]["reason"]
    brk = sc.transfer_heights(5, {0: 50.0, 4: 50.0}, [1.0, None, 1.0, 1.0])
    assert brk[1]["H"] == pytest.approx(50.0) and brk[2]["H"] == pytest.approx(50.0) and brk[3]["H"] == pytest.approx(50.0)
    assert all("no closure" in brk[i]["reason"] for i in (1, 2, 3))
    none = sc.transfer_heights(3, {}, [1.0, 1.0])
    assert all(o["kind"] == "none" for o in none)


def _pair_matches(rng, c_a, r_a, c_b, r_b, n=300):
    ground = np.c_[c_a[0] + rng.uniform(-25, 25, n), c_a[1] + rng.uniform(-12, 12, n), np.full(n, 100.0)]
    pa, pb = _project_world(ground, r_a, c_a), _project_world(ground, r_b, c_b)
    keep = (pa[:, 0] > 0) & (pa[:, 0] < W) & (pa[:, 1] > 0) & (pa[:, 1] < H_IMG) & (pb[:, 0] > 0) & (pb[:, 0] < W) & (pb[:, 1] > 0) & (pb[:, 1] < H_IMG)
    return pd.DataFrame({"xa": pa[keep, 0], "ya": pa[keep, 1], "xb": pb[keep, 0], "yb": pb[keep, 1]})


def test_plane_motion_ratio_and_pose_transfer():
    rng = np.random.default_rng(3)
    c_a, r_a = np.array([0.0, 0.0, 150.0]), _camera(2.0, 5.0)
    c_b, r_b = np.array([0.0, 6.0, 153.0]), _camera(4.0, 7.0)      # 6 m along the flight, 3 m higher, tilted more
    m = sc.plane_motion_from_matches(_pair_matches(rng, c_a, r_a, c_b, r_b), K)
    assert m.ratio == pytest.approx(53.0 / 50.0, rel=2e-3)
    poses = sc.transfer_poses(2, {0: (r_a, c_a)}, [m], [50.0, 53.0])
    r_b_est, c_b_est = poses[1]
    assert np.allclose(c_b_est, c_b, atol=0.1) and np.allclose(r_b_est, r_b, atol=2e-3)
    back = sc.transfer_poses(2, {1: (r_b, c_b)}, [m], [50.0, 53.0])
    assert np.allclose(back[0][1], c_a, atol=0.1)


# ----------------------------------------------------------------------------- choice and the command
def _anchor(frame, h, accepted=True):
    return sc.AnchorResult(frame, accepted, h, 10, 10, 0.05, 0.001, 1.0, np.eye(3), np.zeros(3), [] if accepted else ["x"])


def test_choice_follows_d4():
    files = [f"f{i}.jpg" for i in range(1, 7)]
    series = {f: ("A" if i < 3 else "B") for i, f in enumerate(files)}
    motions = {f: sc.PlaneMotion(np.eye(3), np.zeros(3), np.array([0, 0, 1.0]), 1.0, 0.0) for f in files}
    s1 = {"f1.jpg": _anchor("f1.jpg", 50.0), "f3.jpg": _anchor("f3.jpg", 50.0)}
    s2 = {"f2.jpg": 52.0, "f5.jpg": 60.0}
    baro = {"A": 44.0, "B": 58.0}
    t = sc.choose_heights(files, series, s1, s2, motions, baro).set_index("frame")
    assert list(t.loc[["f1.jpg", "f2.jpg", "f3.jpg"], "scale_source"]) == ["s1", "s1_transfer", "s1"]
    assert t.loc["f2.jpg", "s1_s2_flag"] and t.loc["f2.jpg", "s1_s2_diff"] == pytest.approx(0.04)   # S2 checks S1: 4 % > 3 %
    assert bool(t.loc["f1.jpg", "baro_flag"])                                                   # 50 / 44 - 1 = 13.6 % > 10 %
    assert list(t.loc[["f4.jpg", "f5.jpg", "f6.jpg"], "scale_source"]) == ["s2_transfer", "s2", "s2_transfer"]
    assert not t.loc["f5.jpg", "baro_flag"] and t.loc["f5.jpg", "baro_ratio"] == pytest.approx(60 / 58)
    s1_rej = {"f1.jpg": _anchor("f1.jpg", 50.0, accepted=False)}
    t2 = sc.choose_heights(files, series, s1_rej, {}, motions, baro).set_index("frame")
    assert set(t2.loc[["f1.jpg", "f2.jpg", "f3.jpg"], "scale_source"]) == {"baro_only"} and not t2.numeric.any()


def test_load_altitude_by_frame_keeps_numeric_sources(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"frame": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"], "H_m": [50.0, 52.0, 48.0, np.nan],
                  "scale_source": ["s1", "s2_transfer", "baro_only", "none"]}).to_csv(p, index=False)
    assert sc.load_altitude_by_frame(p) == {"a.jpg": (50.0, "s1"), "b.jpg": (52.0, "s2_transfer")}
    assert sc.load_altitude_by_frame(p, allow_baro=True)["c.jpg"] == (48.0, "baro_only")


def test_drone_scale_command_with_tape_and_anchor(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for name in ("f1.png", "f2.png", "f3.png"):
        cv2.imwrite(str(frames / name), np.zeros((H_IMG, W, 3), np.uint8))
    rng = np.random.default_rng(4)
    c, r_w2c = np.array([0.0, 0.0, 150.0]), _camera(0.0, 0.0)
    g = _gcps(rng, c, r_w2c, n=9)
    pd.DataFrame({"mapX": g.map_x, "mapY": g.map_y, "sourceX": g.px, "sourceY": -g.py, "enable": 1, "dX": 0, "dY": 0, "residual": 0}) \
        .to_csv(frames / "f1.png.points", index=False)
    pd.DataFrame({"frame": ["f3.png"], "x1": [340.0], "y1": [360.0], "x2": [940.0], "y2": [360.0], "length_m": [30.0]}).to_csv(tmp_path / "tape.csv", index=False)
    pd.DataFrame({"series": ["s1"], "first_frame": ["f1.png"], "last_frame": ["f3.png"], "baro_m": [49.0]}).to_csv(tmp_path / "flight_log.csv", index=False)
    same = sc.PlaneMotion(np.eye(3), np.zeros(3), np.array([0.0, 0.0, 1.0]), 1.0, 0.0)
    out = tmp_path / "scale"
    res = sc.drone_scale(frames, out, focal_px=F, tape_csv=tmp_path / "tape.csv", flight_log_csv=tmp_path / "flight_log.csv",
                         ground_z=100.0, normal="pair", log=lambda *a: None, motions_override={"f1.png": same, "f2.png": same})
    r = res.set_index("frame")
    assert r.loc["f1.png", "scale_source"] == "s1" and r.loc["f1.png", "H_m"] == pytest.approx(50.0, rel=1e-3)
    assert r.loc["f2.png", "scale_source"] == "s1_transfer" and r.loc["f3.png", "s1_s2_diff"] == pytest.approx(0.0, abs=2e-3)
    assert r.numeric.all() and not r.baro_flag.any()
    poses = json.loads((out / "poses.json").read_text(encoding="utf-8"))["poses"]
    assert set(poses) == {"f1.png", "f2.png", "f3.png"} and poses["f1.png"]["anchor"]
    assert np.allclose(poses["f3.png"]["C_map"], c, atol=0.05)
    assert (out / "anchors.csv").exists() and (out / "run_meta.json").exists()
    with pytest.raises(FileExistsError):
        sc.drone_scale(frames, out, focal_px=F, ground_z=100.0, log=lambda *a: None, motions_override={})
