"""Own flight against ALS in one script (journal 581-585): series split and the nadir projection of tree tops."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "drone"))
import own_flight as of  # noqa: E402


def _frames(plan):
    t0 = pd.Timestamp("2026-10-18 12:00:00")
    # read_frames gives both headings since journal 643: yaw (FlightYawDegree, used for the labels) and gimbal_yaw (used for the split)
    return pd.DataFrame([dict(frame=f"DJI_{k:04d}.JPG", time=t0 + pd.Timedelta(seconds=dt), x=0.0, y=5.0 * k, H=h, pitch=p, yaw=yaw,
                              gimbal_yaw=yaw) for k, (dt, h, p, yaw) in enumerate(plan)])


def test_series_split_on_climb_turn_and_pause_and_drop_short_ones():
    plan = [(10 * k, 50.0, -90.0, 13.0) for k in range(9)]                       # 9 frames, one series
    plan += [(100 + 10 * k, 45.0, -90.0, 13.0) for k in range(8)]                # climb (descent) of 5 m -> new series
    plan += [(300 + 10 * k, 45.0, -90.0, 13.0) for k in range(8)]                # pause of 120 s -> new series
    plan += [(400 + 10 * k, 45.0, -90.0, 40.0) for k in range(3)]                # turn, only 3 frames -> dropped
    plan += [(440, 45.0, -60.0, 40.0)]                                           # not nadir -> outside every series
    s = of.split_series(_frames(plan))
    names = [n for n in s.series.unique() if n]
    assert len(names) == 3 and names[0].endswith("_50m") and names[1].endswith("_45m")
    assert (s.series.iloc[:9] == names[0]).all() and (s.series.iloc[9:17] == names[1]).all() and (s.series.iloc[17:25] == names[2]).all()
    assert (s.series.iloc[25:] == "").all()


def test_series_split_follows_the_gimbal_yaw_not_the_flight_yaw():
    """Journal 643: the labels are projected with FlightYawDegree, but the split keeps GimbalYawDegree, so that the series
    of the tests made before the correction keep their frames."""
    fr = _frames([(10 * k, 50.0, -90.0, 13.0) for k in range(16)])
    fr.loc[8:, "yaw"] = 50.0                                                     # the flight yaw jumps, the gimbal yaw does not
    assert [n for n in of.split_series(fr).series.unique() if n] == ["s00_50m"]
    fr["yaw"] = 13.0
    fr.loc[8:, "gimbal_yaw"] = 50.0                                              # the gimbal yaw turns -> two series of 8 frames
    s = of.split_series(fr)
    assert s.series.iloc[:8].nunique() == 1 and s.series.iloc[8:].nunique() == 1 and s.series.iloc[0] != s.series.iloc[8]


@pytest.mark.parametrize("yaw", [0.0, 37.0, -120.0])
def test_projection_matches_the_frame_placement_used_for_the_maps(yaw):
    f = SimpleNamespace(x=100.0, y=200.0, yaw=yaw)
    # forward model: pixel (u, v) -> ground; image up = gimbal yaw, clockwise from north
    u, v, hc = 2600.0, 900.0, 50.0
    s = hc / of.F_PX; a = math.radians(yaw)
    e = s * math.cos(a) * (u - 2000) - s * math.sin(a) * (v - 1500)
    n = -s * math.sin(a) * (u - 2000) - s * math.cos(a) * (v - 1500)
    assert of.project(f, f.x + e, f.y + n, 0.0, hc) == pytest.approx((u, v))


def test_a_tree_top_leans_away_from_the_nadir_point_by_h_over_hc_minus_h():
    f = SimpleNamespace(x=0.0, y=0.0, yaw=0.0)
    ug, _ = of.project(f, 10.0, 0.0, 0.0, 50.0)
    ut, _ = of.project(f, 10.0, 0.0, 20.0, 50.0)
    assert (ut - 2000) / (ug - 2000) == pytest.approx(50.0 / 30.0)


def test_tree_metrics_k2_follows_the_ramp_and_trees_average_their_pairs():
    t2 = pd.DataFrame(dict(instance=["a", "b", "c"], tree_id=["T1", "T1", "T2"], height_m=[10.0, 10.0, 20.0],
                           height_pred_m=[9.0, 11.0, 17.5], h_stereo=[8.0, 12.0, 16.0], h_app=[10.0, 10.0, 19.0]))
    mx = pd.DataFrame(dict(instance=["a", "b", "c"], height_pred_m=[30.0, 30.0, 21.5]))
    res, T = of.tree_metrics(t2, mx)
    T = T.set_index("tree_id")
    assert T.loc["T1", "K2"] == pytest.approx(10.0)            # below 15 m: T2-R only, mean of its two pairs
    assert T.loc["T2", "K2"] == pytest.approx(0.5 * 17.5 + 0.5 * 21.5)  # 17.5 m: half way through the 15-20 m ramp
    assert res["all"]["n"] == 2


# ----------------------------------------------------------------------------- relief (journal 631)
def _flight(rows):
    t0 = pd.Timestamp("2026-11-10 12:00:00")
    return pd.DataFrame([dict(frame=f"F{k:03d}", time=t0 + pd.Timedelta(seconds=dt), x=x, y=0.0, H=h)
                         for k, (dt, x, h) in enumerate(rows)])


def test_takeoff_is_the_lowest_frame_of_the_last_low_cluster_before_the_series():
    fr = _flight([(0, 0.0, 0.3), (20, 1.0, 2.5), (40, 2.0, 4.0), (100, 50.0, 50.0), (130, 55.0, 50.0)])
    assert of.takeoff_for(fr, fr.time[3]).frame == "F000"
    # an older take-off (another flight, 30 min earlier) is not used
    fr = _flight([(0, 0.0, 0.3), (1900, 50.0, 50.0)])
    assert of.takeoff_for(fr, fr.time[1]) is None
    # a pause > 5 min between the low frame and the series = landing and a new flight without its take-off photo
    fr = _flight([(0, 0.0, 0.3), (60, 50.0, 50.0), (500, 60.0, 50.0)])
    assert of.takeoff_for(fr, fr.time[2]) is None
    assert of.takeoff_for(fr, fr.time[1]).frame == "F000"


def _relief_raster(n=400, res=0.25, a=30.0, b=0.05, c=-0.02):
    xs = (np.arange(n) + .5) * res
    X, Y = np.meshgrid(xs, 100.0 - xs)
    dtm = (a + b * (X - 50) + c * (Y - 50)).astype(np.float32)
    chm = np.zeros_like(dtm); chm[(X < 50) & (Y > 50)] = 15.0          # a stand of trees on a quarter of the window
    dtm[(X < 50) & (Y > 50)] += 3.0                                   # ... on a 3 m mound: not open ground, must not tilt the plane
    return dict(dtm=dtm, chm=chm, x0=0.0, y1=100.0, res=res, n=n)


def test_frame_plane_is_fitted_to_the_open_ground_only():
    R = _relief_raster()
    fs = pd.DataFrame(dict(frame=["F"], x=[50.0], y=[50.0], H=[50.0]))
    p = of.frame_planes(fs, R).iloc[0]
    assert p.source == "open_ground"
    assert p.plane_z == pytest.approx(30.0, abs=0.01) and p.plane_b == pytest.approx(0.05, abs=1e-3) and p.plane_c == pytest.approx(-0.02, abs=1e-3)
    tops = pd.DataFrame(dict(tree_id=["T"], x=[40.0], y=[60.0], h_ref=[15.0], z_ground=[30.0 + 0.05 * -10 - 0.02 * 10 + 3.0]))
    lab = pd.DataFrame(dict(frame=["F"], tree_id=["T"]))
    assert of.label_terrain(lab, tops, pd.DataFrame([p])).r_m.iloc[0] == pytest.approx(3.0, abs=0.01)  # the mound


def test_labels_use_the_takeoff_elevation_for_the_camera_height():
    # camera 50 m above a take-off spot 10 m lower than the stand: the tree top (20 m) is 20 m below the camera, not 30
    fs = pd.DataFrame(dict(frame=["A", "B"], x=[0.0, 0.0], y=[0.0, 5.0], H=[50.0, 50.0], yaw=[0.0, 0.0]))
    tops = pd.DataFrame(dict(tree_id=["T"], x=[5.0], y=[0.0], h_ref=[20.0], z_ground=[10.0]))
    lab, z = of.make_labels(fs, tops, margin=0, z_takeoff=0.0)
    assert z == 0.0
    assert lab.x.iloc[0] - 2000 == pytest.approx(of.F_PX * 5.0 / 20.0, abs=0.06)  # labels keep 0.1 px
    lab0, z0 = of.make_labels(fs, tops, margin=0)                     # old default: median ground of the tops
    assert z0 == 10.0 and lab0.x.iloc[0] - 2000 == pytest.approx(of.F_PX * 5.0 / 30.0, abs=0.06)
