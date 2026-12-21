"""OFO inputs of the UAV protocol (journals 451-452): Metashape camera model, exact undistortion, geometry of the frames,
flight lines, thinning and the labelling of field trees.  No network, no model."""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ofo"))
import ofo_lib as lib  # noqa: E402

LENS = lib.Sensor(width=4864, height=3648, f=3656.5, cx=-21.1, cy=24.4, b1=-0.45, b2=0.21, k1=0.0171, k2=-0.0790, k3=0.1599,
                  k4=-0.1086, p1=-0.00155, p2=0.00082)  # mission 000434 (Phantom 4 Advanced), rounded


def test_metashape_projection_without_distortion_is_a_pinhole():
    s = lib.Sensor(width=100, height=80, f=50.0, cx=2.0, cy=-1.0)
    uv = lib.metashape_project(np.array([[0.2, -0.1, 1.0], [0.0, 0.0, -1.0]]), s)
    assert uv[0] == pytest.approx([50 + 2 + 10 - 0.5, 40 - 1 - 5 - 0.5])
    assert np.isnan(uv[1]).all()  # behind the camera


def test_opencv_fit_recovers_an_opencv_lens_with_swapped_tangential_terms():
    s = lib.Sensor(width=1000, height=800, f=900.0, cx=3.0, cy=-2.0, k1=0.05, k2=-0.02, k3=0.01, p1=0.001, p2=-0.0005)
    cam, rep = lib.fit_opencv_camera(s)
    assert cam["dist"] == pytest.approx([0.05, -0.02, -0.0005, 0.001, 0.01], abs=1e-9)  # OpenCV p1, p2 = Metashape P2, P1
    assert rep["max_error_px"] < 1e-6


def test_opencv_fit_cannot_follow_the_r8_term_in_the_corners():
    _, rep = lib.fit_opencv_camera(LENS)
    assert rep["max_error_px"] > 0.5 > rep["rms_error_px"]  # why journal 452 undistorts with the exact model


def test_undistortion_maps_follow_the_exact_model():
    s = lib.Sensor(width=200, height=150, f=180.0, cx=1.5, cy=-2.0, b1=-0.4, b2=0.2, k1=0.02, k2=-0.08, k3=0.16, k4=-0.11, p1=-0.0015, p2=0.0008)
    mx, my = lib.undistort_maps(s)
    cam = lib.pinhole_camera(s)
    assert cam["dist"] == [] and cam["fx"] == cam["fy"] == s.f
    for u, v in [(0, 0), (100, 75), (199, 149), (37, 120)]:
        ray = np.array([[(u - cam["cx"]) / cam["fx"], (v - cam["cy"]) / cam["fy"], 1.0]])
        assert [mx[v, u], my[v, u]] == pytest.approx(lib.metashape_project(ray, s)[0], abs=1e-3)
    # a point projected with the pinhole camera of the undistorted frame is where the map sends the original pixel
    p = np.array([[0.3, -0.2, 2.0]])
    u, v = lib.pinhole_project(p, cam)[0]
    orig = lib.metashape_project(p, s)[0]
    iu, iv = int(round(u)), int(round(v))
    assert [mx[iv, iu], my[iv, iu]] == pytest.approx(orig, abs=1.0)


def test_chunk_transform_round_trip_and_camera_coordinates():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    chunk = lib.ChunkTransform(q, np.array([-2.49e6, -4.30e6, 3.99e6]), 7.27)
    x = rng.normal(size=(5, 3)) * 50
    assert chunk.to_internal(chunk.to_ecef(x)) == pytest.approx(x)
    pose = np.eye(4)
    pose[:3, 3] = [1.0, 2.0, 3.0]  # camera at (1, 2, 3) of the internal frame, axes aligned
    cam = lib.ecef_to_camera(chunk.to_ecef(np.array([[1.0, 2.0, 10.0]])), pose, chunk)
    assert cam[0] == pytest.approx([0.0, 0.0, 7.0], abs=1e-6)


def test_flight_lines_of_a_lawnmower_pattern():
    xs = list(range(0, 100, 10))
    path = [(x, 0) for x in xs] + [(90 - x, 20) for x in xs] + [(x, 40) for x in xs] + [(95, 60), (95, 61)]
    lines = lib.split_lines(pd.DataFrame(path, columns=["x", "y"]))
    assert lines.tolist() == [0] * 10 + [1] * 10 + [2] * 10 + [-1, -1]  # the two stray frames are no line


def test_thinning_to_the_protocol_overlap():
    assert lib.thinning_factor(0.95) == (3, pytest.approx(0.85))  # 0.85 and 0.80 tie: the smaller k
    assert lib.thinning_factor(0.90) == (2, pytest.approx(0.80))
    assert lib.thinning_factor(0.87)[0] == 1
    assert lib.thinning_factor(0.80)[0] == 1


def test_a_box_takes_its_tallest_tree_once():
    tops = pd.DataFrame({"tree_id": ["a", "b", "c", "e"], "u": [2.0, 5.0, 25.0, 45.0], "v": [2.0, 5.0, 5.0, 5.0],
                         "height": [20.0, 15.0, 12.0, 9.0]})
    boxes = pd.DataFrame({"x0": [0.0, 20.0, 1.0, 40.0], "y0": [0.0, 0.0, 1.0, 0.0], "x1": [10.0, 30.0, 9.0, 50.0],
                          "y1": [10.0, 10.0, 9.0, 10.0], "score": [0.9, 0.8, 0.7, 0.6]})
    got = lib.assign_boxes(tops, boxes, labelled={"a", "b", "c"}, eligible={"a", "b"})
    # box 1 -> a (tallest); box 2 -> c is too near the edge; box 3 -> a again (taken), b is not the tallest there;
    # box 4 -> e is labelled on another frame
    assert got.tree_id.tolist() == ["a"] and got.iloc[0].score == 0.9 and got.iloc[0].n_tops_in_box == 2


def test_remote_zip_members_are_read_through_ranges(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("m-01/00/m-01_000001.JPG", b"x" * 3_000_000)
        z.writestr("m-01/00/m-01_000002.JPG", b"hello")
    data = buf.getvalue()
    calls = []

    class Resp(io.BytesIO):
        def __init__(self, body, headers=None):
            super().__init__(body)
            self.headers = headers or {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        if req.get_method() == "HEAD":
            return Resp(b"", {"Content-Length": str(len(data))})
        start, end = (int(v) for v in req.get_header("Range").split("=")[1].split("-"))
        calls.append((start, end))
        return Resp(data[start:end + 1])

    monkeypatch.setattr(lib.urllib.request, "urlopen", urlopen)
    zf, remote = lib.open_remote_zip("https://example.org/m_images.zip")
    assert zf.read("m-01/00/m-01_000002.JPG") == b"hello"
    assert zf.read("m-01/00/m-01_000001.JPG") == b"x" * 3_000_000
    assert sum(e - s + 1 for s, e in calls) < len(data) + 4 * (1 << 20)  # only headers and the members, not re-read


def test_visible_from_above_needs_no_taller_neighbour_within_3_m():
    xy = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0], [12.9, 0.0]])
    h = np.array([10.0, 20.0, 15.0, 12.0])
    # tree 0 stands 2 m from a taller tree; tree 3 is 2.9 m from the taller tree 2; trees 1 and 2 are the local tops
    assert lib.visible_from_above(xy, h).tolist() == [False, True, True, False]
    assert lib.visible_from_above(xy, h, radius_m=1.0).tolist() == [True, True, True, True]


def test_a_wrongly_stored_sensor_width_is_fixed_only_for_a_full_frame_calibration():
    """Mission 000337 (journal 471): the calibration stores 4864 px for 5472 x 3648 images, with the principal point in
    full-frame coordinates (cx +283 px = 304 - 21).  The width is taken from the image and the absolute principal point
    kept; a calibration whose principal point sits at the stored centre, or another height, stays an error."""
    s = lib.Sensor(width=4864, height=3648, f=3688.0, cx=283.1, cy=23.7, k1=0.0156, k2=-0.0441)
    same, rec = lib.fix_sensor_width(s, 4864, 3648)
    assert same is s and rec is None
    fixed, rec = lib.fix_sensor_width(s, 5472, 3648)
    assert fixed.width == 5472 and fixed.height == 3648 and fixed.cx == pytest.approx(283.1 - 304)
    assert fixed.width / 2 + fixed.cx == pytest.approx(s.width / 2 + s.cx)  # same absolute principal point
    xyz = np.array([[0.3, -0.2, 1.0], [-0.1, 0.25, 1.0]])
    assert np.allclose(lib.metashape_project(xyz, fixed), lib.metashape_project(xyz, s))
    assert rec["stored_size"] == [4864, 3648] and rec["image_size"] == [5472, 3648]
    with pytest.raises(ValueError):
        lib.fix_sensor_width(lib.Sensor(width=4864, height=3648, f=3688.0, cx=-23.0), 5472, 3648)  # centred: a real 4864 calibration
    with pytest.raises(ValueError):
        lib.fix_sensor_width(s, 5472, 3078)


def test_a_dropped_range_read_is_resumed_from_the_last_byte(monkeypatch):
    """Journal 474: the OFO store dropped the same long read three times; the reader resumes from the last byte received
    and returns exactly the requested bytes."""
    import http.client

    payload = bytes(range(256)) * 40
    calls = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        lo, hi = map(int, req.headers["Range"].split("=")[1].split("-"))
        calls.append((lo, hi))
        if len(calls) == 1:  # the first request drops after 1000 bytes
            raise http.client.IncompleteRead(payload[lo:lo + 1000], hi - lo + 1 - 1000)
        return Resp(payload[lo:hi + 1])

    monkeypatch.setattr(lib.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(lib.time, "sleep", lambda s: None)
    f = lib.HttpFile.__new__(lib.HttpFile)
    f.url, f.block, f.timeout, f.retries = "https://example.org/images.zip", 1 << 20, 1.0, 5
    f.pos, f.n_requests, f._cache, f.size = 0, 0, {}, len(payload)
    assert f._get(100, 5100) == payload[100:5100]
    assert calls == [(100, 5099), (1100, 5099)]
