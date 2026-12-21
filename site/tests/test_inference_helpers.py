"""Image handling of the app without the models: reading uploads at 0.10 m, windows and the bad-pixel rule,
coordinates, exports (journals 443, 449)."""
import csv
import json
import math

import numpy as np
import pytest
from PIL import Image

from server import inference as inf
from server.inference import AppError


def png(path, h=300, w=400, fmt=None):
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(1, 250, (h, w, 3), dtype=np.uint8)).save(path, format=fmt)
    return path


def geotiff(path, bands=3, gsd=0.1, crs="EPSG:32618", dtype="uint16", size=300, nodata_block=False):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    data = (np.arange(bands * size * size).reshape(bands, size, size) % 4000 + 1).astype(dtype)
    kw = {}
    if nodata_block:
        data[:, :size // 2, :size // 2] = 0
        kw["nodata"] = 0
    with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=bands, dtype=dtype, crs=crs,
                       transform=from_origin(500000, 4400000, gsd, gsd), **kw) as dst:
        dst.write(data)
    return path


def code(excinfo):
    return excinfo.value.code


def test_read_png_needs_pixel_size_and_comes_back_at_ten_cm(tmp_path):
    p = png(tmp_path / "a.png", 600, 800)
    with pytest.raises(AppError) as e:
        inf.read_ortho(p, None)
    assert code(e) == "pixel_size_missing"
    img, factor, gsd, geo, warn = inf.read_ortho(p, 0.05)
    assert img.shape == (300, 400, 3) and img.dtype == np.uint8 and factor == pytest.approx(0.5)
    assert gsd == 0.05 and geo is None and warn == []


def test_read_jpeg_is_decoded_reduced_and_resized_exactly(tmp_path):
    p = png(tmp_path / "a.jpg", 2000, 3000, fmt="JPEG")
    img, factor, gsd, geo, warn = inf.read_ortho(p, 0.02)
    assert img.shape == (400, 600, 3) and factor == pytest.approx(0.2)


@pytest.mark.parametrize("gsd,expect", [(0.6, "pixel_size_out_of_range"), (0.005, "pixel_size_out_of_range")])
def test_read_rejects_pixel_sizes_outside_the_range(tmp_path, gsd, expect):
    with pytest.raises(AppError) as e:
        inf.read_ortho(png(tmp_path / "a.png"), gsd)
    assert code(e) == expect


def test_read_warns_on_unusual_pixel_size(tmp_path):
    assert inf.read_ortho(png(tmp_path / "a.png", 300, 400), 0.4)[4] == ["pixel_size_unusual"]


def test_read_rejects_other_and_broken_files_without_paths(tmp_path):
    (tmp_path / "a.bmp").write_bytes(b"BM")
    with pytest.raises(AppError) as e:
        inf.read_ortho(tmp_path / "a.bmp", 0.1)
    assert code(e) == "unsupported_file"
    (tmp_path / "b.png").write_bytes(b"\x89PNG broken")
    with pytest.raises(AppError) as e:
        inf.read_ortho(tmp_path / "b.png", 0.1)
    assert code(e) == "unreadable" and str(tmp_path) not in e.value.detail


def test_size_is_checked_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setattr(inf, "RAW_PIXEL_CAP", 1000)
    with pytest.raises(AppError) as e:
        inf.read_ortho(png(tmp_path / "a.png"), 0.1)
    assert code(e) == "image_too_large"


def test_read_geotiff_takes_pixel_size_and_crs_from_the_file(tmp_path):
    p = geotiff(tmp_path / "o.tif", gsd=0.1)
    img, factor, gsd, geo, warn = inf.read_ortho(p, None)
    assert img.dtype == np.uint8 and img.shape == (300, 300, 3) and factor == 1.0
    assert gsd == pytest.approx(0.1) and geo["projected"] and "32618" in geo["crs"] and warn == []
    assert geo["transform"] == pytest.approx([0.1, 0, 500000, 0, -0.1, 4400000])
    assert inf.read_ortho(p, 0.05)[4] == ["pixel_size_from_file"]
    assert inf.read_ortho(p, 0.101)[4] == []


def test_read_geotiff_is_read_at_ten_cm(tmp_path):
    img, factor, gsd, _, _ = inf.read_ortho(geotiff(tmp_path / "o.tif", gsd=0.05, size=600), None)
    assert img.shape == (300, 300, 3) and factor == pytest.approx(0.5) and gsd == pytest.approx(0.05)


def test_geotiff_in_feet_is_converted_to_metres(tmp_path):
    p = geotiff(tmp_path / "ft.tif", gsd=0.5, crs="EPSG:2263", size=1000)  # New York Long Island, US survey feet
    img, factor, gsd, geo, _ = inf.read_ortho(p, None)
    assert gsd == pytest.approx(0.5 * 0.3048006, rel=1e-4) and img.shape[1] == round(1000 * gsd / 0.1)


def test_geotiff_nodata_becomes_empty_pixels(tmp_path):
    img, *_ = inf.read_ortho(geotiff(tmp_path / "nd.tif", nodata_block=True), None)
    assert (img[:150, :150] == 0).all() and (img[200:, 200:] > 0).any()


def test_read_geotiff_needs_rgb(tmp_path):
    with pytest.raises(AppError) as e:
        inf.read_ortho(geotiff(tmp_path / "g.tif", bands=1), None)
    assert code(e) == "bands"


def test_read_geographic_geotiff_still_needs_pixel_size(tmp_path):
    p = geotiff(tmp_path / "ll.tif", gsd=1e-6, crs="EPSG:4326")
    with pytest.raises(AppError) as e:
        inf.read_ortho(p, None)
    assert code(e) == "pixel_size_missing"
    img, factor, gsd, geo, _ = inf.read_ortho(p, 0.1)
    assert gsd == 0.1 and geo is not None and not geo["projected"]


def test_resample_to_target():
    img = np.zeros((600, 800, 3), np.uint8)
    same, f = inf.resample_to_target(img, 0.10)
    assert same is img and f == 1.0
    half, f = inf.resample_to_target(img, 0.05)
    assert half.shape == (300, 400, 3) and f == pytest.approx(0.5)
    double, f = inf.resample_to_target(img, 0.2)
    assert double.shape == (1200, 1600, 3) and f == pytest.approx(2.0)
    with pytest.raises(AppError) as e:
        inf.resample_to_target(np.zeros((400, 400, 3), np.uint8), 0.05)
    assert code(e) == "image_too_small"


def test_resample_limits_the_area(monkeypatch):
    monkeypatch.setattr(inf, "MAX_WORK_PIXELS", 500 * 500)
    with pytest.raises(AppError) as e:
        inf.resample_to_target(np.zeros((600, 600, 3), np.uint8), 0.1)
    assert code(e) == "image_too_large"


def test_crop_patch_inside_and_at_the_edge_is_zero_filled():
    img = np.full((600, 600, 3), 7, np.uint8)
    img[:, :, 0] = (np.arange(600)[None, :] % 250) + 1
    p, padded, bad = inf.crop_patch(img, 300, 300)
    assert p.shape == (3, 256, 256) and p.dtype == np.float32 and not padded and bad == 0.0
    assert p[0, 0, 0] == pytest.approx((300 - 128 + 1) / 255)
    q, padded, bad = inf.crop_patch(img, 10, 590)  # 118 columns and 118 rows fall outside
    assert padded and q[:, 0, 0].max() == 0.0 and q[0, 0, 200] == pytest.approx((200 - 118 + 1) / 255)
    assert bad == pytest.approx(1 - (138 * 138) / 256 ** 2)
    assert 0.0 <= q.min() and q.max() <= 1.0


def test_bad_pixel_fraction_counts_empty_and_saturated_pixels():
    patch = np.full((3, 10, 10), 0.5, np.float32)
    patch[:, :2] = 0.0
    patch[:, 2:3] = 1.0
    patch[0, 3] = 0.0  # only one channel empty: not bad
    assert inf.bad_pixel_fraction(patch) == pytest.approx(0.3)


def test_pixel_to_map_accounts_for_the_resampling():
    t = [0.05, 0.0, 500000.0, 0.0, -0.05, 4400000.0]
    assert inf.pixel_to_map(t, 1.0, 10, 20) == pytest.approx((500000.5, 4399999.0))
    assert inf.pixel_to_map(t, 0.5, 10, 20) == pytest.approx((500001.0, 4399998.0))  # 0.05 m upload -> 0.10 m work grid


def test_to_lonlat():
    pytest.importorskip("rasterio")
    lon, lat = inf.to_lonlat("EPSG:32618", [500000.0], [4400000.0])
    assert lon[0] == pytest.approx(-75.0, abs=1e-6) and 39.7 < lat[0] < 39.8


def test_summary():
    assert inf.summary([]) == {"n": 0}
    assert inf.summary([None, float("nan")]) == {"n": 0}
    s = inf.summary([None, float("nan"), 1.0, 2.0, 3.0])
    assert s["n"] == 3 and s["median_m"] == 2.0 and s["max_m"] == 3.0 and 2.0 < s["p90_m"] <= 3.0


def test_to_uint8_stretches_16_bit():
    ramp = np.repeat(np.linspace(0, 4000, 101)[None, :, None], 3, axis=2).astype(np.uint16)
    out = inf.to_uint8(ramp)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    assert inf.to_uint8(out) is out


@pytest.mark.parametrize("value,ok", [(None, True), (50.0, True), (2.0, True), (500.0, True), (1.5, False), (501.0, False),
                                      (float("nan"), False), (float("inf"), False)])
def test_check_range(value, ok):
    if ok:
        assert inf.check_range(value, 2.0, 500.0, "altitude_invalid", "x") == value
    else:
        with pytest.raises(AppError) as e:
            inf.check_range(value, 2.0, 500.0, "altitude_invalid", "x")
        assert code(e) == "altitude_invalid"


@pytest.mark.parametrize("message,expected", [
    ("camera rotation between the frames 12.3 deg > 10", "rotation"),
    ("ground normal 20.0 deg from the optical axis > 15", "tilt"),
    ("frames do not move relative to each other (ground disparity < 1 px)", "no_motion"),
    ("ground disparity of the translation < 1 px", "no_motion"),
    ("ground plane: 12 inliers < 30", "few_matches"),
    ("ground plane: only 5 matches", "few_matches"),
    ("no matches", "few_matches"),
    ("ground plane: RANSAC found no homography", "few_matches"),
    ("ground plane: no physically valid homography decomposition", "not_aligned"),
])
def test_pair_error_codes(message, expected):
    assert inf.pair_error_code(message) == expected


def test_write_exports_csv_only_without_coordinates(tmp_path):
    crowns = [{"id": 1, "x0": 0, "y0": 0, "x1": 10, "y1": 10, "score": 0.9, "height_m": 12.3, "bad_pixels": 0.0},
              {"id": 2, "x0": 5, "y0": 5, "x1": 9, "y1": 9, "score": 0.5, "height_m": None, "bad_pixels": 0.4}]
    assert inf.write_exports(tmp_path, crowns, None) == ["crowns.csv"]
    rows = list(csv.DictReader(open(tmp_path / "crowns.csv", encoding="utf-8")))
    assert rows[0]["height_m"] == "12.3" and rows[1]["height_m"] == "" and rows[1]["bad_pixels"] == "0.4"
    assert "lon" not in rows[0] and not (tmp_path / "crowns.geojson").exists()


def test_write_exports_geojson_with_coordinates(tmp_path):
    crowns = [{"id": 1, "height_m": 20.0, "score": 0.8, "crown_width_m": 5.0, "edge": False, "lon": -75.0, "lat": 39.7}]
    files = inf.write_exports(tmp_path, crowns, {"crs": "EPSG:32618"})
    assert files == ["crowns.csv", "crowns.geojson"]
    gj = json.loads((tmp_path / "crowns.geojson").read_text(encoding="utf-8"))
    f = gj["features"][0]
    assert gj["type"] == "FeatureCollection" and f["geometry"]["coordinates"] == [-75.0, 39.7]
    assert f["properties"]["height_m"] == 20.0 and gj["source_crs"] == "EPSG:32618"


def test_save_preview_limits_the_size(tmp_path):
    s = inf.save_preview(np.zeros((1000, 3000, 3), np.uint8), tmp_path / "p.jpg")
    assert s == pytest.approx(2000 / 3000)
    assert Image.open(tmp_path / "p.jpg").size == (2000, 667)
    assert inf.save_preview(np.zeros((100, 200, 3), np.uint8), tmp_path / "q.jpg") == 1.0


def test_pair_model_hashes_match_the_thesis_records():
    assert inf.DEFAULT_PAIR_MODEL == "ft4"
    assert inf.PAIR_MODELS["ft4"]["sha256"] == "F59052DAF1EDD518F689E3BCFF7E83542876C2D97095651DE7D4B473DB67524C".lower()
    assert inf.PAIR_MODELS["ft"]["sha256"] == "26EB0F87546B86385827BCC471F82644D064556D25773D340D8F03CC3D68A642".lower()
    assert inf.PAIR_MODELS["t2r"]["sha256"] == "1ED17A5572A010A695C250F8D629F9FC8E0B7646C447104331BCF3083406365A".lower()
    assert math.isclose(inf.TARGET_GSD_M * inf.PATCH_PX, 25.6)


def test_changed_pair_checkpoint_is_refused(tmp_path):
    ckpt = tmp_path / "repo" / inf.PAIR_MODELS["ft4"]["ckpt"]
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"not the recorded model")
    eng = inf.Engine(tmp_path / "repo", tmp_path / "jobs")
    with pytest.raises(AppError) as e:
        eng.pair_pipeline("ft4")
    assert code(e) == "model_changed" and e.value.status == 503
    h = eng.health()
    assert h["pair_model_sha256_ok"] is False and h["pair_models"]["ft4"]["sha256_ok"] is False


def test_unknown_pair_model_is_refused(tmp_path):
    eng = inf.Engine(tmp_path / "repo", tmp_path / "jobs")
    with pytest.raises(AppError) as e:
        eng.pair_pipeline("nonexistent")
    assert code(e) == "model_invalid" and e.value.status == 422
