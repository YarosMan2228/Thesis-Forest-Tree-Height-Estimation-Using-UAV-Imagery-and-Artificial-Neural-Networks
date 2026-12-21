import numpy as np
import pandas as pd

from treeheight.data.frames import default_group, frames_intersecting_tiles, infer_flight_lines, parse_neon_l1_name


def _frames():
    rows = []
    seq = 100
    # two N-S flight lines 400 m apart, 6 exposures each, 250 m along-track step, 800 x 650 m footprints
    for line, x0 in enumerate((732000.0, 732400.0)):
        ys = np.arange(4716000.0, 4716000.0 + 6 * 250, 250)
        if line == 1:
            ys = ys[::-1]  # the aircraft turns around
        for y in ys:
            rows.append({"name": f"C0119_2019-08-11_{seq}_{seq + 1325}_ort.tif", "left": x0, "right": x0 + 800, "bottom": y, "top": y + 650, "group": "x"})
            seq += 1
    # another day
    rows.append({"name": "C0119_2019-08-20_500_1825_ort.tif", "left": 731000.0, "right": 731800.0, "bottom": 4716000.0, "top": 4716650.0, "group": "x"})
    return pd.DataFrame(rows)


def test_parse_and_default_group():
    p = parse_neon_l1_name("C0119_2019-08-11_18826_20151_ort.tif")
    assert p == {"camera": "C0119", "date": "2019-08-11", "seq": 18826, "seq2": 20151}
    assert default_group("C0119_2019-08-11_18826_20151_ort.tif") == "2019-08-11_L000"
    assert parse_neon_l1_name("2019_HARV_6_722000_4700000_image.tif") is None


def test_infer_flight_lines_splits_on_turn_and_date():
    df = infer_flight_lines(_frames())
    groups = df["group"].tolist()
    assert groups[:6] == ["2019-08-11_L001"] * 6
    assert groups[6:12] == ["2019-08-11_L002"] * 6
    assert groups[12] == "2019-08-20_L003"


def _reference(df, gi, margin):
    e, n = (float(v) for v in gi.split("_"))
    x0, y0, x1, y1 = e - margin, n - margin, e + 1000 + margin, n + 1000 + margin
    return {r["name"] for _, r in df.iterrows() if r.left < x1 and r.right > x0 and r.bottom < y1 and r.top > y0}


def test_frames_intersecting_tiles():
    df = _frames()
    for gi, margin in (("732000_4716000", 0), ("731000_4716000", 0), ("731000_4716000", 50), ("732000_4716000", 50)):
        sel = set(frames_intersecting_tiles(df, [gi], margin_m=margin)["name"])
        assert sel == _reference(df, gi, margin), (gi, margin)
    assert len(frames_intersecting_tiles(df, ["732000_4716000"], margin_m=0)) == 8  # 4 exposures of each line
    assert len(frames_intersecting_tiles(df, ["731000_4716000"], margin_m=0)) == 1  # touching x = 732000 does not count
    assert len(frames_intersecting_tiles(df, ["731000_4716000"], margin_m=50)) == 1 + 5
