"""Tree height measured with the drone itself (author's idea, 17.10.2026), for the calibration trees of a flight.

Per tree two photos of the same flight, taken off from the ground at the tree's base:

* ``mark_photo`` - camera straight down above the tree (series height): its GPS is the position of the trunk and it
  identifies the tree on the series frames;
* ``side_photo`` - 10-20 m beside the crown, camera near horizontal, the drone climbed until the top is on the
  horizontal centre line.

The top is ``h = H_side + D * tan(pitch + atan((cy - v) / f))`` above the take-off point: H_side the RelativeAltitude
of the side photo, D the GPS distance mark -> side, v the image row of the top (clicked; empty = assumed on the centre
line), f = 1906.25 px (DJI specifications, journal 580).  Near the centre line the GPS error of D hardly matters; the
range columns give the height for D +- ``--dist-err`` and, for an unclicked top, v +- ``--v-margin`` px.

    .venv/Scripts/python scripts/drone/side_view_height.py trees.csv --photos <flight folder> --out heights.csv

``trees.csv``: ``tree,mark_photo,side_photo,top_v[,base_offset_m]``; base_offset_m = ground of the tree's base minus
the take-off ground (default 0).  The output holds no coordinates.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

F_NEO2_PX = 1906.25
NADIR_TOL_DEG = 5.0


def top_height(h_cam: float, pitch_deg: float, v_px: float, cy: float, f_px: float, dist_m: float,
               base_offset_m: float = 0.0) -> float:
    """Height of the top above the tree's base: camera height + horizontal distance x tangent of the elevation angle."""
    elev = math.radians(pitch_deg) + math.atan((cy - v_px) / f_px)
    return h_cam + dist_m * math.tan(elev) - base_offset_m


def height_range(h_cam, pitch_deg, v_px, cy, f_px, dist_m, base_offset_m=0.0, dist_err_m=2.0, v_err_px=0.0):
    """(min, max) of the height over D +- dist_err_m and v +- v_err_px."""
    hs = [top_height(h_cam, pitch_deg, v, cy, f_px, max(d, 0.1), base_offset_m)
          for d in (dist_m - dist_err_m, dist_m + dist_err_m) for v in (v_px - v_err_px, v_px + v_err_px)]
    return min(hs), max(hs)


def main(argv=None) -> pd.DataFrame:
    from treeheight.inference.drone import haversine_m, read_drone_meta

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trees", help="CSV: tree,mark_photo,side_photo,top_v[,base_offset_m]")
    ap.add_argument("--photos", required=True, help="folder with the photos")
    ap.add_argument("--out", required=True, help="new CSV")
    ap.add_argument("--focal-px", type=float, default=F_NEO2_PX)
    ap.add_argument("--dist-err", type=float, default=2.0, help="GPS error of the mark-side distance [m]")
    ap.add_argument("--v-margin", type=float, default=150.0, help="pixel margin of an unclicked top [px]")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f"{out} exists: choose a new file")
    tab = pd.read_csv(a.trees)
    rows = []
    for r in tab.itertuples():
        mark, side = read_drone_meta(Path(a.photos) / r.mark_photo), read_drone_meta(Path(a.photos) / r.side_photo)
        if mark.gimbal_pitch_deg is None or abs(mark.gimbal_pitch_deg + 90.0) > NADIR_TOL_DEG:
            raise ValueError(f"{r.tree}: mark photo {r.mark_photo} is not nadir (pitch {mark.gimbal_pitch_deg})")
        if None in (mark.lat, mark.lon, side.lat, side.lon, side.relative_altitude_m, side.gimbal_pitch_deg):
            raise ValueError(f"{r.tree}: GPS, height or gimbal pitch missing in the photos")
        dist = haversine_m(mark.lat, mark.lon, side.lat, side.lon)
        clicked = not pd.isna(r.top_v)
        cy = side.height / 2.0
        v = float(r.top_v) if clicked else cy
        off = float(getattr(r, "base_offset_m", 0.0) or 0.0) if not pd.isna(getattr(r, "base_offset_m", 0.0)) else 0.0
        h = top_height(side.relative_altitude_m, side.gimbal_pitch_deg, v, cy, a.focal_px, dist, off)
        lo, hi = height_range(side.relative_altitude_m, side.gimbal_pitch_deg, v, cy, a.focal_px, dist, off,
                              a.dist_err, 0.0 if clicked else a.v_margin)
        rows.append(dict(tree=r.tree, mark_photo=r.mark_photo, side_photo=r.side_photo, side_height_m=side.relative_altitude_m,
                         side_pitch_deg=side.gimbal_pitch_deg, dist_m=round(dist, 2), top_v=v, top_clicked=clicked,
                         base_offset_m=off, height_m=round(h, 2), height_lo_m=round(lo, 2), height_hi_m=round(hi, 2)))
    t = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(t.to_string(index=False))
    return t


if __name__ == "__main__":
    main()
