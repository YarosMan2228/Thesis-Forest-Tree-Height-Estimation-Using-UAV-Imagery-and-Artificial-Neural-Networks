"""Check a DJI series against the field rules from the EXIF/XMP of its originals (field protocol §2 and §5, journal 558).

Per frame: height above the take-off point (``RelativeAltitude``), gimbal pitch and yaw, the step from the previous frame
(GPS distance) and the change of height and yaw; flags for the rules of §2:

* ``not_nadir``  - gimbal pitch more than 1° from -90°;
* ``pitch_moved`` - pitch differs from the first frame of the series by more than 0.5° (camera touched in the series);
* ``turn``       - gimbal yaw (or, if absent, flight yaw) changed by more than 10° from the previous frame (the pair is dropped by the build);
* ``climb``      - height changed by more than 1 m from the previous frame (the epipole moves into the frame);
* ``short_step`` - less than 2 m from the previous frame (almost no parallax).

The barometric height is only a check (S3), never the flight height of a numeric result.  The output holds no
coordinates, only distances, so it may be shared; still keep it next to the frames in ``data/`` (not in git).

    .venv/Scripts/python scripts/drone/xmp_check.py data/drone_lv/raw/<flight> --out data/drone_lv/<flight>_xmp_check.csv \\
        [--flight-log data/drone_lv/flight_log.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LIMITS = {"nadir_deg": 1.0, "pitch_moved_deg": 0.5, "turn_deg": 10.0, "climb_m": 1.0, "short_step_m": 2.0}
FLAGS = ("not_nadir", "pitch_moved", "turn", "climb", "short_step")


def read_xmp_angles(path: str | Path) -> dict:
    """Gimbal and flight angles of the DJI XMP block (None where absent)."""
    from treeheight.inference.drone import _xmp_float

    head = Path(path).read_bytes()[:400_000].decode("latin-1", errors="ignore")
    start = head.find("<x:xmpmeta")
    xmp = head[start: head.find("</x:xmpmeta>", start) + 12] if start >= 0 else ""
    return {k: _xmp_float(xmp, f"drone-dji:{k}") for k in ("GimbalYawDegree", "GimbalRollDegree", "FlightPitchDegree", "FlightRollDegree")}


def angle_diff(a, b) -> np.ndarray:
    """a - b wrapped to (-180, 180]."""
    d = (np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0 - 180.0
    return np.where(d == -180.0, 180.0, d)


def frame_table(frames_dir: str | Path, flight_log: str | Path | None = None) -> pd.DataFrame:
    from treeheight.inference.drone import haversine_m, read_drone_meta

    files = sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if not files:
        raise ValueError(f"no JPEG frames in {frames_dir}")
    series = {p.name: "all" for p in files}
    if flight_log is not None:
        from treeheight.inference.scale import read_flight_log, series_of_frames

        series = series_of_frames([p.name for p in files], read_flight_log(flight_log))
    rows, prev = [], {}
    for p in files:
        m = read_drone_meta(p)
        ang = read_xmp_angles(p)
        s = series.get(p.name)
        yaw = ang["GimbalYawDegree"] if ang["GimbalYawDegree"] is not None else m.flight_yaw_deg  # cameras without gimbal yaw
        r = {"frame": p.name, "series": s, "time": m.timestamp, "rel_alt_m": m.relative_altitude_m, "gimbal_pitch_deg": m.gimbal_pitch_deg,
             "gimbal_yaw_deg": ang["GimbalYawDegree"], "flight_yaw_deg": m.flight_yaw_deg, "step_m": np.nan, "climb_m": np.nan,
             "yaw_change_deg": np.nan}
        q = prev.get(s) if s is not None else None  # a frame outside every series is not compared with others
        if q is not None:
            if None not in (m.lat, m.lon, q["lat"], q["lon"]):
                r["step_m"] = haversine_m(q["lat"], q["lon"], m.lat, m.lon)
            if m.relative_altitude_m is not None and q["alt"] is not None:
                r["climb_m"] = m.relative_altitude_m - q["alt"]
            if yaw is not None and q["yaw"] is not None:
                r["yaw_change_deg"] = float(angle_diff(yaw, q["yaw"]))
        elif s is None:  # outside every series: compared with nothing, its own pitch is the reference
            prev["first:None"] = {"pitch": m.gimbal_pitch_deg}
        else:
            prev.setdefault(f"first:{s}", {"pitch": m.gimbal_pitch_deg})
        r["pitch_vs_first_deg"] = (m.gimbal_pitch_deg - prev[f"first:{s}"]["pitch"]
                                   if None not in (m.gimbal_pitch_deg, prev[f"first:{s}"]["pitch"]) else np.nan)
        prev[s] = {"lat": m.lat, "lon": m.lon, "alt": m.relative_altitude_m, "yaw": yaw}
        rows.append(r)
    t = pd.DataFrame(rows)
    pitch = pd.to_numeric(t.gimbal_pitch_deg, errors="coerce")
    t["not_nadir"] = (pitch + 90.0).abs() > LIMITS["nadir_deg"]
    t["pitch_moved"] = t.pitch_vs_first_deg.abs() > LIMITS["pitch_moved_deg"]
    t["turn"] = t.yaw_change_deg.abs() > LIMITS["turn_deg"]
    t["climb"] = t.climb_m.abs() > LIMITS["climb_m"]
    t["short_step"] = t.step_m < LIMITS["short_step_m"]
    return t


def series_summary(t: pd.DataFrame) -> pd.DataFrame:
    return t.groupby("series", sort=False).agg(
        n_frames=("frame", "size"), rel_alt_median_m=("rel_alt_m", "median"), rel_alt_range_m=("rel_alt_m", lambda v: float(np.ptp(v.dropna())) if v.notna().any() else np.nan),
        step_median_m=("step_m", "median"), max_abs_yaw_change_deg=("yaw_change_deg", lambda v: float(v.abs().max())),
        max_abs_climb_m=("climb_m", lambda v: float(v.abs().max())), **{f"n_{f}": (f, "sum") for f in FLAGS}).reset_index()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("--out", required=True, help="per-frame CSV (new file; nothing is overwritten)")
    ap.add_argument("--flight-log", default=None, help="flight_log.csv (series, first_frame, last_frame, baro_m) to split the series")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f"{out} exists: choose a new file")
    t = frame_table(a.frames, a.flight_log)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    s = series_summary(t)
    s.to_csv(out.with_name(out.stem + "_series.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.round(2).to_string(index=False))
    bad = t[t[list(FLAGS)].any(axis=1)]
    print(f"\n{len(bad)} of {len(t)} frames flagged" + ("" if bad.empty else ":\n" + bad[["frame", "series", *[f for f in FLAGS if bad[f].any()]]].to_string(index=False)))


if __name__ == "__main__":
    main()
