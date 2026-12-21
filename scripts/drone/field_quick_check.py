"""Quick check on the laptop in the field (rule R-L, journal 627): did the flight give usable nadir series?

Splits the photos of a folder into runs (pause > 60 s, gimbal pitch change > 5 deg or height change > 5 m) and prints
one line per run: what it is (nadir series / side photos / take-off photo), number of photos, height, step, turns and
a verdict; for a nadir series also whether a take-off photo (below 5 m) precedes it within 25 min - own_flight needs it
for the take-off elevation on relief (journal 631).  Reads only EXIF/XMP, changes nothing.

    .venv/Scripts/python scripts/drone/field_quick_check.py <folder with DJI JPGs>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xmp_check import frame_table  # noqa: E402

GAP_S, PITCH_JUMP, ALT_JUMP = 60, 5.0, 5.0


def runs(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["ts"] = pd.to_datetime(t.time, format="%Y:%m:%d %H:%M:%S", errors="coerce")
    pitch = pd.to_numeric(t.gimbal_pitch_deg, errors="coerce")
    alt = pd.to_numeric(t.rel_alt_m, errors="coerce")
    new = (t.ts.diff().dt.total_seconds() > GAP_S) | (pitch.diff().abs() > PITCH_JUMP) | (alt.diff().abs() > ALT_JUMP)
    t["run"] = new.cumsum()
    t["pitch"], t["alt"] = pitch, alt
    return t


def verdict(g: pd.DataFrame) -> tuple[str, str]:
    p, a, n = g.pitch.median(), g.alt.median(), len(g)
    if a < 5:
        return "take-off photo", "OK"
    if p > -30:
        return "side photos", "OK" if n >= 3 else "few"
    if abs(p + 90) > 1:  # own_flight.SERIES_RULES nadir_deg = 1
        return "tilted camera", "NOT USABLE: camera must be -90"
    steps = g.step_m.iloc[1:]
    yaw = g.yaw_change_deg.iloc[1:].abs()
    bad = []
    if n < 15:
        bad.append(f"only {n} photos (need >= 15)")
    if not 40 <= a <= 55:
        bad.append(f"height {a:.0f} m (need ~50)")
    if steps.notna().any() and not 3 <= steps.median() <= 12:
        bad.append(f"step {steps.median():.1f} m (need 5-10)")
    if (yaw > 10).sum() > 1:
        bad.append(f"{int((yaw > 10).sum())} turns > 10 deg")
    if (g.climb_m.iloc[1:].abs() > 1).sum() > 1:
        bad.append("height changed in the series")
    if (g.pitch.sub(-90).abs() > 1).sum() > 0:
        bad.append(f"{int((g.pitch.sub(-90).abs() > 1).sum())} photos not at -90")
    return "nadir series", "OK" if not bad else "; ".join(bad)


def _takeoff_before(t: pd.DataFrame, start) -> str:
    """'yes' if a photo below 5 m was taken at most 25 min before ``start`` with no pause > 5 min in between
    (own_flight.TAKEOFF_RULES)."""
    dt = (start - t.ts).dt.total_seconds()
    low = t.ts[(t.alt < 5) & (dt >= 0) & (dt <= 1500)]
    if len(low) and t.ts[(t.ts >= low.max()) & (t.ts <= start)].sort_values().diff().dt.total_seconds().max() <= 300:
        return "yes"
    return "NO - take one photo at 2-3 m before the next flight"


def main(folder: str) -> None:
    t = runs(frame_table(folder))
    rows = []
    for k, g in t.groupby("run"):
        kind, v = verdict(g)
        st = g.step_m.iloc[1:]
        rows.append(dict(run=k + 1, start=g.ts.iloc[0].strftime("%H:%M:%S") if pd.notna(g.ts.iloc[0]) else "?",
                         first=g.frame.iloc[0].split("_")[2] if g.frame.iloc[0].count("_") >= 2 else g.frame.iloc[0], photos=len(g), kind=kind, height_m=round(g.alt.median(), 1),
                         pitch=round(g.pitch.median(), 1),
                         step_m=round(st.median(), 1) if st.notna().any() else np.nan, verdict=v,
                         takeoff=_takeoff_before(t, g.ts.iloc[0]) if kind == "nadir series" else ""))
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(r.to_string(index=False))
    ok = r[(r.kind == "nadir series") & (r.verdict == "OK")]
    print(f"\n{len(t)} photos; usable nadir series: {len(ok)} ({int(ok.photos.sum()) if len(ok) else 0} photos); "
          f"side photos: {int(r[r.kind == 'side photos'].photos.sum())}; photos below 5 m (take-off): {int((t.alt < 5).sum())}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
