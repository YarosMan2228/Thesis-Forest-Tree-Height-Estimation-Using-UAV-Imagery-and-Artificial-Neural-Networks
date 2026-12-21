"""Journal 707: two statements of Appendix 5 about the heights measured with the drone, recomputed with the corrected
camera heading (FlightYawDegree, journal 643).  Until thesis v23 they were given from the calculation made before the
correction (journal 624):

  1. repeatability - trees measured from more than one side photograph and the spread of their heights;
  2. what the +-5 m acceptance window removes - columns, trees, and the agreement with the lidar of 2013 without it.

Inputs (written by runs/relabel_643/drone_heights/own_heights_flight.py / own_heights_gimbal.py and analysis_yaw.py):
    runs/relabel_643/drone_heights/<heading>/cols_<site>_t5.csv     skyline columns accepted with the window
    runs/relabel_643/drone_heights/<heading>/cols_<site>_t100.csv   the same without the window (tolerance 100 m)
    runs/relabel_643/drone_heights/heights_<heading>.csv            final trees (64 before, 69 after the correction)
The old heading ("gimbal") is recomputed as a check of the procedure: it must give the 16 trees and 1.48 m of journal 624.

    .venv/Scripts/python scripts/drone/drone_heights/recount_707.py
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
W = ROOT / "runs/relabel_643/drone_heights"
SITES = ("uzvaras", "mezaparks")
TOPS_DIRS = {"uzvaras": "runs/final_drone_test_2026-10-19", "mezaparks": "runs/own_flight_2026-10-18_mezaparks"}
KEY = ["site", "series", "tid"]


def tops() -> pd.DataFrame:
    t = []
    for site, d in TOPS_DIRS.items():
        for f in glob.glob(str(ROOT / d / "s*_50m" / "tree_tops.csv")):
            x = pd.read_csv(f)
            x["series"], x["site"] = os.path.basename(os.path.dirname(f)), site
            t.append(x)
    return pd.concat(t).rename(columns={"tree_id": "tid"})


def columns(heading: str, tol: int) -> pd.DataFrame:
    """Skyline columns whose ray passes within 1.5 m of a lidar top (the rule of analysis4.py / analysis_yaw.py)."""
    c = []
    for site in SITES:
        x = pd.read_csv(W / heading / f"cols_{site}_t{tol}.csv").rename(columns={"tree_id": "tid"})
        x["site"] = site
        c.append(x[x.lat < 1.5])
    return pd.concat(c, ignore_index=True)


def trees(cols: pd.DataFrame) -> pd.DataFrame:
    """One row per tree and series: the photograph in which the top is closest to camera level (median of the three
    columns nearest to the top), the number of photographs of the tree and the range of its heights over them; then the
    rules of the measurement - within 60 m, elevation angle at most 15 degrees."""
    def pick(df):
        df = df.sort_values("lat").head(3)
        return pd.Series(dict(h_d=df.h_d.median(), th=df.th.median(), d=df.d.median(), h_als=df.h_als.iloc[0]))
    g = cols.groupby(KEY + ["frame"]).apply(pick).reset_index()
    agg = g.groupby(KEY).agg(n=("frame", "size"), hmin=("h_d", "min"), hmax=("h_d", "max")).reset_index()
    best = g.sort_values("th").groupby(KEY).head(1).merge(agg, on=KEY)
    return best[(best.d <= 60) & (best.th <= 15)]


def dedupe(t: pd.DataFrame, first: pd.DataFrame, xy: pd.DataFrame) -> pd.DataFrame:
    """A tree seen in two series counts once (tops closer than 1.5 m); the trees of the final table are kept first."""
    t = t.merge(xy[KEY + ["x", "y"]], on=KEY)
    pref = set(map(tuple, first[KEY].values))
    t = t.assign(pref=[tuple(r) in pref for r in t[KEY].values]).sort_values("pref", ascending=False, kind="stable")
    keep = []
    for _, r in t.iterrows():
        if any(k["site"] == r.site and np.hypot(k["x"] - r.x, k["y"] - r.y) < 1.5 for k in keep):
            continue
        keep.append(r)
    return pd.DataFrame(keep)


def agreement(t: pd.DataFrame) -> dict:
    e = t.h_d - t.h_als
    return dict(n=int(len(t)), by_site={s: int((t.site == s).sum()) for s in SITES}, r=round(float(np.corrcoef(t.h_d, t.h_als)[0, 1]), 3),
                diff_mean=round(float(e.mean()), 2), diff_sd=round(float(e.std()), 2))


def main():
    xy, out = tops(), {}
    for heading in ("gimbal", "flight"):
        final = pd.read_csv(W / f"heights_{heading}.csv")            # the trees of the thesis (analysis_yaw.py)
        c5, c100 = columns(heading, 5), columns(heading, 100)
        t5 = trees(c5)
        m = final[KEY].merge(t5, on=KEY, how="left")
        assert m.n.notna().all() and len(m) == len(final), "every tree of the final table must be found again"
        rep = m[m.n >= 2]
        spread = rep.hmax - rep.hmin
        with_window, no_window = dedupe(t5, final, xy), dedupe(trees(c100), final, xy)
        assert len(with_window) == len(final), (len(with_window), len(final))
        k5, k100 = set(map(tuple, with_window[KEY].values)), set(map(tuple, no_window[KEY].values))
        lost = no_window[[tuple(r) not in k5 for r in no_window[KEY].values]]
        out[heading] = dict(
            trees=int(len(final)), by_site={s: int((final.site == s).sum()) for s in SITES},
            repeat=dict(n=int(len(rep)), two_photos=int((rep.n == 2).sum()), three_or_more=int((rep.n >= 3).sum()), max_photos=int(rep.n.max()),
                        by_site={s: int((rep.site == s).sum()) for s in SITES}, spread_mean=round(float(spread.mean()), 2),
                        spread_median=round(float(spread.median()), 2), spread_max=round(float(spread.max()), 2)),
            window=dict(columns_without=int(len(c100)), columns_with=int(len(c5)), columns_rejected=int(len(c100) - len(c5)),
                        columns_rejected_by_site={s: int((c100.site == s).sum() - (c5.site == s).sum()) for s in SITES},
                        with_window=agreement(with_window), without_window=agreement(no_window),
                        trees_only_without_window=int(len(lost)), trees_only_without_by_site={s: int((lost.site == s).sum()) for s in SITES},
                        trees_only_with_window=int(len(k5 - k100))))
    g = out["gimbal"]
    assert g["trees"] == 64 and g["repeat"]["n"] == 16 and g["repeat"]["spread_mean"] == 1.48, g["repeat"]   # journal 624
    assert out["flight"]["trees"] == 69
    (W / "recount_707.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for heading, o in out.items():
        print(heading, json.dumps(o))


if __name__ == "__main__":
    main()
