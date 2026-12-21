"""Journal 643: the lidar labels of the own flights were projected with GimbalYawDegree, but the Neo 2 camera heading is
FlightYawDegree (no yaw axis on the gimbal; image motion vs GPS track agrees with the flight yaw within 0-2 deg on 13
series).  This script re-projects the same lidar tops (tree_tops.csv, same take-off elevation, same frames) with the
flight yaw and re-runs the frozen models on the new labels.  Nothing is trained; the old folders are not touched.

    labels   : new labels.csv (+ check that the gimbal yaw reproduces the old labels exactly)
    evaluate : build-drone-dataset (same recipe) + evaluate-drone of T2-R, mix, FT, FT4
    compare  : old vs new labels per set; physical trees (radius 3 m); paired bootstrap on trees labelled both times

    .venv/Scripts/python scripts/drone/relabel_yaw_643.py labels   --out runs/relabel_643
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_drone_test as fd  # noqa: E402
import lgia_drone_test as lg  # noqa: E402
import own_flight as of  # noqa: E402

ROOT = lg.ROOT
SETS = {
    "lgia": ("runs/lgia_drone_test_2026-11-07", ["s12_50m", "s22_51m", "s35_51m", "s52_48m"]),
    "uzvaras": ("runs/final_drone_test_2026-10-19", ["s02_50m", "s03_50m", "s14_50m", "s26_50m", "s34_50m"]),
    "mezaparks": ("runs/own_flight_2026-10-18_mezaparks", ["s47_50m", "s57_50m"]),  # s64: no pair with a ground plane (journal 581)
}
CKPT = {"t2r": of.T2R, "mix": of.MIX, "ft": "runs/ft_own_riga_595/FINAL_all_sites/model/best.pt",
        "ft4": "runs/ft_own_riga_616/FINAL4_all_sites/model/best.pt"}
MODELS = ["T2R", "MIX", "K2", "FT", "FT4", "T2R_S", "FT_S", "FT4_S"]


def z_takeoff(run: Path, s: str):
    f = run / "prepare_summary.json"
    return json.load(open(f))[s].get("z_takeoff") if f.exists() else None


def labels(out: Path):
    rep = {}
    for name, (run, series) in SETS.items():
        run = ROOT / run
        for s in series:
            d, od = run / s, out / name / s
            od.mkdir(parents=True, exist_ok=True)
            fs = of.read_frames(d / "frames").reset_index(drop=True)
            tops = pd.read_csv(d / "tree_tops.csv")
            zt = z_takeoff(run, s)
            old = pd.read_csv(d / "labels.csv")
            chk, _ = of.make_labels(fs.assign(yaw=fs.gimbal_yaw), tops, z_takeoff=zt)
            same = len(chk) == len(old) and np.allclose(chk[["x", "y"]].values, old[["x", "y"]].values, atol=0.11) and (chk.frame.values == old.frame.values).all()
            new, zopen = of.make_labels(fs, tops, z_takeoff=zt)
            new.to_csv(od / "labels.csv", index=False)
            for f in ("tree_tops.csv", "altitude_by_frame.csv"):
                shutil.copy2(d / f, od / f)
            if (d / "terrain.csv").exists():
                of.label_terrain(new, tops, pd.read_csv(d / "terrain.csv")).to_csv(od / "label_terrain.csv", index=False)
            both = old.merge(new, on="tree_id", suffixes=("_o", "_n"))
            sf = both[both.frame_o == both.frame_n]
            rep[f"{name}/{s}"] = dict(old_reproduced=bool(same), n_old=len(old), n_new=len(new), n_both=len(both),
                                      dyaw_median=round(float(((fs.yaw - fs.gimbal_yaw + 180) % 360 - 180).median()), 1),
                                      shift_px_median_same_frame=round(float(np.hypot(sf.x_o - sf.x_n, sf.y_o - sf.y_n).median()), 1) if len(sf) else None,
                                      z_open=round(zopen, 3))
            print(name, s, rep[f"{name}/{s}"], flush=True)
    json.dump(rep, open(out / "labels_report.json", "w"), indent=1)


# 17.10 flights: the earlier per-flight scripts (runs/own_flight_2026-10-17*/make_labels.py; registration was not accepted,
# so k = 1, no shift/rotation) - re-run here with the same tops, plots and margin, the yaw taken from FlightYawDegree
SETS17 = {"A_35m": ("runs/own_flight_2026-10-17", "data/drone_lv/raw/2026-10-17_neo2", (234, 257)),
          "B_40m": ("runs/own_flight_2026-10-17", "data/drone_lv/raw/2026-10-17_neo2", (258, 279)),
          "C_50m": ("runs/own_flight_2026-10-17", "data/drone_lv/raw/2026-10-17_neo2", (280, 298)),
          "kipsala_50m": ("runs/own_flight_2026-10-17_kipsala", "data/drone_lv/raw/2026-10-17_neo2_kipsala", (301, 331))}


def labels17(out: Path):
    import math
    rep = {}
    for name, (run, raw, (a, b)) in SETS17.items():
        tops = pd.read_csv(ROOT / run / "lidar" / "tree_tops.csv")
        files = sorted(p for p in (ROOT / raw).iterdir() if p.suffix.upper() == ".JPG" and a <= int(p.name[19:23]) <= b)
        rows = []
        for p in files:
            r = p.read_bytes()[:300000]
            rows.append(dict(frame=p.name, gy=of._xmp(r, "drone-dji:GimbalYawDegree"), fy=of._xmp(r, "drone-dji:FlightYawDegree"),
                             lat=of._xmp(r, "drone-dji:GpsLatitude"), lon=of._xmp(r, "drone-dji:GpsLongitude"), H=of._xmp(r, "drone-dji:RelativeAltitude")))
        from pyproj import Transformer
        tr = Transformer.from_crs(4326, 3059, always_xy=True)
        fs = pd.DataFrame(rows)
        fs["x"], fs["y"] = tr.transform(fs.lon.values, fs.lat.values)
        old = pd.read_csv(ROOT / run / name / "labels.csv")

        def make(yawcol):
            inside = tops[(tops.x > fs.x.min() - 60) & (tops.x < fs.x.max() + 60) & (tops.y > fs.y.min() - 60) & (tops.y < fs.y.max() + 60)]
            zopen = float(np.median(inside.z_ground))
            res = []
            for t in inside.itertuples():
                best = None
                for f in fs.iloc[:-1].itertuples():
                    hc = f.H - (t.z_ground - zopen)
                    if hc - t.h_ref < 3:
                        continue
                    s = (hc - t.h_ref) / 1906.25
                    de, dn, al = t.x - f.x, t.y - f.y, math.radians(getattr(f, yawcol))
                    u = 2000 + (math.cos(al) * de - math.sin(al) * dn) / s
                    v = 1500 + (-math.sin(al) * de - math.cos(al) * dn) / s
                    if 150 <= u < 3850 and 150 <= v < 2850:
                        dc = math.hypot(u - 2000, v - 1500)
                        if best is None or dc < best[0]:
                            best = (dc, f.frame, u, v)
                if best:
                    res.append(dict(frame=best[1], x=round(best[2], 1), y=round(best[3], 1), height_m=t.h_ref, tree_id=t.tree_id))
            return pd.DataFrame(res)

        chk = make("gy")
        same = len(chk) == len(old) and np.allclose(chk[["x", "y"]].values, old[["x", "y"]].values, atol=0.11)
        new = make("fy").merge(old[["tree_id", "species", "plot", "split"]], on="tree_id", how="left")
        new["species"], new["split"] = new.species.fillna("unknown"), new.split.fillna("test")
        if new["plot"].isna().any():  # a top that was not labelled before: same plot rule as the old script
            cy = 312495.0
            pl = (lambda y: "south" if y - cy < -15 else ("centre" if y - cy < 30 else "north")) if name != "kipsala_50m" else                  (lambda y: "south" if y < 312630 else ("centre" if y < 312683 else "north"))
            ty = new.tree_id.map(dict(zip(tops.tree_id, tops.y)))
            new.loc[new["plot"].isna(), "plot"] = ty[new["plot"].isna()].map(pl)
        od = out / "riga17" / name
        od.mkdir(parents=True, exist_ok=True)
        new[["frame", "x", "y", "height_m", "tree_id", "species", "plot", "split"]].to_csv(od / "labels.csv", index=False)
        shutil.copy2(ROOT / run / name / "altitude_by_frame.csv", od / "altitude_by_frame.csv")
        tops.to_csv(od / "tree_tops.csv", index=False)
        both = old.merge(new, on="tree_id", suffixes=("_o", "_n"))
        sf = both[both.frame_o == both.frame_n]
        rep[name] = dict(old_reproduced=bool(same), n_old=len(old), n_new=len(new), n_both=len(both),
                         dyaw_median=round(float(((fs.fy - fs.gy + 180) % 360 - 180).median()), 1),
                         shift_px_median_same_frame=round(float(np.hypot(sf.x_o - sf.x_n, sf.y_o - sf.y_n).median()), 1) if len(sf) else None)
        print(name, rep[name], flush=True)
    json.dump(rep, open(out / "labels17_report.json", "w"), indent=1)


def evaluate(out: Path):
    for name, (run, series) in SETS.items():
        for s in series:
            d, od = ROOT / run / s, out / name / s
            if not (od / "ds_gsd010" / "index.csv").exists():
                of._run(["-m", "treeheight", "build-drone-dataset", "--frames", str(d / "frames"), "--labels", str(od / "labels.csv"),
                         "--out", str(od / "ds_gsd010"), "--target-gsd", "0.10", "--align", "ground", "--pair-steps", "1", "2",
                         "--altitude-by-frame", str(od / "altitude_by_frame.csv"), "--allow-baro"], od / "build.log")
            if not (od / "ds_gsd010" / "index.csv").exists():
                print(name, s, "no instances", flush=True)
                continue
            for tag, ck in CKPT.items():
                if not (od / f"eval_{tag}" / "test_pair_predictions.csv").exists():
                    of._run(["-m", "treeheight", "evaluate-drone", "--checkpoint", ck, "--data", str(od / "ds_gsd010"), "--split", "test",
                             "--z0-mode", "zero", "--out", str(od / f"eval_{tag}")], od / f"eval_{tag}.log")
            print(name, s, "evaluated", flush=True)
    print("EVAL_DONE", flush=True)


def pairs(d: Path, sites) -> pd.DataFrame:
    rd = lambda n: pd.read_csv(d / n / "test_pair_predictions.csv")  # noqa: E731
    p = rd("eval_t2r")[["instance", "tree_id", "height_m", "height_pred_m", "h_stereo"]].rename(columns={"height_pred_m": "T2R", "h_stereo": "T2R_S"})
    for tag in ("mix", "ft", "ft4"):
        if not (d / f"eval_{tag}").exists():
            continue
        e = rd(f"eval_{tag}")
        cols = {"height_pred_m": tag.upper()} | ({"h_stereo": f"{tag.upper()}_S"} if tag != "mix" else {})
        p = p.merge(e[["instance", *cols]].rename(columns=cols), on="instance")
    w = np.clip((p.T2R - 15) / 5, 0, 1)
    p["K2"] = (1 - w) * p.T2R + w * p.MIX
    p = p.merge(pd.read_csv(d / "tree_tops.csv")[["tree_id", "x", "y"]], on="tree_id", how="left")
    p["site"] = lg.nearest_site(p.x.mean(), p.y.mean(), sites) if sites is not None and len(p) else d.name
    p["series"] = d.name
    p["top"] = p.tree_id.astype(str)
    p["tree_id"] = d.name + ":" + p.top
    return p


def tree_table(P: pd.DataFrame) -> pd.DataFrame:
    P = P.assign(phys=fd.physical_ids(P))
    cols = [c for c in MODELS if c in P]
    t = P.groupby("phys").agg(h=("height_m", "mean"), site=("site", "first"), x=("x", "mean"), y=("y", "mean"),
                              **{c: (c, "mean") for c in cols}).reset_index()
    return t


def desc(t, cols):
    o = {"n": int(len(t)), "constant": round(lg.rm(t.h - t.h.mean()), 2)}
    for c in cols:
        e = t[c] - t.h
        o[c] = dict(rmse=round(lg.rm(e), 2), bias=round(float(e.mean()), 2), r=round(float(np.corrcoef(t[c], t.h)[0, 1]), 2),
                    slope=round(float(np.polyfit(t.h, t[c], 1)[0]), 2))
    return o


def compare(out: Path):
    sites = pd.read_csv(lg.SITES)[["id", "x", "y"]]
    res, pooled = {}, []
    for name, (run, series) in SETS.items():
        Po, Pn = [], []
        for s in series:
            od = out / name / s
            if not (od / "eval_t2r" / "test_pair_predictions.csv").exists():
                continue
            # old pairs: the earlier evaluation of the same series (FT4 / FT not run on every old set -> only what exists)
            Pn.append(pairs(od, sites if name == "lgia" else None))
            Po.append(pairs(ROOT / run / s, sites if name == "lgia" else None))
        Po, Pn = pd.concat(Po, ignore_index=True), pd.concat(Pn, ignore_index=True)
        cols = [c for c in MODELS if c in Po and c in Pn]
        To, Tn = tree_table(Po), tree_table(Pn)
        # trees labelled both times: the same lidar top (series:top) -> same reference height
        ko = Po.groupby("tree_id")[cols].mean()
        kn = Pn.groupby("tree_id")[cols].mean()
        h = Pn.groupby("tree_id").height_m.mean()
        common = ko.index.intersection(kn.index)
        B = pd.DataFrame({"h": h[common]})
        B[["x", "y"]] = Pn.groupby("tree_id")[["x", "y"]].mean().loc[common]
        for c in cols:
            B[c + "_old"], B[c + "_new"] = ko.loc[common, c], kn.loc[common, c]
        B = B.reset_index().rename(columns={"index": "tree_id"})
        B["phys"] = fd.physical_ids(B.assign(series=B.tree_id.str.split(":").str[0]))
        Bt = B.groupby("phys").mean(numeric_only=True).reset_index()
        Bt["set"] = name
        pooled.append(Bt)
        res[name] = dict(old=desc(To, cols), new=desc(Tn, cols), n_common_trees=int(len(Bt)),
                         paired_new_vs_old={c: lg.paired(Bt, c + "_new", c + "_old") for c in cols})
        Tn.to_csv(out / f"{name}_trees_new.csv", index=False)
        Bt.to_csv(out / f"{name}_common.csv", index=False)
    A = pd.concat([p for p in pooled if p["set"].iloc[0] in ("lgia", "uzvaras")], ignore_index=True)
    res["R-Y_lgia_uzvaras_T2R_S_new_vs_old"] = lg.paired(A, "T2R_S_new", "T2R_S_old")
    res["pooled_lgia_uzvaras"] = {c: lg.paired(A, c + "_new", c + "_old") for c in ("T2R", "K2", "FT", "FT4", "FT_S", "FT4_S") if c + "_new" in A}
    json.dump(res, open(out / "relabel_643.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("R-", "pooled"))}, indent=1))
    for name in SETS:
        if name in res:
            print(name, "old", {c: res[name]["old"][c]["rmse"] for c in res[name]["old"] if isinstance(res[name]["old"][c], dict)}, "n", res[name]["old"]["n"])
            print(name, "new", {c: res[name]["new"][c]["rmse"] for c in res[name]["new"] if isinstance(res[name]["new"][c], dict)}, "n", res[name]["new"]["n"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["labels", "labels17", "evaluate", "compare"])
    ap.add_argument("--out", default="runs/relabel_643")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    {"labels": labels, "labels17": labels17, "evaluate": evaluate, "compare": compare}[a.cmd](out)


if __name__ == "__main__":
    main()
