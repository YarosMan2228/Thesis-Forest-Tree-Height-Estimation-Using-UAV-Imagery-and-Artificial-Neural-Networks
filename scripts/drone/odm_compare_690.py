"""Journal 690: photogrammetry (OpenDroneMap) against the fine-tuned network on the own flights, rule R-P.

Every series of nadir frames is one ODM project (all frames of the series, original size, GPS of the frames, no control
points).  The tree height is read from the ODM surface in two ways:

    P1  photogrammetry alone      max of (DSM_ODM - DTM_ODM) within RADIUS of the lidar tree top
    P2  + open lidar ground model max of (DSM_ODM - plane - DTM_lidar); the plane ties the ODM heights to the lidar
                                  ground on open cells (lidar CHM < OPEN_M)

To find the trees, the ODM surface is shifted in plan to the lidar surface (one shift per series, largest correlation
within +-SEARCH_M).  The shift moves only the place where a tree is read, not the heights.

    prepare : copy the frames of every series to runs/odm_690/<set>/<series>/images
    run     : ODM in Docker, one series after another (log and time per series)
    measure : register, read P1 and P2 for every tree of the set, picture per series
    decide  : metrics, paired bootstrap against the network (R-P)

    .venv/Scripts/python scripts/drone/odm_compare_690.py <cmd> --set dev|uzvaras|lgia [--series s02_50m]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lgia_drone_test as lg  # noqa: E402
import own_flight as of  # noqa: E402

ROOT = of.ROOT
OUT = ROOT / "runs/odm_690"
IMAGE = "opendronemap/odm:latest"
ODM_ARGS = ["--dsm", "--dtm", "--dem-resolution", "10", "--feature-quality", "high", "--pc-quality", "high",
            "--skip-3dmodel", "--max-concurrency", "8", "--time"]
RADIUS, RADII = 2.0, (1.0, 2.0, 3.0)  # m: reading circle (main) and the sensitivity radii
OPEN_M = 0.5        # lidar CHM below this is open ground (P2)
MIN_OPEN = 400      # open cells needed for the plane of P2; fewer -> one constant
SEARCH_M = 15.0     # plan shift search
HP_M = 15.0         # registration compares the surfaces minus their local mean in a window of this size (removes tilt and doming)
CORR_OK = 0.2       # a series below this correlation of the high-passed surfaces is "not registered"
CROWN_M = 2.0       # descriptive subset: trees where the ODM surface is above this height
# journal 547/8006: focal length of the DJI Neo 2 camera (FC9470) from the own calibration, 1906.25 px on 4000 px; frames are
# already corrected for distortion in the camera.  ODM alone keeps the EXIF value (1778 px), 6.7 % too short.
CAMERA = {"projection_type": "brown", "width": 4000, "height": 3000, "focal_x": of.F_PX / 4000, "focal_y": of.F_PX / 4000,
          "c_x": 0.0, "c_y": 0.0, "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "k3": 0.0}
CAMERA_KEY = "dji fc9470 4000 3000 brown 0.4444"
FIXED_CAMERA = True  # chosen on the development series (journal 691): model tilt 3.1 -> 0.9 deg, P1 5.28 -> 4.29 m on 46 visible crowns
SETS = {
    "dev": dict(base="runs/own_flight_2026-10-18_mezaparks", tops="runs/own_flight_2026-10-18_mezaparks", series=["s47_50m"]),
    "uzvaras": dict(base="runs/final_drone_test_2026-10-19", tops="runs/relabel_643/uzvaras", trees="runs/ft_seeds_687/uzvaras_trees.csv",
                    net="FT_s0", series=["s02_50m", "s03_50m", "s14_50m", "s26_50m", "s34_50m"]),
    "lgia": dict(base="runs/lgia_drone_test_2026-11-07", tops="runs/relabel_643/lgia", trees="runs/ft_seeds_687/lgia_trees.csv",
                 net="FT4_s0", series=["s12_50m", "s22_51m", "s35_51m", "s52_48m"]),
}


def series_of(name: str, only: str | None):
    return [s for s in SETS[name]["series"] if only in (None, s)]


# ----------------------------------------------------------------------------- ODM
def prepare(name: str, only=None):
    for s in series_of(name, only):
        src, dst = ROOT / SETS[name]["base"] / s / "frames", OUT / name / s / "images"
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg") and not (dst / f.name).exists():
                shutil.copy2(f, dst / f.name)
        print(name, s, len(list(dst.iterdir())), "frames", flush=True)


def run(name: str, only=None, fixed_camera: bool = False):
    digest = subprocess.run(["docker", "image", "inspect", IMAGE, "--format", "{{index .RepoDigests 0}}"], capture_output=True, text=True).stdout.strip()
    for s in series_of(name, only):
        d = OUT / name / s
        if (d / "odm_dem" / "dsm.tif").exists():
            print(name, s, "already done", flush=True)
            continue
        args = list(ODM_ARGS)
        if fixed_camera:
            json.dump({CAMERA_KEY: CAMERA}, open(d / "camera_fixed.json", "w"), indent=1)
            args += ["--cameras", "/datasets/code/camera_fixed.json", "--use-fixed-camera-params"]
        cmd = ["docker", "run", "--rm", "-v", f"{d}:/datasets/code", IMAGE, "--project-path", "/datasets", *args]
        t0 = time.time()
        with open(d / "odm.log", "w", encoding="utf-8", errors="replace") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        info = dict(series=s, n_frames=len(list((d / "images").iterdir())), seconds=round(time.time() - t0, 1), returncode=rc,
                    dsm=(d / "odm_dem" / "dsm.tif").exists(), image=digest, args=args)
        json.dump(info, open(d / "odm_run.json", "w"), indent=1)
        print(json.dumps(info), flush=True)


# ----------------------------------------------------------------------------- rasters
def lidar_grid(name: str, s: str) -> dict:
    """The grid of <series>/lidar.npz, rebuilt as in own_flight.prepare (centre and half size from the frame positions)."""
    d = ROOT / SETS[name]["base"] / s
    fs = of.read_frames(d / "frames")
    cx, cy = float(fs.x.mean()), float(fs.y.mean())
    half = float(max(fs.x.max() - fs.x.min(), fs.y.max() - fs.y.min()) / 2 + 1.2 * fs.H.max() + 20)
    z = np.load(d / "lidar.npz")
    n = int(2 * half / of.RES)
    assert z["dtm"].shape == (n, n), (z["dtm"].shape, n)
    return dict(dtm=z["dtm"].astype(np.float64), chm=z["chm"].astype(np.float64), x0=cx - half, y1=cy + half, res=of.RES, n=n)


def to_grid(tif: Path, G: dict) -> np.ndarray:
    """A raster of ODM (UTM) resampled to the lidar grid (LKS-92, EPSG:3059), NaN where ODM has no data."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    out = np.full((G["n"], G["n"]), np.nan, np.float32)
    with rasterio.open(tif) as src:
        a = src.read(1).astype(np.float32)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        reproject(a, out, src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan, dst_transform=from_origin(G["x0"], G["y1"], G["res"], G["res"]),
                  dst_crs="EPSG:3059", dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out.astype(np.float64)


def shifted(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """out[r, c] = a[r - dr, c - dc] (NaN outside): the raster moved dr cells down and dc cells right."""
    out = np.full_like(a, np.nan)
    n, m = a.shape
    out[max(dr, 0):n + min(dr, 0), max(dc, 0):m + min(dc, 0)] = a[max(-dr, 0):n + min(-dr, 0), max(-dc, 0):m + min(-dc, 0)]
    return out


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 1000:
        return -1.0
    x, y = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else -1.0


def highpass(a: np.ndarray, res: float) -> np.ndarray:
    """a minus its local mean in a window of HP_M (NaN-aware): keeps the crowns, removes tilt and doming of the model."""
    from scipy import ndimage as ndi

    k = int(HP_M / res)
    ok = np.isfinite(a)
    mean = ndi.uniform_filter(np.where(ok, a, 0.0), k) / np.maximum(ndi.uniform_filter(ok.astype(float), k), 1e-6)
    return np.where(ok, a - mean, np.nan)


def register(D: np.ndarray, L: np.ndarray, res: float) -> dict:
    """Plan shift of the ODM surface D to the lidar surface L (both high-passed): 1 m steps within +-SEARCH_M, then 0.25 m steps."""
    k = int(round(1 / res))
    D, L = highpass(D, res), highpass(L, res)
    n = (D.shape[0] // k) * k
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        Dc = np.nanmean(D[:n, :n].reshape(n // k, k, n // k, k), axis=(1, 3))
        Lc = np.nanmean(L[:n, :n].reshape(n // k, k, n // k, k), axis=(1, 3))
    m = int(SEARCH_M)
    allc = sorted(((corr(shifted(Dc, dr, dc), Lc), dr, dc) for dr in range(-m, m + 1) for dc in range(-m, m + 1)), reverse=True)
    best, c0 = allc[0], corr(Dc, Lc)
    far = max(c for c, dr, dc in allc if abs(dr - best[1]) > 3 or abs(dc - best[2]) > 3)  # best correlation more than 3 m away from the peak
    fine = max(((corr(shifted(D, best[1] * k + dr, best[2] * k + dc), L), best[1] * k + dr, best[2] * k + dc)
                for dr in range(-2 * k, 2 * k + 1) for dc in range(-2 * k, 2 * k + 1)))
    return dict(corr=round(fine[0], 3), corr_no_shift=round(c0, 3), dr=fine[1], dc=fine[2], east_m=round(fine[2] * res, 2), north_m=round(-fine[1] * res, 2),
                corr_best_elsewhere=round(far, 3), at_search_edge=bool(abs(best[1]) == m or abs(best[2]) == m))


def ground_plane(D: np.ndarray, G: dict):
    """P2: plane (or constant) of DSM_ODM - DTM_lidar on open cells, residuals above 3 MAD dropped (3 rounds)."""
    open_ = np.isfinite(D) & (G["chm"] < OPEN_M)
    rr, cc = np.nonzero(open_)
    if len(rr) == 0:
        return None, dict(n_open=0, kind="none")
    v = (D - G["dtm"])[rr, cc]
    if len(rr) < MIN_OPEN:
        c = float(np.median(v))
        return np.full_like(D, c), dict(n_open=int(len(rr)), kind="constant", offset=round(c, 2))
    A = np.c_[np.ones(len(rr)), cc * G["res"], rr * G["res"]]
    keep = np.ones(len(rr), bool)
    for _ in range(3):
        co, *_ = np.linalg.lstsq(A[keep], v[keep], rcond=None)
        r = v - A @ co
        mad = np.median(np.abs(r[keep] - np.median(r[keep]))) * 1.4826
        keep = np.abs(r) <= 3 * max(mad, 0.05)
    R, C = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    tilt = float(np.degrees(np.arctan(np.hypot(co[1], co[2]))))
    return co[0] + co[1] * C * G["res"] + co[2] * R * G["res"], dict(n_open=int(len(rr)), n_kept=int(keep.sum()), kind="plane", offset=round(float(co[0]), 2),
                                                                      tilt_deg=round(tilt, 2), rms_m=round(float(np.sqrt(np.mean(r[keep] ** 2))), 2))


def read_max(chm: np.ndarray, G: dict, x, y, radius: float) -> np.ndarray:
    k = int(np.ceil(radius / G["res"]))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    disk = np.hypot(yy, xx) * G["res"] <= radius
    out = np.full(len(x), np.nan)
    for i, (cx, cy) in enumerate(zip(((np.asarray(x) - G["x0"]) / G["res"]).astype(int), ((G["y1"] - np.asarray(y)) / G["res"]).astype(int))):
        if k <= cx < G["n"] - k and k <= cy < G["n"] - k:
            w = chm[cy - k:cy + k + 1, cx - k:cx + k + 1][disk]
            if np.isfinite(w).any():
                out[i] = np.nanmax(w)
    return out


# ----------------------------------------------------------------------------- trees
def tree_points(name: str) -> pd.DataFrame:
    """Every tree of the set with its lidar position: phys (= '<series>:<tree_id>'), x, y and, for the test sets, h and the networks."""
    S = SETS[name]
    tops = {s: pd.read_csv(ROOT / S["tops"] / s / "tree_tops.csv").set_index("tree_id") for s in S["series"]}
    if "trees" in S:
        T = pd.read_csv(ROOT / S["trees"])
    else:
        T = pd.concat([pd.read_csv(ROOT / S["base"] / s / "trees_all_models.csv").assign(phys=lambda d, s=s: s + ":" + d.tree_id.astype(str)) for s in S["series"]])
        T = T[["phys", "h", "K2"]]
    se, tid = T.phys.str.split(":").str[0], T.phys.str.split(":").str[1]
    T["x"] = [tops[a].x[b] for a, b in zip(se, tid)]
    T["y"] = [tops[a].y[b] for a, b in zip(se, tid)]
    T["series"] = se.values
    return T.reset_index(drop=True)


def measure(name: str, only=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = tree_points(name)
    for s in series_of(name, only):
        d = OUT / name / s
        if not (d / "odm_dem" / "dsm.tif").exists():
            json.dump(dict(series=s, dsm=False), open(d / "measure.json", "w"), indent=1)
            print(name, s, "NO DSM", flush=True)
            continue
        G = lidar_grid(name, s)
        D0, T0 = to_grid(d / "odm_dem" / "dsm.tif", G), to_grid(d / "odm_dem" / "dtm.tif", G)
        reg = register(D0, G["dtm"] + G["chm"], G["res"])
        D, Tm = shifted(D0, reg["dr"], reg["dc"]), shifted(T0, reg["dr"], reg["dc"])
        p1 = D - Tm
        plane, pinfo = ground_plane(D, G)
        p2 = None if plane is None else D - plane - G["dtm"]
        rows = T[["phys", "x", "y", "series"]].copy()
        for r in RADII:
            rows[f"P1_r{r:g}"] = read_max(p1, G, T.x, T.y, r)
            rows[f"P2_r{r:g}"] = np.nan if p2 is None else read_max(p2, G, T.x, T.y, r)
            rows[f"lidar_r{r:g}"] = read_max(np.where(np.isfinite(D), G["chm"], np.nan), G, T.x, T.y, r)
        rows = rows[rows[[c for c in rows.columns if c.startswith("P")]].notna().any(axis=1)]
        rows.to_csv(d / "odm_trees.csv", index=False)
        cover = float(np.isfinite(D).mean())
        info = dict(series=s, dsm=True, registration=reg, registered=bool(reg["corr"] >= CORR_OK and not reg["at_search_edge"]), p2_ground=pinfo, dsm_cover_of_lidar_grid=round(cover, 3),
                    n_trees_read=int(len(rows)), n_own=int((rows.series == s).sum()))
        json.dump(info, open(d / "measure.json", "w"), indent=1)
        print(json.dumps(info), flush=True)
        own = rows[rows.series == s]
        fig, ax = plt.subplots(1, 3, figsize=(18, 6.4))
        ext = [G["x0"], G["x0"] + G["n"] * G["res"], G["y1"] - G["n"] * G["res"], G["y1"]]
        for a, img, ttl in ((ax[0], np.where(np.isfinite(D), G["chm"], np.nan), "lidar CHM (where ODM has a surface)"), (ax[1], p1, "P1: DSM - DTM of ODM"),
                            (ax[2], p2 if p2 is not None else p1 * np.nan, "P2: DSM of ODM - lidar ground")):
            a.imshow(img, extent=ext, vmin=0, vmax=35, cmap="viridis")
            a.plot(own.x, own.y, "r+", ms=5, mew=0.8)
            a.set_title(f"{name} {s}: {ttl}", fontsize=10)
            ok = np.isfinite(D)
            rr, cc = np.nonzero(ok)
            if len(rr):
                a.set_xlim(G["x0"] + cc.min() * G["res"], G["x0"] + cc.max() * G["res"]); a.set_ylim(G["y1"] - rr.max() * G["res"], G["y1"] - rr.min() * G["res"])
        fig.suptitle(f"shift east {reg['east_m']} m, north {reg['north_m']} m, correlation {reg['corr']} (no shift {reg['corr_no_shift']}, elsewhere {reg['corr_best_elsewhere']})", fontsize=10)
        fig.tight_layout(); fig.savefig(d / "register.png", dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- decision
def stats(pred, h) -> dict:
    e = np.asarray(pred, float) - np.asarray(h, float)
    return dict(n=int(len(e)), rmse=round(lg.rm(e), 3), mae=round(float(np.abs(e).mean()), 3), bias=round(float(e.mean()), 3)) if len(e) else dict(n=0)


def two_sided(t: pd.DataFrame, a: str, b: str, n_boot: int = 10_000, seed: int = 0) -> dict:
    """R-P: RMSE(a) - RMSE(b), paired bootstrap over trees (the resampling of lgia_drone_test.paired), two-sided decision."""
    e_a, e_b = (t[a] - t.h).values, (t[b] - t.h).values
    rng = np.random.default_rng(seed)
    bs = [lg.rm(e_a[i]) - lg.rm(e_b[i]) for i in (rng.integers(0, len(e_a), len(e_a)) for _ in range(n_boot))]
    lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    verdict = f"{a} more accurate" if hi < 0 else f"{b} more accurate" if lo > 0 else "no difference shown"
    return dict(n=int(len(t)), diff=round(lg.rm(e_a) - lg.rm(e_b), 3), ci=[round(lo, 3), round(hi, 3)], verdict=verdict)


def collect(name: str) -> tuple[pd.DataFrame, dict]:
    S, T = SETS[name], tree_points(name)
    per, runs = {}, {}
    for s in S["series"]:
        d = OUT / name / s
        runs[s] = json.load(open(d / "odm_run.json")) | json.load(open(d / "measure.json"))
        if (d / "odm_trees.csv").exists():
            per[s] = pd.read_csv(d / "odm_trees.csv").set_index("phys")
    cols = [f"{p}_r{r:g}" for p in ("P1", "P2") for r in RADII]
    for c in cols:
        vals, src = [], []
        for ph, own in zip(T.phys, T.series):
            order = [own] + [s for s in S["series"] if s != own]
            v, w = np.nan, ""
            for s in order:
                if s in per and ph in per[s].index and np.isfinite(per[s].at[ph, c]):
                    v, w = float(per[s].at[ph, c]), s
                    break
            vals.append(v); src.append(w)
        T[c] = vals
        if c == f"P1_r{RADIUS:g}":
            T["odm_series"] = src
    return T, runs


def decide(name: str):
    S = SETS[name]
    T, runs = collect(name)
    T.to_csv(OUT / name / "trees.csv", index=False)
    nets = [c for c in (S.get("net"), "K2") if c and c in T.columns]
    res = dict(set=name, n_trees=int(len(T)), runs=runs, frames=int(sum(r["n_frames"] for r in runs.values())),
               odm_seconds=round(float(sum(r["seconds"] for r in runs.values())), 1), main={}, sensitivity={})
    bad = [s for s, r in runs.items() if not r.get("registered", False)]
    for p in ("P1", "P2"):
        for r in RADII:
            c = f"{p}_r{r:g}"
            C = T[T[c].notna()]
            block = dict(coverage=round(len(C) / len(T), 3), odm=stats(C[c], C.h), **{n: stats(C[n], C.h) for n in nets})
            if len(C) > 30:
                block |= {f"vs_{n}": two_sided(C, c, n) for n in nets}
                block["classes"] = {f"{lo}-{hi}": dict(odm=stats(g[c], g.h), **{n: stats(g[n], g.h) for n in nets})
                                    for lo, hi in lg.CLASSES if len(g := C[(C.h > lo) & (C.h <= hi)]) > 2}
                Cc = C[C[c] >= CROWN_M]
                block["odm_surface_above_2m"] = dict(n=int(len(Cc)), odm=stats(Cc[c], Cc.h), **{n: stats(Cc[n], Cc.h) for n in nets})
                if bad:
                    Cb = C[~C.odm_series.isin(bad)]
                    block["registered_series_only"] = dict(odm=stats(Cb[c], Cb.h), **{n: stats(Cb[n], Cb.h) for n in nets}) | \
                        ({f"vs_{n}": two_sided(Cb, c, n) for n in nets} if len(Cb) > 30 else {})
            (res["main"] if r == RADIUS else res["sensitivity"])[c] = block
    res["not_registered_series"] = bad
    json.dump(res, open(OUT / name / "odm_compare.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "measure", "decide"])
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--series")
    ap.add_argument("--tag", default="", help="development only: results go to runs/odm_690<tag>")
    ap.add_argument("--fixed-camera", action="store_true", help="development only: the final choice is FIXED_CAMERA")
    a = ap.parse_args(argv)
    global OUT
    OUT = OUT.with_name(OUT.name + a.tag)
    if a.cmd == "decide":
        decide(a.set)
    elif a.cmd == "run":
        run(a.set, a.series, fixed_camera=a.fixed_camera or FIXED_CAMERA)
    else:
        {"prepare": prepare, "measure": measure}[a.cmd](a.set, a.series)


if __name__ == "__main__":
    main()
