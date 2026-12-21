"""Acceptance of the low-altitude rendered set (rule R-A, journals 682, 683, 685) before any training.

    (2) share of the training pairs whose crown top needs a shift above the pre-shift of more than 40 px (>= 15 %);
    (3) on 300 random training pairs the crown apex (highest CHM cell near the crown centre) is located in re-rendered
        views A and B and compared with the formula q = p + h / (H - h) (p - n); only apexes visible from both cameras
        (the ray from the apex to the camera is not blocked by the CHM) are scored: median error <= 1 px, 95th
        percentile <= 3 px (criterion of journals 393/394); the shift ratio is reported descriptively;
    (4) a sheet of 12 pairs evenly spread over the tree height, for the visual check (written down as seen).
Descriptive: the share of 'smeared' pixels - pixels whose texture footprint is compressed below 1/5 of a pixel area,
i.e. one texture pixel is stretched over five or more output pixels (crown sides seen from a low camera) - for the new
set and, with the same code, for 100 pairs of data/neon_multi5_render (rendered for about 1 000 m).

    .venv/Scripts/python scripts/diagnostics/lowalt_accept.py --data data/neon_multi5_lowalt --out runs/lowalt_accept_686
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from treeheight.data.build import VIRTUAL_FLIGHT_DEFAULT, calib_offset_px, virtual_flight  # noqa: E402
from treeheight.data.frames import build_frame_index  # noqa: E402
from treeheight.data.instances import load_instance  # noqa: E402
from treeheight.data.render import patch_grid, read_chm_window, read_texture_window, render_view  # noqa: E402

G = 0.1
FR = ROOT / "data/neon/frames"


def need_px(b, h, H, h0=12.0):
    return b * h / (G * (H - h)) - b * h0 / (G * (H - h0))


def apex_near(cw, co, cres, x, y, half=3.0):
    c0, c1 = int(np.floor((x - half - co[0]) / cres)), int(np.ceil((x + half - co[0]) / cres))
    r0, r1 = int(np.floor((co[1] - y - half) / cres)), int(np.ceil((co[1] - y + half) / cres))
    sub = cw[0, max(r0, 0):r1, max(c0, 0):c1]
    i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return co[0] + (max(c0, 0) + j + 0.5) * cres, co[1] - (max(r0, 0) + i + 0.5) * cres, float(sub[i, j])


def chm_at(cw, co, cres, x, y):
    c = np.clip(((np.asarray(x) - co[0]) / cres).astype(int), 0, cw.shape[-1] - 1)
    r = np.clip(((co[1] - np.asarray(y)) / cres).astype(int), 0, cw.shape[-2] - 1)
    return cw[0, r, c]


def visible(cw, co, cres, px, py, h, n, H, step=0.25):
    """True if the segment from the apex to the camera above n stays above the CHM (first 0.5 m skipped: own crown)."""
    d = np.hypot(n[0] - px, n[1] - py)
    if d < 1e-6:
        return True
    t = np.arange(0.5, d, step) / d
    xs, ys = px + t * (n[0] - px), py + t * (n[1] - py)
    zs = h + t * (H - h)
    return bool(np.all(chm_at(cw, co, cres, xs, ys) < zs - 0.05))


def is_local_top(cw, co, cres, px, py, h, radius=4.0):
    """The apex cell is the highest CHM cell within ``radius`` m (a tree top, not the slope of a taller neighbour)."""
    c, r = int((px - co[0]) / cres), int((co[1] - py) / cres)
    k = int(np.ceil(radius / cres))
    sub = cw[0, max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1]
    return bool(sub.max() <= h + 1e-3)


def locate(seen, qx, qy, n, H, apex_x, apex_y, h, tol_m=0.25):
    """Where the view draws the apex: the centroid of the pixels whose ray hits the map within ``tol_m`` of the apex at
    nearly its height (hit point x_h = q + (n - q) z / H with z = the seen height).  None if no ray reaches it (occluded).
    (Searching for the local maximum of the seen height instead picks up the displaced top of a taller neighbour at low
    altitude, and a 5 cm height window is narrower than one pixel of the bilinear CHM.)"""
    xh = qx + (n[0] - qx) * seen / H
    yh = qy + (n[1] - qy) * seen / H
    dist = np.where(seen >= h - 0.3, np.hypot(xh - apex_x, yh - apex_y), np.inf)
    k = np.unravel_index(int(np.argmin(dist)), dist.shape)
    if not np.isfinite(dist[k]) or dist[k] > tol_m:
        return None
    return float(qx[k]), float(qy[k])                       # the pixel whose ray lands closest to the apex


def smear_share(seen, qx, qy, n, H, thr=0.2):
    """Share of pixels whose texture footprint area (hit point of the ray, x_h = q + (n - q) z / H) is below thr px^2."""
    xh = qx + (n[0] - qx) * seen / H
    yh = qy + (n[1] - qy) * seen / H
    dxx, dxy = np.gradient(xh, axis=1), np.gradient(xh, axis=0)
    dyx, dyy = np.gradient(yh, axis=1), np.gradient(yh, axis=0)
    area = np.abs(dxx * dyy - dxy * dyx) / (G * G)
    return float((area < thr).mean())


def view(tex_path, n, H, cx, cy, cw, co, cres, size=128):
    qx, qy = patch_grid(cx, cy, size, G)
    tex, to, tres = read_texture_window(tex_path, cx - 70, cy - 70, cx + 70, cy + 70)
    _, seen = render_view(torch.from_numpy(tex), to, tres, torch.from_numpy(cw), co, cres, n, H, qx, qy)
    return seen.numpy(), qx.numpy(), qy.numpy()


def frames_of(site):
    return build_frame_index([str(FR / "DP1.30010.001" / site)], lambda n: "g").set_index("name")


def chm_of(site):
    return build_frame_index([str(FR / "DP3.30015.001" / site)], lambda n: "chm")


def check_pairs(root: Path, rows: pd.DataFrame, lowalt: bool, alt_of=None, max_rows=300) -> pd.DataFrame:
    out, cache = [], {}
    for r in rows.head(max_rows).itertuples():
        inst = load_instance(root / r.instance)
        site = str(inst.site)
        if site not in cache:
            cache[site] = (frames_of(site), chm_of(site))
        fr, chm = cache[site]
        cx, cy = (float(v) for v in inst.centroid_utm)
        if lowalt:
            vf = virtual_flight(site, cx, cy, int(r.pair_rank), VIRTUAL_FLIGHT_DEFAULT, float(inst.height_m))
            na, nb, Ha, Hb = vf["nadir_a"], vf["nadir_b"], vf["altitude_m"], vf["altitude_m"]
        else:
            fa, fb = fr.loc[inst.source_a], fr.loc[inst.source_b]
            na, nb = (float(fa.nadir_x), float(fa.nadir_y)), (float(fb.nadir_x), float(fb.nadir_y))
            Ha, Hb = float(inst.extra["altitude_a_m"]), float(inst.extra["altitude_b_m"])
        span = 90.0 if lowalt else 100.0
        cw, co, cres = read_chm_window(chm, cx - span, cy - span, cx + span, cy + span)
        px, py, h = apex_near(cw, co, cres, cx, cy)
        if h < 2.0 or h > 0.9 * min(Ha, Hb) or not is_local_top(cw, co, cres, px, py, h):
            continue
        row = {"site": site, "instance": r.instance, "h_label": float(inst.height_m), "apex_h": h, "H": Ha,
               "B": float(np.hypot(nb[0] - na[0], nb[1] - na[1]))}
        pred, meas = {}, {}
        vis = True
        for tag, n, H in (("a", na, Ha), ("b", nb, Hb)):
            k = h / (H - h)
            pred[tag] = (px + k * (px - n[0]), py + k * (py - n[1]))
            vis &= visible(cw, co, cres, px, py, h, n, H)
            seen, qx, qy = view(fr.loc[inst.source_a].path, n, H, pred[tag][0], pred[tag][1], cw, co, cres)
            meas[tag] = locate(seen, qx, qy, n, H, px, py, h)
            row[f"smear_{tag}"] = smear_share(seen, qx, qy, n, H)
        if meas["a"] is None or meas["b"] is None:  # apex not seen in a view (occluded): smear kept, position not scored
            row.update(visible=False, err_a_px=np.nan, err_b_px=np.nan, shift_pred_px=np.nan, shift_meas_px=np.nan, ratio=np.nan)
            out.append(row)
            continue
        for tag in ("a", "b"):
            row[f"err_{tag}_px"] = float(np.hypot(meas[tag][0] - pred[tag][0], meas[tag][1] - pred[tag][1]) / G)
        sp = np.hypot(pred["b"][0] - pred["a"][0], pred["b"][1] - pred["a"][1]) / G
        sm = np.hypot(meas["b"][0] - meas["a"][0], meas["b"][1] - meas["a"][1]) / G
        row.update(visible=vis, shift_pred_px=float(sp), shift_meas_px=float(sm), ratio=float(sm / sp) if sp > 1 else np.nan)
        out.append(row)
    return pd.DataFrame(out)


def sheet(root: Path, rows: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(6, 4, figsize=(13, 20))
    for k, r in enumerate(rows.itertuples()):
        inst = load_instance(root / r.instance)
        x0, y0, x1, y1 = inst.bbox_px
        for j, (t, im) in enumerate((("A", inst.patch_a), ("B", inst.patch_b))):
            q = ax[k // 2][(k % 2) * 2 + j]
            q.imshow(im.permute(1, 2, 0).numpy())
            q.axis("off")
            q.set_title(f"{t} {inst.site} h={r.height_m:.1f} H={r.altitude_m:.0f} B={r.baseline_m:.1f} need={r.need:+.0f}px", fontsize=8)
            if j == 0:
                q.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=1))
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/neon_multi5_lowalt")
    ap.add_argument("--old", default="data/neon_multi5_render")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--n-old", type=int, default=100)
    ap.add_argument("--split", default="train", help="split scored for (2)-(4); train by the rule, other values only for code checks")
    a = ap.parse_args(argv)
    out, root = ROOT / a.out, ROOT / a.data
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(root / "index.csv")
    idx["need"] = need_px(idx.baseline_m, idx.height_m, idx.altitude_m)
    tr = idx[idx.split == a.split]
    res = {"n_pairs": int(len(idx)), "split_counts": idx.split.value_counts().to_dict(),
           "by_site_train": tr.groupby("site").size().to_dict(),
           "need_px_train_percentiles": dict(zip(["p1", "p5", "p25", "p50", "p75", "p95", "p99"],
                                                 np.round(np.percentile(tr.need, [1, 5, 25, 50, 75, 95, 99]), 1).tolist())),
           "share_need_gt40_train": round(float((tr.need > 40).mean()), 4),
           "share_need_gt60_train": round(float((tr.need > 60).mean()), 4)}
    res["R-A2_met"] = bool(res["share_need_gt40_train"] >= 0.15)
    rng = np.random.default_rng(0)
    sample = tr.iloc[rng.permutation(len(tr))]
    d = check_pairs(root, sample, lowalt=True, max_rows=a.n)
    d.to_csv(out / "apex_lowalt.csv", index=False)
    v = d[d.visible]
    errs = np.concatenate([v.err_a_px.to_numpy(), v.err_b_px.to_numpy()])
    res["apex"] = {"n_checked": int(len(d)), "n_visible": int(len(v)), "share_occluded": round(1 - len(v) / max(len(d), 1), 3),
                   "err_median_px": round(float(np.median(errs)), 3), "err_p95_px": round(float(np.percentile(errs, 95)), 3),
                   "shift_ratio_median": round(float(v.ratio.median()), 4)}
    res["R-A3_met"] = bool(res["apex"]["err_median_px"] <= 1.0 and res["apex"]["err_p95_px"] <= 3.0)
    old = pd.read_csv(ROOT / a.old / "index.csv")
    old = old[old.split == "train"].iloc[rng.permutation((old.split == "train").sum())]
    od = check_pairs(ROOT / a.old, old, lowalt=False, max_rows=a.n_old)
    od.to_csv(out / "apex_old1000.csv", index=False)
    res["smear_share"] = {"lowalt_mean": round(float(d[["smear_a", "smear_b"]].mean().mean()), 3),
                          "lowalt_p90": round(float(np.percentile(d[["smear_a", "smear_b"]].to_numpy(), 90)), 3),
                          "lowalt_share_views_over_25pct": round(float((d[["smear_a", "smear_b"]].to_numpy() > 0.25).mean()), 3),
                          "old1000_mean": round(float(od[["smear_a", "smear_b"]].mean().mean()), 3),
                          "old1000_p90": round(float(np.percentile(od[["smear_a", "smear_b"]].to_numpy(), 90)), 3),
                          "old1000_share_views_over_25pct": round(float((od[["smear_a", "smear_b"]].to_numpy() > 0.25).mean()), 3)}
    picks = tr.sort_values("height_m").iloc[np.linspace(0, len(tr) - 1, 12).astype(int)]
    sheet(root, picks, out / "sheet_12.png")
    res["sheet"] = str((out / "sheet_12.png").relative_to(ROOT))
    (out / "accept.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
