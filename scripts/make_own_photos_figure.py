"""Fig. 5.5 of the thesis: own UAV photographs (DJI Neo 2, October 2026).

  (a) Ķīpsala, 17.10, nadir, 50 m          (b) Mežaparks, 18.10, nadir, 50 m
  (c) Uzvaras park, 19.10, nadir, 50 m, with the lidar tree tops of 2013 projected into the frame
  (d) Uzvaras park, 19.10, side photograph at 26 m: detected skyline, the columns used for the height of the tree
      and the height measured with the drone

The picture of thesis v12-v23 had no script and was drawn before the correction of the camera heading (journal 643):
the tree tops of panel (c) were projected with GimbalYawDegree (11.8 degrees off for this frame) and panel (d) showed three
heights of the old assignment of columns to trees; panel (a) was captioned Kronvalda park although the frame was taken
over Ķīpsala (journals 707, 708).  Here panel (c) uses the projection of scripts/drone/own_flight.py (FlightYawDegree)
and is checked against the corrected labels of the series; panel (d) repeats the skyline detection of
runs/relabel_643/drone_heights/own_heights_flight.py and takes the columns and the height from its tables.

    .venv/Scripts/python scripts/make_own_photos_figure.py        -> docs/figures/fig_own_photos.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "drone"))
import own_flight as of  # noqa: E402

RAW = ROOT / "data/drone_lv/raw"
OUT = ROOT / "docs/figures/fig_own_photos.png"
PANELS = {  # folder of the flight, frame number, label
    "a": ("2026-10-17_neo2_kipsala", "0305", "Ķīpsala, 17.10, H = 50 m"),
    "b": ("2026-10-18_neo2_mezaparks", "0278", "Mežaparks, 18.10, H = 50 m"),
    "c": ("2026-10-19_neo2_uzvaras", "0446", "Uzvaras park, 19.10, H = 50 m"),
    "d": ("2026-10-19_neo2_uzvaras", "0451", "Uzvaras park, 19.10, H = 26 m"),
}
SERIES = ROOT / "runs/relabel_643/uzvaras/s34_50m"          # corrected labels of the series with frame 0446
HEIGHTS = ROOT / "runs/relabel_643/drone_heights"           # drone-measured heights on the corrected heading
W, H = 4000, 3000
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13})
STROKE = [pe.withStroke(linewidth=2.2, foreground="black")]


def frame_path(folder: str, number: str) -> Path:
    hits = sorted((RAW / folder).glob(f"*_{number}_D.JPG"))
    assert len(hits) == 1, (folder, number, hits)
    return hits[0]


def photo(path: Path, stretch: bool = False) -> np.ndarray:
    im = Image.open(path)
    im.draft("RGB", (W // 2, H // 2))
    im = im.convert("RGB").resize((1200, 900), Image.LANCZOS)
    if stretch:                                  # frame taken at dusk (ISO 1600): contrast stretched for print
        im = ImageOps.autocontrast(im, cutoff=(0.5, 0.5))
    return np.asarray(im)


def tree_tops(frames: pd.DataFrame, number: str) -> pd.DataFrame:
    """Lidar tops of the series projected into the frame as the dataset builder does (own_flight.make_labels)."""
    f = frames[frames.frame.str.contains(f"_{number}_")].iloc[0]
    zopen = json.loads((ROOT / "runs/relabel_643/labels_report.json").read_text(encoding="utf-8"))[f"uzvaras/{SERIES.name}"]["z_open"]
    rows = []
    for t in pd.read_csv(SERIES / "tree_tops.csv").itertuples():
        hc = f.H - (t.z_ground - zopen)
        if hc - t.h_ref < 3:
            continue
        u, v = of.project(f, t.x, t.y, t.h_ref, hc)
        rows.append(dict(tree_id=t.tree_id, u=u, v=v, h=t.h_ref))
    p = pd.DataFrame(rows)
    lab = pd.read_csv(SERIES / "labels.csv")
    lab = lab[lab.frame == f.frame].merge(p, on="tree_id")
    assert len(lab) > 0 and (lab.x - lab.u).abs().max() < 1 and (lab.y - lab.v).abs().max() < 1, "projection differs from the labels"
    print(f"panel (c): frame {f.frame}, heading {f.yaw:.1f} deg (gimbal yaw {f.gimbal_yaw:.1f}); {len(lab)} labels of the series checked")
    return p[(p.u > 70) & (p.u < W - 230) & (p.v > 110) & (p.v < H - 200)]


def skyline(path: Path):
    """First row below the sky in every column - the rule of own_heights_flight.py."""
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), 1)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    sky = ((hsv[..., 0] >= 90) & (hsv[..., 0] <= 130) & (hsv[..., 2] > 150)) | (hsv[..., 2] > 235)
    sky = cv2.morphologyEx(sky.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    first = np.argmax(sky == 0, axis=0)
    return first


def measured(number: str):
    """Trees measured from this photograph (final table) with the three columns nearest to each top."""
    final = pd.read_csv(HEIGHTS / "heights_flight.csv")
    final = final[(final.site == "uzvaras") & (final.frame == int(number))]
    cols = pd.read_csv(HEIGHTS / "flight/cols_uzvaras_t5.csv")
    cols = cols[(cols.frame == int(number)) & (cols.lat < 1.5)]
    out = []
    for t in final.itertuples():
        c = cols[(cols.series == t.series) & (cols.tree_id == t.tid)].sort_values("lat").head(3)
        assert len(c) and abs(c.h_d.median() - t.h_d) < 1e-6, (t.tid, c.h_d.median(), t.h_d)
        out.append((t.tid, float(t.h_d), c.u.tolist()))
    return out


def main():
    fig = plt.figure(figsize=(11.49, 8.63), dpi=200)            # the proportions of the picture in the thesis
    gs = fig.add_gridspec(2, 2, left=0, right=1, top=1, bottom=0, wspace=0.014, hspace=0.016)
    ax = {k: fig.add_subplot(gs[i // 2, i % 2]) for i, k in enumerate("abcd")}
    for k, (folder, number, label) in PANELS.items():
        path = frame_path(folder, number)
        ax[k].imshow(photo(path, stretch=(k == "a")), extent=(0, W, H, 0), aspect="auto")
        ax[k].set_xlim(0, W), ax[k].set_ylim(H, 0), ax[k].axis("off")
        ax[k].text(0.012, 0.976, f"({k})", transform=ax[k].transAxes, va="top", ha="left", fontsize=15,
                   bbox=dict(fc="white", ec="none", pad=3))
        ax[k].text(0.0, 0.0, f" {label} ", transform=ax[k].transAxes, va="bottom", ha="left", fontsize=14,
                   bbox=dict(fc="white", ec="none", pad=4))

    frames = of.read_frames(RAW / PANELS["c"][0])
    for k in "cd":
        f = frames[frames.frame.str.contains(f"_{PANELS[k][1]}_")].iloc[0]
        assert f"H = {f.H:.0f} m" in PANELS[k][2], (k, f.H)
    tops = tree_tops(frames, PANELS["c"][1])
    for t in tops.itertuples():
        ax["c"].add_patch(plt.Circle((t.u, t.v), 52, fill=False, ec="yellow", lw=1.6, path_effects=STROKE))
        ax["c"].text(t.u + 68, t.v, f"{t.h:.0f}", color="yellow", va="center", ha="left", fontsize=14, path_effects=STROKE)
    print(f"panel (c): {len(tops)} lidar tops drawn")

    path = frame_path(*PANELS["d"][:2])
    first = skyline(path)
    u = np.arange(0, W, 4)
    ax["d"].plot(u, first[u], color="red", lw=1.3)
    trees = measured(PANELS["d"][1])
    assert trees, "no tree is measured from this photograph"
    for j, (tid, h, us) in enumerate(trees):
        ax["d"].plot(us, first[us], "o", ms=5.5, mfc="#30e030", mec="black", mew=0.6)
        x0, y0 = float(np.mean(us)), float(first[us].min())
        ax["d"].annotate(f"{h:.1f} m", xy=(x0, y0 - 12), xytext=(x0 + 190, y0 - 330 - 150 * j), fontsize=15, color="white",
                         path_effects=STROKE, ha="left", va="center", arrowprops=dict(arrowstyle="-", color="white", lw=1.2))
        print(f"panel (d): tree {tid}, {h:.2f} m, columns {us}")
    fig.savefig(OUT, dpi=200)
    print("wrote", OUT.relative_to(ROOT), Image.open(OUT).size)


if __name__ == "__main__":
    main()
