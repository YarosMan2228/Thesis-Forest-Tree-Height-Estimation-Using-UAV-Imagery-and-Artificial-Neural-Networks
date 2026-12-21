"""Rendered pairs over the Norway spruce treeline plots of the Krkonoše Mts. (Czechia), a check of the frozen T2 on trees
close to Latvian ones (journal 479; data: Šrollerů, Potůčková & Treml 2025, Zenodo 15591546, CC BY 4.0).

The dataset has no raw UAV frames, so the pairs are rendered as for T2's own training data (journals 389, 391;
treeheight.data.render): the texture is the plot's UAV orthophoto (2 cm, averaged to the 0.10 m of the model), the
surface is a 1 m canopy height model from the plot's UAV lidar (DSM = highest return, DTM = ground class 2,
treeheight.data.lgia), and two virtual cameras at H = 1000 m with baselines of 300 and 400 m see every tree — the
geometry of the rendered NEON pairs, so that only the forest differs.  The reference is the field height.

A tree is used if it is alive, at least 3 m tall (the protocol's numeric set), not marked as hidden under another
tree in the plot description and has no taller live tree within 3 m (the visibility rule of the OFO check); its box is
the square of the field crown radius (at least 1 m) around the stem.

    .venv/Scripts/python scripts/latvia_like/krkonose_render.py --src data/latvia_like/krkonose/Bile_Labe_Valley \
        --out data/latvia_like/krk_render
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PARTS = {"LOW_upper_forest_limit": "low", "MID_intermediate_part": "mid", "HIGH_upper_tree_limit": "high"}
EPSG = 5514  # S-JTSK / Krovak East North, the CRS of the tree layers
H_CAM = 1000.0
PAIRS = [  # (nadir A offset, nadir B offset) from the tree in metres: baselines 300 m and 400 m, tree off the baseline
    ((-150.0, -120.0), (150.0, -120.0)),
    ((-160.0, 180.0), (240.0, 180.0)),
]
MIN_H = 3.0
VISIBLE_RADIUS_M = 3.0
TEX_GSD = 0.10


def visible(xy: np.ndarray, h: np.ndarray, radius: float = VISIBLE_RADIUS_M) -> np.ndarray:
    """True where no other tree within `radius` metres is taller."""
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return ~((d <= radius) & (h[None, :] > h[:, None])).any(axis=1)


def average_down(img: np.ndarray, k: int) -> np.ndarray:
    """(C, H, W) -> (C, H // k, W // k) by block averaging (anti-aliased resampling to a k times coarser grid)."""
    c, hh, ww = img.shape
    hh, ww = hh // k * k, ww // k * k
    return img[:, :hh, :ww].reshape(c, hh // k, k, ww // k, k).mean(axis=(2, 4))


def load_trees(part_dir: Path, tag: str) -> pd.DataFrame:
    import geopandas as gpd

    ref = pd.read_csv(glob.glob(str(part_dir / "*referencedata.csv"))[0], sep=";", decimal=",", encoding="utf-8-sig")
    pts = gpd.read_file(f"zip://{glob.glob(str(part_dir / 'tree_level' / f'BL_{tag}_trees.zip'))[0]}")
    pts = pts.to_crs(EPSG) if pts.crs else pts
    desc_p = glob.glob(str(part_dir / "tree_level" / f"BL_{tag}_tree_description.txt"))
    hidden = set()
    if desc_p:
        desc = pd.read_csv(desc_p[0], sep="\t", dtype=str, encoding="utf-8-sig")
        hidden = set(desc.loc[desc["hidden"].fillna("").str.strip() != "", "ID_tree"].astype(str))
    t = pd.DataFrame({"ID_tree": pts["ID_tree"].astype(str), "x": pts.geometry.x, "y": pts.geometry.y})
    ref["ID_tree"] = ref["ID_tree"].astype(str)
    t = t.merge(ref[["ID_tree", "H_m", "CR_m", "species", "vitality"]], on="ID_tree", how="left").drop_duplicates("ID_tree")
    t["hidden"] = t.ID_tree.isin(hidden)
    t["alive"] = t.vitality.astype(str).str.lower().eq("alive")
    live = t.alive.to_numpy()
    vis = np.ones(len(t), bool)
    vis[live] = visible(t.loc[live, ["x", "y"]].to_numpy(float), t.loc[live, "H_m"].to_numpy(float))
    t["visible"] = vis
    t["status"] = np.where(~t.alive, "not_alive", np.where(t.H_m < MIN_H, "below_3m",
                           np.where(t.hidden, "hidden_in_description", np.where(~t.visible, "under_taller_neighbour", "used"))))
    t["plot"] = tag
    return t


def main(argv=None) -> None:
    import rasterio
    import torch
    from rasterio.transform import from_origin

    from treeheight.config import Config
    from treeheight.data import lgia
    from treeheight.data.build import index_row, make_instance_rendered
    from treeheight.data.instances import save_instance

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/multi_baseline.yaml", help="data and geometry settings of the rendered NEON builds")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    out = ROOT / a.out
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: choose a new folder (nothing is overwritten)")
    (out / "rasters").mkdir(parents=True, exist_ok=True)
    cfg = Config.from_yaml(ROOT / a.config)
    rows, trees_all, stats = [], [], {}
    for part, tag in PARTS.items():
        pdir = ROOT / a.src / part
        trees = load_trees(pdir, tag)
        trees_all.append(trees)
        # texture: the 2 cm orthophoto averaged to 0.10 m, written as a new GeoTIFF
        with rasterio.open(glob.glob(str(pdir / "plot_level" / f"BL_{tag}_orthoimagery.tif"))[0]) as src:
            img = src.read(indexes=[1, 2, 3]).astype(np.float32)
            res0 = abs(src.transform.a)
            k = max(1, int(round(TEX_GSD / res0)))
            small = average_down(img, k)
            tr = from_origin(src.transform.c, src.transform.f, res0 * k, res0 * k)
        tex_path = out / "rasters" / f"{tag}_ortho_010.tif"
        with rasterio.open(tex_path, "w", driver="GTiff", height=small.shape[1], width=small.shape[2], count=3, dtype="uint8",
                           crs=f"EPSG:{EPSG}", transform=tr) as dst:
            dst.write(np.clip(small, 0, 255).astype(np.uint8))
        # surface: 1 m CHM from the UAV lidar of the plot (DSM highest return, DTM ground class 2)
        import laspy

        las = laspy.read(glob.glob(str(pdir / "plot_level" / f"BL_{tag}_ULS.las"))[0])
        r = lgia.rasters_from_points(np.asarray(las.x), np.asarray(las.y), np.asarray(las.z), np.asarray(las.classification), res=1.0)
        chm_path = out / "rasters" / f"{tag}_chm_1m.tif"
        chm = np.asarray(r.chm, np.float32)
        with rasterio.open(chm_path, "w", driver="GTiff", height=chm.shape[0], width=chm.shape[1], count=1, dtype="float32",
                           crs=f"EPSG:{EPSG}", transform=r.transform) as dst:
            dst.write(chm, 1)
        with rasterio.open(chm_path) as ds:
            b = ds.bounds
        chm_index = pd.DataFrame([{"path": str(chm_path), "left": b.left, "right": b.right, "bottom": b.bottom, "top": b.top}])
        used = trees[trees.status == "used"]
        n_ok, reasons = 0, {}
        for t in used.itertuples():
            half = max(float(t.CR_m) if np.isfinite(t.CR_m) else 1.0, 1.0)
            crow = pd.Series({"cx": t.x, "cy": t.y, "height_m": float(t.H_m), "x0": t.x - half, "y0": t.y - half,
                              "x1": t.x + half, "y1": t.y + half, "site": "KRK", "year": 2023, "score": 1.0, "tile": tag,
                              "area_m2": (2 * half) ** 2})
            for j, (oa, ob) in enumerate(PAIRS):
                fa = pd.Series({"nadir_x": t.x + oa[0], "nadir_y": t.y + oa[1], "path": str(tex_path), "epsg": EPSG, "name": f"{tag}_A{j}"})
                fb = pd.Series({"nadir_x": t.x + ob[0], "nadir_y": t.y + ob[1], "path": str(tex_path), "epsg": EPSG, "name": f"{tag}_B{j}"})
                inst, why = make_instance_rendered(fa, fb, crow, tag, cfg.data, cfg.geometry, 0.10, cfg.data.patch_size, H_CAM, H_CAM,
                                                   chm_index, device=a.device)
                if inst is None:
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                inst.extra.update({"field_height_m": float(t.H_m), "species": str(t.species), "crown_radius_m": float(t.CR_m)})
                rel = f"instances/KRK_{tag}/{t.ID_tree}_p{j}.pt"
                save_instance(out / rel, inst)
                rows.append(index_row(rel, "test", tag, crow, H_CAM, float(inst.baseline_m), 0.10, tree_id=f"KRK_{tag}_{t.ID_tree}", pair_rank=j))
                n_ok += 1
        stats[tag] = {"trees": int(len(trees)), "status": trees.status.value_counts().to_dict(), "instances": n_ok, "rejected": reasons,
                      "texture_gsd_m": res0 * k, "orthophoto_gsd_m": res0}
        print(tag, stats[tag], flush=True)
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    pd.concat(trees_all, ignore_index=True).to_csv(out / "trees.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"tool": "scripts/latvia_like/krkonose_render.py", "argv": sys.argv[1:], "stats": stats,
                                                   "H_cam_m": H_CAM, "pairs": PAIRS, "min_height_m": MIN_H, "visible_radius_m": VISIBLE_RADIUS_M,
                                                   "source": "Zenodo 15591546 (CC BY 4.0)"}, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
