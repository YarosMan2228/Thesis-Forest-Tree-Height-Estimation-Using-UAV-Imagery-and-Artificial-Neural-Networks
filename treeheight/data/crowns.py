"""NEON Tree Crowns dataset (Weinstein et al. 2020, Zenodo 3765872) - CSV handling.

CSV columns per site/year file (e.g. ``WOOD_2019.csv``)::

    ,left,bottom,right,top,score,label,height,area,shp_path,geo_index,Year,Site

``left/bottom/right/top`` are UTM metres, ``height`` is the 99th percentile of
the lidar canopy height model inside the box (metres), ``geo_index`` is the
``<easting>_<northing>`` id of the 1 km RGB tile (``DP3.30010.001``).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ZENODO_RECORD = 3765872
ZENODO_FILE_URL = "https://zenodo.org/api/records/{record}/files/{name}/content"

STANDARD_COLUMNS = ["x0", "y0", "x1", "y1", "score", "height_m", "area_m2", "geo_index", "year", "site", "tile"]


def crowns_csv_url(site: str, year: int) -> str:
    return ZENODO_FILE_URL.format(record=ZENODO_RECORD, name=f"{site}_{year}.csv")


# The 37 site-years of the Zenodo record (version 0.0.1, 2020-04-24); used when the Zenodo API is unreachable.
KNOWN_CROWN_FILES: tuple[tuple[str, int], ...] = (
    ("ABBY", 2019), ("BART", 2019), ("BLAN", 2019), ("BONA", 2019), ("CLBJ", 2019), ("CUPE", 2018), ("DEJU", 2019),
    ("DELA", 2019), ("DSNY", 2019), ("GUAN", 2018), ("HARV", 2019), ("HEAL", 2019), ("HOPB", 2019), ("JERC", 2019),
    ("JORN", 2019), ("KONZ", 2019), ("LAJA", 2018), ("LENO", 2019), ("MLBS", 2018), ("MOAB", 2019), ("NIWO", 2019),
    ("NOGP", 2019), ("OAES", 2019), ("OSBS", 2019), ("REDB", 2019), ("RMNP", 2018), ("SCBI", 2019), ("SERC", 2019),
    ("SJER", 2019), ("SOAP", 2019), ("SRER", 2019), ("TALL", 2019), ("TEAK", 2019), ("WLOU", 2019), ("WOOD", 2019),
    ("WREF", 2019), ("YELL", 2019),
)


def list_crowns_files(retries: int = 4) -> list[dict]:
    """All ``<SITE>_<YEAR>.csv`` files of the Zenodo record: [{site, year, name, size, url}, ...] (no token needed).

    Falls back to :data:`KNOWN_CROWN_FILES` (sizes unknown) when the Zenodo API keeps failing.
    """
    import time

    import requests

    for attempt in range(retries):
        try:
            r = requests.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}", timeout=60)
            r.raise_for_status()
            out = []
            for f in r.json()["files"]:
                name = f["key"]
                if not name.endswith(".csv"):
                    continue
                site, year = name[:-4].split("_")
                out.append({"site": site, "year": int(year), "name": name, "size": int(f["size"]), "url": f["links"]["self"]})
            return sorted(out, key=lambda d: d["name"])
        except (requests.RequestException, ValueError, KeyError):
            time.sleep(10 * (attempt + 1))
    return [
        {"site": s, "year": y, "name": f"{s}_{y}.csv", "size": 0, "url": crowns_csv_url(s, y)} for s, y in KNOWN_CROWN_FILES
    ]


def tile_id_from_shp_path(shp_path: str) -> str:
    """'/orange/.../2019_WOOD_3_483000_5220000_image.shp' -> '2019_WOOD_3_483000_5220000_image'."""
    base = os.path.basename(str(shp_path))
    return base[:-4] if base.endswith(".shp") else base


def load_crowns_csv(path: str | Path, usecols: list[str] | None = None, geo_indices=None, chunksize: int = 1_000_000) -> pd.DataFrame:
    """Read a NEON crown CSV; with ``geo_indices`` only the rows of those 1 km tiles are kept (chunked read,
    so a 1.7 GB site file does not have to fit in memory)."""
    if geo_indices is not None:
        wanted = {str(g) for g in geo_indices}
        parts = [c[c["geo_index"].astype(str).isin(wanted)] for c in pd.read_csv(path, usecols=usecols, chunksize=chunksize)]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    else:
        df = pd.read_csv(path, usecols=usecols)
    df = df.rename(
        columns={"left": "x0", "bottom": "y0", "right": "x1", "top": "y1", "height": "height_m", "area": "area_m2"}
    )
    if "Year" in df.columns:
        df = df.rename(columns={"Year": "year", "Site": "site"})
    if "shp_path" in df.columns:
        df["tile"] = df["shp_path"].map(tile_id_from_shp_path)
    else:
        df["tile"] = df["geo_index"].astype(str)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    df["geo_index"] = df["geo_index"].astype(str)
    return df


def filter_crowns(
    df: pd.DataFrame, min_score: float = 0.5, min_height_m: float = 3.0, max_height_m: float = 60.0
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Quality filters of thesis 5.4.5 (confidence, label range). Returns (df, stats)."""
    n0 = len(df)
    keep_score = df["score"] >= min_score
    keep_h = (df["height_m"] >= min_height_m) & (df["height_m"] <= max_height_m)
    stats = {
        "total": n0,
        "dropped_low_score": int((~keep_score).sum()),
        "dropped_height_range": int((keep_score & ~keep_h).sum()),
    }
    out = df[keep_score & keep_h].copy()
    stats["kept"] = len(out)
    return out, stats


def tile_bounds_from_geo_index(geo_index: str, size_m: float = 1000.0) -> tuple[float, float, float, float]:
    """'483000_5220000' -> (left, bottom, right, top) in UTM metres."""
    e, n = geo_index.split("_")
    left, bottom = float(e), float(n)
    return left, bottom, left + size_m, bottom + size_m


def crown_centroids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cx"] = 0.5 * (out["x0"] + out["x1"])
    out["cy"] = 0.5 * (out["y0"] + out["y1"])
    return out
