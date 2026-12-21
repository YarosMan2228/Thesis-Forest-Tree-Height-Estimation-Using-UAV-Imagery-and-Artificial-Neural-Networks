"""Site selection (thesis 5.4.1).

A NEON site/year is kept when
  1. the camera product (L1 frames or L3 mosaic) *and* the canopy height model
     are available for the same year,
  2. it has at least ``min_crowns`` annotated crowns after quality filtering,
  3. its mean crown height lies within ``height_range`` (5-30 m by default).
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .crowns import filter_crowns, load_crowns_csv
from .neon_api import NeonClient

CROWN_SUMMARY_COLUMNS = ["site", "year", "n_crowns_raw", "n_crowns", "mean_height_m", "median_height_m", "n_tiles"]


def summarize_crowns(csv_paths: Iterable[str | Path], min_score: float = 0.5, min_h: float = 3.0, max_h: float = 60.0) -> pd.DataFrame:
    rows = []
    for p in csv_paths:
        df = load_crowns_csv(p, usecols=["score", "height", "geo_index", "Year", "Site", "shp_path"])
        kept, stats = filter_crowns(df, min_score, min_h, max_h)
        rows.append(
            {
                "site": str(df["site"].iloc[0]) if len(df) else Path(p).stem.split("_")[0],
                "year": int(df["year"].iloc[0]) if len(df) else int(Path(p).stem.split("_")[1]),
                "n_crowns_raw": stats["total"],
                "n_crowns": stats["kept"],
                "mean_height_m": float(kept["height_m"].mean()) if len(kept) else float("nan"),
                "median_height_m": float(kept["height_m"].median()) if len(kept) else float("nan"),
                "n_tiles": int(kept["geo_index"].nunique()) if len(kept) else 0,
                "csv": str(p),
            }
        )
    return pd.DataFrame(rows)


def summarize_crowns_remote(
    site: str,
    year: int,
    min_score: float = 0.5,
    min_h: float = 3.0,
    max_h: float = 60.0,
    chunksize: int = 500_000,
    log=None,
    retries: int = 5,
    local_path: str | Path | None = None,
) -> dict:
    """Stream one ``<SITE>_<YEAR>.csv`` (from Zenodo, or from ``local_path`` if given) and compute the site
    statistics chunk by chunk without loading the whole file.

    The 37 files total ~20 GB; only score, height and geo_index are parsed.  The median height is taken from a
    0.1 m histogram of the kept heights.  Transient Zenodo errors (5xx, dropped connections) are retried.
    """
    import contextlib
    import time

    import requests

    from .crowns import crowns_csv_url

    url = crowns_csv_url(site, year)
    source = str(local_path) if local_path else url
    last_err: Exception | None = None
    for attempt in range(retries if not local_path else 1):
        bins = np.zeros(1001, dtype=np.int64)  # 0..100 m in 0.1 m steps
        n_raw = n_kept = n_low_score = n_height = 0
        sum_h = 0.0
        tiles: set[str] = set()
        try:
            if local_path:
                ctx = contextlib.nullcontext(None)
            else:
                ctx = requests.get(url, stream=True, timeout=300)
            with ctx as r:
                if r is not None:
                    r.raise_for_status()
                    r.raw.decode_content = True
                    stream = r.raw
                else:
                    stream = str(local_path)
                for chunk in pd.read_csv(stream, usecols=["score", "height", "geo_index"], chunksize=chunksize):
                    n_raw += len(chunk)
                    ok_score = chunk["score"] >= min_score
                    ok_h = chunk["height"].between(min_h, max_h)
                    n_low_score += int((~ok_score).sum())
                    n_height += int((ok_score & ~ok_h).sum())
                    kept = chunk[ok_score & ok_h]
                    n_kept += len(kept)
                    sum_h += float(kept["height"].sum())
                    idx = np.clip((kept["height"].to_numpy() * 10).astype(np.int64), 0, 1000)
                    bins += np.bincount(idx, minlength=1001)
                    tiles.update(kept["geo_index"].astype(str).unique())
                    if log:
                        log(f"{site}_{year}: {n_raw:,} rows")
            break
        except (requests.RequestException, OSError, ValueError) as e:
            last_err = e
            wait = 15 * (attempt + 1)
            if log:
                log(f"{site}_{year}: attempt {attempt + 1}/{retries} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    else:
        raise RuntimeError(f"{site}_{year}: giving up after {retries} attempts: {last_err}")
    if n_kept:
        cdf = np.cumsum(bins)
        median = float(np.searchsorted(cdf, n_kept / 2) / 10.0)
    else:
        median = float("nan")
    return {
        "site": site,
        "year": year,
        "n_crowns_raw": n_raw,
        "n_crowns": n_kept,
        "mean_height_m": sum_h / n_kept if n_kept else float("nan"),
        "median_height_m": median,
        "n_tiles": len(tiles),
        "dropped_low_score": n_low_score,
        "dropped_height_range": n_height,
        "csv": source,
    }


def check_products_available(client: NeonClient, site: str, year: int, products: Iterable[str]) -> dict[str, bool]:
    out = {}
    for code in products:
        months = client.available_months(code, site)
        out[code] = any(m.startswith(str(year)) for m in months)
    return out


def select_sites(
    summary: pd.DataFrame,
    client: NeonClient | None = None,
    min_crowns: int = 500,
    height_range: tuple[float, float] = (5.0, 30.0),
    products: tuple[str, ...] = ("DP1.30010.001", "DP3.30015.001"),
) -> pd.DataFrame:
    df = summary.copy()
    df["ok_crowns"] = df["n_crowns"] >= min_crowns
    df["ok_height"] = df["mean_height_m"].between(height_range[0], height_range[1])
    if client is not None:
        avail = [check_products_available(client, r.site, int(r.year), products) for r in df.itertuples()]
        for code in products:
            df[f"has_{code}"] = [a[code] for a in avail]
        df["ok_products"] = df[[f"has_{c}" for c in products]].all(axis=1)
    else:
        df["ok_products"] = True
    df["selected"] = df["ok_crowns"] & df["ok_height"] & df["ok_products"]
    return df.sort_values(["selected", "n_crowns"], ascending=[False, False]).reset_index(drop=True)
