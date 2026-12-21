"""Minimal client for the NEON Data API (https://data.neonscience.org/data-api/).

The ``/data`` endpoints (file listings + download URLs) require a free API
token since 2026 (``X-API-Token`` header) - create one in your NEON user
account and export it as ``NEON_API_TOKEN``.  The ``/products`` and ``/sites``
endpoints work without a token.

Products used by this project
    DP1.30010.001  L1 orthorectified camera frames (individual exposures, 10 cm)  -> patch pairs
    DP3.30010.001  L3 camera mosaic, 1 km tiles                                    -> DeepForest / crown CSV geometry
    DP3.30015.001  L3 canopy height model, 1 m                                     -> optional dense reference
"""
from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

import requests
from tqdm import tqdm

API_ROOT = "https://data.neonscience.org/api/v0"
GEO_INDEX_RE = re.compile(r"(\d{6,7}_\d{7})")


class NeonAccessError(RuntimeError):
    pass


TOKEN_FILES = (Path.home() / ".neon_token", Path("data/neon/.token"))


def resolve_token(token: str | None = None) -> str | None:
    """Token from the argument, else ``NEON_API_TOKEN``, else the first existing file in ``TOKEN_FILES``."""
    if token is not None:
        return token or None
    env = os.environ.get("NEON_API_TOKEN")
    if env:
        return env
    for p in TOKEN_FILES:
        try:
            if p.exists():
                value = p.read_text(encoding="utf-8").strip()
                if value:
                    return value
        except OSError:
            continue
    return None


class NeonClient:
    def __init__(self, token: str | None = None, timeout: float = 60.0):
        self.token = resolve_token(token)
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "treeheight/0.1 (+https://github.com/)"
        if self.token:
            self.session.headers["X-API-Token"] = self.token

    # ------------------------------------------------------------- endpoints
    def _get(self, url: str) -> dict:
        r = self.session.get(url, timeout=self.timeout)
        if r.status_code == 403:
            raise NeonAccessError(
                f"403 from {url}. The NEON /data endpoints need an API token: create one at "
                "https://data.neonscience.org (My Account -> API tokens) and set NEON_API_TOKEN."
            )
        r.raise_for_status()
        payload = r.json()
        if payload.get("data") is None:
            raise NeonAccessError(f"empty response from {url}: {payload.get('error')}")
        return payload["data"]

    def product(self, code: str) -> dict:
        return self._get(f"{API_ROOT}/products/{code}")

    def available_months(self, code: str, site: str) -> list[str]:
        for s in self.product(code)["siteCodes"]:
            if s["siteCode"] == site:
                return list(s["availableMonths"])
        return []

    def list_files(self, code: str, site: str, month: str, package: str = "basic", release: str | None = None) -> list[dict]:
        url = f"{API_ROOT}/data/{code}/{site}/{month}?package={package}"
        if release:
            url += f"&release={release}"
        data = self._get(url)
        return [
            {"name": f["name"], "size": int(f.get("size", 0) or 0), "url": f["url"], "md5": f.get("md5")}
            for f in data.get("files", [])
        ]

    # -------------------------------------------------------------- download
    def download(self, url: str, dest: str | Path, expected_size: int | None = None, chunk: int = 1 << 20) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
            return dest
        tmp = dest.with_suffix(dest.suffix + ".part")
        resume_from = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
        with self.session.get(url, stream=True, timeout=self.timeout, headers=headers) as r:
            if r.status_code == 403:
                raise NeonAccessError(f"403 downloading {url} (token missing/expired?)")
            if resume_from and r.status_code != 206:
                resume_from = 0  # server ignored the range request: start over
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0) or 0) + resume_from
            mode = "ab" if resume_from else "wb"
            with open(tmp, mode) as f, tqdm(
                total=total or None, initial=resume_from, unit="B", unit_scale=True, desc=dest.name, leave=False
            ) as bar:
                for part in r.iter_content(chunk_size=chunk):
                    f.write(part)
                    bar.update(len(part))
        tmp.replace(dest)
        return dest

    def download_product(
        self,
        code: str,
        site: str,
        month: str,
        dest_dir: str | Path,
        pattern: str = "*.tif",
        geo_indices: set[str] | None = None,
        max_files: int = 0,
    ) -> list[Path]:
        """Download files of ``code/site/month`` matching ``pattern`` (and, if given, the tile geo-indices)."""
        files = self.list_files(code, site, month)
        selected = []
        for f in files:
            if not fnmatch.fnmatch(f["name"], pattern):
                continue
            if geo_indices is not None:
                m = GEO_INDEX_RE.search(f["name"])
                if not m or m.group(1) not in geo_indices:
                    continue
            selected.append(f)
        if max_files:
            selected = selected[:max_files]
        out = []
        dest_dir = Path(dest_dir) / code / site / month
        for f in tqdm(selected, desc=f"{code} {site} {month}", unit="file"):
            out.append(self.download(f["url"], dest_dir / f["name"], expected_size=f["size"] or None))
        return out


    # ------------------------------------------------------- remote footprints
    def build_remote_frame_index(
        self,
        code: str,
        site: str,
        month: str,
        cache_csv: str | Path,
        pattern: str = "*.tif",
        workers: int = 12,
        log=print,
    ):
        """Read only the GeoTIFF headers of every frame through GDAL /vsicurl/ (a few KB per file) and cache
        name, footprint, size, CRS in ``cache_csv`` - lets us pick the frames covering the wanted tiles
        without downloading the whole 200+ GB L1 product."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        import pandas as pd

        cache_csv = Path(cache_csv)
        files = [f for f in self.list_files(code, site, month) if fnmatch.fnmatch(f["name"], pattern)]
        rows: list[dict] = []
        if cache_csv.exists():
            rows = pd.read_csv(cache_csv).to_dict("records")
        done = {r["name"] for r in rows}
        todo = [f for f in files if f["name"] not in done]
        log(f"{code} {site} {month}: {len(files)} frames, {len(done)} cached, {len(todo)} to read")
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        failed = 0
        from concurrent.futures import TimeoutError as FutTimeout

        ex = ThreadPoolExecutor(max_workers=workers)
        futures = {ex.submit(remote_raster_info, f["url"], f["name"]): f for f in todo}
        i = 0
        try:
            for fut in as_completed(futures, timeout=max(300, 5 * len(todo))):
                i += 1
                f = futures[fut]
                try:
                    info = fut.result()
                    info["size"] = f["size"]
                    rows.append(info)
                except Exception as e:  # record the failure so that it is not retried forever
                    failed += 1
                    rows.append({"name": f["name"], "left": float("nan"), "bottom": float("nan"), "right": float("nan"), "top": float("nan"), "width": 0, "height": 0, "gsd": float("nan"), "epsg": 0, "size": f["size"]})
                    log(f"  failed {f['name']}: {str(e)[:120]}")
                if i % 100 == 0 or i == len(todo):
                    pd.DataFrame(rows).to_csv(cache_csv, index=False)
                    log(f"  {i}/{len(todo)} headers read ({failed} failed)")
        except FutTimeout:
            log(f"  header reads timed out after {i}/{len(todo)}; the rest will be read on the next run")
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        df = pd.DataFrame(rows)
        df.to_csv(cache_csv, index=False)
        return df


GEOTIFF_TAGS_NEEDED = (256, 257, 33550, 33922, 34735)


def parse_geotiff_header(fetch) -> dict:
    """Width, height, pixel size, bounds and EPSG of a (Big)TIFF with GeoTIFF tags.

    ``fetch(start, length) -> bytes`` reads a byte range (a local file or an HTTP range request), so only a
    few KB are transferred: the file header, the first IFD and the values of the five needed tags.  Pure Python,
    with real timeouts on the HTTP side - the GDAL /vsicurl/ path can hang a thread forever on a stalled connection.
    """
    import struct

    head = fetch(0, 16)
    bo = {b"II": "<", b"MM": ">"}[head[:2]]
    magic = struct.unpack(bo + "H", head[2:4])[0]
    if magic == 42:
        ifd_off = struct.unpack(bo + "I", head[4:8])[0]
        n_entries = struct.unpack(bo + "H", fetch(ifd_off, 2))[0]
        entry_size, entries_off, count_fmt, off_fmt = 12, ifd_off + 2, "I", "I"
    elif magic == 43:  # BigTIFF
        ifd_off = struct.unpack(bo + "Q", head[8:16])[0]
        n_entries = struct.unpack(bo + "Q", fetch(ifd_off, 8))[0]
        entry_size, entries_off, count_fmt, off_fmt = 20, ifd_off + 8, "Q", "Q"
    else:
        raise ValueError("not a TIFF")
    entries = fetch(entries_off, n_entries * entry_size)
    type_size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8, 17: 8, 18: 8}
    type_fmt = {3: "H", 4: "I", 8: "h", 9: "i", 11: "f", 12: "d", 16: "Q", 17: "q"}
    tags: dict[int, tuple] = {}
    for k in range(n_entries):
        e = entries[k * entry_size : (k + 1) * entry_size]
        tag, typ = struct.unpack(bo + "HH", e[:4])
        if tag not in GEOTIFF_TAGS_NEEDED:
            continue
        count = struct.unpack(bo + count_fmt, e[4 : 4 + struct.calcsize(count_fmt)])[0]
        value_field = e[4 + struct.calcsize(count_fmt) :]
        nbytes = type_size.get(typ, 1) * count
        if nbytes <= len(value_field):
            raw = value_field[:nbytes]
        else:
            off = struct.unpack(bo + off_fmt, value_field[: struct.calcsize(off_fmt)])[0]
            raw = fetch(off, nbytes)
        if typ in type_fmt:
            tags[tag] = struct.unpack(bo + type_fmt[typ] * count, raw)
        elif typ == 2:
            tags[tag] = (raw.split(b"\0")[0].decode("latin-1"),)
    width, height = tags[256][0], tags[257][0]
    sx, sy = tags[33550][0], tags[33550][1]  # ModelPixelScaleTag
    tp = tags[33922]  # ModelTiepointTag: I J K X Y Z
    left, top = tp[3] - tp[0] * sx, tp[4] + tp[1] * sy
    epsg = 0
    if 34735 in tags:  # GeoKeyDirectory: header (4 shorts) then keys of 4 shorts: id, location, count, value
        keys = tags[34735]
        for i in range(4, len(keys) - 3, 4):
            if keys[i] in (3072, 2048) and keys[i + 1] == 0:  # ProjectedCSType / GeographicType
                epsg = int(keys[i + 3])
                if keys[i] == 3072:
                    break
    return {
        "width": int(width),
        "height": int(height),
        "gsd": float(sx),
        "left": float(left),
        "top": float(top),
        "right": float(left + width * sx),
        "bottom": float(top - height * sy),
        "epsg": int(epsg),
    }


def local_raster_info_py(path: str | Path) -> dict:
    """Same header parser on a local file (used by the tests and as a GDAL-free fallback)."""
    with open(path, "rb") as f:

        def fetch(start, length):
            f.seek(start)
            return f.read(length)

        info = parse_geotiff_header(fetch)
    info["name"] = Path(path).name
    return info


def remote_raster_info_http(url: str, name: str | None = None, timeout=(15, 60), session=None) -> dict:
    """Footprint of a remote GeoTIFF via a few bounded HTTP range requests (reliable timeouts, no GDAL)."""
    s = session or requests
    cache: dict[tuple[int, int], bytes] = {}

    def fetch(start: int, length: int) -> bytes:
        # read in 64 KB blocks so that neighbouring tag values share one request
        block = 1 << 16
        b0 = (start // block) * block
        b1 = ((start + length - 1) // block) * block
        out = b""
        for b in range(b0, b1 + 1, block):
            if b not in cache:
                r = s.get(url, headers={"Range": f"bytes={b}-{b + block - 1}"}, timeout=timeout)
                r.raise_for_status()
                cache[b] = r.content
            out += cache[b]
        rel = start - b0
        return out[rel : rel + length]

    info = parse_geotiff_header(fetch)
    info["name"] = name or url.split("/")[-1].split("?")[0]
    return info


def remote_raster_info(url: str, name: str | None = None) -> dict:
    """Footprint / size / CRS of a remote GeoTIFF from its header only (HTTP range requests).

    The GDAL /vsicurl/ path is used only when the HTTP parser cannot interpret the file; on HTTP errors
    (404/416 = missing or empty object) it is *not* tried, because GDAL hangs forever on such objects.
    """
    try:
        return remote_raster_info_http(url, name)
    except requests.HTTPError:
        raise
    except (requests.RequestException, KeyError, ValueError, IndexError):
        pass
    import rasterio

    env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_TIMEOUT": "60",  # without these a stalled connection hangs the thread forever
        "GDAL_HTTP_CONNECTTIMEOUT": "15",
        "CPL_VSIL_CURL_USE_HEAD": "NO",
    }
    with rasterio.Env(**env):
        with rasterio.open("/vsicurl/" + url) as ds:
            b = ds.bounds
            return {
                "name": name or url.split("/")[-1].split("?")[0],
                "left": float(b.left),
                "bottom": float(b.bottom),
                "right": float(b.right),
                "top": float(b.top),
                "width": int(ds.width),
                "height": int(ds.height),
                "gsd": float(abs(ds.res[0])),
                "epsg": int(ds.crs.to_epsg() or 0) if ds.crs else 0,
            }


def download_crowns_csv(site: str, year: int, dest_dir: str | Path) -> Path:
    """Fetch ``<SITE>_<YEAR>.csv`` of the NEON Tree Crowns dataset from Zenodo (no token needed)."""
    from .crowns import crowns_csv_url

    client = NeonClient(token="")  # plain session without the NEON header
    dest = Path(dest_dir) / f"{site}_{year}.csv"
    return client.download(crowns_csv_url(site, year), dest)
