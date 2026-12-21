import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from treeheight.data.neon_api import local_raster_info_py, parse_geotiff_header  # noqa: E402


def _write(path, tiled: bool, bigtiff: bool):
    arr = np.random.default_rng(0).integers(0, 255, (3, 300, 200), dtype=np.uint8)
    opts = {"tiled": True, "blockxsize": 128, "blockysize": 128} if tiled else {}
    if bigtiff:
        opts["BIGTIFF"] = "YES"
    with rasterio.open(path, "w", driver="GTiff", height=300, width=200, count=3, dtype="uint8", crs="EPSG:32618", transform=from_origin(732000.0, 4717000.0, 0.1, 0.1), compress="jpeg" if tiled else None, **opts) as ds:
        ds.write(arr)


@pytest.mark.parametrize("tiled,bigtiff", [(False, False), (True, False), (True, True)])
def test_header_parser_matches_rasterio(tmp_path, tiled, bigtiff):
    p = tmp_path / f"f_{int(tiled)}{int(bigtiff)}.tif"
    _write(p, tiled, bigtiff)
    info = local_raster_info_py(p)
    with rasterio.open(p) as ds:
        b = ds.bounds
        assert info["width"] == 200 and info["height"] == 300 and info["epsg"] == 32618
        assert abs(info["gsd"] - 0.1) < 1e-9
        for k in ("left", "right", "top", "bottom"):
            assert abs(info[k] - getattr(b, k)) < 1e-6


def test_parser_fetch_is_sparse(tmp_path):
    """Only a few small ranges are read - the point of the parser for remote files."""
    p = tmp_path / "f.tif"
    _write(p, True, False)
    calls = []
    with open(p, "rb") as f:

        def fetch(start, length):
            calls.append((start, length))
            f.seek(start)
            return f.read(length)

        parse_geotiff_header(fetch)
    assert len(calls) <= 12 and sum(l for _, l in calls) < 8192
