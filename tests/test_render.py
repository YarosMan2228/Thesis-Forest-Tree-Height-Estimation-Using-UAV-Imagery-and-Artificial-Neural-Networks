"""treeheight.data.render: DTM-orthorectified views re-rendered from a true orthophoto + CHM (journal 391)."""
import numpy as np
import pandas as pd
import pytest
import torch

from treeheight.data.render import crown_displacement, patch_grid, read_chm_window, render_view, sample_map


def _scene():
    rng = np.random.default_rng(0)
    tex = rng.uniform(0.2, 0.6, size=(3, 1000, 1000)).astype(np.float32)  # 100 x 100 m at 0.1 m, origin (0, 100)
    tex[:, 498:502, 498:502] = np.array([0.0, 0.0, 1.0], dtype=np.float32)[:, None, None]  # blue mark, top centre (50, 50)
    chm = np.zeros((1, 100, 100), dtype=np.float32)                          # 1 m cells
    chm[0, 48:52, 48:52] = 20.0                                              # a 4 x 4 m block, 20 m tall, x/y in [48, 52]
    return torch.from_numpy(tex), torch.from_numpy(chm)


def test_sample_map_reads_pixel_centres():
    img = torch.arange(12, dtype=torch.float64).reshape(1, 3, 4)            # 4 x 3 cells of 1 m, origin (10, 20)
    xs = torch.tensor([10.5, 13.5]); ys = torch.tensor([19.5, 17.5])
    assert sample_map(img, 10.0, 20.0, 1.0, xs, ys)[0].tolist() == pytest.approx([0.0, 11.0], abs=1e-9)


def test_rendered_views_have_the_ortho_dtm_parallax_and_a_fixed_ground():
    tex, chm = _scene()
    H, gsd = 1000.0, 0.1
    na, nb = (50.0 - 300.0, 50.0), (50.0 + 300.0, 50.0)                       # baseline 600 m along x
    qx, qy = patch_grid(50.0, 50.0, 256, gsd)
    ra, ha = render_view(tex, (0.0, 100.0), 0.1, chm, (0.0, 100.0), 1.0, na, H, qx, qy)
    rb, hb = render_view(tex, (0.0, 100.0), 0.1, chm, (0.0, 100.0), 1.0, nb, H, qx, qy)
    mark_a = (ra[2] > 0.9) & (ra[0] < 0.1)
    mark_b = (rb[2] > 0.9) & (rb[0] < 0.1)
    assert int(mark_a.sum()) > 4 and int(mark_b.sum()) > 4
    assert float(ha[mark_a].min()) == pytest.approx(20.0, abs=1e-3)       # the mark is seen on the roof, 20 m up
    xa, xb = float(qx[mark_a].mean()), float(qx[mark_b].mean())
    assert float(qy[mark_a].mean()) == pytest.approx(50.0, abs=0.05)       # baseline along x: no displacement in y
    dxa, _ = crown_displacement(50.0, 50.0, na, 20.0, H)
    dxb, _ = crown_displacement(50.0, 50.0, nb, 20.0, H)
    assert xa == pytest.approx(50.0 + dxa, abs=0.05) and xb == pytest.approx(50.0 + dxb, abs=0.05)
    shift_px = (xa - xb) / gsd
    assert shift_px == pytest.approx(600.0 * 20.0 / (gsd * (H - 20.0)), rel=0.005)  # d = B h / (gsd (H - h)) = 122.4 px
    # ground far from the block is not displaced: same colour as the orthophoto at that map point
    far = (qx < 42.0) & (qy > 58.0)
    ref = sample_map(tex.to(torch.float64), 0.0, 100.0, 0.1, qx[far], qy[far]).to(torch.float32)
    assert torch.allclose(ra[:, far], ref, atol=1e-4) and torch.allclose(rb[:, far], ref, atol=1e-4)  # float32 rendering
    assert float(ha[far].abs().max()) < 1e-6


def test_read_chm_window_pastes_neighbouring_tiles(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    rows = []
    for i, (left, val) in enumerate([(0.0, 5.0), (10.0, 7.0)]):
        p = tmp_path / f"t{i}.tif"
        with rasterio.open(p, "w", driver="GTiff", height=10, width=10, count=1, dtype="float32", crs="EPSG:32618",
                           transform=from_origin(left, 10.0, 1.0, 1.0), nodata=-9999.0) as ds:
            a = np.full((1, 10, 10), val, dtype=np.float32)
            a[0, 0, 0] = -9999.0
            ds.write(a)
        rows.append({"path": str(p), "left": left, "right": left + 10.0, "bottom": 0.0, "top": 10.0})
    arr, origin, res = read_chm_window(pd.DataFrame(rows), 5.0, 2.0, 15.0, 8.0)
    assert origin == (5.0, 8.0) and res == 1.0 and arr.shape == (1, 6, 10)
    assert (arr[0, :, :5] == 5.0).all() and (arr[0, :, 5:] == 7.0).all()
