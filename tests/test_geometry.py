import numpy as np
import torch

from treeheight.geometry import ScaleCalibration, extract_z1_z0, height_map_from_disparity, region_masks, tree_height


def test_ortho_dtm_roundtrip():
    calib = ScaleCalibration(model="ortho_dtm", altitude_m=1000, gsd_m=0.1, baseline_m=370)
    h = torch.tensor([0.0, 3.0, 12.5, 35.0])
    d = torch.as_tensor(calib.height_to_disparity(h.numpy()))
    back = calib.disparity_to_height(d.view(1, 1, 1, 4))
    assert torch.allclose(back.view(-1), h, atol=1e-4)
    # ground pixels -> exactly zero height, ~3.7 px per metre for NEON geometry
    assert float(calib.disparity_to_height(torch.zeros(1, 1, 2, 2)).max()) == 0.0
    assert abs(calib.metres_per_pixel_disparity - 0.27) < 0.01


def test_perspective_model():
    calib = ScaleCalibration(model="perspective", altitude_m=1000, gsd_m=0.1, baseline_m=370)
    h = np.array([0.0, 10.0, 30.0])
    d = torch.as_tensor(calib.height_to_disparity(h)).view(1, 1, 1, 3)
    back = calib.disparity_to_height(d).view(-1).numpy()
    assert np.allclose(back, h, atol=1e-3)


def test_per_sample_calibration_tensors():
    calib = ScaleCalibration()
    d = torch.full((2, 1, 4, 4), 10.0)
    h = calib.disparity_to_height(d, altitude_m=torch.tensor([1000.0, 500.0]), baseline_m=torch.tensor([370.0, 370.0]), gsd_m=torch.tensor([0.1, 0.1]))
    assert h[0, 0, 0, 0] > h[1, 0, 0, 0]  # lower altitude -> same disparity means a lower point
    assert torch.isclose(h[0, 0, 0, 0], torch.tensor(1.0 * 1000 / 371.0), atol=1e-4)


def test_region_masks_and_z1_z0():
    b, s = 2, 64
    hm = torch.zeros(b, 1, s, s)
    hm[0, 0, 20:40, 20:40] = 15.0  # plateau inside the box
    hm[1, 0, 10:30, 30:50] = 8.0
    hm[1] += 2.0  # constant ground offset must cancel in h = z1 - z0
    bbox = torch.tensor([[20.0, 20.0, 39.0, 39.0], [30.0, 10.0, 49.0, 29.0]])
    top, ring = region_masks(bbox, s, s, ring_px=4)
    assert top[0, 0, 20:40, 20:40].all() and not top[0, 0, 0, 0]
    assert ring[0, 0, 16, 16] and not ring[0, 0, 25, 25] and not ring[0, 0, 0, 0]
    z1, z0 = extract_z1_z0(hm, bbox, ring_px=4)
    assert torch.allclose(z1, torch.tensor([15.0, 10.0]))
    assert torch.allclose(z0, torch.tensor([0.0, 2.0]))
    calib = ScaleCalibration()
    d = torch.as_tensor(calib.height_to_disparity(hm.numpy()))
    h, _, _ = tree_height(d, bbox, calib, ring_px=4)
    assert torch.allclose(h, torch.tensor([15.0, 8.0]), atol=1e-3)


def test_z0_modes_closed_canopy():
    """Neighbouring crowns fill the ring: the ring median is wrong, a low percentile or z0 = 0 is right."""
    s = 64
    hm = torch.full((1, 1, s, s), 18.0)  # everything around is 18 m canopy ...
    hm[0, 0, 20:40, 20:40] = 25.0  # ... the target crown is 25 m ...
    hm[0, 0, 44:48, 20:40] = 0.0  # ... and a small gap shows the ground
    bbox = torch.tensor([[20.0, 20.0, 39.0, 39.0]])
    z1, z0_med = extract_z1_z0(hm, bbox, ring_px=8, z0_mode="ring_median")
    _, z0_low = extract_z1_z0(hm, bbox, ring_px=8, z0_mode="ring_percentile", ring_percentile=5.0)
    _, z0_zero = extract_z1_z0(hm, bbox, ring_px=8, z0_mode="zero")
    assert float(z1) == 25.0 and float(z0_med) == 18.0 and float(z0_low) == 0.0 and float(z0_zero) == 0.0
    calib = ScaleCalibration()
    h, _, _ = tree_height(torch.as_tensor(calib.height_to_disparity(hm.numpy())), bbox, calib, ring_px=8, z0_mode="zero")
    assert abs(float(h) - 25.0) < 1e-3


def test_top_rows_region_and_border_fallback():
    s = 32
    bbox = torch.tensor([[0.0, 0.0, 31.0, 31.0]])  # box covers the whole patch -> ring falls back
    top, ring = region_masks(bbox, s, s, z1_region="top_rows", top_fraction=0.5, ring_px=4)
    assert top[0, 0, :16].all() and not top[0, 0, 17:].any()
    assert ring.sum() > 0


def test_height_gradient_flows():
    calib = ScaleCalibration()
    d = torch.full((1, 1, 32, 32), 20.0, requires_grad=True)
    bbox = torch.tensor([[8.0, 8.0, 23.0, 23.0]])
    h, _, _ = tree_height(d, bbox, calib, ring_px=4)
    h.sum().backward()
    assert d.grad is not None and torch.isfinite(d.grad).all()
    hm = height_map_from_disparity(d, calib)
    assert hm.shape == d.shape
