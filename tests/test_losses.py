import torch

from treeheight.losses import berhu_loss, photometric_loss, warp_with_disparity, warp_with_flow


def test_berhu_regimes():
    t = torch.zeros(4)
    assert float(berhu_loss(t, t)) == 0.0
    p = torch.tensor([0.1, 0.2, 0.3, 10.0])  # c = 0.2 * 10 = 2 -> first three in the L1 regime
    loss = berhu_loss(p, t, c_factor=0.2, reduction="none")
    assert torch.allclose(loss[:3], p[:3])
    assert torch.isclose(loss[3], torch.tensor((10.0**2 + 2.0**2) / (2 * 2.0)))


def test_warp_recovers_integer_shift():
    torch.manual_seed(0)
    img = torch.rand(1, 3, 32, 32)
    shifted = torch.roll(img, shifts=-3, dims=3)  # pixel x of `shifted` shows img at x+3
    flow = torch.zeros(1, 2, 32, 32)
    flow[:, 0] = 3.0
    warped, valid = warp_with_flow(shifted, -flow)  # sample shifted at x-3 -> img
    err = (warped - img).abs()[valid.expand_as(img)]
    assert float(err.mean()) < 1e-5
    w2, _ = warp_with_disparity(shifted, torch.full((1, 1, 32, 32), 3.0))
    assert torch.allclose(w2, warped)


def test_photometric_zero_for_identity():
    img = torch.rand(1, 3, 32, 32)
    assert float(photometric_loss(img, img, torch.zeros(1, 2, 32, 32))) < 1e-6
    assert float(photometric_loss(img, torch.rand(1, 3, 32, 32), torch.zeros(1, 2, 32, 32))) > 0.05


def test_height_bin_weights_and_weighted_berhu():
    import torch

    from treeheight.losses.berhu import berhu_loss, height_bin_weights, weighted_berhu_loss

    t = torch.tensor([5.0, 15.0, 25.0, 35.0])
    w = height_bin_weights(t, (10.0, 20.0, 30.0), (1.0, 1.0, 2.0, 4.0))
    assert w.tolist() == [1.0, 1.0, 2.0, 4.0]
    assert height_bin_weights(t, (), ()).tolist() == [1.0] * 4
    p = t + torch.tensor([1.0, 1.0, 1.0, 1.0])
    assert torch.isclose(weighted_berhu_loss(p, t, weights=torch.ones(4)), berhu_loss(p, t))
    # a heavier weight on the tall tree raises the loss when only that tree is wrong
    p2 = t.clone(); p2[3] += 3.0
    assert weighted_berhu_loss(p2, t, weights=w) > weighted_berhu_loss(p2, t, weights=torch.ones(4))
    # log space penalises relative error: +10 % on a 20 m tree costs about the same as +10 % on a 200 m tree,
    # while in linear space the second costs ten times more
    a = weighted_berhu_loss(torch.tensor([22.0]), torch.tensor([20.0]), log_space=True)
    b = weighted_berhu_loss(torch.tensor([220.0]), torch.tensor([200.0]), log_space=True)
    assert abs(float(a) - float(b)) < 0.02
    assert weighted_berhu_loss(torch.tensor([220.0]), torch.tensor([200.0])) > 5 * weighted_berhu_loss(torch.tensor([22.0]), torch.tensor([20.0]))
