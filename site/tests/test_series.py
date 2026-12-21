"""Series of drone photos without the models (journal 445): order, pairs, the 20 % window rule, joining the boxes of one
crown across photos, tree rows."""
import numpy as np
import pytest

from server import series as s

TRANSLATION = {"align": "translation", "direction_xy": (1.0, 0.0), "ground_disparity_px": 50.0, "altitude_m": 50.0}


def test_order_is_by_file_name_with_numbers_as_numbers():
    assert s.order_photos(["IMG_10.JPG", "IMG_9.JPG", "IMG_1.JPG"]) == [2, 1, 0]
    names = ["DJI_0012.JPG", "DJI_0003.JPG", "DJI_0007.JPG"]
    assert [names[i] for i in s.order_photos(names)] == sorted(names)  # zero-padded names: as the protocol's sorted()


def test_pairs_have_steps_one_and_two():
    assert s.pairs_of(4) == [(0, 1, 1), (0, 2, 2), (1, 2, 1), (1, 3, 2), (2, 3, 1)]
    assert s.pairs_of(2) == [(0, 1, 1)]


def test_parallax_grows_with_height():
    assert float(s.parallax_px(0.0, 115.0, 50.0)) == 0.0
    assert float(s.parallax_px(20.0, 115.0, 50.0)) == pytest.approx(115 * 20 / 30)


def test_outside_fraction_of_a_window():
    m = s.patch_matrix((500.0, 500.0), 0.0, 1.0)
    assert s.outside_fraction(m, 1000, 1000) == 0.0
    corner = s.patch_matrix((0.0, 0.0), 0.0, 1.0)
    assert s.outside_fraction(corner, 1000, 1000) == pytest.approx(0.75, abs=0.02)
    assert s.outside_fraction(s.patch_matrix((0.0, 500.0), 0.3, 1.0), 1000, 1000) == pytest.approx(0.5, abs=0.05)


def test_window_fractions_follow_the_pre_shift():
    # translation pair: window B moved by d_pre = 60 px along -u; a crown 150 px from the left edge keeps window A inside
    # (half window 128 px) but window B (centre 90 px from the edge) is partly outside
    fa, fb = s.window_fractions(150.0, 300.0, 1.0, TRANSLATION, 60.0, (600, 800), (600, 800))
    assert fa == 0.0 and 0.1 < fb < 0.2
    ground = {**TRANSLATION, "align": "ground", "homography": np.eye(3).ravel().tolist()}
    fa, fb = s.window_fractions(150.0, 300.0, 1.0, ground, 60.0, (600, 800), (600, 800))
    assert fa == 0.0 and fb == 0.0  # aligned on the ground: B moved only by d_pre - d_g = 10 px


def test_window_b_goes_through_the_homography_from_a_to_b():
    # photo B is photo A moved 200 px to the left: window B of a crown at x = 150 lies mostly left of photo B.
    # The inverse homography would put it inside, so this tells the right direction from the wrong one (audit F6).
    hom = np.array([[1.0, 0.0, -200.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    ground = {**TRANSLATION, "align": "ground", "homography": hom.ravel().tolist()}
    fa, fb = s.window_fractions(150.0, 300.0, 1.0, ground, 60.0, (600, 800), (600, 800))
    wrong = {**ground, "homography": np.linalg.inv(hom).ravel().tolist()}
    fa2, fb2 = s.window_fractions(150.0, 300.0, 1.0, wrong, 60.0, (600, 800), (600, 800))
    assert fa == fa2 == 0.0
    inside_px = (150 - 10 - 200) + 128  # window B centred at x = -60 of photo B, half width 128: 68 px inside
    assert fb == pytest.approx(1 - inside_px / 256, abs=1 / 64)
    assert fb2 == 0.0
    # a rotated, projective homography keeps the share between 0 and 1 and moves it with the window
    rot = np.array([[np.cos(0.2), -np.sin(0.2), -100.0], [np.sin(0.2), np.cos(0.2), 20.0], [1e-5, 0.0, 1.0]])
    tilted = {**ground, "homography": rot.ravel().tolist()}
    near_edge = s.window_fractions(150.0, 300.0, 1.0, tilted, 60.0, (600, 800), (600, 800))[1]
    far_in = s.window_fractions(500.0, 300.0, 1.0, tilted, 60.0, (600, 800), (600, 800))[1]
    assert 0.0 < near_edge < 1.0 and far_in < near_edge


def test_to_a_coords():
    assert s.to_a_coords([[10.0, 20.0]], TRANSLATION).tolist() == [[60.0, 20.0]]
    hom = np.array([[1.0, 0.0, -50.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]])
    ground = {**TRANSLATION, "align": "ground", "homography": hom.ravel().tolist()}
    assert s.to_a_coords([[10.0, 20.0]], ground) == pytest.approx(np.array([[60.0, 15.0]]))


def box(cx, cy, half=20.0):
    return [cx - half, cy - half, cx + half, cy + half]


def test_the_same_crowns_are_linked_along_the_baseline():
    # photo A: crowns of 10 m and 20 m; in photo B they move by -(d_g + p(h)) along x; a third box of B is off the line
    a = np.array([box(300, 100), box(600, 100)])
    b = np.array([box(600 - 50 - 50 * 20 / 30, 100), box(300 - 50 - 50 * 10 / 40, 100), box(600 - 83.3, 170)])
    cost = s.link_cost(a, b, np.array([10.0, 20.0]), TRANSLATION)
    assert np.isinf(cost[0, 2]) and np.isinf(cost[1, 2])
    assert sorted((i, j) for i, j, _ in s.mutual_best(cost)) == [(0, 1), (1, 0)]


def test_predicted_height_breaks_a_tie_along_the_line():
    # two candidates on the line: the one at the parallax of the predicted height wins
    a = np.array([box(400, 100)])
    b = np.array([box(400 - 50 - s.parallax_px(5.0, 50, 50), 100), box(400 - 50 - s.parallax_px(25.0, 50, 50), 100)])
    assert s.mutual_best(s.link_cost(a, b, np.array([24.0]), TRANSLATION))[0][:2] == (0, 1)
    assert s.mutual_best(s.link_cost(a, b, np.array([6.0]), TRANSLATION))[0][:2] == (0, 0)


def test_similarity_decides_when_heights_are_unknown():
    a = np.array([box(400, 100)])
    b = np.array([box(400 - 50 - 20, 100), box(400 - 50 - 40, 100)])
    look = {(0, 0): 0.1, (0, 1): 0.95}
    best = s.mutual_best(s.link_cost(a, b, None, TRANSLATION, similarity=lambda i, j: look[(i, j)]))
    assert best[0][:2] == (0, 1)


def test_a_tree_has_at_most_one_box_per_photo():
    links = [((0, 0), (1, 0), 0.1), ((1, 0), (2, 0), 0.2), ((0, 1), (2, 0), 0.9)]
    groups, refused = s.build_trees([2, 1, 1], links)
    assert refused == 1
    assert groups == [[(0, 0), (1, 0), (2, 0)], [(0, 1)]]


def test_tree_rows_average_the_usable_pairs():
    groups = [[(0, 0), (1, 0)], [(0, 1)]]
    boxes = [np.array([box(150, 300), box(50, 50)]), np.array([box(390, 290)])]
    preds = [{"photo": 0, "box": 0, "height_m": 20.0, "usable": True},
             {"photo": 0, "box": 0, "height_m": 22.0, "usable": True},
             {"photo": 1, "box": 0, "height_m": 60.0, "usable": False},   # window more than 20 % outside: not used
             {"photo": 0, "box": 1, "height_m": 8.0, "usable": False}]
    rows = s.tree_rows(groups, preds, boxes, [(600, 800), (600, 800)], [np.array([0.9, 0.6]), np.array([0.7])])
    t1, t2 = rows
    assert (t1["height_m"], t1["n_pairs"], t1["n_pairs_edge"], t1["n_photos"]) == (21.0, 2, 1, 2)
    assert t1["sd_m"] == pytest.approx(1.41, abs=0.01) and t1["score"] == 0.9
    assert (t1["photo"], t1["box"]) == (1, 0)  # the box nearest the centre of its photo
    assert t2["height_m"] is None and t2["n_pairs"] == 0 and t2["sd_m"] is None


def test_crown_similarity():
    rng = np.random.default_rng(1)
    grey = (rng.random((200, 200)) * 255).astype(np.uint8)
    sim = s.crown_similarity(grey, grey, [box(100, 100)], [box(100, 100), box(60, 60)])
    assert sim(0, 0) == pytest.approx(1.0, abs=1e-3)
    assert sim(0, 1) < 0.7
    inverted = s.crown_similarity(grey, 255 - grey, [box(100, 100)], [box(100, 100)])
    assert inverted(0, 0) == pytest.approx(0.0, abs=1e-3)
    assert s.crown_similarity(grey, grey, [[0, 0, 2, 2]], [box(100, 100)])(0, 0) == 0.5  # too small to compare
