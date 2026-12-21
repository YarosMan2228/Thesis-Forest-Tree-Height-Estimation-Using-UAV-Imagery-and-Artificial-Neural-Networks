from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from treeheight.data import Instance, PairDataset, assign_splits, collate_pairs, load_instance, save_instance
from treeheight.data.crowns import filter_crowns, load_crowns_csv, tile_bounds_from_geo_index
from treeheight.data.frames import default_group, select_pair
from treeheight.data.patches import align_pair_to_baseline, bad_pixel_fraction, bbox_utm_to_patch_px
from treeheight.data.split import check_no_leakage
from treeheight.data.synthetic import SyntheticParams, build_synthetic_dataset, make_textures, render_view
from treeheight.geometry import ScaleCalibration

DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("rotated_first", [True, False])
def test_collate_keeps_partial_appearance_rotation(rotated_first):
    plain = {"patch_a": torch.zeros(3, 8, 8)}
    rotated = {"patch_a": torch.ones(3, 8, 8), "patch_a_app": torch.full((3, 8, 8), 2.0)}
    samples = [rotated, plain] if rotated_first else [plain, rotated]
    result = collate_pairs(samples)
    expected = torch.stack([s.get("patch_a_app", s["patch_a"]) for s in samples])
    assert torch.equal(result["patch_a_app"], expected)
    assert "patch_a_app" not in collate_pairs([plain, plain])


def test_synthetic_shift_uses_stretched_geometry():
    from treeheight.data.dataset import instance_to_sample, synthetic_shift

    inst = _instance()
    inst.disp_offset_px = 45.0
    sample = instance_to_sample(inst, augment=True, rng=np.random.default_rng(7), stretch_prob=1.0)
    shifted = synthetic_shift(sample, inst, 20, ScaleCalibration())
    true_disparity = 20 + float(shifted["disp_offset_px"])
    expected = ScaleCalibration().disparity_to_height(
        torch.full((1, 1, 1, 1), true_disparity), altitude_m=shifted["altitude_m"],
        baseline_m=shifted["baseline_m"], gsd_m=shifted["gsd_m"],
    ).item()
    assert float(shifted["height_m"]) == pytest.approx(expected)


def _instance(s=64, plot="p1") -> Instance:
    return Instance(
        patch_a=torch.rand(3, s, s), patch_b=torch.rand(3, s, s), height_m=12.5, plot_id=plot, centroid_utm=(483100.5, 5220950.25),
        altitude_m=1000.0, bbox_px=(10, 12, 40, 44), gsd_m=0.1, baseline_m=370.0, baseline_vec_m=(370.0, 0.0), site="WOOD", year=2019,
        score=0.8, epsg=32614, source_a="a.tif", source_b="b.tif", orientation="H", crown_mask=torch.zeros(s, s, dtype=torch.bool),
    )


def test_instance_roundtrip(tmp_path):
    inst = _instance()
    p = save_instance(tmp_path / "x" / "t.pt", inst)
    back = load_instance(p)
    assert back.patch_a.dtype == torch.float32 and torch.allclose(back.patch_a, inst.patch_a, atol=0.5 / 255)  # uint8 on disk
    assert back.height_m == 12.5 and back.plot_id == "p1"
    assert back.bbox_px == (10.0, 12.0, 40.0, 44.0) and back.orientation == "H" and back.epsg == 32614
    assert back.crown_mask is not None and back.crown_mask.dtype == torch.bool


def test_dataset_and_collate(tmp_path):
    rows = []
    for i in range(4):
        rel = f"instances/p{i % 2}/{i}.pt"
        save_instance(tmp_path / rel, _instance(plot=f"p{i % 2}"))
        rows.append({"instance": rel, "split": "train" if i % 2 == 0 else "val", "plot_id": f"p{i % 2}", "site": "WOOD", "year": 2019, "height_m": 12.5, "altitude_m": 1000, "score": 0.8, "baseline_m": 370, "gsd_m": 0.1})
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    ds = PairDataset(tmp_path, split="train", augment=True)
    assert len(ds) == 2
    batch = collate_pairs([ds[0], ds[1]])
    assert batch["patch_a"].shape == (2, 3, 64, 64) and batch["bbox_px"].shape == (2, 4) and batch["height_m"].shape == (2,)
    assert batch["crown_mask"].shape == (2, 1, 64, 64) and batch["plot_id"] == ["p0", "p0"]


def test_dataset_preserves_tree_and_pair_identity(tmp_path):
    rel = "instances/p1/t1.pt"
    save_instance(tmp_path / rel, _instance(plot="p1"))
    pd.DataFrame(
        [
            {
                "instance": rel,
                "split": "test",
                "plot_id": "p1",
                "site": "WOOD",
                "year": 2019,
                "height_m": 12.5,
                "altitude_m": 1000,
                "score": 0.8,
                "baseline_m": 370,
                "gsd_m": 0.1,
                "tree_id": "tree-001",
                "pair_rank": 1,
            }
        ]
    ).to_csv(tmp_path / "index.csv", index=False)
    sample = PairDataset(tmp_path, split="test")[0]
    assert sample["tree_id"] == "tree-001"
    assert sample["pair_rank"] == 1


def test_tree_prediction_aggregation_uses_one_row_per_physical_tree():
    from treeheight.training.evaluate import aggregate_tree_predictions

    preds = pd.DataFrame(
        {
            "tree_id": ["t1", "t1", "t2"],
            "plot_id": ["p1", "p1", "p2"],
            "site": ["p1", "p1", "p2"],
            "height_m": [10.0, 10.0, 20.0],
            "height_pred_m": [9.0, 11.0, 18.0],
        }
    )
    trees = aggregate_tree_predictions(preds)
    assert trees["tree_id"].tolist() == ["t1", "t2"]
    assert trees["height_pred_m"].tolist() == [10.0, 18.0]
    assert trees["n_pairs"].tolist() == [2, 1]


def test_drone_zero_shot_protocol_forces_perspective_and_tree_identity(tmp_path):
    import json

    from treeheight.training.evaluate import _load_drone_eval_protocol

    pd.DataFrame(
        {
            "instance": ["a.pt", "b.pt"],
            "split": ["test", "test"],
            "tree_id": ["t1", "t1"],
            "pair_rank": [0, 1],
            "plot_id": ["plot1", "plot1"],
            "site": ["plot1", "plot1"],
            "altitude_m": [60.0, 61.0],
            "baseline_m": [8.0, 12.0],
            "gsd_m": [0.02, 0.022],
            "height_m": [11.0, 11.0],
        }
    ).to_csv(tmp_path / "index.csv", index=False)
    (tmp_path / "meta.json").write_text(json.dumps({"geometry_model": "perspective", "offset_height_m": 3.0}), encoding="utf-8")
    root, selected, _, overrides = _load_drone_eval_protocol(tmp_path, "test")
    assert root == tmp_path and len(selected) == 2
    assert "geometry.model=perspective" in overrides
    assert "geometry.z0_mode=ring_median" in overrides
    assert "geometry.altitude_m=60.5" in overrides
    # the OFO ground variants of journal 455 replace only the z0 override; anything else is refused
    for mode in ("ring_percentile", "zero"):
        *_, ov = _load_drone_eval_protocol(tmp_path, "test", z0_mode=mode)
        assert f"geometry.z0_mode={mode}" in ov and "geometry.z0_mode=ring_median" not in ov
    with pytest.raises(ValueError, match="z0_mode"):
        _load_drone_eval_protocol(tmp_path, "test", z0_mode="lowest")

    from treeheight.training.evaluate import evaluate_drone_checkpoint
    frozen_out = tmp_path / "frozen_zero_shot"
    frozen_out.mkdir()
    baseline = frozen_out / "test_predictions.csv"
    baseline.write_text("original baseline", encoding="utf-8")
    with pytest.raises(FileExistsError, match="use a new --out path"):
        evaluate_drone_checkpoint(tmp_path / "absent_checkpoint.pt", data_root=tmp_path, out_dir=frozen_out)
    assert baseline.read_text(encoding="utf-8") == "original baseline"

    (tmp_path / "meta.json").write_text(json.dumps({"geometry_model": "ortho_dtm", "offset_height_m": 3.0}), encoding="utf-8")
    try:
        _load_drone_eval_protocol(tmp_path, "test")
    except ValueError as exc:
        assert "geometry_model=perspective" in str(exc)
    else:
        raise AssertionError("UAV zero-shot must reject a non-perspective dataset")

    (tmp_path / "meta.json").write_text(json.dumps({"geometry_model": "perspective", "offset_height_m": 3.0}), encoding="utf-8")
    index = pd.read_csv(tmp_path / "index.csv")
    index.loc[1, "split"] = "val"
    index.to_csv(tmp_path / "index.csv", index=False)
    with pytest.raises(ValueError, match="tree_id appears in more than one split"):
        _load_drone_eval_protocol(tmp_path, "test")

    index.loc[1, "tree_id"] = "t2"
    index.to_csv(tmp_path / "index.csv", index=False)
    with pytest.raises(ValueError, match="plot_id appears in more than one split"):
        _load_drone_eval_protocol(tmp_path, "test")


def test_split_is_plot_level():
    plots = [f"t{i}" for i in range(20)]
    s = assign_splits(plots, (0.7, 0.15, 0.15), seed=1, force_test=["t3"])
    assert s["t3"] == "test" and set(s.values()) == {"train", "val", "test"}
    assert assign_splits(plots, seed=1, force_test=["t3"]) == s
    df = pd.DataFrame({"plot_id": ["a", "a", "b"], "split": ["train", "train", "val"]})
    check_no_leakage(df)


def test_drone_labels_explicit_split_is_preserved_and_tree_safe():
    from treeheight.data.drone_dataset import _prepare_label_splits

    labels = pd.DataFrame(
        {
            "frame": ["a.jpg", "a.jpg", "b.jpg"],
            "plot": ["block_train", "block_val", "block_test"],
            "tree_id": ["t1", "t2", "t3"],
            "split": ["train", "val", "test"],
        }
    )
    resolved, source = _prepare_label_splits(labels, (0.7, 0.15, 0.15), seed=42)
    assert source == "labels.split"
    assert resolved["split"].tolist() == ["train", "val", "test"]

    leaked = pd.concat([labels, labels.iloc[[0]].assign(split="test")], ignore_index=True)
    try:
        _prepare_label_splits(leaked, (0.7, 0.15, 0.15), seed=42)
    except ValueError as exc:
        assert "tree_id present in several splits" in str(exc)
    else:
        raise AssertionError("tree leakage across explicit UAV splits must fail")

    leaked_plot = labels.copy()
    leaked_plot.loc[1, "plot"] = "block_train"
    try:
        _prepare_label_splits(leaked_plot, (0.7, 0.15, 0.15), seed=42)
    except ValueError as exc:
        assert "plot present in several splits" in str(exc)
    else:
        raise AssertionError("spatial plot leakage across explicit UAV splits must fail")

    missing_tree = labels.copy()
    missing_tree.loc[0, "tree_id"] = ""
    try:
        _prepare_label_splits(missing_tree, (0.7, 0.15, 0.15), seed=42)
    except ValueError as exc:
        assert "non-empty tree_id" in str(exc)
    else:
        raise AssertionError("explicit UAV splits require stable tree ids")

    missing_plot = labels.copy()
    missing_plot.loc[0, "plot"] = ""
    try:
        _prepare_label_splits(missing_plot, (0.7, 0.15, 0.15), seed=42)
    except ValueError as exc:
        assert "spatial plot/block" in str(exc)
    else:
        raise AssertionError("explicit UAV splits require spatial block ids")


def test_drone_labels_without_split_keep_plot_level_protocol():
    from treeheight.data.drone_dataset import _prepare_label_splits

    labels = pd.DataFrame({"plot": ["p1", "p1", "p2", "p3"]})
    resolved, source = _prepare_label_splits(labels, (0.7, 0.15, 0.15), seed=42)
    assert source == "plot"
    assert resolved.groupby("plot")["split"].nunique().max() == 1
    assert set(resolved["split"]) == {"train", "val", "test"}


def test_crowns_csv_sample():
    df = load_crowns_csv(DATA / "JORN_2019.csv")
    assert {"x0", "y0", "x1", "y1", "score", "height_m", "geo_index", "tile", "site", "year"} <= set(df.columns)
    assert df["tile"].iloc[0] == "2019_JORN_3_327000_3613000_image"
    kept, stats = filter_crowns(df, 0.5, 3.0, 60.0)
    assert stats["kept"] == len(kept) and stats["dropped_low_score"] > 0
    assert tile_bounds_from_geo_index("327000_3613000") == (327000.0, 3613000.0, 328000.0, 3614000.0)


def test_frame_groups_and_pairing():
    assert default_group("2019_WOOD_3_483000_5220000_image.tif") == "mosaic_2019_WOOD_3"
    assert default_group("2019_WOOD_3_2019071215_FL013-0088_image.tif") == "2019_WOOD_FL013"
    frames = pd.DataFrame(
        [
            {"path": "a", "name": "a", "left": 0, "bottom": 0, "right": 100, "top": 100, "gsd": 0.1, "epsg": 1, "group": "L1", "nadir_x": 50, "nadir_y": 50},
            {"path": "b", "name": "b", "left": 0, "bottom": 0, "right": 100, "top": 100, "gsd": 0.1, "epsg": 1, "group": "L1", "nadir_x": 52, "nadir_y": 90},
            {"path": "c", "name": "c", "left": 0, "bottom": 0, "right": 100, "top": 100, "gsd": 0.1, "epsg": 1, "group": "L2", "nadir_x": 90, "nadir_y": 50},
        ]
    )
    a, b = select_pair(frames, 51, 51, "cross_line")
    assert a["name"] == "a" and b["name"] == "c"
    a, b = select_pair(frames, 51, 51, "along_track")
    assert b["name"] == "b"
    assert select_pair(frames.iloc[:1], 51, 51, "any") is None


def test_bbox_and_alignment():
    s = 64
    bbox = bbox_utm_to_patch_px((100.0, 200.0, 102.0, 203.0), 101.0, 201.5, 0.1, s)
    assert np.allclose(bbox, (22.0, 17.0, 42.0, 47.0))
    a = np.zeros((3, s, s), np.float32)
    a[:, 5, 10] = 1.0  # marker at (x=10, y=5)
    b = a.copy()
    # baseline along -x -> horizontal flip; marker moves to x = 63-10
    a2, b2, bb, bv, ops, _ = align_pair_to_baseline(a, b, (10, 5, 12, 7), (-370.0, 0.0))
    assert ops == "H" and bv == (370.0, 0.0) and a2[0, 5, 53] == 1.0 and bb == (63 - 12, 5, 63 - 10, 7)
    # baseline along +y (image axes) -> transpose only
    a3, _, bb3, bv3, ops3, masks = align_pair_to_baseline(a, b, (10, 5, 12, 7), (0.0, 370.0), {"m": a[0]})
    assert ops3 == "T" and bv3 == (370.0, 0.0) and a3[0, 10, 5] == 1.0 and bb3 == (5, 10, 7, 12) and masks["m"][10, 5] == 1.0
    assert bad_pixel_fraction(np.zeros((3, 4, 4), np.float32)) == 1.0


def test_synthetic_disparity_matches_calibration():
    rng = np.random.default_rng(3)
    p = SyntheticParams(scene_px=384, ray_steps=200, blur_sigma=0.0, noise_std=0.0)
    calib = ScaleCalibration(altitude_m=1000, gsd_m=0.1, baseline_m=370)
    # one dome of 25 m at (x=260, y=190): its apex moves ~95 px towards -x in view B and stays inside the scene
    s = p.scene_px
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    apex, r, cx, cy = 25.0, 24, 260.0, 190.0
    d = np.hypot(xx - cx, yy - cy) / r
    hf = (apex * np.sqrt(np.clip(1 - d**2, 0, 1))).astype(np.float32)
    tid = np.where(d < 1, 0, -1).astype(np.int32)
    trees = [{"id": 0, "cx": cx, "cy": cy, "r": r, "h": apex, "kind": "dome", "color": [0.2, 0.5, 0.15]}]
    ground, crown = make_textures(rng, hf, tid, trees, p)
    na = (192.0, 192.0)
    nb = (na[0] + calib.baseline_m / calib.gsd_m, na[1])
    _, ha, _ = render_view(hf, tid, ground, crown, na, calib, p, rng)
    _, hb, _ = render_view(hf, tid, ground, crown, nb, calib, p, rng)
    ya, xa = np.unravel_index(np.argmax(ha), ha.shape)
    yb, xb = np.unravel_index(np.argmax(hb), hb.shape)
    expected = calib.height_to_disparity(apex)
    assert abs((xa - xb) - expected) < 3.0 and abs(ya - yb) <= 1  # x_B = x_A - d, d > 0 for the crown apex
    assert abs(ha.max() - apex) < 0.5
    assert abs(xa - (cx + (cx - na[0]) * apex / (1000 - apex))) < 2.0  # view A: displacement r*h/(H-h)


def test_build_synthetic_dataset(tmp_path):
    p = SyntheticParams(scene_px=448, n_trees=(3, 4), radius_px=(12, 20), ray_steps=48, patch_size=128, margin_px=16)
    index = build_synthetic_dataset(tmp_path, n_scenes=3, seed=0, params=p, show_progress=False)
    assert len(index) > 0 and set(index["split"]) <= {"train", "val", "test"}
    inst = load_instance(tmp_path / index["instance"].iloc[0])
    assert inst.patch_a.shape == (3, 128, 128) and inst.height_map is not None and inst.crown_mask is not None
    assert 3.0 <= inst.height_m <= 35.0 and inst.baseline_vec_m[0] > 0 and abs(inst.baseline_vec_m[1]) < 1e-6
    assert inst.disp_offset_px > 0
    assert (tmp_path / "meta.json").exists()
    # the offset-corrected disparity of the reference height map reproduces the label through stage 3
    from treeheight.geometry import tree_height

    calib = ScaleCalibration()
    d_true = torch.as_tensor(calib.height_to_disparity(inst.height_map.numpy())).view(1, 1, 128, 128)
    h, _, _ = tree_height(d_true - inst.disp_offset_px, torch.tensor([inst.bbox_px]), calib, offset_px=torch.tensor([inst.disp_offset_px]))
    assert abs(float(h) - inst.height_m) < 1.5


def test_synthetic_patch_b_contains_displaced_crown(tmp_path):
    """With the pre-shifted B window the crown apex must lie inside patch B at x_A - (d - d0)."""
    p = SyntheticParams(scene_px=768, n_trees=(4, 6), radius_px=(14, 30), height_m=(20.0, 35.0), ray_steps=96, nadir_a_jitter_px=0.0, random_baseline_axis=False)
    index = build_synthetic_dataset(tmp_path, n_scenes=2, seed=1, params=p, show_progress=False)
    assert len(index) > 0
    calib = ScaleCalibration()
    for rel in index["instance"]:
        inst = load_instance(tmp_path / rel)
        hm = inst.height_map.numpy()
        ya, xa = np.unravel_index(np.argmax(hm), hm.shape)
        d = calib.height_to_disparity(float(hm.max()))
        xb = xa - (d - inst.disp_offset_px)
        assert 0 <= xb < inst.patch_size, (xa, xb, d, inst.disp_offset_px)


def test_select_pairs_ranks_by_target_baseline_and_reproduces_select_pair():
    import pandas as pd

    from treeheight.data.frames import select_pair, select_pairs

    # anchor at the crown; four cross-line candidates with baselines 100, 280, 320, 500 m and one same-line frame
    rows = [
        {"name": "a", "group": "L1", "nadir_x": 0.0, "nadir_y": 0.0},
        {"name": "same", "group": "L1", "nadir_x": 0.0, "nadir_y": 60.0},
        {"name": "b100", "group": "L2", "nadir_x": 100.0, "nadir_y": 0.0},
        {"name": "b280", "group": "L2", "nadir_x": 280.0, "nadir_y": 0.0},
        {"name": "b320", "group": "L3", "nadir_x": -320.0, "nadir_y": 0.0},
        {"name": "b500", "group": "L3", "nadir_x": 0.0, "nadir_y": 500.0},
    ]
    covering = pd.DataFrame(rows)
    pairs = select_pairs(covering, 0.0, 0.0, "cross_line", k=3, target_baseline_m=300.0)
    assert [b["name"] for _, b in pairs] == ["b280", "b320", "b100"]
    assert all(a["name"] == "a" for a, _ in pairs)
    single = select_pair(covering, 0.0, 0.0, "cross_line", target_baseline_m=300.0)
    assert single[1]["name"] == "b280"
    # no target: largest baseline first; extra anchors add pairs with the second-nearest frame A
    assert [b["name"] for _, b in select_pairs(covering, 0.0, 0.0, "cross_line", k=2)] == ["b500", "b320"]
    two = select_pairs(covering, 0.0, 0.0, "cross_line", k=8, n_anchors=2)
    assert {a["name"] for a, _ in two} == {"a", "same"} and len(two) == 8
    assert select_pairs(covering, 0.0, 0.0, "along_track", k=2, min_baseline_m=100.0) == []


def test_select_pairs_spread_keeps_target_pair_first_and_spreads_baselines():
    import numpy as np
    import pandas as pd

    from treeheight.data.frames import select_pair, select_pairs_spread

    rows = [{"name": "a", "group": "L1", "nadir_x": 0.0, "nadir_y": 0.0}]
    for b in (120, 210, 290, 330, 380, 440, 490, 560):
        rows.append({"name": f"b{b}", "group": "L2", "nadir_x": float(b), "nadir_y": 0.0})
    covering = pd.DataFrame(rows)
    pairs = select_pairs_spread(covering, 0.0, 0.0, "cross_line", k=3, lo=200.0, hi=500.0, target_baseline_m=300.0, n_anchors=1)
    names = [b["name"] for _, b in pairs]
    assert names[0] == select_pair(covering, 0.0, 0.0, "cross_line", target_baseline_m=300.0)[1]["name"] == "b290"
    assert len(names) == 3 and len(set(names)) == 3
    baselines = [float(np.hypot(b["nadir_x"], b["nadir_y"])) for _, b in pairs]
    assert all(200.0 <= v <= 500.0 for v in baselines[1:]) and max(baselines) >= 440  # reaches the long-baseline end
    # nothing inside the range -> only the target pair
    narrow = covering[covering["name"].isin(["a", "b120", "b560"])]
    assert [b["name"] for _, b in select_pairs_spread(narrow, 0.0, 0.0, "cross_line", k=3, lo=200.0, hi=500.0, target_baseline_m=300.0, n_anchors=1)] == ["b120"]


def test_synthetic_shift_pair_has_geometric_label_and_shifted_patch():
    import numpy as np
    import torch

    from treeheight.data.dataset import instance_to_sample, synthetic_shift
    from treeheight.data.instances import Instance
    from treeheight.geometry import ScaleCalibration

    a = torch.rand(3, 64, 64)
    inst = Instance(
        patch_a=a, patch_b=torch.rand(3, 64, 64), height_m=15.0, plot_id="p", centroid_utm=(0.0, 0.0), altitude_m=1000.0,
        bbox_px=(20.0, 20.0, 40.0, 40.0), gsd_m=0.1, baseline_m=300.0, disp_offset_px=36.5, height_map=torch.full((64, 64), 15.0),
    )
    calib = ScaleCalibration(altitude_m=1000.0, gsd_m=0.1, baseline_m=300.0, model="ortho_dtm")
    s = synthetic_shift(instance_to_sample(inst), inst, 20, calib)
    d_true = 20 + 36.5
    h = d_true * 0.1 * 1000.0 / (300.0 + d_true * 0.1)
    assert abs(float(s["height_m"]) - h) < 1e-3 and torch.allclose(s["height_map"], torch.full((1, 64, 64), h))
    assert torch.equal(s["patch_b"][:, :, :44], a[:, :, 20:])  # x_B = x_A - d
    assert float(s["patch_b"][:, :, 44:].abs().sum()) == 0.0
    assert torch.equal(s["patch_a"], a) and float(s["synthetic_shift_px"]) == 20.0
    s2 = synthetic_shift(instance_to_sample(inst), inst, -10, calib)
    assert torch.equal(s2["patch_b"][:, :, 10:], a[:, :, :54]) and float(s2["height_m"]) < 15.0


def test_config_override_scientific_notation_is_numeric():
    from treeheight.config import Config

    c = Config.from_yaml(None, ["train.lr=5e-5", "train.epochs=3", "data.augment=false", "loss.lambda_dense=1e-1"])
    assert isinstance(c.train.lr, float) and abs(c.train.lr - 5e-5) < 1e-12
    assert c.train.epochs == 3 and c.data.augment is False and abs(c.loss.lambda_dense - 0.1) < 1e-12


def test_x_stretch_augmentation_rescales_baseline_and_keeps_label():
    import numpy as np
    import torch

    from treeheight.data.dataset import _stretch_x, instance_to_sample
    from treeheight.data.instances import Instance

    a = torch.zeros(3, 64, 64); a[:, :, 40] = 1.0  # a vertical line at x = 40
    inst = Instance(patch_a=a, patch_b=a.clone(), height_m=15.0, plot_id="p", centroid_utm=(0.0, 0.0), altitude_m=1000.0,
                    bbox_px=(20.0, 20.0, 44.0, 44.0), gsd_m=0.1, baseline_m=300.0, disp_offset_px=36.0, height_map=torch.full((64, 64), 15.0))
    a2, b2, bbox, hmap = _stretch_x(a, a.clone(), torch.tensor(inst.bbox_px), inst.height_map, 1.25)
    c = 31.5
    assert abs(float(bbox[0]) - (c + (20 - c) * 1.25)) < 1e-4 and abs(float(bbox[2]) - (c + (44 - c) * 1.25)) < 1e-4
    col = int(a2[0].sum(0).argmax())  # the line moved away from the centre by the stretch factor
    assert abs(col - round(c + (40 - c) * 1.25)) <= 1 and torch.allclose(hmap, torch.full((64, 64), 15.0))
    rng = np.random.default_rng(0)
    s = instance_to_sample(inst, augment=True, rng=rng, stretch_prob=1.0, stretch_max=0.25)
    ratio = float(s["baseline_m"]) / 300.0
    assert 0.75 <= ratio <= 1.25 and abs(float(s["disp_offset_px"]) / 36.0 - ratio) < 1e-5 and float(s["height_m"]) == 15.0
    s0 = instance_to_sample(inst, augment=False, stretch_prob=1.0)
    assert float(s0["baseline_m"]) == 300.0  # no augmentation outside training


def test_rotate_pair_to_baseline_makes_shift_horizontal():
    """A pair whose B is A shifted along a 30-degree baseline: after rotation the shift is purely along x (journal 207)."""
    import numpy as np
    from scipy.ndimage import shift as nd_shift

    from treeheight.data.patches import rotate_pair_to_baseline

    rng = np.random.default_rng(0)
    size_in, size_out = 96, 64
    a = rng.random((3, size_in, size_in)).astype(np.float32)
    a = np.stack([np.convolve(row, np.ones(5) / 5, mode="same") for row in a.reshape(-1, size_in)]).reshape(3, size_in, size_in).astype(np.float32)
    theta = np.radians(30.0)
    d = 6.0  # px of true disparity along the baseline; convention x_B = x_A - d -> B is A moved against the baseline
    b = nd_shift(a, (0, -d * np.sin(theta), -d * np.cos(theta)), order=1)
    a2, b2, bbox, bvec, ops, _ = rotate_pair_to_baseline(a, b, (40, 40, 56, 56), (np.cos(theta), np.sin(theta)), size_out)
    assert a2.shape == (3, size_out, size_out) and bvec[1] == 0.0 and ops.startswith("R")
    # best integer shift between the rotated patches must be (0, -d): no vertical component left
    c = a2[0, 16:48, 16:48]
    best = min(((abs(dy) + abs(dx + d), dy, dx) for dy in range(-3, 4) for dx in range(-9, 0)
                for _ in [0] if np.mean((b2[0, 16 + dy:48 + dy, 16 + dx:48 + dx] - c) ** 2) < 1e-3), default=None)
    errs = {(dy, dx): float(np.mean((b2[0, 16 + dy:48 + dy, 16 + dx:48 + dx] - c) ** 2)) for dy in range(-3, 4) for dx in range(-9, 0)}
    dy_best, dx_best = min(errs, key=errs.get)
    assert dy_best == 0 and dx_best == -6, (dy_best, dx_best)
    assert all(0 <= v < size_out for v in bbox)
    # the crown box keeps its size (16 x 16) - only its centre moves (audit critic 15.09, journal 210)
    assert abs((bbox[2] - bbox[0]) - 16) < 1e-6 and abs((bbox[3] - bbox[1]) - 16) < 1e-6, bbox
    # a box centred on the patch centre stays centred after rotation
    _, _, bbox_c, _, _, _ = rotate_pair_to_baseline(a, b, (39.5, 39.5, 55.5, 55.5), (np.cos(theta), np.sin(theta)), size_out)
    assert abs((bbox_c[0] + bbox_c[2]) / 2 - (size_out - 1) / 2) < 1e-6 and abs((bbox_c[1] + bbox_c[3]) / 2 - (size_out - 1) / 2) < 1e-6, bbox_c


def test_rotate_build_filters_bad_pixels_on_the_cropped_patch(monkeypatch):
    """With rotation the read window is 364 px; the bad-pixel filter must judge the final 256 px crop, not the read window
    (audit critic 15.09, journal 210): zeros in the corners of the read window that the crop removes must not reject a pair."""
    import numpy as np

    from treeheight.data import build as build_mod

    size_in, size_out = 96, 64
    rng = np.random.default_rng(1)
    calls = []

    def fake_read_patch(path, cx, cy, size_px, fill=0):
        img = rng.random((3, size_px, size_px)).astype(np.float32) * 0.5 + 0.25
        img[:, : size_px // 4, :] = 0.0  # a no-data strip on the top quarter of the READ window (25 % of pixels)
        calls.append(size_px)
        return img

    monkeypatch.setattr(build_mod, "read_patch", fake_read_patch)
    pa = fake_read_patch("a", 0, 0, size_in)
    pb = fake_read_patch("b", 0, 0, size_in)
    from treeheight.data.patches import bad_pixel_fraction, rotate_pair_to_baseline

    assert bad_pixel_fraction(pa) > 0.2  # would be rejected at max_bad_pixel_frac = 0.2 if judged on the read window
    a2, b2, _, _, _, _ = rotate_pair_to_baseline(pa, pb, (40, 40, 56, 56), (1.0, 0.0), size_out)
    assert bad_pixel_fraction(a2) < 0.2 and bad_pixel_fraction(b2) < 0.2  # the crop removes most of the strip


def test_random_rotation_vector_is_deterministic_and_uniform():
    """Control build for the rotated experiment (journal 232): the random angle must be reproducible across processes
    (crc32, not Python's salted hash), differ between crowns and keep the baseline length."""
    import numpy as np

    from treeheight.data.build import random_rotation_vector

    v1, d1 = random_rotation_vector("HARV", 731000.12, 4713000.55, 300.0)
    v2, d2 = random_rotation_vector("HARV", 731000.12, 4713000.55, 300.0)
    assert v1 == v2 and d1 == d2
    assert 0.0 <= d1 < 360.0 and abs(np.hypot(*v1) - 300.0) < 1e-6
    degs = [random_rotation_vector("HARV", 731000.0 + i * 3.3, 4713000.0, 300.0)[1] for i in range(200)]
    assert len(set(round(d, 3) for d in degs)) > 190
    assert 120 < float(np.mean(degs)) < 240  # roughly uniform on [0, 360)


def test_rotate_patch_exact_at_90_and_identity_at_0():
    import torch
    from treeheight.data.dataset import rotate_patch

    x = torch.rand(3, 16, 16)
    assert torch.allclose(rotate_patch(x, 0.0), x, atol=1e-6)
    r = rotate_patch(x, 90.0)
    assert torch.allclose(r, torch.rot90(x, 1, dims=(1, 2)), atol=1e-5) or torch.allclose(r, torch.rot90(x, -1, dims=(1, 2)), atol=1e-5)
    assert rotate_patch(x, 37.0).shape == x.shape


def test_texture_coarsening_in_training_and_evaluation(tmp_path):
    """Journal 500: coarsening off by default (unchanged patches, no rng draw), fixed for an evaluation, random in training;
    both patches get the same factor."""
    from treeheight.data.texture import coarsen

    rel = "instances/p1/t1.pt"
    inst = _instance(plot="p1")
    save_instance(tmp_path / rel, inst)
    pd.DataFrame([{"instance": rel, "split": "test", "plot_id": "p1", "site": "WOOD", "year": 2019, "height_m": 12.5,
                   "altitude_m": 1000, "score": 0.8, "baseline_m": 370, "gsd_m": 0.1}]).to_csv(tmp_path / "index.csv", index=False)
    stored = load_instance(tmp_path / rel)
    plain = PairDataset(tmp_path, split="test")[0]
    assert torch.allclose(plain["patch_a"], stored.patch_a)
    fixed = PairDataset(tmp_path, split="test", texture_fixed=2.5)[0]
    assert torch.allclose(fixed["patch_a"], coarsen(stored.patch_a, 2.5)) and torch.allclose(fixed["patch_b"], coarsen(stored.patch_b, 2.5))
    assert fixed["patch_a"].std() < stored.patch_a.std()
    ds = PairDataset(tmp_path, split="test", augment=True, texture_prob=1.0, texture_max=3.0, seed=1)
    assert ds[0]["patch_a"].std() < stored.patch_a.std()
