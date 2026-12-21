"""Journal 681: class weights, config overrides and the rule R-H of the height-loss fine-tuning experiment."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "drone"))
import height_loss_681 as hl  # noqa: E402

from treeheight.config import Config  # noqa: E402
from treeheight.losses.berhu import height_bin_weights  # noqa: E402


def test_class_weights_are_balanced_and_use_the_class_edges_of_the_loss():
    h = [5.0] * 10 + [10.0] * 10 + [12.0] * 40 + [18.0] * 20 + [25.0] * 20      # 10.0 m belongs to the class 3-10 m
    w = hl.class_weights(h)
    assert w == [1.25, 0.625, 1.25, 1.25]
    got = height_bin_weights(torch.tensor([10.0, 10.1, 15.0, 20.0, 20.1]), hl.BINS, w)
    assert got.tolist() == [1.25, 0.625, 0.625, 1.25, 1.25]


def test_overrides_are_accepted_by_the_config(tmp_path):
    pd.DataFrame({"split": ["train"] * 4 + ["val"], "height_m": [5.0, 12.0, 18.0, 25.0, 30.0]}).to_csv(tmp_path / "index.csv", index=False)
    cfg = Config.from_yaml(ROOT / "configs/drone_finetune_t2r.yaml", hl.overrides("W", tmp_path))
    assert tuple(cfg.loss.height_weight_bins) == hl.BINS and tuple(cfg.loss.height_weights) == (1.0, 1.0, 1.0, 1.0)
    assert cfg.loss.log_height_loss is False
    cfg = Config.from_yaml(ROOT / "configs/drone_finetune_t2r.yaml", hl.overrides("L", tmp_path))
    assert cfg.loss.log_height_loss is True and tuple(cfg.loss.height_weight_bins) == ()


def _trees(low_new, tall_new):
    rng = np.random.default_rng(0)
    h = np.r_[np.full(60, 6.0), np.full(60, 25.0)]
    ctrl = h + np.r_[np.full(60, 7.0), np.full(60, -2.0)] + rng.normal(0, 0.5, 120)
    new = h + np.r_[np.full(60, low_new), np.full(60, tall_new)] + rng.normal(0, 0.5, 120)
    return pd.DataFrame({"h": h, "CTRL": ctrl, "NEW": new})


def test_rule_accepts_a_gain_on_low_trees_without_harm():
    r = hl.rule_h(_trees(4.0, -2.0), "NEW", "CTRL")
    assert r["a_low"] and r["b_all"] and r["c_tall"] and r["accepted"]


def test_rule_rejects_when_tall_trees_pay_for_the_low_ones():
    r = hl.rule_h(_trees(4.0, -6.0), "NEW", "CTRL")
    assert r["a_low"] and not r["c_tall"] and not r["accepted"]


def test_rule_rejects_without_a_gain_on_low_trees():
    r = hl.rule_h(_trees(6.9, -2.0), "NEW", "CTRL")
    assert not r["a_low"] and not r["accepted"]
