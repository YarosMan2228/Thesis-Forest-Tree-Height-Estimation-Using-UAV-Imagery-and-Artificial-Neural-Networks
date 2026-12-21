"""Final own-drone test (journals 600-602): new trees only, rule R-T."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "drone"))
import final_drone_test as fd  # noqa: E402
import own_flight as of  # noqa: E402


def test_tops_near_earlier_labels_are_left_out():
    tops = pd.DataFrame(dict(tree_id=["a", "b", "c"], x=[0.0, 10.0, 2.9], y=[0.0, 0.0, 0.0], h_ref=[5, 6, 7], z_ground=[1, 1, 1]))
    used = pd.DataFrame(dict(x=[0.1], y=[0.0]))
    kept = of.exclude_near(tops, used, radius=3.0)
    assert list(kept.tree_id) == ["b"]          # a at 0.1 m and c at 2.8 m are within 3 m
    assert list(of.exclude_near(tops, None).tree_id) == ["a", "b", "c"]


def _trees(ft_err, k2_err, n=60, seed=1):
    rng = np.random.default_rng(seed)
    h = rng.uniform(5, 25, n)
    return pd.DataFrame(dict(h=h, FT=h + rng.normal(0, ft_err, n), K2=h + rng.normal(0, k2_err, n)))


def test_rule_rt_confirms_a_clearly_better_candidate_and_not_an_equal_one():
    assert fd.rule_rt(_trees(2.0, 6.0), n_boot=2000)["confirmed"]
    t = _trees(3.0, 3.0)
    t["FT"] = t.K2 + 0.001
    assert not fd.rule_rt(t, n_boot=2000)["confirmed"]


def test_candidate_hash_matches_its_passport():
    p = ROOT / fd.CANDIDATE
    if not p.exists():
        pytest.skip("candidate checkpoint not present on this machine")
    assert hashlib.sha256(p.read_bytes()).hexdigest().upper() == fd.CANDIDATE_SHA256
    assert fd.CANDIDATE_SHA256[:8] in (ROOT / "docs" / "frozen_uav_checkpoint_ft_riga.md").read_text(encoding="utf-8")


def test_earlier_labelled_tops_are_found_for_every_series():
    if not all((ROOT / t).exists() and (ROOT / l).exists() for t, l in fd.EARLIER):
        pytest.skip("earlier flight outputs not present")
    used = fd.earlier_labelled_tops([(ROOT / t, ROOT / l) for t, l in fd.EARLIER])
    assert len(used) > 300


def test_a_top_labelled_in_two_series_is_one_tree():
    # s1:a and s2:a sit 0.3 m apart (same ALS top in two windows), s1:b is 5 m away
    p = pd.DataFrame(dict(tree_id=["s1:a", "s1:a", "s2:a", "s1:b"], x=[0.0, 0.0, 0.3, 5.0], y=[0.0] * 4,
                          height_m=[10.0, 10.0, 10.2, 6.0], K2=[8.0, 9.0, 13.0, 6.0], T2R=[8.0] * 4, FT=[9.0] * 4,
                          visual=["crown", "crown", "edge", "crown"]))
    t = fd.trees(p.assign(phys=fd.physical_ids(p)), key="phys").set_index("tree_id")
    assert len(t) == 2
    assert t.loc["s1:a", "K2"] == pytest.approx(10.0)       # mean of all three pairs, not of the two series means
    assert t.loc["s1:a", "h"] == pytest.approx(10.0667, abs=1e-3)
    assert t.loc["s1:a", "visual"] == "edge"                  # 'crown' only if crown in every series
    assert len(fd.trees(p)) == 3                              # by series: the shared top counts twice
