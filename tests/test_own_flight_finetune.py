"""Fine-tuning on the own flights (journal 595): split rule of the leave-one-site-out folds."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "drone"))
import own_flight_finetune as ff  # noqa: E402


def test_held_out_site_keeps_every_label_including_empty_ones():
    assert ff.assign_split("Kipsala", "south", "empty", "Kipsala") == "test"
    assert ff.assign_split("Kipsala", "north", "crown", "Kipsala") == "test"


def test_training_sites_drop_empty_labels_and_use_north_blocks_for_validation():
    assert ff.assign_split("Kronvalda", "south", "empty", "Kipsala") is None
    assert ff.assign_split("Kronvalda", "north", "edge", "Kipsala") == "val"
    assert ff.assign_split("Mezaparks", "centre", "crown", "Kipsala") == "train"


def test_every_site_is_held_out_exactly_once():
    sites = {s for s, _, _ in ff.SERIES.values()}
    assert sorted(ff.FOLDS.values()) == sorted(sites)


def test_final4_uses_all_four_sites_and_has_no_test_split():
    sites = {s for s, _, _ in {**ff.SERIES, **ff.SERIES_UZVARAS}.values()}
    assert sites == {"Kipsala", "Kronvalda", "Mezaparks", "Uzvaras"}
    assert ff.assign_split("Uzvaras", "north", "crown", None) == "val"
    assert ff.assign_split("Uzvaras", "centre", "edge", None) == "train"
    assert ff.assign_split("Uzvaras", "south", "empty", None) is None


def test_final4_refuses_an_existing_model_folder(tmp_path):
    import pytest
    (tmp_path / ff.FINAL4 / "model").mkdir(parents=True)
    with pytest.raises(SystemExit):
        ff.final4(tmp_path)
