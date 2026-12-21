"""scripts/diagnostics/interpolate_checkpoints.py: weight-space mix of two checkpoints (journal 520)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diagnostics"))
import interpolate_checkpoints as ic  # noqa: E402


def _state(w, counter):
    return {"conv.weight": torch.full((2, 2), float(w)), "bn.running_mean": torch.full((2,), float(w)),
            "bn.num_batches_tracked": torch.tensor(counter, dtype=torch.long)}


def test_mix_is_linear_in_alpha_and_keeps_integer_buffers_of_b():
    a, b = _state(0.0, 5), _state(4.0, 9)
    m = ic.mix_state(a, b, 0.25)
    assert torch.allclose(m["conv.weight"], torch.full((2, 2), 1.0)) and torch.allclose(m["bn.running_mean"], torch.full((2,), 1.0))
    assert m["bn.num_batches_tracked"].item() == 9 and m["bn.num_batches_tracked"].dtype == torch.long
    assert torch.equal(ic.mix_state(a, b, 0.0)["conv.weight"], a["conv.weight"])
    assert torch.equal(ic.mix_state(a, b, 1.0)["conv.weight"], b["conv.weight"])


def test_mix_refuses_different_models_and_bad_alpha():
    a = _state(0.0, 1)
    with pytest.raises(ValueError):
        ic.mix_state(a, {**a, "extra": torch.zeros(1)}, 0.5)
    with pytest.raises(ValueError):
        ic.mix_state(a, {**a, "conv.weight": torch.zeros(3, 3)}, 0.5)
    with pytest.raises(ValueError):
        ic.mix_state(a, a, 1.5)


def test_main_writes_a_loadable_checkpoint_with_provenance_and_never_overwrites(tmp_path):
    for name, w in (("a", 0.0), ("b", 2.0)):
        torch.save({"model": _state(w, 3), "config": {"model": {"kind": "hybrid"}}, "epoch": 1}, tmp_path / f"{name}.pt")
    out = tmp_path / "mix"
    args = ["--a", str(tmp_path / "a.pt"), "--b", str(tmp_path / "b.pt"), "--alpha", "0.5", "--out", str(out)]
    ic.main(args)
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(ck["model"]["conv.weight"], torch.full((2, 2), 1.0))
    assert ck["config"] == {"model": {"kind": "hybrid"}} and ck["extra"]["wise_ft"]["alpha"] == 0.5
    assert len(ck["extra"]["wise_ft"]["a"]["sha256"]) == 64
    with pytest.raises(SystemExit):
        ic.main(args)
