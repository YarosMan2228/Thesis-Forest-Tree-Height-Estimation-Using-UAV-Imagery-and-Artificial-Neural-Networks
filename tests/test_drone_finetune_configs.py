"""The fine-tuning config of the primary UAV checkpoint T2 (journals 432-433) differs from the config of the checkpoint
frozen first only in the checkpoint it starts from and in its output folder."""
from pathlib import Path

from treeheight.config import Config

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict:
    return Config.from_yaml(ROOT / "configs" / name).to_dict()


def test_t2_finetune_starts_from_the_primary_checkpoint():
    t2 = _load("drone_finetune_t2.yaml")
    assert t2["train"]["init_from"] == "runs/render_hybrid_s0/best.pt"
    assert t2["train"]["out_dir"] == "runs/drone_summer_t2"
    assert t2["model"]["kind"] == "hybrid"
    assert t2["geometry"]["model"] == "perspective"


def test_drone_finetune_uses_the_ground_plane_of_the_pair():
    """Journal 524: the fine-tuning on the own flight measures the stereo height from the ground plane of the pair (z0
    zero), the same ground as the frozen zero-shot (evaluate-drone --z0-mode zero, journal 473)."""
    for name in ("drone_finetune.yaml", "drone_finetune_t2.yaml", "drone_finetune_t2r.yaml"):
        assert _load(name)["geometry"]["z0_mode"] == "zero", name


def test_t2r_finetune_starts_from_t2r_and_differs_from_t2_only_in_init_and_out_dir():
    t2, t2r = _load("drone_finetune_t2.yaml"), _load("drone_finetune_t2r.yaml")  # journal 508: primary model T2-R
    assert t2r["train"]["init_from"] == "runs/render_hybrid_tex_s0/best.pt"
    assert t2r["train"]["out_dir"] == "runs/drone_summer_t2r"
    for section in ("data", "model", "geometry", "loss"):
        assert t2[section] == t2r[section], section
    assert {k: v for k, v in t2["train"].items() if k not in ("init_from", "out_dir")} == \
        {k: v for k, v in t2r["train"].items() if k not in ("init_from", "out_dir")}


def test_t2_finetune_config_differs_only_in_init_and_out_dir():
    old, t2 = _load("drone_finetune.yaml"), _load("drone_finetune_t2.yaml")
    assert old["train"]["init_from"] == "runs/hybrid_multi5_bnfixed_s0/best.pt"
    assert old["train"]["out_dir"] != t2["train"]["out_dir"]
    for section in ("data", "model", "geometry", "loss"):
        assert old[section] == t2[section], section
    rest = {k: v for k, v in old["train"].items() if k not in ("init_from", "out_dir")}
    assert rest == {k: v for k, v in t2["train"].items() if k not in ("init_from", "out_dir")}
