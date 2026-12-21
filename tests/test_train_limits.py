import importlib

import pytest

from treeheight.config import Config


@pytest.mark.parametrize("batches,accumulate,limit", [(0, 1, 0), (1, 2, 0), (4, 2, 1), (4, 0, 0)])
def test_training_rejects_no_optimizer_updates_before_model_load(tmp_path, monkeypatch, batches, accumulate, limit):
    tr = importlib.import_module("treeheight.training.train")
    cfg = Config.from_yaml(None, [f"train.out_dir={tmp_path.as_posix()}", "train.device=cpu",
                                 f"train.accumulate_steps={accumulate}", f"train.max_train_batches={limit}"])
    monkeypatch.setattr(tr, "PairDataset", lambda *a, **kw: [1])
    monkeypatch.setattr(tr, "make_loader", lambda *a, **kw: [None] * batches)

    def no_model(*a, **kw):
        pytest.fail("invalid training must stop before loading a model")

    monkeypatch.setattr(tr, "build_model", no_model)
    with pytest.raises(ValueError, match="accumul|optimizer"):
        tr.train(cfg, log=lambda *a: None)
