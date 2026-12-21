"""treeheight.training.multipair.pair_rows: per-pair output rows keep the branch heights of a hybrid (brief 25.09, B.2)."""
import numpy as np
import torch

from treeheight.training.multipair import pair_rows


def test_pair_rows_with_and_without_branch_heights():
    metas = [{"instance": "a", "rank": 0}, {"instance": "a", "rank": 1}]
    comps = {"h_stereo": torch.tensor([10.0, 12.0]), "h_app": torch.tensor([11.0, 13.0])}
    rows = pair_rows(metas, np.array([10.8, 12.8]), np.array([0.5, 0.7]), comps)
    assert rows[1] == {"instance": "a", "rank": 1, "height_pred_m": 12.8, "sigma_m": 0.7, "h_stereo_m": 12.0, "h_app_m": 13.0}
    plain = pair_rows(metas, np.array([1.0, 2.0]))
    assert plain[0] == {"instance": "a", "rank": 0, "height_pred_m": 1.0} and "h_app_m" not in plain[1]
