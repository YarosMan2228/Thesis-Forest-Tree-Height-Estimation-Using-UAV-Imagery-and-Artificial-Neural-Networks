"""DeepForest gets the frame as RGB (journal 443): its 2.1 docstring says BGR, but its file reader gives RGB, and on a
200 m HARV window a BGR array found 133 instead of 1192 crowns (score >= 0.3)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("deepforest")
from PIL import Image  # noqa: E402

from treeheight.inference import drone  # noqa: E402


class _FakeDeepForest:
    seen = []

    def load_model(self, model_name):
        self.model_name = model_name

    def predict_tile(self, image=None, patch_size=None, patch_overlap=None):
        _FakeDeepForest.seen.append(image)
        return pd.DataFrame({"xmin": [10.0], "ymin": [20.0], "xmax": [30.0], "ymax": [40.0], "score": [0.9]})


def test_deepforest_receives_rgb(tmp_path, monkeypatch):
    from deepforest import main as df_main

    monkeypatch.setattr(df_main, "deepforest", _FakeDeepForest)
    img = np.zeros((64, 96, 3), np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = 200, 120, 40  # R, G, B
    Image.fromarray(img).save(tmp_path / "frame.png")
    _FakeDeepForest.seen.clear()
    boxes = drone.detect_crowns_deepforest(tmp_path / "frame.png", downscale=2.0)
    seen = _FakeDeepForest.seen[0]
    assert seen.shape == (32, 48, 3) and seen.flags["C_CONTIGUOUS"]
    assert tuple(int(v) for v in seen[5, 5]) == (200, 120, 40)
    assert boxes.iloc[0].tolist() == [20.0, 40.0, 60.0, 80.0, 0.9]  # boxes scaled back to the full frame
