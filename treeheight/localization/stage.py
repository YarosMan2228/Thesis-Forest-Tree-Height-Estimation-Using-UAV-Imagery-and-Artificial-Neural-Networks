"""Stage 1 - tree localisation (thesis 4.7.2).

* :class:`DeepForestLocalizer` runs the DeepForest RGB crown detector
  (``weecology/deepforest-tree``, trained on NEON data) on a georeferenced
  tile and returns crown boxes in map coordinates.
* :class:`CsvLocalizer` returns the boxes of the NEON Tree Crowns CSV for a
  tile (these *are* DeepForest predictions, so training/evaluation uses them
  directly without re-running the detector).
Boxes with confidence below ``min_score`` are discarded.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

BOX_COLUMNS = ["x0", "y0", "x1", "y1", "score"]


class TreeLocalizer(Protocol):
    def detect(self, tile_path: str | Path) -> pd.DataFrame: ...


class DeepForestLocalizer:
    def __init__(
        self,
        min_score: float = 0.5,
        patch_size: int = 400,
        patch_overlap: float = 0.05,
        iou_threshold: float = 0.15,
        model_name: str = "weecology/deepforest-tree",
    ):
        try:
            from deepforest import main as df_main
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("DeepForest is not installed: pip install deepforest") from e
        self.model = df_main.deepforest()
        self.model.load_model(model_name=model_name)
        self.min_score = min_score
        self.patch_size = patch_size
        self.patch_overlap = patch_overlap
        self.iou_threshold = iou_threshold

    def detect(self, tile_path: str | Path) -> pd.DataFrame:
        import rasterio

        preds = self.model.predict_tile(
            path=str(tile_path),
            patch_size=self.patch_size,
            patch_overlap=self.patch_overlap,
            iou_threshold=self.iou_threshold,
        )
        if preds is None or len(preds) == 0:
            return pd.DataFrame(columns=BOX_COLUMNS)
        preds = preds[preds["score"] >= self.min_score]
        with rasterio.open(tile_path) as ds:
            t = ds.transform
        # pixel (col,row) -> map coordinates; rows grow downward so ymax -> bottom edge
        x0 = t.c + preds["xmin"] * t.a
        x1 = t.c + preds["xmax"] * t.a
        y1 = t.f + preds["ymin"] * t.e
        y0 = t.f + preds["ymax"] * t.e
        return pd.DataFrame({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "score": preds["score"].to_numpy()}).reset_index(drop=True)


class CsvLocalizer:
    def __init__(self, crowns_csv: str | Path, min_score: float = 0.5, min_height_m: float = 3.0):
        from ..data.crowns import load_crowns_csv

        df = load_crowns_csv(crowns_csv)
        self.df = df[(df["score"] >= min_score) & (df["height_m"] >= min_height_m)].reset_index(drop=True)

    def detect(self, tile_path: str | Path) -> pd.DataFrame:
        from ..data.neon_api import GEO_INDEX_RE

        m = GEO_INDEX_RE.search(Path(tile_path).name)
        sel = self.df if m is None else self.df[self.df["geo_index"] == m.group(1)]
        return sel[BOX_COLUMNS + ["height_m"]].reset_index(drop=True)
