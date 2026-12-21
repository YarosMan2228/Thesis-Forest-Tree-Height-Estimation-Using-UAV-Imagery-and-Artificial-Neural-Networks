from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from treeheight.data import drone_dataset as drone
from treeheight.data.instances import load_instance
from treeheight.training.evaluate import aggregate_tree_predictions


def test_repeated_tree_on_different_frames_keeps_both_instances(tmp_path, monkeypatch):
    frames = tmp_path / 'frames'
    frames.mkdir()
    for name in ('a.jpg', 'b.jpg', 'c.jpg'):
        (frames / name).touch()
    labels = pd.DataFrame({
        'frame': ['a.jpg', 'b.jpg'], 'plot': ['p1', 'p1'],
        'tree_id': ['t1', 't1'], 'split': ['test', 'test'],
        'x': [40, 40], 'y': [40, 40], 'x0': [30, 30],
        'y0': [30, 30], 'x1': [50, 50], 'y1': [50, 50],
        'height_m': [12, 12],
    })
    csv = tmp_path / 'labels.csv'
    labels.to_csv(csv, index=False)
    monkeypatch.setattr(drone, 'read_drone_meta', lambda p: SimpleNamespace(lon=0.0, lat=0.0))
    levels = {'a.jpg': 0.2, 'b.jpg': 0.5, 'c.jpg': 0.8}
    monkeypatch.setattr(drone, 'load_rgb', lambda p: np.full((3, 64, 64), levels[p.name], dtype=np.float32))
    monkeypatch.setattr(drone, 'sift_matches', lambda *args: None)
    from treeheight.inference.drone import DronePairGeometry
    geom = DronePairGeometry(direction_xy=(1.0, 0.0), focal_px=100.0, baseline_m=5.0,
                             altitude_m=60.0, source='test', ground_disparity_px=8.0, n_matches=10)
    monkeypatch.setattr(drone, 'solve_pair_geometry', lambda *args: geom)
    monkeypatch.setattr(drone, 'extract_aligned_patch',
                        lambda image, center, angle, scale, size:
                        np.full((3, size, size), image[0, 0, 0], dtype=np.float32))
    out = tmp_path / 'drone'
    idx = drone.build_drone_dataset(frames, csv, out, pair_steps=(1,),
                                    patch_size=32, margin_px=4, log=lambda *args: None)
    assert len(idx) == idx['instance'].nunique() == 2
    assert idx['tree_id'].tolist() == ['t1', 't1']
    assert idx['pair_rank'].tolist() == [0, 1]
    from treeheight.training.evaluate import _load_drone_eval_protocol
    _, selected, _, _ = _load_drone_eval_protocol(out, 'test')
    assert len(selected) == 2
    saved = [load_instance(out / rel) for rel in idx['instance']]
    assert [s.source_a for s in saved] == ['a.jpg', 'b.jpg']
    assert float(saved[0].patch_a.mean()) < float(saved[1].patch_a.mean())
    predictions = idx[['tree_id', 'plot_id', 'site', 'height_m']].copy()
    predictions['height_pred_m'] = [11.0, 13.0]
    trees = aggregate_tree_predictions(predictions)
    assert len(trees) == 1 and trees.iloc[0]['n_pairs'] == 2
    assert trees.iloc[0]['height_pred_m'] == 12.0

    # Once a frozen dataset exists, rebuilding into its root would silently
    # rewrite index.csv and instances underlying the published zero-shot metrics.
    original_index = (out / 'index.csv').read_bytes()
    original_instance = (out / idx.iloc[0]['instance']).read_bytes()
    with pytest.raises(FileExistsError, match='use a new --out path'):
        drone.build_drone_dataset(frames, csv, out, pair_steps=(1,),
                                  patch_size=32, margin_px=4, log=lambda *args: None)
    assert (out / 'index.csv').read_bytes() == original_index
    assert (out / idx.iloc[0]['instance']).read_bytes() == original_instance


@pytest.mark.parametrize(
    ('plots', 'heights', 'message'),
    [(['p1', 'p2'], [12.0, 12.0], 'tree_id belongs to several plots'),
     (['p1', 'p1'], [12.0, 13.0], 'inconsistent height_m for tree_id')],
)
def test_repeated_tree_labels_must_identify_one_measured_tree(tmp_path, plots, heights, message):
    frames = tmp_path / 'frames'
    frames.mkdir()
    for name in ('a.jpg', 'b.jpg', 'c.jpg'):
        (frames / name).touch()
    labels = pd.DataFrame({
        'frame': ['a.jpg', 'b.jpg'], 'plot': plots,
        'tree_id': ['t1', 't1'], 'split': ['test', 'test'],
        'x': [40, 40], 'y': [40, 40], 'height_m': heights,
    })
    csv = tmp_path / 'labels.csv'
    labels.to_csv(csv, index=False)
    out = tmp_path / 'drone'
    with pytest.raises(ValueError, match=message):
        drone.build_drone_dataset(frames, csv, out, pair_steps=(1,), log=lambda *args: None)
    assert not out.exists()
