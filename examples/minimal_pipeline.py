"""Minimal, linear version of the whole method in one file (thesis appendix / study copy).

It uses only the four building blocks of the thesis and nothing else:
    1. a pair of 256 x 256 RGB patches of the same tree from two overlapping frames,
    2. the joint flow + disparity network (shared RAFT encoder, two heads),
    3. the geometry  disparity -> height above ground,  h = z1 - z0,
    4. the loss  BerHu(h, lidar height) + 0.1 * photometric(flow).

Run (after `treeheight synthetic` or `treeheight build-dataset`):
    .venv\\Scripts\\python examples/minimal_pipeline.py --root data/neon_harv --steps 20 --device cpu
The full system in `treeheight/` adds data download, dataset building, logging, checkpoints, evaluation and
the demo; the mathematics is exactly what is written below.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from treeheight.data.instances import load_instance
from treeheight.geometry.calib import ScaleCalibration
from treeheight.geometry.height import tree_height
from treeheight.losses.berhu import berhu_loss
from treeheight.losses.photometric import photometric_loss
from treeheight.models.joint import JointFlowDisparityNet


def load_batch(root: Path, index: pd.DataFrame, rows, device):
    """Read a few instances from disk and stack them into one batch."""
    batch = {"patch_a": [], "patch_b": [], "height_m": [], "bbox_px": [], "baseline_m": [], "offset_px": []}
    for i in rows:
        inst = load_instance(root / index.iloc[i]["instance"])
        batch["patch_a"].append(inst.patch_a)                         # (3,256,256) float in [0,1]
        batch["patch_b"].append(inst.patch_b)                         # same tree, other flight line
        batch["height_m"].append(torch.tensor(inst.height_m))         # lidar label, metres
        batch["bbox_px"].append(torch.tensor(inst.bbox_px))           # crown box in patch A, pixels
        batch["baseline_m"].append(torch.tensor(inst.baseline_m))     # distance between the two camera positions
        batch["offset_px"].append(torch.tensor(inst.disp_offset_px))  # pre-shift of the patch-B window
    return {k: torch.stack(v).to(device) for k, v in batch.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/neon_harv")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    root = Path(args.root)
    index = pd.read_csv(root / "index.csv")
    train_rows = index.index[index["split"] == "train"].tolist()
    val_rows = index.index[index["split"] == "val"].tolist()[:32]

    # --- 2. the network: RAFT encoder + flow head (pre-trained on FlyingThings3D) + 1-D disparity head
    net = JointFlowDisparityNet(variant="large", pretrained="C_T_V2", iters_flow=6, iters_disp=8).to(device)

    # --- 3. the geometry: NEON frames are orthorectified onto the terrain model, GSD 0.1 m, altitude 1000 m
    calib = ScaleCalibration(model="ortho_dtm", altitude_m=1000.0, gsd_m=0.1, baseline_m=400.0)

    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-5)
    g = torch.Generator().manual_seed(0)

    for step in range(args.steps):
        # a mini-batch of trees
        rows = torch.randperm(len(train_rows), generator=g)[: args.batch].tolist()
        batch = load_batch(root, index, [train_rows[r] for r in rows], device)

        # forward: lists of flow maps (B,2,256,256) and disparity maps (B,1,256,256), one per GRU iteration
        out = net(batch["patch_a"], batch["patch_b"])

        # --- 4a. main loss: for every disparity iteration, disparity -> height map -> z1 (99th percentile in the
        #         crown box), z0 = 0 (terrain plane), h = z1 - z0, compared with the lidar height by BerHu
        loss_height = 0.0
        n = len(out["disp"])
        weights = [0.8 ** (n - 1 - i) for i in range(n)]
        for w, disp in zip(weights, out["disp"]):
            h, z1, z0 = tree_height(
                disp, batch["bbox_px"], calib, z0_mode="zero",
                baseline_m=batch["baseline_m"], offset_px=batch["offset_px"],
            )
            loss_height = loss_height + w / sum(weights) * berhu_loss(h, batch["height_m"])

        # --- 4b. auxiliary loss: patch B warped by the predicted flow must look like patch A (no labels needed)
        loss_flow = sum(
            w / sum(weights) * photometric_loss(batch["patch_a"], batch["patch_b"], flow)
            for w, flow in zip(weights, out["flow"])
        )
        loss = loss_height + 0.1 * loss_flow

        # backward pass and weight update
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        print(f"step {step + 1:3d}  loss {loss.item():.3f}  (height {float(loss_height):.3f}, flow {float(loss_flow):.3f})  h_pred {h[0].item():.1f} m  label {batch['height_m'][0].item():.1f} m")

    # --- inference on a few validation trees: only the last disparity iteration is used
    net.eval()
    errors = []
    with torch.no_grad():
        for start in range(0, len(val_rows), args.batch):
            batch = load_batch(root, index, val_rows[start : start + args.batch], device)
            disp = net(batch["patch_a"], batch["patch_b"])["disp"][-1]
            h, _, _ = tree_height(disp, batch["bbox_px"], calib, z0_mode="zero", baseline_m=batch["baseline_m"], offset_px=batch["offset_px"])
            errors.append(h - batch["height_m"])
    err = torch.cat(errors)
    print(f"validation on {len(err)} trees: RMSE {err.pow(2).mean().sqrt():.2f} m, bias {err.mean():+.2f} m")


if __name__ == "__main__":
    main()
