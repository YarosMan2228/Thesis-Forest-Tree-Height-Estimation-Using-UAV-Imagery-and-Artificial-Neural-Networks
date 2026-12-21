"""End-to-end inference: frames + crown boxes -> individual tree heights (no lidar at test time)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..training.amp import amp_settings

from ..config import Config
from ..data.frames import raster_info
from ..data.patches import align_pair_to_baseline, bbox_utm_to_patch_px, close_raster_cache, read_patch
from ..geometry import ScaleCalibration, height_map_from_disparity, tree_height
from ..training.checkpoint import model_from_checkpoint
from ..utils.seed import resolve_device


class TreeHeightPipeline:
    def __init__(self, model, cfg: Config, device="auto", iters: tuple[int, int] | None = None):
        self.device = resolve_device(device) if isinstance(device, str) else device
        self.model = model.to(self.device).eval()
        self.cfg = cfg
        self.calib = ScaleCalibration.from_config(cfg.geometry)
        self.iters = iters

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto", overrides: list[str] | None = None, iters=None):
        dev = resolve_device(device)
        model, cfg, _ = model_from_checkpoint(path, dev, overrides)
        return cls(model, cfg, dev, iters)

    # -------------------------------------------------------------- tensors
    @torch.no_grad()
    def predict_batch(
        self, patch_a, patch_b, bbox_px, altitude_m=None, baseline_m=None, gsd_m=None, crown_mask=None, disp_offset_px=None
    ) -> dict:
        a = torch.as_tensor(patch_a, dtype=torch.float32, device=self.device)
        b = torch.as_tensor(patch_b, dtype=torch.float32, device=self.device)
        if a.dim() == 3:
            a, b = a[None], b[None]
        bbox = torch.as_tensor(np.asarray(bbox_px, dtype=np.float32), device=self.device).view(-1, 4)
        kwargs = {} if self.iters is None else {"iters_flow": self.iters[0], "iters_disp": self.iters[1]}
        if getattr(self.model, "kind", "") == "single":
            kwargs = {}
        use_amp, amp_dtype = amp_settings(self.device, bool(self.cfg.train.amp))
        g = self.cfg.geometry
        t = lambda v: None if v is None else torch.as_tensor(np.asarray(v, dtype=np.float32), device=self.device)  # noqa: E731
        calib_kw = {"altitude_m": t(altitude_m), "baseline_m": t(baseline_m), "gsd_m": t(gsd_m), "offset_px": t(disp_offset_px)}
        if getattr(self.model, "kind", "") == "hybrid":
            # per-pair calibration for the appearance-based disparity start (A1); without it the pre-shift is unknown
            kwargs["batch"] = {k: v for k, v in
                               {"altitude_m": calib_kw["altitude_m"], "baseline_m": calib_kw["baseline_m"],
                                "gsd_m": calib_kw["gsd_m"], "disp_offset_px": calib_kw["offset_px"]}.items() if v is not None}
        with torch.autocast(self.device.type, dtype=amp_dtype, enabled=use_amp):
            out = self.model(a, b, **kwargs)
        if getattr(self.model, "kind", "") == "single":
            height = out["height"].float().cpu().numpy()
            # Match SingleImageLoss's scalar outputs; no spatial stereo measurements exist.
            return {"height": height, "z1": height, "z0": np.zeros_like(height),
                    "disp": None, "flow": None, "height_map": None}
        disp = out["disp"][-1].float()
        flow = out["flow"][-1].float() if out["flow"] else None
        h, z1, z0 = tree_height(
            disp,
            bbox,
            self.calib,
            z1_region=g.z1_region,
            top_fraction=g.top_fraction,
            top_percentile=g.top_percentile,
            ring_px=g.ring_px,
            crown_mask=None if crown_mask is None else torch.as_tensor(crown_mask, device=self.device),
            z0_mode=getattr(g, "z0_mode", "ring_median"),
            ring_percentile=getattr(g, "ring_percentile", 10.0),
            **calib_kw,
        )
        hmap = height_map_from_disparity(disp, self.calib, **calib_kw)
        res = {
            "height": h.cpu().numpy(),
            "z1": z1.cpu().numpy(),
            "z0": z0.cpu().numpy(),
            "disp": disp.cpu().numpy(),
            "flow": None if flow is None else flow.cpu().numpy(),
            "height_map": hmap.cpu().numpy(),
        }
        if out.get("fuse") is not None:
            # hybrid: the height is the gate's fusion of the two branches, as in HybridLoss and evaluate-drone; before
            # journal 448 the stereo branch alone was returned here (predict-drone, the demo and the site app)
            h_app = out["height"].float()
            h_final, alpha = out["fuse"](h.float(), h_app, out["app_feat"].float())
            res.update({"height": h_final.float().cpu().numpy(), "height_stereo": h.cpu().numpy(),
                        "height_app": h_app.cpu().numpy(), "alpha": alpha.float().cpu().numpy()})
        return res

    # --------------------------------------------------------------- frames
    def run_frames(
        self,
        frame_a: str | Path,
        frame_b: str | Path,
        crowns: pd.DataFrame,
        altitude_m: float | None = None,
        batch_size: int = 8,
    ) -> pd.DataFrame:
        """``crowns`` needs UTM columns x0,y0,x1,y1 (+ optional score). Returns crowns with height_pred_m."""
        fa = raster_info(frame_a)
        fb = raster_info(frame_b)
        gsd = fa.gsd
        size = self.cfg.data.patch_size
        altitude = float(altitude_m if altitude_m is not None else self.cfg.geometry.altitude_m)
        bvec_utm = (fb.nadir_x - fa.nadir_x, fb.nadir_y - fa.nadir_y)
        baseline = float(np.hypot(*bvec_utm))
        if baseline <= 0:
            raise ValueError("frames A and B have the same nadir: no baseline")
        from ..data.build import calib_offset_px

        d0 = calib_offset_px(self.cfg.geometry, altitude, baseline, gsd)
        shift = (bvec_utm[0] / baseline * d0 * gsd, bvec_utm[1] / baseline * d0 * gsd)
        results = []
        buf_a, buf_b, buf_box, buf_idx = [], [], [], []

        def flush():
            if not buf_a:
                return
            n = len(buf_a)
            pred = self.predict_batch(
                np.stack(buf_a), np.stack(buf_b), np.stack(buf_box),
                altitude_m=[altitude] * n, baseline_m=[baseline] * n, gsd_m=[gsd] * n, disp_offset_px=[d0] * n,
            )
            for j, idx in enumerate(buf_idx):
                results.append({"idx": idx, "height_pred_m": float(pred["height"][j]), "z1": float(pred["z1"][j]), "z0": float(pred["z0"][j])})
            buf_a.clear(), buf_b.clear(), buf_box.clear(), buf_idx.clear()

        for idx, r in crowns.reset_index(drop=True).iterrows():
            cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
            pa = read_patch(fa.path, cx, cy, size)
            pb = read_patch(fb.path, cx - shift[0], cy - shift[1], size)
            bbox = bbox_utm_to_patch_px((r.x0, r.y0, r.x1, r.y1), cx, cy, gsd, size)
            if self.cfg.data.align_baseline_to_x:
                pa, pb, bbox, _, _, _ = align_pair_to_baseline(pa, pb, bbox, (bvec_utm[0], -bvec_utm[1]))
            buf_a.append(pa), buf_b.append(pb), buf_box.append(np.asarray(bbox, dtype=np.float32)), buf_idx.append(idx)
            if len(buf_a) >= batch_size:
                flush()
        flush()
        close_raster_cache()
        res = pd.DataFrame(results).set_index("idx").sort_index()
        out = crowns.reset_index(drop=True).join(res)
        out["baseline_m"] = baseline
        out["disp_offset_px"] = d0
        out["frame_a"], out["frame_b"] = fa.name, fb.name
        return out
