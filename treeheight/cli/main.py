"""Command line interface:  python -m treeheight <command> [...]   (or ``treeheight`` after pip install -e .)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cfg_from_args(args):
    from ..config import Config

    return Config.from_yaml(args.config, args.set)


def cmd_synthetic(args):
    from ..data.synthetic import SyntheticParams, build_synthetic_dataset
    from ..geometry import ScaleCalibration

    params = SyntheticParams(scene_px=args.scene_px, patch_size=args.patch_size, ray_steps=args.ray_steps, baseline_angle_deg=args.baseline_angle)
    calib = ScaleCalibration(altitude_m=args.altitude, gsd_m=args.gsd, baseline_m=args.baseline)
    index = build_synthetic_dataset(
        args.root, n_scenes=args.scenes, seed=args.seed, params=params, calib=calib, offset_height_m=args.offset_height,
        rotate_to_baseline=args.rotate,
    )
    print(f"wrote {len(index)} instances to {args.root}")
    print(index["split"].value_counts().to_string())


def cmd_download_neon(args):
    from tqdm import tqdm as _tqdm

    from ..data.neon_api import NeonClient, download_crowns_csv

    _tqdm.monitor_interval = 0  # no tqdm monitor thread (it deadlocked once behind stalled GDAL threads)

    out = Path(args.out)
    if not args.skip_crowns:
        p = download_crowns_csv(args.site, args.year, out / "crowns")
        print(f"crowns csv: {p}")
    client = NeonClient(token=args.token)
    months = [m for m in client.available_months(args.products[0], args.site) if m.startswith(str(args.year))]
    if not months:
        sys.exit(f"no {args.products[0]} data for {args.site} {args.year}")
    month = args.month or months[0]
    tiles = set(args.tiles) if args.tiles else None
    if args.plan:
        plan = json.load(open(args.plan, encoding="utf-8"))
        if args.site not in plan:
            sys.exit(f"{args.site} not in {args.plan}")
        tiles = set(plan[args.site]["tiles"])
        print(f"tiles from plan: {sorted(tiles)}")
    for code in args.products:
        if code.startswith("DP1.") and tiles:
            # L1 frames carry no tile id: index their footprints remotely and keep the ones over the tiles
            from ..data.frames import frames_intersecting_tiles

            index_csv = out / "frame_index" / f"{args.site}_{month}_{code}.csv"
            index = client.build_remote_frame_index(code, args.site, month, index_csv, pattern=args.pattern, workers=args.workers)
            wanted = frames_intersecting_tiles(index, tiles, margin_m=args.margin)
            print(f"{code}: {len(wanted)} of {len(index)} frames intersect the {len(tiles)} tiles ({wanted['size'].sum() / 1e9:.1f} GB)")
            names = set(wanted["name"])
            files = [f for f in client.list_files(code, args.site, month) if f["name"] in names]
            if args.max_files:
                files = files[: args.max_files]
            dest = out / "frames" / code / args.site / month
            from tqdm import tqdm

            paths = [client.download(f["url"], dest / f["name"], expected_size=f["size"] or None) for f in tqdm(files, desc=code, unit="file")]
            print(f"{code}: {len(paths)} frames -> {dest}")
            continue
        files = client.download_product(code, args.site, month, out / "frames", pattern=args.pattern, geo_indices=tiles, max_files=args.max_files)
        print(f"{code}: {len(files)} files")


def cmd_select_sites(args):
    import pandas as pd

    from ..data.neon_api import NeonClient
    from ..data.site_selection import select_sites, summarize_crowns, summarize_crowns_remote

    if args.remote:
        from ..data.crowns import list_crowns_files

        files = list_crowns_files()
        if args.sites:
            files = [f for f in files if f["site"] in set(args.sites)]
        rows = []
        failed = []
        cache = Path(args.cache) if args.cache else None
        cached = pd.read_csv(cache) if cache and cache.exists() else pd.DataFrame()
        local_dir = Path(args.local_dir) if args.local_dir else None
        for f in sorted(files, key=lambda d: d["size"]):
            if len(cached) and ((cached["site"] == f["site"]) & (cached["year"] == f["year"])).any():
                rows.append(cached[(cached["site"] == f["site"]) & (cached["year"] == f["year"])].iloc[0].to_dict())
                continue
            local = local_dir / f["name"] if local_dir and (local_dir / f["name"]).exists() else None
            print(f"{'reading' if local else 'streaming'} {f['name']} ({f['size'] / 1e6:.0f} MB) ...", flush=True)
            try:
                rows.append(
                    summarize_crowns_remote(
                        f["site"], f["year"], args.min_score, args.min_height, args.max_height, log=lambda m: None, local_path=local
                    )
                )
            except Exception as e:  # keep going; the site can be re-run later with --cache
                print(f"  FAILED {f['name']}: {e}", flush=True)
                failed.append(f["name"])
                continue
            if cache:
                pd.DataFrame(rows).to_csv(cache, index=False)
        summary = pd.DataFrame(rows)
        if failed:
            print(f"failed sites (re-run with --cache to retry): {failed}")
    else:
        summary = summarize_crowns(args.crowns, args.min_score, args.min_height, args.max_height)
    client = NeonClient() if args.check_availability else None
    table = select_sites(summary, client, args.min_crowns, (args.mean_height_min, args.mean_height_max))
    with __import__("pandas").option_context("display.width", 200, "display.max_columns", 30):
        print(table.to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)


def cmd_build_dataset(args):
    from ..data.build import build_dataset

    cfg = _cfg_from_args(args)
    alt = json.loads(args.altitude_by_site) if args.altitude_by_site else None
    alt_frame = None
    if args.altitude_by_frame:  # CSV with columns name and H (H_frame_m or altitude_m), brief 25.09 B.1
        import pandas as _pd

        tab = _pd.read_csv(args.altitude_by_frame)
        col = "H_frame_m" if "H_frame_m" in tab.columns else "altitude_m"
        tab = tab.dropna(subset=[col])
        alt_frame = dict(zip(tab["name"].astype(str), tab[col].astype(float)))
        print(f"per-frame flight height for {len(alt_frame)} frames from {args.altitude_by_frame} ({col})")
    geo_indices = set(args.tiles) if args.tiles else None
    if args.plan:
        plan = json.load(open(args.plan, encoding="utf-8"))
        geo_indices = {t for s in (args.plan_sites or plan.keys()) for t in plan[s]["tiles"]}
        print(f"tiles from plan: {len(geo_indices)}")
    index = build_dataset(
        args.crowns,
        args.frames,
        args.out,
        cfg.data,
        cfg.geometry,
        altitude_by_site=alt,
        altitude_by_frame=alt_frame,
        render=args.render,
        render_device=args.render_device,
        virtual_flight_cfg=json.loads(args.virtual_flight) if args.virtual_flight else None,
        limit_per_tile=args.limit_per_tile,
        max_instances=args.max_instances,
        force_test_plots=args.force_test,
        nadir_csv=args.nadir_csv,
        split_manifest=args.split_manifest,
        geo_indices=geo_indices,
        chm_sources=args.chm,
    )
    print(f"saved {len(index)} instances to {args.out}")
    if len(index):
        print(index["split"].value_counts().to_string())
    print(open(Path(args.out) / "build_stats.json", encoding="utf-8").read())


def cmd_build_drone_dataset(args):
    """Instances from a drone flight + measured heights (labels.csv from the demo app's Annotate tab)."""
    from ..data.drone_dataset import build_drone_dataset

    index = build_drone_dataset(
        args.frames, args.labels, args.out, patch_size=args.patch_size, offset_height_m=args.offset_height,
        pair_steps=tuple(args.pair_steps), altitude_m=args.altitude, focal_px=args.focal_px, target_gsd_m=args.target_gsd,
        align=args.align, camera=args.camera, altitude_by_frame=args.altitude_by_frame, allow_baro=args.allow_baro,
    )
    if len(index):
        print(index["split"].value_counts().to_string())


def cmd_lgia_reference(args):
    """Reference heights of the labelled UAV trees from the LĢIA lidar (D2, journals 416, 418): CHM 1 m, scan year, ray to
    the DSM from the posed frame, P99 of the CHM in the projected crown box, NEON flags."""
    from ..data.lgia import lgia_reference

    ref = lgia_reference(args.labels, args.poses, args.out, las=args.las, dsm=args.dsm, dtm=args.dtm, scan_year=args.scan_year,
                         camera=args.camera, res=args.res, crs=args.crs)
    cols = [c for c in ("frame", "tree_id", "status", "ref_lgia_m", "max_lgia_m", "top_kind", "taller_neighbour", "hole_in_box") if c in ref.columns]
    print(ref[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def cmd_drone_scale(args):
    """Flight height per frame without ground markers: taped distance between two ground objects (S2) with the ground-plane
    normal of the pair, barometer as a check (S3), constant height within a series (journal 412)."""
    from ..inference.scale import drone_scale

    res = drone_scale(args.frames, args.out, camera=args.camera, tape_csv=args.tape, flight_log_csv=args.flight_log,
                      points_dir=args.points_dir, dtm=args.dtm, ground_z=args.ground_z, focal_px=args.focal_px, normal=args.normal)
    cols = [c for c in ("frame", "series", "H_m", "scale_source", "numeric", "closure", "reason", "baro_ratio", "baro_flag") if c in res.columns]
    print(res[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def cmd_train(args):
    from ..training import train

    cfg = _cfg_from_args(args)
    result = train(cfg)
    print(f"best val RMSE = {result['best_rmse']:.3f} m  ({result['out_dir']})")


def cmd_evaluate(args):
    from ..training import evaluate_checkpoint

    out_dir = args.out or str(Path(args.checkpoint).parent / "eval")
    metrics, _ = evaluate_checkpoint(args.checkpoint, args.split, out_dir, args.set, args.device, args.max_batches)
    print(json.dumps(metrics, indent=2, default=float))


def cmd_evaluate_drone(args):
    """Frozen zero-shot evaluation on the own UAV dataset using its perspective geometry."""
    from ..training.evaluate import evaluate_drone_checkpoint

    out_dir = args.out or str(Path(args.checkpoint).parent / "eval_drone_zero_shot")
    metrics, _ = evaluate_drone_checkpoint(
        args.checkpoint,
        data_root=args.data,
        split=args.split,
        out_dir=out_dir,
        device=args.device,
        max_batches=args.max_batches,
        batch_size=args.batch_size,
        z0_mode=args.z0_mode,
    )
    print(json.dumps(metrics, indent=2, default=float))


def _new_report_dir(path) -> Path:
    """Decision reports are written once: refuse a non-empty folder (same protection as the frozen zero-shot)."""
    out = Path(path)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} already contains a report; use a new --out path to keep the original one")
    return out


def _input_provenance(paths: dict) -> dict:
    import hashlib

    return {k: {"path": str(p), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()} for k, p in paths.items()}


def cmd_calibrate_drone(args):
    """Method 4 on the own flight (journal 298/365): offset from the train trees, val guard, held-out test."""
    import pandas as pd

    from ..training.uav_protocol import method4_uav

    out = _new_report_dir(args.out)
    summary, table, trees = method4_uav(pd.read_csv(args.train), pd.read_csv(args.val), pd.read_csv(args.test), args.bootstrap, args.seed)
    summary["inputs"] = _input_provenance({"train": args.train, "val": args.val, "test": args.test})
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "method4_uav.csv", index=False)
    trees.to_csv(out / "test_predictions_method4.csv", index=False)
    (out / "method4_uav.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    lines = [
        "# Method 4 on the own UAV flight (tree level)", "",
        f"- field-label offset from {summary['n_calibration_trees']} train trees: **{summary['delta_field_m']:+.3f} m**",
        f"- stereo-proxy offset: {summary['delta_stereo_proxy_m']:+.3f} m (diagnostic only)",
        f"- val guard passed: **{summary['val_guard_pass']}**; accepted by the pre-registered rule: **{summary['accept']}**", "",
        "| split | variant | trees | delta, m | app RMSE | app bias | fused RMSE | fused bias |", "|:--|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for r in table.itertuples():
        lines.append(f"| {r.split} | {r.variant} | {r.n_trees} | {r.delta_m:+.3f} | {r.app_rmse_m:.3f} | {r.app_bias_m:+.3f} | "
                     f"{r.fused_rmse_m:.3f} | {r.fused_bias_m:+.3f} |")
    lo, hi = summary["test_improvement_ci95_m"]
    lines += ["", f"Test fused RMSE improvement {summary['test_rmse_improvement_m']:+.3f} m, paired bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}] m.",
              "", f"Rule: {summary['rule']}."]
    (out / "method4_uav.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_compare_drone(args):
    """§0а decision rule: candidate (fine-tune / calibration) vs the frozen zero-shot on the same held-out trees."""
    import pandas as pd

    from ..training.uav_protocol import compare_tree_predictions

    out = _new_report_dir(args.out)
    res = compare_tree_predictions(pd.read_csv(args.baseline), pd.read_csv(args.candidate), args.bootstrap, args.seed)
    res["inputs"] = _input_provenance({"baseline": args.baseline, "candidate": args.candidate})
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare_drone.json").write_text(json.dumps(res, indent=2, default=float) + "\n", encoding="utf-8")
    lo, hi = res["improvement_ci95_m"]
    lines = [
        "# Candidate vs frozen zero-shot on the same held-out trees", "",
        f"- trees: {res['n_trees']}; RMSE {res['rmse_baseline_m']:.3f} -> {res['rmse_candidate_m']:.3f} m, "
        f"improvement {res['rmse_improvement_m']:+.3f} m, paired bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}] m",
        f"- bias {res['bias_baseline_m']:+.3f} -> {res['bias_candidate_m']:+.3f} m; height bins checked (n >= 10): {res['n_bins_checked']}",
        f"- conditions: " + ", ".join(f"{k}={v}" for k, v in res["conditions"].items()),
        f"- **accepted: {res['accept']}**", "",
        "| height bin | n | RMSE baseline | RMSE candidate | worsening | checked |", "|:--|--:|--:|--:|--:|:--|",
    ]
    for r in res["height_bins"]:
        lines.append(f"| {r['height_bin']} | {r['n']} | {r['rmse_baseline_m']:.3f} | {r['rmse_candidate_m']:.3f} | {r['worsening_m']:+.3f} | {r['checked']} |")
    lines += ["", f"Rule: {res['rule']}."]
    (out / "compare_drone.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def cmd_evaluate_multipair(args):
    """Test-time averaging over several stereo pairs of every tree (re-selected from the raw frames)."""
    from ..training.multipair import evaluate_multipair

    alt = json.loads(args.altitude_by_site) if args.altitude_by_site else None
    out = args.out or str(Path(args.checkpoint).parent / "eval_multipair")
    evaluate_multipair(
        args.checkpoint, args.crowns, args.frames, out, k=args.pairs, n_anchors=args.anchors, split=args.split,
        overrides=args.set, device=args.device, batch_size=args.batch_size, limit=args.limit, altitude_by_site=alt,
        nadir_csv=args.nadir_csv, baseline_window=tuple(args.baseline_window) if args.baseline_window else None,
    )
    print(f"written to {out}")


def cmd_evaluate_classical(args):
    """SGBM dense-stereo baseline on the same patch pairs (no training)."""
    from ..data import PairDataset
    from ..geometry import ScaleCalibration
    from ..models.classical import classical_heights
    from ..training.evaluate import per_group_metrics
    from ..training.metrics import regression_metrics

    cfg = _cfg_from_args(args)
    ds = PairDataset(cfg.data.root, cfg.data.index_csv, args.split, augment=False)
    calib = ScaleCalibration.from_config(cfg.geometry)
    preds = classical_heights(ds, cfg.geometry, calib, limit=args.limit, min_disp=args.min_disp, num_disp=args.num_disp, block=args.block, log=print)
    m = regression_metrics(preds["height_pred_m"], preds["height_m"])
    m["ms_per_tree"] = 1000 * preds.attrs.get("seconds_per_tree", float("nan"))
    m["mean_valid_frac"] = float(preds["valid_frac"].mean())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / f"{args.split}_predictions.csv", index=False)
    report = {"overall": m, "per_plot": per_group_metrics(preds, "plot_id").to_dict(orient="records")}
    with open(out / f"{args.split}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    from ..utils.viz import plot_evaluation

    plot_evaluation(preds, out, prefix=args.split)
    (out / "config.yaml").write_text(cfg.to_dict().__repr__(), encoding="utf-8") if False else cfg.save(out / "config.yaml")
    print(json.dumps(m, indent=2, default=float))


def cmd_predict(args):
    import pandas as pd

    from ..inference import TreeHeightPipeline

    pipe = TreeHeightPipeline.from_checkpoint(args.checkpoint, args.device, args.set)
    if args.crowns:
        from ..localization import CsvLocalizer

        crowns = CsvLocalizer(args.crowns, args.min_score).detect(args.frame_a)
    else:
        from ..localization import DeepForestLocalizer

        crowns = DeepForestLocalizer(min_score=args.min_score).detect(args.frame_a)
    if len(crowns) == 0:
        sys.exit("no crowns found")
    out = pipe.run_frames(args.frame_a, args.frame_b, crowns, args.altitude, args.batch_size)
    out.to_csv(args.out, index=False)
    print(out.head(20).to_string())
    print(f"{len(out)} trees -> {args.out}")


def cmd_label_stats(args):
    """Label-only chapter-5 material: distributions, tile split manifest, download plan, allometry baseline."""
    import pandas as pd

    from ..data.label_stats import allometry_baseline, compute_label_stats, make_download_plan, make_split_manifest, plot_label_stats

    out_dir = Path(args.out)
    if args.reuse and (out_dir / "tiles.csv").exists():
        stats = {k: pd.read_csv(out_dir / f"{k}.csv", index_col=0 if k.endswith("hist") else None) for k in ("height_hist", "score_hist", "tiles", "sample")}
    else:
        stats = compute_label_stats(args.crowns, out_dir, args.min_score, args.min_height, args.max_height, args.sample_per_site)
    sites = args.sites or sorted(stats["tiles"]["site"].unique())
    manifest = make_split_manifest(stats["tiles"], sites, force_test_sites=args.force_test_sites)
    manifest.to_csv(out_dir / "split_manifest.csv", index=False)
    plan = make_download_plan(manifest, args.tiles_per_site)
    with open(out_dir / "download_plan.json", "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
    allo = allometry_baseline(stats["sample"], manifest)
    allo.to_csv(out_dir / "allometry_baseline.csv", index=False)
    figs = plot_label_stats(stats, sites, args.figures, None)
    print(manifest.groupby(["site", "split"]).size().unstack(fill_value=0).to_string())
    print("\nallometry baseline (log h = a + b log area, train tiles -> test tiles):")
    print(allo.round(3).to_string(index=False))
    print("\nfigures:", [str(p) for p in figs])
    print("download plan:", {k: (v["n_tiles"], v["crowns"], v["l1_frames_gb_estimate"]) for k, v in plan.items()})


def cmd_compare(args):
    """Markdown/CSV table over several training runs (chapter 7 material)."""
    import pandas as pd
    import yaml

    rows = []
    for run in args.runs:
        run = Path(run)
        mfile = run / "eval" / f"{args.split}_metrics.json"
        cfile = run / "config.yaml"
        if not mfile.exists():
            print(f"skip {run}: no {mfile.name}")
            continue
        m = json.load(open(mfile, encoding="utf-8"))["overall"]
        c = yaml.safe_load(open(cfile, encoding="utf-8")) if cfile.exists() else {}
        model = c.get("model", {})
        loss = c.get("loss", {})
        hist = run / "metrics.csv"
        epochs = len(pd.read_csv(hist)) if hist.exists() else None
        rows.append(
            {
                "run": run.name,
                "model": model.get("kind", "joint") + ("/" + model.get("backbone", "") if model.get("kind") == "single" else f"/raft-{model.get('variant', '')}"),
                "iters": f"{model.get('iters_flow', '')}+{model.get('iters_disp', '')}" if model.get("kind", "joint") == "joint" else "-",
                "lambda_flow": loss.get("lambda_flow", "") if model.get("kind", "joint") == "joint" else "-",
                "lambda_ground": loss.get("lambda_ground", 0.0) if model.get("kind", "joint") == "joint" else "-",
                "epochs": epochs,
                "n": m["n"],
                "RMSE_m": round(m["rmse"], 2),
                "MAE_m": round(m["mae"], 2),
                "bias_m": round(m["bias"], 2),
                "R2": round(m["r2"], 3),
                "within_2m": round(m["within_2m"], 2),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no runs with evaluation results")
    md = df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)
    try:
        print(md)
    except Exception:
        print(df.to_string(index=False))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".csv":
            df.to_csv(out, index=False)
        else:
            out.write_text(md + "\n", encoding="utf-8")
        print(f"-> {out}")


def cmd_calibrate_camera(args):
    """Chessboard calibration of a drone camera (Zhang 2000; journal 370) -> camera.json for --camera."""
    from ..inference.drone import calibrate_from_points, find_board_corners

    src = Path(args.images)
    paths = sorted(p for p in (src.iterdir() if src.is_dir() else [src]) if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    board = tuple(int(v) for v in args.board.lower().split("x"))
    corners, size, used = find_board_corners(paths, board)
    print(f"chessboard {board[0]}x{board[1]} found in {len(used)} of {len(paths)} images ({size[0]}x{size[1]})")
    calib = calibrate_from_points(corners, size, board, args.square_mm / 1000.0, min_images=args.min_images)
    out = calib.save(args.out)
    print(json.dumps({k: getattr(calib, k) for k in ("fx", "fy", "cx", "cy", "dist", "rms_px", "n_images")}, indent=2, default=float))
    if calib.rms_px is not None and calib.rms_px > 1.0:
        print(f"WARNING: reprojection error {calib.rms_px:.2f} px > 1 px - retake blurred / partial board images")
    print(f"-> {out}")


def cmd_predict_drone(args):
    """Two raw drone frames (JPEG with EXIF) -> per-crown heights: network + SIFT keypoint baseline."""
    import pandas as pd

    from ..inference import TreeHeightPipeline
    from ..inference.drone import run_drone_pair

    pipe = TreeHeightPipeline.from_checkpoint(args.checkpoint, args.device, args.set)
    boxes = pd.read_csv(args.boxes) if args.boxes else None
    out, info = run_drone_pair(
        pipe, args.frame_a, args.frame_b, boxes, detector=args.detector, altitude_m=args.altitude, focal_px=args.focal_px,
        baseline_m=args.baseline, offset_height_m=args.offset_height, min_score=args.min_score, deepforest_downscale=args.deepforest_downscale,
        z0_mode=args.z0_mode, target_gsd_m=args.target_gsd, align=args.align, camera=args.camera,
    )
    out.to_csv(args.out, index=False)
    with open(Path(args.out).with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, default=float)
    print(out.describe().loc[["count", "mean", "50%", "min", "max"]].to_string())
    print(f"{len(out)} crowns -> {args.out}")
    if args.figure:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        from ..inference.drone import load_rgb

        img = load_rgb(args.frame_a)
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.imshow(img)
        vmax = max(float(out["height_pred_m"].max()), 1.0)
        cmap = plt.get_cmap("viridis")
        for r in out.itertuples():
            ax.add_patch(Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, color=cmap(min(max(r.height_pred_m, 0), vmax) / vmax), lw=1.2))
            ax.text(r.x0, r.y0 - 4, f"{r.height_pred_m:.1f}", color="yellow", fontsize=6)
        ax.set_title(f"{Path(args.frame_a).name}: {len(out)} crowns, predicted height [m] (colour, label)")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.figure, dpi=110)
        print(f"figure -> {args.figure}")


def cmd_show(args):
    import torch

    from ..data.instances import load_instance
    from ..utils.viz import plot_instance

    inst = load_instance(args.instance)
    disp = flow = hmap = None
    title = f"{inst.plot_id}  label={inst.height_m:.2f} m"
    if args.checkpoint:
        from ..inference import TreeHeightPipeline

        pipe = TreeHeightPipeline.from_checkpoint(args.checkpoint, args.device)
        pred = pipe.predict_batch(
            inst.patch_a, inst.patch_b, inst.bbox_px, [inst.altitude_m], [inst.baseline_m], [inst.gsd_m], disp_offset_px=[inst.disp_offset_px]
        )
        disp = None if pred["disp"] is None else pred["disp"][0, 0]
        hmap = None if pred["height_map"] is None else pred["height_map"][0, 0]
        flow = None if pred["flow"] is None else pred["flow"][0]
        title += f"  pred={pred['height'][0]:.2f} m"
        if disp is not None:
            title += f" (z1={pred['z1'][0]:.2f}, z0={pred['z0'][0]:.2f})"
    elif inst.height_map is not None:
        hmap = inst.height_map.numpy()
    p = plot_instance(inst.patch_a, inst.patch_b, inst.bbox_px, args.out, hmap, disp, flow, title)
    print(f"figure -> {p}")


def build_parser() -> argparse.ArgumentParser:
    from ..inference.drone import UAV_OFFSET_HEIGHT_M

    p = argparse.ArgumentParser(prog="treeheight", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add_cfg(sp):
        sp.add_argument("--config", default=None, help="YAML config (defaults = thesis spec)")
        sp.add_argument("--set", nargs="*", default=[], metavar="section.key=value", help="config overrides")

    s = sub.add_parser("synthetic", help="render a synthetic paired-patch dataset with exact labels")
    s.add_argument("--root", default="data/synthetic")
    s.add_argument("--scenes", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--scene-px", type=int, default=768)
    s.add_argument("--patch-size", type=int, default=256)
    s.add_argument("--ray-steps", type=int, default=96)
    s.add_argument("--altitude", type=float, default=1000.0)
    s.add_argument("--gsd", type=float, default=0.1)
    s.add_argument("--baseline", type=float, default=370.0)
    s.add_argument("--offset-height", type=float, default=12.0, help="patch-B pre-shift = disparity of this height")
    s.add_argument("--baseline-angle", type=float, default=None, help="oblique baseline in degrees (journal 211); default: axis-aligned")
    s.add_argument("--rotate", action="store_true", help="rotate the pair to the baseline as data.rotate_to_baseline does (journal 207)")
    s.set_defaults(func=cmd_synthetic)

    s = sub.add_parser("download-neon", help="download NEON crown CSV + camera / CHM products for one site-year")
    s.add_argument("--site", required=True)
    s.add_argument("--year", type=int, required=True)
    s.add_argument("--month", default=None, help="YYYY-MM (default: first available month of the year)")
    s.add_argument("--out", default="data/neon")
    s.add_argument("--products", nargs="*", default=["DP1.30010.001"], help="e.g. DP1.30010.001 DP3.30010.001 DP3.30015.001")
    s.add_argument("--pattern", default="*.tif")
    s.add_argument("--tiles", nargs="*", default=None, help="geo indices to keep, e.g. 483000_5220000")
    s.add_argument("--plan", default=None, help="download_plan.json from label-stats: take the tiles of --site from it")
    s.add_argument("--margin", type=float, default=50.0, help="metres around each tile when selecting L1 frames")
    s.add_argument("--workers", type=int, default=12, help="parallel remote header reads for the L1 frame index")
    s.add_argument("--max-files", type=int, default=0)
    s.add_argument("--token", default=None, help="NEON API token (or env NEON_API_TOKEN / ~/.neon_token)")
    s.add_argument("--skip-crowns", action="store_true")
    s.set_defaults(func=cmd_download_neon)

    s = sub.add_parser("select-sites", help="site selection table (thesis 5.4.1)")
    s.add_argument("--crowns", nargs="*", default=[], help="local NEON crown CSV files")
    s.add_argument("--remote", action="store_true", help="stream the CSVs from Zenodo instead (no download, no token)")
    s.add_argument("--sites", nargs="*", default=None, help="restrict --remote to these site codes")
    s.add_argument("--cache", default=None, help="CSV where per-site remote statistics are cached/resumed")
    s.add_argument("--local-dir", default=None, help="with --remote: read <SITE>_<YEAR>.csv from this folder when present")
    s.add_argument("--min-crowns", type=int, default=500)
    s.add_argument("--mean-height-min", type=float, default=5.0)
    s.add_argument("--mean-height-max", type=float, default=30.0)
    s.add_argument("--min-score", type=float, default=0.5)
    s.add_argument("--min-height", type=float, default=3.0)
    s.add_argument("--max-height", type=float, default=60.0)
    s.add_argument("--check-availability", action="store_true", help="query the NEON API for product availability")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_select_sites)

    s = sub.add_parser("build-dataset", help="extract paired patches from frames + crown CSVs (thesis 5.4)")
    add_cfg(s)
    s.add_argument("--crowns", nargs="+", required=True)
    s.add_argument("--frames", nargs="+", required=True, help="folders / files with georeferenced frames")
    s.add_argument("--out", default="data/dataset")
    s.add_argument("--limit-per-tile", type=int, default=0)
    s.add_argument("--max-instances", type=int, default=0)
    s.add_argument("--altitude-by-site", default=None, help='JSON, e.g. {"WOOD": 1000}')
    s.add_argument("--altitude-by-frame", default=None, help="CSV name,H_frame_m: per-frame flight height (instance H = mean of the pair)")
    s.add_argument("--render", action="store_true",
                   help="re-render both patches as DTM-orthorectified views with true parallax from the CHM (journal 391)")
    s.add_argument("--render-device", default="cpu", help="torch device for --render (cpu / cuda)")
    s.add_argument("--virtual-flight", default=None,
                   help='with --render: JSON overriding treeheight.data.build.VIRTUAL_FLIGHT_DEFAULT ("{}" = defaults) - the views '
                        "are rendered for a low virtual drone flight instead of the real camera positions (journal 682)")
    s.add_argument("--force-test", nargs="*", default=[], help="plot ids forced into the test split")
    s.add_argument("--nadir-csv", default=None, help="CSV name,nadir_x,nadir_y[,group] with camera positions per frame")
    s.add_argument("--split-manifest", default=None, help="split_manifest.csv from label-stats (fixed tile split)")
    s.add_argument("--tiles", nargs="*", default=None, help="restrict crowns to these geo indices")
    s.add_argument("--plan", default=None, help="download_plan.json: restrict crowns to the planned tiles")
    s.add_argument("--plan-sites", nargs="*", default=None, help="sites of the plan to use (default: all)")
    s.add_argument("--chm", nargs="*", default=None, help="folders with lidar CHM tiles: adds per-pixel height maps for loss.lambda_dense")
    s.set_defaults(func=cmd_build_dataset)

    s = sub.add_parser("build-drone-dataset", help="instances from own drone frames + measured heights (fine-tuning)")
    s.add_argument("--frames", required=True, help="folder with consecutive JPEG frames of one flight")
    s.add_argument("--labels", required=True, help="CSV: frame,x,y,height_m[,x0,y0,x1,y1,tree_id,species,plot,split]; explicit split=train/val/test freezes the UAV protocol and requires non-empty tree_id + spatial plot")
    s.add_argument("--out", default="data/drone_lv")
    s.add_argument("--patch-size", type=int, default=256)
    s.add_argument("--offset-height", type=float, default=UAV_OFFSET_HEIGHT_M)
    s.add_argument("--pair-steps", nargs="*", type=int, default=[1, 2], help="frame offsets used as frame B")
    s.add_argument("--altitude", type=float, default=None)
    s.add_argument("--altitude-by-frame", default=None,
                   help="altitude_by_frame.csv of drone-scale: flight height per frame (a pair takes the mean of A and B) and its scale source (journals 412, 416)")
    s.add_argument("--allow-baro", action="store_true", help="also use barometer-only frames (descriptive datasets only; never for the zero-shot result, D4)")
    s.add_argument("--focal-px", type=float, default=None)
    s.add_argument("--target-gsd", type=float, default=None, help="resample patches to at least this GSD [m/px], e.g. 0.10 = NEON training GSD (default: native)")
    s.add_argument("--align", default="translation", choices=["translation", "ground"], help="translation: pair aligned by the dominant shift (GPS drones) | ground: ground homography, camera rotation removed (gimbal-less S2S, journal 370)")
    s.add_argument("--camera", default=None, help="camera.json from calibrate-camera: undistort frames and clicks, K for --align ground")
    s.set_defaults(func=cmd_build_drone_dataset)

    s = sub.add_parser("drone-scale", help="flight height and pose per frame without markers: orthophoto anchors (S1), tape (S2), transfer, barometer check")
    s.add_argument("--frames", required=True, help="folder with the (resized) frames of one flight, in flight order")
    s.add_argument("--points-dir", default=None, help="folder with QGIS Georeferencer <frame>.points of the anchor frames (default: --frames)")
    s.add_argument("--dtm", default=None, help="DTM GeoTIFF (map CRS of the .points) for the elevation of the control points")
    s.add_argument("--ground-z", type=float, default=None, help="constant ground elevation of the control points when no DTM is given")
    s.add_argument("--tape", default=None, help="tape.csv: frame,x1,y1,x2,y2,length_m[,note] - two ground objects clicked in the frame, taped distance")
    s.add_argument("--flight-log", default=None, help="flight_log.csv: series,first_frame,last_frame,baro_m (without it: one series)")
    s.add_argument("--camera", default=None, help="camera.json from calibrate-camera (K and distortion); else --focal-px")
    s.add_argument("--focal-px", type=float, default=None)
    s.add_argument("--normal", default="pair", choices=["pair", "nadir"], help="ground-plane normal from the pair homography (default) or nadir assumed")
    s.add_argument("--out", required=True, help="NEW folder for altitude_by_frame.csv and tape_rows.csv")
    s.set_defaults(func=cmd_drone_scale)

    s = sub.add_parser("lgia-reference", help="reference heights of labelled UAV trees from the LĢIA lidar (CHM 1 m, ray to the DSM, P99 in the crown box)")
    s.add_argument("--labels", required=True, help="labels.csv of the flight (frame,x,y[,x0,y0,x1,y1],tree_id,...)")
    s.add_argument("--poses", required=True, help="poses.json of drone-scale (S1 anchors and their transfer)")
    s.add_argument("--las", nargs="*", default=None, help="classified LAS/LAZ tiles of LĢIA")
    s.add_argument("--dsm", default=None, help="instead of --las: LĢIA DSM GeoTIFF")
    s.add_argument("--dtm", default=None, help="instead of --las: LĢIA DTM GeoTIFF (same grid as the DSM)")
    s.add_argument("--scan-year", type=int, default=None, help="year of the ALS scan when it cannot be read from the GPS time")
    s.add_argument("--camera", default=None, help="camera.json (else the camera matrix stored in poses.json)")
    s.add_argument("--res", type=float, default=1.0)
    s.add_argument("--crs", default=None, help="CRS of the lidar when the LAS header has none (LĢIA: EPSG:3059)")
    s.add_argument("--out", required=True, help="NEW folder for ref_heights.csv and the rasters")
    s.set_defaults(func=cmd_lgia_reference)

    s = sub.add_parser("train", help="train the joint flow + disparity network")
    add_cfg(s)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("evaluate", help="evaluate a checkpoint on a split")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--out", default=None)
    s.add_argument("--device", default="auto")
    s.add_argument("--max-batches", type=int, default=0)
    s.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("evaluate-drone", help="frozen UAV zero-shot: force perspective geometry and tree-level metrics")
    s.add_argument("--checkpoint", required=True, help="frozen accepted NEON checkpoint")
    s.add_argument("--data", default="data/drone_lv", help="UAV dataset built by build-drone-dataset")
    s.add_argument("--split", default="test")
    s.add_argument("--out", default=None, help="default: <checkpoint dir>/eval_drone_zero_shot")
    s.add_argument("--device", default="auto")
    s.add_argument("--max-batches", type=int, default=0)
    s.add_argument("--batch-size", type=int, default=None)
    s.add_argument("--z0-mode", default="ring_median", choices=["ring_median", "ring_percentile", "zero"],
                   help="ground of a crown: zero = the ground plane of the pair, the main mode of the own flight "
                        "(journal 473; pass it explicitly); ring_median (the default, kept so that older runs repeat "
                        "unchanged) and ring_percentile = descriptive variants")
    s.set_defaults(func=cmd_evaluate_drone)

    s = sub.add_parser("calibrate-drone", help="Method 4 on the own flight: appearance offset from train trees, val guard, held-out test")
    s.add_argument("--train", required=True, help="evaluate-drone train_pair_predictions.csv (frozen checkpoint)")
    s.add_argument("--val", required=True, help="evaluate-drone val_pair_predictions.csv")
    s.add_argument("--test", required=True, help="evaluate-drone test_pair_predictions.csv")
    s.add_argument("--out", required=True)
    s.add_argument("--bootstrap", type=int, default=10_000)
    s.add_argument("--seed", type=int, default=20_260_918)
    s.set_defaults(func=cmd_calibrate_drone)

    s = sub.add_parser("compare-drone", help="work_plan §0а rule: candidate vs frozen zero-shot on the same held-out trees")
    s.add_argument("--baseline", required=True, help="tree-level predictions of the frozen zero-shot (evaluate-drone <split>_predictions.csv)")
    s.add_argument("--candidate", required=True, help="tree-level predictions of the candidate on the same trees")
    s.add_argument("--out", required=True)
    s.add_argument("--bootstrap", type=int, default=10_000)
    s.add_argument("--seed", type=int, default=20_260_918)
    s.set_defaults(func=cmd_compare_drone)

    s = sub.add_parser("evaluate-multipair", help="average a checkpoint over several stereo pairs of each tree (no training)")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--crowns", nargs="+", required=True, help="NEON crown CSVs of the dataset sites")
    s.add_argument("--frames", nargs="+", required=True, help="folders with the georeferenced L1 frames")
    s.add_argument("--out", default=None, help="default: <checkpoint dir>/eval_multipair")
    s.add_argument("--split", default="test")
    s.add_argument("--pairs", type=int, default=5, help="max pairs per tree (rank 0 = the dataset pair)")
    s.add_argument("--anchors", type=int, default=1, help="how many nearest-nadir frames may serve as patch A")
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--limit", type=int, default=0, help="only the first N trees of the split (smoke test)")
    s.add_argument("--altitude-by-site", default=None, help='JSON, e.g. {"HARV": 1000}')
    s.add_argument("--nadir-csv", default=None)
    s.add_argument("--baseline-window", nargs=2, type=float, default=None, metavar=("LO", "HI"), help="only pairs with baseline in [LO, HI] m enter the mean/median")
    s.add_argument("--device", default="auto")
    s.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    s.set_defaults(func=cmd_evaluate_multipair)

    s = sub.add_parser("evaluate-classical", help="OpenCV SGBM stereo baseline on the same patch pairs (no training)")
    add_cfg(s)
    s.add_argument("--split", default="test")
    s.add_argument("--out", default="runs/classical_sgbm")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--min-disp", type=int, default=-96)
    s.add_argument("--num-disp", type=int, default=224)
    s.add_argument("--block", type=int, default=5)
    s.set_defaults(func=cmd_evaluate_classical)

    s = sub.add_parser("predict", help="full 3-stage inference on a pair of frames")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--frame-a", required=True)
    s.add_argument("--frame-b", required=True)
    s.add_argument("--crowns", default=None, help="NEON crown CSV (Stage 1 from CSV); omit to run DeepForest")
    s.add_argument("--min-score", type=float, default=0.5)
    s.add_argument("--altitude", type=float, default=None)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--device", default="auto")
    s.add_argument("--out", default="predictions.csv")
    s.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("label-stats", help="label-only analyses of the crown CSVs: figures, split manifest, download plan, allometry")
    s.add_argument("--crowns", nargs="+", required=True, help="NEON crown CSV files")
    s.add_argument("--out", default="data/neon/label_stats")
    s.add_argument("--figures", default="docs/figures")
    s.add_argument("--sites", nargs="*", default=None, help="sites for the split manifest / plan (default: all)")
    s.add_argument("--force-test-sites", nargs="*", default=[], help="sites whose tiles all go to the test split")
    s.add_argument("--tiles-per-site", type=int, default=12)
    s.add_argument("--sample-per-site", type=int, default=200000)
    s.add_argument("--min-score", type=float, default=0.5)
    s.add_argument("--min-height", type=float, default=3.0)
    s.add_argument("--max-height", type=float, default=60.0)
    s.add_argument("--reuse", action="store_true", help="reuse existing statistics in --out instead of re-reading the CSVs")
    s.set_defaults(func=cmd_label_stats)

    s = sub.add_parser("compare", help="table of test metrics over several runs (chapter 7)")
    s.add_argument("--runs", nargs="+", required=True, help="run directories containing eval/<split>_metrics.json")
    s.add_argument("--split", default="test")
    s.add_argument("--out", default=None, help=".md or .csv output path")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("calibrate-camera", help="chessboard calibration of a drone camera -> camera.json (for --camera)")
    s.add_argument("--images", required=True, help="folder with chessboard photos taken by the drone camera in the flight mode")
    s.add_argument("--board", default="9x6", help="inner corners per row x column, e.g. 9x6")
    s.add_argument("--square-mm", type=float, default=25.0, help="measured side of one chessboard square [mm]")
    s.add_argument("--min-images", type=int, default=8)
    s.add_argument("--out", default="data/drone_lv/camera.json")
    s.set_defaults(func=cmd_calibrate_camera)

    s = sub.add_parser("predict-drone", help="heights from two raw drone frames (perspective model, EXIF geometry)")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--frame-a", required=True)
    s.add_argument("--frame-b", required=True)
    s.add_argument("--boxes", default=None, help="CSV x0,y0,x1,y1[,score] in pixels of frame A (else run --detector)")
    s.add_argument("--detector", default="green", choices=["green", "deepforest"])
    s.add_argument("--min-score", type=float, default=0.3)
    s.add_argument("--deepforest-downscale", type=float, default=1.0, help="e.g. 5 for a 2 cm GSD flight")
    s.add_argument("--altitude", type=float, default=None, help="flight altitude above ground [m] (default: DJI RelativeAltitude)")
    s.add_argument("--focal-px", type=float, default=None, help="focal length in px (default: from EXIF)")
    s.add_argument("--baseline", type=float, default=None, help="camera baseline [m] (default: GPS or ground disparity)")
    s.add_argument("--offset-height", type=float, default=None, help=f"pre-shift height [m] (default: {UAV_OFFSET_HEIGHT_M}, as build-drone-dataset)")
    s.add_argument("--target-gsd", type=float, default=None, help="resample patches to at least this GSD [m/px], as build-drone-dataset --target-gsd")
    s.add_argument("--align", default="translation", choices=["translation", "ground"], help="as build-drone-dataset --align")
    s.add_argument("--camera", default=None, help="camera.json from calibrate-camera (boxes are then in undistorted pixels)")
    s.add_argument("--z0-mode", default=None, choices=[None, "ring_median", "ring_percentile", "zero"], help="ground estimate (default: ring_median, as evaluate-drone; the own-flight protocol uses zero, journal 473)")
    s.add_argument("--device", default="auto")
    s.add_argument("--out", default="drone_heights.csv")
    s.add_argument("--figure", default=None)
    s.add_argument("--set", nargs="*", default=[], metavar="section.key=value")
    s.set_defaults(func=cmd_predict_drone)

    s = sub.add_parser("show", help="plot one instance (optionally with model outputs)")
    s.add_argument("--instance", required=True)
    s.add_argument("--checkpoint", default=None)
    s.add_argument("--device", default="auto")
    s.add_argument("--out", default="instance.png")
    s.set_defaults(func=cmd_show)
    return p


def _tolerant_streams() -> None:
    """The help and the reports contain non-ASCII text (LĢIA, ±).  With redirected output Windows encodes it with the ANSI
    code page, and ``python -m treeheight --help > help.txt`` ended in UnicodeEncodeError.  Characters the stream cannot
    encode are replaced; the encoding itself is left as the caller set it."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> None:
    _tolerant_streams()
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
