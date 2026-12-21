"""Synthetic DJI-like nadir flight with exact tree heights for an end-to-end audit of the UAV pipeline.

World: flat ground z = 0, X east, Y south (m).  Nadir perspective camera at altitude H, image u -> +X, v -> +Y,
flight along -Y (image "up").  Every pixel is ray-cast into a height field (cones = spruce / young conifers,
half-ellipsoid domes = birch) and coloured from a world-fixed, shaded texture, so the views obey the exact
perspective parallax  x_B = x_A - f*B/(H - z).  Frames carry EXIF (model, focal, 35 mm focal, GPS) and a DJI XMP
block (RelativeAltitude, gimbal pitch), exactly what ``treeheight.inference.drone.read_drone_meta`` parses.

Outputs (out/):  flight1/DJI_*.JPG, labels.csv (demo-app format + explicit spatial split), truth.json.
Used for the end-to-end audit of the UAV protocol before the first own flight (journal 365, 367); the defaults
reproduce that flight (seed 7, ~3 min on a laptop CPU):

    .venv/Scripts/python scripts/diagnostics/uav_mock_flight.py --out <dir>
    .venv/Scripts/python -m treeheight build-drone-dataset --frames <dir>/flight1 --labels <dir>/labels.csv --out <dir>/ds
    .venv/Scripts/python scripts/diagnostics/uav_mock_oracle.py <dir>/ds <dir>/truth.json

S2S-like flight of journal 370/371 (gimbal-less toy drone: 16:9 frames, per-frame roll/pitch, lens distortion, no GPS and
no focal length in EXIF; ``camera.json`` holds the true calibration, as a perfect chessboard calibration would):

    .venv/Scripts/python scripts/diagnostics/uav_mock_flight.py --out <dir> --width 1920 --height 1080 --focal-px 1371 \
        --altitude 50 --baseline 6 --tilt-deg 1.5 --k1 -0.15 --k2 0.03 --no-gps

DJI Neo 2 of the own flight (journal 547, 557): ``--camera neo2`` writes the EXIF and XMP fields of the operator's originals
(FC9470, 3.05 mm, "16 mm", 4000 x 3000) and renders with that camera, 1906.25 px at 4000:

    .venv/Scripts/python scripts/diagnostics/uav_mock_flight.py --out <dir> --camera neo2 --width 4000 --altitude 40 --baseline 5
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational
from scipy.ndimage import gaussian_filter, zoom

RES = 0.04  # world raster resolution [m]
# camera written into EXIF of the DJI-like flight: Mini 3 Pro, 6.72 mm on its 9.7 mm wide sensor = 24 mm equivalent
MOCK_MODEL, MOCK_FOCAL_MM, MOCK_FOCAL35 = "FC3582", 6.72, 24
# EXIF model, focal [mm], 35 mm equivalent and XMP ProductName per --camera; neo2 = the operator's DJI Neo 2 (journal 547)
CAMERAS = {"fc3582": (MOCK_MODEL, MOCK_FOCAL_MM, MOCK_FOCAL35, None), "neo2": ("FC9470", 3.05, 16, "NEO2")}


def default_focal_px(width: int, camera: str = "fc3582") -> float:
    """Focal length [px] of the camera in EXIF, as ``read_drone_meta`` reads it.  Before journal 547 the flight used
    24/36 of the width, the reader's convention then; that is ~4 % short of this camera at 4:3."""
    from treeheight.inference.drone import SENSOR_WIDTH_MM

    model, focal_mm, _, _ = CAMERAS[camera]
    return focal_mm / SENSOR_WIDTH_MM[model] * width


def dji_xmp(altitude: float, camera: str = "fc3582", yaw_deg: float = 0.0) -> bytes:
    """DJI XMP block with the fields ``read_drone_meta`` parses; for the Neo 2 also the further gimbal and flight angles
    and the product name its originals carry (journal 547)."""
    attrs = f'drone-dji:RelativeAltitude="+{altitude:.2f}" drone-dji:GimbalPitchDegree="-90.00" drone-dji:FlightYawDegree="{yaw_deg:.2f}"'
    product = CAMERAS[camera][3]
    if product:
        attrs += (f' drone-dji:GimbalYawDegree="{yaw_deg:.2f}" drone-dji:GimbalRollDegree="+0.00" drone-dji:FlightPitchDegree="+0.00"'
                  f' drone-dji:FlightRollDegree="+0.00" drone-dji:ProductName="{product}"')
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            f'<rdf:Description xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/" {attrs}/></rdf:RDF></x:xmpmeta>').encode()
X_LIM = (-50.0, 50.0)
Y_LIM = (-105.0, 105.0)


def smooth_noise(rng, shape, scales, weights):
    acc = np.zeros(shape, np.float32)
    for s, w in zip(scales, weights):
        n = rng.random((shape[0] // s + 2, shape[1] // s + 2)).astype(np.float32)
        acc += w * zoom(n, s, order=1)[: shape[0], : shape[1]]
    acc -= acc.min()
    acc /= max(float(acc.max()), 1e-6)
    return acc


def place_trees(rng):
    """Four spatial blocks along Y; heights stratified per block (young / middle / mature)."""
    blocks = [("p1", 48.0, 74.0, "train"), ("p2", 20.0, 46.0, "train"), ("p3", -8.0, 18.0, "val"), ("p4", -38.0, -10.0, "test")]
    trees = []
    tid = 0
    for name, y0, y1, split in blocks:
        n = 16 if split == "test" else 13
        kinds = rng.permutation(["young"] * (n // 4) + ["spruce"] * (n // 3) + ["birch"] * (n - n // 4 - n // 3))
        placed = []
        for kind in kinds:
            if kind == "young":
                h = float(rng.uniform(1.3, 3.0)); r = 0.3 * h + 0.25; shape = "cone"
            elif kind == "spruce":
                h = float(rng.uniform(8.0, 25.0)); r = 0.14 * h + 0.6; shape = "cone"
            else:
                h = float(rng.uniform(8.0, 22.0)); r = 0.18 * h + 0.8; shape = "dome"
            for _ in range(500):
                x = float(rng.uniform(-28.0, 28.0)); y = float(rng.uniform(y0 + r, y1 - r))
                if all(math.hypot(x - t["x"], y - t["y"]) > r + t["r"] + 0.6 for t in placed):
                    break
            else:
                continue
            t = {"tree_id": f"T{tid:03d}", "x": x, "y": y, "h": h, "r": r, "shape": shape, "kind": kind, "plot": name, "split": split}
            placed.append(t); trees.append(t); tid += 1
    return trees


def build_world(rng, trees):
    ny, nx = int((Y_LIM[1] - Y_LIM[0]) / RES), int((X_LIM[1] - X_LIM[0]) / RES)
    hf = np.zeros((ny, nx), np.float32)
    owner = np.full((ny, nx), -1, np.int16)
    for i, t in enumerate(trees):
        cx, cy = (t["x"] - X_LIM[0]) / RES, (t["y"] - Y_LIM[0]) / RES
        rp = t["r"] / RES
        x0, x1 = int(max(cx - rp - 2, 0)), int(min(cx + rp + 3, nx))
        y0, y1 = int(max(cy - rp - 2, 0)), int(min(cy + rp + 3, ny))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = np.hypot(xx - cx, yy - cy) / rp
        if t["shape"] == "cone":
            z = t["h"] * np.clip(1.0 - d, 0.0, 1.0)
        else:  # birch-like dome: crown base at 35 % of the height
            base = 0.35 * t["h"]
            z = np.where(d < 1.0, base + (t["h"] - base) * np.sqrt(np.clip(1.0 - d**2, 0.0, 1.0)), 0.0)
        # small branch-scale roughness so that crowns have stereo texture in depth too
        z = np.where(z > 0, np.maximum(z - 0.25 * rng.random(z.shape).astype(np.float32), 0.0), 0.0)
        sub = hf[y0:y1, x0:x1]
        upd = z > sub
        sub[upd] = z[upd]
        owner[y0:y1, x0:x1][upd] = i

    # texture: ground (grass / soil) and crowns (species colours), world fixed
    g = smooth_noise(rng, (ny, nx), (8, 40, 200), (0.45, 0.35, 0.2))
    fine = rng.random((ny, nx)).astype(np.float32)
    tex = np.empty((ny, nx, 3), np.float32)
    tex[..., 0] = 95 + 60 * g + 25 * fine
    tex[..., 1] = 105 + 55 * g + 25 * fine
    tex[..., 2] = 60 + 35 * g + 20 * fine
    # sparse dark / light specks on the ground (stones, litter): SIFT features
    ys = rng.integers(0, ny, 60000); xs = rng.integers(0, nx, 60000)
    val = rng.choice([35.0, 210.0], size=60000)
    for dy in (0, 1):
        for dx in (0, 1):
            tex[np.clip(ys + dy, 0, ny - 1), np.clip(xs + dx, 0, nx - 1)] = val[:, None]
    crown = owner >= 0
    cn = smooth_noise(rng, (ny, nx), (2, 6, 20), (0.5, 0.3, 0.2))
    col = {"young": (70, 125, 55), "spruce": (35, 80, 45), "birch": (95, 150, 60)}
    kind_of = np.array([col[t["kind"]] for t in trees], np.float32)
    base_col = kind_of[np.clip(owner, 0, None)]
    crown_tex = base_col * (0.55 + 0.9 * cn[..., None])
    tex = np.where(crown[..., None], crown_tex, tex)
    # Lambertian shading from the height field (sun from south-east, 45 deg elevation)
    gy, gx = np.gradient(gaussian_filter(hf, 1.0), RES)
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    sun = np.array([0.5, 0.5, 0.707], np.float32); sun /= np.linalg.norm(sun)
    shade = np.clip(nrm @ sun, 0.15, 1.0) / float(sun[2])
    tex = np.clip(tex * shade[..., None], 0, 255)
    return hf, tex.astype(np.float32)


def sample_bilinear(arr, x, y):
    """arr (ny,nx[,c]) at world coords x, y [m]."""
    fx = (x - X_LIM[0]) / RES - 0.5
    fy = (y - Y_LIM[0]) / RES - 0.5
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, arr.shape[1] - 2)
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, arr.shape[0] - 2)
    ax = np.clip(fx - x0, 0, 1); ay = np.clip(fy - y0, 0, 1)
    if arr.ndim == 3:
        ax = ax[..., None]; ay = ay[..., None]
    return (arr[y0, x0] * (1 - ax) * (1 - ay) + arr[y0, x0 + 1] * ax * (1 - ay)
            + arr[y0 + 1, x0] * (1 - ax) * ay + arr[y0 + 1, x0 + 1] * ax * ay)


def hf_nearest(hf, x, y):
    ix = np.clip(((x - X_LIM[0]) / RES).astype(np.int64), 0, hf.shape[1] - 1)
    iy = np.clip(((y - Y_LIM[0]) / RES).astype(np.int64), 0, hf.shape[0] - 1)
    return hf[iy, ix]


def pixel_rays(W, Hh, f, dist=None):
    """Normalised pinhole ray (x/z, y/z) of every pixel; with lens distortion the pixels are undistorted first."""
    v, u = np.mgrid[0:Hh, 0:W].astype(np.float64)
    if dist is not None and any(dist):
        import cv2

        K = np.array([[f, 0.0, W / 2 - 0.5], [0.0, f, Hh / 2 - 0.5], [0.0, 0.0, 1.0]])
        und = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], -1).reshape(-1, 1, 2), K, np.asarray(dist, np.float64)).reshape(-1, 2)
        return und[:, 0], und[:, 1]
    return ((u + 0.5 - W / 2) / f).ravel(), ((v + 0.5 - Hh / 2) / f).ravel()


def render(hf, tex, xc, yc, H, f, W, Hh, z_max, dz=0.15, rays=None, rot=None):
    if rays is None:
        v, u = np.mgrid[0:Hh, 0:W].astype(np.float32)
        ku = ((u + 0.5 - W / 2) / f).ravel(); kv = ((v + 0.5 - Hh / 2) / f).ravel()
    else:
        ku, kv = rays
    if rot is not None:  # camera -> world (X east, Y south, D down): ray (x/z, y/z, 1) rotated, re-normalised by its D
        d = np.asarray(rot) @ np.stack([ku, kv, np.ones_like(ku)])
        ku, kv = d[0] / d[2], d[1] / d[2]
    ku, kv = np.asarray(ku, np.float32), np.asarray(kv, np.float32)
    z_hit = np.zeros(ku.shape, np.float32)
    todo = np.arange(ku.size)
    for z in np.arange(z_max, 0.0, -dz, dtype=np.float32):
        if todo.size == 0:
            break
        depth = H - z
        hit = hf_nearest(hf, xc + ku[todo] * depth, yc + kv[todo] * depth) >= z
        if hit.any():
            z_hit[todo[hit]] = z
            todo = todo[~hit]
    # refine the hits between z and z + dz by bisection
    lo = z_hit.copy(); hi = np.where(z_hit > 0, z_hit + dz, 0.0).astype(np.float32)
    m = z_hit > 0
    for _ in range(4):
        mid = 0.5 * (lo + hi)
        depth = H - mid
        above = hf_nearest(hf, xc + ku * depth, yc + kv * depth) >= mid
        lo = np.where(m & above, mid, lo); hi = np.where(m & ~above, mid, hi)
    z_hit = np.where(m, lo, 0.0)
    depth = H - z_hit
    img = sample_bilinear(tex, xc + ku * depth, yc + kv * depth).reshape(Hh, W, 3)
    return img


def exif_bytes(model, focal_mm, focal35, lat, lon, alt_msl, ts, gps=True):
    ex = Image.Exif()
    ex[0x010F] = "DJI" if gps else "S2S"; ex[0x0110] = model; ex[0x0132] = ts
    if not gps:  # toy drone: time only, no focal length, no GPS
        ex.get_ifd(0x8769)[0x9003] = ts
        return ex
    ifd = ex.get_ifd(0x8769)
    ifd[0x920A] = IFDRational(int(round(focal_mm * 100)), 100); ifd[0xA405] = int(focal35); ifd[0x9003] = ts

    def dms(v):
        v = abs(v); d = int(v); m = int((v - d) * 60); s = (v - d - m / 60) * 3600
        return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(int(round(s * 10000)), 10000))

    gps = ex.get_ifd(0x8825)
    gps[1] = "N" if lat >= 0 else "S"; gps[2] = dms(lat)
    gps[3] = "E" if lon >= 0 else "W"; gps[4] = dms(lon)
    gps[5] = b"\x00"; gps[6] = IFDRational(int(round(alt_msl * 100)), 100)
    return ex


def project(fr, X, Y, z, f, W, Hh, dist=None):
    """Pixel of the world point (X, Y, height z) in frame ``fr`` (rotation + optional lens distortion)."""
    cam = np.asarray(fr["R"]).T @ np.array([X - fr["xc"], Y - fr["yc"], fr["H"] - z])
    if dist is not None and any(dist):
        import cv2

        K = np.array([[f, 0.0, W / 2 - 0.5], [0.0, f, Hh / 2 - 0.5], [0.0, 0.0, 1.0]])
        uv, _ = cv2.projectPoints(cam.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, np.asarray(dist, np.float64))
        return uv.reshape(2)
    return np.array([W / 2 - 0.5 + f * cam[0] / cam[2], Hh / 2 - 0.5 + f * cam[1] / cam[2]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--altitude", type=float, default=60.0)
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--baseline", type=float, default=13.5)  # 80 % forward overlap of a 67.5 m footprint
    ap.add_argument("--gps-noise", type=float, default=0.15)  # m, consumer GNSS frame-to-frame noise
    ap.add_argument("--height", type=int, default=None, help="frame height in px (default: 3/4 of the width)")
    ap.add_argument("--focal-px", type=float, default=None, help="focal length in px (default: the EXIF camera, 6.72 mm FC3582 = 24 mm equivalent)")
    ap.add_argument("--camera", choices=sorted(CAMERAS), default="fc3582",
                    help="camera written into EXIF/XMP and rendered with: fc3582 (Mini 3 Pro, default) or neo2 (DJI Neo 2, journal 547)")
    ap.add_argument("--tilt-deg", type=float, default=0.0, help="sd of the per-frame roll and pitch (gimbal-less drone)")
    ap.add_argument("--yaw-deg", type=float, default=0.0, help="sd of the per-frame yaw")
    ap.add_argument("--k1", type=float, default=0.0, help="radial lens distortion (OpenCV model)")
    ap.add_argument("--k2", type=float, default=0.0)
    ap.add_argument("--no-gps", action="store_true", help="EXIF without GPS, focal length and DJI XMP (toy drone)")
    ap.add_argument("--alt-drift", type=float, default=0.0,
                    help="amplitude [m] of a slow sinusoidal drift of the flight height over the flight (D3, journal 419; default: none)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); (out / "flight1").mkdir(parents=True, exist_ok=True)
    W = a.width; Hh = a.height or W * 3 // 4
    f = a.focal_px or default_focal_px(W, a.camera)  # the camera of EXIF (journal 547)
    cam_model, cam_focal_mm, cam_focal35, _ = CAMERAS[a.camera]
    dist = [a.k1, a.k2, 0.0, 0.0, 0.0]
    rays = pixel_rays(W, Hh, f, dist) if any(dist) else None
    tilted = a.tilt_deg > 0 or a.yaw_deg > 0
    trees = place_trees(rng)
    hf, tex = build_world(rng, trees)
    z_max = float(hf.max()) + 0.2
    lat0, lon0 = 56.95, 24.10
    frames = []
    ys = np.arange(88.0, -60.0, -a.baseline)
    for k, yc in enumerate(ys):
        xc = float(rng.normal(0.0, 0.3))  # small cross-track wander
        H = a.altitude + a.alt_drift * math.sin(2.0 * math.pi * k / max(1, len(ys) - 1)) + float(rng.normal(0.0, 0.05))
        rot = None
        if tilted:
            import cv2

            angles = [rng.normal(0.0, a.tilt_deg), rng.normal(0.0, a.tilt_deg), rng.normal(0.0, a.yaw_deg)]
            rot = cv2.Rodrigues(np.radians(angles))[0]
        img = render(hf, tex, xc, float(yc), H, f, W, Hh, z_max, rays=rays, rot=rot)
        img = gaussian_filter(img, sigma=(0.6, 0.6, 0)) + rng.normal(0, 2.0, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        gx = xc + float(rng.normal(0, a.gps_noise)); gy = float(yc) + float(rng.normal(0, a.gps_noise))
        lat = lat0 - gy / 111320.0; lon = lon0 + gx / (111320.0 * math.cos(math.radians(lat0)))
        ts = f"2026:09:27 12:{k // 60:02d}:{k % 60:02d}"
        xmp = b"" if a.no_gps else dji_xmp(a.altitude, a.camera)
        name = f"DJI_{k:04d}.JPG"
        buf = io.BytesIO()
        exif = exif_bytes("S2S" if a.no_gps else cam_model, cam_focal_mm, cam_focal35, lat, lon, 30.0 + a.altitude, ts, gps=not a.no_gps)
        Image.fromarray(img).save(buf, "JPEG", quality=92, exif=exif, **({"xmp": xmp} if xmp else {}))
        (out / "flight1" / name).write_bytes(buf.getvalue())
        frames.append({"name": name, "xc": xc, "yc": float(yc), "H": H, "R": (np.eye(3) if rot is None else rot).tolist()})
        print(f"{name}: camera ({xc:+.2f}, {yc:+.2f}) H={H:.2f}", flush=True)

    # labels: tree top clicked in the most nadir frame (+ a second frame for every third tree), click noise 2 px
    rows = []
    for i, t in enumerate(trees):
        order = sorted(range(len(frames)), key=lambda k: abs(frames[k]["yc"] - t["y"]))
        use = order[:2] if i % 3 == 0 else order[:1]
        for k in use:
            fr = frames[k]
            depth = fr["H"] - t["h"]
            if tilted or rays is not None:
                u, v = project(fr, t["x"], t["y"], t["h"], f, W, Hh, dist) + rng.normal(0, 2.0, 2)
            else:
                u = W / 2 + f * (t["x"] - fr["xc"]) / depth + rng.normal(0, 2.0)
                v = Hh / 2 + f * (t["y"] - fr["yc"]) / depth + rng.normal(0, 2.0)
            if not (60 < u < W - 60 and 60 < v < Hh - 60):
                continue
            rows.append({"frame": fr["name"], "x": int(round(u)), "y": int(round(v)), "height_m": round(t["h"], 2),
                         "tree_id": t["tree_id"], "species": {"young": "pine", "spruce": "spruce", "birch": "birch"}[t["kind"]],
                         "plot": t["plot"], "split": t["split"]})
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "labels.csv", index=False)
    json.dump({"focal_px": f, "width": W, "height": Hh, "cx": W / 2 - 0.5, "cy": Hh / 2 - 0.5, "dist": dist,
               "baseline_nominal_m": a.baseline, "altitude_nominal_m": a.altitude, "camera": a.camera, "seed": a.seed,
               "frames": frames, "trees": trees}, open(out / "truth.json", "w"), indent=1)
    # the true intrinsics in the format of `treeheight calibrate-camera` (a perfect chessboard calibration)
    json.dump({"width": W, "height": Hh, "fx": f, "fy": f, "cx": W / 2 - 0.5, "cy": Hh / 2 - 0.5, "dist": dist,
               "rms_px": 0.0, "n_images": 0}, open(out / "camera.json", "w"), indent=2)
    print(f"{len(frames)} frames, {len(trees)} trees, {len(rows)} label rows -> {out}")


if __name__ == "__main__":
    main()
