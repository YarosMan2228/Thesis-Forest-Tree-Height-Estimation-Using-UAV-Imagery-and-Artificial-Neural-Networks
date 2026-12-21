"""Download verified pre-trained thesis model checkpoints from GitHub Releases.

Usage:
    python download_weights.py              # download all 4 checkpoints required by the web app (~721 MB)
    python download_weights.py --all        # also download the 5-site NEON benchmark hybrid (~909 MB total)
    python download_weights.py --verify     # verify SHA-256 of already-downloaded checkpoints without downloading
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RELEASE_BASE = (
    "https://github.com/YarosMan2228/"
    "Thesis-Forest-Tree-Height-Estimation-Using-UAV-Imagery-and-Artificial-Neural-Networks/"
    "releases/download/v1.0-weights"
)

MODELS: dict[str, dict[str, str | bool]] = {
    "single_image_multi5": {
        "asset": "single_image_multi5_best.pt",
        "dest": "runs/single_image_multi5/best.pt",
        "sha256": "2199ddd3afae15aaed93913cbd0799cc7e5cf013c780a29ab76e2c1f820d8f86",
        "app": True,
        "desc": "Orthophoto mode: ResNet-50 single-frame appearance model",
    },
    "ft4": {
        "asset": "ft4_riga4_best.pt",
        "dest": "runs/ft_own_riga_616/FINAL4_all_sites/model/best.pt",
        "sha256": "f59052daf1edd518f689e3bcff7e83542876c2d97095651de7d4b473db67524c",
        "app": True,
        "desc": "Drone mode default (FT4): T2-R fine-tuned on 4 Riga DJI Neo 2 sites",
    },
    "ft": {
        "asset": "ft_riga3_best.pt",
        "dest": "runs/ft_own_riga_595/FINAL_all_sites/model/best.pt",
        "sha256": "26eb0f87546b86385827bcc471f82644d064556d25773d340d8f03cc3d68a642",
        "app": True,
        "desc": "Drone mode (FT): T2-R fine-tuned on 3 Riga sites (Uzvaras park test)",
    },
    "t2r": {
        "asset": "t2r_rendered_best.pt",
        "dest": "runs/render_hybrid_tex_s0/best.pt",
        "sha256": "1ed17a5572a010a695c250f8d629f9fc8e0b7646c447104331bcf3083406365a",
        "app": True,
        "desc": "Drone mode (T2-R): zero-shot hybrid trained on true-parallax rendered NEON pairs",
    },
    "hybrid_multi5_final_s0": {
        "asset": "hybrid_multi5_final_s0_best.pt",
        "dest": "runs/hybrid_multi5_final_s0/best.pt",
        "sha256": "45d6069e25c0febfa1bf23a949db2f8d59c904c835d13c8715c3f0a0599b64d1",
        "app": False,
        "desc": "NEON 5-site thesis benchmark hybrid (seed 0, RMSE 2.21 m mean across 3 seeds)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "treeheight-weight-downloader/1.0"})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = 100.0 * done / total
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:6.1f} MB ({pct:5.1f}%)", end="", flush=True)
    print()
    tmp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="download all 5 checkpoints (including NEON 5-site benchmark)")
    ap.add_argument("--only", nargs="+", choices=sorted(MODELS), help="download specific model keys only")
    ap.add_argument("--verify", action="store_true", help="only verify SHA-256 of existing local files")
    ap.add_argument("--base-url", default=RELEASE_BASE, help="override base release URL")
    args = ap.parse_args(argv)

    if args.only:
        selected = args.only
    elif args.all:
        selected = list(MODELS)
    else:
        selected = [k for k, v in MODELS.items() if v["app"]]

    ok = True
    for key in selected:
        info = MODELS[key]
        dest = REPO_ROOT / str(info["dest"])
        expected = str(info["sha256"])
        print(f"[{key}] {info['desc']}")
        if dest.exists():
            got = sha256_file(dest)
            if got == expected:
                print(f"  OK (already present, SHA-256 verified): {info['dest']}")
                continue
            print(f"  SHA-256 mismatch on existing file ({got[:12]} != {expected[:12]}).")
            if args.verify:
                ok = False
                continue
        elif args.verify:
            print(f"  MISSING: {info['dest']}")
            ok = False
            continue

        url = f"{args.base_url.rstrip('/')}/{info['asset']}"
        print(f"  Downloading {url} -> {info['dest']}")
        download_one(url, dest)
        got = sha256_file(dest)
        if got != expected:
            dest.unlink(missing_ok=True)
            print(f"  ERROR: SHA-256 mismatch after download ({got} != {expected}); file removed.", file=sys.stderr)
            ok = False
        else:
            print(f"  Verified SHA-256: {got[:16]}...")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
