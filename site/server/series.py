"""Several photos of one flight (journal 445): pairs, window checks, the same crown in different photos, tree heights.

The rules follow the thesis protocol for drone flights (``docs/uav_field_protocol.md``, ``build-drone-dataset``,
``evaluate-drone`` on ``main``):

* photos in file-name order (numbers compared as numbers, so IMG_9 comes before IMG_10);
* pairs with steps 1 and 2;
* a pair without a stable ground homography is dropped with its reason (``solve_pair_geometry_ground``);
* a pair prediction whose model window lies more than 20 % outside photo A or photo B is not used;
* the height of a tree is the mean over its pairs.

What the protocol does by hand -- saying which box in which photo is the same tree -- is done here automatically.  After
the ground alignment a crown of height h seen in photo A appears in photo B shifted against the baseline direction u by
the parallax p = d_g * h / (H - h).  The box in photo B is searched near that line; among the candidates the one closest
to the parallax of the predicted height and most similar in size and look is taken, and only if the choice is mutual.
Links are merged from the most certain one; a merge that would put two boxes of one photo into one tree is refused.

Pure numpy: the model side (``inference.py``) supplies the boxes, the pair geometry of ``run_drone_pair`` and the
similarity of two crown images.
"""
from __future__ import annotations

import math
import re

import numpy as np

PAIR_STEPS = (1, 2)
MAX_OUTSIDE = 0.2      # build-drone-dataset: a patch more than 20 % outside its frame is not used
PATCH_PX = 256
H_MAX_FRAC = 0.7       # tallest crown searched for: 70 % of the flight height


def natural_key(name: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def order_photos(names: list[str]) -> list[int]:
    """Indices of ``names`` in flight order: file names, numbers compared as numbers."""
    return sorted(range(len(names)), key=lambda i: natural_key(names[i]))


def pairs_of(n: int, steps: tuple[int, ...] = PAIR_STEPS) -> list[tuple[int, int, int]]:
    """(photo A, photo B, step) of a series of ``n`` photos, A first, then the steps."""
    return [(i, i + s, s) for i in range(n) for s in steps if i + s < n]


def parallax_px(h, d_g: float, altitude_m: float):
    """Residual parallax [px] of a crown of height ``h`` after the ground alignment (``solve_pair_geometry_ground``)."""
    h = np.asarray(h, float)
    return d_g * h / np.maximum(altitude_m - h, 1e-6)


# ------------------------------------------------------------------ model windows (the 20 % rule)
def patch_matrix(center_xy, angle_rad: float, scale: float, size: int = PATCH_PX) -> np.ndarray:
    """3x3 map patch pixel -> image pixel, as ``treeheight.inference.drone._patch_to_image_matrix``."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    half = size / 2.0
    a11, a12, a21, a22 = scale * c, -scale * s, scale * s, scale * c
    return np.array([[a11, a12, center_xy[0] - (a11 + a12) * half], [a21, a22, center_xy[1] - (a21 + a22) * half], [0.0, 0.0, 1.0]])


def outside_fraction(patch_to_img: np.ndarray, width: int, height: int, size: int = PATCH_PX, grid: int = 64) -> float:
    """Share of the patch that falls outside a ``width`` x ``height`` image (grid of patch points mapped through the
    matrix, which may be projective).  A 64 x 64 grid moves in steps of 1/64 near the 20 % limit (16 x 16 gave
    1/16, audit F5 of journal 447); ``run_series`` uses the exact empty-pixel shares of the sampled windows when
    ``run_drone_pair`` reports them, so this is the fallback."""
    g = (np.arange(grid) + 0.5) * size / grid
    xs, ys = np.meshgrid(g, g)
    q = np.asarray(patch_to_img, float) @ np.stack([xs.ravel(), ys.ravel(), np.ones(grid * grid)])
    x, y = q[0] / q[2], q[1] / q[2]
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    return float(1.0 - inside.mean())


def window_fractions(cx: float, cy: float, scale: float, geom: dict, d_pre_px: float, shape_a, shape_b,
                     size: int = PATCH_PX) -> tuple[float, float]:
    """Outside shares of the windows A and B of one crown, placed as ``run_drone_pair`` places them: A around the crown,
    B moved by the pre-shift along -u, through the ground homography when the pair is aligned on the ground."""
    ux, uy = geom["direction_xy"]
    angle = math.atan2(uy, ux)
    shift = d_pre_px - geom["ground_disparity_px"] if geom.get("align") == "ground" else d_pre_px
    frac_a = outside_fraction(patch_matrix((cx, cy), angle, scale, size), shape_a[1], shape_a[0], size)
    m_b = patch_matrix((cx - ux * shift, cy - uy * shift), angle, scale, size)
    if geom.get("align") == "ground":
        m_b = np.asarray(geom["homography"], float).reshape(3, 3) @ m_b
    frac_b = outside_fraction(m_b, shape_b[1], shape_b[0], size)
    return frac_a, frac_b


# ------------------------------------------------------------------ the same crown in two photos
def centres(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2]


def sizes(boxes: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.maximum(((b[:, 2] - b[:, 0]) + (b[:, 3] - b[:, 1])) / 2, 1.0)


def to_a_coords(points_b: np.ndarray, geom: dict) -> np.ndarray:
    """Pixels of photo B -> photo-A coordinates of the ground plane (a ground point lands where it is in photo A)."""
    p = np.asarray(points_b, float).reshape(-1, 2)
    if geom.get("align") == "ground":
        hinv = np.linalg.inv(np.asarray(geom["homography"], float).reshape(3, 3))
        q = np.c_[p, np.ones(len(p))] @ hinv.T
        return q[:, :2] / q[:, 2:3]
    u = np.asarray(geom["direction_xy"], float)
    return p + u * geom["ground_disparity_px"]  # a ground point moves by -u * d_g from photo A to photo B


def link_cost(boxes_a, boxes_b, heights_a, geom: dict, similarity=None) -> np.ndarray:
    """(n_a, n_b) cost of "box i of photo A and box j of photo B are the same crown"; inf where impossible.

    Candidates lie within half a crown of the line through the crown along -u, between no parallax and the parallax of
    a crown of 70 % of the flight height, and have a similar size.  The cost adds the distance from the line, the
    distance from the parallax of the predicted height (when there is one), the size ratio and 2 * (1 - similarity)."""
    ca, cb = centres(boxes_a), to_a_coords(centres(boxes_b), geom)
    sa, sb = sizes(boxes_a), sizes(boxes_b)
    u = np.asarray(geom["direction_xy"], float)
    d_g, alt = float(geom["ground_disparity_px"]), float(geom["altitude_m"])
    p_max = float(parallax_px(H_MAX_FRAC * alt, d_g, alt))
    cost = np.full((len(ca), len(cb)), np.inf)
    for i in range(len(ca)):
        r = ca[i] - cb
        along = r @ u
        perp = np.abs(r[:, 0] * u[1] - r[:, 1] * u[0])
        tol = 0.5 * sa[i] + 4.0
        ratio = np.log(sb / sa[i])
        ok = (perp <= tol) & (along >= -tol) & (along <= p_max + tol) & (np.abs(ratio) <= math.log(2.0))
        if not ok.any():
            continue
        c = perp / tol + np.abs(ratio)
        h = heights_a[i] if heights_a is not None else None
        if h is not None and np.isfinite(h):
            c = c + np.abs(along - parallax_px(min(max(h, 0.0), H_MAX_FRAC * alt), d_g, alt)) / tol
        for j in np.flatnonzero(ok):
            cc = c[j]
            if similarity is not None:
                cc += 2.0 * (1.0 - similarity(i, int(j)))
            cost[i, j] = cc
    return cost


def mutual_best(cost: np.ndarray) -> list[tuple[int, int, float]]:
    """(i, j, cost) where j is the best partner of i and i the best partner of j."""
    out = []
    if cost.size == 0:
        return out
    for i in range(cost.shape[0]):
        j = int(np.argmin(cost[i]))
        if np.isfinite(cost[i, j]) and int(np.argmin(cost[:, j])) == i:
            out.append((i, j, float(cost[i, j])))
    return out


class TreeSets:
    """Union-find over the boxes (photo, box) with the rule that a tree has at most one box per photo."""

    def __init__(self, n_boxes: list[int]):
        self.parent = {(k, i): (k, i) for k, n in enumerate(n_boxes) for i in range(n)}
        self.photos = {key: {key[0]} for key in self.parent}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        if self.photos[ra] & self.photos[rb]:
            return False  # both already have a box in the same photo: a wrong link, refused
        if len(self.photos[ra]) < len(self.photos[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.photos[ra] |= self.photos.pop(rb)
        return True

    def groups(self) -> list[list[tuple[int, int]]]:
        out: dict = {}
        for key in self.parent:
            out.setdefault(self.find(key), []).append(key)
        return sorted((sorted(v) for v in out.values()), key=lambda g: g[0])


def build_trees(n_boxes: list[int], links: list[tuple[tuple[int, int], tuple[int, int], float]]) -> tuple[list, int]:
    """Trees from links ((photo, box), (photo, box), cost), merged from the lowest cost; returns the groups and the
    number of refused links."""
    sets = TreeSets(n_boxes)
    refused = 0
    for a, b, _ in sorted(links, key=lambda t: t[2]):
        if not sets.union(a, b):
            refused += 1
    return sets.groups(), refused


def tree_rows(groups, predictions: list[dict], boxes: list[np.ndarray], shapes: list[tuple[int, int]],
              scores: list[np.ndarray]) -> list[dict]:
    """One row per tree: height = mean of its usable pair predictions (window at most 20 % outside in A and B), their
    standard deviation, how many pairs and photos, and the photo where the tree is nearest the centre."""
    by_box: dict = {}
    for p in predictions:
        by_box.setdefault((p["photo"], p["box"]), []).append(p)
    rows = []
    for tid, members in enumerate(groups, start=1):
        preds = [p for m in members for p in by_box.get(m, [])]
        usable = [p["height_m"] for p in preds if p["usable"]]
        best = min(members, key=lambda m: _off_centre(boxes[m[0]][m[1]], shapes[m[0]]))
        rows.append({
            "tree": tid,
            "height_m": round(max(float(np.mean(usable)), 0.0), 2) if usable else None,
            "sd_m": round(float(np.std(usable, ddof=1)), 2) if len(usable) > 1 else None,
            "n_pairs": len(usable),
            "n_pairs_edge": len(preds) - len(usable),
            "n_photos": len({m[0] for m in members}),
            "photo": best[0], "box": best[1],
            "score": round(float(max(scores[m[0]][m[1]] for m in members)), 3),
            "members": [list(m) for m in members],
        })
    return rows


def crown_similarity(grey_a: np.ndarray, grey_b: np.ndarray, boxes_a, boxes_b, down_a: float = 1.0, down_b: float = 1.0,
                     size: int = 24):
    """Function (i, j) -> look similarity in [0, 1] of crown i of photo A and crown j of photo B: normalised cross-
    correlation of the two box crops, both resized to ``size`` x ``size``.  The grey images may be downscaled by
    ``down_*`` relative to the box coordinates; a crop too small to compare scores 0.5 (no information)."""
    import cv2

    cache: dict = {}

    def crop(grey, boxes, down, key):
        if key not in cache:
            x0, y0, x1, y1 = (np.asarray(boxes[key[1]], float) / down).tolist()
            h, w = grey.shape[:2]
            x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(math.ceil(x1))), min(h, int(math.ceil(y1)))
            if x1 - x0 < 4 or y1 - y0 < 4:
                cache[key] = None
            else:
                c = cv2.resize(grey[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
                cache[key] = (c - c.mean()) / (c.std() + 1e-6)
        return cache[key]

    def sim(i: int, j: int) -> float:
        a, b = crop(grey_a, boxes_a, down_a, ("a", i)), crop(grey_b, boxes_b, down_b, ("b", j))
        if a is None or b is None:
            return 0.5
        return float(np.clip(((a * b).mean() + 1.0) / 2.0, 0.0, 1.0))

    return sim


def _off_centre(box, shape) -> float:
    c = centres(np.asarray(box)[None])[0]
    h, w = shape
    return float(max(abs(c[0] / w - 0.5), abs(c[1] / h - 0.5)))
