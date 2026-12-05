"""Core routines shared by check_overlap.py and stitch_panorama.py (OpenCV + numpy only)."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setRNGSeed(0)   # RANSAC / Stitcher use the global RNG -> identical inputs give an identical mosaic


def imread(p):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(json.dumps({"status": "ERROR", "error": f"cannot read image: {p}"}))
    return img


def resize_max(img, side):
    h, w = img.shape[:2]
    s = side / max(h, w)
    return (img, 1.0) if s >= 1 else (cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s)


def features(img, side=900):
    small, s = resize_max(img, side)
    kp, des = cv2.SIFT_create(nfeatures=3000).detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
    pts = np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32)
    return pts, des, img.shape[:2]


def match(fa, fb, ratio=0.75):
    pa, da, sa = fa
    pb, db, _ = fb
    empty = {"inliers": 0, "dx": 0.0, "dy": 0.0, "persp": 0.0}
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return empty
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, *r in knn if r and m.distance < ratio * r[0].distance]
    if len(good) < 8:
        return empty
    A = np.float32([pa[m.queryIdx] for m in good])
    B = np.float32([pb[m.trainIdx] for m in good])
    H, mask = cv2.findHomography(A, B, cv2.RANSAC, 5.0)
    if H is None:
        return empty
    inl = mask.ravel().astype(bool)
    d = A[inl] - B[inl]
    H = H / H[2, 2]
    persp = float(max(abs(H[2, 0]), abs(H[2, 1])) * max(sa))     # ~0 for affine (flat scan) motion
    return {"inliers": int(inl.sum()), "dx": float(np.median(d[:, 0])), "dy": float(np.median(d[:, 1])),
            "persp": round(persp, 4)}


def analyse(imgs, min_inliers=40):
    feats = [features(im) for im in imgs]
    pairs = {}
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            pairs[(i, j)] = match(feats[i], feats[j])
    parent = list(range(len(imgs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for (i, j), r in pairs.items():
        if r["inliers"] >= min_inliers:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(len(imgs)):
        groups.setdefault(find(i), []).append(i)
    main = max(groups.values(), key=len)
    # 1-D least squares on pairwise x shifts -> left-to-right order
    idx = {m: k for k, m in enumerate(main)}
    rows, b, w = [], [], []
    for (i, j), r in pairs.items():
        if i in idx and j in idx and r["inliers"] >= min_inliers:
            row = np.zeros(len(main))
            row[idx[j]], row[idx[i]] = 1, -1
            rows.append(row)
            b.append(r["dx"])
            w.append(math.sqrt(r["inliers"]))
    anchor = np.zeros(len(main))
    anchor[0] = 1
    A = np.vstack(rows + [anchor])
    W = np.diag(w + [10.0])
    x = np.linalg.lstsq(W @ A, W @ np.array(b + [0.0]), rcond=None)[0]
    order = [main[k] for k in np.argsort(x)]
    strong = [r for r in pairs.values() if r["inliers"] >= min_inliers]
    persp = float(np.median([r["persp"] for r in strong])) if strong else 0.0
    mode = "scans" if persp < 0.12 else "panorama"   # measured: rotating camera 0.2-0.8, flat scans 0.03-0.08
    return pairs, main, order, mode, persp


def largest_inner_rect(mask):
    h, w = mask.shape
    heights = np.zeros(w, dtype=np.int32)
    best = (0, 0, 0, 0, 0)
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                sx, sh = stack.pop()
                if sh * (x - sx) > best[0]:
                    best = (sh * (x - sx), sx, y - sh + 1, x - sx, sh)
                start = sx
            stack.append((start, cur))
    return best[1:]


def crop_black(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = cv2.morphologyEx((gray > 3).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    H, W = mask.shape
    s = min(1.0, 500 / max(H, W))
    small = cv2.resize(mask, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_NEAREST)
    small = cv2.erode(small, np.ones((3, 3), np.uint8)).astype(bool)
    x, y, w, h = largest_inner_rect(small)
    if w == 0 or h == 0:
        return img, [0, 0, W, H]
    x0, y0 = int(math.ceil(x / s)), int(math.ceil(y / s))
    x1, y1 = min(W, int((x + w) / s)), min(H, int((y + h) / s))
    return img[y0:y1, x0:x1].copy(), [x0, y0, x1 - x0, y1 - y0]


def emit(obj):
    print(json.dumps(obj, ensure_ascii=False))
    sys.stdout.flush()


def names(paths):
    return [str(Path(p)) for p in paths]
