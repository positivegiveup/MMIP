"""Stitch overlapping images into one panorama (OpenCV Stitcher) and crop the black border.

usage: python stitch_panorama.py --inputs a.jpg b.jpg ... --out pano.jpg [--mode panorama|scans|auto]
                                 [--no-crop] [--keep-outliers] [--min-inliers 40] [--work-size 1400]
prints JSON: status, output, size, mode_used, area_ratio, used_order, excluded, crop_box, seconds
"""
import argparse
import time
from pathlib import Path

import cv2

from _pano_core import analyse, crop_black, emit, imread, names, resize_max

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="auto", choices=["auto", "panorama", "scans"])
ap.add_argument("--no-crop", action="store_true")
ap.add_argument("--keep-outliers", action="store_true")
ap.add_argument("--min-inliers", type=int, default=40)
ap.add_argument("--work-size", type=int, default=1400)
a = ap.parse_args()

t0 = time.time()
paths = names(a.inputs)
imgs = [resize_max(imread(p), a.work_size)[0] for p in paths]
pairs, main, order, suggested, _ = analyse(imgs, a.min_inliers)
if a.keep_outliers:
    order = order + [i for i in range(len(imgs)) if i not in order]
excluded = [paths[i] for i in range(len(paths)) if i not in order]
if len(order) < 2:
    emit({"status": "ERROR", "error": "fewer than 2 overlapping images", "excluded": excluded})
    raise SystemExit(1)

first = suggested if a.mode == "auto" else a.mode
modes = [first] + [m for m in ("panorama", "scans") if m != first]
in_area = sum(imgs[i].shape[0] * imgs[i].shape[1] for i in order)
attempts, result = [], None
for m in modes:
    st = cv2.Stitcher_create(cv2.Stitcher_SCANS if m == "scans" else cv2.Stitcher_PANORAMA)
    status, pano = st.stitch([imgs[i] for i in order])
    if status != cv2.Stitcher_OK:
        attempts.append({"mode": m, "status": int(status)})
        continue
    ratio = pano.shape[0] * pano.shape[1] / in_area
    attempts.append({"mode": m, "status": 0, "area_ratio": round(ratio, 2)})
    if ratio <= 1.3:
        result = (pano, m, ratio)
        break
    if result is None or ratio < result[2]:
        result = (pano, m + " (implausible geometry)", ratio)

if result is None:
    emit({"status": "ERROR", "error": "OpenCV Stitcher failed", "attempts": attempts,
          "hint": "check overlap with check_overlap.py or try the other --mode"})
    raise SystemExit(1)

pano, mode_used, ratio = result
raw = [pano.shape[1], pano.shape[0]]
box = None
if not a.no_crop:
    pano, box = crop_black(pano)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
ok, buf = cv2.imencode(Path(a.out).suffix or ".jpg", pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
buf.tofile(a.out)
emit({"status": "OK", "output": a.out, "size": [pano.shape[1], pano.shape[0]], "size_before_crop": raw,
      "crop_box": box, "mode_used": mode_used, "area_ratio": round(ratio, 2), "attempts": attempts,
      "used_order": [paths[i] for i in order], "excluded": excluded, "seconds": round(time.time() - t0, 2)})
