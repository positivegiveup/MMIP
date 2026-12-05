"""Check which images overlap (SIFT + RANSAC) before stitching.

usage: python check_overlap.py --inputs a.jpg b.jpg c.jpg [--min-inliers 40]
prints JSON: pair_inliers, main_group, outliers, suggested_order, suggested_mode
"""
import argparse

from _pano_core import analyse, emit, imread, names, resize_max

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", nargs="+", required=True)
ap.add_argument("--min-inliers", type=int, default=40)
ap.add_argument("--work-size", type=int, default=1400)
a = ap.parse_args()

paths = names(a.inputs)
imgs = [resize_max(imread(p), a.work_size)[0] for p in paths]
pairs, main, order, mode, persp = analyse(imgs, a.min_inliers)
emit({"status": "OK", "n_images": len(paths),
      "pair_inliers": {f"{paths[i]} <-> {paths[j]}": r["inliers"] for (i, j), r in pairs.items()},
      "main_group": [paths[i] for i in main],
      "outliers": [paths[i] for i in range(len(paths)) if i not in main],
      "suggested_order": [paths[i] for i in order],
      "suggested_mode": mode, "median_perspective_strength": round(persp, 4),
      "note": "perspective strength < 0.12 means near-affine motion (flat scans) -> 'scans' mode"})
