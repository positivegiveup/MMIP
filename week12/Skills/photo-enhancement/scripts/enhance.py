"""Apply quality fixes and report before/after metrics.

usage: python enhance.py --input in.jpg --out out.jpg --ops auto
       python enhance.py --input in.jpg --out out.jpg --ops white_balance,clahe=2.5,gamma=0.8,denoise,sharpen=0.6
prints JSON: applied_ops, before, after, problems_before, problems_after, output
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from _quality import diagnose, imread, metrics


def white_balance(img, _=None):
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / np.maximum(means, 1e-3)
    return np.clip(f, 0, 255).astype(np.uint8)


def clahe(img, clip=2.0):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma(img, g=0.8):
    lut = np.array([((i / 255.0) ** float(g)) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def denoise(img, strength=6):
    return cv2.fastNlMeansDenoisingColored(img, None, float(strength), float(strength), 7, 21)


def sharpen(img, amount=0.8):
    blur = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1 + float(amount), blur, -float(amount), 0)


def saturation(img, factor=1.2):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * float(factor), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


OPS = {"white_balance": white_balance, "clahe": clahe, "gamma": gamma, "denoise": denoise,
       "sharpen": sharpen, "saturation": saturation}

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ops", default="auto")
a = ap.parse_args()

img = imread(a.input)
before = metrics(img)
p_before, rec = diagnose(before)
ops = rec if a.ops.strip() == "auto" else [o.strip() for o in a.ops.split(",") if o.strip()]
applied = []
for op in ops:
    name, _, val = op.partition("=")
    if name not in OPS:
        print(json.dumps({"status": "ERROR", "error": f"unknown op '{name}'", "valid_ops": list(OPS)}))
        raise SystemExit(1)
    img = OPS[name](img, val) if val else OPS[name](img)
    applied.append(op)
after = metrics(img)
p_after, _ = diagnose(after)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cv2.imencode(Path(a.out).suffix or ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(a.out)
keys = ["brightness", "contrast", "sharpness", "noise", "color_cast_a", "color_cast_b", "saturation"]
print(json.dumps({"status": "OK", "input": a.input, "output": a.out, "applied_ops": applied or ["none needed"],
                  "before": {k: before[k] for k in keys}, "after": {k: after[k] for k in keys},
                  "problems_before": p_before or ["none"], "problems_after": p_after or ["none"]},
                 ensure_ascii=False))
