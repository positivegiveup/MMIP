"""Quality metrics + problem detection shared by quality_report.py and enhance.py."""
import json

import cv2
import numpy as np

TH = {"dark": 85, "bright": 175, "contrast": 45, "blur": 120, "noise": 6.0, "cast": 8.0}


def imread(p):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(json.dumps({"status": "ERROR", "error": f"cannot read image: {p}"}))
    return img


def metrics(img):
    h, w = img.shape[:2]
    s = min(1.0, 1024 / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return {"width": w, "height": h,
            "brightness": round(float(gray.mean()), 1), "contrast": round(float(gray.std()), 1),
            "sharpness": round(float(lap.var()), 1), "noise": round(float(np.median(np.abs(lap)) * 1.4826), 2),
            "color_cast_a": round(float(lab[..., 1].mean() - 128), 1),
            "color_cast_b": round(float(lab[..., 2].mean() - 128), 1),
            "saturation": round(float(hsv[..., 1].mean()), 1),
            "shadow_clip_pct": round(float((gray <= 5).mean() * 100), 2),
            "highlight_clip_pct": round(float((gray >= 250).mean() * 100), 2)}


def diagnose(m):
    problems, ops = [], []
    cast = max(abs(m["color_cast_a"]), abs(m["color_cast_b"]))
    if cast > TH["cast"]:
        problems.append(f"color cast ({cast:.1f})")
        ops.append("white_balance")
    if m["noise"] > TH["noise"]:
        problems.append(f"noisy (sigma {m['noise']})")
        ops.append("denoise")
    if m["brightness"] < TH["dark"]:
        problems.append(f"too dark ({m['brightness']})")
        ops.append(f"gamma={max(0.45, round(m['brightness'] / 120, 2))}")
    elif m["brightness"] > TH["bright"]:
        problems.append(f"too bright ({m['brightness']})")
        ops.append(f"gamma={min(1.8, round(m['brightness'] / 130, 2))}")
    if m["contrast"] < TH["contrast"]:
        problems.append(f"low contrast ({m['contrast']})")
        ops.append("clahe")
    if m["sharpness"] < TH["blur"]:
        problems.append(f"blurry ({m['sharpness']})")
        ops.append("sharpen")
    if m["saturation"] < 60 and "white_balance" not in ops:
        problems.append(f"dull colours ({m['saturation']})")
        ops.append("saturation")
    return problems, ops
