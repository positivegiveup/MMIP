---
name: photo-enhancement
description: Diagnose and fix photo quality problems (under/over-exposure, low contrast, colour cast, noise, blur) with a measurable before/after report. Use it when the user asks to check, assess, improve, enhance, restore or "make a photo look better", including panoramas after stitching.
---

# Photo enhancement

A measure, fix, measure-again workflow. Every script prints one JSON object on stdout.
It needs Python 3 + `opencv-python` + `numpy` only.

## Workflow

1. **Diagnose**
   ```bash
   python Skills/photo-enhancement/scripts/quality_report.py --input IMG
   ```
   It returns the metrics (`brightness`, `contrast`, `sharpness`, `noise`, `color_cast`, clipping), the detected
   `problems` and the `recommended_ops`.

2. **Fix.** Either let the script decide (`auto` applies the recommended ops) or give the ops explicitly, in order:
   ```bash
   python Skills/photo-enhancement/scripts/enhance.py --input IMG --out Outputs/q3_workspace/enhanced.jpg --ops auto
   python Skills/photo-enhancement/scripts/enhance.py --input IMG --out OUT.jpg --ops white_balance,clahe,sharpen
   ```

3. **Verify.** `enhance.py` already re-measures the output and returns `before`, `after` and `problems_after`.
   Report these numbers to the user.

## Operations

| op | fixes | parameter (`op=value`) |
|---|---|---|
| `white_balance` | colour cast (gray-world) | none |
| `clahe` | low contrast, local detail | clip limit, default 2.0 |
| `gamma` | too dark (<1) / too bright (>1) | gamma, default from brightness |
| `denoise` | sensor noise | strength, default 6 |
| `sharpen` | soft / slightly blurred | amount, default 0.8 |
| `saturation` | dull colours | factor, default 1.2 |

## Thresholds used by `quality_report.py`

brightness < 85 means too dark and > 175 too bright · contrast std < 45 means low contrast ·
Laplacian variance < 120 means blurry · noise sigma > 6 means noisy · |colour cast| > 8 means a cast.

## What this skill does NOT do

It only corrects quality. It has **no code** for artistic styles (pencil sketch, cartoon, oil painting, style
transfer), geometric warps or projections, collages, text or annotations, or animation. Write custom code for those.
