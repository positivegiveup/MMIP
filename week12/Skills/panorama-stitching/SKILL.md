---
name: panorama-stitching
description: Stitch several overlapping photos, or flat document/map scans, into one panorama with OpenCV. It checks pairwise overlap, rejects unrelated photos, estimates the left-to-right order, chooses between panorama and scans mode, crops the black borders and reports a JSON summary. Use it when the user asks to stitch, merge, join, mosaic or "build a panorama" from multiple images.
---

# Panorama stitching

Turns 2+ overlapping images into one seamless image. Everything runs locally (Python 3 + `opencv-python` + `numpy`).
All scripts print a single JSON object on stdout, so their results can be parsed by an agent.

## Workflow

1. **Check the overlap first.** Unrelated photos make the stitcher fail or give a broken result.
   ```bash
   python Skills/panorama-stitching/scripts/check_overlap.py --inputs IMG1 IMG2 IMG3 ...
   ```
   The output lists the pairwise RANSAC inliers, the `main_group` (images that belong together), the `outliers`
   (reject these), `suggested_order` (left to right) and `suggested_mode`.

2. **Stitch** the images in `main_group`:
   ```bash
   python Skills/panorama-stitching/scripts/stitch_panorama.py --inputs IMG1 IMG2 ... \
          --out Outputs/q3_workspace/panorama.jpg [--mode panorama|scans] [--no-crop]
   ```
   The output JSON holds `status`, `output`, `size`, `mode_used`, `area_ratio` and `crop_box`.

3. **Verify** the result. `area_ratio` (output area divided by the total input area) should be <= 1.3, and the
   image should look continuous. If it is stretched, run step 2 again with the other mode.

## Choosing the mode

| mode | camera motion | typical content |
|---|---|---|
| `panorama` (default) | camera rotates around one point | landscapes, harbours, city skylines |
| `scans` | camera or scanner translates over a flat surface | paper maps, documents, whiteboards, drone nadir images |

If unsure, use `check_overlap.py`'s `suggested_mode`. `stitch_panorama.py` also falls back to the other mode
automatically when the first one fails or gives an implausible (exploded) geometry.

## Troubleshooting

* `ERR_NEED_MORE_IMGS`: the images do not overlap enough. Remove the outliers or add images that overlap 20-50 %.
* `ERR_HOMOGRAPHY_EST_FAIL` / `ERR_CAMERA_PARAMS_ADJUST_FAIL`: try `--mode scans`, or use fewer images.
* Visible brightness steps at the seams: run the **photo-enhancement** skill on the panorama afterwards.
* Large images are downscaled to at most 1400 px for registration (`--work-size` changes this).

## What this skill does NOT do

It only produces the standard stitched mosaic. It has **no code** for other projections of a panorama
(stereographic / polar "little planet", fisheye, 360° equirectangular reprojection), for animations (GIF or pan
videos), or for drawing and annotation. Write custom code for those.
