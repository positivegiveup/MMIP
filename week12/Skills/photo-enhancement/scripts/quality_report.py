"""Measure photo quality and recommend fixes.

usage: python quality_report.py --input photo.jpg
prints JSON: metrics, problems, recommended_ops
"""
import argparse
import json

from _quality import TH, diagnose, imread, metrics

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
a = ap.parse_args()

m = metrics(imread(a.input))
problems, ops = diagnose(m)
print(json.dumps({"status": "OK", "input": a.input, "metrics": m, "problems": problems or ["none"],
                  "recommended_ops": ops, "thresholds": TH}, ensure_ascii=False))
