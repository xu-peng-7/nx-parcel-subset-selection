#!/usr/bin/env python3
"""Standalone parcel instance segmentation inference with mask overlay & JSON export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nx_select.yolo_runner import run_inference


def main() -> None:
    p = argparse.ArgumentParser(description="Run parcel instance segmentation inference with a trained YOLO26n-seg model.")
    p.add_argument("--weights", required=True, help="Path to trained student .pt checkpoint")
    p.add_argument("--source", required=True, help="Path to a single image or a folder of images")
    p.add_argument("--out-dir", default="inference_out", help="Output directory for overlays and predictions.json")
    p.add_argument("--imgsz", type=int, default=640, help="Inference resolution (default: 640)")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    p.add_argument("--iou", type=float, default=0.70, help="NMS IoU threshold (default: 0.70)")
    p.add_argument("--max-det", type=int, default=100, help="Maximum detections per image (default: 100)")
    p.add_argument("--device", default="0", help="CUDA device ID or 'cpu' (default: 0)")
    p.add_argument("--no-vis", action="store_true", help="Skip saving annotated PNG overlays")
    args = p.parse_args()

    summaries = run_inference(
        weights=args.weights,
        source=args.source,
        out_dir=args.out_dir,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=args.device,
        save_vis=not args.no_vis,
        save_json=True,
    )
    total_parcels = sum(s["num_parcels"] for s in summaries)
    mean_ms = sum(s["inference_ms"] for s in summaries) / max(1, len(summaries))
    print(
        f"[OK] Processed {len(summaries)} image(s), detected {total_parcels} parcel(s) "
        f"(mean {mean_ms:.1f} ms/img) -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
