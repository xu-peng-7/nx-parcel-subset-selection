#!/usr/bin/env python3
"""Score candidate parcel images with frozen (f_n, f_x) models and save a cached quality table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nx_select.data import load_id_list, load_split_manifest, resolve_sample_paths
from nx_select.scoring import score_candidate_pool
from nx_select.selection import save_quality_cache


def main() -> None:
    p = argparse.ArgumentParser(description="Run frozen (f_n, f_x) instance-level scoring on a candidate pool.")
    p.add_argument("--manifest", required=True, help="Path to portable split manifest (.csv or .csv.gz)")
    p.add_argument("--data-root", required=True, help="Local root folder of the downloaded dataset")
    p.add_argument("--labels-root", default=None, help="Optional separate YOLO-seg labels folder")
    p.add_argument("--role", default="pool", help="Split role to score (default: pool)")
    p.add_argument("--subset-ids", default=None, help="Optional newline file of image IDs (e.g., incremental batch)")
    p.add_argument("--fn-weights", required=True, help="Path to frozen small scorer weights (YOLO26n-seg)")
    p.add_argument("--fx-weights", required=True, help="Path to frozen large scorer weights (YOLO26x-seg)")
    p.add_argument("--out", required=True, help="Output cache path (.csv or .csv.gz)")
    p.add_argument("--imgsz", type=int, default=640, help="Scorer inference resolution (default: 640)")
    p.add_argument("--conf", type=float, default=0.05, help="Detection confidence floor (default: 0.05)")
    p.add_argument("--iou", type=float, default=0.70, help="NMS IoU threshold (default: 0.70)")
    p.add_argument("--max-det", type=int, default=100, help="Max detections per image (default: 100)")
    p.add_argument("--tau-iou", type=float, default=0.10, help="Matching IoU floor tau_IoU (default: 0.10)")
    p.add_argument("--canvas-long-side", type=int, default=512, help="Common mask canvas long side (default: 512)")
    p.add_argument("--naive-matching", action="store_true", help="Ablation: disable lexicographic cardinality offset")
    p.add_argument("--device", default="0", help="CUDA device ID or 'cpu' (default: 0)")
    p.add_argument("--verify-sha256", action="store_true", help="Verify source image SHA-256 against manifest")
    args = p.parse_args()

    rows = load_split_manifest(args.manifest, role=args.role)
    if args.subset_ids:
        keep = set(load_id_list(args.subset_ids))
        rows = [r for r in rows if r["image_id"] in keep]

    samples = resolve_sample_paths(
        rows,
        data_root=args.data_root,
        labels_root=args.labels_root,
        verify_sha256=args.verify_sha256,
    )
    records = score_candidate_pool(
        fn_weights=args.fn_weights,
        fx_weights=args.fx_weights,
        samples=samples,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        tau_iou=args.tau_iou,
        canvas_long_side=args.canvas_long_side,
        device=args.device,
        naive_matching=args.naive_matching,
    )
    save_quality_cache(args.out, records)
    print(f"[OK] Saved {len(records):,} instance-level records across {len(samples):,} images -> {args.out}")


if __name__ == "__main__":
    main()
