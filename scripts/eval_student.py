#!/usr/bin/env python3
"""Evaluate a trained YOLO26n-seg checkpoint on a benchmark's fixed test split (640px)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nx_select.data import load_split_manifest, materialize_yolo_dataset, resolve_sample_paths
from nx_select.yolo_runner import evaluate_yolo26_seg


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a YOLO26-seg checkpoint on a fixed held-out test split.")
    p.add_argument("--weights", required=True, help="Path to trained .pt checkpoint")
    p.add_argument("--manifest", required=True, help="Portable split manifest (.csv or .csv.gz)")
    p.add_argument("--data-root", required=True, help="Local root directory of the dataset")
    p.add_argument("--labels-root", default=None, help="Optional separate YOLO-seg labels directory")
    p.add_argument("--role", default="test", help="Split role to evaluate (default: test)")
    p.add_argument("--work-dir", default="eval_work", help="Working folder for temporary dataset.yaml symlinks")
    p.add_argument("--imgsz", type=int, default=640, help="Evaluation image size (default: 640)")
    p.add_argument("--device", default="0", help="CUDA device ID or 'cpu' (default: 0)")
    p.add_argument("--verify-sha256", action="store_true", help="Verify test image SHA-256 against manifest")
    args = p.parse_args()

    work = Path(args.work_dir)
    test_rows = load_split_manifest(args.manifest, role=args.role)
    samples = resolve_sample_paths(
        test_rows,
        data_root=args.data_root,
        labels_root=args.labels_root,
        verify_sha256=args.verify_sha256,
    )
    test_yaml = materialize_yolo_dataset(samples, work / "test_dataset")
    metrics = evaluate_yolo26_seg(
        weights=args.weights,
        data_yaml=test_yaml,
        imgsz=args.imgsz,
        device=args.device,
        save_dir=work / "val",
    )
    print(json.dumps({"weights": str(args.weights), "n_images": len(samples), **metrics}, indent=2))


if __name__ == "__main__":
    main()
