#!/usr/bin/env python3
"""Train a frozen small (f_n: YOLO26n-seg) or large (f_x: YOLO26x-seg) scorer on the base split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nx_select.data import load_split_manifest, materialize_yolo_dataset, resolve_sample_paths
from nx_select.yolo_runner import train_yolo26_seg


def main() -> None:
    p = argparse.ArgumentParser(description="Train a frozen YOLO26n-seg or YOLO26x-seg scorer (512px, 60 epochs).")
    p.add_argument("--manifest", required=True, help="Portable split manifest (.csv or .csv.gz)")
    p.add_argument("--data-root", required=True, help="Local root directory of the dataset")
    p.add_argument("--labels-root", default=None, help="Optional separate YOLO-seg labels directory")
    p.add_argument("--role", default="base", help="Split role for scorer training (default: base)")
    p.add_argument("--capacity", required=True, choices=("n", "x"), help="Scorer scale: n (3.05M) or x (70.48M)")
    p.add_argument("--out-dir", required=True, help="Output directory for dataset view and training run")
    p.add_argument("--epochs", type=int, default=60, help="Training epochs (default: 60)")
    p.add_argument("--imgsz", type=int, default=512, help="Training resolution (default: 512)")
    p.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    p.add_argument("--seed", type=int, default=1103, help="Random seed (default: 1103)")
    p.add_argument("--device", default="0", help="CUDA device ID (default: 0)")
    p.add_argument("--workers", type=int, default=2, help="Dataloader workers (default: 2)")
    args = p.parse_args()

    out = Path(args.out_dir)
    rows = load_split_manifest(args.manifest, role=args.role)
    samples = resolve_sample_paths(rows, data_root=args.data_root, labels_root=args.labels_root)
    data_yaml = materialize_yolo_dataset(samples, out / f"data_{args.role}")
    arch_yaml = ROOT / "configs" / f"yolo26{args.capacity}-seg.yaml"

    res = train_yolo26_seg(
        arch_yaml=arch_yaml,
        data_yaml=data_yaml,
        project_dir=out / "runs",
        run_name=f"scorer_f{args.capacity}_s{args.seed}",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
