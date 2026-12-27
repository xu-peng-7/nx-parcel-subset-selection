#!/usr/bin/env python3
"""Train a fresh YOLO26n-seg student from scratch on a selected subset (640px, 100 epochs)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nx_select.data import load_id_list, load_split_manifest, materialize_yolo_dataset, resolve_sample_paths
from nx_select.yolo_runner import evaluate_yolo26_seg, train_yolo26_seg


def main() -> None:
    p = argparse.ArgumentParser(description="Train a YOLO26n-seg student on a selected subset (paper Table 3 protocol).")
    p.add_argument("--manifest", required=True, help="Portable split manifest (.csv or .csv.gz)")
    p.add_argument("--data-root", required=True, help="Local root directory of the dataset")
    p.add_argument("--labels-root", default=None, help="Optional separate YOLO-seg labels directory")
    p.add_argument("--subset-ids", required=True, help="Newline-delimited file of selected training image IDs")
    p.add_argument("--out-dir", required=True, help="Output directory for dataset view, checkpoints, and metrics")
    p.add_argument("--name", default="student_nx", help="Run name (default: student_nx)")
    p.add_argument("--epochs", type=int, default=100, help="Training epochs (default: 100)")
    p.add_argument("--imgsz", type=int, default=640, help="Train & eval resolution (default: 640)")
    p.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    p.add_argument("--seed", type=int, default=42, help="Random seed (paper seeds: 42, 7, 2026, 101, 2027)")
    p.add_argument("--device", default="0", help="CUDA device ID (default: 0)")
    p.add_argument("--workers", type=int, default=2, help="Dataloader workers (default: 2)")
    p.add_argument("--skip-eval", action="store_true", help="Skip held-out test split evaluation after training")
    args = p.parse_args()

    out = Path(args.out_dir)
    pool_rows = load_split_manifest(args.manifest, role="pool")
    keep_ids = set(load_id_list(args.subset_ids))
    selected_rows = [r for r in pool_rows if r["image_id"] in keep_ids]
    if len(selected_rows) != len(keep_ids):
        raise ValueError(f"Matched {len(selected_rows)} of {len(keep_ids)} requested subset IDs in manifest pool")

    train_samples = resolve_sample_paths(selected_rows, data_root=args.data_root, labels_root=args.labels_root)
    train_yaml = materialize_yolo_dataset(train_samples, out / f"data_{args.name}_s{args.seed}")
    arch_yaml = ROOT / "configs" / "yolo26n-seg.yaml"

    train_res = train_yolo26_seg(
        arch_yaml=arch_yaml,
        data_yaml=train_yaml,
        project_dir=out / "runs",
        run_name=f"{args.name}_s{args.seed}",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
    )

    summary = {"train": train_res, "subset_size": len(selected_rows)}
    if not args.skip_eval:
        test_rows = load_split_manifest(args.manifest, role="test")
        test_samples = resolve_sample_paths(test_rows, data_root=args.data_root, labels_root=args.labels_root)
        test_yaml = materialize_yolo_dataset(test_samples, out / "data_test")
        summary["test"] = evaluate_yolo26_seg(
            weights=train_res["weights"],
            data_yaml=test_yaml,
            imgsz=args.imgsz,
            device=args.device,
            save_dir=out / "eval" / f"{args.name}_s{args.seed}",
        )

    out_json = out / f"{args.name}_s{args.seed}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
