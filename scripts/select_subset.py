#!/usr/bin/env python3
"""Select Top-B images from cached instance-level quality scores (CPU-only, <1s).

Supports both standard selection and incremental archive expansion with reference-IoU drift monitoring.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nx_select.selection import (
    DEFAULT_TIE_BREAK_TAG,
    incremental_update,
    load_quality_cache,
    rank_and_select,
    save_quality_cache,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Select Top-B training images via n--x Algorithm 1 on CPU.")
    p.add_argument("--cache", required=True, help="Path to cached instance-level quality CSV (.csv or .csv.gz)")
    p.add_argument("--new-cache", default=None, help="Optional newly scored batch CSV for incremental expansion")
    p.add_argument("--budget", type=int, default=839, help="Target subset size B (default: 839)")
    p.add_argument(
        "--aggregation",
        default="top3",
        choices=("top3", "topk", "adaptive_topk", "mean", "sum"),
        help="Image-level score aggregation rule (default: top3)",
    )
    p.add_argument("--top-k", type=int, default=3, help="k parameter for topk / adaptive_topk (default: 3)")
    p.add_argument("--raw-positive-gap", action="store_true", help="Ablation: use max(gap, 0) instead of percentiles")
    p.add_argument("--drift-threshold", type=float, default=0.10, help="Mean q_x drop threshold for layout-shift alert")
    p.add_argument("--tie-break-tag", default=DEFAULT_TIE_BREAK_TAG, help="Deterministic SHA-256 tie-break tag")
    p.add_argument("--out", required=True, help="Output newline-delimited selected image IDs (.txt)")
    p.add_argument("--out-merged-cache", default=None, help="Optional path to save updated merged cache (.csv.gz)")
    p.add_argument("--out-report", default=None, help="Optional JSON report with top scores and shift stats")
    args = p.parse_args()

    cached = load_quality_cache(args.cache)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.new_cache:
        incoming = load_quality_cache(args.new_cache)
        res = incremental_update(
            cached_records=cached,
            new_records=incoming,
            budget=args.budget,
            drift_drop_threshold=args.drift_threshold,
            aggregation=args.aggregation,
            top_k=args.top_k,
            tie_break_tag=args.tie_break_tag,
        )
        selected = res["selected_ids"]
        out_path.write_text("\n".join(selected) + "\n", encoding="utf-8")
        if args.out_merged_cache:
            save_quality_cache(args.out_merged_cache, res["ranked_records"])
        report = {k: v for k, v in res.items() if k not in ("ranked_records", "image_scores", "selected_ids")}
        report["selected_count"] = len(selected)
        print(json.dumps(report, indent=2))
        if res["refresh_recommended"]:
            print(
                f"[SHIFT WARNING] Incoming mean reference IoU dropped by {res['qx_drop']:.4f} "
                f"(>= {args.drift_threshold:.2f}). Consider refreshing frozen scorers.",
                file=sys.stderr,
            )
    else:
        selected, scores, ranked = rank_and_select(
            cached,
            budget=args.budget,
            aggregation=args.aggregation,
            top_k=args.top_k,
            use_percentile=not args.raw_positive_gap,
            raw_positive_gap=args.raw_positive_gap,
            tie_break_tag=args.tie_break_tag,
        )
        out_path.write_text("\n".join(selected) + "\n", encoding="utf-8")
        if args.out_merged_cache:
            save_quality_cache(args.out_merged_cache, ranked)
        report = {
            "total_images": len(scores),
            "selected_count": len(selected),
            "aggregation": args.aggregation,
            "top_score": round(scores[selected[0]], 6),
            "cutoff_score": round(scores[selected[-1]], 6),
        }
        print(json.dumps(report, indent=2))

    if args.out_report:
        Path(args.out_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {len(selected)} selected image IDs -> {out_path}")


if __name__ == "__main__":
    main()
