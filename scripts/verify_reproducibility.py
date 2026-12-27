#!/usr/bin/env python3
"""Zero-GPU reproducibility check: verifies caches -> exact Top-839 selections & paper summary tables."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nx_select.data import load_id_list, load_split_manifest
from nx_select.selection import load_quality_cache, rank_and_select


def main() -> None:
    print("=== 1. Verifying Split Manifests & Cached Scores -> Exact Top-839 Selections ===")
    expected = {
        "lscd": (1258, 5450, 800, 57786),
        "oscd": (1258, 5314, 771, 107929),
        "stripes": (1258, 9020, 800, 296786),
    }
    for ds, (n_base, n_pool, n_test, n_inst) in expected.items():
        t0 = time.time()
        all_rows = load_split_manifest(ROOT / "manifests" / f"{ds}_splits.csv.gz")
        counts = {r: sum(1 for x in all_rows if x["role"] == r) for r in ("base", "pool", "test")}
        assert (counts["base"], counts["pool"], counts["test"]) == (n_base, n_pool, n_test), f"{ds}: {counts}"

        # Ensure disjoint image IDs & duplicate groups between pool and test
        pool_rows = [x for x in all_rows if x["role"] == "pool"]
        test_rows = [x for x in all_rows if x["role"] == "test"]
        assert {x["image_id"] for x in pool_rows}.isdisjoint({x["image_id"] for x in test_rows})
        assert {x["duplicate_group"] for x in pool_rows}.isdisjoint({x["duplicate_group"] for x in test_rows})

        records = load_quality_cache(ROOT / "caches" / f"{ds}_quality.csv.gz")
        assert len(records) == n_inst, f"{ds}: expected {n_inst} instances, got {len(records)}"

        sel, scores, _ = rank_and_select(records, budget=839, aggregation="top3")
        ref_ids = load_id_list(ROOT / "manifests" / "selections" / f"{ds}_nx_839.txt")
        assert sel == ref_ids, f"{ds}: recomputed Top-839 selection does not match manifest!"

        pos_top3 = sum(1 for r in records if r["gap"] > 0) / len(records) * 100.0
        print(
            f"  [PASS] {ds.upper():7s} | base={n_base}, pool={n_pool}, test={n_test}, "
            f"masks={n_inst:,d} | Top-839 exact match (100%) | g>0={pos_top3:.1f}% | {time.time()-t0:.2f}s"
        )

    print("\n=== 2. Verifying Paper Table 4 Five-Seed Main Results ===")
    stats = json.loads((ROOT / "results" / "five_seed_summary.json").read_text(encoding="utf-8"))
    ap50 = stats["ap50"]["table"]
    print(f"  {'Method':12s} | {'LSCD':13s} | {'OSCD':13s} | {'STRIPES':13s} | {'Macro AP50':13s}")
    print("  " + "-" * 74)
    for key, label in [
        ("random", "Random"),
        ("tfdp", "TFDP"),
        ("ccs", "CCS+AUM"),
        ("rho", "RHO-LOSS"),
        ("nx", "n--x (Ours)"),
    ]:
        row = ap50[key]
        fmt = lambda d: f"{d['mean']:.2f} +/- {d['sd']:.2f}"
        print(
            f"  {label:12s} | {fmt(row['lscd']):13s} | {fmt(row['oscd']):13s} | "
            f"{fmt(row['stripes']):13s} | {fmt(row['macro']):13s}"
        )
    assert ap50["nx"]["macro"]["mean"] == 86.46 and ap50["nx"]["macro"]["sd"] == 0.15
    print("\n[ALL CHECKS PASSED]")


if __name__ == "__main__":
    main()
