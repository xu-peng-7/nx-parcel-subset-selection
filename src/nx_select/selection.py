"""Instance-level gap percentile normalization, Top-3/3 aggregation, and incremental selection."""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

DEFAULT_TIE_BREAK_TAG = "grid-selection-20261114"
CACHE_FIELDNAMES = [
    "image_id",
    "instance_id",
    "relative_area",
    "q_n",
    "q_x",
    "gap",
    "matched_n",
    "matched_x",
    "rank",
]


def deterministic_tie_key(image_id: str, tag: str = DEFAULT_TIE_BREAK_TAG) -> str:
    """Deterministic SHA-256 tie-breaker matching the paper's selection protocol."""
    return hashlib.sha256(f"{tag}:{image_id}".encode("utf-8")).hexdigest()


def midrank_percentiles(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert 1D values into midrank percentiles in [0, 1] with exact tie averaging."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input values must be finite")
    m = len(arr)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if m == 1:
        return np.array([0.5], dtype=np.float64)

    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    pct = np.empty(m, dtype=np.float64)
    i = 0
    while i < m:
        j = i + 1
        while j < m and sorted_vals[j] == sorted_vals[i]:
            j += 1
        # Average 1-based rank is (i + 1 + j) / 2; normalize by (m - 1).
        pct[order[i:j]] = (0.5 * (i + 1 + j) - 1.0) / float(m - 1)
        i = j
    return pct


def aggregate_image_score(
    instance_values: Sequence[float],
    mode: str = "top3",
    top_k: int = 3,
) -> float:
    """Aggregate instance-level percentile (or raw gap) values into an image score.

    Modes:
      - 'top3' (default, paper Eq. 7): sum of top-3 values divided by 3 (zero-padded if < 3).
      - 'topk': sum of top-k values divided by k (zero-padded if < k).
      - 'adaptive_topk': sum of top-k values divided by min(k, m).
      - 'mean': arithmetic mean across all instances in the image.
      - 'sum': unbounded sum across all instances in the image.
    """
    vals = sorted((float(v) for v in instance_values), reverse=True)
    if not vals:
        return 0.0
    if mode == "top3":
        return float(math.fsum(vals[:3]) / 3.0)
    if mode == "topk":
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        return float(math.fsum(vals[:top_k]) / float(top_k))
    if mode == "adaptive_topk":
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        denom = float(min(top_k, len(vals)))
        return float(math.fsum(vals[:top_k]) / denom)
    if mode == "mean":
        return float(math.fsum(vals) / float(len(vals)))
    if mode == "sum":
        return float(math.fsum(vals))
    raise ValueError(f"Unsupported aggregation mode: {mode}")


def load_quality_cache(path: str | Path) -> list[dict[str, Any]]:
    """Load cached instance-level (q_n, q_x, gap) records from .csv or .csv.gz."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    records: list[dict[str, Any]] = []
    with opener(p, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            q_n = float(row["q_n"])
            q_x = float(row["q_x"])
            gap = float(row["gap"]) if "gap" in row and row["gap"] != "" else (q_x - q_n)
            rec = {
                "image_id": row["image_id"],
                "instance_id": row["instance_id"],
                "relative_area": float(row.get("relative_area", 0.0)),
                "q_n": q_n,
                "q_x": q_x,
                "gap": gap,
                "matched_n": str(row.get("matched_n", "")).lower() in ("true", "1"),
                "matched_x": str(row.get("matched_x", "")).lower() in ("true", "1"),
            }
            if "rank" in row and row["rank"] != "":
                rec["rank"] = float(row["rank"])
            records.append(rec)
    return records


def save_quality_cache(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    """Save instance-level quality records to .csv or .csv.gz."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "wt", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CACHE_FIELDNAMES)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in CACHE_FIELDNAMES})


def rank_and_select(
    records: Sequence[dict[str, Any]],
    budget: int = 839,
    aggregation: str = "top3",
    top_k: int = 3,
    use_percentile: bool = True,
    raw_positive_gap: bool = False,
    tie_break_tag: str = DEFAULT_TIE_BREAK_TAG,
    allowed_image_ids: set[str] | None = None,
) -> tuple[list[str], dict[str, float], list[dict[str, Any]]]:
    """Execute Algorithm 1 ranking and Top-B selection from instance-level records.

    Returns:
        selected_ids: Top-B image IDs in descending score order.
        image_scores: Mapping image_id -> aggregated score.
        ranked_records: Copy of records with updated pool-wide 'rank' field.
    """
    filtered = [
        dict(r) for r in records
        if allowed_image_ids is None or r["image_id"] in allowed_image_ids
    ]
    if not filtered:
        raise ValueError("No instance records available after filtering")

    gaps = np.array([float(r["q_x"]) - float(r["q_n"]) for r in filtered], dtype=np.float64)
    if use_percentile:
        inst_vals = midrank_percentiles(gaps)
    elif raw_positive_gap:
        inst_vals = np.maximum(gaps, 0.0)
    else:
        inst_vals = gaps

    grouped: dict[str, list[float]] = defaultdict(list)
    for rec, gap, val in zip(filtered, gaps, inst_vals):
        rec["gap"] = float(gap)
        rec["rank"] = float(val)
        grouped[rec["image_id"]].append(float(val))

    if allowed_image_ids is not None:
        for iid in allowed_image_ids:
            grouped.setdefault(iid, [])

    image_scores = {
        iid: aggregate_image_score(vals, mode=aggregation, top_k=top_k)
        for iid, vals in grouped.items()
    }
    ordered = sorted(
        image_scores.keys(),
        key=lambda iid: (-image_scores[iid], deterministic_tie_key(iid, tag=tie_break_tag)),
    )
    if budget > len(ordered):
        raise ValueError(f"Requested budget {budget} exceeds candidate pool size {len(ordered)}")
    return ordered[:budget], image_scores, filtered


def incremental_update(
    cached_records: Sequence[dict[str, Any]],
    new_records: Sequence[dict[str, Any]],
    budget: int = 839,
    drift_drop_threshold: float = 0.10,
    aggregation: str = "top3",
    top_k: int = 3,
    tie_break_tag: str = DEFAULT_TIE_BREAK_TAG,
) -> dict[str, Any]:
    """Merge newly scored instances into cache, rerank on CPU, and flag reference-IoU drift.

    Implements the incremental expansion and shift-monitoring check in Algorithm 1:
      - Zero GPU re-scoring on previously cached images.
      - Computes mean reference-model IoU q_bar_x on the incoming batch vs. the existing cache.
      - Flags `refresh_recommended = True` if incoming mean q_x drops by >= drift_drop_threshold.
    """
    existing_ids = {r["image_id"] for r in cached_records}
    new_ids = {r["image_id"] for r in new_records}
    overlap = existing_ids & new_ids
    if overlap:
        raise ValueError(f"Incoming batch overlaps cached image IDs ({len(overlap)} duplicates)")

    cached_mean_qx = float(np.mean([float(r["q_x"]) for r in cached_records])) if cached_records else 0.0
    incoming_mean_qx = float(np.mean([float(r["q_x"]) for r in new_records])) if new_records else 0.0
    qx_drop = cached_mean_qx - incoming_mean_qx
    refresh_recommended = bool(qx_drop >= drift_drop_threshold)

    merged = list(cached_records) + list(new_records)
    selected, image_scores, ranked_records = rank_and_select(
        merged,
        budget=budget,
        aggregation=aggregation,
        top_k=top_k,
        tie_break_tag=tie_break_tag,
    )
    return {
        "selected_ids": selected,
        "image_scores": image_scores,
        "ranked_records": ranked_records,
        "cached_images": len(existing_ids),
        "incoming_images": len(new_ids),
        "total_images": len(existing_ids) + len(new_ids),
        "cached_mean_qx": round(cached_mean_qx, 5),
        "incoming_mean_qx": round(incoming_mean_qx, 5),
        "qx_drop": round(qx_drop, 5),
        "drift_drop_threshold": drift_drop_threshold,
        "refresh_recommended": refresh_recommended,
    }
