"""Fast CPU unit tests for n--x matching, ranking, caching, and shift detection."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nx_select.data import load_id_list, load_split_manifest
from nx_select.matching import lexicographic_hungarian_match, mask_canvas, pairwise_mask_iou
from nx_select.selection import (
    aggregate_image_score,
    incremental_update,
    load_quality_cache,
    midrank_percentiles,
    rank_and_select,
)


def test_mask_canvas_preserves_aspect_ratio():
    assert mask_canvas(1024, 512, 512) == (512, 256)
    assert mask_canvas(2736, 3648, 512) == (384, 512)


def test_pairwise_mask_iou_exact():
    gt = np.zeros((2, 8, 8), dtype=np.uint8)
    gt[0, :4, :4] = 1
    gt[1, 4:, 4:] = 1
    pred = np.zeros((2, 8, 8), dtype=np.uint8)
    pred[0, :4, :2] = 1  # half of gt[0] -> IoU = 8 / 16 = 0.5
    pred[1, 4:, 4:] = 1  # exact match to gt[1] -> IoU = 1.0
    ious = pairwise_mask_iou(gt, pred, use_cuda=False)
    assert np.allclose(ious, [[0.5, 0.0], [0.0, 1.0]])


def test_lexicographic_matching_prioritizes_cardinality():
    # Two GT masks, two predictions:
    # Pair (0,0)=0.90 vs two valid matches (0,1)=0.35 and (1,0)=0.35 (sum=0.70 < 0.90).
    # Lexicographic matching (Eq. 4-5) maximizes cardinality first (2 matches), whereas naive picks 1 match.
    ious = np.array([[0.90, 0.35], [0.35, 0.05]])
    q_lex, m_lex = lexicographic_hungarian_match(ious, threshold=0.10, naive=False)
    q_naive, m_naive = lexicographic_hungarian_match(ious, threshold=0.10, naive=True)
    assert list(m_lex) == [1, 0] and np.allclose(q_lex, [0.35, 0.35])
    assert list(m_naive) == [0, -1] and np.allclose(q_naive, [0.90, 0.0])


def test_midrank_percentiles_and_top3_aggregation():
    pct = midrank_percentiles([0.1, 0.2, 0.2, 0.8])
    assert np.allclose(pct, [0.0, 0.5, 0.5, 1.0])
    # Fewer than 3 instances are zero-padded in Top-3/3
    assert np.isclose(aggregate_image_score([0.9, 0.6], mode="top3"), 0.5)
    assert np.isclose(aggregate_image_score([0.9, 0.6], mode="adaptive_topk", top_k=3), 0.75)
    assert np.isclose(aggregate_image_score([0.9, 0.6, 0.3, 0.1], mode="top3"), 0.6)


def test_incremental_update_matches_batch_and_flags_drift():
    cached = [
        {"image_id": "img1", "instance_id": "i1", "q_n": 0.4, "q_x": 0.9},
        {"image_id": "img2", "instance_id": "i2", "q_n": 0.5, "q_x": 0.8},
    ]
    incoming_shifted = [
        {"image_id": "img3", "instance_id": "i3", "q_n": 0.2, "q_x": 0.55},  # mean q_x drops 0.85 -> 0.55
    ]
    inc = incremental_update(cached, incoming_shifted, budget=2, drift_drop_threshold=0.10)
    batch_sel, _, _ = rank_and_select(cached + incoming_shifted, budget=2)
    assert inc["selected_ids"] == batch_sel
    assert inc["refresh_recommended"] is True
    assert np.isclose(inc["qx_drop"], 0.30)


def test_lscd_cache_reproduces_exact_manifest_top839():
    records = load_quality_cache(ROOT / "caches" / "lscd_quality.csv.gz")
    assert len(records) == 57786
    selected, _, _ = rank_and_select(records, budget=839, aggregation="top3")
    ref = load_id_list(ROOT / "manifests" / "selections" / "lscd_nx_839.txt")
    assert set(selected) == set(ref) and selected == ref

    splits = load_split_manifest(ROOT / "manifests" / "lscd_splits.csv.gz")
    assert sum(1 for r in splits if r["role"] == "pool") == 5450
    assert sum(1 for r in splits if r["role"] == "test") == 800
