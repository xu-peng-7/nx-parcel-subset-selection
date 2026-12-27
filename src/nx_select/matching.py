"""Mask rasterization, pairwise mask IoU, and two-tier lexicographic Hungarian matching."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

_POPCOUNT_LUT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def mask_canvas(width: int, height: int, long_side: int = 512) -> tuple[int, int]:
    """Compute common evaluation canvas dimensions preserving aspect ratio."""
    scale = float(long_side) / float(max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def parse_yolo_seg_label(label_path: str | Path) -> list[tuple[int, np.ndarray]]:
    """Parse a YOLO-seg polygon label file into [(class_id, xy_norm_array), ...]."""
    instances: list[tuple[int, np.ndarray]] = []
    text = Path(label_path).read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return instances
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(float(parts[0]))
        coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        poly = coords.reshape(-1, 2)
        if len(poly) >= 3:
            instances.append((cls_id, np.clip(poly, 0.0, 1.0)))
    return instances


def rasterize_yolo_polygons(
    polygons: Sequence[np.ndarray],
    width: int,
    height: int,
) -> tuple[np.ndarray, list[float]]:
    """Rasterize normalized [0, 1] polygons onto a binary (N, H, W) uint8 canvas."""
    import cv2

    n = len(polygons)
    masks = np.zeros((n, height, width), dtype=np.uint8)
    rel_areas: list[float] = []
    denom = float(max(1, width * height))
    for idx, poly in enumerate(polygons):
        pts = np.rint(np.asarray(poly, dtype=np.float64) * np.array([width - 1, height - 1])).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(masks[idx], [pts], 1)
        rel_areas.append(float(masks[idx].sum()) / denom)
    return masks, rel_areas


def pairwise_mask_iou(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    use_cuda: bool = False,
) -> np.ndarray:
    """Compute exact (N_gt, N_pred) binary mask IoU matrix.

    Uses bit-packed popcount on CPU (exact and memory-efficient) or float32 matmul on CUDA.
    """
    n_gt, n_pred = len(gt_masks), len(pred_masks)
    if n_gt == 0 or n_pred == 0:
        return np.zeros((n_gt, n_pred), dtype=np.float64)

    if use_cuda:
        import torch

        if torch.cuda.is_available():
            left = torch.from_numpy(gt_masks).to(device="cuda", dtype=torch.float32).flatten(1)
            right = torch.from_numpy(pred_masks).to(device="cuda", dtype=torch.float32).flatten(1)
            inter = (left @ right.T).to(torch.int64).cpu().numpy()
            gt_area = left.sum(dim=1).to(torch.int64).cpu().numpy()
            pred_area = right.sum(dim=1).to(torch.int64).cpu().numpy()
            union = gt_area[:, None] + pred_area[None, :] - inter
            return np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)

    gt_bin = (gt_masks > 0).astype(np.uint8)
    pred_bin = (pred_masks > 0).astype(np.uint8)
    gt_area = gt_bin.reshape(n_gt, -1).sum(axis=1, dtype=np.int64)
    pred_area = pred_bin.reshape(n_pred, -1).sum(axis=1, dtype=np.int64)
    gt_pack = np.packbits(gt_bin.reshape(n_gt, -1), axis=1)
    pred_pack = np.packbits(pred_bin.reshape(n_pred, -1), axis=1)
    inter = np.zeros((n_gt, n_pred), dtype=np.int64)
    for i in range(n_gt):
        inter[i] = _POPCOUNT_LUT[pred_pack & gt_pack[i]].sum(axis=1, dtype=np.int64)
    union = gt_area[:, None] + pred_area[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)


def lexicographic_hungarian_match(
    ious: np.ndarray,
    threshold: float = 0.10,
    naive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-tier lexicographic bipartite matching between GT and predicted masks.

    Matches Eq. (4)-(5) of the paper:
      - Tier 1: maximize the number of valid pairs with IoU >= threshold.
      - Tier 2: among maximum-cardinality matchings, maximize total mask IoU.
      - Unmatched ground-truth masks receive quality 0.0 and index -1.

    Setting naive=True reproduces the ablation without the cardinality offset.
    """
    arr = np.asarray(ious, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D IoU matrix, got shape {arr.shape}")
    n_gt, n_pred = arr.shape
    quality = np.zeros(n_gt, dtype=np.float64)
    matched = np.full(n_gt, -1, dtype=np.int64)
    if n_gt == 0 or n_pred == 0:
        return quality, matched

    valid = arr >= threshold
    offset = 0.0 if naive else float(1 + min(n_gt, n_pred))
    reward = np.where(valid, offset + arr, 0.0)
    # Pad with n_gt dummy zero-reward columns so any GT mask may remain unmatched.
    from scipy.optimize import linear_sum_assignment

    padded = np.concatenate([reward, np.zeros((n_gt, n_gt), dtype=np.float64)], axis=1)
    rows, cols = linear_sum_assignment(-padded)
    for r, c in zip(rows, cols):
        if c < n_pred and valid[r, c]:
            quality[r] = float(arr[r, c])
            matched[r] = int(c)
    return quality, matched
