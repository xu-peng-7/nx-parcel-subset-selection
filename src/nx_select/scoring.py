"""Frozen scorer inference and instance-level mask quality gap extraction."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .matching import (
    lexicographic_hungarian_match,
    mask_canvas,
    pairwise_mask_iou,
    parse_yolo_seg_label,
    rasterize_yolo_polygons,
)
from .selection import midrank_percentiles


def score_images_single_model(
    weights: str | Path,
    samples: Sequence[dict[str, Any]],
    imgsz: int = 640,
    conf: float = 0.05,
    iou: float = 0.70,
    max_det: int = 100,
    tau_iou: float = 0.10,
    canvas_long_side: int = 512,
    device: str = "0",
    naive_matching: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run one frozen YOLO26-seg scorer across samples and compute per-instance matched IoU."""
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import ops

    torch.set_num_threads(2)
    cv2.setNumThreads(2)

    model = YOLO(str(weights))
    if hasattr(model, "model"):
        model.model.end2end = True
    use_cuda = str(device).lower() != "cpu" and torch.cuda.is_available()

    results: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for idx, sample in enumerate(samples, 1):
        img_id = sample["image_id"]
        img_path = Path(sample["image_path"])
        lbl_path = Path(sample["label_path"])

        im = cv2.imread(str(img_path))
        if im is None:
            raise FileNotFoundError(f"Unable to read image: {img_path}")
        h0, w0 = im.shape[:2]
        w, h = mask_canvas(w0, h0, long_side=canvas_long_side)

        parsed = parse_yolo_seg_label(lbl_path)
        gt_classes = [c for c, _ in parsed]
        gt_polys = [p for _, p in parsed]
        gt_masks, rel_areas = rasterize_yolo_polygons(gt_polys, w, h)

        pred = model.predict(
            im,
            imgsz=imgsz,
            device=device,
            conf=conf,
            iou=iou,
            max_det=max_det,
            retina_masks=False,
            half=False,
            verbose=False,
        )[0]

        if pred.masks is None or len(pred.masks) == 0:
            pred_masks = np.zeros((0, h, w), dtype=np.uint8)
            pred_classes = np.zeros((0,), dtype=np.int64)
        else:
            pred_masks = (
                (ops.scale_masks(pred.masks.data[None].float(), (h, w))[0] > 0.5)
                .cpu()
                .numpy()
                .astype(np.uint8)
            )
            pred_classes = pred.boxes.cls.cpu().numpy().astype(np.int64)

        ious = pairwise_mask_iou(gt_masks, pred_masks, use_cuda=use_cuda)
        # Enforce class consistency when scoring multi-class datasets (no-op for single-class nc=1).
        if len(gt_classes) and len(pred_classes) and (len(set(gt_classes)) > 1 or (pred_classes != 0).any()):
            cls_mask = np.asarray(gt_classes)[:, None] == pred_classes[None, :]
            ious = np.where(cls_mask, ious, 0.0)

        quality, matched = lexicographic_hungarian_match(ious, threshold=tau_iou, naive=naive_matching)
        inst_rows = []
        for k, (q_val, m_idx, area) in enumerate(zip(quality, matched, rel_areas), 1):
            inst_rows.append(
                {
                    "instance_id": f"{img_id}_a{k}",
                    "relative_area": float(area),
                    "quality": float(q_val),
                    "matched": bool(m_idx >= 0),
                }
            )
        results[img_id] = {
            "image_id": img_id,
            "instances": inst_rows,
            "pred_count": int(len(pred_masks)),
        }
        if idx % 500 == 0 or idx == len(samples):
            print(f"  [score] {idx}/{len(samples)} images ({time.time() - t0:.1f}s)", flush=True)
    return results


def score_candidate_pool(
    fn_weights: str | Path,
    fx_weights: str | Path,
    samples: Sequence[dict[str, Any]],
    imgsz: int = 640,
    conf: float = 0.05,
    iou: float = 0.70,
    max_det: int = 100,
    tau_iou: float = 0.10,
    canvas_long_side: int = 512,
    device: str = "0",
    naive_matching: bool = False,
) -> list[dict[str, Any]]:
    """Score candidate images with both frozen (f_n, f_x) models and compute quality-gap records."""
    print(f"[n--x] Scoring {len(samples)} images with small scorer f_n: {fn_weights}")
    n_res = score_images_single_model(
        fn_weights,
        samples,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        tau_iou=tau_iou,
        canvas_long_side=canvas_long_side,
        device=device,
        naive_matching=naive_matching,
    )
    print(f"[n--x] Scoring {len(samples)} images with large scorer f_x: {fx_weights}")
    x_res = score_images_single_model(
        fx_weights,
        samples,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        tau_iou=tau_iou,
        canvas_long_side=canvas_long_side,
        device=device,
        naive_matching=naive_matching,
    )

    records: list[dict[str, Any]] = []
    for sample in samples:
        iid = sample["image_id"]
        for a, b in zip(n_res[iid]["instances"], x_res[iid]["instances"]):
            assert a["instance_id"] == b["instance_id"]
            gap = float(b["quality"]) - float(a["quality"])
            records.append(
                {
                    "image_id": iid,
                    "instance_id": a["instance_id"],
                    "relative_area": float(a["relative_area"]),
                    "q_n": float(a["quality"]),
                    "q_x": float(b["quality"]),
                    "gap": gap,
                    "matched_n": bool(a["matched"]),
                    "matched_x": bool(b["matched"]),
                }
            )

    ranks = midrank_percentiles([r["gap"] for r in records])
    for rec, rk in zip(records, ranks):
        rec["rank"] = float(rk)
    return records
