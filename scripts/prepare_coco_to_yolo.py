#!/usr/bin/env python3
"""Convert COCO instance-segmentation JSON annotations to YOLO-seg polygon .txt labels.

Supports polygon segmentations and COCO RLE masks (LSCD, OSCD, STRIPES v1.1).
By default maps all annotated parcel instances to single class 0 (--single-class).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def _merge_polygons(polys: list[np.ndarray]) -> np.ndarray:
    """Connect multiple exterior contours into one continuous YOLO-seg polygon."""
    if len(polys) == 1:
        return polys[0]
    try:
        from ultralytics.data.converter import merge_multi_segment

        merged = merge_multi_segment([p.reshape(-1).tolist() for p in polys])
        return np.concatenate(merged, axis=0)
    except Exception:
        # Fallback: select the largest contour by area if ultralytics is not installed.
        return max(polys, key=lambda p: abs(cv2.contourArea(p.astype(np.float32))))


def _ann_to_polygon(ann: dict, width: int, height: int) -> np.ndarray | None:
    """Extract normalized (N, 2) polygon coordinates from a COCO annotation."""
    seg = ann.get("segmentation")
    polys: list[np.ndarray] = []

    if isinstance(seg, list):
        for raw in seg:
            if isinstance(raw, list) and len(raw) >= 6:
                pts = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
                if len(pts) >= 3:
                    polys.append(pts)
    elif isinstance(seg, dict):
        # Decode COCO RLE mask via pycocotools if available.
        from pycocotools import mask as mask_utils

        rle = seg
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, height, width)
        bin_mask = mask_utils.decode(rle).astype(np.uint8)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = [c.reshape(-1, 2).astype(np.float64) for c in contours if len(c) >= 3]

    if polys:
        poly = _merge_polygons(polys)
    elif "bbox" in ann and len(ann["bbox"]) == 4:
        x, y, bw, bh = ann["bbox"]
        if bw <= 0 or bh <= 0:
            return None
        poly = np.asarray([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float64)
    else:
        return None

    poly[:, 0] = np.clip(poly[:, 0] / float(width), 0.0, 1.0)
    poly[:, 1] = np.clip(poly[:, 1] / float(height), 0.0, 1.0)
    return poly


def main() -> None:
    p = argparse.ArgumentParser(description="Convert COCO instance segmentation JSON to YOLO-seg .txt labels.")
    p.add_argument("--coco-json", required=True, help="Path to COCO instances JSON file")
    p.add_argument("--out-labels", required=True, help="Output directory for YOLO-seg .txt label files")
    p.add_argument(
        "--multi-class",
        action="store_true",
        help="Preserve 0-based category indices instead of collapsing all classes to 0 (parcel)",
    )
    args = p.parse_args()

    coco = json.loads(Path(args.coco_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_labels)
    out_dir.mkdir(parents=True, exist_ok=True)

    cat_map = {c["id"]: idx for idx, c in enumerate(sorted(coco.get("categories", []), key=lambda x: x["id"]))}
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        anns_by_img[ann["image_id"]].append(ann)

    n_imgs, n_inst = 0, 0
    for img in coco.get("images", []):
        w, h = int(img["width"]), int(img["height"])
        stem = Path(img["file_name"]).stem
        lines: list[str] = []
        for ann in anns_by_img.get(img["id"], []):
            poly = _ann_to_polygon(ann, w, h)
            if poly is None or len(poly) < 3:
                continue
            cls_id = cat_map.get(ann["category_id"], 0) if args.multi_class else 0
            flat = " ".join(f"{v:.7f}" for v in poly.reshape(-1))
            lines.append(f"{cls_id} {flat}")
            n_inst += 1
        (out_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        n_imgs += 1

    print(f"[OK] Converted {n_imgs:,d} images ({n_inst:,d} parcel masks) -> {out_dir}")


if __name__ == "__main__":
    main()
