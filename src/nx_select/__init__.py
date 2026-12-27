"""Core implementation of n--x instance-level subset selection for parcel segmentation."""

from .matching import (
    lexicographic_hungarian_match,
    mask_canvas,
    pairwise_mask_iou,
    rasterize_yolo_polygons,
)
from .selection import (
    aggregate_image_score,
    deterministic_tie_key,
    incremental_update,
    load_quality_cache,
    midrank_percentiles,
    rank_and_select,
    save_quality_cache,
)

__all__ = [
    "aggregate_image_score",
    "deterministic_tie_key",
    "incremental_update",
    "lexicographic_hungarian_match",
    "load_quality_cache",
    "mask_canvas",
    "midrank_percentiles",
    "pairwise_mask_iou",
    "rank_and_select",
    "rasterize_yolo_polygons",
    "save_quality_cache",
]
