"""Portable split manifest loading, SHA-256 verification, and YOLO dataset materialization."""

from __future__ import annotations

import csv
import gzip
import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Iterable, Sequence


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split_manifest(
    manifest_path: str | Path,
    role: str | None = None,
) -> list[dict[str, str]]:
    """Load portable fixed split manifest (.csv or .csv.gz), optionally filtering by role."""
    p = Path(manifest_path)
    opener = gzip.open if p.suffix == ".gz" else open
    rows: list[dict[str, str]] = []
    with opener(p, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if role is None or row["role"] == role:
                rows.append(row)
    return rows


def load_id_list(path: str | Path) -> list[str]:
    """Load a newline-delimited list of image IDs."""
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_sample_paths(
    rows: Sequence[dict[str, str]],
    data_root: str | Path,
    labels_root: str | Path | None = None,
    verify_sha256: bool = False,
) -> list[dict[str, Any]]:
    """Resolve portable relative image/label paths against a user's local dataset root.

    Expected layout under `data_root`:
      - Images: `<data_root>/<source_relpath>`
      - YOLO-seg labels (default): replaces `/images/` with `/labels/` and image extension with `.txt`,
        or `<labels_root>/<image_id>.txt` when `labels_root` is explicitly provided.
    """
    droot = Path(data_root)
    lroot = Path(labels_root) if labels_root is not None else None
    resolved: list[dict[str, Any]] = []
    missing_images: list[str] = []
    missing_labels: list[str] = []

    for row in rows:
        rel = row["source_relpath"]
        img_path = droot / rel
        if not img_path.is_file():
            # Fallback: <data_root>/images/<image_id><ext>
            alt = droot / "images" / (row["image_id"] + Path(rel).suffix)
            if alt.is_file():
                img_path = alt
            else:
                missing_images.append(str(img_path))
                continue

        if lroot is not None:
            cand_a = lroot / (row["image_id"] + ".txt")
            cand_b = lroot / Path(rel).with_suffix(".txt")
            lbl_path = cand_a if cand_a.is_file() else cand_b
        else:
            rel_lbl = rel.replace("/images/", "/labels/")
            if rel_lbl.startswith("images/"):
                rel_lbl = "labels/" + rel_lbl[len("images/"):]
            cand_a = droot / Path(rel_lbl).with_suffix(".txt")
            cand_b = droot / "labels" / (row["image_id"] + ".txt")
            lbl_path = cand_a if cand_a.is_file() else cand_b

        if not lbl_path.is_file():
            missing_labels.append(str(lbl_path))
            continue

        if verify_sha256 and row.get("image_sha256"):
            got = sha256_file(img_path)
            if got != row["image_sha256"]:
                raise ValueError(f"Image SHA-256 mismatch for {row['image_id']}: {got} != {row['image_sha256']}")

        resolved.append(
            {
                "image_id": row["image_id"],
                "role": row["role"],
                "layout": row.get("layout", ""),
                "image_path": str(img_path.resolve()),
                "label_path": str(lbl_path.resolve()),
            }
        )

    if missing_images or missing_labels:
        raise FileNotFoundError(
            f"Missing {len(missing_images)} images and {len(missing_labels)} labels under {droot}. "
            f"First missing image: {missing_images[:1]}, first missing label: {missing_labels[:1]}"
        )
    return resolved


def materialize_yolo_dataset(
    samples: Sequence[dict[str, Any]],
    out_dir: str | Path,
    class_names: dict[int, str] | None = None,
    copy_files: bool = False,
) -> Path:
    """Create a clean YOLO-seg dataset directory and dataset.yaml for training or evaluation."""
    root = Path(out_dir).resolve()
    img_dir = root / "images"
    lbl_dir = root / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    list_lines: list[str] = []
    for sample in samples:
        src_img = Path(sample["image_path"])
        src_lbl = Path(sample["label_path"])
        dst_img = img_dir / f"{sample['image_id']}{src_img.suffix}"
        dst_lbl = lbl_dir / f"{sample['image_id']}.txt"

        for src, dst in ((src_img, dst_img), (src_lbl, dst_lbl)):
            if dst.exists() or dst.is_symlink():
                continue
            if copy_files:
                shutil.copy2(src, dst)
            else:
                try:
                    os.symlink(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
        list_lines.append(str(dst_img))

    list_txt = root / "images.txt"
    list_txt.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

    names = class_names or {0: "parcel"}
    names_block = "\n".join(f"  {k}: {v}" for k, v in sorted(names.items()))
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(
        f"path: {root}\ntrain: {list_txt}\nval: {list_txt}\nnames:\n{names_block}\n",
        encoding="utf-8",
    )
    return yaml_path
