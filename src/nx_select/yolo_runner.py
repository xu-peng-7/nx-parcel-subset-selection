"""Deterministic YOLO26-seg training, 640px evaluation, and standalone parcel inference."""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any


def train_yolo26_seg(
    arch_yaml: str | Path,
    data_yaml: str | Path,
    project_dir: str | Path,
    run_name: str,
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 8,
    seed: int = 42,
    device: str = "0",
    workers: int = 2,
    nc: int = 1,
    lr0: float = 0.01,
    lrf: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 0.0005,
    warmup_epochs: float = 3.0,
    close_mosaic: int = 10,
) -> dict[str, Any]:
    """Train a YOLO26-seg scorer (512px/60ep) or student (640px/100ep) from scratch.

    Matches the exact deterministic FP32 protocol in Table 3 of the paper:
      - Fresh random initialization (pretrained=False), end2end=True, reg_max=1.
      - SGD with cosine LR decay, batch=nbs=8, exact shuffled one-pass sampler per epoch.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import yaml
    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.models.yolo.segment.train import SegmentationTrainer
    from ultralytics.nn.tasks import SegmentationModel
    from ultralytics.utils.torch_utils import init_seeds

    torch.set_num_threads(2)
    arch = yaml.safe_load(Path(arch_yaml).read_text(encoding="utf-8"))

    class DeterministicSegTrainer(SegmentationTrainer):
        def setup_model(self):
            init_seeds(seed, deterministic=True)
            self.model = SegmentationModel(copy.deepcopy(arch), nc=nc, ch=3, verbose=False)
            self.model.end2end = True

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            loader = super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)
            if mode != "train":
                return loader
            dataset = loader.dataset
            loader.close()
            sampler = torch.utils.data.RandomSampler(
                dataset,
                replacement=False,
                generator=torch.Generator().manual_seed(seed),
            )
            return InfiniteDataLoader(
                dataset,
                batch_size=batch,
                sampler=sampler,
                drop_last=False,
                num_workers=workers,
                pin_memory=True,
                worker_init_fn=seed_worker,
                collate_fn=dataset.collate_fn,
                generator=torch.Generator().manual_seed(seed + 10000),
            )

        def validate(self):
            return self.metrics, -float(self.loss.detach().cpu().mean())

        def final_eval(self):
            return None

    overrides = dict(
        model=str(Path(arch_yaml).resolve()),
        data=str(Path(data_yaml).resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        nbs=batch,
        amp=False,
        optimizer="SGD",
        lr0=lr0,
        lrf=lrf,
        momentum=momentum,
        weight_decay=weight_decay,
        workers=workers,
        seed=seed,
        deterministic=True,
        pretrained=False,
        resume=False,
        patience=0,
        val=False,
        plots=False,
        save=True,
        save_period=-1,
        close_mosaic=close_mosaic,
        warmup_epochs=warmup_epochs,
        cos_lr=True,
        cache=False,
        device=device,
        project=str(Path(project_dir).resolve()),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )

    t0 = time.time()
    trainer = DeterministicSegTrainer(overrides=overrides)
    trainer.train()
    elapsed = time.time() - t0
    last_weights = Path(trainer.last).resolve()
    if not last_weights.is_file():
        raise FileNotFoundError(f"Expected checkpoint not found: {last_weights}")
    return {
        "weights": str(last_weights),
        "epochs": epochs,
        "imgsz": imgsz,
        "seed": seed,
        "train_seconds": round(elapsed, 2),
    }


def evaluate_yolo26_seg(
    weights: str | Path,
    data_yaml: str | Path,
    imgsz: int = 640,
    batch: int = 8,
    conf: float = 0.001,
    iou: float = 0.70,
    max_det: int = 300,
    device: str = "0",
    save_dir: str | Path | None = None,
) -> dict[str, float]:
    """Evaluate a trained YOLO26-seg checkpoint at 640px (paper Table 4 / Table A2 protocol)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    if hasattr(model, "model"):
        model.model.end2end = True

    kwargs: dict[str, Any] = dict(
        data=str(Path(data_yaml).resolve()),
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        plots=False,
        save_json=False,
        conf=conf,
        iou=iou,
        max_det=max_det,
        half=False,
        verbose=False,
    )
    if save_dir is not None:
        p = Path(save_dir).resolve()
        kwargs["project"] = str(p.parent)
        kwargs["name"] = p.name
        kwargs["exist_ok"] = True

    res = model.val(**kwargs)
    rd = res.results_dict
    return {
        "mask_ap50": round(100.0 * float(rd["metrics/mAP50(M)"]), 4),
        "coco_mask_ap": round(100.0 * float(rd["metrics/mAP50-95(M)"]), 4),
        "box_ap50": round(100.0 * float(rd["metrics/mAP50(B)"]), 4),
    }


def run_inference(
    weights: str | Path,
    source: str | Path,
    out_dir: str | Path,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.70,
    max_det: int = 100,
    device: str = "0",
    save_vis: bool = True,
    save_json: bool = True,
) -> list[dict[str, Any]]:
    """Run standalone parcel instance segmentation inference on an image or folder."""
    import cv2
    from ultralytics import YOLO

    src = Path(source)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if save_vis:
        (out / "vis").mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if src.is_file():
        image_paths = [src]
    elif src.is_dir():
        image_paths = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in exts)
    else:
        raise FileNotFoundError(f"Inference source not found: {src}")

    if not image_paths:
        raise FileNotFoundError(f"No images found under: {src}")

    model = YOLO(str(weights))
    if hasattr(model, "model"):
        model.model.end2end = True

    summaries: list[dict[str, Any]] = []
    for img_path in image_paths:
        t0 = time.time()
        pred = model.predict(
            str(img_path),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            half=False,
            device=device,
            verbose=False,
        )[0]
        ms = (time.time() - t0) * 1000.0

        instances = []
        n_det = 0 if pred.boxes is None else len(pred.boxes)
        polys = pred.masks.xy if pred.masks is not None else [None] * n_det
        for idx in range(n_det):
            box = pred.boxes.xyxy[idx].cpu().tolist()
            score = float(pred.boxes.conf[idx].cpu().item())
            cls_id = int(pred.boxes.cls[idx].cpu().item())
            poly = polys[idx].round(2).tolist() if polys[idx] is not None else []
            instances.append(
                {
                    "id": idx + 1,
                    "class_id": cls_id,
                    "confidence": round(score, 4),
                    "bbox_xyxy": [round(v, 2) for v in box],
                    "polygon_xy": poly,
                }
            )

        record = {
            "image": img_path.name,
            "num_parcels": len(instances),
            "inference_ms": round(ms, 2),
            "instances": instances,
        }
        summaries.append(record)

        if save_vis:
            vis = pred.plot(labels=True, boxes=True, masks=True)
            cv2.imwrite(str(out / "vis" / f"{img_path.stem}_seg.png"), vis)

    if save_json:
        (out / "predictions.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries
