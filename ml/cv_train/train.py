"""Offline RF-DETR Small fine-tuning from a reviewed dataset (cv.eval.v2 §4–§5; cv.detector.v2 §2).

    uv run --locked --group train python train.py --dataset ROOT --config config.json --base-weights FILE.pth --out DIR

Nothing is downloaded: the base checkpoint must already be on disk and match the MD5 recorded in cv.detector.v2 §2.1.
Only ``train`` and ``val`` windows are ever written to the training folder; ``test`` is never read here.

The same configuration reproduces the *procedure*. Bit-identical weights are not claimed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from aether.cv import versions as V
from aether.cv.annotation import is_ignored
from aether.cv.canonical import canonical_bytes, canonical_sha256
from aether.cv.dataset import Dataset, build_manifest, require_outside_git
from aether.cv.detector import tile_origins

BASE_WEIGHTS_NAME = "rf-detr-small.pth"
BASE_WEIGHTS_MD5 = "fb37061c1af7bace359c91b723a8d5c1"  # cv.detector.v2 §2.1
CONFIG_VERSION = "cv.train_config.v1"
# Every choice that shapes training is explicit: upstream defaults may change between releases.
CONFIG_KEYS = {
    "config_version",
    "seed",
    "epochs",
    "batch_size",
    "grad_accum_steps",
    "lr",
    "lr_encoder",
    "weight_decay",
    "warmup_epochs",
    "multi_scale",
    "expanded_scales",
    "scale_jitter",
    "aug_config",
    "use_ema",
    "ema_decay",
    "early_stopping",
    "amp_dtype",
    "device",
}
MIN_VISIBLE = 0.25  # a clipped building keeps its chip label only if this share of its box is inside the chip (untuned)


class TrainingRefused(Exception):
    pass


def load_config(path: Path) -> dict[str, Any]:
    d = json.loads(path.read_bytes())
    if not isinstance(d, dict) or set(d) != CONFIG_KEYS or d["config_version"] != CONFIG_VERSION:
        raise TrainingRefused(f"config must have exactly the keys {sorted(CONFIG_KEYS)} and version {CONFIG_VERSION}")
    return d


def verify_base_weights(path: Path) -> str:
    if path.name != BASE_WEIGHTS_NAME or not path.is_file():
        raise TrainingRefused(f"base weights must be a local file named {BASE_WEIGHTS_NAME}")
    data = path.read_bytes()
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != BASE_WEIGHTS_MD5:
        raise TrainingRefused("base weights do not match the recorded upstream MD5")
    return hashlib.sha256(data).hexdigest()


def chip_boxes(
    boxes: list[tuple[int, int, int, int]], row: int, col: int, gsd: tuple[float, float]
) -> list[tuple[list[float], int]]:
    """Boxes of one 512 px chip as (COCO x, y, w, h in chip pixels, iscrowd).

    Boxes under 4 m are marked ``iscrowd``: rfdetr 1.13.1 drops those from its training targets.
    """
    s = V.TILE_SIZE * 100
    out = []
    for b in boxes:
        x0, y0 = max(b[0] - col * 100, 0), max(b[1] - row * 100, 0)
        x1, y1 = min(b[2] - col * 100, s), min(b[3] - row * 100, s)
        if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) < MIN_VISIBLE * (b[2] - b[0]) * (b[3] - b[1]):
            continue
        out.append(([x0 / 100, y0 / 100, (x1 - x0) / 100, (y1 - y0) / 100], int(is_ignored(b, *gsd))))
    return out


def chips(rgb: np.ndarray) -> Iterator[tuple[int, int, np.ndarray]]:
    """(row, col, uint8 3 × 512 × 512) on the inference tile grid, zero-padded on the high side as in serving."""
    s = V.TILE_SIZE
    for r in tile_origins(rgb.shape[1]):
        for c in tile_origins(rgb.shape[2]):
            chip = np.zeros((3, s, s), dtype=np.uint8)
            part = rgb[:, r : r + s, c : c + s]
            chip[:, : part.shape[1], : part.shape[2]] = part
            yield r, c, chip


def write_chips(ds: Dataset, out: Path) -> dict[str, dict[str, int]]:
    """train/valid chips in COCO layout, cut with the same tile grid as inference (cv.detector.v2 §5)."""
    from PIL import Image

    s, counts = V.TILE_SIZE, {}
    for split, folder in (("train", "train"), ("val", "valid")):
        d = out / folder
        d.mkdir(parents=True)
        images: list[dict[str, Any]] = []
        anns: list[dict[str, Any]] = []
        for t in ds.of(split):
            im = t.image
            for r, c, chip in chips(im.rgb):
                name = f"{im.window_sha256[:16]}_{r}_{c}.png"
                Image.fromarray(chip.transpose(1, 2, 0)).save(d / name)
                images.append({"id": len(images) + 1, "file_name": name, "width": s, "height": s})
                for bbox, crowd in chip_boxes(list(t.label.final), r, c, (im.gsd_x, im.gsd_y)):
                    row = {"id": len(anns) + 1, "image_id": len(images), "category_id": 0, "bbox": bbox}
                    anns.append(row | {"area": bbox[2] * bbox[3], "iscrowd": crowd, "segmentation": []})
        # Confusers are deliberately absent: 'building' is the only class a model is ever trained on.
        coco = {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "building", "supercategory": "none"}]}
        (d / "_annotations.coco.json").write_bytes(canonical_bytes(coco))
        counts[split] = {"chips": len(images), "boxes": len(anns), "ignored": sum(a["iscrowd"] for a in anns)}
    return counts


def fit(model: Any, cfg: dict[str, Any], out: Path) -> Path:
    """Run upstream training on ``out/chips`` and return the validation-selected checkpoint."""
    model.train(
        dataset_dir=str(out / "chips"),
        output_dir=str(out / "run"),
        dataset_file="roboflow",
        class_names=["building"],
        run_test=False,
        tensorboard=False,
        **{k: v for k, v in cfg.items() if k != "config_version"},
    )
    best = out / "checkpoint_best_total.pth"
    shutil.copyfile(out / "run" / "checkpoint_best_total.pth", best)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("dataset", "config", "base-weights", "out"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = build_manifest(a.dataset)  # runs every quality, leakage and licence check
    if ds.synthetic:
        raise TrainingRefused("a production model is never trained on synthetic imagery")
    base_sha = verify_base_weights(a.base_weights)
    out = require_outside_git(a.out)
    out.mkdir(parents=True, exist_ok=False)
    counts = write_chips(ds, out / "chips")

    import torch
    from rfdetr import RFDETRSmall

    model = RFDETRSmall(pretrain_weights=str(a.base_weights.resolve()), num_classes=1, device=cfg["device"])
    best = fit(model, cfg, out)
    run = {
        "run_version": "cv.train_run.v1",
        "training_dataset_sha256": ds.version,
        "annotation_version": ds.manifest["annotation_version"],
        "config": cfg,
        "training_config_sha256": canonical_sha256(cfg),
        "base_weights_sha256": base_sha,
        "base_weights_upstream_md5": BASE_WEIGHTS_MD5,
        "checkpoint_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
        "chips": counts,
        "class_mapping": {"0": "building"},
        "min_visible_fraction": MIN_VISIBLE,
        "input_size": V.TILE_SIZE,
        "preprocessing_version": V.PREPROCESS_ID,
        "detector_contract": V.DETECTOR_VERSION,
        "decoder_version": V.DECODER_ID,
        "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "bit_identical_training_claimed": False,
    }
    (out / "train_run.json").write_bytes(canonical_bytes(run))
    print(json.dumps({"checkpoint_sha256": run["checkpoint_sha256"], "chips": counts}, indent=1))


if __name__ == "__main__":
    main()
