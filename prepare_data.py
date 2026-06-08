"""Convert source datasets into the unified ``images/`` + ``masks/`` layout.

Each source dataset stores annotations differently:

* **Supervisely Person Dataset** — JSON files with polygon annotations, plus
  raw images in ``ds*/img/`` and ``ds*/ann/``.
* **DeepFashion** (segmentation subset) — pixel-level ``.png`` masks where
  every non-zero label is a clothing class.
* **ModaNet** — COCO-style annotations (``*.json``) with polygon segmentations
  for clothing categories.

This script collapses every dataset's labels into a binary foreground mask
(``person + clothing`` vs background) and emits unified per-dataset folders
that can be consumed by :class:`dataset.BgRemovalDataset`.

Usage examples::

    python prepare_data.py supervisely --src raw/supervisely --dst data/supervisely
    python prepare_data.py deepfashion --src raw/deepfashion --dst data/deepfashion
    python prepare_data.py modanet --src raw/modanet/images \\
        --ann raw/modanet/annotations/instances_train.json \\
        --dst data/modanet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_dirs(dst: Path) -> tuple[Path, Path]:
    img_dir, mask_dir = dst / "images", dst / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    return img_dir, mask_dir


def _save(image_bgr: np.ndarray, mask: np.ndarray, stem: str, img_dir: Path, mask_dir: Path) -> None:
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(mask_dir / f"{stem}.png"), (mask > 0).astype(np.uint8) * 255)


_IMG_DIR_ALIASES = ("images", "image", "img", "imgs")
_MASK_DIR_ALIASES = ("masks", "mask", "segmentations", "segmentation")
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_image_mask_dirs(src: Path, max_depth: int = 4) -> tuple[Path, Path] | None:
    """Walk ``src`` (BFS, up to ``max_depth`` levels) for sibling image/mask dirs.

    Kaggle mirrors of the same logical dataset wrap the data in 0-2 extra
    folders depending on the uploader; rather than hard-coding the path, we
    just search.
    """
    queue: list[tuple[Path, int]] = [(src, 0)]
    while queue:
        d, depth = queue.pop(0)
        try:
            children = {p.name.lower(): p for p in d.iterdir() if p.is_dir()}
        except OSError:
            continue
        img = next((children[n] for n in _IMG_DIR_ALIASES if n in children), None)
        msk = next((children[n] for n in _MASK_DIR_ALIASES if n in children), None)
        if img and msk:
            return img, msk
        if depth < max_depth:
            queue.extend((c, depth + 1) for c in children.values())
    return None


def convert_paired_binary(src_img_dir: Path, src_mask_dir: Path, prefix: str, dst: Path) -> int:
    """Pair ``<src_img_dir>/<stem>.*`` with ``<src_mask_dir>/<stem>.*`` and emit binary masks."""
    img_dir, mask_dir = _ensure_dirs(dst)
    masks_by_stem = {p.stem: p for p in src_mask_dir.iterdir() if p.suffix.lower() in _IMG_EXTS}

    count = 0
    for img_path in tqdm(sorted(src_img_dir.iterdir()), desc=prefix):
        if img_path.suffix.lower() not in _IMG_EXTS:
            continue
        mp = masks_by_stem.get(img_path.stem)
        if mp is None:
            continue
        img = cv2.imread(str(img_path))
        ann = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if img is None or ann is None:
            continue
        # Treat any non-zero pixel as foreground. Different mirrors use
        # different conventions: Supervisely uses {0, 255}, People Segmentation
        # uses {0, 1}, others use class indices {0, 1, 2, ...}.
        mask = (ann > 0).astype(np.uint8)
        if mask.sum() == 0:
            continue
        _save(img, mask, f"{prefix}_{img_path.stem}", img_dir, mask_dir)
        count += 1
    return count


# ---------------------------------------------------------------------------
# Supervisely Person
# ---------------------------------------------------------------------------


def _polygons_from_supervisely(ann: dict, h: int, w: int) -> np.ndarray:
    """Rasterize all polygon objects in a Supervisely annotation to a binary mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for obj in ann.get("objects", []):
        geom = obj.get("geometryType", "")
        points = obj.get("points", {})
        ext = points.get("exterior", [])
        ints = points.get("interior", [])
        if geom == "polygon" and ext:
            cv2.fillPoly(mask, [np.asarray(ext, dtype=np.int32)], 1)
            for hole in ints:
                cv2.fillPoly(mask, [np.asarray(hole, dtype=np.int32)], 0)
        elif geom == "bitmap":
            # Rare in this dataset; skip for simplicity.
            continue
    return mask


def convert_supervisely(src: Path, dst: Path) -> int:
    """Convert the Supervisely Person dataset.

    Two source layouts are supported:

    1. **Pre-rasterized Kaggle mirror** (e.g. ``supervisely_person_clean_2667_img``):
       sibling ``images/`` + ``masks/`` folders containing matched stems with
       binary 0/255 PNG masks. We fast-path this case via
       :func:`convert_paired_binary`.
    2. **Original Supervisely export**: ``<root>/<dsName>/{img,ann}/`` with
       polygon annotations in JSON. Falls back to polygon rasterization.
    """
    pair = _find_image_mask_dirs(src)
    if pair is not None:
        return convert_paired_binary(pair[0], pair[1], "sv", dst)

    # Original polygon-export fallback.
    img_dir, mask_dir = _ensure_dirs(dst)
    count = 0
    for ds in sorted(p for p in src.iterdir() if p.is_dir()):
        ann_dir = ds / "ann"
        im_dir = ds / "img"
        if not ann_dir.is_dir() or not im_dir.is_dir():
            continue
        for ann_path in tqdm(sorted(ann_dir.glob("*.json")), desc=ds.name):
            stem = ann_path.stem.rsplit(".", 1)[0]
            img_path = im_dir / ann_path.stem
            if not img_path.exists():
                continue
            with ann_path.open() as f:
                ann = json.load(f)
            h = ann.get("size", {}).get("height")
            w = ann.get("size", {}).get("width")
            if not h or not w:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            mask = _polygons_from_supervisely(ann, h, w)
            if mask.sum() == 0:
                continue
            _save(img, mask, f"sv_{stem}", img_dir, mask_dir)
            count += 1
    return count


# ---------------------------------------------------------------------------
# DeepFashion (pixel-level segmentation)
# ---------------------------------------------------------------------------


def convert_deepfashion(src: Path, dst: Path) -> int:
    """Treat any non-zero label in DeepFashion segmentation masks as foreground.

    Expects ``src`` to contain ``image/`` and ``annotations/`` subfolders, where
    each annotation is a PNG with class indices.
    """
    img_dir, mask_dir = _ensure_dirs(dst)
    src_img_dir = next(p for p in (src / "image", src / "images") if p.is_dir())
    src_ann_dir = next(p for p in (src / "annotations", src / "ann", src / "masks") if p.is_dir())

    count = 0
    for img_path in tqdm(sorted(src_img_dir.iterdir()), desc="deepfashion"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        ann_path = src_ann_dir / f"{img_path.stem}.png"
        if not ann_path.exists():
            continue
        img = cv2.imread(str(img_path))
        ann = cv2.imread(str(ann_path), cv2.IMREAD_UNCHANGED)
        if img is None or ann is None:
            continue
        if ann.ndim == 3:
            ann = ann[..., 0]
        mask = (ann > 0).astype(np.uint8)
        if mask.sum() == 0:
            continue
        _save(img, mask, f"df_{img_path.stem}", img_dir, mask_dir)
        count += 1
    return count


# ---------------------------------------------------------------------------
# People Segmentation (Kaggle, already binary masks)
# ---------------------------------------------------------------------------


def convert_people_segmentation(src: Path, dst: Path) -> int:
    """Convert the People Segmentation Kaggle dataset.

    The dataset already provides binary masks paired by stem with the images.
    Layout varies by mirror (extra wrapping folders, ``segmentation`` vs
    ``masks``, etc.); :func:`_find_image_mask_dirs` walks the tree to find the
    pair regardless.
    """
    pair = _find_image_mask_dirs(src)
    if pair is None:
        raise FileNotFoundError(
            f"could not locate sibling images/+masks/ folders under {src} "
            f"(searched up to 4 levels deep; aliases: {_IMG_DIR_ALIASES} / {_MASK_DIR_ALIASES})"
        )
    return convert_paired_binary(pair[0], pair[1], "ps", dst)


# ---------------------------------------------------------------------------
# ModaNet (COCO-style)
# ---------------------------------------------------------------------------


def convert_modanet(src: Path, ann_path: Path, dst: Path) -> int:
    """Rasterize ModaNet's COCO polygons into a single binary clothing mask."""
    from pycocotools import mask as coco_mask  # local import — heavy dep
    from pycocotools.coco import COCO

    img_dir, mask_dir = _ensure_dirs(dst)
    coco = COCO(str(ann_path))

    count = 0
    for img_id in tqdm(coco.getImgIds(), desc="modanet"):
        info = coco.loadImgs(img_id)[0]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        if not ann_ids:
            continue
        img_path = src / info["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = info["height"], info["width"]
        mask = np.zeros((h, w), dtype=np.uint8)
        for ann in coco.loadAnns(ann_ids):
            seg = ann.get("segmentation")
            if not seg:
                continue
            if isinstance(seg, list):  # polygon
                rles = coco_mask.frPyObjects(seg, h, w)
                m = coco_mask.decode(rles)
                if m.ndim == 3:
                    m = m.any(axis=2).astype(np.uint8)
            else:  # RLE
                m = coco_mask.decode(seg)
            mask = np.maximum(mask, m)

        if mask.sum() == 0:
            continue
        _save(img, mask, f"mn_{Path(info['file_name']).stem}", img_dir, mask_dir)
        count += 1
    return count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sv = sub.add_parser("supervisely")
    sv.add_argument("--src", type=Path, required=True)
    sv.add_argument("--dst", type=Path, default=Path("data/processed"))

    ps = sub.add_parser("people_segmentation")
    ps.add_argument("--src", type=Path, required=True)
    ps.add_argument("--dst", type=Path, default=Path("data/processed"))

    df = sub.add_parser("deepfashion")
    df.add_argument("--src", type=Path, required=True)
    df.add_argument("--dst", type=Path, default=Path("data/processed"))

    mn = sub.add_parser("modanet")
    mn.add_argument("--src", type=Path, required=True, help="folder of ModaNet images")
    mn.add_argument("--ann", type=Path, required=True, help="COCO annotations JSON")
    mn.add_argument("--dst", type=Path, default=Path("data/processed"))

    args = p.parse_args()
    if args.cmd == "supervisely":
        n = convert_supervisely(args.src, args.dst)
    elif args.cmd == "people_segmentation":
        n = convert_people_segmentation(args.src, args.dst)
    elif args.cmd == "deepfashion":
        n = convert_deepfashion(args.src, args.dst)
    else:
        n = convert_modanet(args.src, args.ann, args.dst)
    print(f"wrote {n} samples to {args.dst}")
    if n == 0:
        # Loud failure: a converter that finishes without writing anything is
        # almost always a layout-mismatch bug, not an intentional no-op.
        raise SystemExit(f"no samples were extracted from {args.src} — "
                         f"check the source layout matches what {args.cmd} expects")


if __name__ == "__main__":
    main()
