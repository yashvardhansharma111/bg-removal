"""End-to-end orchestrator: download -> preprocess -> train.

This is a thin wrapper that calls the individual stage scripts so each stage
remains independently runnable. Steps are skip-aware: a stage whose output
already exists is not repeated unless ``--force`` is given.

Examples
--------
    # Run the whole pipeline with defaults:
    python run_pipeline.py

    # Skip download (you already have data/raw populated) and only run
    # preprocessing + training:
    python run_pipeline.py --skip download

    # Override training hyperparameters; everything else is forwarded as-is:
    python run_pipeline.py --epochs 40 --batch-size 16 --image-size 768

Authentication note
-------------------
The download stage uses ``kagglehub``, which expects ``KAGGLE_USERNAME`` and
``KAGGLE_KEY`` to be set (or ``~/.kaggle/kaggle.json`` to be present). This
orchestrator does not handle credentials — set them in your shell before
running.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


STAGES = ("download", "preprocess", "train")


# ---------------------------------------------------------------------------
# Shell helpers
# ---------------------------------------------------------------------------


def _run(cmd: list[str]) -> None:
    print(f"\n[pipeline] $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run([str(c) for c in cmd])
    if result.returncode != 0:
        raise SystemExit(f"[pipeline] step failed with exit code {result.returncode}: {cmd[0]}")


def _run_soft(label: str, cmd: list[str]) -> bool:
    """Like ``_run`` but logs and continues on failure. Returns True on success."""
    print(f"\n[pipeline] $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run([str(c) for c in cmd])
    if result.returncode != 0:
        print(f"[pipeline] {label} failed (exit {result.returncode}); continuing with remaining datasets")
        return False
    return True


def _has_pairs(processed_dir: Path) -> bool:
    img_dir, mask_dir = processed_dir / "images", processed_dir / "masks"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        return False
    return any(img_dir.iterdir()) and any(mask_dir.iterdir())


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_download(args: argparse.Namespace) -> None:
    raw = args.raw_root
    if not args.force and any(raw.glob("*/")):
        existing = [p.name for p in raw.iterdir() if p.is_dir()]
        print(f"[pipeline] data/raw already populated ({existing}); pass --force to redownload")
        return
    _run([sys.executable, "download_data.py", "--root", raw])


def stage_preprocess(args: argparse.Namespace) -> None:
    raw, processed = args.raw_root, args.processed_root
    if not args.force and _has_pairs(processed):
        print(f"[pipeline] {processed} already has image/mask pairs; pass --force to rebuild")
        return

    if args.force and processed.exists():
        # Only clear the unified output, never the raw downloads.
        for sub in ("images", "masks"):
            shutil.rmtree(processed / sub, ignore_errors=True)

    results: dict[str, bool | None] = {}

    sv = raw / "supervisely"
    if sv.is_dir():
        results["supervisely"] = _run_soft(
            "supervisely",
            [sys.executable, "prepare_data.py", "supervisely", "--src", sv, "--dst", processed],
        )
    else:
        print(f"[pipeline] skipping supervisely (not present at {sv})")

    ps = raw / "people_segmentation"
    if ps.is_dir():
        results["people_segmentation"] = _run_soft(
            "people_segmentation",
            [sys.executable, "prepare_data.py", "people_segmentation", "--src", ps, "--dst", processed],
        )
    else:
        print(f"[pipeline] skipping people_segmentation (not present at {ps})")

    df = raw / "deepfashion"
    if df.is_dir():
        results["deepfashion"] = _run_soft(
            "deepfashion",
            [sys.executable, "prepare_data.py", "deepfashion", "--src", df, "--dst", processed],
        )
    else:
        print(f"[pipeline] skipping deepfashion (not present at {df})")

    mn = raw / "modanet"
    mn_imgs = mn / "images"
    mn_ann = mn / "annotations" / "modanet2018_instances_train.json"
    if mn_imgs.is_dir() and mn_ann.exists():
        results["modanet"] = _run_soft(
            "modanet",
            [sys.executable, "prepare_data.py", "modanet",
             "--src", mn_imgs, "--ann", mn_ann, "--dst", processed],
        )
    else:
        print(f"[pipeline] skipping modanet (need {mn_imgs} and {mn_ann})")

    ok = [k for k, v in results.items() if v]
    failed = [k for k, v in results.items() if v is False]
    print(f"[pipeline] preprocess summary: succeeded={ok or '(none)'}  failed={failed or '(none)'}")

    if not _has_pairs(processed):
        raise SystemExit(f"[pipeline] no samples were produced under {processed}")


def stage_train(args: argparse.Namespace) -> None:
    out = args.checkpoints
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "train.py",
        "--data", args.processed_root,
        "--out", out,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--image-size", str(args.image_size),
        "--num-workers", str(args.num_workers),
    ]
    if args.pretrained:
        cmd += ["--pretrained", str(args.pretrained)]
    if args.amp:
        cmd += ["--amp"]
    if args.resume:
        cmd += ["--resume", str(args.resume)]
    _run(cmd)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    p.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    p.add_argument("--skip", nargs="+", choices=STAGES, default=[],
                   help="Stage(s) to skip")
    p.add_argument("--only", nargs="+", choices=STAGES, default=None,
                   help="Run only these stage(s); overrides --skip")
    p.add_argument("--force", action="store_true",
                   help="Re-run stages even if their outputs already exist")

    # Forwarded training options
    p.add_argument("--pretrained", type=Path, default=None,
                   help="Optional path to IS-Net pretrained weights")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    selected = list(args.only) if args.only else [s for s in STAGES if s not in args.skip]
    print(f"[pipeline] running stages: {selected}")
    if "download" in selected:
        stage_download(args)
    if "preprocess" in selected:
        stage_preprocess(args)
    if "train" in selected:
        stage_train(args)
    print("[pipeline] done.")


if __name__ == "__main__":
    main()
