"""Automated dataset download for the IS-Net background-removal pipeline.

Downloads each source dataset into ``data/raw/<name>/``:

* **Supervisely Person Dataset** (Kaggle)
* **People Segmentation Dataset** (Kaggle)
* **DeepFashion Dataset** (Kaggle)
* **ModaNet** annotations (GitHub — eBay/modanet)

Authentication
--------------
``kagglehub`` reads credentials from the standard Kaggle locations:

1. Environment variables:

       export KAGGLE_USERNAME=<your kaggle username>
       export KAGGLE_KEY=<your kaggle api token>

2. Or a ``~/.kaggle/kaggle.json`` file with the same two fields, mode ``600``.

This script does **not** accept the API key as an argument or write it to disk.
If you have ever pasted your key into a chat / issue / shared notebook, rotate
it at https://www.kaggle.com/settings (Account -> API -> "Expire API Token").

Kaggle dataset slugs are not stable — pass ``--<name>-slug`` to override the
defaults below if Kaggle has renamed or relocated a dataset.

Examples
--------
    python download_data.py                          # download everything
    python download_data.py --datasets supervisely   # just one
    python download_data.py --supervisely-slug user/other-supervisely-mirror
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

# Reasonable default slugs at the time of writing. Verify against the live
# Kaggle catalogue before relying on these in production.
DEFAULT_SLUGS = {
    "supervisely": "tapakah68/supervisely-filtered-segmentation-person-dataset",
    "people_segmentation": "nikhilroxtomar/person-segmentation",
    "deepfashion": "thedevastator/deepfashion-clothing-segmentation",
}

MODANET_ANNOTATIONS = {
    "modanet2018_instances_train.json":
        "https://github.com/eBay/modanet/raw/master/annotations/modanet2018_instances_train.json",
    "modanet2018_instances_val.json":
        "https://github.com/eBay/modanet/raw/master/annotations/modanet2018_instances_val.json",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mirror_into(src: Path, dst: Path) -> None:
    """Copy the contents of ``src`` into ``dst`` without nesting an extra dir.

    kagglehub returns a cache directory; we want its *contents* under
    ``data/raw/<name>``, not the cache directory itself.
    """
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if target.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _download_url(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"[download] already present: {out.name}")
        return
    print(f"[download] {url}")
    urllib.request.urlretrieve(url, out)


# ---------------------------------------------------------------------------
# Per-dataset downloaders
# ---------------------------------------------------------------------------


def download_kaggle(slug: str, dst: Path) -> Path:
    """Download a Kaggle dataset via kagglehub and mirror it under ``dst``."""
    try:
        import kagglehub
    except ImportError as e:  # pragma: no cover
        print("[download] kagglehub is required: pip install kagglehub", file=sys.stderr)
        raise SystemExit(1) from e

    print(f"[download] kagglehub: {slug}")
    cache_path = Path(kagglehub.dataset_download(slug))
    _mirror_into(cache_path, dst)
    print(f"[download] {slug} -> {dst}")
    return dst


def download_modanet(dst: Path) -> Path:
    """Download ModaNet COCO annotation JSONs from the eBay/modanet repository."""
    ann_dir = dst / "annotations"
    for fname, url in MODANET_ANNOTATIONS.items():
        _download_url(url, ann_dir / fname)
    print(f"[download] ModaNet annotations -> {ann_dir}")
    print(
        "[download] NOTE: ModaNet image files are NOT in the eBay repo. They are\n"
        "[download] referenced from the PaperDoll dataset by URL. Use the\n"
        "[download] official scripts/download_modanet_images.py from\n"
        "[download] github.com/eBay/modanet to fetch the image set, then place\n"
        f"[download] them at {dst / 'images'}/ before running prepare_data.py."
    )
    return dst


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


ALL_DATASETS = ["supervisely", "people_segmentation", "deepfashion", "modanet"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("data/raw"),
                   help="Output directory for raw datasets (default: data/raw)")
    p.add_argument("--datasets", nargs="+", default=["all"],
                   choices=["all", *ALL_DATASETS],
                   help="Which datasets to download (default: all)")
    for name, slug in DEFAULT_SLUGS.items():
        p.add_argument(f"--{name.replace('_', '-')}-slug", dest=f"{name}_slug", default=slug,
                       help=f"Kaggle slug for {name} (default: {slug})")
    return p.parse_args()


def _safe(label: str, fn) -> bool:
    """Run ``fn``; on failure, log and continue. Returns True iff the call succeeded.

    A renamed Kaggle slug, an auth issue, or a transient network blip on one
    dataset shouldn't take down the rest of the download stage.
    """
    try:
        fn()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[download] skipping {label}: {e.__class__.__name__}: {e}")
        return False


def main() -> None:
    args = parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    targets = ALL_DATASETS if "all" in args.datasets else args.datasets

    results: dict[str, bool] = {}
    if "supervisely" in targets:
        results["supervisely"] = _safe(
            "supervisely",
            lambda: download_kaggle(args.supervisely_slug, args.root / "supervisely"),
        )
    if "people_segmentation" in targets:
        results["people_segmentation"] = _safe(
            "people_segmentation",
            lambda: download_kaggle(args.people_segmentation_slug, args.root / "people_segmentation"),
        )
    if "deepfashion" in targets:
        results["deepfashion"] = _safe(
            "deepfashion",
            lambda: download_kaggle(args.deepfashion_slug, args.root / "deepfashion"),
        )
    if "modanet" in targets:
        results["modanet"] = _safe("modanet", lambda: download_modanet(args.root / "modanet"))

    ok = [k for k, v in results.items() if v]
    failed = [k for k, v in results.items() if not v]
    print(f"[download] complete. raw data is in {args.root.resolve()}")
    print(f"[download] succeeded: {ok or '(none)'}")
    if failed:
        print(f"[download] failed:    {failed}  (re-run with --datasets {' '.join(failed)} after fixing)")


if __name__ == "__main__":
    main()
