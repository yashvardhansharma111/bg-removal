"""BiRefNet-based background removal inference.

Model is downloaded automatically from HuggingFace Hub on first run and cached
locally. No manual weight management needed.

Available model IDs (best → good):
    ZhengPeng7/BiRefNet-portrait   portrait / person / clothing (recommended)
    ZhengPeng7/BiRefNet            general-purpose
    ZhengPeng7/BiRefNet-HR         high-resolution variant
    briaai/RMBG-2.0                BRIA (non-commercial licence)

CLI example::

    python inference.py --input photo.jpg --output cutout.png
    python inference.py --model-id ZhengPeng7/BiRefNet --input photo.jpg --output cutout.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_ID = "ZhengPeng7/BiRefNet-portrait"


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------


def resolve_device(requested: str | torch.device | None) -> torch.device:
    if requested is None or requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = requested if isinstance(requested, torch.device) else torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        print("[device] WARNING: CUDA requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    return dev


def log_device(device: torch.device) -> None:
    print(f"[device] using {device}")
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        name = torch.cuda.get_device_name(idx)
        total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        print(f"[device] gpu[{idx}] = {name}  vram={total_gb:.1f} GiB")


# ---------------------------------------------------------------------------
# Pre / post processing
# ---------------------------------------------------------------------------


def _preprocess(img_rgb: np.ndarray, size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Resize, normalise, and batch-dim an RGB uint8 array for BiRefNet."""
    h0, w0 = img_rgb.shape[:2]
    img = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return tensor, (h0, w0)


def _postprocess_mask(
    pred: torch.Tensor,
    original_hw: tuple[int, int],
    threshold: float = 0.5,
    feather: int = 3,
) -> np.ndarray:
    """Convert a (1,1,H,W) logit tensor to a uint8 alpha matte at the original size."""
    prob = torch.sigmoid(pred)[0, 0].float().detach().cpu().numpy()
    h0, w0 = original_hw
    prob = cv2.resize(prob, (w0, h0), interpolation=cv2.INTER_LINEAR)

    alpha = (prob > threshold).astype(np.float32)
    if feather > 0:
        k = max(1, feather * 2 + 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        # Keep the confident core at full opacity; only soften the boundary.
        alpha = np.clip(alpha + (prob > 0.9).astype(np.float32), 0.0, 1.0)

    return (alpha * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# BackgroundRemover
# ---------------------------------------------------------------------------


class BackgroundRemover:
    """BiRefNet background remover.

    Weights are downloaded from HuggingFace Hub on the first call and cached
    at ``~/.cache/huggingface/``. Subsequent loads are instant.

    Parameters
    ----------
    model_id:
        HuggingFace model repo, e.g. ``"ZhengPeng7/BiRefNet-portrait"``.
    device:
        ``"auto"`` (default), ``"cuda"``, ``"cuda:0"``, or ``"cpu"``.
    image_size:
        Square resolution fed to the model. BiRefNet was trained at 1024.
        Drop to 768 if you run out of VRAM.
    amp:
        Enable AMP (fp16) on CUDA for faster inference. Silently disabled on CPU.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | torch.device | None = None,
        image_size: int = 1024,
        amp: bool = True,
    ):
        from transformers import AutoModelForImageSegmentation

        self.device = resolve_device(device)
        log_device(self.device)
        self.image_size = image_size
        self.amp_enabled = amp and self.device.type == "cuda"

        print(f"[model] loading {model_id} ...")
        self.model = AutoModelForImageSegmentation.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model.to(self.device).eval()

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        print(f"[model] {model_id} ready  (amp={self.amp_enabled})")

    @torch.no_grad()
    def predict_mask(
        self,
        image_rgb: np.ndarray,
        threshold: float = 0.5,
        feather: int = 3,
    ) -> np.ndarray:
        """Return a uint8 alpha matte (0=background, 255=foreground)."""
        tensor, hw0 = _preprocess(image_rgb, self.image_size)
        tensor = tensor.to(self.device, non_blocking=True)

        with torch.autocast(device_type=self.device.type, enabled=self.amp_enabled):
            preds = self.model(tensor)

        # BiRefNet returns a list of multi-scale predictions; the last is finest.
        logits = preds[-1] if isinstance(preds, (list, tuple)) else preds
        return _postprocess_mask(logits.float(), hw0, threshold=threshold, feather=feather)

    def remove_background(
        self,
        image_rgb: np.ndarray,
        threshold: float = 0.5,
        feather: int = 3,
    ) -> np.ndarray:
        """Return an RGBA ndarray with the background replaced by transparency."""
        alpha = self.predict_mask(image_rgb, threshold=threshold, feather=feather)
        return np.dstack([image_rgb, alpha])

    def remove_background_png(
        self,
        image_rgb: np.ndarray,
        threshold: float = 0.5,
        feather: int = 3,
    ) -> bytes:
        """Return PNG-encoded bytes of the RGBA cutout."""
        rgba = self.remove_background(image_rgb, threshold=threshold, feather=feather)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        if not ok:
            raise RuntimeError("PNG encoding failed")
        return buf.tobytes()


# ---------------------------------------------------------------------------
# Helpers used by api.py
# ---------------------------------------------------------------------------


def load_image_bytes(data: bytes) -> np.ndarray:
    """Decode in-memory image bytes to an RGB numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("could not decode image bytes — unsupported format or corrupt file")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                   help=f"HuggingFace model repo (default: {DEFAULT_MODEL_ID})")
    p.add_argument("--input",  required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--image-size", type=int, default=1024)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--feather", type=int, default=3)
    p.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | cpu")
    p.add_argument("--no-amp", action="store_true", help="disable AMP on CUDA")
    args = p.parse_args()

    remover = BackgroundRemover(
        model_id=args.model_id,
        device=args.device,
        image_size=args.image_size,
        amp=not args.no_amp,
    )
    img = cv2.cvtColor(cv2.imread(str(args.input), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    rgba = remover.remove_background(img, threshold=args.threshold, feather=args.feather)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    _cli()
