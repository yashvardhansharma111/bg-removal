"""Fine-tune IS-Net on the unified clothing + person dataset.

Example::

    python train.py \\
        --data data/processed \\
        --pretrained checkpoints/isnet-general-use.pth \\
        --out checkpoints \\
        --epochs 30 --batch-size 8 --lr 1e-4 --image-size 512 --amp
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import build_dataloaders
from losses import BCEDiceLoss, isnet_multiscale_loss
from model import build_isnet


# ---------------------------------------------------------------------------
# Device / GPU utilities
# ---------------------------------------------------------------------------


def resolve_device(requested: str | None) -> torch.device:
    """Resolve a CLI --device value into a real ``torch.device``.

    Falls back to CPU if the user asked for CUDA but it isn't available, with
    a loud warning rather than a silent crash later.
    """
    if requested is None or requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        print("[device] WARNING: --device cuda requested but CUDA is unavailable; falling back to CPU")
        return torch.device("cpu")
    return dev


def log_device(device: torch.device) -> None:
    print(f"[device] using {device}")
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        name = torch.cuda.get_device_name(idx)
        cap = torch.cuda.get_device_capability(idx)
        total_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
        print(f"[device] gpu[{idx}] = {name}  cc={cap[0]}.{cap[1]}  vram={total_gb:.1f} GiB")
        print(f"[device] torch={torch.__version__}  cuda={torch.version.cuda}  cudnn={torch.backends.cudnn.version()}")


def log_cuda_memory(device: torch.device, prefix: str = "[mem]") -> None:
    if device.type != "cuda":
        return
    idx = device.index if device.index is not None else 0
    alloc = torch.cuda.memory_allocated(idx) / (1024 ** 2)
    reserved = torch.cuda.memory_reserved(idx) / (1024 ** 2)
    peak = torch.cuda.max_memory_allocated(idx) / (1024 ** 2)
    print(f"{prefix} alloc={alloc:.0f}MiB reserved={reserved:.0f}MiB peak={peak:.0f}MiB")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="one or more dataset roots (images/, masks/)")
    p.add_argument("--out", type=Path, default=Path("checkpoints"), help="checkpoint output dir")
    p.add_argument("--pretrained", type=Path, default=None, help="optional IS-Net pretrained weights")
    p.add_argument("--resume", type=Path, default=None, help="resume from a previous checkpoint")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | cpu")
    p.add_argument("--amp", action="store_true", help="enable mixed-precision (only effective on CUDA)")
    p.add_argument("--log-every", type=int, default=20, help="iterations per log line")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training / evaluation loops
# ---------------------------------------------------------------------------


def _iou(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    pred = (torch.sigmoid(logits) > 0.5).float()
    inter = (pred * target).sum().item()
    union = pred.sum().item() + target.sum().item() - inter
    return (inter + eps) / (union + eps)


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    amp_enabled: bool,
    log_every: int,
    epoch: int,
) -> dict:
    model.train()
    running_total, running_main, n_batches = 0.0, 0.0, 0
    pbar = tqdm(loader, desc=f"train e{epoch}", leave=False)

    for it, (img, mask) in enumerate(pbar):
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            sides = model(img)
            total, main = isnet_multiscale_loss(sides, mask, criterion)

        # GradScaler is a no-op when enabled=False, so this single path covers
        # both fp32 and AMP training without branching.
        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()

        running_total += total.item()
        running_main += main.item()
        n_batches += 1
        if (it + 1) % log_every == 0:
            pbar.set_postfix(total=running_total / n_batches, main=running_main / n_batches)

    return {"train_total": running_total / max(n_batches, 1), "train_main": running_main / max(n_batches, 1)}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> dict:
    model.eval()
    running_main, running_iou, n = 0.0, 0.0, 0
    for img, mask in tqdm(loader, desc="val", leave=False):
        img = img.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            sides = model(img)
            main_logits = sides[0]
            loss = criterion(main_logits, mask)
        running_main += loss.item()
        running_iou += _iou(main_logits, mask)
        n += 1
    return {"val_main": running_main / max(n, 1), "val_iou": running_iou / max(n, 1)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    log_device(device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if args.amp and not amp_enabled:
        print("[train] --amp ignored: AMP is only effective on CUDA")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # safe: input shapes are constant
        torch.cuda.reset_peak_memory_stats(device)
    print(f"[train] amp={amp_enabled}  data roots={args.data}")

    train_loader, val_loader = build_dataloaders(
        roots=args.data,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        seed=args.seed,
    )
    print(f"[train] train={len(train_loader.dataset)}  val={len(val_loader.dataset)}")

    model = build_isnet(pretrained_path=str(args.pretrained) if args.pretrained else None, device=device)
    criterion = BCEDiceLoss(bce_weight=1.0, dice_weight=1.0)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    # `enabled=False` makes the scaler a no-op; we always go through it so the
    # train loop has a single, branch-free code path.
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    start_epoch = 0
    best_val = float("inf")

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_val = ckpt.get("best_val", best_val)
        print(f"[train] resumed from {args.resume} at epoch {start_epoch} (best_val={best_val:.4f})")

    history = []
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler,
            amp_enabled=amp_enabled, log_every=args.log_every, epoch=epoch,
        )
        val_stats = evaluate(model, val_loader, criterion, device, amp_enabled=amp_enabled)
        scheduler.step()
        dt = time.time() - t0
        log = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "time": round(dt, 1), **train_stats, **val_stats}
        history.append(log)
        print(
            f"[epoch {epoch:02d}] "
            f"train_main={train_stats['train_main']:.4f}  "
            f"val_main={val_stats['val_main']:.4f}  "
            f"val_iou={val_stats['val_iou']:.4f}  "
            f"lr={log['lr']:.2e}  ({dt:.0f}s)"
        )
        log_cuda_memory(device, prefix=f"[epoch {epoch:02d} mem]")

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val": best_val,
            "args": vars(args) | {
                "data": [str(p) for p in args.data],
                "out": str(args.out),
                "pretrained": str(args.pretrained) if args.pretrained else None,
                "resume": str(args.resume) if args.resume else None,
            },
        }
        torch.save(ckpt, args.out / "last.pt")

        if val_stats["val_main"] < best_val:
            best_val = val_stats["val_main"]
            ckpt["best_val"] = best_val
            torch.save(ckpt, args.out / "best.pt")
            print(f"[train] new best val_main={best_val:.4f} -> saved best.pt")

        with (args.out / "history.json").open("w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
