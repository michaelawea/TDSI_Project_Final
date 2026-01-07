import argparse
import os
import time

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

from .data import build_dataloader, MedicalSegmentationDataset, split_basenames
from .degradation import ClassicalDegradation
from .models import build_generator, build_losses
from .utils import (
    AverageMeter,
    dice_coefficient,
    ensure_dir,
    save_metrics,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description="KAN Super-Resolution Training")
    parser.add_argument("--data_dir", type=str, default="data/medical_segmentation")
    parser.add_argument("--val_dir", type=str, default="", help="Optional validation directory")
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.1,
        help="When val_dir is missing/empty, split val from data_dir with this ratio.",
    )
    parser.add_argument(
        "--split_seed",
        type=int,
        default=-1,
        help="Seed for train/val split (default: use --seed).",
    )
    parser.add_argument("--out_dir", type=str, default="experiments/KAN")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--milestones", type=str, default="15")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dice_weight", type=float, default=1.0)
    parser.add_argument("--num_stages", type=int, default=3)
    parser.add_argument("--base_ch", type=int, default=64)
    parser.add_argument(
        "--log_every",
        type=int,
        default=0,
        help="Print train running stats every N steps within an epoch (0 disables).",
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=0,
        help="Also save epoch_NNNN.pth every N epochs (0 disables; latest.pth is always saved each epoch).",
    )
    return parser.parse_args()


def _build_eval_loader(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    crop_size: int,
    basenames=None,
) -> DataLoader:
    dataset = MedicalSegmentationDataset(
        data_dir=data_dir,
        basenames=basenames,
        crop_size=crop_size,
        random_crop=False,
        use_hflip=False,
        use_rot=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader


def _looks_like_dataset_root(path: str) -> bool:
    return os.path.isdir(os.path.join(path, "images")) and os.path.isdir(os.path.join(path, "segmentations"))


def _resolve_dataset_root(path: str) -> str:
    if _looks_like_dataset_root(path):
        return path
    parent = os.path.dirname(path.rstrip(os.sep))
    if parent and _looks_like_dataset_root(parent):
        return parent
    return path


def train_one_epoch(
    loader,
    model,
    degrader,
    optimizer,
    bce_loss,
    dice_loss,
    device,
    dice_weight,
    epoch: int,
    log_every: int,
):
    model.train()
    loss_meter = AverageMeter()
    dice_meter = AverageMeter()

    num_steps = len(loader)
    step_start = time.time()
    for step, batch in enumerate(loader, start=1):
        gt = batch["gt"].to(device)
        gt_seg = batch["gt_seg"].to(device)

        lq, lq_seg = degrader.apply_with_seg(gt, gt_seg)
        inputs = torch.cat([lq, lq_seg], dim=1)

        logits = model(inputs)
        loss_bce = bce_loss(logits, gt_seg)
        loss_dice = dice_loss(logits, gt_seg)
        loss = loss_bce + dice_weight * loss_dice

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            preds = torch.sigmoid(logits)
            dice_val = dice_coefficient((preds > 0.5).float(), gt_seg)

        loss_meter.update(loss.item(), gt.size(0))
        dice_meter.update(dice_val.item(), gt.size(0))

        if log_every and (step % log_every == 0 or step == num_steps):
            elapsed = max(1e-9, time.time() - step_start)
            it_s = elapsed / step
            eta_s = it_s * max(0, num_steps - step)
            print(
                f"[train] epoch {epoch} step {step}/{num_steps} "
                f"loss {loss_meter.avg:.4f} dice {dice_meter.avg:.4f} "
                f"eta {eta_s/60.0:.1f}m",
                flush=True,
            )

    return loss_meter.avg, dice_meter.avg


@torch.no_grad()
def evaluate(loader, model, degrader, bce_loss, dice_loss, device, dice_weight):
    model.eval()
    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    for batch in loader:
        gt = batch["gt"].to(device)
        gt_seg = batch["gt_seg"].to(device)

        lq, lq_seg = degrader.apply_with_seg(gt, gt_seg)
        inputs = torch.cat([lq, lq_seg], dim=1)

        logits = model(inputs)
        loss_bce = bce_loss(logits, gt_seg)
        loss_dice = dice_loss(logits, gt_seg)
        loss = loss_bce + dice_weight * loss_dice

        preds = torch.sigmoid(logits)
        dice_val = dice_coefficient((preds > 0.5).float(), gt_seg)

        loss_meter.update(loss.item(), gt.size(0))
        dice_meter.update(dice_val.item(), gt.size(0))

    return loss_meter.avg, dice_meter.avg


def main():
    args = parse_args()
    set_seed(args.seed)
    split_seed = args.seed if args.split_seed < 0 else args.split_seed
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"

    ensure_dir(args.out_dir)
    ensure_dir(os.path.join(args.out_dir, "checkpoints"))

    train_root = _resolve_dataset_root(args.data_dir)
    # Only treat --val_dir as explicit validation set if it exists and matches the expected structure.
    val_root = args.val_dir if (args.val_dir and _looks_like_dataset_root(args.val_dir)) else ""

    val_loader = None
    if val_root and _looks_like_dataset_root(val_root):
        train_dataset, train_loader = build_dataloader(
            data_dir=train_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers if device == "cuda" else 0,
            crop_size=args.crop_size,
            random_crop=True,
            use_hflip=True,
            use_rot=True,
            shuffle=True,
        )
        val_loader = _build_eval_loader(
            val_root,
            batch_size=max(1, args.batch_size // 2),
            num_workers=args.num_workers if device == "cuda" else 0,
            crop_size=args.crop_size,
        )
        print(f"Using explicit train_root={train_root} val_root={val_root}")
    else:
        # Auto split from a single dataset root.
        full = MedicalSegmentationDataset(
            data_dir=train_root,
            crop_size=None,
            random_crop=False,
            use_hflip=False,
            use_rot=False,
        )
        basenames = [os.path.basename(p) for p in full.image_paths]
        train_names, val_names = split_basenames(basenames, val_split=args.val_split, seed=split_seed)

        train_dataset, train_loader = build_dataloader(
            data_dir=train_root,
            basenames=train_names,
            batch_size=args.batch_size,
            num_workers=args.num_workers if device == "cuda" else 0,
            crop_size=args.crop_size,
            random_crop=True,
            use_hflip=True,
            use_rot=True,
            shuffle=True,
        )

        if val_names:
            val_loader = _build_eval_loader(
                train_root,
                basenames=val_names,
                batch_size=max(1, args.batch_size // 2),
                num_workers=args.num_workers if device == "cuda" else 0,
                crop_size=args.crop_size,
            )
        print(
            f"Auto-split dataset_root={train_root} "
            f"train={len(train_names)} val={len(val_names)} "
            f"(val_split={args.val_split}, split_seed={split_seed})"
        )

    model = build_generator(
        num_in_ch=4,
        num_out_ch=1,
        base_ch=args.base_ch,
        num_stages=args.num_stages,
        scale=args.scale,
    ).to(device)

    bce_loss, dice_loss = build_losses()
    bce_loss = bce_loss.to(device)
    dice_loss = dice_loss.to(device)

    optimizer = Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    milestones = [int(m) for m in args.milestones.split(",") if m]
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=args.gamma) if milestones else None

    train_degrader = ClassicalDegradation(scale=args.scale, device=device)
    val_degrader = ClassicalDegradation(scale=args.scale, blur_sigma_range=(2.0, 2.0), noise_range=(0, 0), jpeg_range=(90, 90))

    best_dice = 0.0
    log_path = os.path.join(args.out_dir, "training_log.csv")

    for epoch in range(1, args.num_epochs + 1):
        start = time.time()
        train_loss, train_dice = train_one_epoch(
            train_loader,
            model,
            train_degrader,
            optimizer,
            bce_loss,
            dice_loss,
            device,
            args.dice_weight,
            epoch=epoch,
            log_every=args.log_every,
        )

        val_loss, val_dice = (0.0, 0.0)
        if val_loader is not None:
            val_loss, val_dice = evaluate(
                val_loader,
                model,
                val_degrader,
                bce_loss,
                dice_loss,
                device,
                args.dice_weight,
            )
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(model.state_dict(), os.path.join(args.out_dir, "checkpoints", "best_model.pth"))

        if scheduler is not None:
            scheduler.step()

        torch.save(model.state_dict(), os.path.join(args.out_dir, "checkpoints", "latest.pth"))
        if args.save_every and epoch % args.save_every == 0:
            torch.save(
                model.state_dict(),
                os.path.join(args.out_dir, "checkpoints", f"epoch_{epoch:04d}.pth"),
            )

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_dice": train_dice,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "time_min": (time.time() - start) / 60.0,
        }
        save_metrics(log_path, metrics)
        print(
            f"Epoch {epoch}/{args.num_epochs} "
            f"TrainLoss {train_loss:.4f} Dice {train_dice:.4f} "
            f"ValLoss {val_loss:.4f} ValDice {val_dice:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
