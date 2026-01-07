import argparse
import os

import torch
from torch.utils.data import DataLoader

from .data import MedicalSegmentationDataset
from .degradation import ClassicalDegradation
from .models import build_generator, build_losses
from .utils import dice_coefficient


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate KAN model on a dataset split")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--crop_size", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num_stages", type=int, default=3)
    parser.add_argument("--base_ch", type=int, default=64)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"

    dataset = MedicalSegmentationDataset(
        data_dir=args.data_dir,
        crop_size=args.crop_size,
        random_crop=False,
        use_hflip=False,
        use_rot=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers if device == "cuda" else 0,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_generator(
        num_in_ch=4,
        num_out_ch=1,
        base_ch=args.base_ch,
        num_stages=args.num_stages,
        scale=args.scale,
    ).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    bce_loss, dice_loss = build_losses()
    bce_loss = bce_loss.to(device)
    dice_loss = dice_loss.to(device)

    degrader = ClassicalDegradation(scale=args.scale, blur_sigma_range=(2.0, 2.0), noise_range=(0, 0), jpeg_range=(90, 90))

    total_loss = 0.0
    total_dice = 0.0
    total_samples = 0

    for batch in loader:
        gt = batch["gt"].to(device)
        gt_seg = batch["gt_seg"].to(device)
        lq, lq_seg = degrader.apply_with_seg(gt, gt_seg)
        inputs = torch.cat([lq, lq_seg], dim=1)

        logits = model(inputs)
        loss = bce_loss(logits, gt_seg) + dice_loss(logits, gt_seg)
        preds = torch.sigmoid(logits)
        dice_val = dice_coefficient((preds > 0.5).float(), gt_seg)

        total_loss += loss.item() * gt.size(0)
        total_dice += dice_val.item() * gt.size(0)
        total_samples += gt.size(0)

    avg_loss = total_loss / total_samples
    avg_dice = total_dice / total_samples
    print(f"Eval on {os.path.basename(args.data_dir)} -> Loss {avg_loss:.4f}, Dice {avg_dice:.4f}")


if __name__ == "__main__":
    main()
