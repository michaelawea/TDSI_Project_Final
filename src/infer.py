import argparse
import os

import cv2
import numpy as np
import torch

from .degradation import ClassicalDegradation
from .models import build_generator
from .utils import dice_coefficient


def parse_args():
    parser = argparse.ArgumentParser(description="Single-case inference for KAN model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--hr_image", type=str, required=True)
    parser.add_argument("--hr_seg", type=str, required=True)
    parser.add_argument("--lq_image", type=str, default="", help="Optional precomputed LR image")
    parser.add_argument("--lq_seg", type=str, default="", help="Optional precomputed LR mask")
    parser.add_argument("--output", type=str, default="kan_sr_pred.png")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num_stages", type=int, default=3)
    parser.add_argument("--base_ch", type=int, default=64)
    return parser.parse_args()


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return img


def load_mask(path: str) -> np.ndarray:
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to load mask: {path}")
    mask = mask.astype(np.float32)
    if mask.max() > 1.0:
        mask /= 255.0
    return (mask > 0.5).astype(np.float32)


@torch.no_grad()
def main():
    args = parse_args()
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu"

    hr_img = load_image(args.hr_image)
    hr_seg = load_mask(args.hr_seg)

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

    if args.lq_image:
        lq_img = load_image(args.lq_image)
    else:
        degrader = ClassicalDegradation(scale=args.scale, blur_sigma_range=(2.0, 2.0), noise_range=(0, 0), jpeg_range=(90, 90))
        gt_tensor = torch.from_numpy(hr_img).permute(2, 0, 1).unsqueeze(0).to(device)
        seg_tensor = torch.from_numpy(hr_seg).unsqueeze(0).unsqueeze(0).to(device)
        lq_img_tensor, _ = degrader.apply_with_seg(gt_tensor, seg_tensor)
        lq_img = lq_img_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()

    if args.lq_seg:
        lq_seg = load_mask(args.lq_seg)
    else:
        h, w = hr_seg.shape
        lq_h, lq_w = h // args.scale, w // args.scale
        lq_seg = cv2.resize(hr_seg, (lq_w, lq_h), interpolation=cv2.INTER_NEAREST)

    lq_img_t = torch.from_numpy(lq_img).permute(2, 0, 1).unsqueeze(0).to(device)
    lq_seg_t = torch.from_numpy(lq_seg).unsqueeze(0).unsqueeze(0).to(device)

    inputs = torch.cat([lq_img_t, lq_seg_t], dim=1)
    logits = model(inputs)
    probs = torch.sigmoid(logits)
    pred = (probs > 0.5).float()

    pred_mask = pred.squeeze().cpu().numpy()
    save_arr = (pred_mask * 255).astype(np.uint8)
    cv2.imwrite(args.output, save_arr)
    print(f"Saved prediction to {args.output}")

    hr_tensor = torch.from_numpy(hr_seg).unsqueeze(0).unsqueeze(0).to(device)
    dice_val = dice_coefficient(pred, hr_tensor)
    print(f"Dice vs HR mask: {dice_val.item():.4f}")


if __name__ == "__main__":
    main()
