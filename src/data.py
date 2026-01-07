import os
from glob import glob
import random
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class MedicalSegmentationDataset(Dataset):
    """Load HR image/segmentation pairs from PNG folders.

    Expected folder structure (same as data/medical_segmentation):
        root/
          images/*.png
          segmentations/*.png
    """

    def __init__(
        self,
        data_dir: str,
        basenames: Optional[Sequence[str]] = None,
        crop_size: Optional[int] = None,
        random_crop: bool = True,
        use_hflip: bool = True,
        use_rot: bool = False,
    ) -> None:
        self.image_dir = os.path.join(data_dir, "images")
        self.seg_dir = os.path.join(data_dir, "segmentations")
        if basenames is None:
            image_paths = sorted(glob(os.path.join(self.image_dir, "*.png")))
            basenames = [os.path.basename(p) for p in image_paths]

        basenames = list(basenames)
        if not basenames:
            raise ValueError(f"No images found in {self.image_dir}")

        self.image_paths = []
        self.seg_paths = []
        for basename in basenames:
            img_path = os.path.join(self.image_dir, basename)
            seg_path = os.path.join(self.seg_dir, basename)
            if not os.path.exists(img_path):
                raise ValueError(f"Missing image: {img_path}")
            if not os.path.exists(seg_path):
                raise ValueError(f"Missing segmentation for {img_path}")
            self.image_paths.append(img_path)
            self.seg_paths.append(seg_path)

        self.crop_size = crop_size
        self.random_crop = random_crop
        self.use_hflip = use_hflip
        self.use_rot = use_rot

    def __len__(self) -> int:
        return len(self.image_paths)

    def _maybe_crop(self, img: np.ndarray, seg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.crop_size is None:
            return img, seg

        h, w = img.shape[:2]
        if h < self.crop_size or w < self.crop_size:
            pad_h = max(0, self.crop_size - h)
            pad_w = max(0, self.crop_size - w)
            img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            seg = cv2.copyMakeBorder(seg, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            h, w = img.shape[:2]

        if self.random_crop:
            top = np.random.randint(0, h - self.crop_size + 1)
            left = np.random.randint(0, w - self.crop_size + 1)
        else:
            top = (h - self.crop_size) // 2
            left = (w - self.crop_size) // 2

        img = img[top : top + self.crop_size, left : left + self.crop_size]
        seg = seg[top : top + self.crop_size, left : left + self.crop_size]
        return img, seg

    def __getitem__(self, idx: int):
        img = cv2.imread(self.image_paths[idx], cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to load {self.image_paths[idx]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        seg = cv2.imread(self.seg_paths[idx], cv2.IMREAD_GRAYSCALE)
        if seg is None:
            raise ValueError(f"Failed to load {self.seg_paths[idx]}")
        seg = seg.astype(np.float32)
        if seg.max() > 1.0:
            seg /= 255.0
        seg = (seg > 0.5).astype(np.float32)

        img, seg = self._maybe_crop(img, seg)

        if self.use_hflip and np.random.rand() < 0.5:
            img = np.flip(img, axis=1).copy()
            seg = np.flip(seg, axis=1).copy()

        if self.use_rot:
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k).copy()
                seg = np.rot90(seg, k).copy()

        seg = seg[:, :, np.newaxis]
        gt = torch.from_numpy(img).permute(2, 0, 1)
        gt_seg = torch.from_numpy(seg).permute(2, 0, 1)

        return {
            "gt": gt,
            "gt_seg": gt_seg,
            "path": self.image_paths[idx],
        }


def build_dataloader(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    crop_size: Optional[int],
    random_crop: bool,
    use_hflip: bool,
    use_rot: bool,
    basenames: Optional[Sequence[str]] = None,
    shuffle: bool = True,
):
    dataset = MedicalSegmentationDataset(
        data_dir=data_dir,
        basenames=basenames,
        crop_size=crop_size,
        random_crop=random_crop,
        use_hflip=use_hflip,
        use_rot=use_rot,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    return dataset, loader


def split_basenames(
    basenames: Sequence[str],
    val_split: float,
    seed: int,
) -> Tuple[List[str], List[str]]:
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must be in [0, 1), got {val_split}")

    basenames = list(basenames)
    rng = random.Random(seed)
    rng.shuffle(basenames)

    if val_split == 0.0 or len(basenames) <= 1:
        return basenames, []

    val_count = int(round(len(basenames) * val_split))
    val_count = max(1, min(val_count, len(basenames) - 1))
    val_basenames = basenames[:val_count]
    train_basenames = basenames[val_count:]
    return train_basenames, val_basenames


__all__ = ["MedicalSegmentationDataset", "build_dataloader", "split_basenames"]
