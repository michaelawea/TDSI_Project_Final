import io
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class ClassicalDegradation:
    """Lightweight classical degradation used to synthesize LR inputs."""

    def __init__(
        self,
        scale: int = 4,
        blur_sigma_range=(1.2, 2.4),
        noise_range=(2, 8),
        jpeg_range=(60, 95),
        device: str = "cuda",
    ) -> None:
        self.scale = scale
        self.blur_sigma_range = blur_sigma_range
        self.noise_range = noise_range
        self.jpeg_range = jpeg_range
        self.device = device

    def apply_with_seg(self, img: torch.Tensor, seg: torch.Tensor):
        """Apply degradation to HR image+mask tensors.

        Args:
            img: (B,3,H,W) float tensor in [0,1]
            seg: (B,1,H,W) float tensor in [0,1]
        """
        lq_imgs = self._apply_image_degradation(img)
        lq_segs = self._downsample_seg(seg)
        return lq_imgs, lq_segs

    def _apply_image_degradation(self, img: torch.Tensor) -> torch.Tensor:
        batch = []
        for i in range(img.shape[0]):
            sample = img[i : i + 1]
            sigma = float(np.random.uniform(*self.blur_sigma_range))
            sample = self._gaussian_blur(sample, sigma)
            sample = self._downsample(sample)
            noise = float(np.random.uniform(*self.noise_range)) / 255.0
            sample = self._add_noise(sample, noise)
            quality = int(np.random.uniform(*self.jpeg_range))
            sample = self._jpeg(sample, quality)
            batch.append(sample)
        return torch.cat(batch, dim=0)

    def _gaussian_blur(self, img: torch.Tensor, sigma: float) -> torch.Tensor:
        ksize = int(np.ceil(sigma * 3) * 2 + 1)
        if ksize % 2 == 0:
            ksize += 1
        grid = torch.arange(ksize, dtype=torch.float32) - ksize // 2
        gauss = torch.exp(-(grid**2) / (2 * sigma**2))
        gauss = (gauss / gauss.sum()).to(img.device)
        kernel = gauss[:, None] * gauss[None, :]
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, ksize, ksize)
        kernel = kernel.repeat(img.shape[1], 1, 1, 1)
        padding = ksize // 2
        return F.conv2d(img, kernel, padding=padding, groups=img.shape[1])

    def _downsample(self, img: torch.Tensor) -> torch.Tensor:
        h, w = img.shape[-2:]
        return F.interpolate(img, size=(h // self.scale, w // self.scale), mode="bicubic", align_corners=False)

    def _add_noise(self, img: torch.Tensor, strength: float) -> torch.Tensor:
        noise = torch.randn_like(img) * strength
        return torch.clamp(img + noise, 0.0, 1.0)

    def _jpeg(self, img: torch.Tensor, quality: int) -> torch.Tensor:
        arr = img.squeeze(0).permute(1, 2, 0).cpu().numpy()
        arr = (arr * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(arr)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        arr = np.array(Image.open(buffer), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(img.device)
        return tensor

    def _downsample_seg(self, seg: torch.Tensor) -> torch.Tensor:
        h, w = seg.shape[-2:]
        out = F.interpolate(seg, size=(h // self.scale, w // self.scale), mode="nearest")
        return (out > 0.5).float()


__all__ = ["ClassicalDegradation"]
