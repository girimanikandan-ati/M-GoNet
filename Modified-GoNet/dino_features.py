#!/usr/bin/env python3
"""
DINOv2-S/14 patch feature extraction, with on-disk .npy caching.

Each image is mapped to a (grid_size, grid_size, hidden_size) array of
patch tokens (no CLS token). With IMG_SIZE=364 and patch_size=14:

    grid_size = 364 / 14 = 26  ->  26 x 26 x 384 grid

Run standalone to pre-populate a cache directory so downstream scripts
(e.g. anomaly_validation.py) never need to re-run the backbone:

    python dino_features.py --image-dir test_imgs/traversable --cache-dir .feature_cache
    python dino_features.py --image-dir test_imgs/hazard      --cache-dir .feature_cache
"""

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_images(image_dir: Path) -> List[Path]:
    if not image_dir.exists():
        raise FileNotFoundError(f"Directory does not exist: {image_dir}")
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def preprocess_for_dino(image_bgr: np.ndarray, img_size: int) -> torch.Tensor:
    """BGR -> RGB -> resize to img_size x img_size -> ImageNet normalize -> CHW tensor."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(chw).float()


class DinoV2FeatureExtractor:
    """Frozen DINOv2-S/14 backbone that returns spatial patch-token grids."""

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        img_size: int = 364,
        device: str = None,
    ):
        from transformers import AutoModel  # local import: keeps this module importable without transformers for pure-numpy consumers

        self.img_size = img_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.patch_size = self.model.config.patch_size
        self.hidden_size = self.model.config.hidden_size

        if img_size % self.patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be a multiple of patch_size ({self.patch_size})")

        self.grid_size = img_size // self.patch_size

    @torch.no_grad()
    def extract_batch(self, images_bgr: List[np.ndarray]) -> np.ndarray:
        """images_bgr -> (B, grid_size, grid_size, hidden_size) float32 array."""
        tensors = [preprocess_for_dino(img, self.img_size) for img in images_bgr]
        batch = torch.stack(tensors, dim=0).to(self.device)

        outputs = self.model(pixel_values=batch)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]  # drop CLS token

        grid = patch_tokens.reshape(
            patch_tokens.shape[0], self.grid_size, self.grid_size, self.hidden_size
        )
        return grid.cpu().numpy().astype(np.float32)

    def extract_one(self, image_bgr: np.ndarray) -> np.ndarray:
        return self.extract_batch([image_bgr])[0]


def cache_path_for(image_path: Path, cache_dir: Path) -> Path:
    return cache_dir / f"{image_path.stem}.npy"


def load_or_extract_features(
    image_paths: List[Path],
    cache_dir: Path,
    extractor: DinoV2FeatureExtractor = None,
    batch_size: int = 16,
) -> "dict[Path, np.ndarray]":
    """
    Returns {image_path: (grid_size, grid_size, hidden_size) array}.

    Any image whose .npy already exists in cache_dir is loaded directly.
    The backbone (which must be provided via `extractor` the first time it's
    actually needed) is only run on cache misses.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    features = {}
    to_extract = []

    for image_path in image_paths:
        npy_path = cache_path_for(image_path, cache_dir)
        if npy_path.exists():
            features[image_path] = np.load(npy_path)
        else:
            to_extract.append(image_path)

    if to_extract:
        if extractor is None:
            extractor = DinoV2FeatureExtractor()

        for start in range(0, len(to_extract), batch_size):
            batch_paths = to_extract[start : start + batch_size]
            images_bgr = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in batch_paths]

            missing = [p for p, im in zip(batch_paths, images_bgr) if im is None]
            if missing:
                raise ValueError(f"Failed to read image(s): {missing}")

            grids = extractor.extract_batch(images_bgr)

            for path, grid in zip(batch_paths, grids):
                np.save(cache_path_for(path, cache_dir), grid)
                features[path] = grid

    return features


def main():
    parser = argparse.ArgumentParser(description="Pre-extract and cache DINOv2 patch feature grids.")
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default="facebook/dinov2-small")
    parser.add_argument("--img-size", type=int, default=364, help="Must be a multiple of 14; 364 -> 26x26 grid")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    image_paths = list_images(args.image_dir)
    print(f"Found {len(image_paths)} images in {args.image_dir}")

    extractor = DinoV2FeatureExtractor(
        model_name=args.model_name, img_size=args.img_size, device=args.device
    )
    print(f"Grid size: {extractor.grid_size}x{extractor.grid_size}, hidden_size: {extractor.hidden_size}")

    features = load_or_extract_features(
        image_paths, args.cache_dir, extractor=extractor, batch_size=args.batch_size
    )
    print(f"Cached {len(features)} feature grids to {args.cache_dir}")


if __name__ == "__main__":
    main()
