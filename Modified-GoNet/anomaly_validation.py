#!/usr/bin/env python3
"""
Quantitative validation of a DINOv2-feature manifold approach to
traversability/hazard detection.

Question being answered: on floor-region patches, do DINOv2-S/14 features
of known hazards (obstacles, cables, dropped objects) sit measurably off
the manifold of DINOv2 features seen on traversable floor -- using only
simple, training-free statistics (no learned autoencoder yet)?

Two anomaly scores are computed per floor patch:

  1. Mahalanobis distance to the traversable-floor feature distribution.
     A shrinkage covariance (Ledoit-Wolf) is used because 384-dim
     covariance is usually rank-deficient / unstable for the sample sizes
     available here; shrinkage blends the empirical covariance with a
     scaled identity to keep it invertible and better-conditioned.

  2. Nearest-neighbor distance to a coreset of traversable-floor patches.
     The coreset is built with greedy farthest-point sampling (k-center
     greedy), the same subsampling idea used in PatchCore-style anomaly
     detection: it keeps a small set of points that still covers the
     shape of the traversable-floor manifold, so kNN lookups stay cheap
     as more data is added later.

Both scores are training-free -- they're statistics fit directly on the
traversable-floor patch pool, not a learned model. This script is meant to
tell you whether investing in a learned feature-autoencoder is justified
before you build one.

Usage:
    python anomaly_validation.py \\
        --traversable-dir test_imgs/traversable \\
        --hazard-dir test_imgs/hazard \\
        --output-dir results \\
        --cache-dir .feature_cache \\
        --row-start-frac 0.35 \\
        --coreset-size 1800
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split

from dino_features import DinoV2FeatureExtractor, list_images, load_or_extract_features


# --------------------------------------------------------------------------
# Config defaults (all overridable via CLI)
# --------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "img_size": 364,  # -> 26x26 grid at patch_size=14
    "model_name": "facebook/dinov2-small",
    "row_start_frac": 0.35,  # drop the top 35% of grid rows (racking/ceiling/background)
    "coreset_size": 1800,
    "knn_metric": "euclidean",
    "eval_frac": 0.25,  # fraction of traversable IMAGES held out for evaluation (not used to fit stats)
    "seed": 0,
}


# --------------------------------------------------------------------------
# Floor row masking
# --------------------------------------------------------------------------

def floor_row_start(grid_size: int, row_start_frac: float) -> int:
    """
    Index of the first grid row considered "floor". Rows [0, row_start) are
    racking/ceiling/background above the horizon line and are dropped.
    """
    return int(round(grid_size * row_start_frac))


def floor_patches(grid: np.ndarray, row_start: int) -> np.ndarray:
    """(grid_size, grid_size, C) -> (num_floor_rows * grid_size, C)."""
    return grid[row_start:, :, :].reshape(-1, grid.shape[-1])


# --------------------------------------------------------------------------
# Hazard box labels
# --------------------------------------------------------------------------
#
# hazard_boxes.json format (PIXEL coordinates on the ORIGINAL image, not the
# resized DINO input and not patch-grid indices -- these are meant to be
# read directly off the image, e.g. in any image viewer or matplotlib):
#
#   {
#     "image_stem": [[row_start, row_end, col_start, col_end], ...]
#   }
#
# row/col are pixel rows/cols of the original jpg (row=0 at top, col=0 at
# left), half-open (row_end/col_end exclusive). Each box is converted to
# patch-grid indices internally using that image's actual height/width, so
# it's independent of --img-size. If an image's stem has no entry (or no
# JSON is given at all), ALL of that image's floor-row patches fall back to
# "hazard" -- a weak, image-level label useful only for quick iteration
# (it will make AUROC look artificially poor, since it also labels the
# surrounding clear floor as "hazard" -- add real boxes to fix this).


def load_hazard_boxes(path: Optional[Path]) -> Dict[str, List[Tuple[int, int, int, int]]]:
    if path is None:
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {k: [tuple(box) for box in v] for k, v in raw.items()}


def hazard_patch_labels(
    grid_size: int,
    row_start: int,
    boxes: Optional[List[Tuple[int, int, int, int]]],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Returns a (num_floor_rows * grid_size,) 0/1 label array, in the same
    row-major flatten order as `floor_patches`.

    If `boxes` is None/empty: every floor patch is labeled hazard (1) --
    the weak fallback label described above.
    If `boxes` given: only patches inside a box are labeled hazard (1);
    every other floor patch in that image is assumed clear (0).

    `image_shape` is (height, width) of the ORIGINAL image in pixels, used
    to convert the pixel-space boxes into patch-grid indices.
    """
    num_floor_rows = grid_size - row_start
    label_grid = np.zeros((num_floor_rows, grid_size), dtype=np.int64)

    if not boxes:
        label_grid[:, :] = 1
        return label_grid.reshape(-1)

    img_h, img_w = image_shape
    row_scale = grid_size / img_h
    col_scale = grid_size / img_w

    for row_a_px, row_b_px, col_a_px, col_b_px in boxes:
        row_a = int(np.floor(row_a_px * row_scale))
        row_b = int(np.ceil(row_b_px * row_scale))
        col_a = int(np.floor(col_a_px * col_scale))
        col_b = int(np.ceil(col_b_px * col_scale))

        # shift into floor-cropped row coordinates and clip to valid range
        local_row_a = max(row_a - row_start, 0)
        local_row_b = max(row_b - row_start, 0)
        local_row_a, local_row_b = sorted((local_row_a, local_row_b))
        local_row_a = min(local_row_a, num_floor_rows)
        local_row_b = min(local_row_b, num_floor_rows)

        col_a, col_b = sorted((col_a, col_b))
        col_a = max(0, min(col_a, grid_size))
        col_b = max(0, min(col_b, grid_size))

        label_grid[local_row_a:local_row_b, col_a:col_b] = 1

    return label_grid.reshape(-1)


# --------------------------------------------------------------------------
# Coreset subsampling (greedy farthest-point / k-center greedy)
# --------------------------------------------------------------------------

def farthest_point_sampling(X: np.ndarray, n_samples: int, seed: int = 0) -> np.ndarray:
    """
    Greedy k-center coreset selection: iteratively picks the point farthest
    (max of min-distance) from everything already selected. Gives a small
    subset that still covers the spread of X, so nearest-neighbor lookups
    against it stay representative without needing the full pool.

    O(n_samples * N) time, O(N) memory. Fine up to tens of thousands of
    patches; for much larger pools, swap for sklearn.cluster.MiniBatchKMeans
    centroids instead.
    """
    n = X.shape[0]
    if n_samples >= n:
        return np.arange(n)

    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(0, n))]
    min_dist = np.linalg.norm(X - X[selected[0]], axis=1)

    for _ in range(1, n_samples):
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        new_dist = np.linalg.norm(X - X[next_idx], axis=1)
        min_dist = np.minimum(min_dist, new_dist)

    return np.array(selected)


# --------------------------------------------------------------------------
# Anomaly scoring
# --------------------------------------------------------------------------

class MahalanobisScorer:
    """Shrinkage-covariance Mahalanobis distance to a reference feature pool."""

    def __init__(self, reference_patches: np.ndarray):
        lw = LedoitWolf().fit(reference_patches)
        self.mean = lw.location_
        self.precision = lw.precision_  # inverse of the shrunk covariance

    def score(self, patches: np.ndarray) -> np.ndarray:
        diff = patches - self.mean
        d2 = np.einsum("ij,jk,ik->i", diff, self.precision, diff)
        return np.sqrt(np.maximum(d2, 0.0))


class KnnCoresetScorer:
    """Nearest-neighbor distance to a coreset subsample of a reference feature pool."""

    def __init__(self, reference_patches: np.ndarray, coreset_size: int, metric: str, seed: int = 0):
        coreset_idx = farthest_point_sampling(reference_patches, coreset_size, seed=seed)
        self.coreset = reference_patches[coreset_idx]
        self.metric = metric
        self.nn = NearestNeighbors(n_neighbors=1, metric=metric)
        self.nn.fit(self.coreset)

    def score(self, patches: np.ndarray) -> np.ndarray:
        dist, _ = self.nn.kneighbors(patches)
        return dist[:, 0]


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------

def save_score_histograms(
    scores_by_method: Dict[str, Dict[str, np.ndarray]],
    output_path: Path,
):
    """scores_by_method: {method_name: {"traversable": arr, "hazard": arr}}"""
    methods = list(scores_by_method.keys())
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 4))
    if len(methods) == 1:
        axes = [axes]

    for ax, method in zip(axes, methods):
        trav = scores_by_method[method]["traversable"]
        haz = scores_by_method[method]["hazard"]
        bins = np.histogram_bin_edges(np.concatenate([trav, haz]), bins=40)

        ax.hist(trav, bins=bins, alpha=0.6, label="traversable floor patches", color="#4C72B0", density=True)
        ax.hist(haz, bins=bins, alpha=0.6, label="hazard patches", color="#C44E52", density=True)
        ax.set_title(method)
        ax.set_xlabel("anomaly score")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def upsample_score_grid(score_grid: np.ndarray, out_size: Tuple[int, int]) -> np.ma.MaskedArray:
    """
    score_grid: (grid_size, grid_size), with NaN for non-floor rows.
    out_size: (H, W) of the target image.
    Nearest-neighbor resize keeps the NaN block crisp (no blending with
    valid scores at the floor/non-floor boundary).
    """
    resized = cv2.resize(
        score_grid.astype(np.float32), (out_size[1], out_size[0]), interpolation=cv2.INTER_NEAREST
    )
    return np.ma.masked_invalid(resized)


def save_hazard_heatmap(
    image_bgr: np.ndarray,
    score_grids: Dict[str, np.ndarray],
    vmin_vmax: Dict[str, Tuple[float, float]],
    output_path: Path,
):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]

    methods = list(score_grids.keys())
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=(5 * (len(methods) + 1), 5))

    axes[0].imshow(image_rgb)
    axes[0].set_title("original")
    axes[0].axis("off")

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(alpha=0.0)  # non-floor rows: fully transparent, shows raw image underneath

    for ax, method in zip(axes[1:], methods):
        heatmap = upsample_score_grid(score_grids[method], (h, w))
        vmin, vmax = vmin_vmax[method]

        ax.imshow(image_rgb)
        im = ax.imshow(heatmap, cmap=cmap, alpha=0.55, vmin=vmin, vmax=vmax)
        ax.set_title(f"{method} anomaly score")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traversable-dir", type=Path, required=True)
    parser.add_argument("--hazard-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("anomaly_validation_results"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".feature_cache"))
    parser.add_argument("--hazard-boxes", type=Path, default=None, help="Optional JSON of per-image hazard boxes")
    parser.add_argument("--img-size", type=int, default=DEFAULT_CONFIG["img_size"])
    parser.add_argument("--model-name", type=str, default=DEFAULT_CONFIG["model_name"])
    parser.add_argument("--row-start-frac", type=float, default=DEFAULT_CONFIG["row_start_frac"])
    parser.add_argument("--coreset-size", type=int, default=DEFAULT_CONFIG["coreset_size"])
    parser.add_argument("--knn-metric", type=str, default=DEFAULT_CONFIG["knn_metric"], choices=["euclidean", "cosine"])
    parser.add_argument("--eval-frac", type=float, default=DEFAULT_CONFIG["eval_frac"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    heatmap_dir = args.output_dir / "heatmaps"
    heatmap_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Extract (or load cached) DINOv2 feature grids ----

    traversable_paths = list_images(args.traversable_dir)
    hazard_paths = list_images(args.hazard_dir)
    print(f"traversable images: {len(traversable_paths)} | hazard images: {len(hazard_paths)}")

    extractor = DinoV2FeatureExtractor(model_name=args.model_name, img_size=args.img_size, device=args.device)
    grid_size = extractor.grid_size
    row_start = floor_row_start(grid_size, args.row_start_frac)
    print(f"grid_size={grid_size}x{grid_size} | floor rows: [{row_start}:{grid_size}) ({grid_size - row_start} rows kept)")

    traversable_features = load_or_extract_features(traversable_paths, args.cache_dir, extractor=extractor)
    hazard_features = load_or_extract_features(hazard_paths, args.cache_dir, extractor=extractor)

    # ---- image-level train/eval split for the traversable set ----
    # Splitting by IMAGE (not by patch) avoids leaking spatially-correlated
    # patches from the same frame across the fit/eval boundary.

    n_trav = len(traversable_paths)
    n_eval = min(max(1, round(n_trav * args.eval_frac)), n_trav - 1) if n_trav > 1 else 0

    if n_eval == 0:
        print("WARNING: only one traversable image available -- reusing it for both fit and eval. "
              "AUROC/AP below will be optimistic until more traversable data is added.")
        fit_paths, eval_paths = traversable_paths, traversable_paths
    else:
        fit_paths, eval_paths = train_test_split(
            traversable_paths, test_size=n_eval, random_state=args.seed
        )
    print(f"traversable split: {len(fit_paths)} fit images, {len(eval_paths)} held-out eval images")

    # ---- 2. Pool traversable floor patches used to FIT the reference statistics ----

    fit_pool = np.concatenate([floor_patches(traversable_features[p], row_start) for p in fit_paths], axis=0)
    print(f"fit pool: {fit_pool.shape[0]} floor patches, dim={fit_pool.shape[1]}")

    # held-out traversable floor patches, scored later as the negative class
    eval_trav_pool = np.concatenate([floor_patches(traversable_features[p], row_start) for p in eval_paths], axis=0)

    # ---- 3. Per-patch hazard labels ----

    hazard_boxes = load_hazard_boxes(args.hazard_boxes)
    if not hazard_boxes:
        print("No hazard-boxes JSON given (or file empty): falling back to whole-image weak labels for all hazard images.")

    hazard_patch_pool = []
    hazard_labels = []
    hazard_images = {}  # stem -> loaded BGR image, reused for the heatmap step below

    for path in hazard_paths:
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        hazard_images[path.stem] = image_bgr

        patches = floor_patches(hazard_features[path], row_start)
        boxes = hazard_boxes.get(path.stem)
        labels = hazard_patch_labels(grid_size, row_start, boxes, image_shape=image_bgr.shape[:2])

        hazard_patch_pool.append(patches)
        hazard_labels.append(labels)

    hazard_patch_pool = np.concatenate(hazard_patch_pool, axis=0)
    hazard_labels = np.concatenate(hazard_labels, axis=0)
    print(f"hazard pool: {hazard_patch_pool.shape[0]} floor patches "
          f"({hazard_labels.sum()} labeled hazard, {(hazard_labels == 0).sum()} labeled clear)")

    # ---- 4. Fit the two training-free anomaly scorers on the traversable fit pool ----

    maha_scorer = MahalanobisScorer(fit_pool)
    knn_scorer = KnnCoresetScorer(fit_pool, args.coreset_size, metric=args.knn_metric, seed=args.seed)
    print(f"kNN coreset size: {knn_scorer.coreset.shape[0]} (requested {args.coreset_size})")

    # ---- 5. Score every floor patch in both sets, both methods ----

    # Negative class = held-out traversable floor patches + any explicitly-clear
    # (label 0) floor patches inside hazard images. Positive class = labeled-hazard patches.
    hazard_clear_mask = hazard_labels == 0
    hazard_positive_mask = hazard_labels == 1

    scores = {}
    for name, scorer in [("mahalanobis", maha_scorer), ("knn_coreset", knn_scorer)]:
        eval_trav_scores = scorer.score(eval_trav_pool)
        hazard_scores = scorer.score(hazard_patch_pool)

        negative_scores = np.concatenate([eval_trav_scores, hazard_scores[hazard_clear_mask]])
        positive_scores = hazard_scores[hazard_positive_mask]

        scores[name] = {
            "traversable": eval_trav_scores,
            "hazard": hazard_scores,
            "negative": negative_scores,
            "positive": positive_scores,
        }

    # ---- 6a. Histograms ----

    save_score_histograms(
        {name: {"traversable": s["traversable"], "hazard": s["hazard"]} for name, s in scores.items()},
        args.output_dir / "score_histograms.png",
    )

    # ---- 6b/6c. AUROC, average precision, results table ----

    results = []
    for name, s in scores.items():
        y_true = np.concatenate([np.zeros_like(s["negative"]), np.ones_like(s["positive"])])
        y_score = np.concatenate([s["negative"], s["positive"]])

        auroc = roc_auc_score(y_true, y_score)
        ap = average_precision_score(y_true, y_score)

        results.append({
            "method": name,
            "auroc": auroc,
            "average_precision": ap,
            "n_positive": int(len(s["positive"])),
            "n_negative": int(len(s["negative"])),
        })

    csv_path = args.output_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "auroc", "average_precision", "n_positive", "n_negative"])
        writer.writeheader()
        writer.writerows(results)

    print("\n=== Results ===")
    print(f"{'method':<14} {'AUROC':>8} {'AP':>8} {'n_pos':>8} {'n_neg':>8}")
    for r in results:
        print(f"{r['method']:<14} {r['auroc']:>8.4f} {r['average_precision']:>8.4f} {r['n_positive']:>8d} {r['n_negative']:>8d}")
    print(f"Saved: {csv_path}")

    # ---- 6d. Per-hazard-image heatmaps ----

    # Shared color scale per method (percentile-clipped) so heatmaps are
    # comparable image-to-image, computed from all floor scores seen.
    vmin_vmax = {}
    for name, s in scores.items():
        all_scores = np.concatenate([s["traversable"], s["hazard"]])
        vmin_vmax[name] = (float(np.percentile(all_scores, 1)), float(np.percentile(all_scores, 99)))

    num_floor_rows = grid_size - row_start
    offset = 0
    for path in hazard_paths:
        n_patches = num_floor_rows * grid_size
        image_bgr = hazard_images[path.stem]

        score_grids = {}
        for name, s in scores.items():
            flat = s["hazard"][offset : offset + n_patches]
            grid = np.full((grid_size, grid_size), np.nan, dtype=np.float32)
            grid[row_start:, :] = flat.reshape(num_floor_rows, grid_size)
            score_grids[name] = grid

        save_hazard_heatmap(image_bgr, score_grids, vmin_vmax, heatmap_dir / f"{path.stem}.png")
        offset += n_patches

    print(f"Saved {len(hazard_paths)} hazard heatmaps to {heatmap_dir}")

    # ---- 7. Verdict ----

    best = max(results, key=lambda r: r["auroc"])
    print("\n=== Verdict ===")
    print(f"Best method: {best['method']} (AUROC={best['auroc']:.4f}, AP={best['average_precision']:.4f})")

    if best["auroc"] > 0.85:
        print("Manifold approach validated - hazard patches are separable.")
    elif best["auroc"] >= 0.7:
        print("Marginal separation - consider adding a second signal or the pixel-diff branch.")
    else:
        print("Poor separation - manifold approach on DINOv2 features alone is not sufficient for these hazard types.")


if __name__ == "__main__":
    main()
