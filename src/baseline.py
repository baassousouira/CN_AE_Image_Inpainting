"""
Baseline naive for inpainting: no learning, the masked area is
simply filled in with the average color of the visible pixels of the image.

This baseline gives a reference lower bound: it allows to check
that the trained models (Exp 1/2/3) provide real added value by
relationship to a trivial strategy that uses no learned information.
"""

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from dataset import get_dataloaders
from evaluate import denormalize


def naive_mean_fill(masked_img, mask):
    """
    Fills the masked area with the average color of visible pixels
    of the SAME image (calculated per channel, on pixels where mask == 1).

    Args:
        masked_img: (B, 3, H, W), values in [-1, 1], area hidden from 0.
        mask: (B, 1, H, W), 1 = visible, 0 = hidden.

    Returns:
        output: (B, 3, H, W), image with the masked area filled by the average.
    """
    B, C, H, W = masked_img.shape
    output = masked_img.clone()

    for b in range(B):
        for c in range(C):
            visible_pixels = masked_img[b, c][mask[b, 0] == 1]
            mean_value = visible_pixels.mean()
            output[b, c][mask[b, 0] == 0] = mean_value

    return output


def compute_baseline_metrics(dataloader, n_samples=None):
    """Calculates PSNR/SSIM (full image and masked area) for the naive baseline."""
    psnr_full_list, ssim_full_list = [], []
    psnr_masked_list, ssim_masked_list = [], []
    count = 0

    for batch in dataloader:
        image = batch["image"]
        masked_img = batch["masked_img"]
        mask = batch["mask"]

        output = naive_mean_fill(masked_img, mask)

        image_np = denormalize(image).numpy()
        output_np = denormalize(output).numpy()
        mask_np = mask.numpy()

        for i in range(image_np.shape[0]):
            img = np.transpose(image_np[i], (1, 2, 0))
            out = np.transpose(output_np[i], (1, 2, 0))
            m = mask_np[i, 0]

            psnr_full_list.append(peak_signal_noise_ratio(img, out, data_range=1.0))
            ssim_full_list.append(structural_similarity(img, out, channel_axis=2, data_range=1.0))

            rows = np.where((1 - m).any(axis=1))[0]
            cols = np.where((1 - m).any(axis=0))[0]
            r0, r1 = rows.min(), rows.max() + 1
            c0, c1 = cols.min(), cols.max() + 1
            img_crop = img[r0:r1, c0:c1, :]
            out_crop = out[r0:r1, c0:c1, :]

            psnr_masked_list.append(peak_signal_noise_ratio(img_crop, out_crop, data_range=1.0))
            win_size = min(7, img_crop.shape[0], img_crop.shape[1])
            if win_size % 2 == 0:
                win_size -= 1
            win_size = max(win_size, 3)
            ssim_masked_list.append(
                structural_similarity(img_crop, out_crop, channel_axis=2, data_range=1.0, win_size=win_size)
            )

            count += 1
            if n_samples is not None and count >= n_samples:
                break
        if n_samples is not None and count >= n_samples:
            break

    return {
        "psnr_full": float(np.mean(psnr_full_list)),
        "ssim_full": float(np.mean(ssim_full_list)),
        "psnr_masked": float(np.mean(psnr_masked_list)),
        "ssim_masked": float(np.mean(ssim_masked_list)),
        "n_samples": count,
    }


def visualize_baseline(dataloader, n_examples=6, save_path="../results/qualitative_results_baseline.png"):
    """Display original | masked | filled (average) for a few examples"""
    batch = next(iter(dataloader))
    image = batch["image"][:n_examples]
    masked_img = batch["masked_img"][:n_examples]
    mask = batch["mask"][:n_examples]

    output = naive_mean_fill(masked_img, mask)

    image = denormalize(image)
    masked_img = denormalize(masked_img)
    output = denormalize(output)

    fig, axes = plt.subplots(n_examples, 3, figsize=(6, 2 * n_examples))
    col_titles = ["Original", "Masked (input)", "Filled (average)"]

    for i in range(n_examples):
        for j, img in enumerate([image[i], masked_img[i], output[i]]):
            ax = axes[i, j]
            ax.imshow(np.transpose(img.numpy(), (1, 2, 0)))
            ax.axis("off")
            if i == 0:
                ax.set_title(col_titles[j], fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Visualization saved in {save_path}")
    plt.show()


if __name__ == "__main__":
    _, test_loader = get_dataloaders(batch_size=64, mask_size=8)

    print("=== Calculation of PSNR / SSIM metrics for naive baseline ===")
    metrics = compute_baseline_metrics(test_loader)
    print(f"Number of images evaluated : {metrics['n_samples']}")
    print(f"PSNR (entire image)        : {metrics['psnr_full']:.2f} dB")
    print(f"SSIM (entire image)        : {metrics['ssim_full']:.4f}")
    print(f"PSNR (masked area)         : {metrics['psnr_masked']:.2f} dB")
    print(f"SSIM (masked area)         : {metrics['ssim_masked']:.4f}")

    metrics_path = "../results/metrics_baseline.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved in {metrics_path}")

    print("\n=== Generating Qualitative Visualizations ===")
    visualize_baseline(test_loader)