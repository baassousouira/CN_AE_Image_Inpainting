"""
Quantitative (PSNR, SSIM) and qualitative evaluation (visualizations) of the model
of trained inpainting

Requires that train.py has already been launched (the checkpoint must exist in ../results).
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from dataset import get_dataloaders
from model import ConvAutoencoder
from model_no_bn import ConvAutoencoderNoBN
from train import get_device


def denormalize(img_tensor):
    """
    Converts a normalized image [-1, 1] -> [0, 1] for display/calculation of metrics.
    img_tensor: (C, H, W) or (B, C, H, W), values in [-1, 1].
    """
    return (img_tensor * 0.5 + 0.5).clamp(0, 1)


def compute_metrics(model, dataloader, device, n_samples=None):
    """
    Calculates average PSNR and SSIM on the dataset, both:
      - on the entire reconstructed image
      - on the masked area only

    Returns a dict with the 4 average metrics.
    """
    model.eval()

    psnr_full_list, ssim_full_list = [], []
    psnr_masked_list, ssim_masked_list = [], []

    count = 0
    with torch.no_grad():
        for batch in dataloader:
            image = batch["image"].to(device)
            masked_img = batch["masked_img"].to(device)
            mask = batch["mask"].to(device)

            output = model(masked_img)

            # Denormalization [-1.1] -> [0.1] for interpretable metrics
            image_np = denormalize(image).cpu().numpy()
            output_np = denormalize(output).cpu().numpy()
            mask_np = mask.cpu().numpy()  # (B, 1, H, W), velues 0/1

            for i in range(image_np.shape[0]):
                img = np.transpose(image_np[i], (1, 2, 0))      # (H, W, 3)
                out = np.transpose(output_np[i], (1, 2, 0))     # (H, W, 3)
                m = mask_np[i, 0]                                 # (H, W), 1=visible, 0=hidden

                # --- Metrics on the entire image ---
                psnr_full_list.append(peak_signal_noise_ratio(img, out, data_range=1.0))
                ssim_full_list.append(structural_similarity(img, out, channel_axis=2, data_range=1.0))

                # --- Hidden Area Metrics Only ---
                # We extract the rectangle encompassing the hidden area (the mask is square centered)
                rows = np.where((1 - m).any(axis=1))[0]
                cols = np.where((1 - m).any(axis=0))[0]
                if len(rows) > 0 and len(cols) > 0:
                    r0, r1 = rows.min(), rows.max() + 1
                    c0, c1 = cols.min(), cols.max() + 1
                    img_crop = img[r0:r1, c0:c1, :]
                    out_crop = out[r0:r1, c0:c1, :]

                    psnr_masked_list.append(peak_signal_noise_ratio(img_crop, out_crop, data_range=1.0))
                    # win_size must be <= smallest size of the crop and odd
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


def visualize_results(model, dataloader, device, n_examples=6, save_path="../results/qualitative_results.png"):
    """
    Display/save a grid: original image | hidden image | reconstruction
    for n_examples images from the dataloader.
    """
    model.eval()
    batch = next(iter(dataloader))

    image = batch["image"][:n_examples].to(device)
    masked_img = batch["masked_img"][:n_examples].to(device)

    with torch.no_grad():
        output = model(masked_img)

    image = denormalize(image).cpu()
    masked_img = denormalize(masked_img).cpu()
    output = denormalize(output).cpu()

    fig, axes = plt.subplots(n_examples, 3, figsize=(6, 2 * n_examples))
    col_titles = ["Original", "Masked (input)", "Reconstructed"]

    for i in range(n_examples):
        for j, img in enumerate([image[i], masked_img[i], output[i]]):
            ax = axes[i, j]
            ax.imshow(np.transpose(img.numpy(), (1, 2, 0)))
            ax.axis("off")
            if i == 0:
                ax.set_title(col_titles[j], fontsize=11)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Visualization saved in {save_path}")
    plt.show()


def find_best_worst_examples(model, dataloader, device, n_show=3):
    """
    Browse the dataset and find the best n_shows and n_shows worse
    reconstructions (according to PSNR on the masked area).
    Useful for the Discussion / Failure points section of the report.
    """
    model.eval()
    results = []  # liste de (psnr_masked, image, masked_img, output)

    with torch.no_grad():
        for batch in dataloader:
            image = batch["image"].to(device)
            masked_img = batch["masked_img"].to(device)
            mask = batch["mask"].to(device)
            output = model(masked_img)

            image_np = denormalize(image).cpu().numpy()
            output_np = denormalize(output).cpu().numpy()
            mask_np = mask.cpu().numpy()

            for i in range(image_np.shape[0]):
                img = np.transpose(image_np[i], (1, 2, 0))
                out = np.transpose(output_np[i], (1, 2, 0))
                m = mask_np[i, 0]

                rows = np.where((1 - m).any(axis=1))[0]
                cols = np.where((1 - m).any(axis=0))[0]
                r0, r1 = rows.min(), rows.max() + 1
                c0, c1 = cols.min(), cols.max() + 1

                psnr_val = peak_signal_noise_ratio(
                    img[r0:r1, c0:c1, :], out[r0:r1, c0:c1, :], data_range=1.0
                )
                # We directly store the DENORMALIZED versions [0,1], already ready for display.
                results.append((
                    psnr_val,
                    denormalize(image[i]).cpu(),
                    denormalize(masked_img[i]).cpu(),
                    denormalize(output[i]).cpu(),
                ))

    results.sort(key=lambda x: x[0])  # increasing sorting by PSNR
    worst = results[:n_show]
    best = results[-n_show:]

    return best, worst


def plot_best_worst(best, worst, save_path="../results/best_worst_examples.png"):
    """Displays the best and worst examples side by side (original | hidden | reconstructed).
    The tensors in best/worst are already denormalized (values in [0, 1])."""
    n = len(best)
    fig, axes = plt.subplots(2 * n, 3, figsize=(6, 2 * 2 * n))
    col_titles = ["Original", "MAsked", "Reconstructed"]

    groups = [("Best (high PSNR)", best), ("Worst (low PSNR)", worst)]
    row = 0
    for group_name, group in groups:
        for psnr_val, image, masked_img, output in group:
            for j, img in enumerate([image, masked_img, output]):
                ax = axes[row, j]
                ax.imshow(np.transpose(img.numpy(), (1, 2, 0)))
                ax.axis("off")
                if j == 0:
                    ax.set_ylabel(f"PSNR={psnr_val:.1f}dB", fontsize=9)
                if row == 0:
                    ax.set_title(col_titles[j], fontsize=11)
            row += 1

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Best/worst examples saved in {save_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation of the inpainting model")
    parser.add_argument(
        "--variant", type=str, default="bn", choices=["bn", "no_bn", "combined"],
        help="Which model you want to evaluate: 'bn', 'no_bn', or 'combined' (no_bn + loss combined)."
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Device used : {device}")

    _, test_loader = get_dataloaders(batch_size=64, mask_size=8)

    # Sélection du modèle et du checkpoint correspondant selon --variant
    if args.variant == "bn":
        model = ConvAutoencoder(base_channels=32, latent_channels=128).to(device)
        checkpoint_path = "../results/ae_inpainting.pth"
        qualitative_path = "../results/qualitative_results_bn.png"
        best_worst_path = "../results/best_worst_examples_bn.png"
    elif args.variant == "no_bn":
        model = ConvAutoencoderNoBN(base_channels=32, latent_channels=128).to(device)
        checkpoint_path = "../results/ae_inpainting_no_bn.pth"
        qualitative_path = "../results/qualitative_results_no_bn.png"
        best_worst_path = "../results/best_worst_examples_no_bn.png"
    else:  # combined
        model = ConvAutoencoderNoBN(base_channels=32, latent_channels=128).to(device)
        checkpoint_path = "../results/ae_inpainting_combined.pth"
        qualitative_path = "../results/qualitative_results_combined.png"
        best_worst_path = "../results/best_worst_examples_combined.png"

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Model uploaded from {checkpoint_path} (variant={args.variant})")

    # --- 1. Métriques quantitatives ---
    print("\n===Calculation of PSNR / SSIM metrics on TEST set ===")
    metrics = compute_metrics(model, test_loader, device)
    print(f"Number of images evaluated : {metrics['n_samples']}")
    print(f"PSNR (entire image)     : {metrics['psnr_full']:.2f} dB")
    print(f"SSIM (entire image)     : {metrics['ssim_full']:.4f}")
    print(f"PSNR (masked area)      : {metrics['psnr_masked']:.2f} dB")
    print(f"SSIM (masked area)      : {metrics['ssim_masked']:.4f}")

    # Sauvegarde des métriques en JSON pour faciliter la comparaison/le rapport
    metrics_path = f"../results/metrics_{args.variant}.json"
    import json
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved in {metrics_path}")

    # --- 2. Visualisation qualitative (échantillon aléatoire) ---
    print("\n=== Generating Qualitative Visualizations ===")
    visualize_results(model, test_loader, device, n_examples=6, save_path=qualitative_path)

    # --- 3. Meilleurs / pires cas (pour la section Discussion du rapport) ---
    print("\n=== Search for the best and worst examples ===")
    best, worst = find_best_worst_examples(model, test_loader, device, n_show=3)
    plot_best_worst(best, worst, save_path=best_worst_path)