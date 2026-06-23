"""
make_comparison_figure.py
Assemble une figure unique comparant, pour les mêmes images de test,
l'original | masqué | baseline | BN | no-BN | combined.

Ce script suppose que tu as déjà lancé :
  - baseline.py
  - evaluate.py --variant bn
  - evaluate.py --variant no_bn
  - evaluate.py --variant combined
(les checkpoints .pth doivent donc déjà exister dans ../results)

Usage : python make_comparison_figure.py
Sortie : ../results/qualitative_comparison.png (prêt à uploader sur Overleaf
dans figures/, sous ce même nom, pour correspondre à 5_results.tex)
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset import get_dataloaders
from model import ConvAutoencoder
from model_no_bn import ConvAutoencoderNoBN
from train import get_device
from evaluate import denormalize
from baseline import naive_mean_fill

N_EXAMPLES = 4  # number of lines (images) in the figure


def main():
    device = get_device()
    _, test_loader = get_dataloaders(batch_size=64, mask_size=8)
    batch = next(iter(test_loader))

    image = batch["image"][:N_EXAMPLES]
    masked_img = batch["masked_img"][:N_EXAMPLES]
    mask = batch["mask"][:N_EXAMPLES]

    # --- Baseline (no model, direct calculation) ---
    output_baseline = naive_mean_fill(masked_img, mask)

    # --- Template with BatchNorm ---
    model_bn = ConvAutoencoder(base_channels=32, latent_channels=128).to(device)
    model_bn.load_state_dict(torch.load("../results/ae_inpainting.pth", map_location=device))
    model_bn.eval()
    with torch.no_grad():
        output_bn = model_bn(masked_img.to(device)).cpu()

    # --- Model without BatchNorm ---
    model_no_bn = ConvAutoencoderNoBN(base_channels=32, latent_channels=128).to(device)
    model_no_bn.load_state_dict(torch.load("../results/ae_inpainting_no_bn.pth", map_location=device))
    model_no_bn.eval()
    with torch.no_grad():
        output_no_bn = model_no_bn(masked_img.to(device)).cpu()

    # --- Model without BatchNorm + combined loss---
    model_combined = ConvAutoencoderNoBN(base_channels=32, latent_channels=128).to(device)
    model_combined.load_state_dict(torch.load("../results/ae_inpainting_combined.pth", map_location=device))
    model_combined.eval()
    with torch.no_grad():
        output_combined = model_combined(masked_img.to(device)).cpu()

    # --- Denormalization [-1.1] -> [0.1] for display ---
    cols = [
        ("Original", denormalize(image)),
        ("Masked", denormalize(masked_img)),
        ("Baseline", denormalize(output_baseline)),
        ("AE (BN)", denormalize(output_bn)),
        ("AE (no BN)", denormalize(output_no_bn)),
        ("AE (no BN,\ncombined)", denormalize(output_combined)),
    ]

    fig, axes = plt.subplots(N_EXAMPLES, len(cols), figsize=(2 * len(cols), 2 * N_EXAMPLES))

    for i in range(N_EXAMPLES):
        for j, (title, tensor) in enumerate(cols):
            ax = axes[i, j]
            img = np.transpose(tensor[i].numpy(), (1, 2, 0))
            ax.imshow(np.clip(img, 0, 1))
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=10)

    plt.tight_layout()
    save_path = "../results/qualitative_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Comparative figure saved in {save_path}")
    plt.show()


if __name__ == "__main__":
    main()