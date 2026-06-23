"""
- Uses ConvAutoencoderNoBN (without BatchNorm), which showed a better
  overall structural coherence (higher full SSIM) without any cost on the
  inpainting performance.
- Optimizes a combined loss:
      loss_total = alpha * loss_masked + (1 - alpha) * loss_full
  instead of optimizing only loss_masked. The term loss_full acts as
  regularization: it penalizes any drift in visible areas, while
  leaving the priority (high alpha) to the reconstruction of the masked area.
"""

import os
import json
import argparse
import torch

from dataset import get_dataloaders
from model_no_bn import ConvAutoencoderNoBN
from train import get_device, masked_mse_loss, full_mse_loss


def run_epoch_combined(model, dataloader, device, alpha, optimizer=None):
    """
    Comme run_epoch() dans train.py, mais l'optimiseur est guidé par la loss combinée
        loss_combined = alpha * loss_masked + (1 - alpha) * loss_full
    Les 3 valeurs (combined, masked, full) sont retournées pour analyse complète.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_combined, total_masked, total_full = 0.0, 0.0, 0.0
    n_batches = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in dataloader:
            image = batch["image"].to(device)
            masked_img = batch["masked_img"].to(device)
            mask = batch["mask"].to(device)

            output = model(masked_img)

            loss_masked = masked_mse_loss(output, image, mask)
            loss_full = full_mse_loss(output, image)
            loss_combined = alpha * loss_masked + (1 - alpha) * loss_full

            if is_train:
                optimizer.zero_grad()
                loss_combined.backward()  # <-- we are optimizing the COMBINED loss this time
                optimizer.step()

            total_combined += loss_combined.item()
            total_masked += loss_masked.item()
            total_full += loss_full.item()
            n_batches += 1

    return total_combined / n_batches, total_masked / n_batches, total_full / n_batches


def train_combined(
    num_epochs=30,
    batch_size=64,
    mask_size=8,
    lr=1e-3,
    alpha=0.8,
    base_channels=32,
    latent_channels=128,
    results_dir="../results",
    checkpoint_name="ae_inpainting_combined.pth",
):
    device = get_device()
    print(f"Device utilisé : {device}")
    print(f"Modèle : ConvAutoencoderNoBN + loss combinée (alpha={alpha})")
    print(f"  loss_totale = {alpha}*loss_masked + {1 - alpha:.2f}*loss_full\n")

    os.makedirs(results_dir, exist_ok=True)

    train_loader, test_loader = get_dataloaders(batch_size=batch_size, mask_size=mask_size)

    model = ConvAutoencoderNoBN(base_channels=base_channels, latent_channels=latent_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss_combined": [], "train_loss_masked": [], "train_loss_full": [],
        "test_loss_combined": [], "test_loss_masked": [], "test_loss_full": [],
    }

    best_test_masked = float("inf")

    for epoch in range(1, num_epochs + 1):
        train_combined_l, train_masked, train_full = run_epoch_combined(
            model, train_loader, device, alpha, optimizer
        )
        test_combined_l, test_masked, test_full = run_epoch_combined(
            model, test_loader, device, alpha, optimizer=None
        )

        history["train_loss_combined"].append(train_combined_l)
        history["train_loss_masked"].append(train_masked)
        history["train_loss_full"].append(train_full)
        history["test_loss_combined"].append(test_combined_l)
        history["test_loss_masked"].append(test_masked)
        history["test_loss_full"].append(test_full)

        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"Train [masked={train_masked:.5f} | full={train_full:.5f} | combined={train_combined_l:.5f}] | "
            f"Test [masked={test_masked:.5f} | full={test_full:.5f} | combined={test_combined_l:.5f}]"
        )

        # Toujours sélectionner le meilleur modèle selon test_masked, pour rester
        # comparable aux 2 expériences précédentes (même critère de sélection)
        if test_masked < best_test_masked:
            best_test_masked = test_masked
            torch.save(model.state_dict(), os.path.join(results_dir, checkpoint_name))

    history_path = os.path.join(results_dir, "training_history_combined.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n✅ Entraînement terminé. Meilleur modèle sauvegardé dans {results_dir}/{checkpoint_name}")
    print(f"   Historique sauvegardé dans {history_path}")

    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement avec loss combinée (masked + full).")
    parser.add_argument(
        "--alpha", type=float, default=0.8,
        help="Poids de loss_masked dans la loss combinée (1-alpha = poids de loss_full). Défaut: 0.8"
    )
    args = parser.parse_args()

    train_combined(num_epochs=30, batch_size=64, mask_size=8, lr=1e-3, alpha=args.alpha)