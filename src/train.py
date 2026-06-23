"""
CNN Autoencoder training loop for inpainting (self-supervised)

Two MSE losses a computed at each epoch:
  - loss_masked : MSE only on the hidden area (= area to be inpainted)
                  -> It is this loss that guides the optimizer (backward/step)
  - loss_full   : MSE on the entire image (classic AE way)
                  -> calculated only for analysis/comparison, does NOT influence training

Self-supervised training: no external label is used
-> only the image itself (masked as input, original as target)
"""

import os
import json
import torch
import torch.nn as nn
from tqdm import tqdm

from dataset import get_dataloaders
from model import ConvAutoencoder


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def masked_mse_loss(output, target, mask):
    """
    loss_masked 
    MSE calculée UNIQUEMENT sur la zone cachée (où mask == 0).

    We use (1 - mask) to select the hidden area, then we normalize
    by the number of hidden pixels 
    """
    hidden_region = 1 - mask  # 1: hidden, 0: visible
    squared_error = (output - target) ** 2
    masked_error = squared_error * hidden_region

    # Normalization : sum of errors / number of pixels actually hidden
    n_hidden_pixels = hidden_region.sum() * output.shape[1]  # x channels (mask broadcast 1->3 channels)
    loss = masked_error.sum() / (n_hidden_pixels + 1e-8)
    return loss


def full_mse_loss(output, target):
    """Classic MSE on the entire image (standard AE, for comparison)."""
    criterion = nn.MSELoss()
    return criterion(output, target)


def run_epoch(model, dataloader, device, optimizer=None):
    """
    Launch an epoch (train if optimizer provided, eval otherwise).
    Returns the two average losses (masked, full) on the epoch.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss_masked = 0.0
    total_loss_full = 0.0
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

            if is_train:
                optimizer.zero_grad()
                loss_masked.backward()  # <-- optimize ONLY on  loss_masked
                optimizer.step()

            total_loss_masked += loss_masked.item()
            total_loss_full += loss_full.item()
            n_batches += 1

    return total_loss_masked / n_batches, total_loss_full / n_batches


def train(
    num_epochs=30,
    batch_size=64,
    mask_size=8,
    lr=1e-3,
    base_channels=32,
    latent_channels=128,
    results_dir="../results",
    checkpoint_name="ae_inpainting.pth",
):
    device = get_device()
    print(f"Device utilisé : {device}")

    os.makedirs(results_dir, exist_ok=True)

    # --- Data ---
    train_loader, test_loader = get_dataloaders(
        batch_size=batch_size, mask_size=mask_size
    )

    # --- Model ---
    model = ConvAutoencoder(base_channels=base_channels, latent_channels=latent_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss_masked": [], "train_loss_full": [],
        "test_loss_masked": [], "test_loss_full": [],
    }

    best_test_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        train_masked, train_full = run_epoch(model, train_loader, device, optimizer)
        test_masked, test_full = run_epoch(model, test_loader, device, optimizer=None)

        history["train_loss_masked"].append(train_masked)
        history["train_loss_full"].append(train_full)
        history["test_loss_masked"].append(test_masked)
        history["test_loss_full"].append(test_full)

        print(
            f"Epoch {epoch:3d}/{num_epochs} | "
            f"Train [masked={train_masked:.5f} | full={train_full:.5f}] | "
            f"Test [masked={test_masked:.5f} | full={test_full:.5f}]"
        )

        # We save the best model according to the masked loss on the test set
        if test_masked < best_test_loss:
            best_test_loss = test_masked
            torch.save(model.state_dict(), os.path.join(results_dir, checkpoint_name))

    # Saving the history for later plots
    history_path = os.path.join(results_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining completed. Best template saved in {results_dir}/{checkpoint_name}")
    print(f"   History saved in {history_path}")

    return model, history


if __name__ == "__main__":
    train(num_epochs=30, batch_size=64, mask_size=8, lr=1e-3)