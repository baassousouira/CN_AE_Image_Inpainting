"""
Same training as train.py, but with the model without BatchNorm

ConvAutoencoderNoBN, to directly compare the effect of BatchNorm on:
  - the drift of loss_full during training
  - the final PSNR/SSIM metrics (full image vs masked area)

Reuses the same functions as train.py (masked_mse_loss, full_mse_loss, run_epoch)
to ensure a strictly equivalent comparison, only the model changes
"""

import os
import json
import torch

from dataset import get_dataloaders
from model_no_bn import ConvAutoencoderNoBN
from train import get_device, run_epoch  # the existing training logic is reused


def train_no_bn(
    num_epochs=30,
    batch_size=64,
    mask_size=8,
    lr=1e-3,
    base_channels=32,
    latent_channels=128,
    results_dir="../results",
    checkpoint_name="ae_inpainting_no_bn.pth",
):
    device = get_device()
    print(f"Device used : {device}")
    print("Model : ConvAutoencoderNoBN (without BatchNorm) — control experience\n")

    os.makedirs(results_dir, exist_ok=True)

    train_loader, test_loader = get_dataloaders(batch_size=batch_size, mask_size=mask_size)

    model = ConvAutoencoderNoBN(base_channels=base_channels, latent_channels=latent_channels).to(device)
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

        if test_masked < best_test_loss:
            best_test_loss = test_masked
            torch.save(model.state_dict(), os.path.join(results_dir, checkpoint_name))

    history_path = os.path.join(results_dir, "training_history_no_bn.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining completed. Best template saved in {results_dir}/{checkpoint_name}")
    print(f" History saved in {history_path}")

    return model, history


if __name__ == "__main__":
    train_no_bn(num_epochs=30, batch_size=64, mask_size=8, lr=1e-3)