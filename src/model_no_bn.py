"""
Variant of ConvAutoencoder WITHOUT BatchNorm, to test the hypothesis that
BatchNorm (via its learned gamma/beta parameters) facilitates network drift on
the visible areas of the image when optimizing only the loss on the masked area.

Architecture identical to model.py, only the BatchNorm2d layers are removed.
Compare this model to ConvAutoencoder (model.py) on the same metrics:
  - evolution of loss_full during training
  - PSNR/SSIM on full frame vs masked area
"""

import torch
import torch.nn as nn


class ConvAutoencoderNoBN(nn.Module):
    """
    Same as ConvAutoencoder, but without any BatchNorm2d layer.
    Used as a control experiment to isolate the effect of BatchNorm
    on the drift of visible areas of the image.
    """

    def __init__(self, base_channels=32, latent_channels=128):
        super().__init__()

        # ----- ENCODER (sans BatchNorm) -----
        self.encoder = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=4, stride=2, padding=1),       # 32 -> 16
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.ReLU(inplace=True),
        )

        # ----- BOTTLENECK (sans BatchNorm) -----
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4, latent_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )

        # ----- DECODER (sans BatchNorm) -----
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, base_channels * 4, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1),  # 16 -> 32
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, 3, kernel_size=3, stride=1, padding=1),  # return to 3 RGB channels
            nn.Tanh()
        )

    def forward(self, x):
        z = self.encoder(x)
        z = self.bottleneck(z)
        out = self.decoder(z)
        return out


if __name__ == "__main__":
    model = ConvAutoencoderNoBN()
    dummy_input = torch.randn(8, 3, 32, 32)
    output = model(dummy_input)

    print("Input  :", dummy_input.shape)
    print("Output  :", output.shape)
    assert output.shape == dummy_input.shape

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Nombre total de paramètres : {n_params:,}")
    print("The NO BN model works correctly")