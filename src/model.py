"""
CNN architecture for Inpainting

Architecture classique (sans skip connections) :
    Encoder : Conv2d -> BatchNorm -> ReLU (x3, downsampling avec stride=2)
    Bottleneck : espace latent compressé
    Decoder : ConvTranspose2d -> BatchNorm -> ReLU (x3, upsampling avec stride=2)
    Sortie : Conv2d -> Tanh (pour matcher la normalisation [-1, 1] des images)

Input/Output : (batch, 3, 32, 32)  -- CIFAR-10
"""

import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):
    """
    CNN Simple autoencoder for inpainting on CIFAR-10 (images 32x32).

    The encoder gradually reduces the spatial resolution (32 -> 16 -> 8 -> 4)
    while increasing the number of channels, to force the network to learn
    a compressed representation (the "bottleneck"). The decoder does the opposite.
    """

    def __init__(self, base_channels=32, latent_channels=128):
        super().__init__()

        # ----- ENCODER -----
        # 32x32x3 -> 16x16xC -> 8x8x2C -> 4x4x4C
        self.encoder = nn.Sequential(
            nn.Conv2d(3, base_channels, kernel_size=4, stride=2, padding=1),       # 32 -> 16
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
        )

        # ----- BOTTLENECK -----
        # We’re still compressing the latent space a little (4x4 remains)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 4, latent_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(latent_channels),
            nn.ReLU(inplace=True),
        )

        # ----- DECODER -----
        # 4x4xL -> 8x8x4C -> 16x16x2C -> 32x32x3
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, base_channels * 4, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1),  # 16 -> 32
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_channels, 3, kernel_size=3, stride=1, padding=1),  # return to 3 RGB channels
            nn.Tanh()  # output in [-1, 1], to match the normalization of images
        )

    def forward(self, x):
        z = self.encoder(x)
        z = self.bottleneck(z)
        out = self.decoder(z)
        return out


if __name__ == "__main__":
    # Quick short test: check that the dimensions are correct
    model = ConvAutoencoder()
    dummy_input = torch.randn(8, 3, 32, 32)  # batch of 8 masked images
    output = model(dummy_input)

    print("Intput  :", dummy_input.shape)
    print("Output  :", output.shape)
    assert output.shape == dummy_input.shape, "Output must be same shape as input (ex: 32x32)"

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total number of parameters : {n_params:,}")
    print("The model works correctly")