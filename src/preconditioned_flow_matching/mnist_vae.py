"""ResNet variational autoencoder for 28×28 MNIST images."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.gn1(x)))
        h = self.dropout(h)
        h = self.conv2(F.silu(self.gn2(h)))
        return x + h


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, n_res: int = 2, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.res_blocks = nn.ModuleList(
            [ResBlock(out_ch, dropout) for _ in range(n_res)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        for block in self.res_blocks:
            x = block(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, n_res: int = 2, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.res_blocks = nn.ModuleList(
            [ResBlock(out_ch, dropout) for _ in range(n_res)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        for block in self.res_blocks:
            x = block(x)
        return x


class MNISTVariationalAutoencoder(nn.Module):
    """Encode [batch, 1, 28, 28] images as diagonal Gaussian distributions."""

    def __init__(
        self,
        img_channels: int = 1,
        latent_dim: int = 64,
        base_channels: int = 128,
        n_res_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        self.enc_init = nn.Conv2d(img_channels, base_channels, 3, padding=1)
        self.enc_down1 = DownBlock(
            base_channels, base_channels * 2, n_res_blocks, dropout
        )
        self.enc_down2 = DownBlock(
            base_channels * 2, base_channels * 4, n_res_blocks, dropout
        )
        self.enc_bottleneck = nn.ModuleList(
            [ResBlock(base_channels * 4, dropout) for _ in range(n_res_blocks)]
        )
        self.enc_final = nn.Sequential(nn.GroupNorm(8, base_channels * 4), nn.SiLU())

        latent_spatial = base_channels * 4 * 7 * 7
        self.fc_mu = nn.Linear(latent_spatial, latent_dim)
        self.fc_logvar = nn.Linear(latent_spatial, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, latent_spatial)
        self.dec_bottleneck = nn.ModuleList(
            [ResBlock(base_channels * 4, dropout) for _ in range(n_res_blocks)]
        )
        self.dec_up1 = UpBlock(
            base_channels * 4, base_channels * 2, n_res_blocks, dropout
        )
        self.dec_up2 = UpBlock(base_channels * 2, base_channels, n_res_blocks, dropout)
        self.dec_final = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, img_channels, 3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_init(x)
        h = self.enc_down1(h)
        h = self.enc_down2(h)
        for block in self.enc_bottleneck:
            h = block(h)
        h = self.enc_final(h)
        h = h.flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z)
        h = h.view(z.size(0), -1, 7, 7)
        for block in self.dec_bottleneck:
            h = block(h)
        h = self.dec_up1(h)
        h = self.dec_up2(h)
        h = self.dec_final(h)
        return h

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar


class PerceptualLoss(nn.Module):
    """Frozen VGG16 features for the VAE reconstruction objective."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16]
        self.features.eval().requires_grad_(False)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction_rgb = prediction.repeat(1, 3, 1, 1)
        target_rgb = target.repeat(1, 3, 1, 1)
        first = self.features((prediction_rgb - self.mean) / self.std)
        second = self.features((target_rgb - self.mean) / self.std)
        return F.mse_loss(first, second)
