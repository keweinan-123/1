import torch
import torch.nn as nn
import torch.nn.functional as F


class HEVAE(nn.Module):
    def __init__(self, in_channels: int = 3, latent_channels: int = 4, hidden_channels: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels * 2, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels * 2, latent_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, hidden_channels * 2, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(hidden_channels * 2, hidden_channels, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels, 3, 1, 1),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents)


if __name__ == "__main__":
    import torch
    vae = HEVAE()
    x = torch.randn(2, 3, 64, 64)
    z = vae.encode(x)
    print(z.shape)
    recon = vae.decode(z)
    print(recon.shape)
