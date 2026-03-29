import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def grid_to_imshow_array(grid: torch.Tensor) -> np.ndarray:
    arr = grid.detach().cpu().numpy()
    if arr.ndim != 3:
        raise ValueError(f"Unexpected grid shape: {arr.shape}")
    # make_grid may return 3 channels even for grayscale inputs.
    if arr.shape[0] == 1:
        return arr[0]
    return np.transpose(arr, (1, 2, 0))


class CAE(nn.Module):
    def __init__(self, latent_channels: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, latent_channels, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 16, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(32 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(32 * 7 * 7, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 32 * 7 * 7)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(-1, 32, 7, 7)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


@dataclass
class EpochLog:
    epoch: int
    train_loss: float
    test_mse: float


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_loaders(batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader]:
    transform = transforms.ToTensor()
    train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def add_noise(x: torch.Tensor, noise_std: float) -> torch.Tensor:
    return torch.clamp(x + noise_std * torch.randn_like(x), 0.0, 1.0)


def vae_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    recon_loss = F.mse_loss(recon, x, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl


@torch.no_grad()
def evaluate_mse(model_name: str, model: nn.Module, loader: DataLoader, device: torch.device, noise_std: float) -> float:
    model.eval()
    mse_sum = 0.0
    count = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        x_input = add_noise(x, noise_std) if model_name == "dae" else x

        if model_name == "vae":
            recon, _, _ = model(x_input)
        else:
            recon = model(x_input)

        batch_mse = F.mse_loss(recon, x, reduction="sum")
        mse_sum += batch_mse.item()
        count += x.numel()
    return mse_sum / count


def train_one_epoch(
    model_name: str,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    noise_std: float,
) -> float:
    model.train()
    running = 0.0
    total = 0

    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        x_input = add_noise(x, noise_std) if model_name == "dae" else x

        optimizer.zero_grad()

        if model_name == "vae":
            recon, mu, logvar = model(x_input)
            loss = vae_loss(recon, x, mu, logvar)
        else:
            recon = model(x_input)
            loss = F.mse_loss(recon, x, reduction="mean")

        loss.backward()
        optimizer.step()

        running += loss.item() * x.size(0)
        total += x.size(0)

    return running / max(total, 1)


def save_loss_curve(history: List[EpochLog], model_name: str, out_dir: Path) -> None:
    epochs = [h.epoch for h in history]
    train_loss = [h.train_loss for h in history]
    test_mse = [h.test_mse for h in history]

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, train_loss, marker="o", label="Train Loss")
    plt.plot(epochs, test_mse, marker="s", label="Test MSE")
    plt.title(f"{model_name.upper()} Training Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss / MSE")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / f"{model_name}_loss.png", dpi=160)
    plt.close()


@torch.no_grad()
def save_reconstruction(
    model_name: str,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    noise_std: float,
    n: int = 8,
) -> None:
    model.eval()
    x, _ = next(iter(loader))
    x = x[:n].to(device)
    x_input = add_noise(x, noise_std) if model_name == "dae" else x

    if model_name == "vae":
        recon, _, _ = model(x_input)
    else:
        recon = model(x_input)

    x_cpu = x.cpu()
    x_input_cpu = x_input.cpu()
    recon_cpu = recon.cpu()

    if model_name == "dae":
        stack = torch.cat([x_input_cpu, recon_cpu, x_cpu], dim=0)
        title = "Top: Noisy Input / Middle: Reconstruction / Bottom: Original"
        rows = 3
    else:
        stack = torch.cat([x_cpu, recon_cpu], dim=0)
        title = "Top: Original / Bottom: Reconstruction"
        rows = 2

    grid = make_grid(stack, nrow=n, padding=2)
    plt.figure(figsize=(n * 1.2, rows * 1.6))
    grid_img = grid_to_imshow_array(grid)
    if grid_img.ndim == 2:
        plt.imshow(grid_img, cmap="gray")
    else:
        plt.imshow(grid_img)
    plt.title(f"{model_name.upper()} Reconstruction\n{title}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / f"{model_name}_reconstruction.png", dpi=160)
    plt.close()


@torch.no_grad()
def save_vae_latent_space(model: VAE, loader: DataLoader, device: torch.device, out_dir: Path, max_points: int = 5000) -> None:
    model.eval()
    zs = []
    ys = []

    for x, y in loader:
        x = x.to(device)
        mu, _ = model.encode(x)
        zs.append(mu.cpu())
        ys.append(y)
        if sum(z.shape[0] for z in zs) >= max_points:
            break

    z = torch.cat(zs, dim=0)[:max_points].numpy()
    y = torch.cat(ys, dim=0)[:max_points].numpy()

    plt.figure(figsize=(7, 6))
    sc = plt.scatter(z[:, 0], z[:, 1], c=y, cmap="tab10", s=8, alpha=0.7)
    plt.colorbar(sc, ticks=range(10), label="Digit")
    plt.title("VAE Latent Space (mu)")
    plt.xlabel("z1")
    plt.ylabel("z2")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "vae_latent_space.png", dpi=160)
    plt.close()


@torch.no_grad()
def save_vae_generated_samples(model: VAE, device: torch.device, out_dir: Path, n: int = 8) -> None:
    model.eval()
    z = torch.randn(n * n, model.latent_dim, device=device)
    samples = model.decode(z).cpu()
    grid = make_grid(samples, nrow=n, padding=2)

    plt.figure(figsize=(8, 8))
    grid_img = grid_to_imshow_array(grid)
    if grid_img.ndim == 2:
        plt.imshow(grid_img, cmap="gray")
    else:
        plt.imshow(grid_img)
    plt.title("VAE Generated Samples")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "vae_generated_samples.png", dpi=160)
    plt.close()


def build_model(model_name: str, device: torch.device, latent_dim: int) -> nn.Module:
    if model_name in ("cae", "dae"):
        model = CAE()
    elif model_name == "vae":
        model = VAE(latent_dim=latent_dim)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model.to(device)


def run_model(
    model_name: str,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    out_dir: Path,
    latent_dim: int,
    noise_std: float,
) -> Dict:
    model = build_model(model_name, device, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: List[EpochLog] = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model_name, model, train_loader, optimizer, device, noise_std)
        test_mse = evaluate_mse(model_name, model, test_loader, device, noise_std)
        history.append(EpochLog(epoch=epoch, train_loss=train_loss, test_mse=test_mse))
        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.6f} test_mse={test_mse:.6f}"
        )

    elapsed = time.perf_counter() - start

    save_loss_curve(history, model_name, out_dir)
    save_reconstruction(model_name, model, test_loader, device, out_dir, noise_std)

    if model_name == "vae":
        save_vae_latent_space(model, test_loader, device, out_dir)
        save_vae_generated_samples(model, device, out_dir)

    torch.save(model.state_dict(), out_dir / "models" / f"{model_name}.pt")

    metrics = {
        "model": model_name,
        "epochs": epochs,
        "learning_rate": lr,
        "noise_std": noise_std if model_name == "dae" else 0.0,
        "final_train_loss": history[-1].train_loss,
        "final_test_mse": history[-1].test_mse,
        "best_test_mse": min(h.test_mse for h in history),
        "training_time_sec": elapsed,
        "history": [h.__dict__ for h in history],
    }

    (out_dir / "metrics" / f"{model_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CAE/VAE/DAE on MNIST")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["cae", "vae", "dae"],
        choices=["cae", "vae", "dae"],
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--latent-dim", type=int, default=2)
    parser.add_argument("--dae-noise-std", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader = get_loaders(args.batch_size, args.num_workers)

    summary: Dict[str, Dict] = {}
    for model_name in args.models:
        summary[model_name] = run_model(
            model_name=model_name,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            out_dir=out_dir,
            latent_dim=args.latent_dim,
            noise_std=args.dae_noise_std,
        )

    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Summary ===")
    for model_name, m in summary.items():
        print(
            f"{model_name}: final_test_mse={m['final_test_mse']:.6f}, "
            f"best_test_mse={m['best_test_mse']:.6f}, time={m['training_time_sec']:.1f}s"
        )


if __name__ == "__main__":
    main()
