import math
import csv
import copy
import random

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from safetensors.torch import load_file

DATA_DIR = Path("/kaggle/input/datasets/panikapavlov/latents-sd-vae-ft-mse-256-50")

torch.set_num_threads(1)
class LatentDataset(Dataset):
    def __init__(self, data_dir):
        means = []
        logvars = []

        for path in sorted(data_dir.glob("shard_*.safetensors")):
            shard = load_file(str(path))
            means.append(shard["mean"])
            logvars.append(shard["logvar"])

        num_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        
        try:
            self.means = torch.cat(means)
            self.logvars = torch.cat(logvars)
        finally:
            torch.set_num_threads(num_threads)

    def __len__(self):
        return len(self.means)

    def __getitem__(self, idx):
        mean = self.means[idx]
        logvar = self.logvars[idx]

        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return z * 0.18215


dataset = LatentDataset(DATA_DIR)

loader = DataLoader(dataset, batch_size=128, shuffle=True, pin_memory=True, num_workers=0,)
print(f"Images: {len(dataset)}")

class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        x = F.scaled_dot_product_attention(q, k, v)

        x = x.transpose(1, 2).reshape(B, N, D)
        return self.proj(x)


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        hidden_dim = int(dim * mlp_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, dim),
        )

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )

        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = (self.adaLN(c).chunk(6, dim=-1))

        def modulate(x, shift, scale):
            return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))
        x = x + gate2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift2, scale2))

        return x

class TimestepEmbedder(nn.Module):
    def __init__(self, dim=384, frequency_dim=256):
        super().__init__()
        self.frequency_dim = frequency_dim

        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        half = self.frequency_dim // 2

        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / half
        )

        args = t.float()[:, None] * freqs[None, :]

        emb = torch.cat(
            [torch.cos(args), torch.sin(args)],
            dim=-1,
        )

        return self.mlp(emb)


def positional_embedding(grid_size, dim):
    y, x = torch.meshgrid(
        torch.arange(grid_size),
        torch.arange(grid_size),
        indexing="ij",
    )

    def encode(pos):
        half = dim // 4

        freqs = torch.exp(-math.log(10000) * torch.arange(half).float() / half)

        args = pos.reshape(-1, 1).float() * freqs[None, :]

        return torch.cat(
            [torch.sin(args), torch.cos(args)],
            dim=1,
        )

    return torch.cat([encode(y), encode(x)], dim=1,).unsqueeze(0)


class FinalLayer(nn.Module):
    def __init__(self, dim=384, patch_size=2, channels=4):
        super().__init__()

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 2 * dim),
        )

        self.linear = nn.Linear(dim, patch_size * patch_size * channels)

    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=-1)

        x = self.norm(x)
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        return self.linear(x)


class DiT(nn.Module):
    def __init__(self, latent_size=32, patch_size=2, channels=4, dim=384, depth=11, heads=6):
        super().__init__()

        self.latent_size = latent_size
        self.patch_size = patch_size
        self.channels = channels

        self.patch_embed = nn.Conv2d(
            channels,
            dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        self.t_embed = TimestepEmbedder(dim)

        grid_size = latent_size // patch_size

        self.register_buffer(
            "pos_embed",
            positional_embedding(grid_size, dim),
            persistent=False,
        )

        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])

        self.final_layer = FinalLayer(dim, patch_size, channels)
        self.initialize_weights()

    def initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.xavier_uniform_(self.patch_embed.weight.flatten(1))
        nn.init.zeros_(self.patch_embed.bias)

        for layer in (self.t_embed.mlp[0], self.t_embed.mlp[2]):
            nn.init.normal_(layer.weight, std=0.02)

        for block in self.blocks:
            nn.init.zeros_(block.adaLN[-1].weight)
            nn.init.zeros_(block.adaLN[-1].bias)

        nn.init.zeros_(self.final_layer.adaLN[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN[-1].bias)

        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def forward(self, x, t):
        b = x.shape[0]

        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        x = x + self.pos_embed

        c = self.t_embed(t)

        for block in self.blocks:
            x = block(x, c)

        x = self.final_layer(x, c)

        h = w = self.latent_size // self.patch_size
        p = self.patch_size

        x = x.reshape(b, h, w, p, p, self.channels)

        x = x.permute(0, 5, 1, 3, 2, 4)

        return x.reshape(b, self.channels, h * p, w * p)

class GaussianDiffusion:
    def __init__(self, timesteps=1000, s=0.008, device="cuda"):
        self.timesteps = timesteps
        self.device = device

        steps = torch.linspace(
            0, timesteps, timesteps + 1,
            dtype=torch.float64,
        )

        alpha_bar = torch.cos(
            ((steps / timesteps + s) / (1 + s))
            * math.pi / 2
        ) ** 2

        alpha_bar = alpha_bar / alpha_bar[0]

        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        betas = betas.clamp(max=0.999).float()

        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)

        self.sqrt_alpha_bar = torch.sqrt(alpha_bar).to(device)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar).to(device)

    def q_sample(self, x0, t, noise):
        sqrt_alpha = self.sqrt_alpha_bar[t][:, None, None, None]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alpha_bar[t][:, None, None, None]

        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

    def training_loss(self, model, x0):
        batch_size = x0.shape[0]

        t = torch.randint(
            0, self.timesteps,
            (batch_size,),
            device=x0.device,
        )

        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)

        predicted_noise = model(xt, t)

        return F.mse_loss(predicted_noise, noise, reduction="mean",)

@torch.no_grad()
def update_ema(ema_model, model, decay=0.999):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.lerp_(param, 1 - decay)


def save_checkpoint(path, model, ema_model, optimizer, scaler, epoch):
    torch.save({
        "model": model.state_dict(),
        "ema": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "numpy_rng": np.random.get_state(),
        "python_rng": random.getstate(),
    }, path)


def train(model, diffusion,loader, epochs=100, lr=1e-4, accumulation_steps=4, input_dir='', output_dir='', resume=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    model = model.to(device)

    ema_model = copy.deepcopy(model).eval()
    for param in ema_model.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    start_epoch = 1

    if resume:
        checkpoint = torch.load(input_dir, map_location="cpu", weights_only=False)
    
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        
        scaler.load_state_dict(checkpoint["scaler"])
    
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
    
        start_epoch = checkpoint["epoch"] + 1

    loss_path = output_dir / "loss.csv"

    if not loss_path.exists():
        with open(loss_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "mean_mse"])

    if lr == 0:
        if start_epoch < 100:
            for group in optimizer.param_groups:
                group["lr"] = 5e-5

        if 100 <= start_epoch < 200:
            for group in optimizer.param_groups:
                group["lr"] = 5e-5

        if 200 <= start_epoch:
            for group in optimizer.param_groups:
                group["lr"] = 2.5e-5

    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_samples = 0

        num_batches = len(loader)
        batch_size = loader.batch_size

        for batch_idx, x0 in enumerate(loader):
            x0 = x0.to(device, non_blocking=True)

            group_start = (
                batch_idx // accumulation_steps
            ) * accumulation_steps

            group_end = min(
                group_start + accumulation_steps,
                num_batches,
            )

            group_samples = min(
                group_end * batch_size,
                len(loader.dataset),
            ) - group_start * batch_size

            with torch.autocast("cuda", dtype=amp_dtype):
                loss = diffusion.training_loss(model, x0)

            total_loss += loss.detach().item() * x0.size(0)
            total_samples += x0.size(0)

            scaled_loss = loss * (x0.size(0) / group_samples)
            scaler.scale(scaled_loss).backward()

            if (batch_idx + 1) % accumulation_steps == 0 or (
                batch_idx + 1 == num_batches
            ):
                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()

                if scaler.get_scale() >= old_scale:
                    update_ema(ema_model, model)

                optimizer.zero_grad(set_to_none=True)

        mean_mse = total_loss / total_samples

        print(f"Epoch {epoch:03d}/{start_epoch + epochs - 1} | Mean MSE: {mean_mse:.6f}")

        with open(loss_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, mean_mse])

        save_checkpoint(
            output_dir / "last.pt",
            model, ema_model, optimizer, scaler, epoch,
        )

        if epoch % 25 == 0:
            save_checkpoint(
                output_dir / f"checkpoint_{epoch:03d}.pt",
                model, ema_model, optimizer, scaler, epoch,
            )

    return model, ema_model

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

model = DiT(depth=7)
print("Parameters:", sum(p.numel() for p in model.parameters()))

diffusion = GaussianDiffusion(timesteps=1000, device="cuda")
model, ema_model = train(
    model=model,
    diffusion=diffusion,
    loader=loader,
    epochs=300,
    lr=0,
    accumulation_steps=4,
    input_dir='/kaggle/input/models/guyder0/dit20m-200-25/pytorch/default/1/checkpoint_200.pt',
    output_dir="/kaggle/working/dit20m",
    resume=False,
)