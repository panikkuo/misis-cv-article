import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from safetensors.torch import save_file
from torchvision.utils import save_image
from tqdm.auto import tqdm

MODEL_SIZE = 20
DATASET_SIZE_PERCENT = 25
NUM_IMAGES = 4096
NUM_STEPS = 50
BATCH_SIZE = 64
VAE_BATCH_SIZE = 16
SEED = 42
DEVICE = "cuda"

MODEL_PATH = Path(f"/kaggle/input/datasets/panikapavlov/models/model{MODEL_SIZE}M_dataset{DATASET_SIZE_PERCENT}.pt")
OUTPUT_DIR = Path(f"/kaggle/working/generated/model{MODEL_SIZE}M_dataset{DATASET_SIZE_PERCENT}")
VAE_PATH = "stabilityai/sd-vae-ft-mse"
LATENT_SCALE = 0.18215
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
torch.manual_seed(SEED)

class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, D))


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(approximate="tanh"), nn.Linear(hidden_dim, dim))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(c).chunk(6, dim=-1)

        def modulate(x, shift, scale):
            return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1))
        x = x + gate2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x


class TimestepEmbedder(nn.Module):
    def __init__(self, dim=384, frequency_dim=256):
        super().__init__()
        self.frequency_dim = frequency_dim
        self.mlp = nn.Sequential(nn.Linear(frequency_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.frequency_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None, :]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


def positional_embedding(grid_size, dim):
    y, x = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")

    def encode(pos):
        half = dim // 4
        freqs = torch.exp(-math.log(10000) * torch.arange(half).float() / half)
        args = pos.reshape(-1, 1).float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    return torch.cat([encode(y), encode(x)], dim=1).unsqueeze(0)


class FinalLayer(nn.Module):
    def __init__(self, dim=384, patch_size=2, channels=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, patch_size * patch_size * channels)

    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=-1)
        x = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.linear(x)


class DiT(nn.Module):
    def __init__(self, latent_size=32, patch_size=2, channels=4, dim=384, depth=11, heads=6):
        super().__init__()
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.channels = channels
        self.patch_embed = nn.Conv2d(channels, dim, kernel_size=patch_size, stride=patch_size)
        self.t_embed = TimestepEmbedder(dim)
        self.register_buffer("pos_embed", positional_embedding(latent_size // patch_size, dim), persistent=False)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.final_layer = FinalLayer(dim, patch_size, channels)

    def forward(self, x, t):
        b = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.t_embed(t)
        for block in self.blocks:
            x = block(x, c)
        x = self.final_layer(x, c)
        h = w = self.latent_size // self.patch_size
        p = self.patch_size
        x = x.reshape(b, h, w, p, p, self.channels).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(b, self.channels, h * p, w * p)

class GaussianDiffusion:
    def __init__(self, timesteps=1000, s=0.008, device="cuda"):
        self.timesteps = timesteps
        self.device = device
        steps = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
        alpha_bar = torch.cos(((steps / timesteps + s) / (1 + s)) * math.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999).float()
        alpha_bar = torch.cumprod(1.0 - betas, dim=0)
        self.sqrt_alpha_bar = alpha_bar.sqrt().to(device)
        self.sqrt_one_minus_alpha_bar = (1 - alpha_bar).sqrt().to(device)

    @torch.inference_mode()
    def sample(self, model, batch_size, num_steps):
        timesteps = torch.linspace(self.timesteps - 2, 0, num_steps).long().tolist()
        x = torch.randn(batch_size, model.channels, model.latent_size, model.latent_size, device=self.device)
        for i, t in enumerate(timesteps):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            noise = model(x, t_batch).float()
            x0 = (x - self.sqrt_one_minus_alpha_bar[t] * noise) / self.sqrt_alpha_bar[t]
            if i == len(timesteps) - 1:
                x = x0
            else:
                t_prev = timesteps[i + 1]
                x = self.sqrt_alpha_bar[t_prev] * x0 + self.sqrt_one_minus_alpha_bar[t_prev] * noise
        return x

checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
state_dict = checkpoint["ema"]
depth = len({key.split(".")[1] for key in state_dict if key.startswith("blocks.")})
model = DiT(depth=depth)
model.load_state_dict(state_dict)
model = model.to(DEVICE).eval()
del checkpoint, state_dict

diffusion = GaussianDiffusion(timesteps=1000, device=DEVICE)
print("Depth:", depth)
print("Parameters:", sum(p.numel() for p in model.parameters()))

@torch.inference_mode()
def sample_ddpm(self, model, batch_size, num_steps=999):
    device = self.device

    alpha_bar = self.sqrt_alpha_bar.square()
    alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])

    alphas = alpha_bar / alpha_bar_prev
    betas = 1 - alphas

    x = torch.randn(batch_size, model.channels, model.latent_size, model.latent_size, device=device)

    for t in range(self.timesteps - 2, -1, -1):
        t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)

        eps = model(x, t_batch).float()

        mean = (x - betas[t] / self.sqrt_one_minus_alpha_bar[t] * eps) / alphas[t].sqrt()

        if t > 0:
            variance = betas[t] * (1 - alpha_bar_prev[t]) / (1 - alpha_bar[t])
            x = mean + variance.sqrt() * torch.randn_like(x)
        else:
            x = mean

    return x


GaussianDiffusion.sample = sample_ddpm

@torch.inference_mode()
def generate_latents(model, diffusion, num_images, batch_size, num_steps):
    latents = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in tqdm(range(0, num_images, batch_size)):
        batch = diffusion.sample(model, min(batch_size, num_images - i), num_steps)
        latents.append(batch.cpu())
    latents = torch.cat(latents)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"Generation time: {elapsed:.2f} s")
    print(f"Latents per second: {len(latents) / elapsed:.2f}")
    return latents


latents = generate_latents(model, diffusion, NUM_IMAGES, BATCH_SIZE, NUM_STEPS)
save_file({"latents": latents}, str(OUTPUT_DIR / "latents.safetensors"))
del model
torch.cuda.empty_cache()

vae = AutoencoderKL.from_pretrained(VAE_PATH).to(DEVICE).eval()

@torch.inference_mode()
def decode_latents(latents, vae, batch_size, output_dir):
    image_dir = output_dir / "images"
    image_dir.mkdir(exist_ok=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in tqdm(range(0, len(latents), batch_size)):
        batch = latents[i:i + batch_size].to(DEVICE) / LATENT_SCALE
        images = vae.decode(batch).sample
        images = (images / 2 + 0.5).clamp(0, 1).cpu()
        for j, image in enumerate(images):
            save_image(image, image_dir / f"{i + j:06d}.png")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"Decoding and saving time: {elapsed:.2f} s")
    print(f"Images per second: {len(latents) / elapsed:.2f}")


decode_latents(latents, vae, VAE_BATCH_SIZE, OUTPUT_DIR)

