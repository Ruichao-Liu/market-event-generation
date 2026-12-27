"""Two causal transformer layers with relative attention and an AdaLN event generator."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .market import MODES


class AttentionBlock(nn.Module):
    """Multi-head causal attention with per-head distance bias and a fixed span."""

    def __init__(self, width, span, slopes):
        super().__init__()
        self.heads = len(slopes)
        self.span = span
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.register_buffer("slope", torch.tensor(slopes).view(1, -1, 1, 1))

    def project(self, x):
        b, n, d = x.shape
        return (
            self.qkv(self.pre(x))
            .view(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )

    def attend(self, x, q, k, v):
        length = k.shape[2]
        nq = q.shape[2]
        offsets = torch.arange(length, device=q.device)
        distance = offsets[-nq:, None] - offsets[None, :]
        bias = (-self.slope * distance).masked_fill(
            (distance < 0) | (distance >= self.span), float("-inf")
        )
        weights = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        h = x + self.out(weights.transpose(1, 2).reshape(x.shape))
        return h + self.ff(h)

    def forward(self, x, chunk=None):
        q, k, v = self.project(x)
        if not chunk:
            return self.attend(x, q, k, v)
        chunks = []
        for i in range(0, x.shape[1], chunk):
            start = max(0, i + 1 - self.span)
            j = i + chunk
            chunks.append(self.attend(x[:, i:j], q[:, :, i:j], k[:, :, start:j], v[:, :, start:j]))
        return torch.cat(chunks, 1)

    def step(self, x, cache):
        q, k, v = self.project(x)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)[:, :, -self.span :]
            v = torch.cat((cache[1], v), dim=2)[:, :, -self.span :]
        return self.attend(x, q, k, v), (k, v)


class Denoiser(nn.Module):
    """Condition the numerical prediction on history, event class and time."""

    def __init__(self, width, nclasses):
        super().__init__()
        self.kind = nn.Embedding(nclasses, width)
        self.inp = nn.Linear(7, width)
        self.condition = nn.Sequential(
            nn.Linear(width + 17, width), nn.SiLU(), nn.Linear(width, 2 * width)
        )
        self.net = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, 7),
        )
        self.register_buffer("freq", torch.logspace(0, 2, 8) * math.pi)

    def forward(self, x, t, h, k):
        omega = t * self.freq
        state = torch.cat((h + self.kind(k), t, omega.sin(), omega.cos()), dim=-1)
        scale, bias = self.condition(state).chunk(2, -1)
        return self.net(F.layer_norm(self.inp(x), (h.shape[-1],)) * (1 + scale) + bias)


class EventModel(nn.Module):
    """Encode histories and learn a categorical head and a conditional generator."""

    def __init__(self, cfg, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown model variant {mode!r}")
        d = cfg["width"]
        self.mode = mode
        self.context = cfg["context"]
        self.input = nn.Linear(14, d)
        self.local = AttentionBlock(d, cfg["local"], [1.0, 0.32, 0.10, 0.025])
        self.long = AttentionBlock(
            d, cfg["context"] - cfg["local"] + 1, [0.5, 0.075, 0.008, 0.0003]
        )
        self.norm = nn.LayerNorm(d)
        nclasses = 20 if mode == "split20" else 2
        self.kind = nn.Linear(d, nclasses)
        self.head = Denoiser(d, nclasses)
        curve = torch.cos(
            ((torch.arange(1001, dtype=torch.float64) / 1000 + 0.008) / 1.008) * math.pi / 2
        ).square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        self.register_buffer("abar", torch.cat((torch.ones(1), torch.cumprod(1 - beta, 0))).float())

    def encode(self, x, blocked=False):
        # The two sliding spans combine to exactly 'context' past tokens at steady state.
        local = self.local(self.input(x), chunk=256 if blocked else None)
        return self.norm(self.long(local, chunk=128 if blocked else None))

    def prefill(self, x):
        # Only the final long-range query is needed. Keep both layers' key/value history.
        z = self.input(x)
        local = self.local(z, chunk=256)
        _, lk, lv = self.local.project(z[:, -self.local.span :])
        local = local[:, -self.long.span :]
        q, k, v = self.long.project(local)
        h = self.long.attend(local[:, -1:], q[:, :, -1:], k, v)
        return self.norm(h[:, 0]), ((lk, lv), (k, v))

    def step(self, x, cache):
        local, short = self.local.step(self.input(x[:, None]), cache[0])
        h, long = self.long.step(local, cache[1])
        return self.norm(h[:, 0]), (short, long)

    def loss(self, x, labels):
        # At every position x_i predicts event i+1. No future book enters the context.
        h = self.encode(x).flatten(0, 1)
        labels = labels.flatten(0, 1)
        k = labels[:, 0].long()
        target, mask, interval = labels[:, 1:8], labels[:, 8:15], labels[:, 15:]
        if self.mode == "atom":
            u = target + interval * torch.rand_like(target)
            target = torch.special.ndtri(u.clamp(1e-6, 1 - 1e-6))
        y = target * mask
        eps = torch.randn_like(y) * mask
        if self.mode == "ddpm":
            index = torch.randint(1, 1001, (len(h), 1), device=x.device)
            alpha = self.abar[index]
            z = alpha.sqrt() * y + (1 - alpha).sqrt() * eps
            pred = self.head(z, index / 1000.0, h, k)
            truth = eps
        else:
            t = torch.rand((len(h), 1), device=x.device)
            pred = self.head((1 - t) * eps + t * y, t, h, k)
            truth = y - eps
        mse = ((pred - truth).square() * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.cross_entropy(self.kind(h), k) + mse.mean()

    def sample(self, h, k, mask, steps, eta=0.0, noise=None, trace=None):
        """Run DDIM with an epsilon predictor. Flow variants use solver.draw."""
        if self.mode != "ddpm":
            raise ValueError("Use marketgen.solver.draw for flow matching")
        if not 1 <= steps <= 1000:
            raise ValueError("DDIM requires between 1 and 1,000 steps")
        z = (torch.randn_like(mask) if noise is None else noise.clone()) * mask
        if trace is not None:
            trace.append(z.detach().cpu().numpy())
        grid = torch.linspace(1000, 0, steps + 1).round().long().tolist()
        for current, previous in zip(grid, grid[1:]):
            a, b = self.abar[current], self.abar[previous]
            eps = self.head(z, z.new_full((len(z), 1), current / 1000.0), h, k)
            clean = (z - (1 - a).sqrt() * eps) / a.sqrt()
            sigma = eta * ((1 - b) / (1 - a) * (1 - a / b)).clamp_min(0).sqrt()
            z = b.sqrt() * clean + (1 - b - sigma.square()).clamp_min(0).sqrt() * eps
            if eta and previous:
                z = z + sigma * torch.randn_like(z)
            z = z * mask
            if trace is not None:
                trace.append(z.detach().cpu().numpy())
        return z
