"""DDIM epsilon and 50-interval Heun sampling for a linear rectified path."""

import math

import torch

SIGMA_MAX = 80.0
SIGMA_MIN = 0.002
CLIP = 6.0


def schedule(steps=50):
    """Return a geometric grid from initial noise to the finite endpoint."""
    if steps <= 0:
        raise ValueError("Expected a positive integration budget")
    return [
        SIGMA_MAX * math.exp(math.log(SIGMA_MIN / SIGMA_MAX) * j / steps) for j in range(steps + 1)
    ]


@torch.no_grad()
def draw(model, h, k, mask, *, steps=None, noise=None, trace=None, raw_trace=None, eta=0.0):
    """Draw one event vector per context under the selected sampler.

    For Heun, raw_trace and trace observe the same solver path before and
    after clipping the clean prediction. For DDIM, trace records the latent
    at initialization and after every integration step.
    """
    if model.mode == "ddpm":
        return model.sample(
            h, k, mask, 100 if steps is None else steps, eta=eta, noise=noise, trace=trace
        )
    steps = 50 if steps is None else steps
    grid = schedule(steps)
    y = (torch.randn_like(mask) if noise is None else noise) * mask * grid[0]

    def predict(value, sigma):
        # y = clean + sigma * noise. x_t = t*y and t=1/(1+sigma).
        # Training velocity is clean - noise; clean estimate = x_t + (1-t)*v.
        t = 1.0 / (1.0 + sigma)
        x = t * value
        v = model.head(x, h.new_full((len(h), 1), t), h, k)
        clean = (x + (1 - t) * v) * mask
        if raw_trace is not None:
            raw_trace.append(clean.detach().cpu().numpy())
        clean = clean.clamp(-CLIP, CLIP)
        if trace is not None:
            trace.append(clean.detach().cpu().numpy())
        return (value - clean) / sigma

    for s, n in zip(grid, grid[1:]):
        a = predict(y, s)
        b = predict(y + (n - s) * a, n)
        y = y + (n - s) * (0.5 * (a + b))
    # Last Heun-corrected state at sigma_min, with the disclosed six-sigma cap.
    return y.clamp(-CLIP, CLIP) * mask
