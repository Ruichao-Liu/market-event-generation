"""Autoregressive simulation with a sliding key/value cache and explicit rejection records."""

from collections import Counter

import numpy as np
import torch

from .inference import END_OF_DAY, counter
from .market import features


class History:
    """The first block is small. The second uses preallocated sliding windows for K and V."""

    def __init__(self, model, real, npaths, horizon):
        self.model = model
        h, (short, long) = model.prefill(real)
        self.h = h.repeat_interleave(npaths, 0)
        self.short = tuple(x.repeat_interleave(npaths, 0) for x in short)
        self.long = []
        self.t = 0
        for x in long:
            b, n, span, d = x.shape
            buf = x.new_empty(b * npaths, n, span + horizon, d)
            buf[:, :, :span].view(b, npaths, n, span, d).copy_(x[:, None])
            self.long.append(buf)

    def update(self, event):
        model = self.model
        z, self.short = model.local.step(model.input(event[:, None]), self.short)
        q, k, v = model.long.project(z)
        self.t += 1
        stop = self.t + model.long.span
        for buf, x in zip(self.long, (k, v)):
            buf[:, :, stop - 1 : stop].copy_(x)
        hidden = model.long.attend(
            z, q, self.long[0][:, :, self.t : stop], self.long[1][:, :, self.t : stop]
        )
        self.h = model.norm(hidden[:, 0])


@torch.no_grad()
def simulate(model, codec, s, ids, cfg, device, proposal):
    """Continue each origin independently, recording first draws and accepted events.

    A first-draw failure ends the strict path even if a later draw succeeds.
    A proposal rejected for reaching midnight ends its path immediately.
    Inactive rows are padded and never considered as new proposals.
    """
    if min(cfg["retries"], cfg["rollout_length"], cfg["rollout_paths"]) < 1:
        raise ValueError("Draw budget, horizon and paths per origin must be positive")
    if len(ids) == 0 or np.any(ids < cfg["context"]):
        raise ValueError("Every origin must have enough preceding events")
    npaths, H = cfg["rollout_paths"], cfg["rollout_length"]
    b = len(ids) * npaths
    rng = ids[:, None] + np.arange(-cfg["context"], 0)
    cache = History(model, torch.as_tensor(s["x"][rng], device=device), npaths, H)
    bk = np.repeat(s["pre"][ids], npaths, axis=0)
    alive = np.ones(b, bool)
    output = np.zeros((b, H, 5), np.int64)
    events = np.zeros((b, H, 8), np.int64)
    valid = np.zeros((b, H), bool)
    first = np.full((b, H), -1, np.int8)
    attempts = np.zeros((b, H), np.int16)
    all_codes = Counter()
    for j in range(H):
        pending = np.flatnonzero(alive)
        if not len(pending):
            break
        for attempt in range(cfg["retries"]):
            ev, new, codes, _, _ = proposal(
                model,
                codec,
                cache.h[pending],
                bk[pending],
                s["tick"],
                s["close"],
                cfg["solver_steps"],
            )
            attempts[pending, j] += 1
            all_codes.update(counter(codes))
            if attempt == 0:
                first[pending, j] = codes
            kept = pending[codes == 0]
            output[kept, j] = new[codes == 0]
            events[kept, j] = ev[codes == 0]
            valid[kept, j] = True
            # Hitting the true session boundary is terminal, never a retry.
            pending = pending[(codes != 0) & (codes != END_OF_DAY)]
            if not len(pending):
                break
        alive = valid[:, j]
        x = np.zeros((b, 14), np.float32)
        if alive.any():
            x[alive] = features(events[alive, j], bk[alive], output[alive, j], s["tick"])
            bk[alive] = output[alive, j]
            if j + 1 < H:
                cache.update(torch.as_tensor(x, device=device))
    return (
        dict(
            books=output,
            events=events,
            valid=valid,
            first=first,
            attempts=attempts,
            pos=np.repeat(ids, npaths),
            path=np.tile(np.arange(npaths), len(ids)),
        ),
        all_codes,
    )
