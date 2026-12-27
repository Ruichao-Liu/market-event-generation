"""Causal history features and discrete event types for trades and BBO updates.

Events are integer rows containing kind, time gap (ns), bid and ask moves
(ticks), bid and ask quantity changes, trade offset from the bid and trade
size. Book rows contain time (ns from UTC midnight), bid, ask and both sizes.
"""

import json
from pathlib import Path

import numpy as np
import torch

MODES = ("ddpm", "flow", "split20", "atom")


def config(path):
    """Read the shared run settings and seed PyTorch for a fresh fit."""
    cfg = json.loads(Path(path).read_text())
    if not 1 < cfg["local"] <= cfg["train_length"] <= cfg["context"]:
        raise ValueError("Expected 1 < local attention span <= training block <= context")
    if (
        min(
            cfg["retries"],
            cfg["updates"],
            cfg["solver_steps"],
            cfg["rollout_paths"],
            cfg["rollout_origins"],
        )
        < 1
    ):
        raise ValueError("Positive run lengths and sampling budgets required")
    if cfg["width"] % 4 or cfg["width"] < 4:
        raise ValueError("The encoder width must be a positive multiple of four")
    if cfg.get("split", "date") != "date" or cfg.get("target_set", "four") != "four":
        raise ValueError("Expected date splits and the four-model target set")
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    return cfg


def _history_changes(ev, before, after):
    """Compress large ranges in observed changes before encoding history."""
    dt, db, da = ev[:, 1:4].T
    ratio = np.log(after[:, 3:5] / before[:, 3:5])
    spread = before[:, 2] - before[:, 1]
    return np.column_stack(
        (
            np.log1p(dt / 1000.0),
            np.arcsinh(db),
            np.arcsinh(da),
            ratio,
            ev[:, 6] / spread,
            np.log(np.maximum(1, ev[:, 7])),
        )
    )


def features(ev, before, after, tick):
    """Encode each observed event and its post-event book in 14 coordinates."""
    y = _history_changes(ev, before, after)
    t, b, a, qb, qa = after.T
    phase = 2 * np.pi * t / 86_400e9
    return np.column_stack(
        (
            ev[:, 0],
            y[:, 0] / 6,
            y[:, 1:5] / 2,
            y[:, 5],
            y[:, 6] / 4,
            np.log((a - b) / tick) / 3,
            np.log(qb) / 5,
            np.log(qa) / 5,
            (qb - qa) / (qb + qa),
            np.sin(phase),
            np.cos(phase),
        )
    ).astype("float32")


def actions(ev, mode):
    """Encode the next event, optionally factoring out zero gaps and price signs.

    Binary labels follow the source format (quote=0, trade=1). In the
    20-class model the high bits give trade (0) or one of nine quote sign
    pairs (1..9). The low bit marks a positive time gap.
    """
    if mode != "split20":
        return ev[:, 0].copy()
    signs = np.sign(ev[:, 2:4]) + 1
    code = np.where(ev[:, 0] == 1, 0, 1 + signs[:, 0] * 3 + signs[:, 1])
    return 2 * code + (ev[:, 1] > 0)


def fields(k, mode):
    """Return trade flags and the active numeric targets for each category."""
    trade = (k // 2 == 0) if mode == "split20" else k == 1
    mask = np.ones((len(k), 7), dtype=bool)
    mask[trade, 1:5] = False
    mask[:, 5:] = trade[:, None]
    if mode == "split20":
        mask[:, 0] = k % 2 == 1
        pair = k // 2 - 1
        mask[:, 1] = ~trade & (pair // 3 != 1)
        mask[:, 2] = ~trade & (pair % 3 != 1)
    return trade, mask
