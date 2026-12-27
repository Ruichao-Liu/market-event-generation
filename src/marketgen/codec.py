"""Convert seven next-event fields to and from training-calibrated coordinates."""

import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .market import MODES, actions, fields


def targets(ev, pre, post, adv):
    """Gap in seconds, price changes (%), depth/ADV, location and size/ADV.

    Trade location is measured in units of the preceding bid-ask spread.
    Inactive columns are masked later according to the event category.
    """
    return np.column_stack(
        (
            ev[:, 1] / 1e9,
            100.0 * (post[:, 1] - pre[:, 1]) / pre[:, 1],
            100.0 * (post[:, 2] - pre[:, 2]) / pre[:, 2],
            post[:, 3:5] / adv,
            ev[:, 6] / (pre[:, 2] - pre[:, 1]),
            ev[:, 7] / adv,
        )
    )


class FourCodec:
    """Fit marginal statistics once on the training-only calibration sample."""

    def __init__(self, sample, mode):
        if mode not in MODES:
            raise ValueError(f"Unknown model variant {mode!r}")
        self.mode = mode
        self.adv = float(sample["adv"])
        if not np.isfinite(self.adv) or self.adv <= 0:
            raise ValueError("Training average daily volume must be positive")
        y = targets(sample["ev"], sample["pre"], sample["bk"], self.adv)
        if mode == "split20":
            y[:, 1:3] = np.abs(y[:, 1:3])
        _, use = fields(actions(sample["ev"], mode), mode)
        self.margins = [np.sort(v[u]) for v, u in zip(y.T, use.T)]
        if any(len(v) == 0 for v in self.margins):
            raise ValueError("Calibration sample lacks observations for an active field")
        self.mean = np.array([v.mean() for v in self.margins])
        self.scale = np.array([v.std() for v in self.margins])
        if not np.all(np.isfinite(self.scale) & (self.scale > 0)):
            raise ValueError("Invalid margins")

    def labels(self, s):
        """Pack class, seven coordinates, masks and rank interval widths.

        For atom smoothing each coordinate is a left CDF endpoint. The
        network resamples a rank in the interval on every use of this row.
        """
        k = actions(s["ev"], self.mode)
        _, mask = fields(k, self.mode)
        y = targets(s["ev"], s["pre"], s["bk"], self.adv)
        if self.mode == "split20":
            y[:, 1:3] = np.abs(y[:, 1:3])
        if self.mode == "atom":
            a = np.stack(
                [np.searchsorted(m, x, "left") / len(m) for m, x in zip(self.margins, y.T)], 1
            )
            b = np.stack(
                [np.searchsorted(m, x, "right") / len(m) for m, x in zip(self.margins, y.T)], 1
            )
            z, width = a, b - a
        else:
            z = (y - self.mean) / self.scale
            width = np.zeros_like(y)
        return np.column_stack(
            (k, np.where(mask, z, 0.0), mask, np.where(mask, width, 0.0))
        ).astype("float32")

    def decode(self, k, z, before, tick):
        """Reconstruct integer events and flag numeric failures before validation."""
        tr, mask = fields(k, self.mode)
        finite = np.isfinite(z).all(1)
        z = np.where(finite[:, None], z, 0.0)
        if self.mode == "atom":
            u = ndtr(z.astype(np.float64))
            vals = np.stack(
                [
                    m[np.minimum((q * len(m)).astype("int64"), len(m) - 1)]
                    for m, q in zip(self.margins, u.T)
                ],
                1,
            )
        else:
            vals = z * self.scale + self.mean
        vals = np.where(mask, vals, 0.0)
        with np.errstate(all="ignore"):
            # Quote moves and price offsets are rounded to whole ticks. Match native ms.
            ms = np.rint(vals[:, 0] * 1000)
            move = np.rint(vals[:, 1:3] * before[:, 1:3] / (100 * tick))
            if self.mode == "split20":
                pair = k // 2 - 1
                sign = np.column_stack((pair // 3 - 1, pair % 3 - 1))
                move[~tr] = sign[~tr] * np.maximum(1, np.abs(move[~tr]))
                ms = np.where(k % 2 == 1, np.maximum(1, ms), 0.0)
            sizes = np.rint(vals[:, 3:5] * self.adv)
            depth = np.where(tr[:, None], 0, sizes - before[:, 3:5])
            offset = np.rint(vals[:, 5] * (before[:, 2] - before[:, 1]) / tick) * tick
            qty = np.rint(vals[:, 6] * self.adv)
            result = np.column_stack((tr, ms * 1_000_000, move, depth, offset, qty))
        finite &= np.isfinite(result).all(1) & (np.abs(result) < 2**50).all(1)
        e = np.where(finite[:, None], result, 0).astype(np.int64)
        e[:, 0] = tr
        return e, finite


def load_codec(root):
    """Rebuild the fitted transform from a model directory."""
    root = Path(root)
    mode = json.loads((root / "manifest.json").read_text())["mode"]
    with np.load(root / "codec_sample.npz", allow_pickle=False) as z:
        return FourCodec(dict(z), mode)
