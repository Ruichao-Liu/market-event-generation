"""Train one market event generator on date-partitioned daily NPZ files.

The marginal transform uses an equal-sized sample from every training day.
Each minibatch samples contiguous windows from one day, never crossing a gap.
Validation and test data are excluded from calibration.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import torch

from .codec import FourCodec
from .market import MODES, config, features
from .network import EventModel


def date_split(root):
    """Partition distinct calendar dates before indexing any within-day windows."""
    paths = sorted(Path(root).glob("*.npz"))
    dates = {path: date.fromisoformat(path.stem.rsplit("_", 1)[-1]) for path in paths}
    days = sorted(set(dates.values()))
    n = len(days)
    if n < 3:
        raise ValueError("At least three distinct trading dates are required")
    a = min(n - 2, max(1, int(0.70 * n)))
    b = max(a + 1, min(int(0.85 * n), n - 1))
    groups = [[], [], []]
    for path in sorted(paths, key=dates.get):
        day = dates[path]
        groups[int(day >= days[a]) + int(day >= days[b])].append(path)
    return groups


def read_day(path):
    """Check shard identity and return events, books, tick and segment bounds."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        if path.stem != f"{archive['symbol']}_{archive['day']}":
            raise ValueError(f"Symbol or date mismatch in {path}")
        tick = int(archive["tick"])
        events, books, segments = archive["events"], archive["books"], archive["segments"]
    n = len(segments)
    if tick <= 0 or events.shape != (n, 8) or books.shape != (n, 5) or segments.ndim != 1:
        raise ValueError(f"Invalid shard shape or tick in {path}")
    breaks = np.flatnonzero(segments[:-1] != segments[1:]) + 1
    return events, books, tick, np.r_[0, breaks, n]


def rows(day, index):
    """Reconstruct each previous state using only the current post-book and its changes."""
    events, books, tick, _ = day
    ev = events[index].astype(np.int64, copy=False)
    post = books[index].astype(np.int64, copy=False)
    pre = post - ev[:, 1:6] * np.array([1, tick, tick, 1, 1])
    if (
        (ev[:, 1] < 0).any()
        or (pre[:, 1] >= pre[:, 2]).any()
        or (post[:, 1] >= post[:, 2]).any()
        or (pre[:, 1:] <= 0).any()
        or (post[:, 1:] <= 0).any()
    ):
        raise ValueError("Invalid time, price or depth in sampled events")
    return dict(ev=ev, pre=pre, bk=post)


def legal_counts(boundaries, length):
    return np.maximum(np.diff(boundaries) - length, 0)


def starts(boundaries, length, count, rng):
    """Uniform sampling over starts that fit L input rows plus one target."""
    counts = legal_counts(boundaries, length)
    ends = np.cumsum(counts)
    if not len(ends) or not ends[-1]:
        raise ValueError("No segment can fit the requested window and target")
    rank = rng.integers(ends[-1], size=count)
    segment = np.searchsorted(ends, rank, side="right")
    return boundaries[segment] + rank - (ends[segment] - counts[segment])


class YearBatches:
    """Hold one active training day, plus the finite transform sample in RAM.

    Shuffle eligible training files without replacement per cycle by default.
    Validation always weights each file by its number of legal windows.
    Reuse the file for a few updates to amortize NPZ decompression. This keeps
    within-day windows uniform, with correlated day choices across updates.
    """

    def __init__(self, root, cfg, mode="flow", per_day=1024, reuse=8, device="cpu"):
        self.paths = date_split(root)
        self.length = cfg["train_length"]
        self.batch = cfg["batch"]
        self.device = device
        if min(self.length, self.batch, per_day, reuse) < 1:
            raise ValueError("Lengths, batch size, sample size and file reuse must be positive")
        self.reuse = reuse
        self.remaining = 0
        self.balanced = cfg.get("balance_days", True)
        self.schedule = []
        self.visited = []
        self.day = None
        rng = np.random.default_rng(cfg["seed"])
        weights = []
        samples = []
        training_volume = 0
        for path in self.paths[0]:
            day = read_day(path)
            training_volume += int(day[0][:, 7].sum())
            bounds = day[3]
            weights.append(int(legal_counts(bounds, self.length).sum()))
            n = len(day[0])
            if n:
                index = rng.choice(n, size=min(per_day, n), replace=False)
                samples.append(rows(day, index))
            del day
        # Only the inexpensive segment index is needed for validation weights.
        val_weights = []
        for path in self.paths[1]:
            with np.load(path, allow_pickle=False) as archive:
                seg = archive["segments"]
            breaks = np.flatnonzero(seg[:-1] != seg[1:]) + 1
            val_weights.append(int(legal_counts(np.r_[0, breaks, len(seg)], self.length).sum()))
            del seg
        if not sum(weights) or not sum(val_weights):
            raise ValueError(
                "Both training and validation need an uninterrupted block longer than train_length"
            )
        self.counts = [sum(weights), sum(val_weights)]
        self.prob = [np.asarray(w, dtype=float) / sum(w) for w in (weights, val_weights)]
        self.sample = {key: np.concatenate([s[key] for s in samples]) for key in samples[0]}
        self.sample["adv"] = np.float64(training_volume / len(self.paths[0]))
        self.codec = FourCodec(self.sample, mode)

    def get(self, split, rng):
        """Pair inputs at positions i with labels at i + 1 in the same segment."""
        if split not in (0, 1):
            raise ValueError("Use 0 for training or 1 for validation")
        if split == 0 and self.remaining:
            day = self.day
            self.remaining -= 1
        else:
            if split == 0:
                self.day = None
            if split == 0 and self.balanced:
                if not self.schedule:
                    self.schedule = rng.permutation(np.flatnonzero(self.prob[0])).tolist()
                file_id = self.schedule.pop()
            else:
                file_id = rng.choice(len(self.paths[split]), p=self.prob[split])
            if split == 0:
                self.visited.append(self.paths[0][file_id].name)
            day = read_day(self.paths[split][file_id])
            if split == 0:
                self.day = day
                self.remaining = self.reuse - 1
        first = starts(day[3], self.length, self.batch, rng)
        index = first[:, None] + np.arange(self.length + 1)
        data = rows(day, index.ravel())
        x = features(data["ev"], data["pre"], data["bk"], day[2])
        labels = self.codec.labels(data)
        x = x.reshape(self.batch, self.length + 1, -1)[:, :-1]
        labels = labels.reshape(self.batch, self.length + 1, -1)[:, 1:]
        return torch.as_tensor(x, device=self.device), torch.as_tensor(labels, device=self.device)


def fit(cfg, mode, device, per_day, reuse, output=None):
    """Train a single variant and save the best fixed-window validation fit."""
    if cfg["updates"] < 1:
        raise ValueError("At least one update is required")
    if output is not None and Path(output).exists():
        raise FileExistsError("Choose a fresh run directory")
    loader = YearBatches(cfg["data"], cfg, mode, per_day, reuse, device)
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = EventModel(cfg, mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, cfg["updates"], eta_min=0.12 * cfg["lr"]
    )
    manifest = dict(
        config=cfg,
        mode=mode,
        files=[[p.name for p in paths] for paths in loader.paths],
        eligible_windows=loader.counts,
        codec_rows=len(loader.sample["ev"]),
        codec_sample_per_training_file=per_day,
        updates_per_shard=reuse,
    )
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True)
        np.savez_compressed(output / "codec_sample.npz", **loader.sample)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps(
            dict(
                files=[len(g) for g in loader.paths],
                windows=loader.counts,
                codec_rows=manifest["codec_rows"],
            )
        ),
        flush=True,
    )
    best = np.inf
    logs = []
    # Reuse the same held-out windows at every evaluation without caching entire validation days.
    val_rng = np.random.default_rng(555)
    validation = [loader.get(1, val_rng) for _ in range(1 if cfg["updates"] == 1 else 8)]
    for update in range(1, cfg["updates"] + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        x, labels = loader.get(0, rng)
        loss = model.loss(x, labels)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if update in (1, cfg["updates"]) or update % max(1, cfg["updates"] // 16) == 0:
            model.eval()
            gpu = [torch.cuda.current_device()] if torch.device(device).type == "cuda" else []
            with torch.no_grad(), torch.random.fork_rng(devices=gpu):
                torch.manual_seed(555)
                val = float(torch.stack([model.loss(*batch) for batch in validation]).mean())
            entry = dict(
                update=update,
                train=float(loss.detach()),
                val=val,
                grad_norm=float(norm),
                inputs=list(x.shape),
                labels=list(labels.shape),
            )
            print(json.dumps(entry, allow_nan=False), flush=True)
            logs.append(entry)
            if output is not None:
                if val < best:
                    best = val
                    torch.save(
                        dict(weights=model.state_dict(), mode=mode, step=update, config=cfg),
                        output / "pending.pt",
                    )
                    (output / "pending.pt").replace(output / "best.pt")
                (output / "loss.json").write_text(json.dumps(logs, indent=2))
    if output is not None:
        manifest["training_shard_order"] = loader.visited
        manifest["unique_training_shards"] = len(set(loader.visited))
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return logs


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", default="configs/four.json")
    p.add_argument("--data", help="Directory of prepared daily archives")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--updates", type=int, help="Override the configured optimizer step count")
    p.add_argument(
        "--balance-days",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Visit each eligible training day once per shuffled cycle",
    )
    p.add_argument("--per-day", type=int, default=1024, help="Calibration rows per training day")
    p.add_argument("--reuse", type=int, default=8, help="Consecutive batches per loaded shard")
    p.add_argument("--output", type=Path, help="Fresh directory for this variant")
    p.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    args = p.parse_args()
    cfg = config(args.config)
    output = args.output if args.output is not None else Path(cfg["output"]) / args.mode
    cfg.update(
        data=args.data or cfg["data"],
        balance_days=args.balance_days,
        output=str(output),
        updates=cfg["updates"] if args.updates is None else args.updates,
        models=[args.mode],
    )
    fit(cfg, args.mode, args.device, args.per_day, args.reuse, output)


if __name__ == "__main__":
    main()
