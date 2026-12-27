"""Evaluate a fitted generator on fixed validation and test histories."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .codec import fields, load_codec
from .fetch import SYMBOL, sha
from .inference import apply
from .market import MODES, features
from .network import EventModel
from .prepare import DAY, SCALE
from .rollout import simulate
from .solver import draw
from .training import date_split, read_day, rows

ROOT = Path("runs/four")
OUT = Path("reports/cm_four")
N = 256
CLOSE = DAY * 1_000_000


def load_model(root):
    """Load only checkpoints from a completed annual training run."""
    root = Path(root)
    r = json.loads((root / "manifest.json").read_text())
    cfg = r["config"]
    if r.get("unique_training_shards") != 256 or r["mode"] != root.name:
        raise ValueError("Training incomplete")
    if [len(a) for a in r["files"]] != [256, 55, 55]:
        raise ValueError("Split changed")
    if cfg["context"] != 10240 or cfg["target_set"] != "four":
        raise ValueError("The run must use the four-model targets and 10,240-event history")
    torch.set_num_threads(cfg["threads"])
    ck = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    if ck["mode"] != r["mode"] or ck["config"] != cfg:
        raise ValueError("Checkpoint and manifest disagree")
    model = EventModel(cfg, r["mode"])
    model.load_state_dict(ck["weights"])
    return model.eval(), load_codec(root), r, ck["step"]


@torch.no_grad()
def proposal(model, codec, h, before, tick, close, steps):
    """Draw the event kind, then use just the fields active for that kind."""
    prob = model.kind(h).softmax(-1)
    k = torch.multinomial(prob, 1).flatten()
    labels = k.cpu().numpy()
    _, use = fields(labels, model.mode)
    mask = torch.as_tensor(use, dtype=h.dtype, device=h.device)
    z = draw(model, h, k, mask, steps=steps).cpu().numpy()
    ev, ok = codec.decode(labels, z, before, tick)
    bk, code = apply(ev, ok, before, tick, close)
    return ev, bk, code, prob.cpu().numpy(), labels


def context(model, x, n, check=False):
    """Encode overlapping real histories, computing only the final n attention queries."""
    if n <= 0 or x.shape[:2] != (1, model.context + n - 1):
        raise ValueError("Expected one context of length model.context + n - 1")
    h = model.local(model.input(x), chunk=256)
    h = h[:, -(model.long.span + n - 1) :]
    q, k, v = model.long.project(h)
    hidden = model.norm(model.long.attend(h[:, -n:], q[:, :, -n:], k, v))[0]
    if check:
        for i in [0, n - 1]:
            ref = model.prefill(x[:, i : i + model.context])[0][0]
            torch.testing.assert_close(hidden[i], ref, rtol=2e-4, atol=2e-5)
    return hidden


def _paths(cfg, manifest):
    paths = date_split(cfg["data"])
    if [[p.name for p in dates] for dates in paths] != manifest["files"]:
        raise ValueError("Data split has changed since training")
    return paths


@torch.no_grad()
def single(root, model, codec, r, steps):
    """Score two fixed blocks per day without feeding predictions back into history."""
    cfg = r["config"]
    ctx = cfg["context"]
    paths = _paths(cfg, r)
    torch.manual_seed(cfg["seed"] + 100)
    for part in (1, 2):
        out = []
        for j, p in enumerate(paths[part]):
            day = read_day(p)
            bounds = day[-1]
            m = np.argmax(np.diff(bounds))
            start, stop = bounds[m : m + 2]
            space = stop - start - ctx - N
            if space < 2 * N:
                raise ValueError(f"Too few events for two distinct target blocks in {p.name}")
            for pct in (0.25, 0.75):
                ix = start + int(space * pct)
                d = rows(day, ix + np.arange(ctx + N))
                x = features(d["ev"], d["pre"], d["bk"], 1)
                h = context(model, torch.from_numpy(x[None, :-1]), N, check=j == 0)
                pre = d["pre"][-N:]
                fake, _, reason, prob, cls = proposal(model, codec, h, pre, 1, CLOSE, steps)
                out.append(
                    dict(
                        day=j,
                        start=int(ix + ctx),
                        real=d["ev"][-N:],
                        pre=pre,
                        fake=fake,
                        code=reason,
                        cls=cls,
                        prob=prob[:, :2].sum(1) if model.mode == "split20" else prob[:, 1],
                        history=x[-N - 32 :],
                    )
                )
            if (j + 1) % 11 == 0:
                print("single", part, j + 1, flush=True)
        np.savez_compressed(
            root / f"one_{part}.npz", **{k: np.stack([s[k] for s in out]) for k in out[0]}
        )


def get_windows(cfg, manifest):
    """Select one shared test origin inside the longest segment of each UTC day."""
    paths = _paths(cfg, manifest)
    counts = cfg["context"] + cfg["rollout_length"]
    all_days = []
    info = []
    for path in paths[2]:
        day = read_day(path)
        bounds = day[3]
        # Middle admissible origin in the longest segment. Independent of model output.
        j = np.argmax(np.diff(bounds))
        lo, hi = bounds[j : j + 2]
        if hi - lo < counts:
            raise ValueError("Not enough history " + path.name)
        first = lo + (hi - lo - counts) // 2
        data = rows(day, first + np.arange(counts))
        info.append((path.stem.rsplit("_", 1)[1], int(first + cfg["context"])))
        all_days.append(data)
    return all_days, info


@torch.no_grad()
def rollout(root, model, codec, r, step, steps, block):
    """Save repeated continuations and the matching observed paths for comparison."""
    if block < 1:
        raise ValueError("Batch size in days must be positive")
    cfg = r["config"].copy()
    cfg["solver_steps"] = steps
    days, info = get_windows(cfg, r)
    ctx, H = cfg["context"], cfg["rollout_length"]
    torch.manual_seed(cfg["seed"] + 500)
    records = []
    for i in range(0, len(days), block):
        batch = days[i : i + block]
        state = dict(
            pre=np.concatenate([d["pre"] for d in batch]),
            x=np.concatenate([features(d["ev"], d["pre"], d["bk"], 1) for d in batch]),
            tick=1,
            close=CLOSE,
        )
        idx = np.arange(len(batch)) * (ctx + H) + ctx
        pack, _ = simulate(model, codec, state, idx, cfg, "cpu", proposal=proposal)
        records.append(pack)
        print("rolled", i + len(batch), len(days), flush=True)
    merged = {k: np.concatenate([p[k] for p in records]) for k in records[0] if k != "pos"}
    merged.update(
        day=[d for d, p in info],
        origin=[p for d, p in info],
        real_events=np.stack([d["ev"][ctx - 100 :] for d in days]),
        real_books=np.stack([d["bk"][ctx - 100 :] for d in days]),
    )
    np.savez_compressed(root / "cm_rollouts.npz", **merged)
    (root / "evaluation.json").write_text(
        json.dumps(
            dict(
                checkpoint=sha(root / "best.pt"),
                step=step,
                symbol=SYMBOL,
                price_scale=SCALE,
                days=len(days),
                context=ctx,
                paths_per_origin=cfg["rollout_paths"],
                horizon=H,
                steps=steps,
                max_draws=cfg["retries"],
                teacher_forced_per_day=2 * N,
                block=block,
                solver="DDIM eta=0" if model.mode == "ddpm" else "Heun, 2 evaluations per step",
            ),
            indent=2,
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument(
        "--block",
        type=int,
        default=28,
        help="Origins per batch. Changing this changes random draw order.",
    )
    ap.add_argument("--stage", choices=["single", "rollout", "all"], default="all")
    args = ap.parse_args()
    root = ROOT / args.mode
    model, codec, r, step = load_model(root)
    steps = r["config"]["ddim_steps" if args.mode == "ddpm" else "solver_steps"]
    now = time.perf_counter()
    if args.stage != "rollout":
        single(root, model, codec, r, steps)
    if args.stage != "single":
        rollout(root, model, codec, r, step, steps, args.block)
    print(root, "elapsed", round(time.perf_counter() - now, 1), flush=True)


if __name__ == "__main__":
    main()
