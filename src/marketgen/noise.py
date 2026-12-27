"""Matched-history diagnostics for DDIM and Flow sampling.

Run with python -m marketgen.noise after fitting DDPM and ordinary Flow.

The true next-event category is fixed for both networks. No proposed event
is decoded, rejected, or recursively fed back. Scores refer to active fields
in the models' own training-standardized coordinates.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

from .evaluate import context as encode
from .evaluate import load_model
from .fetch import sha
from .market import features
from .style import NAVY, NUMBER_FONT, STYLE, TEAL, _save, percent_tick
from .training import read_day, rows

DDIM_SETTINGS = [(100, 0), (100, 1), (1000, 0), (1000, 1)]
METHODS = [f"DDIM {steps:,}, η={eta}" for steps, eta in DDIM_SETTINGS]
COLORS = ["#B42E59", "#E2772F", "#6748A8", "#00737C"]
ASK = 4
NAMES = [
    "Time gap",
    "Bid move",
    "Ask move",
    "Bid size / ADV",
    "Ask size / ADV",
    "Trade price",
    "Trade size",
]
BINS = 150
LIMIT = np.arcsinh(8.0)
DELTA = 2 * LIMIT / BINS
Y = np.linspace(-LIMIT, LIMIT, BINS, endpoint=False) + DELTA / 2
YTICKS = [-8, -3, -1, 0, 1, 3, 8]


def table(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def blocks(bounds, context, strata, size, rng):
    """Sample circular blocks in strata of legal within-segment target ranks.

    Each legal target in a stratum has the same inclusion probability,
    including the two boundary targets. Split whenever the ranks wrap or
    cross a segment. Each resulting piece uses its own full past context.
    """
    eligible = np.concatenate([np.arange(a + context, b) for a, b in zip(bounds, bounds[1:])])
    if len(eligible) < strata * size:
        raise ValueError("Too few targets with full history")
    for group in np.array_split(eligible, strata):
        start = int(rng.integers(len(group)))
        chosen = group[(start + np.arange(size)) % len(group)]
        yield from np.split(chosen, np.flatnonzero(np.diff(chosen) != 1) + 1)


def histories(models, meta, args):
    rng = np.random.default_rng(args.seed)
    cfg = meta["config"]
    context = cfg["context"]
    paths = [Path(cfg["data"]) / name for name in meta["files"][2]]
    dates = [p.stem.rsplit("_", 1)[1] for p in paths]
    if len(set(dates)) != 55 or len(paths) != 55:
        raise ValueError("Expected one test file for each of 55 distinct test days")
    if max(name.rsplit("_", 1)[1][:-4] for name in sum(meta["files"][:2], [])) >= min(dates):
        raise ValueError("Test split overlaps earlier dates")
    hidden = {m: [] for m in models}
    parts = {key: [] for key in ("ev", "pre", "bk", "day", "position")}
    for i, path in enumerate(paths):
        day = read_day(path)
        for ids in blocks(day[3], context, args.strata, args.size, rng):
            n = len(ids)
            s = rows(day, np.arange(ids[0] - context, ids[-1] + 1))
            # A target only sees tokens ending strictly before its own position.
            seq = features(s["ev"][:-1], s["pre"][:-1], s["bk"][:-1], day[2])
            seq = torch.as_tensor(seq[None])
            for m, model in models.items():
                hidden[m].append(encode(model, seq, n, check=not hidden[m]))
            for key in ("ev", "pre", "bk"):
                parts[key].append(s[key][-n:])
            parts["day"].append(np.full(n, i))
            parts["position"].append(ids)
        if (i + 1) % 11 == 0:
            print(f"Encoded {i + 1}/{len(paths)} test dates", flush=True)
    return (
        dates,
        {k: torch.cat(v) for k, v in hidden.items()},
        {k: np.concatenate(v) for k, v in parts.items()},
    )


def mass(z):
    """Shared bins in asinh space. Boundary rows hold <-8 and >8 only."""
    n = len(z)
    if not n:
        raise ValueError("At least one eligible quote required")
    z = z[np.isfinite(z)]
    v = ((np.arcsinh(z.astype(float)) + LIMIT) / DELTA).astype(int)
    ix = np.where(z < -8, 0, np.where(z > 8, BINS + 1, 1 + v.clip(0, BINS - 1)))
    return np.bincount(ix, minlength=BINS + 2) / n


class Trace:
    """A streaming list-like sink for EventModel.sample and solver.draw."""

    def __init__(self, quotes):
        self.quotes = quotes
        self.hist = []
        self.bad = []
        self.last = None

    def append(self, z):
        self.last = z
        col = z[self.quotes, ASK]
        self.hist.append(mass(col))
        self.bad.append(int((~np.isfinite(col)).sum()))

    def __len__(self):
        return len(self.hist)

    @property
    def overflow(self):
        h = np.asarray(self.hist)
        return h[:, 0] + h[:, -1]


def score(name, z, valid, dates, day, bootstrap, summary, daily):
    for j, field in enumerate(NAMES):
        use = valid[:, j]
        x, d = z[use, j], day[use]
        if not len(x):
            raise ValueError(f"No eligible {field}")
        finite = np.isfinite(x)
        over = finite & (np.abs(x) > 8)
        counts, failures, bad = [
            np.bincount(d[which], minlength=len(dates))
            for which in (np.ones(len(d), bool), over, ~finite)
        ]
        den = counts[bootstrap].sum(1)
        rates = failures[bootstrap].sum(1) / np.maximum(den, 1)
        lo, hi = np.quantile(rates[den > 0], [0.025, 0.975])
        summary.append(
            dict(
                sampler=name,
                field=field,
                n=len(x),
                over8=int(over.sum()),
                nonfinite=int((~finite).sum()),
                rate=over.mean(),
                day_boot_lo=lo,
                day_boot_hi=hi,
            )
        )
        for date, n, f, b in zip(dates, counts, failures, bad):
            daily.append(dict(sampler=name, field=field, date=date, n=n, over8=f, nonfinite=b))


def diagnostics(args, models, meta, codec, checkpoints):
    from .codec import fields, targets
    from .solver import draw

    dates, h, parts = histories(models, meta, args)
    ev = parts["ev"]
    k = ev[:, 0].astype(np.int64)
    _, valid = fields(k, "ddpm")
    assert np.array_equal(valid, fields(k, "flow")[1])
    assert np.array_equal(valid[:, ASK], k == 0)
    mask = torch.tensor(valid, dtype=torch.float32)
    labels = torch.from_numpy(k)
    truth = targets(ev, parts["pre"], parts["bk"], codec.adv)
    real = (truth - codec.mean) / codec.scale
    if not np.isfinite(real[valid]).all():
        raise ValueError("Non-finite real target")
    noise = torch.randn(mask.shape, generator=torch.Generator().manual_seed(args.seed + 1))
    bootstrap = np.random.default_rng(args.seed + 2).integers(len(dates), size=(2000, len(dates)))
    summary, daily, traces = [], [], {}
    base = (valid, dates, parts["day"], bootstrap, summary, daily)
    score("Observed", real, *base)
    hist_true = mass(real[valid[:, ASK], ASK])
    results = dict(
        day=parts["day"],
        date=dates,
        position=parts["position"],
        kind=k,
        noise=noise.numpy(),
        active=valid,
        observed=real,
        observed_mass=hist_true,
    )
    for name, (steps, eta) in zip(METHODS, DDIM_SETTINGS):
        trace = Trace(valid[:, ASK])
        torch.manual_seed(args.seed + 3 + steps)
        z = models["ddpm"].sample(h["ddpm"], labels, mask, steps, eta, noise, trace).numpy()
        assert len(trace) == steps + 1
        np.testing.assert_array_equal(z, trace.last)
        score(name, z, *base)
        traces[name] = trace
        results[f"ddim_{steps}_eta{eta}"] = z
        print(name, "ask overflow", trace.overflow[-1], flush=True)
    flow, raw = Trace(valid[:, ASK]), Trace(valid[:, ASK])
    z = draw(
        models["flow"], h["flow"], labels, mask, noise=noise, trace=flow, raw_trace=raw
    ).numpy()
    assert len(flow) == len(raw) == 100
    score("Flow, returned", z, *base)
    score("Flow, last raw estimate", raw.last, *base)
    score("Flow, last clamped estimate", flow.last, *base)
    traces.update(flow=flow, flow_raw=raw)
    results.update(flow_returned=z, flow_raw_last=raw.last, flow_clamped_last=flow.last)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    table(out / "overflow.csv", summary)
    table(out / "daily.csv", daily)
    progress = []
    for ix, (name, trace) in enumerate(traces.items()):
        results[f"mass_{ix}"] = np.asarray(trace.hist)
        first = int(name.startswith("flow"))
        for j, rate in enumerate(trace.overflow):
            progress.append(
                dict(
                    sampler=name,
                    step=j + first,
                    fraction=(j + first) / (len(trace) - 1 + first),
                    ask_over8_rate=rate,
                    ask_nonfinite=trace.bad[j],
                )
            )
    table(out / "progress.csv", progress)
    np.savez_compressed(out / "paired.npz", **results)
    details = dict(
        seed=args.seed,
        noise_seed=args.seed + 1,
        strata=args.strata,
        block_size=args.size,
        context=meta["config"]["context"],
        n=len(ev),
        trades=int(k.sum()),
        days=len(dates),
        first=dates[0],
        last=dates[-1],
        symbol=meta["files"][2][0].rsplit("_", 1)[0],
        weights=checkpoints,
        adv=float(codec.adv),
        means=codec.mean.tolist(),
        scales=codec.scale.tolist(),
        mass_columns=list(traces),
        bins=BINS,
        mass_axis="Each row is a call. Lower tail, equal asinh bins on [-8,8], upper tail.",
        bootstrap="2000 day resamples paired across methods, percentile interval, descriptive",
        sampling="True next kind. Random circular block per equal-size stratum of eligible event ranks within day. Active fields only, no rejection.",
        flow_note="Raw estimate at each call on the clamped solver path, not a separate unclamped simulation.",
    )
    (out / "metadata.json").write_text(json.dumps(details, indent=2))


def render(directory, out):
    """Replot sampler diagnostics without rerunning either network."""
    meta = json.loads((directory / "metadata.json").read_text())
    with (directory / "overflow.csv").open() as f:
        summary = list(csv.DictReader(f))
    for item in summary:
        item["n"] = int(item["n"])
        item["rate"] = float(item["rate"])
    with np.load(directory / "paired.npz") as src:
        traces = {}
        for i, name in enumerate(meta["mass_columns"]):
            record = Trace(None)
            record.hist = src[f"mass_{i}"]
            traces[name] = record
        plots(traces, src["observed_mass"], summary, out)


def _count(n):
    """Keep thousands separators tight in math mode."""
    return "$" + f"{n:,}".replace(",", "{,}") + "$"


def density(ax, trace, *, left=False, flow=False):
    h = np.asarray(trace.hist).T
    img = ax.imshow(
        h,
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
        extent=(-0.5, h.shape[1] - 0.5, -LIMIT - DELTA, LIMIT + DELTA),
        norm=LogNorm(5e-5, 0.1),
    )
    ax.set_facecolor("#03020C")
    ticks = np.arcsinh(YTICKS)
    ax.set_yticks(ticks, [f"${v}$" for v in YTICKS] if left else [])
    if left:
        ax.set_ylabel("Standardized ask size / ADV")
    if flow:
        ax.set_xticks([0, 24, 49, 74, 99], ["1", "25", "50", "75", "100"], fontfamily=NUMBER_FONT)
        ax.set_xlabel("Denoiser call")
        bound = 6.0
    else:
        steps = len(trace) - 1
        ax.set_xticks([0, steps // 2, steps])
        ax.set_xlabel("DDIM step")
        bound = 8.0
    for s in (-1, 1):
        ax.axhline(s * np.arcsinh(bound), lw=0.7, ls=(0, (3, 2)), color="white", alpha=0.8)
    return img


def endpoint(ax, observed, estimates):
    middle = observed[1:-1]
    ax.plot(
        np.where(middle > 0, middle, np.nan),
        Y,
        color=NAVY,
        lw=1.6,
        marker=".",
        ms=2.6,
        label="Observed",
    )
    for tag, hist, color, ls in estimates:
        middle = hist[1:-1]
        ax.plot(
            np.where(middle > 0, middle, np.nan),
            Y,
            color=color,
            lw=1.1,
            ls=ls,
            marker=".",
            ms=2.5,
            label=tag,
        )
    ax.set(
        xscale="log",
        ylim=(-LIMIT - DELTA, LIMIT + DELTA),
        xlim=(4e-5, 1.2),
        xlabel="Mass per bin",
        yticks=np.arcsinh(YTICKS),
        yticklabels=[],
    )
    ax.set_xticks([0.0001, 0.01, 1], ["0.01%", "1%", "100%"], fontfamily=NUMBER_FONT)
    ax.minorticks_off()
    ax.grid(alpha=0.6)


def colorbar(fig, im, pos):
    cb = fig.colorbar(im, cax=fig.add_axes(pos), ticks=[1e-4, 1e-3, 1e-2, 1e-1])
    cb.set_ticklabels(["0.01%", "0.1%", "1%", "10%"], fontfamily=NUMBER_FONT)
    cb.set_label("Mass per bin")
    cb.ax.minorticks_off()


@plt.rc_context(STYLE)
def plots(traces, obs, summary, out):
    fig = plt.figure(figsize=(15.3, 6.7))
    grid = fig.add_gridspec(
        1,
        5,
        left=0.073,
        right=0.901,
        bottom=0.47,
        top=0.97,
        wspace=0.18,
        width_ratios=[1, 1, 1, 1, 1.13],
    )
    legend = {
        key: rf"DDIM {_count(steps)}, $\eta={eta}$"
        for key, (steps, eta) in zip(METHODS, DDIM_SETTINGS)
    }
    estimates = []
    for i, key in enumerate(METHODS):
        tr = traces[key]
        im = density(fig.add_subplot(grid[i]), tr, left=i == 0)
        estimates.append((legend[key], tr.hist[-1], COLORS[i], "--" if i % 2 == 0 else "-"))
    ep = fig.add_subplot(grid[4])
    endpoint(ep, obs, estimates)
    colorbar(fig, im, [0.924, 0.47, 0.009, 0.5])
    fig.legend(
        *ep.get_legend_handles_labels(),
        ncol=5,
        loc="center",
        bbox_to_anchor=(0.495, 0.342),
        handlelength=3.2,
    )
    ax = fig.add_axes([0.073, 0.09, 0.828, 0.2])
    for i, key in enumerate(METHODS):
        r = traces[key].overflow
        x = np.arange(1, len(r)) / (len(r) - 1)
        ax.plot(x, r[1:], color=COLORS[i], ls=estimates[i][-1], lw=1.9)
    ax.set(
        xscale="log",
        xlim=(0.001, 1),
        ylim=(-0.03, 1.03),
        ylabel=r"Outside $\pm 8\sigma$",
        xlabel="Fraction of DDIM steps completed",
    )
    ax.set_xticks([0.001, 0.01, 0.1, 1], ["0.1%", "1%", "10%", "100%"], fontfamily=NUMBER_FONT)
    ax.set_yticks(np.arange(5) / 4)
    ax.yaxis.set_major_formatter(percent_tick)
    ax.grid(alpha=0.8)
    ax.minorticks_off()
    _save(fig, out, "ddim_trajectories")

    fig = plt.figure(figsize=(12.8, 4.4))
    tr = traces["flow"]
    main = fig.add_axes([0.085, 0.15, 0.558, 0.8])
    im = density(main, tr, left=True, flow=True)
    ep = fig.add_axes([0.672, 0.15, 0.192, 0.8])
    endpoint(ep, obs, [("Final estimate", tr.hist[-1], TEAL, "-")])
    ep.legend(loc="lower right", fontsize=10)
    colorbar(fig, im, [0.897, 0.15, 0.012, 0.8])
    _save(fig, out, "flow_trajectories")

    # Give each field's valid denominator. Colour encodes the same absolute scale in every row.
    methods = ["Observed", *METHODS, "Flow, returned", "Flow, last raw estimate"]
    scores = {(r["sampler"], r["field"]): r for r in summary}
    rates = np.array([[scores[m, f]["rate"] for f in NAMES] for m in methods])
    fig, ax = plt.subplots(figsize=(13.7, 4.1))
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.02, top=0.90)
    ax.imshow(rates, vmin=0, vmax=1, cmap="Blues", aspect="auto", interpolation="nearest")
    ax.set_xticks(range(7), [f"{f}\n{_count(scores['Observed', f]['n'])}" for f in NAMES])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(methods)), [legend.get(key, key) for key in methods])
    for (i, j), v in np.ndenumerate(rates):
        ax.text(
            j,
            i,
            f"{v:.2%}",
            ha="center",
            va="center",
            fontfamily=NUMBER_FONT,
            weight="bold",
            color="white" if v > 0.54 else NAVY,
        )
    for edge in np.arange(0.5, 7):
        ax.axhline(edge, color="white", lw=2)
        ax.axvline(edge, color="white", lw=2)
    _save(fig, out, "field_overflow")


@torch.inference_mode()
def main():

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs/four"))
    p.add_argument("--out", type=Path, default=Path("reports/cm_four/noise"))
    p.add_argument("--seed", type=int, default=7163)
    p.add_argument("--strata", type=int, default=4)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    models, manifests, checks, codecs = {}, {}, {}, {}
    for m in ("ddpm", "flow"):
        models[m], codecs[m], manifests[m], step = load_model(args.runs / m)
        checks[m] = dict(step=step, sha256=sha(args.runs / m / "best.pt"))
        torch.set_num_threads(args.threads)
        if manifests[m]["unique_training_shards"] != len(manifests[m]["files"][0]):
            raise ValueError("Expected every training shard to be visited")
        if manifests[m]["config"]["target_set"] != "four":
            raise ValueError("Expected the four-model training target set")
    if manifests["ddpm"]["files"] != manifests["flow"]["files"]:
        raise ValueError("Data split mismatch")
    if models["ddpm"].context != models["flow"].context:
        raise ValueError("Context mismatch")
    for key in ("mean", "scale", "adv"):
        np.testing.assert_array_equal(getattr(codecs["ddpm"], key), getattr(codecs["flow"], key))
    diagnostics(args, models, manifests["ddpm"], codecs["ddpm"], checks)
    print(f"Saved paired sampler diagnostics in {args.out}")


if __name__ == "__main__":
    main()
