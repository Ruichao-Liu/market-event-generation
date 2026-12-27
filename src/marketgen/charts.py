"""Empirical discontinuities, marginal distributions, matched paths and risk diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.special import ndtri
from scipy.stats import norm

from .codec import load_codec
from .evaluate import MODES, OUT, ROOT
from .metrics import LABELS, load
from .noise import render as noise_figures
from .prepare import SCALE
from .style import NAVY, NUMBER_FONT, SLATE, STYLE, TEAL, _save, percent_tick, plot_evaluation, plt

NAMES = dict(
    ddpm="DDPM $+$ DDIM", flow="Plain Flow", split20="$20$-class Flow", atom="Smoothed Flow"
)
COLORS = dict(ddpm="#973858", flow="#c96122", split20="#4677b4", atom="#008478")


@plt.rc_context(STYLE)
def smooth(out):
    x = load_codec(ROOT / "atom").margins[1]
    n = len(x)
    low = np.searchsorted(x, x, "left") / n
    high = np.searchsorted(x, x, "right") / n
    mid = ndtri(0.5 * (low + high))
    sm = ndtri(np.clip(low + (high - low) * np.random.default_rng(127).random(n), 1e-8, 1 - 1e-8))
    a, b = ndtri([np.mean(x < 0), np.mean(x <= 0)])
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.1))
    z = np.linspace(-4.05, 4.05, 82)
    bins = [np.linspace(-0.065, 0.065, 82), z, z]
    for j, (ax, values, edges) in enumerate(zip(axs, (x, mid, sm), bins)):
        y, _ = np.histogram(values, bins=edges)
        p = y / n
        xx = (edges[1:] + edges[:-1]) * 0.5
        if j:
            ax.axvspan(a, b, color="#f8e6b4", alpha=0.55, label="Decodes to zero")
            ax.plot(
                xx,
                np.diff(norm.cdf(edges)),
                color=SLATE,
                lw=1.4,
                ls="--",
                label="Standard Gaussian",
            )
        ax.step(xx, np.where(p > 0, p, np.nan), where="mid", lw=1.6, color=TEAL if j == 2 else NAVY)
        ax.scatter(xx[p > 0], p[p > 0], color=TEAL if j == 2 else NAVY, s=8)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1.7)
        ax.set_xlim(edges[0], edges[-1])
        ax.grid(axis="y", alpha=0.7)
        ax.set_xlabel(r"Bid change ($\%$)" if not j else "Normal score")
        if not j:
            ax.set_ylabel("Probability per bin")
        if j == 2:
            ax.legend(loc="lower center", fontsize=10)
    fig.tight_layout(rect=(0.015, 0.01, 0.99, 0.995), w_pad=2)
    _save(fig, out, "smoothing")


@plt.rc_context(STYLE)
def marginal(out):
    codec = load_codec(ROOT / "flow")
    rec = {m: load(m, 2, codec.adv) for m in MODES}
    allr = rec["flow"]
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.8))
    vals = [
        (0, np.arange(-0.025, 2.026, 0.05), "Elapsed time (s)"),
        (1, np.linspace(-0.05, 0.05, 80), r"Bid change ($\%$)"),
        (2, np.linspace(-0.05, 0.05, 80), r"Ask change ($\%$)"),
        (3, np.geomspace(0.9, 2500, 42), "Bid size (contracts)"),
        (4, np.geomspace(0.9, 2500, 42), "Ask size (contracts)"),
        (5, np.linspace(-1.025, 2.025, 62), "Trade price above bid (spreads)"),
    ]
    for ax, (i, ed, label) in zip(axs.flat, vals):
        for m in ("observed", "flow", "split20", "atom", "ddpm"):
            obs = m == "observed"
            r = allr if obs else rec[m]
            tr = r["real" if obs else "fake"][:, 0] == 1
            take = np.ones(len(tr), bool) if obs else r["code"] == 0
            if i:
                take &= tr if i == 5 else ~tr
            v = r["actual" if obs else "generated"][take, i]
            if i in (3, 4):
                v = v * codec.adv
            if not len(v):
                continue
            y = np.histogram(v, ed)[0] / len(v)
            x = (ed[:-1] + ed[1:]) * 0.5
            color = NAVY if obs else COLORS[m]
            ax.plot(
                x,
                np.where(y > 0, y, np.nan),
                lw=2 if obs else 1.15,
                color=color,
                alpha=0.92,
                marker=".",
                ms=2.8,
                label="Observed" if obs else NAMES[m],
                zorder=5 if obs else 3,
            )
        ax.set_xlabel(label)
        if i in [3, 4]:
            ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(2e-5, 1.8)
        ax.set_xlim(ed[0], ed[-1])
        ax.grid(axis="y", alpha=0.6)
    for ax in axs[:, 0]:
        ax.set_ylabel("Mass per bin")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.tight_layout(rect=(0, 0.058, 1, 0.995), h_pad=1.55, w_pad=1.65)
    _save(fig, out, "marginals")


def chart(ev, bk):
    """Reconstruct time, bid, ask and executions in USD from integer ticks."""
    trades = ev[:, 0] == 1
    price = np.where(trades, (bk[:, 1] + ev[:, 6]) / SCALE, np.nan)
    return np.column_stack((bk[:, 0], bk[:, 1:3] / SCALE, price, ev[:, 7]))


@plt.rc_context(STYLE)
def paths(out):
    packs = {}
    for m in MODES:
        with np.load(ROOT / m / "cm_rollouts.npz") as src:
            packs[m] = dict(src)
    fig, axes = plt.subplots(2, 2, figsize=(14, 6.5))
    j = len(packs["flow"]["day"]) // 2
    k = 2 * j
    for ax, m in zip(axes.flat, MODES):
        p = packs[m]
        n = int(p["valid"][k].sum())
        obs = chart(p["real_events"][j], p["real_books"][j])
        fake = chart(p["events"][k, :n], p["books"][k, :n])
        for d, cc in [
            (obs[99:], NAVY),
            (np.vstack((obs[99], fake)), COLORS[m]),
        ]:
            if len(d) == 1:
                continue
            x = (d[:, 0] - obs[99, 0]) / 1e9
            ax.step(x, d[:, 1], where="post", color=cc, lw=1.2)
            ax.step(x, d[:, 2], where="post", color=cc, lw=1.2, ls="--")
            q = (d[:, 4] > 0) & (np.arange(len(d)) > 0)
            ax.scatter(x[q], d[q, 3], c=cc, edgecolor="white", s=15, lw=0.4, zorder=4)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, i: f"${y:.5f}$"))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.margins(x=0.015, y=0.12)
        ax.grid(axis="y", alpha=0.65)
        ax.set_xlabel("Market time since origin (seconds)")
        ax.set_ylabel("USD")
    fig.tight_layout(rect=(0, 0, 1, 1), w_pad=1.8, h_pad=1.6)
    _save(fig, out, "examples")
    d = pd.read_csv(OUT / "path_metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.35))
    for m, p in packs.items():
        for i, seq in enumerate([(p["first"] == 0).cumprod(1).mean(0), p["valid"].mean(0)]):
            axes[i].plot(
                np.arange(1, 513),
                seq,
                color=COLORS[m],
                label=NAMES[m],
                lw=1.8,
                ls="--" if m == "atom" else "-",
            )
        v = d[(d.method == m) & (d.group == "flow_common") & (d.matched > 0)]
        if len(v):
            axes[2].plot(v.horizon, v.w1, color=COLORS[m], lw=1.8, marker="o", ms=4)
    for i, ax in enumerate(axes):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64, 512], [1, 4, 16, 64, 512], fontfamily=NUMBER_FONT)
        ax.set_xlim(1, 512)
        ax.set_xlabel("Generated events")
        ax.grid(axis="y", alpha=0.68)
        if i < 2:
            ax.set_ylim(-0.02, 1.025)
            ax.yaxis.set_major_formatter(percent_tick)
            ax.set_ylabel("Paths surviving")
        else:
            ax.set_ylim(bottom=0)
            ax.set_ylabel("Wasserstein distance (ticks)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.09, 1, 0.995), w_pad=2)
    _save(fig, out, "survival")


@plt.rc_context(STYLE)
def overview(out):
    """Compare the same four fits over one step and over complete paths."""
    one = pd.read_csv(OUT / "one_step.csv").set_index("method").loc[list(MODES)]
    survival = pd.read_csv(OUT / "survival.csv").set_index("method").loc[list(MODES)]
    fig, axes = plt.subplots(1, 3, figsize=(13.1, 2.35))
    fig.subplots_adjust(left=0.153, right=0.976, top=0.99, bottom=0.01, wspace=0.21)
    ys = np.arange(len(MODES))
    labels = [NAMES[m] for m in MODES]
    metrics = [
        (1 - one.invalid, 1, "{:.2%}"),
        (one.first_tv, 1, "{:.4f}"),
        (survival.strict_median, max(1, survival.strict_median.max()), "{:g}"),
    ]
    for i, (ax, (vals, end, fmt)) in enumerate(zip(axes, metrics)):
        ax.set_ylim(len(ys) - 0.49, -0.5)
        ax.set_xlim(0, end * 1.265)
        ax.set_yticks(ys, labels if i == 0 else [""] * len(ys), fontsize=11.8)
        ax.set_xticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        for y, (m, v) in enumerate(zip(MODES, vals)):
            ax.barh(y, end, height=0.46, color="#F0F4F7")
            ax.barh(y, v, height=0.46, color=COLORS[m])
            ax.text(
                end * 1.26,
                y,
                fmt.format(v),
                va="center",
                ha="right",
                fontfamily=NUMBER_FONT,
                weight="bold",
                size=11.5,
            )
    _save(fig, out, "overview")


def comparison(out):
    tbl = pd.read_csv(OUT / "tv.csv")
    curves = json.loads((OUT / "roc.json").read_text())
    first = tbl[tbl.group == "first"].pivot(index="method", columns="field", values="tv")
    plot_evaluation(
        out,
        {NAMES[m]: {f: float(first.loc[m, f]) for f in LABELS} for m in MODES},
        {NAMES[m]: curves[m]["first"] for m in MODES},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "figures")
    out = parser.parse_args().out
    overview(out)
    noise_figures(OUT / "noise", out)
    smooth(out)
    marginal(out)
    comparison(out)
    paths(out)
    print(f"Saved English-language charts in {out}")


if __name__ == "__main__":
    main()
