"""Compute single-event and rollout diagnostics with matched histories."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import wasserstein_distance

from .codec import load_codec, targets
from .discriminator import fit_discriminator
from .evaluate import CLOSE, MODES, OUT, ROOT, N
from .inference import apply, counter
from .market import features

LABELS = [
    "Event kind",
    "Gap (s)",
    "Bid change (%)",
    "Ask change (%)",
    "Bid size / ADV",
    "Ask size / ADV",
    "Trade location",
    "Trade size / ADV",
]


def edges(codec):
    """Build shared bins from training data. Isolate exact zeros and spread landmarks."""
    banks = []
    for j, x in enumerate(codec.margins):
        points = [0.0, 0.5, 1.0] if j == 5 else [0.0]
        banks.append(
            np.unique(
                np.r_[np.quantile(x, np.arange(1, 41) / 41), points, np.nextafter(points, np.inf)]
            )
        )
    return banks


def load(m, part, adv):
    """Rebuild event targets and the candidates seen by the discriminator."""
    with np.load(ROOT / m / f"one_{part}.npz") as z:
        r = {
            k: z[k].reshape((-1,) + z[k].shape[2:])
            for k in ["pre", "real", "fake", "code", "prob", "cls"]
        }
        r["history"] = z["history"]
        r["day"] = np.repeat(z["day"], N)
        r["start"] = z["start"]
    ok = r["code"] == 0
    rb, c = apply(r["real"], np.ones(len(ok), bool), r["pre"], 1, CLOSE)
    if c.any():
        raise ValueError("Invalid target")
    fb, codes = apply(r["fake"], ok, r["pre"], 1, CLOSE)
    if codes[ok].any():
        raise ValueError("Accepted events must pass the original state checks")
    r["actual"] = targets(r["real"], r["pre"], rb, adv)
    r["generated"] = np.where(ok[:, None], targets(r["fake"], r["pre"], fb, adv), np.nan)
    r["candidate"] = np.zeros((len(ok), 14), "float32")
    r["candidate"][ok] = features(r["fake"][ok], r["pre"][ok], fb[ok], 1)
    r["true_x"] = features(r["real"], r["pre"], rb, 1)
    np.testing.assert_array_equal(r["true_x"], r["history"][:, 32:].reshape(-1, 14))
    return r


def tv(a, b, bins):
    """Binned total variation, including a separate bin for failed proposals."""
    if not len(a) or not len(b):
        return None

    def counts(c):
        label = np.searchsorted(bins, c, side="right")
        # Nonphysical proposals have a dedicated failure outcome.
        label[~np.isfinite(c)] = len(bins) + 1
        return np.bincount(label, minlength=len(bins) + 2) / len(c)

    return float(np.abs(counts(a) - counts(b)).sum() / 2)


def tvs(r, mask, bins):
    """Compare kind frequencies and condition numeric fields on their own event kind."""
    tr = r["real"][mask, 0] == 1
    gt = r["fake"][mask, 0] == 1
    out = [abs(tr.mean() - gt.mean()) if mask.any() else None]
    for i, b in enumerate(bins):
        a = r["actual"][mask, i]
        g = r["generated"][mask, i]
        if i in (1, 2, 3, 4):
            a, g = a[~tr], g[~gt]
        elif i >= 5:
            a, g = a[tr], g[gt]
        out.append(tv(a, g, b))
    return dict(zip(LABELS, out))


def disc_inputs(r, keep, fail):
    i = np.where(keep)[0]
    hist = r["history"][(i // N)[:, None], (i % N)[:, None] + np.arange(32)]
    # In the shared-valid test both failure indicators are always zero.
    truth = np.column_stack([r["true_x"][keep], np.zeros(len(i))])
    gen = np.column_stack([r["candidate"][keep], (r["code"][keep] != 0).astype(float)])
    if not fail and gen[:, -1].any():
        raise ValueError("Unfiltered samples")
    return hist, gen, truth


def run_one():
    """Train the discriminators on validation days and report held-out results."""
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    codec = load_codec(ROOT / "flow")
    bins = edges(codec)
    (OUT / "tv_edges.json").write_text(json.dumps([e.tolist() for e in bins]))
    samples = {m: [load(m, j, codec.adv) for j in (1, 2)] for m in MODES}
    for j in (0, 1):
        for m in MODES:
            for key in ["day", "start", "real", "pre"]:
                np.testing.assert_array_equal(samples[m][j][key], samples["flow"][j][key])
    common = [
        np.logical_and.reduce([samples[m][j]["code"] == 0 for m in MODES[1:]]) for j in (0, 1)
    ]
    records = []
    summary = []
    curves = {}
    daily = []
    for m in MODES:
        val, r = samples[m]
        ok = r["code"] == 0
        tr = r["real"][:, 0]
        gt = r["fake"][:, 0]
        n = len(gt)
        row = dict(
            method=m,
            n=n,
            real_trade=tr.mean(),
            pred_trade=gt.mean(),
            zero_real=(r["real"][:, 1] == 0).mean(),
            zero_valid=(r["fake"][ok, 1] == 0).mean() if ok.any() else np.nan,
            valid_n=int(ok.sum()),
            invalid=1 - ok.mean(),
            brier=np.mean((tr - r["prob"]) ** 2),
            **dict(counter(r["code"])),
        )
        curves[m] = {}
        for group in ["first", "common"]:
            if group == "common" and m == "ddpm":
                continue
            masks = (
                [np.ones(len(d["code"]), bool) for d in [val, r]] if group == "first" else common
            )
            values = tvs(r, masks[1], bins)
            tag = group + "_tv"
            row[tag] = (
                float(np.mean(list(values.values()))) if None not in values.values() else None
            )
            for field, v in values.items():
                records.append(
                    dict(method=m, group=group, field=field, tv=v, n=int(masks[1].sum()))
                )
            roc = fit_discriminator(
                *disc_inputs(val, masks[0], group == "first"),
                *disc_inputs(r, masks[1], group == "first"),
                epochs=8,
                batch_size=512,
                seed=127,
            )
            row[group + "_auc"] = roc["auc"]
            row[group + "_acc"] = roc["accuracy"]
            curves[m][group] = roc
            print(m, group, row[tag], roc["auc"], flush=True)
        summary.append(row)
        for j in np.unique(r["day"]):
            take = r["day"] == j
            daily.append(
                dict(
                    method=m,
                    day=j,
                    trades=int(gt[take].sum()),
                    actual=int(tr[take].sum()),
                    n=int(take.sum()),
                    invalid=int((~ok[take]).sum()),
                    brier=np.mean((tr[take] - r["prob"][take]) ** 2),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "one_step.csv", index=False)
    pd.DataFrame(records).to_csv(OUT / "tv.csv", index=False)
    (OUT / "roc.json").write_text(json.dumps(curves))
    pd.DataFrame(daily).to_csv(OUT / "one_step_daily.csv", index=False)
    _bootstrap(samples, common, bins)


def _bootstrap(samples, common, bins):
    """Resample whole test days, using identical draws for paired model differences."""
    n_days = len(np.unique(samples["flow"][1]["day"]))
    draws = np.random.default_rng(9871).integers(n_days, size=(2000, n_days))
    weights = np.stack([np.bincount(x, minlength=n_days) for x in draws])
    boot = []
    for g in ("first", "common"):
        modes = MODES if g == "first" else MODES[1:]
        bucket = {}
        for m in modes:
            r = samples[m][1]
            sel = np.ones(len(r["code"]), bool) if g == "first" else common[1]
            vals = []
            for i, e in enumerate([np.array([0.5])] + bins):
                counts = []
                for key, v in [("real", "actual"), ("fake", "generated")]:
                    tr = r[key][:, 0] == 1
                    take = sel if i < 2 else (sel & ~tr if i <= 5 else sel & tr)
                    a = r[key][take, 0] if i == 0 else r[v][take, i - 1]
                    lab = np.searchsorted(e, a, side="right")
                    lab[~np.isfinite(a)] = len(e) + 1
                    size = len(e) + 2
                    c = np.bincount(r["day"][take] * size + lab, minlength=n_days * size).reshape(
                        n_days, size
                    )
                    b = weights @ c
                    total = b.sum(1, keepdims=True)
                    # A sparse conditional field may have no observations on a resampled day.
                    counts.append(
                        np.divide(b, total, out=np.full(b.shape, np.nan), where=total > 0)
                    )
                vals.append(0.5 * np.abs(counts[1] - counts[0]).sum(1))
            bucket[m] = np.vstack(vals).mean(0)
        for m in modes:
            for ref in [None, "flow"]:
                if ref == m:
                    continue
                arr = bucket[m] if ref is None else bucket[m] - bucket[ref]
                lo, hi = np.nanquantile(arr, [0.025, 0.975])
                boot.append(dict(group=g, method=m, reference=ref or "absolute", low=lo, high=hi))
    pd.DataFrame(boot).to_csv(OUT / "tv_bootstrap.csv", index=False)


def run_paths():
    """Compare first-draw survival, bounded retries and spread distribution errors."""
    OUT.mkdir(exist_ok=True, parents=True)
    packs = {}
    for m in MODES:
        with np.load(ROOT / m / "cm_rollouts.npz") as z:
            packs[m] = dict(z)
        for k in ("origin", "real_events", "real_books", "day", "path"):
            np.testing.assert_array_equal(packs[m][k], packs["ddpm"][k])
    shared = np.logical_and.reduce([packs[m]["valid"] for m in MODES[1:]])
    rows = []
    overview = []
    perpath = []
    for m in MODES:
        p = packs[m]
        nb = len(p["path"]) // len(p["day"])
        truth = np.repeat(p["real_books"][:, 100:], nb, axis=0)
        original = np.repeat(p["real_books"][:, 99, 0], nb)
        real = truth[:, :, 2] - truth[:, :, 1]
        synth = p["books"][:, :, 2] - p["books"][:, :, 1]
        strict = np.logical_and.accumulate(p["first"] == 0, axis=1)
        v = p["valid"]
        n = len(v)
        if np.any(np.diff(v.astype(int), axis=1) > 0):
            raise ValueError("A terminated path cannot resume")
        horizon = v.shape[1]
        for h in sorted({2**i for i in range(horizon.bit_length())} | {horizon}):
            i = h - 1
            for group, take in [("self", v[:, i]), ("flow_common", shared[:, i])]:
                if group == "flow_common" and m == "ddpm":
                    continue
                a = real[take, i]
                b = synth[take, i]
                rows.append(
                    dict(
                        method=m,
                        group=group,
                        horizon=h,
                        matched=int(take.sum()),
                        survival=v[:, i].mean(),
                        strict=strict[:, i].mean(),
                        w1=wasserstein_distance(a, b) if len(a) else None,
                        bias=np.mean(b - a) if len(a) else None,
                        real_mean=np.mean(a) if len(a) else None,
                        generated_mean=np.mean(b) if len(a) else None,
                    )
                )
        for j in range(n):
            k = int(v[j].sum())
            perpath.append(
                dict(
                    method=m,
                    day=p["day"][j // nb],
                    path=p["path"][j],
                    valid_steps=k,
                    strict_steps=int(strict[j].sum()),
                    attempts=int(p["attempts"][j].sum()),
                    terminal_spread=synth[j, -1] if k == horizon else None,
                )
            )
        done = v[:, -1]
        overview.append(
            dict(
                method=m,
                paths=n,
                strict_complete=int(strict[:, -1].sum()),
                strict_median=np.median(strict.sum(1)),
                complete=int(done.sum()),
                median_valid_steps=np.median(v.sum(1)),
                total_draws=int(p["attempts"].sum()),
                accepted=int(v.sum()),
                invalid_draw_rate=1 - v.sum() / p["attempts"].sum(),
                matched_3_flow=int(shared[:, -1].sum()) if m != "ddpm" else None,
                median_real_s=(
                    np.median(truth[done, -1, 0] - original[done]) / 1e9 if done.any() else None
                ),
                median_gen_s=(
                    np.median(p["books"][done, -1, 0] - original[done]) / 1e9
                    if done.any()
                    else None
                ),
                max_spread=int(synth[done, -1].max()) if done.any() else None,
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "path_metrics.csv", index=False)
    pd.DataFrame(overview).to_csv(OUT / "survival.csv", index=False)
    pd.DataFrame(perpath).to_csv(OUT / "paths.csv", index=False)
    print(pd.DataFrame(overview).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["single", "paths", "all"], default="all")
    a = ap.parse_args()
    if a.stage != "paths":
        run_one()
    if a.stage != "single":
        run_paths()


if __name__ == "__main__":
    main()
