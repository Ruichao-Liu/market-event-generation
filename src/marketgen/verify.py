"""Validate the annual experiment's model lineage, paired examples and event replay."""

import json
from collections import Counter

import numpy as np
import pandas as pd

from .codec import fields
from .evaluate import CLOSE, MODES, OUT, ROOT, load_model
from .fetch import sha
from .inference import apply


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(z, mode):
    """Validate every accepted event from the actual final observed book."""
    valid = z["valid"]
    require(valid.shape == (110, 512), f"Unexpected path shape for {mode}")
    require((np.diff(valid.astype(int), axis=1) <= 0).all(), f"Path restarts for {mode}")
    before = np.concatenate(
        (np.repeat(z["real_books"][:, 99:100], 2, axis=0), z["books"][:, :-1]), axis=1
    )
    post, code = apply(z["events"][valid], np.ones(int(valid.sum()), bool), before[valid], 1, CLOSE)
    require(not code.any(), f"Invalid accepted event for {mode}")
    np.testing.assert_array_equal(post, z["books"][valid])


def main():
    summary = pd.read_csv(OUT / "one_step.csv").set_index("method")
    paths = pd.read_csv(OUT / "survival.csv").set_index("method")
    noise = json.loads((OUT / "noise/metadata.json").read_text())
    require(noise["n"] == 14080 and noise["days"] == 55, "Sampler diagnostic coverage mismatch")
    require(set(summary.index) == set(paths.index) == set(MODES), "Missing model results")
    paired = {}
    for m in MODES:
        d = ROOT / m
        _, _, r, best = load_model(d)
        order = r["training_shard_order"]
        require(
            Counter(order) == Counter(r["files"][0] * 2), f"Unexpected training schedule for {m}"
        )
        names = sum(r["files"], [])
        require(
            len(set(names)) == 366 and sorted(names) == names, "Date leakage or incomplete split"
        )
        for key, value in [
            ("order", order),
            ("shards", names),
            ("calibration", sha(d / "codec_sample.npz")),
        ]:
            require(paired.setdefault(key, value) == value, f"Mismatched {key} for {m}")
        meta = json.loads((d / "evaluation.json").read_text())
        checkpoint = sha(d / "best.pt")
        require(
            meta["checkpoint"] == checkpoint and meta["step"] == best, f"Stale evaluation of {m}"
        )
        if m in ("ddpm", "flow"):
            require(
                noise["weights"][m]["sha256"] == checkpoint,
                "Sampler diagnostics used a different checkpoint",
            )
        for j in (1, 2):
            with np.load(d / f"one_{j}.npz") as z:
                for key in ("real", "day", "start", "pre"):
                    np.testing.assert_array_equal(paired.setdefault((j, key), z[key]), z[key])
                require(z["real"].shape == (110, 256, 8), "Single-step coverage mismatch")
                ok = z["code"] == 0
                ev = z["fake"][ok]
                require(np.all(ev[:, 1] % 1_000_000 == 0), "Off-grid timestamps")
                np.testing.assert_array_equal(
                    fields(z["cls"].ravel(), m)[0], z["fake"][..., 0].ravel()
                )
                _, code = apply(ev, np.ones(len(ev), bool), z["pre"][ok], 1, CLOSE)
                require(not code.any(), f"Invalid first draw accepted for {m}")
                if j == 2:
                    require(summary.loc[m, "valid_n"] == ok.sum(), f"Wrong validity count for {m}")
        with np.load(d / "cm_rollouts.npz") as z:
            for key in ("day", "path", "origin", "real_books", "real_events"):
                np.testing.assert_array_equal(paired.setdefault(key, z[key]), z[key])
            require(len(set(z["day"])) == 55, "Missing rollout dates")
            replay(z, m)
            done = z["valid"][:, -1].sum()
            require(paths.loc[m, "complete"] == done, f"Wrong completion count for {m}")
            print(f"{m} | checkpoint {best} | {done}/110 rollouts complete")
    print("Verified all four fits, paired histories, sampler inputs and 440 rollouts.")


if __name__ == "__main__":
    main()
