"""Offline regression tests for the calendar split and day-balanced sampler."""

import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch

from marketgen.codec import load_codec
from marketgen.market import MODES, features
from marketgen.network import EventModel
from marketgen.training import YearBatches, date_split, fit, read_day, rows, starts


def make_day(root, offset):
    day = (date(2024, 1, 1) + timedelta(days=offset)).isoformat()
    symbol = "TRXUSD_PERP"
    events = np.tile(
        [
            [1, 0, 0, 0, 0, 0, 0, 2],
            [1, 12000000, 0, 0, 0, 0, 5, 10],
            [0, 0, 1, 0, 2, 0, 0, 0],
            [0, 42000000, -2, 1, 1, -2, 0, 0],
            [0, 11000000, 0, -2, 0, 1, 0, 0],
            [0, 53000000, 0, 0, 1, 0, 0, 0],
        ],
        (4, 1),
    )
    events[:, 7] *= offset + 1
    initial = [0, 10000 + offset, 10005 + offset, 10, 50]
    books = np.cumsum(events[:, 1:6], axis=0) + initial
    path = root / f"{symbol}_{day}.npz"
    np.savez_compressed(
        path,
        day=day,
        symbol=symbol,
        tick=1,
        events=events,
        books=books,
        segments=np.arange(len(events)) // 12,
    )
    return path


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.cfg = dict(
            data=str(self.root),
            seed=127,
            train_length=5,
            batch=4,
            local=4,
            width=16,
            context=16,
            lr=0.001,
            split="date",
            updates=1,
        )

    def test_annual_date_split(self):
        for i in range(366):
            day = (date(2023, 10, 1) + timedelta(days=i)).isoformat()
            (self.root / f"TRXUSD_PERP_{day}.npz").touch()
        parts = date_split(self.root)
        self.assertEqual(list(map(len, parts)), [256, 55, 55])
        self.assertTrue(parts[0][-1].name.endswith("2024-06-12.npz"))
        self.assertTrue(parts[1][-1].name.endswith("2024-08-06.npz"))
        self.assertTrue(parts[2][-1].name.endswith("2024-09-30.npz"))

    def test_window_starts_never_cross_segment_boundaries(self):
        rng = np.random.default_rng(8)
        bounds = np.array([0, 2, 9, 14, 20])
        self.assertEqual(set(starts(bounds, 5, 200, rng)), {2, 3, 14})
        with self.assertRaises(ValueError):
            starts(bounds, 7, 1, rng)

    def test_calibration_and_volume_exclude_held_out_days(self):
        for i in range(6):
            make_day(self.root, i)
        loader = YearBatches(self.root, self.cfg, per_day=24)
        self.assertEqual(len(loader.sample["ev"]), 4 * 24)
        self.assertEqual(loader.sample["ev"][:, 7].max(), 40)
        self.assertEqual(loader.codec.adv, 4 * 12 * (1 + 2 + 3 + 4) / 4)
        with self.assertRaises(ValueError):
            loader.get(2, np.random.default_rng(1))

    def test_schedule_and_next_event_alignment(self):
        for i in range(6):
            make_day(self.root, i)
        loader = YearBatches(self.root, self.cfg, "split20", per_day=24, reuse=2)
        rng = np.random.default_rng(1)
        for _ in range(8):
            x, y = loader.get(0, rng)
            day = read_day(self.root / loader.visited[-1])
            data = rows(day, np.arange(len(day[0])))
            history = features(data["ev"], data["pre"], data["bk"], day[2])
            target = loader.codec.labels(data)
            for xx, yy in zip(x.numpy(), y.numpy()):
                self.assertTrue(
                    any(
                        np.allclose(history[k : k + 5], xx)
                        and np.allclose(target[k + 1 : k + 6], yy)
                        for k in [*range(7), *range(12, 19)]
                    )
                )
        self.assertCountEqual(loader.visited, [p.name for p in loader.paths[0]])

    def test_fit_and_reload_all_variants(self):
        for i in range(6):
            make_day(self.root, i)
        for mode in MODES:
            with self.subTest(mode=mode):
                out = self.root / mode
                step = fit(self.cfg, mode, "cpu", 24, 1, out)[0]
                self.assertGreater(step["grad_norm"], 0)
                self.assertTrue(np.isfinite(step["val"]))
                self.assertEqual(step["labels"], [4, 5, 22])
                state = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
                model = EventModel(self.cfg, mode)
                model.load_state_dict(state["weights"])
                manifest = json.loads((out / "manifest.json").read_text())
                self.assertEqual(manifest["unique_training_shards"], 1)
                self.assertEqual(load_codec(out).mode, mode)
                with self.assertRaises(FileExistsError):
                    fit(self.cfg, mode, "cpu", 24, 1, out)


if __name__ == "__main__":
    unittest.main()
