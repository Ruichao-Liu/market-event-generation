"""Regression checks for causal windows, rejection rules and evaluation denominators."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from marketgen.discriminator import roc_curve
from marketgen.evaluate import N, context
from marketgen.inference import REASONS, apply, counter
from marketgen.metrics import disc_inputs, edges, tv, tvs
from marketgen.network import EventModel
from marketgen.rollout import History, simulate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(127)

    def test_first_rejection_reason_and_unchanged_source(self):
        event = np.array(
            [
                [0, 1, 0, 0, 2, 0, 0, 0],
                [0, -1, 2, 0, 0, 0, 0, 0],
                [0, -1, 0, 0, 1, 0, 0, 0],
                [0, 0, 2, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, -2, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 2, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [1, 9, 0, 0, 0, 0, 2, 1],
            ],
            dtype=np.int64,
        )
        seen = np.ones(len(event), dtype=bool)
        seen[1] = False
        before = np.tile([1, 100, 102, 2, 3], (len(event), 1))
        original = before.copy()
        books, codes = apply(event, seen, before, tick=1, close=10)
        np.testing.assert_array_equal(before, original)
        np.testing.assert_array_equal(books[0], [2, 100, 102, 4, 3])
        np.testing.assert_array_equal(codes, np.arange(len(REASONS)))
        self.assertEqual(counter(codes), {r: 1 for r in REASONS})

    @torch.no_grad()
    def test_batched_context_matches_independent_windows(self):
        model = EventModel(dict(width=16, context=128, local=16), "flow").eval()
        x = torch.randn(1, 134, 14)
        batched = context(model, x, 7, check=True)
        x[:, 129:] *= -13
        altered = context(model, x, 7)
        torch.testing.assert_close(batched[:2], altered[:2])
        with self.assertRaises(ValueError):
            context(model, x, 6)

    @torch.no_grad()
    def test_rolling_cache_matches_fresh_encodings(self):
        model = EventModel(dict(width=32, local=8, context=48), "atom").eval()
        x = torch.randn(2, 55, 14)
        cache = History(model, x[:, :48], 2, 7)
        for t in range(48, 56):
            if t > 48:
                cache.update(x[:, t - 1].repeat_interleave(2, 0))
            actual = model.encode(x[:, t - 48 : t])[:, -1].repeat_interleave(2, 0)
            torch.testing.assert_close(actual, cache.h, atol=4e-6, rtol=2e-5)

    def test_rollout_retries_do_not_cross_midnight_or_rewrite_first_draw(self):
        cfg = dict(
            width=16,
            local=4,
            context=16,
            rollout_paths=2,
            rollout_length=3,
            retries=2,
            solver_steps=1,
        )
        model = EventModel(cfg, "flow").eval()
        state = dict(
            x=np.zeros((17, 14), dtype=np.float32),
            tick=1,
            close=10,
            pre=np.tile([1, 100, 102, 3, 3], (17, 1)),
        )
        # Path 0 first proposes a negative gap then succeeds. Path 1 exits on day end.
        # On the next event path 0 exhausts its budget without a valid proposal.
        gaps = iter([[-1, 9], [1], [-1], [-1]])

        def scripted(model, codec, h, before, tick, close, steps):
            ev = np.zeros((len(h), 8), dtype=np.int64)
            ev[:, 1] = next(gaps)
            ev[:, 4] = 1
            books, codes = apply(ev, np.ones(len(ev), bool), before, tick, close)
            return ev, books, codes, None, None

        result, reasons = simulate(model, None, state, np.array([16]), cfg, "cpu", scripted)
        np.testing.assert_array_equal(result["first"], [[2, 2, -1], [7, -1, -1]])
        np.testing.assert_array_equal(result["attempts"], [[2, 2, 0], [1, 0, 0]])
        np.testing.assert_array_equal(
            result["valid"], [[True, False, False], [False, False, False]]
        )
        np.testing.assert_array_equal(result["books"][0, 0], [2, 100, 102, 4, 3])
        self.assertEqual(reasons["negative_time"], 3)
        self.assertEqual(reasons["end"], 1)

    def test_total_variation_treats_invalid_as_a_separate_outcome(self):
        self.assertEqual(tv(np.array([0.0, 0.0]), np.array([0.0, np.nan]), np.array([0.5])), 0.5)
        self.assertIsNone(tv(np.array([]), np.array([0.0]), np.array([0.5])))

    def test_atomic_bins_and_conditional_margins(self):
        bins = edges(SimpleNamespace(margins=[np.arange(-50.0, 51.0)] * 7))
        for position in (0.0, 0.5, 1.0):
            self.assertEqual(tv(np.array([position]), np.array([position + 1e-9]), bins[5]), 1.0)
        # Each row has a different event type. Perturb inactive coordinates only.
        r = dict(
            real=np.array([[0], [1]]),
            fake=np.array([[0], [1]]),
            actual=np.zeros((2, 7)),
            generated=np.zeros((2, 7)),
        )
        r["generated"][0, 5:] = 999
        r["generated"][1, 1:5] = 999
        scores = tvs(r, np.ones(2, bool), bins)
        self.assertEqual(len(scores), 8)
        self.assertEqual(sum(scores.values()), 0.0)

    def test_classifier_history_stops_before_the_target_and_resets_per_block(self):
        r = dict(
            history=np.arange(2 * (N + 32)).reshape(2, N + 32, 1),
            code=np.zeros(2 * N),
            true_x=np.ones((2 * N, 14)),
            candidate=np.zeros((2 * N, 14)),
        )
        keep = np.zeros(2 * N, bool)
        keep[[N - 1, N]] = True
        r["code"][N] = 2
        history, generated, observed = disc_inputs(r, keep, fail=True)
        np.testing.assert_array_equal(history[0, :, 0], np.arange(N - 1, N + 31))
        np.testing.assert_array_equal(history[1, :, 0], np.arange(N + 32, N + 64))
        np.testing.assert_array_equal(generated[:, -1], [0, 1])
        np.testing.assert_array_equal(observed[:, -1], [0, 0])
        with self.assertRaises(ValueError):
            disc_inputs(r, keep, fail=False)

    def test_roc_ties_and_score_orientation(self):
        self.assertEqual(roc_curve([0.4, 0.5], [0.4, 0.5])[2], 0.5)
        self.assertEqual(roc_curve([0.8, 0.95], [0.4, 0.5])[2], 1.0)
        self.assertEqual(roc_curve([0.4, 0.5], [0.8, 0.95])[2], 0.0)


if __name__ == "__main__":
    unittest.main()
