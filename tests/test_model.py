"""Small, deterministic checks for the encoder, event transforms and samplers."""

import unittest

import numpy as np
import torch
from scipy.special import ndtri

from marketgen.codec import FourCodec, fields, targets
from marketgen.market import MODES, actions
from marketgen.network import EventModel
from marketgen.solver import draw


def sample():
    """A calibration set containing trades and quotes, with and without ties."""
    ev = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 2],
            [1, 12000000, 0, 0, 0, 0, 4, 10],
            [0, 0, 1, 0, 20, 0, 0, 0],
            [0, 42000000, -2, 1, 11, -6, 0, 0],
            [0, 11000000, 0, -2, 4, 9, 0, 0],
            [0, 53000000, 0, 0, 1, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    pre = np.tile([50000000, 10001, 10005, 25, 41], (len(ev), 1))
    return dict(ev=ev, pre=pre, bk=pre + ev[:, 1:6], adv=500.0)


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(127)
        self.cfg = dict(width=16, local=8, context=48)

    @torch.no_grad()
    def test_no_lookahead_and_exact_context(self):
        model = EventModel(self.cfg, "flow").eval()
        x = torch.randn(2, 270, 14)
        h = model.encode(x, blocked=True)
        changed = x.clone()
        changed[:, 130:] *= -5
        torch.testing.assert_close(h[:, :130], model.encode(changed)[:, :130])
        for t in (48, 127, 129, 258):
            ref = model.encode(x[:, t - 48 : t])[:, -1]
            torch.testing.assert_close(h[:, t - 1], ref, rtol=2e-5, atol=4e-6)

    @torch.no_grad()
    def test_cached_context_matches_full_pass(self):
        model = EventModel(self.cfg, "atom").eval()
        x = torch.randn(2, 56, 14)
        h, cache = model.prefill(x[:, :48])
        for t in range(48, 57):
            if t > 48:
                h, cache = model.step(x[:, t - 1], cache)
            ref = model.encode(x[:, t - 48 : t])[:, -1]
            torch.testing.assert_close(h, ref, rtol=2e-5, atol=4e-6)

    def test_codec_round_trip(self):
        s = sample()
        for mode in MODES:
            with self.subTest(mode=mode):
                codec = FourCodec(s, mode)
                y = codec.labels(s)
                k = y[:, 0].astype(int)
                z = y[:, 1:8]
                if mode == "atom":
                    z = ndtri((z + y[:, 15:] * 0.5).clip(1e-5, 1 - 1e-5))
                e, ok = codec.decode(k, z, s["pre"], 1)
                self.assertTrue(ok.all())
                np.testing.assert_array_equal(s["ev"], e)

    def test_all_twenty_classes_and_masks(self):
        events = np.array(
            [[0, t, b, a, 3, 7, 0, 0] for b in [-1, 0, 1] for a in [-1, 0, 1] for t in [0, 1000000]]
            + [[1, 0, 0, 0, 0, 0, 0, 1], [1, 1000000, 0, 0, 0, 0, 0, 1]]
        )
        k = actions(events, "split20")
        np.testing.assert_array_equal(np.sort(k), np.arange(20))
        trade, mask = fields(k, "split20")
        np.testing.assert_array_equal(mask[:, 0], events[:, 1] > 0)
        np.testing.assert_array_equal(mask[:, 1:3], events[:, 2:4] != 0)
        np.testing.assert_array_equal(mask[:, 5], trade)
        self.assertFalse(mask[trade, 1:5].any())

    def test_targets_use_native_units(self):
        s = sample()
        values = targets(s["ev"], s["pre"], s["bk"], s["adv"])
        self.assertAlmostEqual(values[3, 4], 0.07)
        self.assertAlmostEqual(values[1, 5], 1.0)
        self.assertAlmostEqual(values[4, 0], 0.011)
        self.assertAlmostEqual(values[2, 1], 100 / 10001)
        self.assertAlmostEqual(values[0, 6], 2 / 500)

    def test_nonfinite_samples_rejected_before_inverse_cdf(self):
        s = sample()
        z = np.zeros((len(s["pre"]), 7))
        z[1, 5] = np.nan
        z[-1, 0] = np.inf
        for mode in MODES:
            codec = FourCodec(s, mode)
            _, good = codec.decode(actions(s["ev"], mode), z, s["pre"], 1)
            np.testing.assert_array_equal(good, np.isfinite(z).all(1))

    def test_heun_mask_and_constant_velocity(self):
        class Constant:
            mode = "flow"

            def head(self, x, t, h, k):
                return h

        z = torch.full((8, 7), 0.33)
        mask = torch.ones_like(z)
        mask[:, 0] = 0
        h = torch.ones_like(z) * 0.25
        trace = []
        y = draw(Constant(), h, None, mask, noise=z, trace=trace)
        self.assertEqual(len(trace), 100)
        # The finite initial and final noise scales affect the analytic endpoint.
        expected = (z * (1 + 0.002) * 80 / 81 + h * (80 - 0.002) / 81) * mask
        torch.testing.assert_close(y, expected, atol=2e-5, rtol=1e-4)
        self.assertFalse(y[:, 0].any())

    def test_ddim_deterministic_masked_trajectory(self):
        model = EventModel(self.cfg, "ddpm").eval()
        h = torch.randn(2, self.cfg["width"])
        k = torch.tensor([0, 1])
        mask = torch.tensor(fields(k.numpy(), "ddpm")[1], dtype=torch.float32)
        noise = torch.randn_like(mask)
        trace = []
        x = draw(model, h, k, mask, steps=5, noise=noise, trace=trace)
        y = draw(model, h, k, mask, steps=5, noise=noise)
        self.assertEqual(len(trace), 6)
        torch.testing.assert_close(x, y)
        self.assertFalse(np.any(np.stack(trace)[:, mask.numpy() == 0]))


if __name__ == "__main__":
    unittest.main()
