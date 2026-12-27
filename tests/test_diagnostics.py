"""Small tests of the matched sampler diagnostics and archive checks."""

import unittest

import numpy as np

from marketgen.noise import ASK, BINS, Trace, blocks, mass
from marketgen.verify import replay


class DiagnosticTests(unittest.TestCase):
    def test_exact_eight_sigma_is_inside(self):
        y = mass(np.array([-9, -8, 0, 8, 9], dtype=float))
        self.assertEqual(len(y), BINS + 2)
        self.assertAlmostEqual(y.sum(), 1)
        self.assertAlmostEqual(y[0] + y[-1], 0.4)

    def test_inactive_fields_do_not_count_as_quotes(self):
        t = Trace(np.array([True, False, True]))
        obs = np.zeros((3, 7))
        obs[:, ASK] = [10, 11, 1]
        t.append(obs)
        self.assertAlmostEqual(t.overflow[0], 0.5)

    def test_sample_blocks_preserve_contiguous_histories(self):
        chunks = list(blocks([0, 19, 42], 6, 2, 9, np.random.default_rng(9)))
        seq = np.concatenate(chunks)
        self.assertEqual(len(seq), 18)
        self.assertEqual(len(np.unique(seq)), 18)
        for chunk in chunks:
            self.assertTrue((np.diff(chunk) == 1).all())
            self.assertTrue(chunk[0] >= 6 and (chunk[-1] < 19 or chunk[0] >= 25))

    def test_replay_does_not_allow_restart_after_failure(self):
        z = {"valid": np.zeros((110, 512), bool)}
        z["valid"][0, 2] = True
        with self.assertRaisesRegex(ValueError, "restarts"):
            replay(z, "test")


if __name__ == "__main__":
    unittest.main()
