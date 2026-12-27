"""Offline fixtures for archive integrity, ordering, segmentation and replay."""

import datetime as dt
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from marketgen import fetch
from marketgen.audit import check_shard
from marketgen.prepare import DAY, EPOCH, SCALE, STALE_MS, convert, integer, save_npz

DAY_NAME = "2024-02-29"
MIDNIGHT = (dt.date.fromisoformat(DAY_NAME) - EPOCH).days * DAY
NS_PER_MS = 1_000_000


def quote(ms, source_id, bid=10000, ask=10002, bid_qty=20, ask_qty=30):
    return [MIDNIGHT + ms, source_id, bid, ask, bid_qty, ask_qty]


def trade(ms, source_id, price=10001, qty=5, maker=0):
    return [MIDNIGHT + ms, source_id, price, qty, maker]


def replay(quotes, trades):
    return convert(np.asarray(quotes, dtype=np.int64), np.asarray(trades, dtype=np.int64), DAY_NAME)


class CoinMarketReplay(unittest.TestCase):
    def test_same_ms_multiple_trades_before_quotes(self):
        # Reversed rows and same-time IDs force stable within-stream reordering.
        quotes = [
            quote(5, 102, 10001, 10004, 17, 24),
            quote(1, 100),
            quote(5, 101, 10001, 10003, 19, 23),
        ]
        trades = [trade(5, 9, 10002, 2, 1), trade(1, 7), trade(5, 8, 10000, 4), trade(8, 10, 10003)]
        data, audit, gaps = replay(quotes, trades)
        self.assertEqual(gaps, [])
        self.assertEqual(audit["before_first"], 1)
        self.assertEqual(audit["unpaired_trades"], 1)
        self.assertEqual(audit["trades_same_ms_as_quote"], 3)
        self.assertEqual(audit["q_time_reversals"], 1)
        self.assertEqual(audit["t_time_reversals"], 1)
        self.assertEqual(audit["zero_dt"], 3)
        np.testing.assert_array_equal(data["source_id"], [8, 9, 101, 102, 10])
        np.testing.assert_array_equal(data["buyer_maker"], [0, 1, -1, -1, 0])
        np.testing.assert_array_equal(
            data["events"],
            [
                [1, 4 * NS_PER_MS, 0, 0, 0, 0, 0, 4],
                [1, 0, 0, 0, 0, 0, 2, 2],
                [0, 0, 1, 1, -1, -7, 0, 0],
                [0, 0, 0, 1, -2, 1, 0, 0],
                [1, 3 * NS_PER_MS, 0, 0, 0, 0, 2, 5],
            ],
        )
        np.testing.assert_array_equal(data["books"][:, 0], np.array([5, 5, 5, 5, 8]) * NS_PER_MS)
        np.testing.assert_array_equal(data["books"][-1, 1:], [10001, 10004, 17, 24])
        self.assertEqual(data["tick"], 1)
        self.assertEqual(data["close"], DAY * NS_PER_MS)

    def test_only_four_price_size_fields_define_quote_changes(self):
        quotes = [
            quote(0, 10),
            quote(1, 11),
            quote(2, 12, bid=9999),
            quote(3, 13, bid=9999, ask=10003),
            quote(4, 14, 9999, 10003, 10, 30),
            quote(5, 15, 9999, 10003, 10, 31),
            quote(5, 15, 9999, 10003, 10, 31),
        ]
        data, audit, _ = replay(quotes, [trade(7, 8), trade(7, 8)])
        self.assertEqual(audit["q_duplicates"], 1)
        self.assertEqual(audit["t_duplicates"], 1)
        self.assertEqual(audit["flat_quotes"], 1)
        self.assertEqual(audit["quotes"], 4)
        self.assertEqual(audit["trades"], 1)
        np.testing.assert_array_equal(data["source_id"], [12, 13, 14, 15, 8])
        np.testing.assert_array_equal(data["events"][:4, 2:6], np.diag([-1, 1, -10, 1]))
        self.assertEqual(data["events"][0, 1], 2 * NS_PER_MS)

    def test_bad_then_stale_requires_fresh_anchors(self):
        resume = STALE_MS + 25
        q = [
            quote(0, 10),
            quote(5, 11, bid_qty=0),
            quote(7, 12, ask=9999),
            quote(10, 13, bid=9999),
            quote(20, 14, bid=9999),
            quote(resume, 15, bid=9999),
        ]
        t = [
            trade(stamp, i + 100)
            for i, stamp in enumerate(
                [1, 6, 9, 10, 11, 21, STALE_MS + 20, STALE_MS + 21, resume, resume + 1]
            )
        ]
        data, audit, _ = replay(q, t)
        self.assertEqual(audit["anchors"], 3)
        self.assertEqual(audit["bad_quotes"], 2)
        self.assertEqual(audit["flat_quotes"], 1)
        self.assertEqual(audit["gaps_over_5min"], 1)
        self.assertEqual(audit["unpaired_trades"], 5)
        np.testing.assert_array_equal(data["source_id"], [100, 104, 105, 106, 109])
        np.testing.assert_array_equal(data["segments"], [0, 1, 1, 1, 2])
        np.testing.assert_array_equal(
            data["events"][:, 1], np.array([1, 1, 10, STALE_MS - 1, 1]) * NS_PER_MS
        )

    def test_flat_quote_refreshes_age_without_emitting_event(self):
        # The trade is within the fresh quote threshold even though there has
        # been no change in the retained market state for more than five minutes.
        q = [quote(0, 1), quote(20, 2)]
        t = [trade(11, 8), trade(STALE_MS + 20, 9)]
        data, audit, _ = replay(q, t)
        self.assertEqual(audit["unpaired_trades"], 0)
        np.testing.assert_array_equal(data["source_id"], [8, 9])
        self.assertEqual(data["events"][1, 1], (STALE_MS + 9) * NS_PER_MS)

    def test_gap_between_individual_trades_in_same_millisecond(self):
        q = [quote(0, 10), quote(7, 11, bid_qty=12)]
        t = [trade(1, 101), trade(7, 102), trade(7, 106), trade(7, 107), trade(8, 108)]
        data, stats, gaps = replay(q, t)
        self.assertEqual(stats["id_jumps"], 1)
        self.assertEqual(stats["skipped_ids"], 3)
        self.assertEqual((gaps[0]["prev_id"], gaps[0]["next_id"]), (102, 106))
        np.testing.assert_array_equal(data["source_id"], [101, 102, 106, 107, 11, 108])
        np.testing.assert_array_equal(
            np.diff(data["segments"]) > 0, [False, True, False, False, False]
        )

    def test_gap_after_last_paired_event_does_not_cut_history(self):
        data, audit, _ = replay([quote(0, 1)], [trade(1, 2), trade(2, 3), trade(STALE_MS + 1, 5)])
        self.assertEqual(audit["id_jumps"], 1)
        self.assertEqual(audit["unpaired_trades"], 1)
        np.testing.assert_array_equal(data["segments"], [0, 0])

    def test_off_grid_conflicting_reversed_and_wrong_day(self):
        np.testing.assert_array_equal(integer(pd.Series([0.1, 0.10001]), SCALE), [10000, 10001])
        for price in [0.100005, float("nan"), float("inf")]:
            with (
                self.subTest(price=price),
                np.errstate(invalid="ignore"),
                self.assertRaises(ValueError),
            ):
                integer(pd.Series([price]), SCALE)
        for q, t in [
            ([quote(0, 10), quote(0, 10, bid=9999)], [trade(2, 7)]),
            ([quote(0, 10), quote(1, 11), quote(2, 10, bid=9999)], [trade(3, 7)]),
            ([quote(0, 10)], [trade(2, 7), trade(2, 7, qty=8)]),
            ([quote(0, 10)], [trade(2, 7), trade(3, 6)]),
            ([quote(0, 10)], [trade(2, 7, qty=0)]),
            ([quote(0, 10)], [trade(DAY, 7)]),
            ([quote(-1, 10)], [trade(2, 7)]),
        ]:
            with self.subTest(quotes=q, trades=t), self.assertRaises(ValueError):
                replay(q, t)


class ArchiveVerification(unittest.TestCase):
    def test_pinned_inventory(self):
        entries = fetch.manifest()
        self.assertEqual(len(entries), 25)
        self.assertEqual(int(entries["trades", fetch.GAP_DAY]["rows"]), 29737)
        self.assertEqual(
            sum(int(row["rows"]) for (k, date), row in entries.items() if date in fetch.MONTHS),
            84_267_433 + 4_877_949,
        )

    def test_missing_or_duplicate_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            source = fetch.MANIFEST.read_text(encoding="utf-8").splitlines()
            manifest = Path(root) / "revisions.csv"
            with patch.object(fetch, "MANIFEST", manifest):
                for lines in [source[:-1], source[:-1] + [source[1]]]:
                    manifest.write_text("\n".join(lines), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Expected 24"):
                        fetch.manifest()

    def test_resume_and_reuse(self):
        content = b"verified archive bytes"
        digest = hashlib.sha256(content).hexdigest()
        entry = {"sha256": digest, "bytes": str(len(content))}
        with tempfile.TemporaryDirectory() as root, patch.object(fetch, "ROOT", Path(root)):
            path, url = fetch.source("trades", "2024-02")
            path.with_suffix(".zip.part").write_bytes(content[:4])
            checksum = io.BytesIO(f"{digest} *{path.name}".encode())
            response = io.BytesIO(content[4:])
            response.status = 206
            response.headers = {"Content-Range": f"bytes 4-{len(content)-1}/{len(content)}"}
            with patch.object(
                fetch.urllib.request, "urlopen", side_effect=[checksum, response]
            ) as remote:
                fetch.fetch("trades", "2024-02", entry)
                self.assertEqual(remote.call_args_list[0].args[0], url + ".CHECKSUM")
                self.assertEqual(remote.call_args_list[1].args[0].get_header("Range"), "bytes=4-")
                self.assertEqual(path.read_bytes(), content)
                self.assertFalse(path.with_suffix(".zip.part").exists())
                fetch.fetch("trades", "2024-02", entry)
                self.assertEqual(remote.call_count, 2)

    def test_reject_changed_revision_and_bad_filename(self):
        with tempfile.TemporaryDirectory() as root, patch.object(fetch, "ROOT", Path(root)):
            path, _ = fetch.source("trades", fetch.GAP_DAY)
            digest = "a" * 64
            sidecar = path.with_suffix(".zip.CHECKSUM")
            sidecar.write_text(f"{digest} wrong.zip")
            with self.assertRaises(ValueError):
                fetch.digest(path)
            sidecar.write_text(f"{digest} {path.name}")
            with self.assertRaisesRegex(RuntimeError, "pinned revision"):
                fetch.fetch("trades", fetch.GAP_DAY, {"sha256": "b" * 64, "bytes": "42"})
            self.assertFalse(path.exists())

    def test_replay_check_rejects_state_corruption(self):
        arrays, stats, _ = replay([quote(0, 10), quote(2, 11, bid=9999)], [trade(1, 7)])
        with tempfile.TemporaryDirectory() as root, patch("marketgen.audit.OUT", Path(root)):
            file = Path(root) / "day.npz"
            save_npz(file, arrays)
            row = pd.Series({**stats, "file": file.name, "hash": fetch.sha(file)})
            self.assertTrue(check_shard(row))
            arrays["books"][-1, 1] -= 1
            save_npz(file, arrays)
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                check_shard(row)
            row["hash"] = fetch.sha(file)
            with self.assertRaisesRegex(ValueError, "Replay"):
                check_shard(row)


if __name__ == "__main__":
    unittest.main()
