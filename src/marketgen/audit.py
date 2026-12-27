"""Re-check the 366 daily shards, source checksums and trading-hour coverage."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import GAP_DAY, MONTHS, SYMBOL, TYPES, digest, manifest, sha, source, verify
from .prepare import DAY, OUT, SCALE

REPORT = Path("reports/cm_year")


def check_shard(r) -> bool:
    """Validate metadata, timestamps, source order and book changes inside segments."""
    f = OUT / r.file
    if sha(f) != r.hash:
        raise ValueError("Digest mismatch for " + str(f))
    with np.load(f, allow_pickle=False) as z:
        if (
            str(z["day"]) != r.day
            or str(z["symbol"]) != SYMBOL
            or int(z["price_scale"]) != SCALE
            or int(z["tick"]) != 1
        ):
            raise ValueError("Bad metadata " + r.file)
        b, e, s, source_ids, maker = [
            z[k] for k in ("books", "events", "segments", "source_id", "buyer_maker")
        ]
    trade = e[:, 0] == 1
    same = s[1:] == s[:-1]
    if not (
        len(b) == len(e) == len(s) == len(maker) == len(source_ids) == r.events
        and trade.sum() == r.trades
        and np.isin(e[:, 0], [0, 1]).all()
        and np.all(b[:, 1] > 0)
        and np.all(b[:, 1] < b[:, 2])
        and np.all(b[:, 3:] > 0)
        and np.all(e[:, 1] >= 0)
        and np.all(b[:, 0] % 1000000 == 0)
        and np.all((b[:, 0] < DAY * 1000000) & (b[:, 0] >= 0))
        and np.all(np.diff(b[:, 0]) >= 0)
        and np.all(np.diff(s) >= 0)
        and np.all(np.diff(b, axis=0)[same] == e[1:, 1:6][same])
        and np.all(e[trade, 2:6] == 0)
        and np.all(e[trade, 7] > 0)
        and np.all(b[trade, 1] + e[trade, 6] > 0)
        and np.all(e[~trade, 6:] == 0)
        and np.all(np.any(e[~trade, 2:6] != 0, axis=1))
        and np.all(maker[~trade] == -1)
        and np.all(np.isin(maker[trade], [0, 1]))
        and np.all(np.diff(source_ids[~trade]) > 0)
        and np.all(np.diff(source_ids[trade]) > 0)
        and np.all(np.diff(source_ids[trade])[np.diff(s[trade]) == 0] == 1)
    ):
        raise ValueError("Replay or continuity failure " + r.file)
    return True


def audit() -> dict:
    """Require complete daily and hourly coverage across both streams."""
    REPORT.mkdir(parents=True, exist_ok=True)
    data = [json.loads((OUT / (m + ".json")).read_text()) for m in MONTHS]
    d = pd.DataFrame([day for m in data for day in m["days"]])
    src = pd.DataFrame([s for m in data for s in m["sources"]])
    gaps = pd.DataFrame([g for m in data for g in m["gaps"]])
    dates = pd.date_range("2023-10-01", "2024-09-30").strftime("%Y-%m-%d").tolist()
    filenames = [f"{SYMBOL}_{day}.npz" for day in dates]
    if (
        d.day.tolist() != dates
        or d.file.tolist() != filenames
        or sorted(p.name for p in OUT.glob("*.npz")) != filenames
    ):
        raise ValueError("Unexpected or missing UTC dates")
    if not ((d.quote_hours == 24) & (d.trade_hours == 24)).all():
        raise ValueError("An hour is missing from at least one UTC day")
    pins = manifest()
    revisions = [(k, m) for m in MONTHS for k in TYPES]
    if src.name.tolist() != [pins[key]["name"] for key in revisions]:
        raise ValueError("Missing or out-of-order source files")
    for key, row in zip(revisions, src.itertuples()):
        entry = pins[key]
        verify(source(*key)[0], entry)
        if (
            row.sha256 != entry["sha256"]
            or row.bytes != int(entry["bytes"])
            or row.rows != int(entry["rows"])
            or row.url != entry["url"]
        ):
            raise ValueError(f"Source metadata mismatch for {row.name}")
    if src.rows.sum() != d.raw_quotes.sum() + d.raw_trades.sum():
        raise ValueError("Source count mismatch")
    if np.any(d.first_id.values[1:] != d.last_id.values[:-1] + 1):
        raise ValueError("Between-day ID jump")
    # Compare the full separate daily archive against the monthly rows around each discontinuity.
    if len(gaps) != 5 or set(gaps.day) != {GAP_DAY} or d.id_jumps.sum() != len(gaps):
        raise ValueError("Unexpected trade ID gaps for the pinned archives")
    for day in gaps.day.unique():
        p, url = source("trades", day)
        verify(p, pins["trades", day])
        a = pd.read_csv(p)
        b = pd.read_csv(source("trades", day[:7])[0])
        b = b[b.time // DAY == pd.Timestamp(day).value // 1_000_000 // DAY].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        prev = np.flatnonzero(np.diff(a.id.to_numpy()) != 1)
        actual = np.column_stack(
            [a.id.iloc[prev], a.id.iloc[prev + 1], a.time.iloc[prev], a.time.iloc[prev + 1]]
        )
        records = gaps.loc[gaps.day == day, ["prev_id", "next_id", "prev_ms", "next_ms"]]
        if len(a) != int(pins["trades", day]["rows"]) or not np.array_equal(
            actual, records.to_numpy()
        ):
            raise ValueError(f"Trade gap reconciliation failed on {day}")
        gaps.loc[gaps.day == day, "archive_rows_matched"] = len(a)
        gaps.loc[gaps.day == day, "daily_sha256"] = digest(p)
        gaps.loc[gaps.day == day, "daily_url"] = url
    for row in d.itertuples():
        check_shard(row)
    d.insert(
        1, "split", np.where(d.index < 256, "train", np.where(d.index < 311, "validation", "test"))
    )
    d.to_csv(REPORT / "daily_audit.csv", index=False)
    src.to_csv(REPORT / "sources.csv", index=False)
    gaps.to_csv(REPORT / "trade_id_gaps.csv", index=False)
    splits = []
    for tag, g in d.groupby("split", sort=False):
        splits.append(
            dict(
                split=tag,
                start=g.day.iloc[0],
                end=g.day.iloc[-1],
                days=len(g),
                events=int(g.events.sum()),
                trades=int(g.trades.sum()),
                quotes=int(g.quotes.sum()),
                windows=int(g.windows_10240_512.sum()),
            )
        )
    sums = (
        "raw_trades raw_quotes events trades quotes zero_dt trades_same_ms_as_quote "
        "quote_hours trade_hours segments anchors flat_quotes bad_quotes unpaired_trades "
        "before_first gaps_over_5min q_time_reversals t_time_reversals q_id_reversals "
        "id_jumps skipped_ids q_duplicates t_duplicates windows_10240_512"
    )
    summary = {k: int(d[k].sum()) for k in sums.split()}
    for k in ["quote", "trade"]:
        summary[k + "_longest_gap_ms"] = int(
            max(
                d[k + "_max_gap_ms"].max(),
                (DAY - d[k + "_last_ms"].values[:-1] + d[k + "_first_ms"].values[1:]).max(),
            )
        )
    summary.update(
        symbol=SYMBOL,
        days=len(d),
        first=dates[0],
        last=dates[-1],
        checked_archives=len(src),
        checked_daily_archives=len(gaps.day.unique()),
        checked_shards=len(d),
        price_scale=SCALE,
        days_with_tick_1=int((d.gcd_move == 1).sum()),
        days_both_all_hours=int(((d.quote_hours == 24) & (d.trade_hours == 24)).sum()),
        days_context_10240_plus_512=int((d.windows_10240_512 > 0).sum()),
        raw_bytes=int(src.bytes.sum()),
        npz_bytes=int(d.bytes.sum()),
        splits=splits,
    )
    (REPORT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    audit()
