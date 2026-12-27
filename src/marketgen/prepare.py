"""Convert COIN-M bookTicker and individual trades into checked UTC day shards."""

import argparse
import calendar
import datetime as dt
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import MONTHS, SYMBOL, TYPES, manifest, sha, source, verify

OUT = Path("data/cm_year")
SCALE = 100000
DAY = 86_400_000
STALE_MS = 300_000
EPOCH = dt.date(1970, 1, 1)


def integer(x, scale=1):
    z = x.to_numpy() * scale
    if not np.all(np.isfinite(z) & (np.abs(z - np.rint(z)) < 1e-6) & (np.abs(z) < 2**62)):
        raise ValueError("Off-grid, missing or out-of-range field")
    return np.rint(z).astype("int64")


def read(kind: str, month: str):
    """Decode archive rows in batches and retain the day boundary between batches."""
    path, url = source(kind, month)
    entry = manifest()[kind, month]
    verify(path, entry)
    checksum = entry["sha256"]
    meta = dict(name=path.name, sha256=checksum, bytes=path.stat().st_size, url=url, rows=0)
    parts = defaultdict(list)
    isq = kind == "bookTicker"
    for frame in pd.read_csv(path, chunksize=250000):
        if isq:
            a = np.column_stack(
                (
                    integer(frame.transaction_time),
                    integer(frame.update_id),
                    integer(frame.best_bid_price, SCALE),
                    integer(frame.best_ask_price, SCALE),
                    integer(frame.best_bid_qty),
                    integer(frame.best_ask_qty),
                )
            )
        else:
            if frame.is_buyer_maker.dtype != np.bool_:
                raise ValueError("Bad maker flag")
            a = np.column_stack(
                (
                    integer(frame.time),
                    integer(frame.id),
                    integer(frame.price, SCALE),
                    integer(frame.qty),
                    frame.is_buyer_maker.to_numpy(dtype="int64"),
                )
            )
        meta["rows"] += len(a)
        d = a[:, 0] // DAY
        cuts = np.r_[0, 1 + np.flatnonzero(np.diff(d)), len(d)]
        for lo, hi in zip(cuts, cuts[1:]):
            day = str(EPOCH + dt.timedelta(days=int(d[lo])))
            if not day.startswith(month):
                raise ValueError(f"{day} outside {month} in {path}")
            parts[day].append(a[lo:hi].copy())
    if meta["rows"] != int(entry["rows"]):
        raise ValueError(f"Unexpected row count in {path}")
    return parts, meta


def order(a: np.ndarray):
    """Remove identical source IDs and resolve ties by timestamp, then ID."""
    rev = int(np.sum(np.diff(a[:, 0]) < 0))
    if rev or (np.diff(a[:, 1]) <= 0).any():
        a = a[np.argsort(a[:, 1], kind="stable")]
    equal = np.diff(a[:, 1]) == 0
    if equal.any():
        if np.any(a[1:][equal] != a[:-1][equal]):
            raise ValueError("Conflicting source IDs")
        a = a[np.r_[True, ~equal]]
    if (np.diff(a[:, 0]) < 0).any():
        a = a[np.lexsort((a[:, 1], a[:, 0]))]
    return a, rev, int(equal.sum())


def convert(q: np.ndarray, t: np.ndarray, day: str):
    """Merge one UTC day. Trades see only strictly earlier quote timestamps."""
    stats = dict(day=day, raw_quotes=len(q), raw_trades=len(t))
    q, stats["q_time_reversals"], stats["q_duplicates"] = order(q)
    t, stats["t_time_reversals"], stats["t_duplicates"] = order(t)
    if not len(t) or not len(q):
        raise ValueError("Missing daily data " + day)
    start = (dt.date.fromisoformat(day) - EPOCH).days * DAY
    qt = q[:, 0] - start
    tt = t[:, 0] - start
    if min(qt[0], tt[0]) < 0 or max(qt[-1], tt[-1]) >= DAY:
        raise ValueError("Wrong date")
    for key, ts in [("quote", qt), ("trade", tt)]:
        stats.update(
            {
                key + "_first_ms": int(ts[0]),
                key + "_last_ms": int(ts[-1]),
                key + "_hours": int(len(np.unique(ts // 3600000))),
                key + "_max_gap_ms": int(np.diff(ts).max(initial=0)),
            }
        )
    holes = 1 + np.flatnonzero(np.diff(t[:, 1]) != 1)
    if np.any(np.diff(t[:, 1]) < 1):
        raise ValueError("Trade ID order")
    stats.update(
        first_id=int(t[0, 1]),
        last_id=int(t[-1, 1]),
        id_jumps=len(holes),
        skipped_ids=int(t[-1, 1] - t[0, 1] + 1 - len(t)),
        q_id_reversals=int((np.diff(q[:, 1]) < 0).sum()),
    )
    gaps = [
        dict(
            day=day,
            prev_id=int(t[i - 1, 1]),
            next_id=int(t[i, 1]),
            prev_ms=int(t[i - 1, 0]),
            next_ms=int(t[i, 0]),
        )
        for i in holes
    ]
    if np.any(t[:, 2:4] <= 0):
        raise ValueError("Bad trade")
    good = (q[:, 2] > 0) & (q[:, 2] < q[:, 3]) & (q[:, 4] > 0) & (q[:, 5] > 0)
    changed = np.r_[True, np.any(q[1:, 2:] != q[:-1, 2:], axis=1)]
    anchor = good & np.r_[True, ~good[:-1] | (np.diff(qt) > STALE_MS)]
    qkeep = good & (changed | anchor)
    # A trade at timestamp T sees only quotes with transaction_time strictly less than T.
    idx = np.searchsorted(qt, tt, side="left")
    same = (idx < len(qt)) & (qt[idx.clip(max=len(qt) - 1)] == tt)
    take = (idx > 0) & good[idx - 1] & ((tt - qt[idx - 1]) <= STALE_MS)
    stats.update(
        bad_quotes=int((~good).sum()),
        flat_quotes=int((good & ~qkeep).sum()),
        anchors=int(anchor.sum()),
        unpaired_trades=int((~take).sum()),
        trades_same_ms_as_quote=int(same.sum()),
        before_first=int((idx == 0).sum()),
        gaps_over_5min=int((np.diff(qt) > STALE_MS).sum()),
    )
    q0 = q[qkeep]
    t0 = t[take]
    nt = len(t0)
    # Stable merge, with each of the two streams ordered by time and its own ID.
    times = np.concatenate((tt[take], qt[qkeep]))
    perm = np.argsort(times, kind="stable")
    tr = perm < nt
    qi = (~tr).cumsum() - 1
    if qi.min() < 0:
        raise ValueError("Unanchored trade")
    anchor_flags = np.zeros(len(tr), bool)
    anchor_flags[~tr] = anchor[qkeep]
    post = np.column_stack((times[perm] * 1_000_000, q0[qi, 2:]))
    if not np.array_equal(post[tr, 1:], q[idx[take] - 1, 2:]):
        raise ValueError("Quote alignment")
    event = np.zeros((len(tr), 8), dtype="int64")
    event[:, 0] = tr
    event[1:, 1:6] = np.diff(post, axis=0)
    event[tr, 6] = t0[:, 2] - post[tr, 1]
    event[tr, 7] = t0[:, 3]
    # No sample window spans an ID discontinuity, stale quote or UTC boundary.
    barriers = anchor_flags.copy()
    # Split at the exact retained trade, including multiple trades in one millisecond.
    # Unpaired trades already precede a new anchor or the end of this day.
    if len(holes):
        mapped = np.searchsorted(np.flatnonzero(take), holes[take[holes]])
        barriers[np.flatnonzero(tr)[mapped]] = True
    segments = barriers.cumsum() - 1
    keep = ~anchor_flags
    ev = event[keep]
    bk = post[keep]
    before = post[np.flatnonzero(keep) - 1]
    if (
        not len(ev)
        or np.any(ev[:, 1] < 0)
        or not np.array_equal(before + ev[:, 1:6], bk)
        or np.any(np.all(ev[ev[:, 0] == 0, 2:6] == 0, axis=1))
        or np.any(ev[ev[:, 0] == 1, 2:6])
        or not np.array_equal(before[ev[:, 0] == 1, 1] + ev[ev[:, 0] == 1, 6], t0[:, 2])
    ):
        raise ValueError("Failed event replay " + day)
    # Per-event source ID, maker flag (-1 for quotes), and book in native integer units.
    ids = np.concatenate((t0[:, 1], q0[:, 1]))[perm][keep]
    maker = np.full(len(ev), -1, dtype=np.int8)
    maker[ev[:, 0] == 1] = t0[:, 4]
    seg = segments[keep]
    lengths = np.diff(np.r_[0, 1 + np.flatnonzero(np.diff(seg)), len(seg)])
    stats.update(
        events=len(ev),
        quotes=len(ev) - nt,
        trades=nt,
        zero_dt=int((ev[:, 1] == 0).sum()),
        spread_ticks_median=float(np.median(bk[:, 2] - bk[:, 1])),
        longest_segment=int(lengths.max()),
        segments=len(lengths),
        windows_10240_512=int(np.maximum(lengths - 10240 - 512 + 1, 0).sum()),
        gcd_move=int(np.gcd.reduce(np.abs(ev[:, 2:4]).ravel())),
        first_mid_usd=float(bk[0, 1:3].mean() / SCALE),
        last_mid_usd=float(bk[-1, 1:3].mean() / SCALE),
    )
    if (
        stats["raw_trades"] != nt + stats["unpaired_trades"] + stats["t_duplicates"]
        or stats["raw_quotes"]
        != stats["quotes"]
        + stats["anchors"]
        + stats["bad_quotes"]
        + stats["flat_quotes"]
        + stats["q_duplicates"]
    ):
        raise ValueError("Row reconciliation")
    return (
        dict(
            events=ev,
            books=bk,
            segments=seg.astype(np.int32),
            source_id=ids,
            buyer_maker=maker,
            day=day,
            symbol=SYMBOL,
            tick=1,
            price_scale=SCALE,
            opening=0,
            close=DAY * 1000000,
        ),
        stats,
        gaps,
    )


def save_npz(path: Path, arrays: dict) -> None:
    """Write compressed numeric arrays and metadata with an atomic rename."""
    tmp = path.with_suffix(".npz.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, x in arrays.items():
            with z.open(k + ".npy", "w") as f:
                np.lib.format.write_array(f, np.asarray(x), allow_pickle=False)
    tmp.replace(path)


def process(month: str, force: bool = False) -> None:
    """Build all UTC days in a month or validate and reuse existing shards."""
    OUT.mkdir(exist_ok=True, parents=True)
    audit = OUT / (month + ".json")
    expected = [
        f"{month}-{i:02}" for i in range(1, 1 + calendar.monthrange(*map(int, month.split("-")))[1])
    ]
    if audit.exists() and not force:
        obj = json.loads(audit.read_text())
        pins = manifest()
        for kind in TYPES:
            verify(source(kind, month)[0], pins[kind, month])
        if (
            [r["day"] for r in obj["days"]] == expected
            and [r["sha256"] for r in obj["sources"]] == [pins[k, month]["sha256"] for k in TYPES]
            and all(
                r["file"] == f"{SYMBOL}_{r['day']}.npz"
                and (OUT / r["file"]).is_file()
                and sha(OUT / r["file"]) == r["hash"]
                for r in obj["days"]
            )
        ):
            return
    q, qa = read("bookTicker", month)
    t, ta = read("trades", month)
    if set(q) != set(expected) or set(t) != set(expected):
        raise ValueError(
            f"Missing {month}: quotes {set(expected)-set(q)}, trades {set(expected)-set(t)}"
        )
    days = []
    gaps = []
    for day in sorted(expected):
        arrays, stats, holes = convert(np.concatenate(q.pop(day)), np.concatenate(t.pop(day)), day)
        p = OUT / (SYMBOL + "_" + day + ".npz")
        save_npz(p, arrays)
        stats.update(file=p.name, hash=sha(p), bytes=p.stat().st_size)
        days.append(stats)
        gaps.extend(holes)
    tmp = audit.with_suffix(".json.part")
    tmp.write_text(json.dumps(dict(days=days, sources=[qa, ta], gaps=gaps), indent=1))
    tmp.replace(audit)
    print(
        month, len(days), sum(r["events"] for r in days), "events", len(gaps), "jumps", flush=True
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--months", nargs="+", choices=MONTHS, default=MONTHS)
    ap.add_argument("--force", action="store_true", help="Rebuild validated shards too")
    args = ap.parse_args()
    for m in args.months:
        process(m, args.force)


if __name__ == "__main__":
    main()
