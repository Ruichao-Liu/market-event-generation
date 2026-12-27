"""Fetch the pinned COIN-M archive set and verify each file before use."""

import argparse
import csv
import hashlib
import http.client
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SYMBOL = "TRXUSD_PERP"
ROOT = Path("raw/binance_cm") / SYMBOL
MONTHS = [f"2023-{i:02d}" for i in range(10, 13)] + [f"2024-{i:02d}" for i in range(1, 10)]
TYPES = ("bookTicker", "trades")
GAP_DAY = "2023-12-11"
MANIFEST = Path("configs/cm_sources.csv")


def source(kind: str, date: str) -> tuple[Path, str]:
    """The daily archive is an independent cross-check, never an extra training input."""
    period = "monthly" if len(date) == 7 else "daily"
    name = f"{SYMBOL}-{kind}-{date}.zip"
    return (
        ROOT / name,
        f"https://data.binance.vision/data/futures/cm/{period}/{kind}/{SYMBOL}/{name}",
    )


def sha(p: Path) -> str:
    d = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            d.update(block)
    return d.hexdigest()


def manifest() -> dict[tuple[str, str], dict[str, str]]:
    """Validate the entire source inventory before starting any network requests."""
    expected = {(kind, month) for kind in TYPES for month in MONTHS}
    expected.add(("trades", GAP_DAY))
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_name = {r["name"]: r for r in rows}
    if len(by_name) != len(expected) or len(rows) != len(expected):
        raise ValueError("Expected 24 monthly archives and one daily trade archive")
    entries = {}
    for key in sorted(expected):
        p, url = source(*key)
        row = by_name.get(p.name)
        if (
            not row
            or row["url"] != url
            or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
            or int(row["bytes"]) <= 0
            or int(row["rows"]) <= 0
        ):
            raise ValueError(f"Missing or invalid source entry for {p.name}")
        entries[key] = row
    return entries


def _parse_digest(p: Path, text: str) -> str:
    parts = text.split()
    if (
        len(parts) != 2
        or parts[1].lstrip("*") != p.name
        or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0])
    ):
        raise ValueError(f"Invalid checksum for {p.name}")
    return parts[0].lower()


def digest(p: Path) -> str:
    return _parse_digest(p, Path(str(p) + ".CHECKSUM").read_text(encoding="ascii"))


def verify(p: Path, entry: dict[str, str]) -> None:
    """Require both the provider checksum and the pinned revision to match."""
    if (
        p.name != entry["name"]
        or p.stat().st_size != int(entry["bytes"])
        or digest(p) != entry["sha256"]
        or sha(p) != entry["sha256"]
    ):
        raise ValueError(f"Archive differs from the pinned revision: {p}")


def _checksum(p: Path, url: str, expected: str) -> None:
    dest = Path(str(p) + ".CHECKSUM")
    if dest.exists():
        actual = digest(p)
    else:
        with urllib.request.urlopen(url + ".CHECKSUM", timeout=50) as r:
            raw = r.read(512)
        actual = _parse_digest(p, raw.decode("ascii"))
        if actual == expected:
            tmp = dest.with_suffix(".CHECKSUM.part")
            tmp.write_bytes(raw)
            tmp.replace(dest)
    if actual != expected:
        raise RuntimeError(f"Provider checksum differs from the pinned revision: {p.name}")


def _transfer(url: str, part: Path, size: int) -> None:
    """Resume a partial archive, restarting on servers that ignore Range."""
    n = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={n}-"} if n else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=65) as r:
        if r.status == 206:
            if not r.headers.get("Content-Range", "").startswith(f"bytes {n}-"):
                raise ValueError("Unexpected start of resumed range")
        elif r.status == 200:
            n = 0
        else:
            raise ValueError(f"Unexpected HTTP status {r.status}")
        with part.open("ab" if n else "wb") as out:
            for chunk in iter(lambda: r.read(131072), b""):
                n += len(chunk)
                if n > size:
                    raise RuntimeError("Response exceeds pinned archive size")
                out.write(chunk)


def fetch(kind: str, date: str, entry: dict[str, str] | None = None) -> None:
    """Verify a cached file or download it atomically with bounded retries."""
    p, url = source(kind, date)
    if entry is None:
        entry = manifest()[kind, date]
    expected, size = entry["sha256"], int(entry["bytes"])
    part = p.with_suffix(".zip.part")
    p.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(7):
        try:
            _checksum(p, url, expected)
            if p.is_file():
                if p.stat().st_size != size or sha(p) != expected:
                    raise RuntimeError(f"Existing archive differs from the pinned revision: {p}")
                return
            if part.exists() and part.stat().st_size >= size and sha(part) != expected:
                part.unlink()
            if not part.exists() or part.stat().st_size < size:
                _transfer(url, part, size)
            if part.stat().st_size != size or sha(part) != expected:
                raise ValueError("Incomplete file or checksum mismatch")
            part.replace(p)
            print("Verified", p.name, size, flush=True)
            return
        except (OSError, ValueError, EOFError, http.client.HTTPException) as err:
            if isinstance(err, urllib.error.HTTPError):
                if err.code == 404:
                    raise
                if err.code == 416:
                    part.unlink(missing_ok=True)
            if attempt == 6:
                raise
            print("Retrying", p.name, attempt + 1, str(err), flush=True)
            time.sleep(min(30, 2**attempt))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="Concurrent archive downloads")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    entries = manifest()
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(fetch, *key, entry): key for key, entry in entries.items()}
        for task in as_completed(tasks):
            if task.exception():
                failed.append(tasks[task])
                print("Failed", tasks[task], str(task.exception()), flush=True)
    if failed:
        raise SystemExit(f"Could not verify {failed}")
    print(f"Verified {len(entries)} archives for {SYMBOL}.")


if __name__ == "__main__":
    main()
