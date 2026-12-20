# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Downloads hourly perpetual-futures history for the `market` example.

Run it on your own machine from the repository root (standard library
only, so plain `python3` works as well as `uv run`):

    uv run scripts/download_market_data.py                 # default symbols
    uv run scripts/download_market_data.py --symbols BTC,ETH,SOL
    uv run scripts/download_market_data.py --start 2023-01
    uv run scripts/download_market_data.py --symbols all   # see below

The source is Binance's free public archive of USDT-margined perpetuals
(https://data.binance.vision, no account or key). It is used as *training
history* only: a DEX such as Hyperliquid serves no more than its latest
5000 candles per interval (208 days of hourly bars), while this archive
goes back to 2019. The same coins trade on the DEX perp venues within a
few basis points of these prices.

Two things are kept, both under `data/market/` (ignored by git):

- `download/binance/...`: the original monthly zip files, never fetched
  twice and checked against Binance's SHA-256 checksums.
- `binance-1h/<SYMBOL>.csv` and `<SYMBOL>.funding.csv`: the months of one
  symbol joined into one file, which is what the Rust example reads.

| file                  | columns                                          |
|-----------------------|--------------------------------------------------|
| `<SYMBOL>.csv`        | open_time_ms, open, high, low, close, volume, quote_volume, trades, taker_buy_quote_volume |
| `<SYMBOL>.funding.csv`| time_ms, rate (paid by longs to shorts if > 0)   |

About 35 symbols since 2021 are a few thousand small files, 300 MB on
disk, 5 to 15 minutes.

`--symbols all` fetches every USDT perpetual the archive has ever held,
including the coins that were delisted since (about 930 symbols, 45 000
small files, 2 GB on disk, 20 to 60 minutes; `--no-checksum --jobs 16`
is about twice as fast). It writes to
`binance-1h-all/` instead, for `--example market -- <dir> --universe 30`,
which trades the most traded coins *as of each day*. The default list
above is today's survivors, and a backtest on survivors alone flatters
itself: the coins that collapsed are missing. `--symbols all --dry-run`
only lists what would be fetched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("data/market")
USER_AGENT = "nn-market-data/0.1"

# Where the files are served, and the S3 bucket behind it, which is the
# only place that lists them. Both are public.
BASE_URL = "https://data.binance.vision"
LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

# Liquid perpetuals that also trade on the large perp DEXs. Picking
# today's survivors is a mild look into the future (coins that died are
# missing); the example trades coins against each other, which limits the
# damage, but keep it in mind.
DEFAULT_SYMBOLS = (
    "BTC ETH SOL XRP DOGE BNB ADA AVAX LINK LTC DOT SUI APT ARB OP NEAR "
    "TRX UNI AAVE BCH ATOM FIL INJ TIA SEI WLD ENA HYPE TON HBAR XLM ETC "
    "CRV LDO 1000PEPE"
).split()


# Not coins: index baskets and the stablecoin pair.
NOT_COINS = {
    "BTCDOMUSDT",
    "DEFIUSDT",
    "USDCUSDT",
    "BLUEBIRDUSDT",
    "FOOTBALLUSDT",
}


def fetch(url: str) -> bytes | None:
    """The body of `url`, or None if it does not exist."""
    # A few symbols have names outside ASCII, which a URL must escape.
    url = urllib.parse.quote(url, safe=":/?&=")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
    return None


def list_keys(list_url: str, prefix: str) -> list[str]:
    """All object keys under `prefix` in the public bucket."""
    keys: list[str] = []
    marker = ""
    while True:
        url = f"{list_url}?prefix={prefix}&marker={marker}"
        body = fetch(url)
        if body is None:
            return keys
        text = body.decode()
        page = re.findall(r"<Key>([^<]+)</Key>", text)
        keys.extend(page)
        if "<IsTruncated>true</IsTruncated>" not in text or not page:
            return keys
        marker = page[-1]


def list_symbols(list_url: str) -> list[str]:
    """Every USDT perpetual that has candles in the archive."""
    prefix = "data/futures/um/monthly/klines/"
    symbols: list[str] = []
    marker = ""
    while True:
        body = fetch(f"{list_url}?delimiter=/&prefix={prefix}&marker={marker}")
        if body is None:
            break
        text = body.decode()
        page = re.findall(rf"<Prefix>{prefix}([^<]+)/</Prefix>", text)
        symbols.extend(page)
        if "<IsTruncated>true</IsTruncated>" not in text or not page:
            break
        marker = f"{prefix}{page[-1]}/"
    return sorted(
        name
        for name in symbols
        # Names with "_" are dated futures, not perpetuals.
        if name.endswith("USDT") and "_" not in name and name not in NOT_COINS
    )


def download(base_url: str, key: str, checksum: bool) -> Path:
    """Fetches one zip into `download/` unless it is already there."""
    path = OUT / "download" / "binance" / key.removeprefix("data/futures/um/")
    if path.exists():
        return path
    body = fetch(f"{base_url}/{key}")
    if body is None:
        raise RuntimeError(f"{key} is listed but could not be downloaded")
    if checksum:
        expected = fetch(f"{base_url}/{key}.CHECKSUM")
        if expected is not None:
            digest = hashlib.sha256(body).hexdigest()
            if digest != expected.decode().split()[0]:
                raise RuntimeError(f"checksum mismatch for {key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(body)
    partial.rename(path)
    return path


def rows_of(zip_path: Path) -> list[list[str]]:
    """The data rows of the one CSV inside a zip, without a header row."""
    with zipfile.ZipFile(zip_path) as archive:
        name = archive.namelist()[0]
        text = archive.read(name).decode()
    rows = list(csv.reader(io.StringIO(text)))
    # Newer files start with a header, older ones do not.
    if rows and not rows[0][0].strip().lstrip("-").isdigit():
        rows = rows[1:]
    return [row for row in rows if row]


def to_ms(timestamp: str) -> int:
    """Milliseconds since 1970; some newer files are in microseconds."""
    value = int(timestamp)
    return value // 1000 if value > 10**14 else value


def month_of(key: str) -> str:
    match = re.search(r"(\d{4}-\d{2})\.zip$", key)
    return match.group(1) if match else ""


def build_symbol(symbol: str, args: argparse.Namespace) -> str:
    kline_prefix = f"data/futures/um/monthly/klines/{symbol}/{args.interval}/"
    funding_prefix = f"data/futures/um/monthly/fundingRate/{symbol}/"

    def wanted(prefix: str) -> list[str]:
        keys = [
            key
            for key in list_keys(args.list_url, prefix)
            if key.endswith(".zip") and month_of(key) >= args.start
        ]
        return sorted(keys)

    kline_keys = wanted(kline_prefix)
    if not kline_keys:
        return f"{symbol}: not in the archive, skipped"
    funding_keys = wanted(funding_prefix)

    if args.dry_run:
        return (
            f"{symbol}: {len(kline_keys)} candle files "
            f"{month_of(kline_keys[0])}..{month_of(kline_keys[-1])}, "
            f"{len(funding_keys)} funding files"
        )

    out_dir = OUT / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    candles: dict[int, list[str]] = {}
    for key in kline_keys:
        for row in rows_of(download(args.base_url, key, args.checksum)):
            # open_time, open, high, low, close, volume, close_time,
            # quote_volume, count, taker_buy_volume,
            # taker_buy_quote_volume, ignore
            time = to_ms(row[0])
            candles[time] = [
                str(time), row[1], row[2], row[3], row[4], row[5],
                row[7], row[8], row[10],
            ]  # fmt: skip
    with open(out_dir / f"{symbol}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            "open_time_ms open high low close volume quote_volume trades "
            "taker_buy_quote_volume".split()
        )
        writer.writerows(candles[time] for time in sorted(candles))

    funding: dict[int, str] = {}
    for key in funding_keys:
        for row in rows_of(download(args.base_url, key, args.checksum)):
            # calc_time, funding_interval_hours, last_funding_rate
            funding[to_ms(row[0])] = row[2]
    with open(out_dir / f"{symbol}.funding.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_ms", "rate"])
        writer.writerows((time, funding[time]) for time in sorted(funding))

    first = month_of(kline_keys[0])
    last = month_of(kline_keys[-1])
    return (
        f"{symbol}: {len(candles)} candles {first}..{last}, "
        f"{len(funding)} funding payments"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--symbols",
        default=",".join(DEFAULT_SYMBOLS),
        help="comma-separated coins; USDT is appended (BTC -> BTCUSDT). "
        "`all` takes every USDT perpetual ever listed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be downloaded and stop",
    )
    parser.add_argument("--interval", default="1h", help="candle size")
    parser.add_argument(
        "--start", default="2021-01", help="first month, YYYY-MM"
    )
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--list-url", default=LIST_URL)
    parser.add_argument(
        "--no-checksum", dest="checksum", action="store_false"
    )
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    everything = args.symbols.strip().lower() == "all"
    if everything:
        symbols = list_symbols(args.list_url)
        print(f"{len(symbols)} USDT perpetuals in the archive", flush=True)
    else:
        symbols = [
            name if name.endswith("USDT") else f"{name}USDT"
            for name in (s.strip().upper() for s in args.symbols.split(","))
            if name
        ]
    suffix = "-all" if everything else ""
    args.out_name = f"binance-{args.interval}{suffix}"
    failed = False
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {s: pool.submit(build_symbol, s, args) for s in symbols}
        for symbol, future in futures.items():
            try:
                print(future.result(), flush=True)
            except Exception as error:  # noqa: BLE001
                failed = True
                print(f"{symbol}: FAILED, {error}", file=sys.stderr)
    if not args.dry_run:
        print(f"wrote {OUT}/{args.out_name}/")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
