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

`--metrics` fetches positioning data instead of candles, for coins whose
candles are already there:

    uv run scripts/download_market_data.py --symbols all --metrics \
        --no-checksum --jobs 32

That is Binance's 5-minute record of open interest (how many contracts
are open) and of long/short ratios, from December 2021 on. It only comes
as one file per coin and day, so it is many small files: with
`--symbols all` the coins that were ever among the 60 most traded of a
month (`--metrics-top`), about 300 coins, 270 000 files, 3 GB, around an
hour. The result is `<SYMBOL>.metrics.csv` next to the candles, one row
per hour with the last reading of that hour:

| column           | meaning                                              |
|------------------|------------------------------------------------------|
| time_ms          | open time of the hourly bar the reading falls into   |
| open_interest    | open contracts, in coins                             |
| top_trader_ratio | long/short ratio of the positions of the largest accounts |
| account_ratio    | accounts that are long per account that is short     |

`--premium` fetches the premium index the same way (monthly files, so
only about as many as the candles: 20 000 files, 400 MB, 10 to 30
minutes for `--symbols all`):

    uv run scripts/download_market_data.py --symbols all --premium \
        --no-checksum --jobs 16

`--flow` fetches 5-minute candles for the same coins as `--metrics`
(monthly files: about 13 000 files, 3 to 4 GB, 20 to 40 minutes) and
sums up every hour in `<SYMBOL>.flow.csv`:

| column        | meaning                                                |
|---------------|--------------------------------------------------------|
| time_ms       | open time of the hour                                  |
| variance      | sum of the squared 5-minute log returns                |
| return_flow   | sum of 5-minute return times signed flow               |
| flow_squared  | sum of the squared signed flows                        |
| late_return   | log return of the last 15 minutes                      |
| late_flow     | takers' net buying in the last 15 minutes, -1 to +1    |
| burst         | largest 5-minute share of the hour's traded value      |

The signed flow of a 5-minute candle is what takers bought minus what
they sold, as a share of the hour's traded value.

`--depth` fetches Binance's record of the order book: every 30 seconds
since January 2023, how much money waits to buy within 1% and 5% below
the price and to sell within 1% and 5% above it. One file per coin and
day, about 0.5 MB each, so only the days a coin was among the
`--depth-top` (30) most traded of the 30 days before are fetched, as the
example's `--universe 30 --min-age-days 180` picks them: about 40 000
files, 20 GB, an hour or more. `--drop-zips` deletes every file once it
is summed up (the result is about 100 MB; a second run continues after
the last hour written). `<SYMBOL>.depth.csv` holds the hourly average:

| column  | meaning                                                 |
|---------|---------------------------------------------------------|
| time_ms | open time of the hour                                   |
| bid_1   | USDT waiting to buy within 1% below the price           |
| ask_1   | USDT waiting to sell within 1% above the price          |
| bid_5, ask_5 | the same within 5%                                 |

The premium is how far the perpetual trades above (+) or below (-) the
price of the coin itself, as a fraction. The result is
`<SYMBOL>.premium.csv` with `time_ms, premium`: the value at the close of
every hourly bar.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import http.client
import io
import math
import re
import sys
import threading
import time
import urllib.parse
import zipfile
from collections import defaultdict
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


# One open connection per thread and host: the positioning data is a
# quarter of a million small files, and a new TLS handshake for each
# would take longer than the files themselves.
_connections = threading.local()


def _connection(host: str, fresh: bool) -> http.client.HTTPSConnection:
    pool = _connections.__dict__.setdefault("pool", {})
    if fresh and host in pool:
        pool.pop(host).close()
    if host not in pool:
        pool[host] = http.client.HTTPSConnection(host, timeout=60)
    return pool[host]


def fetch(url: str) -> bytes | None:
    """The body of `url`, or None if it does not exist."""
    # A few symbols have names outside ASCII, which a URL must escape.
    parts = urllib.parse.urlsplit(urllib.parse.quote(url, safe=":/?&="))
    path = parts.path + (f"?{parts.query}" if parts.query else "")
    for attempt in range(5):
        try:
            connection = _connection(parts.netloc, fresh=attempt > 0)
            connection.request("GET", path, headers={"User-Agent": USER_AGENT})
            response = connection.getresponse()
            body = response.read()
        except (OSError, http.client.HTTPException):
            # A dropped connection: wait a little and open a new one.
            if attempt == 4:
                raise
            time.sleep(attempt)
            continue
        if response.status == 200:
            return body
        if response.status == 404:
            return None
        if attempt == 4:
            raise RuntimeError(f"HTTP {response.status} for {url}")
        time.sleep(attempt)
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


def hour_of(timestamp: str) -> int:
    """Open time in ms of the hourly bar that `YYYY-MM-DD HH:MM:SS` (UTC)
    falls into."""
    date, clock = timestamp.split(" ")
    year, month, day = (int(part) for part in date.split("-"))
    seconds = calendar.timegm((year, month, day, int(clock[:2]), 0, 0))
    return seconds * 1000


def build_metrics(symbol: str, args: argparse.Namespace) -> str:
    prefix = f"data/futures/um/daily/metrics/{symbol}/"
    keys = sorted(
        key
        for key in list_keys(args.list_url, prefix)
        if key.endswith(".zip")
    )
    if not keys:
        return f"{symbol}: no positioning data in the archive"
    if args.dry_run:
        return f"{symbol}: {len(keys)} daily positioning files"

    # Per hour the latest reading: (time within the day, values).
    hours: dict[int, tuple[str, list[str]]] = {}
    for key in keys:
        with zipfile.ZipFile(download(args.base_url, key, args.checksum)) as z:
            text = z.read(z.namelist()[0]).decode()
        for row in csv.reader(io.StringIO(text)):
            # create_time, symbol, sum_open_interest,
            # sum_open_interest_value, count_toptrader_long_short_ratio,
            # sum_toptrader_long_short_ratio, count_long_short_ratio,
            # sum_taker_long_short_vol_ratio
            if len(row) < 7 or not row[0][:4].isdigit():
                continue
            hour = hour_of(row[0])
            if hour not in hours or row[0] > hours[hour][0]:
                hours[hour] = (row[0], [row[2], row[5], row[6]])
    out_dir = OUT / args.out_name
    with open(out_dir / f"{symbol}.metrics.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            "time_ms open_interest top_trader_ratio account_ratio".split()
        )
        writer.writerows([hour, *hours[hour][1]] for hour in sorted(hours))
    return f"{symbol}: {len(keys)} days of positioning, {len(hours)} hours"


def build_premium(symbol: str, args: argparse.Namespace) -> str:
    prefix = (
        f"data/futures/um/monthly/premiumIndexKlines/{symbol}/{args.interval}/"
    )
    keys = sorted(
        key
        for key in list_keys(args.list_url, prefix)
        if key.endswith(".zip") and month_of(key) >= args.start
    )
    if not keys:
        return f"{symbol}: no premium index in the archive"
    if args.dry_run:
        return f"{symbol}: {len(keys)} premium index files"
    premium: dict[int, str] = {}
    for key in keys:
        for row in rows_of(download(args.base_url, key, args.checksum)):
            # open_time, open, high, low, close, ...: the premium at the
            # start, the extremes and the end of the bar.
            premium[to_ms(row[0])] = row[4]
    out_dir = OUT / args.out_name
    with open(out_dir / f"{symbol}.premium.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time_ms", "premium"])
        writer.writerows((time, premium[time]) for time in sorted(premium))
    return f"{symbol}: {len(premium)} hours of premium index"


def build_flow(symbol: str, args: argparse.Namespace) -> str:
    prefix = f"data/futures/um/monthly/klines/{symbol}/5m/"
    keys = sorted(
        key
        for key in list_keys(args.list_url, prefix)
        if key.endswith(".zip") and month_of(key) >= args.start
    )
    if not keys:
        return f"{symbol}: no 5-minute candles in the archive"
    if args.dry_run:
        return f"{symbol}: {len(keys)} months of 5-minute candles"
    # open time -> (open, close, quote volume, taker buy quote volume)
    candles: dict[int, tuple[float, float, float, float]] = {}
    for key in keys:
        for row in rows_of(download(args.base_url, key, args.checksum)):
            candles[to_ms(row[0])] = (
                float(row[1]), float(row[4]), float(row[7]), float(row[10])
            )
    hour_ms, step = 3_600_000, 300_000
    hours: dict[int, list[int]] = defaultdict(list)
    for time_ms in candles:
        hours[time_ms - time_ms % hour_ms].append(time_ms)
    rows = []
    for hour in sorted(hours):
        times = sorted(hours[hour])
        traded = sum(candles[t][2] for t in times)
        if len(times) < 10 or traded <= 0:
            continue
        variance = return_flow = flow_squared = 0.0
        for t in times:
            open_, close, quote, taker = candles[t]
            before = candles.get(t - step, (0, open_, 0, 0))[1]
            if before <= 0 or close <= 0:
                continue
            r = math.log(close / before)
            f = (2 * taker - quote) / traded
            variance += r * r
            return_flow += r * f
            flow_squared += f * f
        # The last quarter hour: minutes 45 to 60.
        late = [hour + 45 * 60_000 + i * step for i in range(3)]
        start = candles.get(hour + 40 * 60_000)
        if start and all(t in candles for t in late) and start[1] > 0:
            late_return = f"{math.log(candles[late[-1]][1] / start[1]):.8g}"
            quote = sum(candles[t][2] for t in late)
            buy = sum(candles[t][3] for t in late)
            late_flow = f"{(2 * buy - quote) / quote:.6g}" if quote > 0 else ""
        else:
            late_return = late_flow = ""
        burst = max(candles[t][2] for t in times) / traded
        rows.append([
            hour, f"{variance:.8g}", f"{return_flow:.8g}",
            f"{flow_squared:.8g}", late_return, late_flow, f"{burst:.6g}",
        ])  # fmt: skip
    out_dir = OUT / args.out_name
    with open(out_dir / f"{symbol}.flow.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            "time_ms variance return_flow flow_squared late_return "
            "late_flow burst".split()
        )
        writer.writerows(rows)
    return f"{symbol}: {len(keys)} months, {len(rows)} hours of flow"


def day_of(key: str) -> str:
    match = re.search(r"(\d{4}-\d{2}-\d{2})\.zip$", key)
    return match.group(1) if match else ""


def build_depth(symbol: str, args: argparse.Namespace) -> str:
    out_dir = OUT / args.out_name
    path = out_dir / f"{symbol}.depth.csv"
    # A second run only adds the days after the last hour written.
    last_hour = -1
    if path.exists():
        with open(path, newline="") as file:
            for row in csv.reader(file):
                if row and row[0].isdigit():
                    last_hour = int(row[0])
    days = args.depth_days.get(symbol) if args.depth_days else None
    keys = sorted(
        key
        for key in list_keys(
            args.list_url, f"data/futures/um/daily/bookDepth/{symbol}/"
        )
        if key.endswith(".zip")
        and day_of(key) >= args.start
        and (days is None or day_of(key) in days)
    )
    if args.dry_run:
        return f"{symbol}: {len(keys)} days of order book depth"
    rows = []
    for key in keys:
        day = day_of(key)
        if hour_of(f"{day} 23:00:00") <= last_hour:
            continue
        zip_path = download(args.base_url, key, args.checksum)
        # Per hour and level: the sum and count of the notional, to
        # average over the snapshots of the hour.
        sums: dict[int, dict[float, list[float]]] = defaultdict(dict)
        for row in rows_of(zip_path):
            # timestamp, percentage, depth, notional
            level = float(row[1])
            if level not in (-5.0, -1.0, 1.0, 5.0):
                continue
            hour = hour_of(row[0])
            cell = sums[hour].setdefault(level, [0.0, 0])
            cell[0] += float(row[3])
            cell[1] += 1
        if args.drop_zips:
            zip_path.unlink()
        for hour in sorted(sums):
            levels = sums[hour]
            mean = [
                f"{levels[x][0] / levels[x][1]:.6g}" if x in levels else ""
                for x in (-1.0, 1.0, -5.0, 5.0)
            ]
            if hour > last_hour:
                rows.append([hour, *mean])
    new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow("time_ms bid_1 ask_1 bid_5 ask_5".split())
        writer.writerows(rows)
    return f"{symbol}: {len(keys)} days, {len(rows)} new hours of depth"


def members_by_day(out_dir: Path, top: int, min_age_days: int) -> dict:
    """For every coin, the days (YYYY-MM-DD) on which it was among the
    `top` most traded over the 30 days before, listed for at least
    `min_age_days`, and the day before each (for day-long averages): the
    same choice as the example's `--universe`."""
    daily: dict[str, dict[int, float]] = {}
    skipped = not_crypto()
    for path in sorted(out_dir.glob("*.csv")):
        symbol = path.name.removesuffix(".csv")
        if "." in symbol or symbol in skipped:
            continue
        volume: dict[int, float] = defaultdict(float)
        with open(path, newline="") as file:
            rows = csv.reader(file)
            next(rows, None)
            for row in rows:
                volume[int(row[0]) // 86_400_000] += float(row[6])
        if volume:
            daily[symbol] = volume
    first = min(min(v) for v in daily.values())
    last = max(max(v) for v in daily.values())
    # Running totals, so that a 30-day sum is one subtraction.
    totals: dict[str, list[float]] = {}
    for symbol, volume in daily.items():
        running, total = [], 0.0
        for day in range(first, last + 2):
            running.append(total)
            total += volume.get(day, 0.0)
        totals[symbol] = running
    listed = {symbol: min(volume) for symbol, volume in daily.items()}
    members: dict[str, set[str]] = defaultdict(set)

    def name(day: int) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(day * 86_400))

    for day in range(first + 30, last + 1):
        at = day - first
        ranked = sorted(
            (
                (totals[symbol][at] - totals[symbol][at - 30], symbol)
                for symbol in daily
                if day - listed[symbol] >= max(min_age_days, 30)
            ),
            reverse=True,
        )
        for _, symbol in ranked[:top]:
            members[symbol].update((name(day), name(day - 1)))
    return members


def not_crypto() -> set[str]:
    """The perpetuals that do not follow a coin, as the example lists
    them; their positioning is not needed."""
    path = Path("src/market/not_crypto.txt")
    if not path.exists():
        return set()
    return {
        f"{name}USDT"
        for line in path.read_text().splitlines()
        if not line.startswith("#")
        for name in line.split()
    }


def most_traded(out_dir: Path, top: int) -> list[str]:
    """The coins in `out_dir` that were among the `top` most traded of
    any calendar month, by the candles already downloaded."""
    monthly: dict[str, dict[str, float]] = defaultdict(dict)
    skipped = not_crypto()
    for path in sorted(out_dir.glob("*.csv")):
        symbol = path.name.removesuffix(".csv")
        if "." in symbol or symbol in skipped:
            continue
        volume: dict[str, float] = defaultdict(float)
        with open(path, newline="") as file:
            rows = csv.reader(file)
            next(rows, None)
            for row in rows:
                # Months as days since 1970 // 30.44 would do; the exact
                # calendar month costs nothing extra.
                stamp = time.gmtime(int(row[0]) // 1000)
                volume[f"{stamp.tm_year}-{stamp.tm_mon:02}"] += float(row[6])
        for month, value in volume.items():
            monthly[month][symbol] = value
    chosen: set[str] = set()
    for values in monthly.values():
        ranked = sorted(values, key=values.get, reverse=True)
        chosen.update(ranked[:top])
    return sorted(chosen)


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
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="fetch open interest and long/short ratios for coins whose "
        "candles are already downloaded",
    )
    parser.add_argument(
        "--metrics-top",
        type=int,
        default=60,
        help="with --symbols all --metrics: only coins that were among "
        "this many most traded of some month",
    )
    parser.add_argument(
        "--flow",
        action="store_true",
        help="fetch 5-minute candles and sum up what happened inside each "
        "hour, for coins whose hourly candles are already downloaded",
    )
    parser.add_argument(
        "--depth",
        action="store_true",
        help="fetch order book depth (daily files, from 2023) for the days "
        "a coin was among the --depth-top most traded",
    )
    parser.add_argument("--depth-top", type=int, default=30)
    parser.add_argument(
        "--min-age-days",
        type=int,
        default=180,
        help="with --depth: as the example's --min-age-days",
    )
    parser.add_argument(
        "--drop-zips",
        action="store_true",
        help="with --depth: delete every zip once it is summed up",
    )
    parser.add_argument(
        "--premium",
        action="store_true",
        help="fetch the premium index (perpetual against the coin's own "
        "price) for coins whose candles are already downloaded",
    )
    args = parser.parse_args()

    everything = args.symbols.strip().lower() == "all"
    extra = args.metrics or args.premium or args.flow or args.depth
    if everything and extra:
        symbols = []  # chosen below, from the candles already there
    elif everything:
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
    build = build_symbol
    if extra:
        if args.metrics:
            build = build_metrics
        elif args.depth:
            build = build_depth
        elif args.flow:
            build = build_flow
        else:
            build = build_premium
        out_dir = OUT / args.out_name
        have = sorted(
            name
            for name in (p.name.removesuffix(".csv") for p in out_dir.glob("*.csv"))
            if "." not in name
        )
        args.depth_days = None
        if everything and args.depth:
            args.depth_days = members_by_day(
                out_dir, args.depth_top, args.min_age_days
            )
            symbols = sorted(args.depth_days)
            days = sum(len(d) for d in args.depth_days.values())
            print(
                f"{len(symbols)} coins were among the {args.depth_top} most "
                f"traded on some day; up to {days} files of about 0.5 MB",
                flush=True,
            )
        elif everything and (args.metrics or args.flow):
            symbols = most_traded(out_dir, args.metrics_top)
            print(
                f"{len(symbols)} coins were among the {args.metrics_top} "
                "most traded of some month",
                flush=True,
            )
        elif everything:
            skipped = not_crypto()
            symbols = [name for name in have if name not in skipped]
        symbols = [symbol for symbol in symbols if symbol in set(have)]
        if not symbols:
            sys.exit(f"no candles in {out_dir}: download those first")
    failed = False
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {s: pool.submit(build, s, args) for s in symbols}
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
