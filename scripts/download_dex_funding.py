# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Downloads hourly funding history from two perp DEXs, Hyperliquid and
Lighter, for the coins that trade on both.

Run it on your own machine from the repository root (standard library
only, so plain `python3` works as well as `uv run`):

    uv run scripts/download_dex_funding.py                 # both venues
    uv run scripts/download_dex_funding.py --symbols BTC,ETH,SOL
    uv run scripts/download_dex_funding.py --dry-run       # list the coins

This is the data for the hedged funding carry: hold a coin long on the
venue that pays less funding and short on the one that pays more, so
that the price moves cancel and the difference in funding is left.

Both venues pay funding every hour. Neither offers files, only an API
with a rate limit, so the download is slow but small: about 120 coins
since January 2025 are some 2 million rows, about 60 MB, and take two to
three hours (Hyperliquid allows 1200 units of weight a minute and a
request for 500 rows costs about 45; Lighter allows 60 requests a minute
for 750 rows each). The venues are fetched side by side. A second run
only fetches the hours that are new since the first, so it is quick.

The result, under `data/market/dex/` (ignored by git):

| file                              | columns                          |
|-----------------------------------|----------------------------------|
| `hyperliquid/<COIN>.funding.csv`  | time_ms, rate, premium           |
| `lighter/<COIN>.funding.csv`      | time_ms, rate                    |
| `coins.csv`                       | coin, hyperliquid, lighter_market_id |

`rate` is the funding of one hour as a fraction of the position, paid
by longs to shorts if positive (shorts pay longs if negative), and
`time_ms` the moment it was paid. `premium` is Hyperliquid's premium
(perp against oracle price) the rate was computed from. Coins are named
the Lighter way: Hyperliquid's `kPEPE` (1000 PEPE) is `1000PEPE`.

Lighter's API rounds the rate to four decimals of a percent, which is
coarse next to the gaps this is about. It also reports what one coin
paid in USDT, and that divided by the coin's price is exact. The price
comes from the Binance candles of `download_market_data.py --symbols
all` if they are there (`--binance-dir`), otherwise the rounded rate is
used.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path("data/market/dex")
USER_AGENT = "nn-market-data/0.1"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"
LIGHTER = "https://mainnet.zklighter.elliot.ai/api/v1"
HOUR_MS = 3_600_000


class Limiter:
    """Spends at most `budget` units per rolling minute, waiting when the
    next request would go over."""

    def __init__(self, budget: float) -> None:
        self.budget = budget
        self.spent: list[tuple[float, float]] = []
        self.lock = threading.Lock()

    def take(self, units: float) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                self.spent = [(t, u) for t, u in self.spent if now - t < 60]
                if sum(u for _, u in self.spent) + units <= self.budget:
                    self.spent.append((now, units))
                    return
                wait = 60 - (now - self.spent[0][0]) + 0.05
            time.sleep(max(wait, 0.05))


def request(url: str, body: dict | None = None) -> object:
    """GETs `url` (or POSTs `body` as JSON) and decodes the JSON answer.
    Waits and tries again when the venue says to slow down."""
    data = None if body is None else json.dumps(body).encode()
    headers = {"User-Agent": USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/json"
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 429 or error.code >= 500:
                # Too many requests, or a hiccup: wait, longer each time.
                time.sleep(min(60, 5 * 2**attempt))
                continue
            raise
        except (OSError, json.JSONDecodeError):
            time.sleep(min(60, 2 * 2**attempt))
    raise RuntimeError(f"no answer from {url}")


# ------------------------------------------------------------ the coins


def lighter_name(hyperliquid: str) -> str:
    """Hyperliquid's `kPEPE` (1000 PEPE) is Lighter's `1000PEPE`."""
    rest = hyperliquid[1:]
    if hyperliquid.startswith("k") and rest and rest[0].isupper():
        return f"1000{rest}"
    return hyperliquid


def common_coins() -> list[tuple[str, str, int]]:
    """(coin, Hyperliquid name, Lighter market id) of every perp both
    venues list or have listed, delisted ones included."""
    meta = request(HYPERLIQUID, {"type": "meta"})
    books = request(f"{LIGHTER}/orderBooks")["order_books"]
    lighter = {
        book["symbol"]: book["market_id"]
        for book in books
        if book.get("market_type") == "perp"
    }
    coins = []
    for asset in meta["universe"]:
        name = lighter_name(asset["name"])
        if name in lighter:
            coins.append((name, asset["name"], lighter[name]))
    return sorted(coins)


# ------------------------------------------------------------ the files


def last_time(path: Path) -> int | None:
    """The `time_ms` of the last row of a file written before."""
    if not path.exists():
        return None
    last = None
    with open(path, newline="") as file:
        rows = csv.reader(file)
        next(rows, None)
        for row in rows:
            if row:
                last = int(row[0])
    return last


def append(path: Path, header: list[str], rows: list[list]) -> None:
    """Adds `rows` to the file, writing the header if it is new."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(header)
        writer.writerows(rows)


def binance_prices(directory: Path, coin: str) -> dict[int, float]:
    """Close of every hourly Binance bar of `coin`, by the bar's end."""
    path = directory / f"{coin}USDT.csv"
    if not path.exists():
        return {}
    prices = {}
    with open(path, newline="") as file:
        rows = csv.reader(file)
        next(rows, None)
        for row in rows:
            prices[int(row[0]) + HOUR_MS] = float(row[4])
    return prices


# ------------------------------------------------------------ the venues


def fetch_hyperliquid(
    coin: str, name: str, start_ms: int, args: argparse.Namespace
) -> str:
    path = args.out / "hyperliquid" / f"{coin}.funding.csv"
    since = last_time(path)
    begin = start_ms if since is None else since + 1
    now = int(time.time() * 1000)
    count = 0
    while begin < now:
        # 20 for the request, about 1 more per 20 rows; at most 500 rows.
        args.hyperliquid_limit.take(46)
        rows = request(
            HYPERLIQUID,
            {"type": "fundingHistory", "coin": name, "startTime": begin},
        )
        if not rows:
            break
        append(
            path,
            ["time_ms", "rate", "premium"],
            [[row["time"], row["fundingRate"], row["premium"]] for row in rows],
        )
        count += len(rows)
        begin = rows[-1]["time"] + 1
        if len(rows) < 500:
            break
    return f"hyperliquid {coin}: {count} new hours"


def fetch_lighter(
    coin: str, market: int, start_ms: int, args: argparse.Namespace
) -> str:
    path = args.out / "lighter" / f"{coin}.funding.csv"
    since = last_time(path)
    begin = start_ms if since is None else since + 1
    prices = binance_prices(args.binance_dir, coin)
    # The endpoint returns the latest rows (at most 750) up to `end`, so
    # walk forward in windows of 30 days.
    window = 30 * 24 * 3600
    now = int(time.time())
    start = begin // 1000
    count = exact = 0
    while start < now:
        end = min(start + window, now)
        args.lighter_limit.take(1)
        answer = request(
            f"{LIGHTER}/fundings?"
            + urllib.parse.urlencode(
                {
                    "market_id": market,
                    "resolution": "1h",
                    "start_timestamp": start,
                    "end_timestamp": end,
                    "count_back": 750,
                }
            )
        )
        rows = []
        for row in answer.get("fundings", []):
            time_ms = int(row["timestamp"]) * 1000
            if time_ms < begin:
                continue
            # "long": longs pay, "short": shorts pay.
            sign = 1.0 if row["direction"] == "long" else -1.0
            price = prices.get(time_ms)
            if price:
                rate = sign * float(row["value"]) / price
                exact += 1
            else:
                rate = sign * float(row["rate"]) / 100
            rows.append([time_ms, f"{rate:.10g}"])
        append(path, ["time_ms", "rate"], rows)
        count += len(rows)
        if rows:
            begin = rows[-1][0] + 1
        start = end
    note = f" ({exact} exact by the Binance price)" if count else ""
    return f"lighter {coin}: {count} new hours{note}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--symbols",
        help="comma-separated coins (Lighter names, e.g. BTC,1000PEPE); "
        "default: every coin both venues list",
    )
    parser.add_argument(
        "--start", default="2025-01-01", help="first day, YYYY-MM-DD"
    )
    parser.add_argument(
        "--venues", default="hyperliquid,lighter", help="which to fetch"
    )
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--binance-dir",
        type=Path,
        default=Path("data/market/binance-1h-all"),
        help="Binance candles, for exact Lighter rates",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    # A little below the published limits, to leave room for anything
    # else on the same connection.
    args.hyperliquid_limit = Limiter(1100)
    args.lighter_limit = Limiter(50)

    coins = common_coins()
    print(f"{len(coins)} perps trade on both Hyperliquid and Lighter")
    if args.symbols:
        wanted = {s.strip().upper() for s in args.symbols.split(",")}
        coins = [c for c in coins if c[0].upper() in wanted]
        missing = wanted - {c[0].upper() for c in coins}
        if missing:
            print(f"not on both venues: {', '.join(sorted(missing))}")
    if args.dry_run:
        for coin, name, market in coins:
            print(f"{coin:<12} hyperliquid {name:<12} lighter market {market}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "coins.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["coin", "hyperliquid", "lighter_market_id"])
        writer.writerows(coins)

    start_ms = calendar.timegm(time.strptime(args.start, "%Y-%m-%d")) * 1000
    venues = {v.strip() for v in args.venues.split(",")}
    failed = []

    def run(venue: str) -> None:
        for coin, name, market in coins:
            try:
                if venue == "hyperliquid":
                    line = fetch_hyperliquid(coin, name, start_ms, args)
                else:
                    line = fetch_lighter(coin, market, start_ms, args)
                print(line, flush=True)
            except Exception as error:  # noqa: BLE001
                failed.append(f"{venue} {coin}")
                print(f"{venue} {coin}: FAILED, {error}", file=sys.stderr)

    threads = [
        threading.Thread(target=run, args=(venue,))
        for venue in ("hyperliquid", "lighter")
        if venue in venues
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(f"wrote {args.out}/")
    if failed:
        print(f"failed: {', '.join(failed)}; run again to retry them")
        sys.exit(1)


if __name__ == "__main__":
    main()
