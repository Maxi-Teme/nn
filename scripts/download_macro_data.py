# /// script
# requires-python = ">=3.11"
# dependencies = ["yfinance>=0.2.50"]
# ///
"""Downloads long daily price histories of commodities, stock indices,
currencies and bonds for the `trend` example.

Run it on your own machine from the repository root:

    uv run scripts/download_macro_data.py
    uv run scripts/download_macro_data.py --only GOLD,SP500

Two free sources:

- FRED, the St. Louis Fed's database (official, no key): currencies since
  1971, oil since 1986, US Treasury yields since 1962.
- Yahoo Finance through the `yfinance` package (unofficial, no key):
  metal futures since 2000, stock indices, some since 1927, and Bitcoin
  and Ether. Yahoo limits how fast it answers; the script goes slowly.

The result is a few MB under `data/macro/` (ignored by git):

- `<NAME>.csv`: `date, close`, one row per trading day.
- `assets.csv`: `name, class, dex, source, note`, where `dex` says
  whether the asset trades as a perpetual on Lighter or Hyperliquid.

What each series is, and where it differs from what a DEX perpetual
would have earned:

- Metals are continuous front-month futures. Each roll to the next
  contract shows up as a small jump; for metals it is small.
- Oil and gas are spot prices (FRED), which have no rolls. WTI fell below
  zero for a day in April 2020; prices at or below zero are left out.
- Currencies are spot rates (FRED, noon in New York). The interest a
  currency pays is not in them.
- Stock indices are price indices, without dividends.
- Bonds are rebuilt from the 10- and 2-year Treasury yields: each day
  earns the yield and loses duration times its change (duration 8.5 and
  1.9 years). Not tradeable on a DEX, but the asset that did best in
  most crises, so in the test.

A DEX perpetual earns the price change minus funding, which for a long
position is roughly an interest rate (on Hyperliquid 11% a year when
nobody pushes the price either way). The example lets you set that.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import io
import math
import sys
import time
import urllib.request
from pathlib import Path

OUT = Path("data/macro")
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# name, class, tradeable on a DEX, source, ticker, note
ASSETS = [
    ("GOLD", "metal", True, "yahoo", "GC=F", "futures, from 2000"),
    ("SILVER", "metal", True, "yahoo", "SI=F", "futures, from 2000"),
    ("PLATINUM", "metal", True, "yahoo", "PL=F", "futures"),
    ("PALLADIUM", "metal", True, "yahoo", "PA=F", "futures"),
    ("COPPER", "metal", True, "yahoo", "HG=F", "futures"),
    ("WTI", "energy", True, "fred", "DCOILWTICO", "spot, from 1986"),
    ("BRENT", "energy", True, "fred", "DCOILBRENTEU", "spot, from 1987"),
    ("NATGAS", "energy", True, "fred", "DHHNGSP", "Henry Hub spot, from 1997"),
    ("SP500", "equity", True, "yahoo", "^GSPC", "price index"),
    ("NASDAQ100", "equity", True, "yahoo", "^NDX", "price index, from 1985"),
    ("RUSSELL2000", "equity", True, "yahoo", "^RUT", "price index, from 1987"),
    ("NIKKEI225", "equity", True, "yahoo", "^N225", "price index, from 1965"),
    ("KOSPI", "equity", True, "yahoo", "^KS11", "price index, from 1996"),
    ("DAX", "equity", False, "yahoo", "^GDAXI", "total return index"),
    ("EURUSD", "fx", True, "fred", "DEXUSEU", "USD per EUR, from 1999"),
    ("GBPUSD", "fx", True, "fred", "DEXUSUK", "USD per GBP, from 1971"),
    ("AUDUSD", "fx", True, "fred", "DEXUSAL", "USD per AUD, from 1971"),
    ("USDJPY", "fx", True, "fred", "DEXJPUS", "JPY per USD, from 1971"),
    ("USDCHF", "fx", False, "fred", "DEXSZUS", "CHF per USD, from 1971"),
    ("USDCAD", "fx", False, "fred", "DEXCAUS", "CAD per USD, from 1971"),
    ("US10Y", "bond", False, "fred-bond", "DGS10:8.5", "from the 10-year yield"),
    ("US2Y", "bond", False, "fred-bond", "DGS2:1.9", "from the 2-year yield"),
    ("BTC", "crypto", True, "yahoo", "BTC-USD", "from 2014"),
    ("ETH", "crypto", True, "yahoo", "ETH-USD", "from 2017"),
]


def fred(series: str) -> list[tuple[str, float]]:
    """`(date, value)` of a FRED series; missing days are left out."""
    request = urllib.request.Request(
        FRED.format(series), headers={"User-Agent": "nn-macro-data/0.1"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode()
    rows = []
    for row in list(csv.reader(io.StringIO(text)))[1:]:
        if len(row) == 2 and row[1] not in ("", "."):
            rows.append((row[0], float(row[1])))
    return rows


def yahoo(ticker: str) -> list[tuple[str, float]]:
    import yfinance  # noqa: PLC0415 (only needed here)

    history = yfinance.Ticker(ticker).history(
        period="max", interval="1d", auto_adjust=True
    )
    return [
        (stamp.strftime("%Y-%m-%d"), float(close))
        for stamp, close in history["Close"].items()
        if close == close  # not NaN
    ]


def bond(series: str, duration: float) -> list[tuple[str, float]]:
    """A total-return index rebuilt from a yield in percent: each day
    earns the yield for the calendar days since the last and loses
    `duration` times the change of the yield."""
    rows = fred(series)
    index, out = 100.0, []
    previous = None
    for date, value in rows:
        if previous is not None:
            days = (
                calendar.timegm(time.strptime(date, "%Y-%m-%d"))
                - calendar.timegm(time.strptime(previous[0], "%Y-%m-%d"))
            ) / 86_400
            change = value - previous[1]
            index *= 1 + previous[1] / 100 * days / 365 - duration * change / 100
        out.append((date, index))
        previous = (date, value)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", help="comma-separated names, e.g. GOLD,SP500")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    wanted = (
        {name.strip().upper() for name in args.only.split(",")}
        if args.only
        else None
    )
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, kind, dex, source, ticker, note in ASSETS:
        if wanted and name not in wanted:
            continue
        try:
            if source == "fred":
                rows = fred(ticker)
            elif source == "fred-bond":
                series, duration = ticker.split(":")
                rows = bond(series, float(duration))
            else:
                rows = yahoo(ticker)
                time.sleep(1.0)  # Yahoo answers slow callers longer
        except Exception as error:  # noqa: BLE001
            failed.append(name)
            print(f"{name}: FAILED, {error}", file=sys.stderr)
            continue
        rows = [(d, v) for d, v in rows if v > 0 and math.isfinite(v)]
        if not rows:
            failed.append(name)
            print(f"{name}: no data", file=sys.stderr)
            continue
        with open(args.out / f"{name}.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["date", "close"])
            writer.writerows((d, f"{v:.8g}") for d, v in rows)
        print(f"{name}: {len(rows)} days, {rows[0][0]} .. {rows[-1][0]}")

    with open(args.out / "assets.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["name", "class", "dex", "source", "note"])
        for name, kind, dex, source, ticker, note in ASSETS:
            if (args.out / f"{name}.csv").exists():
                writer.writerow(
                    [name, kind, "yes" if dex else "no", f"{source}:{ticker}", note]
                )
    print(f"wrote {args.out}/")
    if failed:
        print(f"failed: {', '.join(failed)}; run again with --only to retry")
        sys.exit(1)


if __name__ == "__main__":
    main()
