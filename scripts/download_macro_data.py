# /// script
# requires-python = ">=3.11"
# dependencies = ["yfinance>=0.2.50", "xlrd>=2.0"]
# ///
"""Downloads long daily price histories of commodities, stock indices,
currencies and bonds for the `trend` example.

Run it on your own machine from the repository root:

    uv run scripts/download_macro_data.py
    uv run scripts/download_macro_data.py --only GOLD,SP500

Three free sources, none needs a key:

- The Federal Reserve Board's Data Download Program (releases H.10 and
  H.15): currencies since 1971, US Treasury yields since 1962. These are
  the same series FRED shows; FRED's own CSV links now refuse scripts
  (403 from its bot filter), so the script goes to the Fed directly.
- The US Energy Information Administration (EIA): oil spot prices since
  1986, Henry Hub gas since 1997 (spreadsheets, read with `xlrd`).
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
- Oil and gas are spot prices (EIA), which have no rolls. WTI fell below
  zero for a day in April 2020; prices at or below zero are left out.
- Currencies are spot rates (Fed H.10, noon in New York). The interest a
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
# The Fed's Data Download Program serves fixed "packages"; the id is the
# one its "Choose" page links (H.10: all daily dollar rates, H.15: daily
# Treasury yields at constant maturity). Long ranges, and now and then a
# short one, come back empty, so the script asks for ten years at a time
# and tries again on an empty answer.
FED = (
    "https://www.federalreserve.gov/datadownload/Output.aspx?rel={release}"
    "&series={package}&lastobs=&from=01/01/{start}&to=12/31/{end}"
    "&filetype=csv&label=include&layout=seriescolumn"
)
FED_PACKAGES = {
    "H10": "60f32914ab61dfab590e0e470153e3ae",
    "H15": "bf17364827e38702b42a58cf8eaa3f78",
}
FED_USER_AGENT = "nn-macro-data/0.2"
EIA = "https://www.eia.gov/dnav/{}.xls"

# name, class, tradeable on a DEX, source, ticker, note
ASSETS = [
    ("GOLD", "metal", True, "yahoo", "GC=F", "futures, from 2000"),
    ("SILVER", "metal", True, "yahoo", "SI=F", "futures, from 2000"),
    ("PLATINUM", "metal", True, "yahoo", "PL=F", "futures"),
    ("PALLADIUM", "metal", True, "yahoo", "PA=F", "futures"),
    ("COPPER", "metal", True, "yahoo", "HG=F", "futures"),
    ("WTI", "energy", True, "eia", "pet/hist_xls/RWTCd", "spot, from 1986"),
    ("BRENT", "energy", True, "eia", "pet/hist_xls/RBRTEd", "spot, from 1987"),
    ("NATGAS", "energy", True, "eia", "ng/hist_xls/RNGWHHDd", "Henry Hub spot, from 1997"),
    ("SP500", "equity", True, "yahoo", "^GSPC", "price index"),
    ("NASDAQ100", "equity", True, "yahoo", "^NDX", "price index, from 1985"),
    ("RUSSELL2000", "equity", True, "yahoo", "^RUT", "price index, from 1987"),
    ("NIKKEI225", "equity", True, "yahoo", "^N225", "price index, from 1965"),
    ("KOSPI", "equity", True, "yahoo", "^KS11", "price index, from 1996"),
    ("DAX", "equity", False, "yahoo", "^GDAXI", "total return index"),
    ("EURUSD", "fx", True, "fed", "H10:RXI$US_N.B.EU", "USD per EUR, from 1999"),
    ("GBPUSD", "fx", True, "fed", "H10:RXI$US_N.B.UK", "USD per GBP, from 1971"),
    ("AUDUSD", "fx", True, "fed", "H10:RXI$US_N.B.AL", "USD per AUD, from 1971"),
    ("USDJPY", "fx", True, "fed", "H10:RXI_N.B.JA", "JPY per USD, from 1971"),
    ("USDCHF", "fx", False, "fed", "H10:RXI_N.B.SZ", "CHF per USD, from 1971"),
    ("USDCAD", "fx", False, "fed", "H10:RXI_N.B.CA", "CAD per USD, from 1971"),
    ("US10Y", "bond", False, "fed-bond", "H15:RIFLGFCY10_N.B:8.5", "from the 10-year yield"),
    ("US2Y", "bond", False, "fed-bond", "H15:RIFLGFCY02_N.B:1.9", "from the 2-year yield"),
    ("BTC", "crypto", True, "yahoo", "BTC-USD", "from 2014"),
    ("ETH", "crypto", True, "yahoo", "ETH-USD", "from 2017"),
]


def fetch(url: str, user_agent: str | None = None, tries: int = 4) -> bytes:
    """The body at `url`; an empty body or a network error is tried again
    after 2, 4 and 8 s. Without `user_agent`, Python's own is sent. The
    Fed refuses Python's, the EIA refuses some others."""
    headers = {"User-Agent": user_agent} if user_agent else {}
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
            if body:
                return body
            error: Exception = RuntimeError(f"empty answer from {url}")
        except OSError as caught:  # urllib's errors are OSErrors
            error = caught
        if attempt + 1 < tries:
            time.sleep(2 ** (attempt + 1))
    raise error


_fed_tables: dict[str, dict[str, list[tuple[str, float]]]] = {}


def fed_table(release: str) -> dict[str, list[tuple[str, float]]]:
    """Every series of a Fed package, `id -> [(date, value)]`; fetched once
    per run, ten years per request. Days without a value ("ND") are left
    out."""
    if release in _fed_tables:
        return _fed_tables[release]
    table: dict[str, list[tuple[str, float]]] = {}
    last_year = time.gmtime().tm_year
    for start in range(1960, last_year + 1, 10):
        url = FED.format(
            release=release,
            package=FED_PACKAGES[release],
            start=start,
            end=min(start + 9, last_year),
        )
        text = fetch(url, FED_USER_AGENT).decode("utf-8-sig")
        rows = list(csv.reader(io.StringIO(text)))
        header = next((r for r in rows if r and r[0] == "Time Period"), None)
        if header is None:
            continue  # nothing in these years
        begin = rows.index(header) + 1
        for column, series in enumerate(header[1:], start=1):
            values = table.setdefault(series, [])
            for row in rows[begin:]:
                if len(row) > column and row[column] not in ("", "ND", "NA"):
                    values.append((row[0], float(row[column])))
        time.sleep(0.5)
    if not table:
        raise RuntimeError(f"the Fed sent no {release} data")
    _fed_tables[release] = table
    return table


def fed(ticker: str) -> list[tuple[str, float]]:
    """`(date, value)` of one series, ticker `RELEASE:SERIES`."""
    release, series = ticker.split(":")
    table = fed_table(release)
    if series not in table:
        raise RuntimeError(f"{series} is not in the Fed's {release} package")
    return table[series]


def eia(path: str) -> list[tuple[str, float]]:
    """`(date, value)` of an EIA daily price spreadsheet."""
    import xlrd  # noqa: PLC0415 (only needed here)

    book = xlrd.open_workbook(file_contents=fetch(EIA.format(path)))
    sheet = book.sheet_by_name("Data 1")
    rows = []
    for r in range(sheet.nrows):
        date, value = sheet.row_values(r)[:2]
        if isinstance(date, float) and isinstance(value, float):
            y, m, d = xlrd.xldate_as_tuple(date, book.datemode)[:3]
            rows.append((f"{y:04}-{m:02}-{d:02}", value))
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


def bond(ticker: str, duration: float) -> list[tuple[str, float]]:
    """A total-return index rebuilt from a yield in percent: each day
    earns the yield for the calendar days since the last and loses
    `duration` times the change of the yield."""
    rows = fed(ticker)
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
            if source == "fed":
                rows = fed(ticker)
            elif source == "eia":
                rows = eia(ticker)
            elif source == "fed-bond":
                series, duration = ticker.rsplit(":", 1)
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
