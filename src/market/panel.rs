//! Candles of many coins on one shared clock.

use std::fs;
use std::io;
use std::path::Path;

use ndarray::Array2;

/// One hour in milliseconds.
pub const HOUR_MS: i64 = 3_600_000;

/// Price and volume history of several coins as `bars x coins` tables.
///
/// Bar `t` covers the time from `start_ms + t * step_ms` up to (not
/// including) the start of bar `t + 1`. A coin that did not trade yet, or
/// has a gap, holds `NaN` in every table for that bar.
///
/// Prices are `f64`: returns are differences of nearly equal prices, and a
/// small edge is measured in hundredths of a percent, so `f32` rounding
/// would be visible.
#[derive(Debug, Clone)]
pub struct Panel {
    /// Coin names, one per column.
    pub symbols: Vec<String>,
    /// Opening time of bar 0, in milliseconds since 1970 (UTC).
    pub start_ms: i64,
    /// Length of one bar in milliseconds.
    pub step_ms: i64,
    pub open: Array2<f64>,
    pub high: Array2<f64>,
    pub low: Array2<f64>,
    /// Last traded price of the bar.
    pub close: Array2<f64>,
    /// Traded value in quote currency (USDT).
    pub quote_volume: Array2<f64>,
    /// The part of `quote_volume` where the buyer crossed the spread
    /// ("taker buys"). More than half means buyers were the impatient
    /// side.
    pub taker_buy_quote: Array2<f64>,
    /// Funding paid by longs to shorts during the bar, as a fraction of
    /// the position (negative: shorts pay longs). Zero where no payment
    /// fell into the bar. A payment at the exact end of a bar belongs to
    /// that bar: whoever held the position through the bar pays it.
    pub funding: Array2<f64>,
    /// The latest funding rate known at the close of the bar, `NaN` before
    /// the first payment. Unlike `funding` this stays set between
    /// payments, so it can be used as a feature.
    pub last_funding: Array2<f64>,
    /// Who holds what, if the coins came with that record.
    pub positioning: Option<Positioning>,
    /// The premium at the close of the bar, if the coins came with it:
    /// how far the perpetual trades above (+) or below (-) the price of
    /// the coin itself, as a fraction. `NaN` where unknown.
    pub premium: Option<Array2<f64>>,
    /// What happened inside each hour, from 5-minute candles, if the
    /// coins came with it.
    pub flow: Option<Flow>,
    /// The order book, if the coins came with it.
    pub depth: Option<Depth>,
}

/// How much money waited in the order book, per bar and coin: the
/// average over the bar of Binance's snapshots, in USDT. `NaN` where
/// unknown.
#[derive(Debug, Clone)]
pub struct Depth {
    /// Bids within 1% below the price.
    pub bid_1: Array2<f64>,
    /// Asks within 1% above the price.
    pub ask_1: Array2<f64>,
    /// The same within 5%.
    pub bid_5: Array2<f64>,
    pub ask_5: Array2<f64>,
}

/// What happened inside each hour, per bar and coin, from the twelve
/// 5-minute candles of the hour. `NaN` where unknown.
///
/// The signed flow of a 5-minute candle is what takers bought minus what
/// they sold, as a share of the whole hour's traded value: `f = (2 *
/// taker_buy - traded) / traded_in_hour`. `r` is the candle's log
/// return.
#[derive(Debug, Clone)]
pub struct Flow {
    /// `sum r^2`: the variance of the hour seen at 5 minutes.
    pub variance: Array2<f64>,
    /// `sum r * f`: how far prices went with the flow.
    pub return_flow: Array2<f64>,
    /// `sum f^2`.
    pub flow_squared: Array2<f64>,
    /// Log return of the last 15 minutes of the hour.
    pub late_return: Array2<f64>,
    /// Takers' net buying in the last 15 minutes, as a share of what
    /// traded then (-1 all selling, +1 all buying).
    pub late_flow: Array2<f64>,
    /// Largest 5-minute share of the hour's traded value (1/12 if even,
    /// 1 if all of it traded at once).
    pub burst: Array2<f64>,
}

/// How traders are positioned, per bar and coin: the latest reading
/// taken during the bar, `NaN` where there is none.
#[derive(Debug, Clone)]
pub struct Positioning {
    /// Open interest: the number of contracts (in coins) that are open,
    /// each held long by one trader and short by another.
    pub open_interest: Array2<f64>,
    /// Long positions per short position among the largest accounts.
    pub top_traders: Array2<f64>,
    /// Accounts that are long per account that is short. Small traders
    /// are most accounts, so this is "the crowd".
    pub accounts: Array2<f64>,
}

/// The rows of one coin's candle file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Candles {
    pub open_time_ms: Vec<i64>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub quote_volume: Vec<f64>,
    pub taker_buy_quote: Vec<f64>,
}

/// Everything known about one coin: its name, candles, funding payments
/// as `(time in ms, rate)`, and positioning readings as `(time in ms,
/// [open interest, top trader ratio, account ratio])`, which may be
/// empty.
#[derive(Debug, Clone, Default)]
pub struct CoinHistory {
    pub symbol: String,
    pub candles: Candles,
    pub funding: Vec<(i64, f64)>,
    pub positioning: Vec<(i64, [f64; 3])>,
    /// The premium per bar as `(open time in ms, premium at the close)`,
    /// which may be empty.
    pub premium: Vec<(i64, f64)>,
    /// Hourly summaries of the 5-minute candles: open time of the hour,
    /// then the six values of [`Flow`] in field order.
    pub flow: Vec<(i64, [f64; 6])>,
    /// Hourly order book depth: open time of the hour, then the four
    /// values of [`Depth`] in field order.
    pub depth: Vec<(i64, [f64; 4])>,
}

impl CoinHistory {
    /// Reads `<symbol>.csv` from `dir`, and `<symbol>.funding.csv`,
    /// `<symbol>.metrics.csv` and `<symbol>.premium.csv` next to it if
    /// they are there.
    pub fn read(dir: &Path, symbol: &str) -> io::Result<Self> {
        let optional = |suffix: &str| -> io::Result<Option<String>> {
            let path = dir.join(format!("{symbol}.{suffix}.csv"));
            path.exists().then(|| fs::read_to_string(path)).transpose()
        };
        let candles = parse_candles(&fs::read_to_string(
            dir.join(format!("{symbol}.csv")),
        )?)?;
        let funding = match optional("funding")? {
            Some(text) => parse_funding(&text)?,
            None => Vec::new(),
        };
        let positioning = match optional("metrics")? {
            Some(text) => parse_positioning(&text)?,
            None => Vec::new(),
        };
        // Same layout as a funding file: a time and one number.
        let premium = match optional("premium")? {
            Some(text) => parse_funding(&text)?,
            None => Vec::new(),
        };
        let flow = match optional("flow")? {
            Some(text) => parse_values(&text)?,
            None => Vec::new(),
        };
        let depth = match optional("depth")? {
            Some(text) => parse_values(&text)?,
            None => Vec::new(),
        };
        Ok(Self {
            symbol: symbol.to_owned(),
            candles,
            funding,
            positioning,
            premium,
            flow,
            depth,
        })
    }
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Parses a candle CSV as written by `scripts/download_market_data.py`:
/// `open_time_ms, open, high, low, close, volume, quote_volume, trades,
/// taker_buy_quote_volume`, with or without a header line.
pub fn parse_candles(text: &str) -> io::Result<Candles> {
    let mut candles = Candles::default();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        let Ok(time) = fields[0].parse::<i64>() else {
            if number == 0 {
                continue; // header
            }
            return Err(invalid(format!("line {}: bad time", number + 1)));
        };
        if fields.len() < 9 {
            return Err(invalid(format!(
                "line {}: expected 9 columns, got {}",
                number + 1,
                fields.len()
            )));
        }
        let number_at = |i: usize| {
            fields[i].parse::<f64>().map_err(|_| {
                invalid(format!(
                    "line {}: bad number {:?}",
                    number + 1,
                    fields[i]
                ))
            })
        };
        candles.open_time_ms.push(time);
        candles.open.push(number_at(1)?);
        candles.high.push(number_at(2)?);
        candles.low.push(number_at(3)?);
        candles.close.push(number_at(4)?);
        candles.quote_volume.push(number_at(6)?);
        candles.taker_buy_quote.push(number_at(8)?);
    }
    Ok(candles)
}

/// Parses a funding CSV: `time_ms, rate`, with or without a header line.
pub fn parse_funding(text: &str) -> io::Result<Vec<(i64, f64)>> {
    let mut payments = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split(',');
        let time = fields.next().and_then(|f| f.parse::<i64>().ok());
        let rate = fields.next().and_then(|f| f.parse::<f64>().ok());
        match (time, rate) {
            (Some(time), Some(rate)) => payments.push((time, rate)),
            _ if number == 0 => continue, // header
            _ => {
                return Err(invalid(format!(
                    "line {}: bad funding row",
                    number + 1
                )));
            }
        }
    }
    Ok(payments)
}

/// Parses a positioning CSV as written by `download_market_data.py
/// --metrics`: `time_ms, open_interest, top_trader_ratio, account_ratio`,
/// with or without a header line. Empty fields are readings the exchange
/// did not record and become `NaN`.
pub fn parse_positioning(text: &str) -> io::Result<Vec<(i64, [f64; 3])>> {
    parse_values(text)
}

/// Parses rows of a time in ms and `N` numbers, with or without a header
/// line. Empty fields become `NaN`.
pub fn parse_values<const N: usize>(
    text: &str,
) -> io::Result<Vec<(i64, [f64; N])>> {
    let mut readings = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        let Ok(time) = fields[0].parse::<i64>() else {
            if number == 0 {
                continue; // header
            }
            return Err(invalid(format!("line {}: bad time", number + 1)));
        };
        let mut values = [f64::NAN; N];
        for (value, field) in values.iter_mut().zip(&fields[1..]) {
            if !field.is_empty() {
                *value = field.parse().map_err(|_| {
                    invalid(format!(
                        "line {}: bad number {field:?}",
                        number + 1
                    ))
                })?;
            }
        }
        readings.push((time, values));
    }
    Ok(readings)
}

/// The coin names that have a candle file `<SYMBOL>.csv` in `dir`, sorted.
pub fn candle_files(dir: &Path) -> io::Result<Vec<String>> {
    let mut names: Vec<String> = fs::read_dir(dir)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter_map(|name| name.strip_suffix(".csv").map(str::to_owned))
        // `<SYMBOL>.funding.csv`, `<SYMBOL>.metrics.csv` and the like go
        // with a candle file; they are not coins.
        .filter(|name| !name.contains('.'))
        .collect();
    names.sort();
    Ok(names)
}

impl Panel {
    /// Puts the candles and funding payments of several coins on one
    /// clock with bars of `step_ms`. The clock starts at the earliest
    /// candle and ends at the latest.
    ///
    /// # Panics
    ///
    /// Panics if there is no candle at all, or a candle does not start on
    /// a multiple of `step_ms`.
    pub fn from_parts(parts: &[CoinHistory], step_ms: i64) -> Self {
        let times = || parts.iter().flat_map(|p| &p.candles.open_time_ms);
        let start_ms = *times().min().expect("at least one candle");
        let end_ms = *times().max().expect("at least one candle");
        let bars = ((end_ms - start_ms) / step_ms) as usize + 1;
        let coins = parts.len();

        let nan = || Array2::from_elem((bars, coins), f64::NAN);
        let mut panel = Self {
            symbols: parts.iter().map(|p| p.symbol.clone()).collect(),
            start_ms,
            step_ms,
            open: nan(),
            high: nan(),
            low: nan(),
            close: nan(),
            quote_volume: nan(),
            taker_buy_quote: nan(),
            funding: Array2::zeros((bars, coins)),
            last_funding: nan(),
            positioning: parts
                .iter()
                .any(|part| !part.positioning.is_empty())
                .then(|| Positioning {
                    open_interest: nan(),
                    top_traders: nan(),
                    accounts: nan(),
                }),
            premium: parts
                .iter()
                .any(|part| !part.premium.is_empty())
                .then(nan),
            flow: parts.iter().any(|part| !part.flow.is_empty()).then(|| {
                Flow {
                    variance: nan(),
                    return_flow: nan(),
                    flow_squared: nan(),
                    late_return: nan(),
                    late_flow: nan(),
                    burst: nan(),
                }
            }),
            depth: parts.iter().any(|part| !part.depth.is_empty()).then(|| {
                Depth {
                    bid_1: nan(),
                    ask_1: nan(),
                    bid_5: nan(),
                    ask_5: nan(),
                }
            }),
        };

        for (coin, part) in parts.iter().enumerate() {
            let (name, candles) = (&part.symbol, &part.candles);
            for (row, &time) in candles.open_time_ms.iter().enumerate() {
                assert!(
                    (time - start_ms) % step_ms == 0,
                    "{name}: candle at {time} is off the {step_ms} ms grid"
                );
                let bar = ((time - start_ms) / step_ms) as usize;
                panel.open[[bar, coin]] = candles.open[row];
                panel.high[[bar, coin]] = candles.high[row];
                panel.low[[bar, coin]] = candles.low[row];
                panel.close[[bar, coin]] = candles.close[row];
                panel.quote_volume[[bar, coin]] = candles.quote_volume[row];
                panel.taker_buy_quote[[bar, coin]] =
                    candles.taker_buy_quote[row];
            }

            // A payment at time `tau` belongs to the bar that ends at or
            // after `tau`: bar `b` with `open(b) < tau <= open(b + 1)`.
            // Exchanges stamp payments a few milliseconds late, so times
            // are rounded to the minute first.
            const MINUTE_MS: i64 = 60_000;
            let mut sorted = part.funding.clone();
            sorted.sort_by_key(|&(time, _)| time);
            let mut known_from: Vec<(usize, f64)> = Vec::new();
            for (time, rate) in sorted {
                let time =
                    (time + MINUTE_MS / 2).div_euclid(MINUTE_MS) * MINUTE_MS;
                let since_start = time - start_ms;
                if since_start <= 0 {
                    // Before the first bar: nobody in this panel paid it,
                    // but the rate is known from bar 0 on.
                    known_from.push((0, rate));
                    continue;
                }
                let bar = ((since_start + step_ms - 1) / step_ms - 1) as usize;
                if bar >= bars {
                    break;
                }
                panel.funding[[bar, coin]] += rate;
                known_from.push((bar, rate));
            }
            let mut latest = f64::NAN;
            let mut next = 0;
            for bar in 0..bars {
                while next < known_from.len() && known_from[next].0 <= bar {
                    latest = known_from[next].1;
                    next += 1;
                }
                panel.last_funding[[bar, coin]] = latest;
            }

            // A reading belongs to the bar it was taken in; of several
            // in one bar the latest stays.
            if let Some(positioning) = &mut panel.positioning {
                let mut sorted = part.positioning.clone();
                sorted.sort_by_key(|&(time, _)| time);
                for (time, [open_interest, top_traders, accounts]) in sorted {
                    let since_start = time - start_ms;
                    if since_start < 0 || since_start / step_ms >= bars as i64 {
                        continue;
                    }
                    let at = [(since_start / step_ms) as usize, coin];
                    positioning.open_interest[at] = open_interest;
                    positioning.top_traders[at] = top_traders;
                    positioning.accounts[at] = accounts;
                }
            }
            if let Some(flow) = &mut panel.flow {
                for &(time, values) in &part.flow {
                    let since_start = time - start_ms;
                    if since_start < 0
                        || since_start % step_ms != 0
                        || since_start / step_ms >= bars as i64
                    {
                        continue;
                    }
                    let at = [(since_start / step_ms) as usize, coin];
                    let tables = [
                        &mut flow.variance,
                        &mut flow.return_flow,
                        &mut flow.flow_squared,
                        &mut flow.late_return,
                        &mut flow.late_flow,
                        &mut flow.burst,
                    ];
                    for (table, value) in tables.into_iter().zip(values) {
                        table[at] = value;
                    }
                }
            }
            if let Some(depth) = &mut panel.depth {
                for &(time, values) in &part.depth {
                    let since_start = time - start_ms;
                    if since_start < 0
                        || since_start % step_ms != 0
                        || since_start / step_ms >= bars as i64
                    {
                        continue;
                    }
                    let at = [(since_start / step_ms) as usize, coin];
                    let tables = [
                        &mut depth.bid_1,
                        &mut depth.ask_1,
                        &mut depth.bid_5,
                        &mut depth.ask_5,
                    ];
                    for (table, value) in tables.into_iter().zip(values) {
                        table[at] = value;
                    }
                }
            }
            if let Some(premium) = &mut panel.premium {
                for &(time, value) in &part.premium {
                    let since_start = time - start_ms;
                    if since_start >= 0
                        && since_start % step_ms == 0
                        && since_start / step_ms < bars as i64
                    {
                        premium[[(since_start / step_ms) as usize, coin]] =
                            value;
                    }
                }
            }
        }
        panel
    }

    /// Loads every `<SYMBOL>.csv` in `dir` (with `<SYMBOL>.funding.csv`
    /// and `<SYMBOL>.metrics.csv` next to it, if present), sorted by name. `only` restricts the coins
    /// to the given names.
    pub fn load_dir(
        dir: &Path,
        step_ms: i64,
        only: Option<&[String]>,
    ) -> io::Result<Self> {
        let names: Vec<String> = candle_files(dir)?
            .into_iter()
            .filter(|name| only.is_none_or(|only| only.contains(name)))
            .collect();
        if names.is_empty() {
            return Err(invalid(format!(
                "no candle files (<SYMBOL>.csv) in {}",
                dir.display()
            )));
        }

        let parts = names
            .iter()
            .map(|name| CoinHistory::read(dir, name))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self::from_parts(&parts, step_ms))
    }

    pub fn n_bars(&self) -> usize {
        self.close.nrows()
    }

    pub fn n_coins(&self) -> usize {
        self.close.ncols()
    }

    /// Opening time of `bar` in milliseconds since 1970 (UTC).
    pub fn open_time_ms(&self, bar: usize) -> i64 {
        self.start_ms + bar as i64 * self.step_ms
    }

    /// Bars per year, to turn per-bar numbers into yearly ones.
    pub fn bars_per_year(&self) -> f64 {
        365.25 * 24.0 * HOUR_MS as f64 / self.step_ms as f64
    }

    /// The opening time of `bar` as `YYYY-MM-DD HH:MM` (UTC).
    pub fn date(&self, bar: usize) -> String {
        format_time(self.open_time_ms(bar))
    }
}

/// Milliseconds since 1970 as `YYYY-MM-DD HH:MM` (UTC).
pub fn format_time(ms: i64) -> String {
    let minutes = ms.div_euclid(60_000);
    let (days, minute_of_day) =
        (minutes.div_euclid(1440), minutes.rem_euclid(1440));
    // Days since 1970-01-01 to a calendar date (Howard Hinnant's
    // `civil_from_days`).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524
        - day_of_era / 146_096)
        / 365;
    let day_of_year =
        day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}",
        minute_of_day / 60,
        minute_of_day % 60
    )
}
