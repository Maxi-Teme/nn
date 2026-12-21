//! Trend following across asset classes: long what has been rising,
//! short (or out of) what has been falling, each sized to the same risk.
//!
//! The rule is about as old and as well tested as any in trading. Hold
//! an asset long while its price is above where it was a year ago, short
//! (or flat) while below. Markets tend to keep going in the direction
//! of the last months, because news is absorbed slowly and because
//! crowds pile in late; and in a long bear market the rule is out or
//! short, which is the protection people want from it. Moskowitz, Ooi
//! and Pedersen (2012, "Time series momentum") found it in 58 futures
//! markets from 1985; Hurst, Ooi and Pedersen took it back to 1880.
//!
//! The settings here are theirs, fixed before looking at any result in
//! this repository, so that nothing is fitted to the data it is tested
//! on:
//!
//! - the trend is the return over the last 12 months, or the average
//!   of the signs over 1, 3 and 12 months (windows in calendar days, so
//!   that assets trading on weekends and those that do not agree);
//! - each asset is sized so that on its own it would move about 40% a
//!   year, with its volatility estimated from the past (an exponential
//!   average of squared daily returns with a centre of mass of 60
//!   days), and the portfolio holds `1/N` of each;
//! - positions are reset once a week and traded a day after the
//!   decision.
//!
//! What the backtest leaves out: the interest a currency pays, dividends,
//! the roll of the metal futures, and the spread widening in a crash.

use std::fs;
use std::io;
use std::path::Path;

use ndarray::Array2;

use super::panel::format_time;

/// Daily closes of several assets on one calendar.
#[derive(Debug, Clone)]
pub struct MacroPanel {
    pub names: Vec<String>,
    /// Asset class of each: metal, energy, equity, fx, bond, crypto.
    pub classes: Vec<String>,
    /// Whether the asset trades as a perpetual on a DEX.
    pub dex: Vec<bool>,
    /// Days since 1970-01-01 of every row, the days on which at least
    /// one asset had a close.
    pub days: Vec<i64>,
    /// `days x assets`, `NaN` where the asset had no close that day.
    pub close: Array2<f64>,
}

/// `YYYY-MM-DD` as days since 1970-01-01.
pub fn parse_date(text: &str) -> Option<i64> {
    let mut parts = text.trim().split('-');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: i64 = parts.next()?.parse().ok()?;
    let day: i64 = parts.next()?.get(..2)?.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Howard Hinnant's `days_from_civil`.
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let year_of_era = y - era * 400;
    let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    let day_of_era =
        year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    Some(era * 146_097 + day_of_era - 719_468)
}

/// Parses `date, close` rows, with or without a header.
pub fn parse_daily(text: &str) -> io::Result<Vec<(i64, f64)>> {
    let mut rows = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split(',');
        let day = fields.next().and_then(parse_date);
        let close = fields.next().and_then(|f| f.trim().parse::<f64>().ok());
        match (day, close) {
            (Some(day), Some(close)) => rows.push((day, close)),
            _ if number == 0 => continue,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {}: bad row {line:?}", number + 1),
                ));
            }
        }
    }
    Ok(rows)
}

impl MacroPanel {
    /// Puts the series on the union of their days.
    pub fn from_series(
        names: Vec<String>,
        classes: Vec<String>,
        dex: Vec<bool>,
        series: &[Vec<(i64, f64)>],
    ) -> Self {
        let mut days: Vec<i64> =
            series.iter().flatten().map(|&(day, _)| day).collect();
        days.sort_unstable();
        days.dedup();
        let mut close = Array2::from_elem((days.len(), names.len()), f64::NAN);
        for (asset, rows) in series.iter().enumerate() {
            for &(day, value) in rows {
                if value > 0.0 && value.is_finite() {
                    let row = days.binary_search(&day).expect("day is listed");
                    close[[row, asset]] = value;
                }
            }
        }
        Self {
            names,
            classes,
            dex,
            days,
            close,
        }
    }

    /// Loads `assets.csv` and the `<NAME>.csv` files that
    /// `scripts/download_macro_data.py` wrote. `keep` decides by class
    /// which assets to load.
    pub fn load(dir: &Path, keep: impl Fn(&str) -> bool) -> io::Result<Self> {
        let list = fs::read_to_string(dir.join("assets.csv"))?;
        let (mut names, mut classes, mut dex, mut series) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for line in list.lines().skip(1) {
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() < 3 || !keep(fields[1]) {
                continue;
            }
            let path = dir.join(format!("{}.csv", fields[0]));
            if !path.exists() {
                continue;
            }
            names.push(fields[0].to_owned());
            classes.push(fields[1].to_owned());
            dex.push(fields[2] == "yes");
            series.push(parse_daily(&fs::read_to_string(path)?)?);
        }
        if names.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no assets in {}", dir.display()),
            ));
        }
        Ok(Self::from_series(names, classes, dex, &series))
    }

    pub fn n_days(&self) -> usize {
        self.days.len()
    }

    pub fn n_assets(&self) -> usize {
        self.names.len()
    }

    /// The day of row `t` as `YYYY-MM-DD`.
    pub fn date(&self, t: usize) -> String {
        format_time(self.days[t] * 86_400_000)[..10].to_owned()
    }

    /// Rows per year of this calendar.
    pub fn days_per_year(&self) -> f64 {
        let span = (self.days[self.n_days() - 1] - self.days[0]).max(1) as f64;
        self.n_days() as f64 / (span / 365.25)
    }

    /// Closes a year of `asset` over its own span.
    pub fn trading_days_per_year(&self, asset: usize) -> f64 {
        let quoted: Vec<i64> = (0..self.n_days())
            .filter(|&t| self.close[[t, asset]].is_finite())
            .map(|t| self.days[t])
            .collect();
        match (quoted.first(), quoted.last()) {
            (Some(first), Some(last)) if last > first => {
                (quoted.len() - 1) as f64 / ((last - first) as f64 / 365.25)
            }
            _ => 252.0,
        }
    }

    /// `days x assets`: the return since the asset's previous close, `0`
    /// on a day it had none (its price did not change for whoever held
    /// it), `NaN` before its first close.
    pub fn returns(&self) -> Array2<f64> {
        let mut out = Array2::from_elem(self.close.dim(), f64::NAN);
        for asset in 0..self.n_assets() {
            let mut last = f64::NAN;
            for t in 0..self.n_days() {
                let now = self.close[[t, asset]];
                if now.is_finite() {
                    out[[t, asset]] = if last.is_finite() {
                        now / last - 1.0
                    } else {
                        0.0
                    };
                    last = now;
                } else if last.is_finite() {
                    out[[t, asset]] = 0.0;
                }
            }
        }
        out
    }
}

/// Yearly volatility per day and asset as known at the end of that day:
/// an exponential average of the squared returns of the days the asset
/// traded, with centre of mass `com` trading days, scaled by the number
/// of days a year it trades (about 252 for a market with weekends off,
/// 365 for crypto). `NaN` until it has seen `warmup` trading days, and
/// again once it has gone [`STALE_DAYS`] without a close (a series that
/// stopped).
pub fn ewma_volatility(
    panel: &MacroPanel,
    returns: &Array2<f64>,
    com: f64,
    warmup: usize,
) -> Array2<f64> {
    let decay = com / (com + 1.0);
    let mut out = Array2::from_elem(returns.dim(), f64::NAN);
    for asset in 0..returns.ncols() {
        let per_year = panel.trading_days_per_year(asset);
        let (mut variance, mut seen) = (0.0, 0usize);
        let mut last_quote: Option<i64> = None;
        for t in 0..returns.nrows() {
            let r = returns[[t, asset]];
            if panel.close[[t, asset]].is_finite() {
                if r.is_finite() && last_quote.is_some() {
                    variance = if seen == 0 {
                        r * r
                    } else {
                        decay * variance + (1.0 - decay) * r * r
                    };
                    seen += 1;
                }
                last_quote = Some(panel.days[t]);
            }
            let fresh =
                last_quote.is_some_and(|day| panel.days[t] - day <= STALE_DAYS);
            if seen >= warmup && variance > 0.0 && fresh {
                out[[t, asset]] = (variance * per_year).sqrt();
            }
        }
    }
    out
}

/// Calendar days without a close after which an asset is no longer
/// traded.
pub const STALE_DAYS: i64 = 10;

/// How a position is chosen from the trend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// Always long, sized by risk: the yardstick, with no trend in it.
    LongOnly,
    /// Long while the 12-month trend is up, out while it is down: the
    /// "protection in bear markets" version.
    LongFlat,
    /// Long while the 12-month trend is up, short while it is down.
    LongShort,
    /// The average of the signs of the 1-, 3- and 12-month trends, long
    /// and short: a quicker turn at the cost of more trading.
    Blend,
}

impl Rule {
    pub const ALL: [Rule; 4] =
        [Rule::LongOnly, Rule::LongFlat, Rule::LongShort, Rule::Blend];

    pub fn name(self) -> &'static str {
        match self {
            Rule::LongOnly => "always long",
            Rule::LongFlat => "trend, long or out",
            Rule::LongShort => "trend, long or short",
            Rule::Blend => "trend 1-3-12 months",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrendConfig {
    pub rule: Rule,
    /// Calendar days in the long trend window.
    pub lookback: i64,
    /// Yearly volatility each asset is sized to on its own.
    pub asset_vol: f64,
    /// Most an asset's position may be, as a multiple of its share of
    /// the capital: a calm asset (a 2-year bond moves 2% a year) would
    /// otherwise be held at 20 times.
    pub max_leverage: f64,
    /// Calendar days between two decisions.
    pub rebalance: i64,
    /// Rows of the calendar between the decision and the trade: `1`
    /// trades at the next close.
    pub delay: usize,
    /// Cost per unit traded, in basis points.
    pub cost_bps: f64,
    /// Yearly funding a long position pays (a short receives it), as a
    /// fraction: on a DEX perpetual roughly an interest rate.
    pub funding: f64,
}

impl Default for TrendConfig {
    fn default() -> Self {
        Self {
            rule: Rule::LongShort,
            lookback: 365,
            asset_vol: 0.40,
            max_leverage: 5.0,
            rebalance: 7,
            delay: 1,
            cost_bps: 5.0,
            funding: 0.0,
        }
    }
}

/// The day-by-day record of a trend backtest, as fractions of the
/// capital.
#[derive(Debug, Clone, Default)]
pub struct TrendBook {
    /// Row of the panel of each entry.
    pub day: Vec<usize>,
    /// Profit from price changes.
    pub price: Vec<f64>,
    /// Funding paid (negative) or received.
    pub funding: Vec<f64>,
    pub costs: Vec<f64>,
    /// Sum of the absolute positions: the leverage.
    pub gross: Vec<f64>,
    /// Sum of the positions: how long the book is overall.
    pub net: Vec<f64>,
    /// Per asset: profit from price and funding, before costs.
    pub asset_profit: Vec<f64>,
    /// The positions after the last decision.
    pub last_weights: Vec<f64>,
    /// Day of the last decision.
    pub last_decision: usize,
}

impl TrendBook {
    pub fn total(&self) -> Vec<f64> {
        (0..self.price.len())
            .map(|i| self.price[i] + self.funding[i] - self.costs[i])
            .collect()
    }

    pub fn period(&self, keep: impl Fn(usize) -> bool) -> TrendBook {
        let mut part = TrendBook::default();
        for (i, &day) in self.day.iter().enumerate() {
            if keep(day) {
                part.day.push(day);
                part.price.push(self.price[i]);
                part.funding.push(self.funding[i]);
                part.costs.push(self.costs[i]);
                part.gross.push(self.gross[i]);
                part.net.push(self.net[i]);
            }
        }
        part
    }

    /// Yearly return (compounded), yearly volatility, Sharpe ratio (no
    /// risk-free rate taken off), largest fall from a peak (on the
    /// compounded curve) and the average leverage.
    pub fn summary(&self, days_per_year: f64) -> TrendSummary {
        let total = self.total();
        let n = total.len().max(1) as f64;
        let (mean, std) = super::metrics::mean_std(&total);
        let mut wealth: f64 = 1.0;
        let (mut peak, mut fall) = (1.0f64, 0.0f64);
        for r in &total {
            wealth *= 1.0 + r;
            peak = peak.max(wealth);
            fall = fall.max(1.0 - wealth / peak);
        }
        let years = n / days_per_year;
        TrendSummary {
            annual: wealth.max(1e-12).powf(1.0 / years.max(1e-9)) - 1.0,
            volatility: std * days_per_year.sqrt(),
            sharpe: if std > 0.0 {
                mean / std * days_per_year.sqrt()
            } else {
                0.0
            },
            max_drawdown: fall,
            leverage: self.gross.iter().sum::<f64>() / n,
            costs: self.costs.iter().sum::<f64>() / n * days_per_year,
            funding: self.funding.iter().sum::<f64>() / n * days_per_year,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrendSummary {
    pub annual: f64,
    pub volatility: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub leverage: f64,
    pub costs: f64,
    pub funding: f64,
}

/// The trend of an asset at the end of row `t` over the last `window`
/// calendar days: the growth of an index of its returns since the last
/// row at least that old, `NaN` without enough history.
fn trend(
    panel: &MacroPanel,
    level: &Array2<f64>,
    t: usize,
    asset: usize,
    window: i64,
) -> f64 {
    let back = panel.days.partition_point(|&d| d <= panel.days[t] - window);
    if back == 0 {
        return f64::NAN;
    }
    level[[t, asset]] / level[[back - 1, asset]] - 1.0
}

/// `+1`, `-1`, `0` for no change, `NaN` for unknown.
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// Runs the rule over the rows `days` of the panel for the assets that
/// `allowed` marks. The book starts at the first decision that can hold
/// anything, so a run over assets that came later (crypto) does not
/// count the years before them.
pub fn run_trend(
    panel: &MacroPanel,
    returns: &Array2<f64>,
    volatility: &Array2<f64>,
    days: std::ops::Range<usize>,
    allowed: &[bool],
    config: &TrendConfig,
) -> TrendBook {
    let assets = panel.n_assets();
    // An index of each asset's returns, so that trends span the days it
    // did not trade.
    let mut level = Array2::from_elem(returns.dim(), f64::NAN);
    for asset in 0..assets {
        let mut value = f64::NAN;
        for t in 0..panel.n_days() {
            let r = returns[[t, asset]];
            if r.is_finite() {
                value = if value.is_finite() {
                    value * (1.0 + r)
                } else {
                    1.0
                };
            }
            level[[t, asset]] = value;
        }
    }

    let mut book = TrendBook {
        asset_profit: vec![0.0; assets],
        ..TrendBook::default()
    };
    let mut weights = vec![0.0; assets];
    // Decisions waiting to be traded: (day of the trade, positions).
    let mut pending: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut next_decision = i64::MIN;
    let mut started = false;
    for t in days {
        // The day's profit on what was held coming into it.
        let elapsed = if t > 0 {
            (panel.days[t] - panel.days[t - 1]) as f64
        } else {
            1.0
        };
        let (mut price, mut funding) = (0.0, 0.0);
        for asset in 0..assets {
            let w = weights[asset];
            if w == 0.0 {
                continue;
            }
            let r = returns[[t, asset]];
            let gain = if r.is_finite() { w * r } else { 0.0 };
            let paid = -w * config.funding * elapsed / 365.0;
            price += gain;
            funding += paid;
            book.asset_profit[asset] += gain + paid;
        }
        // Trades due today, at today's close.
        let mut cost = 0.0;
        if let Some(index) = pending.iter().position(|(day, _)| *day == t) {
            let (_, target) = pending.remove(index);
            for (w, new) in weights.iter_mut().zip(target) {
                cost += (new - *w).abs() * config.cost_bps * 1e-4;
                *w = new;
            }
        }
        // A decision at today's close.
        if panel.days[t] >= next_decision {
            let signals: Vec<f64> = (0..assets)
                .map(|asset| {
                    let vol = volatility[[t, asset]];
                    if !allowed[asset] || !vol.is_finite() {
                        return f64::NAN;
                    }
                    let year = trend(panel, &level, t, asset, config.lookback);
                    match config.rule {
                        Rule::LongOnly => {
                            if year.is_finite() {
                                1.0
                            } else {
                                f64::NAN
                            }
                        }
                        Rule::LongFlat => {
                            if year.is_finite() {
                                f64::from(u8::from(year > 0.0))
                            } else {
                                f64::NAN
                            }
                        }
                        Rule::LongShort => sign(year),
                        Rule::Blend => {
                            let windows = [
                                config.lookback / 12,
                                config.lookback / 4,
                                config.lookback,
                            ];
                            windows
                                .iter()
                                .map(|&w| {
                                    sign(trend(panel, &level, t, asset, w))
                                })
                                .sum::<f64>()
                                / 3.0
                        }
                    }
                })
                .collect();
            let active = signals.iter().filter(|s| s.is_finite()).count();
            let target: Vec<f64> = (0..assets)
                .map(|asset| {
                    let s = signals[asset];
                    if !s.is_finite() || active == 0 {
                        return 0.0;
                    }
                    let size = (config.asset_vol / volatility[[t, asset]])
                        .min(config.max_leverage);
                    s * size / active as f64
                })
                .collect();
            if active > 0 {
                started = true;
                next_decision = panel.days[t] + config.rebalance;
            }
            book.last_decision = t;
            book.last_weights = target.clone();
            pending.push((t + config.delay, target));
            if config.delay == 0 {
                let (_, target) = pending.pop().expect("just pushed");
                for (w, new) in weights.iter_mut().zip(target) {
                    cost += (new - *w).abs() * config.cost_bps * 1e-4;
                    *w = new;
                }
            }
        }
        if !started {
            continue;
        }
        book.day.push(t);
        book.price.push(price);
        book.funding.push(funding);
        book.costs.push(cost);
        book.gross.push(weights.iter().map(|w| w.abs()).sum());
        book.net.push(weights.iter().sum());
    }
    book
}
