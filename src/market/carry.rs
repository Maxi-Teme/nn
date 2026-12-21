//! Funding carry between two venues: the same coin long on one, short on
//! the other.
//!
//! A perpetual future has no expiry, so a funding payment keeps its
//! price near the coin's: every hour the side the market leans to pays
//! the other. Each venue sets its own rate from its own traders, and the
//! rates differ. Holding a coin short where funding is high and long
//! where it is low collects the gap, and the two positions cancel each
//! other's price moves.
//!
//! That is the whole idea, and three things decide whether it pays:
//!
//! - **Does the gap last?** A gap that flips every few hours is gone
//!   before it has paid for the trade. [`FundingPanel::persistence`]
//!   measures how well the gap of the last day predicts the next.
//! - **Costs.** Opening and closing is four trades, two per venue. At a
//!   taker fee of 4.5 bp on Hyperliquid a round trip costs about 10 bp,
//!   so a gap of 10% a year (0.27 bp a day) needs a month to pay for it.
//! - **What is not counted here.** The two prices are not exactly equal
//!   (the gap between them, the basis, moves a little), each leg needs
//!   its own margin and can be liquidated in a violent move if the
//!   leverage is high, and capital sits on two venues.
//!
//! The backtest ([`run_carry`]) holds at most `slots` coins at a time,
//! each with `1 / slots` of the capital as the size of either leg. Its
//! numbers are per unit of that size, so they are what the capital earns
//! at a leverage of one per leg; at two per leg, the same profit needs
//! half the capital.

use std::fs;
use std::io;
use std::ops::Range;
use std::path::Path;

use ndarray::Array2;

use super::panel::{HOUR_MS, format_time};

/// Hourly funding rates of the same coins on two venues.
#[derive(Debug, Clone)]
pub struct FundingPanel {
    pub coins: Vec<String>,
    /// Venue names, `[a, b]`.
    pub venues: [String; 2],
    /// Time of the payment of bar 0, in milliseconds since 1970 (UTC).
    /// Bar `t` is the payment `t` hours later, for holding the position
    /// through the hour before it.
    pub start_ms: i64,
    /// `bars x coins` per venue: the rate paid at that bar by longs to
    /// shorts, as a fraction of the position (negative: shorts pay).
    /// `NaN` where the venue did not list the coin.
    pub rates: [Array2<f64>; 2],
    /// `bars x coins`: venue `a`'s premium (its price against the
    /// coin's), `NaN` where unknown.
    pub premium: Array2<f64>,
}

/// One coin's payments on one venue: time in ms, rate and, if known,
/// premium (`NaN` if not).
pub type Payments = Vec<(i64, f64, f64)>;

/// Parses `time_ms, rate[, premium]` rows, with or without a header.
pub fn parse_payments(text: &str) -> io::Result<Payments> {
    let mut rows = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        let time = fields[0].parse::<i64>();
        let rate = fields.get(1).and_then(|f| f.parse::<f64>().ok());
        match (time, rate) {
            (Ok(time), Some(rate)) => {
                let premium = fields
                    .get(2)
                    .and_then(|f| f.parse::<f64>().ok())
                    .unwrap_or(f64::NAN);
                rows.push((time, rate, premium));
            }
            _ if number == 0 => continue, // header
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("line {}: bad funding row", number + 1),
                ));
            }
        }
    }
    Ok(rows)
}

impl FundingPanel {
    /// Puts the payments of the coins on one hourly clock. `a[i]` and
    /// `b[i]` are coin `i` on the two venues. Times are rounded to the
    /// hour: venues stamp a payment a few milliseconds after it. Rows
    /// with rate and premium both exactly 0 (Hyperliquid's delisted
    /// coins) count as hours the venue did not list the coin.
    ///
    /// # Panics
    ///
    /// Panics if there is no payment at all, or the lists differ in
    /// length.
    pub fn from_payments(
        coins: Vec<String>,
        venues: [String; 2],
        a: &[Payments],
        b: &[Payments],
    ) -> Self {
        assert!(a.len() == coins.len() && b.len() == coins.len());
        let hour = |ms: i64| (ms + HOUR_MS / 2).div_euclid(HOUR_MS);
        let hours = || {
            a.iter()
                .chain(b)
                .flat_map(|rows| rows.iter().map(|row| hour(row.0)))
        };
        let first = hours().min().expect("at least one payment");
        let last = hours().max().expect("at least one payment");
        let shape = ((last - first + 1) as usize, coins.len());
        let nan = || Array2::from_elem(shape, f64::NAN);
        let mut panel = Self {
            coins,
            venues,
            start_ms: first * HOUR_MS,
            rates: [nan(), nan()],
            premium: nan(),
        };
        for (venue, lists) in [a, b].into_iter().enumerate() {
            for (coin, rows) in lists.iter().enumerate() {
                for &(time, rate, premium) in rows {
                    // Hyperliquid keeps reporting a delisted coin every
                    // hour with rate and premium exactly 0; no live market
                    // pays exactly that. Count those hours as not listed.
                    if rate == 0.0 && premium == 0.0 {
                        continue;
                    }
                    let bar = (hour(time) - first) as usize;
                    panel.rates[venue][[bar, coin]] = rate;
                    if venue == 0 {
                        panel.premium[[bar, coin]] = premium;
                    }
                }
            }
        }
        panel
    }

    /// Loads what `scripts/download_dex_funding.py` wrote: `coins.csv`
    /// and `<venue>/<COIN>.funding.csv` for both venues. Coins without a
    /// file on either venue are left out.
    pub fn load(dir: &Path, venues: [&str; 2]) -> io::Result<Self> {
        let list = fs::read_to_string(dir.join("coins.csv"))?;
        let mut coins = Vec::new();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for line in list.lines().skip(1) {
            let Some(coin) = line.split(',').next().filter(|c| !c.is_empty())
            else {
                continue;
            };
            let read = |venue: &str| -> io::Result<Option<Payments>> {
                let path = dir.join(venue).join(format!("{coin}.funding.csv"));
                if !path.exists() {
                    return Ok(None);
                }
                parse_payments(&fs::read_to_string(path)?).map(Some)
            };
            if let (Some(x), Some(y)) = (read(venues[0])?, read(venues[1])?)
                && !x.is_empty()
                && !y.is_empty()
            {
                coins.push(coin.to_owned());
                a.push(x);
                b.push(y);
            }
        }
        if coins.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "no coin with funding on both venues in {}",
                    dir.display()
                ),
            ));
        }
        Ok(Self::from_payments(
            coins,
            venues.map(str::to_owned),
            &a,
            &b,
        ))
    }

    /// The same panel with only the coins `keep` accepts.
    #[must_use]
    pub fn only(&self, keep: impl Fn(&str) -> bool) -> Self {
        let columns: Vec<usize> = (0..self.n_coins())
            .filter(|&c| keep(&self.coins[c]))
            .collect();
        let pick =
            |table: &Array2<f64>| table.select(ndarray::Axis(1), &columns);
        Self {
            coins: columns.iter().map(|&c| self.coins[c].clone()).collect(),
            venues: self.venues.clone(),
            start_ms: self.start_ms,
            rates: [pick(&self.rates[0]), pick(&self.rates[1])],
            premium: pick(&self.premium),
        }
    }

    pub fn n_bars(&self) -> usize {
        self.rates[0].nrows()
    }

    pub fn n_coins(&self) -> usize {
        self.coins.len()
    }

    /// Time of the payment of `bar` as `YYYY-MM-DD HH:MM` (UTC).
    pub fn date(&self, bar: usize) -> String {
        format_time(self.start_ms + bar as i64 * HOUR_MS)
    }

    /// `bars x coins`: rate on venue `a` minus rate on venue `b`. What a
    /// position short on `a` and long on `b` earns per hour (before
    /// costs). `NaN` where either rate is missing.
    pub fn gap(&self) -> Array2<f64> {
        &self.rates[0] - &self.rates[1]
    }

    /// How well the average gap of the last `window` hours predicts the
    /// average gap of the next `window` hours: their correlation over all
    /// coins and every `window`-th bar. Near 1: the gap lasts, and is
    /// worth chasing. Near 0: it is noise.
    pub fn persistence(&self, window: usize) -> f64 {
        let gap = self.gap();
        let (mut past, mut next) = (Vec::new(), Vec::new());
        for coin in 0..self.n_coins() {
            let column: Vec<f64> = gap.column(coin).to_vec();
            let mean = |range: Range<usize>| {
                let values: Vec<f64> = column[range]
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .collect();
                if values.len() * 2 < window {
                    f64::NAN
                } else {
                    values.iter().sum::<f64>() / values.len() as f64
                }
            };
            let mut t = window;
            while t + window <= column.len() {
                let (p, n) = (mean(t - window..t), mean(t..t + window));
                if p.is_finite() && n.is_finite() {
                    past.push(p);
                    next.push(n);
                }
                t += window;
            }
        }
        super::metrics::correlation(&past, &next)
    }
}

/// The average of the last `window` values up to and including each
/// bar, per coin, over the finite ones; `NaN` while fewer than half of
/// them are known.
pub fn trailing_mean(table: &Array2<f64>, window: usize) -> Array2<f64> {
    let (bars, coins) = table.dim();
    let mut out = Array2::from_elem((bars, coins), f64::NAN);
    for coin in 0..coins {
        let (mut sum, mut count) = (0.0, 0usize);
        for t in 0..bars {
            let value = table[[t, coin]];
            if value.is_finite() {
                sum += value;
                count += 1;
            }
            if t >= window {
                let old = table[[t - window, coin]];
                if old.is_finite() {
                    sum -= old;
                    count -= 1;
                }
            }
            if count * 2 >= window.min(t + 1) && count > 0 {
                out[[t, coin]] = sum / count as f64;
            }
        }
    }
    out
}

/// How to trade the gap.
#[derive(Debug, Clone)]
pub struct CarryConfig {
    /// Most coins held at once. Each open coin's legs are `1 / slots` of
    /// the capital.
    pub slots: usize,
    /// Hours a new position is expected to stay open. A coin is opened
    /// only if its predicted gap times this pays for the round trip.
    pub hold: usize,
    /// Cost of opening and later closing one position (all four trades),
    /// as a fraction of the size of one leg.
    pub round_trip: f64,
    /// Bars between the decision and the trade (0: the position is in
    /// place for the very next hour).
    pub delay: usize,
}

/// The hour-by-hour record of a carry backtest, per unit of capital.
#[derive(Debug, Clone, Default)]
pub struct CarryBook {
    /// The bar each entry was paid at.
    pub bar: Vec<usize>,
    /// Funding gap earned per bar, before costs.
    pub earned: Vec<f64>,
    /// Trading costs per bar.
    pub costs: Vec<f64>,
    /// Coins open per bar.
    pub open: Vec<usize>,
    /// Positions opened.
    pub trades: usize,
    /// Per coin: gap earned before costs and hours held.
    pub coin_earned: Vec<f64>,
    pub coin_hours: Vec<usize>,
    /// Per coin: hours held short on venue `a` (and long on `b`).
    pub coin_short_a: Vec<usize>,
}

impl CarryBook {
    /// Profit per bar after costs.
    pub fn net(&self) -> Vec<f64> {
        self.earned
            .iter()
            .zip(&self.costs)
            .map(|(e, c)| e - c)
            .collect()
    }

    /// Appends a later stretch, for example the next fold.
    pub fn extend(&mut self, later: CarryBook) {
        self.bar.extend(later.bar);
        self.earned.extend(later.earned);
        self.costs.extend(later.costs);
        self.open.extend(later.open);
        self.trades += later.trades;
        let coins = later.coin_earned.len();
        self.coin_earned.resize(coins, 0.0);
        self.coin_hours.resize(coins, 0);
        self.coin_short_a.resize(coins, 0);
        for coin in 0..coins {
            self.coin_earned[coin] += later.coin_earned[coin];
            self.coin_hours[coin] += later.coin_hours[coin];
            self.coin_short_a[coin] += later.coin_short_a[coin];
        }
    }

    /// The part whose bars pass `keep`, for example one month. The per-
    /// coin totals and the count of trades are not split and stay empty.
    pub fn period(&self, keep: impl Fn(usize) -> bool) -> CarryBook {
        let mut part = CarryBook::default();
        for (i, &bar) in self.bar.iter().enumerate() {
            if keep(bar) {
                part.bar.push(bar);
                part.earned.push(self.earned[i]);
                part.costs.push(self.costs[i]);
                part.open.push(self.open[i]);
            }
        }
        part
    }

    /// Yearly numbers: profit after costs, earned, costs (all as
    /// fractions of the capital), Sharpe ratio, largest fall, and the
    /// average share of the slots in use.
    pub fn summary(&self, slots: usize) -> CarrySummary {
        let per_year = 365.25 * 24.0;
        let net = self.net();
        let n = net.len().max(1) as f64;
        let mean = |series: &[f64]| series.iter().sum::<f64>() / n;
        let (m, s) = super::metrics::mean_std(&net);
        let (mut peak, mut total, mut fall) = (0.0f64, 0.0, 0.0f64);
        for value in &net {
            total += value;
            peak = peak.max(total);
            fall = fall.max(peak - total);
        }
        CarrySummary {
            hours: net.len(),
            net_annual: mean(&net) * per_year,
            earned_annual: mean(&self.earned) * per_year,
            costs_annual: mean(&self.costs) * per_year,
            sharpe: if s > 0.0 {
                m / s * per_year.sqrt()
            } else {
                0.0
            },
            max_drawdown: fall,
            used: self.open.iter().sum::<usize>() as f64 / n / slots as f64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CarrySummary {
    pub hours: usize,
    pub net_annual: f64,
    pub earned_annual: f64,
    pub costs_annual: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub used: f64,
}

/// Trades the gap over the decision bars `bars`.
///
/// `signal` (`bars x coins`) is the gap expected per hour from now on,
/// known at the bar; `NaN` where there is none. At every bar:
///
/// - an open coin is closed when its signal turns against it or is
///   lost, or when either venue stops paying funding for it;
/// - free slots are filled with the coins whose expected gap over `hold`
///   hours most exceeds the round trip, if any does.
///
/// Positive weight in `positions` means short on venue `a`, long on `b`.
/// `positions` is the book at the start and is updated, so that folds
/// can follow one another. Costs: half the round trip on opening, half
/// on closing.
pub fn run_carry(
    gap: &Array2<f64>,
    signal: &Array2<f64>,
    bars: Range<usize>,
    config: &CarryConfig,
    positions: &mut Vec<i8>,
) -> CarryBook {
    let coins = gap.ncols();
    positions.resize(coins, 0);
    let mut book = CarryBook {
        coin_earned: vec![0.0; coins],
        coin_hours: vec![0; coins],
        coin_short_a: vec![0; coins],
        ..CarryBook::default()
    };
    let size = 1.0 / config.slots as f64;
    let half = config.round_trip / 2.0 * size;
    for t in bars {
        let paid = t + config.delay + 1;
        if paid >= gap.nrows() {
            break;
        }
        let mut cost = 0.0;
        // Close what no longer pays, or can no longer be held.
        for coin in 0..coins {
            let side = positions[coin];
            if side == 0 {
                continue;
            }
            let s = signal[[t, coin]];
            let listed = gap[[paid, coin]].is_finite();
            if !listed || !s.is_finite() || s * f64::from(side) <= 0.0 {
                positions[coin] = 0;
                cost += half;
            }
        }
        // Fill free slots, best first.
        let held = positions.iter().filter(|&&p| p != 0).count();
        if held < config.slots {
            let mut candidates: Vec<(usize, f64)> = (0..coins)
                .filter(|&coin| positions[coin] == 0)
                .filter(|&coin| gap[[paid, coin]].is_finite())
                .map(|coin| (coin, signal[[t, coin]]))
                .filter(|(_, s)| {
                    s.is_finite()
                        && s.abs() * config.hold as f64 > config.round_trip
                })
                .collect();
            candidates.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            for &(coin, s) in candidates.iter().take(config.slots - held) {
                positions[coin] = if s > 0.0 { 1 } else { -1 };
                cost += half;
                book.trades += 1;
            }
        }
        let mut earned = 0.0;
        let mut open = 0;
        for coin in 0..coins {
            let side = positions[coin];
            if side == 0 {
                continue;
            }
            let value = f64::from(side) * gap[[paid, coin]] * size;
            earned += value;
            open += 1;
            book.coin_earned[coin] += value;
            book.coin_hours[coin] += 1;
            if side > 0 {
                book.coin_short_a[coin] += 1;
            }
        }
        book.bar.push(paid);
        book.earned.push(earned);
        book.costs.push(cost);
        book.open.push(open);
    }
    book
}

/// Closes everything in `positions` at the end of a backtest: the last
/// entry of `book` pays for it.
pub fn close_all(
    book: &mut CarryBook,
    positions: &mut [i8],
    config: &CarryConfig,
) {
    let open = positions.iter().filter(|&&p| p != 0).count();
    if let Some(last) = book.costs.last_mut() {
        *last += open as f64 * config.round_trip / 2.0 / config.slots as f64;
    }
    positions.iter_mut().for_each(|p| *p = 0);
}

/// Hours over which the gap and the rates are averaged for
/// [`carry_features`].
pub const FEATURE_WINDOWS: [usize; 5] = [8, 24, 72, 168, 720];

/// What a model gets to predict the gap from, per bar and coin, all
/// known at the bar: the gap now and averaged over [`FEATURE_WINDOWS`],
/// each venue's rate over the last day, and venue `a`'s premium now and
/// over the last day. In basis points per hour. Returns the names and
/// one `bars x coins` table per feature.
pub fn carry_features(panel: &FundingPanel) -> (Vec<String>, Vec<Array2<f64>>) {
    let bp = |table: Array2<f64>| table * 1e4;
    let gap = panel.gap();
    let mut names = vec!["gap_1".to_owned()];
    let mut tables = vec![bp(gap.clone())];
    for window in FEATURE_WINDOWS {
        names.push(format!("gap_{window}"));
        tables.push(bp(trailing_mean(&gap, window)));
    }
    for (venue, name) in panel.venues.iter().enumerate() {
        names.push(format!("{name}_24"));
        tables.push(bp(trailing_mean(&panel.rates[venue], 24)));
    }
    names.push(format!("{}_premium", panel.venues[0]));
    tables.push(bp(panel.premium.clone()));
    names.push(format!("{}_premium_24", panel.venues[0]));
    tables.push(bp(trailing_mean(&panel.premium, 24)));
    (names, tables)
}

/// `bars x coins`: the average gap paid over the `hours` bars after each
/// bar, `NaN` unless all of them are known. The target of the model.
pub fn forward_mean(gap: &Array2<f64>, hours: usize) -> Array2<f64> {
    let (bars, coins) = gap.dim();
    let mut out = Array2::from_elem((bars, coins), f64::NAN);
    for coin in 0..coins {
        for t in 0..bars.saturating_sub(hours) {
            let values = gap.slice(ndarray::s![t + 1..=t + hours, coin]);
            if values.iter().all(|v| v.is_finite()) {
                out[[t, coin]] = values.sum() / hours as f64;
            }
        }
    }
    out
}
