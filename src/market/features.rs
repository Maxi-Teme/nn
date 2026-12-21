//! From candles to training samples.
//!
//! One sample is one coin at the close of one bar: a row of features that
//! were all known at that moment, and as target what the coin did next
//! *relative to the other coins*.
//!
//! # Why relative?
//!
//! Most of a coin's hourly move is the whole market moving. Whether the
//! market goes up next hour is the hardest thing to predict and the first
//! thing everybody tries. Which coins do a little better than the others
//! is a different question, and a strategy built on it (buy the predicted
//! winners, sell the predicted losers) does not care where the market
//! goes. So the target is a coin's forward move minus the average forward
//! move of all coins, and most features are likewise a coin's value minus
//! the average over coins.
//!
//! # Why divide by volatility first?
//!
//! A 1% move is an ordinary hour for a small coin and a rare one for
//! Bitcoin. Returns are divided by the coin's own recent volatility, so a
//! value of 1 means "one typical move" for every coin.
//!
//! The order matters: divide first, then subtract the average. When the
//! market rises 1%, Bitcoin typically rises 0.8% and a small coin 1.5%.
//! In percent Bitcoin "underperformed", although nothing happened except
//! the market moving. In typical moves both made about the same move, and
//! subtracting the average leaves roughly zero for both, as it should.
//!
//! # What a position earns is not only the price
//!
//! Whoever holds a perpetual future also pays or receives funding every
//! few hours. For most coins on most days that is small change. For a
//! coin that everybody is short it is not: shorts can pay half a percent
//! a day and more, which is why "sell what is overheated" looks better
//! on a price chart than in an account. So the forward move of the
//! target is the price change *minus the funding a long position pays*
//! over the holding period ([`FeatureConfig::funding_in_target`]). A
//! model trained on that learns to leave a short alone when holding it
//! costs more than the price is likely to give.
//!
//! # No peeking
//!
//! Every feature of bar `t` uses candles up to and including bar `t`
//! only. The test `features_do_not_see_the_future` changes later candles
//! and checks that nothing moves.
//!
//! That includes *which* coins have a sample. A coin gets one whenever
//! its features are complete, also in its last hours before it stops
//! trading, when the target cannot be computed any more. Such samples
//! have no target (`NaN`) and are left out of training, but a model
//! still has to predict for them and a backtest still has to hold the
//! coin. Dropping them would quietly step out of every dying coin one
//! holding period before the end, which no trader can do.

use std::f64::consts::TAU;
use std::ops::Range;

use ndarray::Array2;

use super::metrics::wide;
use super::panel::{HOUR_MS, Panel};
use crate::Float;

/// How samples are built.
#[derive(Debug, Clone)]
pub struct FeatureConfig {
    /// Bars the position is held: the target is the return over the next
    /// `horizon` bars.
    pub horizon: usize,
    /// Bars between the features and the trade. 0 trades at the close the
    /// features were computed from. 1 waits a full bar, a harsh check of
    /// how quickly a signal fades.
    pub delay: usize,
    /// Bars of the long volatility window (default one week of hours).
    pub long_window: usize,
    /// Bars of the short window (default one day of hours).
    pub short_window: usize,
    /// Bars of the slow window (default 30 days of hours). The slow
    /// signals look back over this and over three times this.
    pub slow_window: usize,
    /// Which optional groups of signals are built on top of the basic
    /// ones (default: all that need nothing but candles).
    pub groups: Vec<FeatureGroup>,
    /// Whether the target counts funding: the price change minus what a
    /// long position pays in funding while it is held (default). Without
    /// it the target is the price change alone, and a backtest that
    /// charges funding is charging for something the model never saw.
    pub funding_in_target: bool,
    /// A bar is used only if at least this many coins have features, and
    /// has targets only if at least this many coins have one: "relative
    /// to the other coins" means little with two coins.
    pub min_coins: usize,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            horizon: 1,
            delay: 0,
            long_window: 168,
            short_window: 24,
            slow_window: 720,
            groups: vec![FeatureGroup::Slow, FeatureGroup::Risk],
            funding_in_target: true,
            min_coins: 5,
        }
    }
}

/// Features and targets are cut off at this many typical moves, so that
/// one flash crash cannot dominate a fit.
pub const CLIP: f64 = 5.0;

/// Per-coin features, each made relative to the average over coins.
const COIN_FEATURES: [&str; 15] = [
    "ret_1",
    "ret_4",
    "ret_short",
    "ret_mid",
    "ret_long",
    "vol_ratio",
    "volume_1",
    "volume_short",
    "taker_1",
    "taker_short",
    "range_1",
    "close_location",
    "funding_last",
    "funding_short",
    "range_position",
];
/// An optional group of signals per coin. Like the basic ones each is
/// made relative to the average over the bar's coins. A coin that lacks
/// the history for one of them is treated as average in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureGroup {
    /// What happened over the last one to three months: the basic
    /// signals look back a week at most.
    Slow,
    /// What kind of coin it is right now: wild or calm, heavily or
    /// thinly traded, moving with the market or on its own.
    Risk,
    /// Who holds what: open interest and the long/short ratios of large
    /// accounts and of all accounts. Needs a panel with
    /// [`Positioning`](super::Positioning); without it every coin counts
    /// as average.
    Positioning,
    /// How far the perpetual trades above or below the coin's own price
    /// now and on average over the last day and week. A perpetual far
    /// above its coin is one that eager buyers have pushed there. Needs
    /// a panel with [`Panel::premium`].
    Premium,
    /// What happened inside the hours, from 5-minute candles: whether
    /// prices moved with the takers' flow, whether the hour's moves
    /// reverted or ran within it, the last quarter hour's move and flow,
    /// and whether trading came in bursts. Needs a panel with
    /// [`Panel::flow`](super::Panel::flow).
    Flow,
    /// The order book: whether more money waits to buy or to sell near
    /// the price, how that changed over the day, and how deep the book
    /// is against what trades. Needs a panel with
    /// [`Panel::depth`](super::Panel::depth), which Binance has from
    /// 2023 on.
    Depth,
}

impl FeatureGroup {
    /// The group called `name` (`slow`, `risk`, `positioning`,
    /// `premium`, `flow`, `depth`).
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "slow" => Some(Self::Slow),
            "risk" => Some(Self::Risk),
            "positioning" => Some(Self::Positioning),
            "premium" => Some(Self::Premium),
            "flow" => Some(Self::Flow),
            "depth" => Some(Self::Depth),
            _ => None,
        }
    }

    /// The names of the group's signals, in column order.
    pub fn names(self) -> &'static [&'static str] {
        match self {
            Self::Slow => &[
                "ret_month",
                "ret_quarter",
                "below_high",
                "vol_trend",
                "volume_trend",
                "age",
            ],
            Self::Risk => &[
                "sigma_level",
                "volume_level",
                "beta",
                "own_ret_short",
                "own_ret_long",
                "max_jump",
                "skew",
            ],
            Self::Positioning => &[
                "oi_change_short",
                "oi_change_long",
                "oi_to_volume",
                "top_traders",
                "accounts",
                "accounts_change",
            ],
            Self::Premium => &["premium", "premium_short", "premium_long"],
            Self::Flow => &[
                "flow_impact",
                "noise_ratio",
                "late_move",
                "late_flow",
                "burst",
            ],
            Self::Depth => &[
                "book_imbalance",
                "book_imbalance_wide",
                "imbalance_change",
                "book_to_volume",
                "book_change",
            ],
        }
    }
}

/// Column of the last bar's relative move, which the rule "fade the last
/// bar" uses.
pub const RET_1: usize = 0;
/// Column of the relative move over the short window (a day of hourly
/// bars), which the rule "follow the last day" uses.
pub const RET_SHORT: usize = 2;

/// Market-wide features, the same for every coin of a bar. A linear model
/// cannot use them for a relative target; a network can, through
/// interactions ("reversal is stronger when the market is wild").
const MARKET_FEATURES: [&str; 10] = [
    "market_ret_1",
    "market_ret_short",
    "market_ret_long",
    "market_vol_ratio",
    "market_taker_1",
    "dispersion_short",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
];

/// Samples, sorted by bar and then by coin. A sample without a target
/// (see [`Dataset::has_target`]) is one to predict for, not to train on.
#[derive(Debug, Clone)]
pub struct Dataset {
    pub feature_names: Vec<String>,
    /// `samples x features`.
    pub x: Array2<Float>,
    /// `samples x 1`: the forward move (return over the horizon, less
    /// funding if [`FeatureConfig::funding_in_target`], divided by the
    /// coin's volatility) minus the average forward move of the
    /// bar's coins, clipped to ±[`CLIP`]. `NaN` where the coin has no
    /// price at the start or the end of the holding period.
    pub y: Array2<Float>,
    /// Bar of each sample.
    pub bar: Vec<usize>,
    /// Coin (column of the panel) of each sample.
    pub coin: Vec<usize>,
    /// The target of each sample before clipping (`NaN` if it has none).
    pub relative_move: Vec<f64>,
    /// `bars x coins`: the volatility per bar of every coin as estimated
    /// at that bar, `NaN` where there is not enough history.
    pub sigma: Array2<f64>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.bar.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bar.is_empty()
    }

    pub fn n_features(&self) -> usize {
        self.x.ncols()
    }

    /// The sample rows whose bar lies in `bars`.
    pub fn rows(&self, bars: &Range<usize>) -> Range<usize> {
        let start = self.bar.partition_point(|&b| b < bars.start);
        let end = self.bar.partition_point(|&b| b < bars.end);
        start..end
    }

    /// Whether the sample has a target, that is, whether what the coin
    /// did next is known.
    pub fn has_target(&self, row: usize) -> bool {
        self.relative_move[row].is_finite()
    }

    /// Those of the sample rows `rows` that have a target: the ones a
    /// model can be fitted to or scored on.
    pub fn with_target(&self, rows: &Range<usize>) -> Vec<usize> {
        rows.clone().filter(|&row| self.has_target(row)).collect()
    }

    /// The first and one-past-the-last bar that have samples.
    pub fn bar_range(&self) -> Range<usize> {
        match (self.bar.first(), self.bar.last()) {
            (Some(&first), Some(&last)) => first..last + 1,
            _ => 0..0,
        }
    }
}

/// Sum over the last `window` entries ending at each position; `NaN` while
/// the window is not full or contains a `NaN`.
pub(super) fn rolling_sum(series: &[f64], window: usize) -> Vec<f64> {
    let mut sum = 0.0;
    let mut missing = 0usize;
    let mut out = vec![f64::NAN; series.len()];
    for t in 0..series.len() {
        if series[t].is_nan() {
            missing += 1;
        } else {
            sum += series[t];
        }
        if t >= window {
            let old = series[t - window];
            if old.is_nan() {
                missing -= 1;
            } else {
                sum -= old;
            }
        }
        if t + 1 >= window && missing == 0 {
            out[t] = sum;
        }
    }
    out
}

/// Largest (or smallest) value of the last `window` entries; `NaN` if any
/// is missing. One pass: `queue` holds the positions that can still
/// become the extreme, best first.
fn rolling_extreme(series: &[f64], window: usize, largest: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; series.len()];
    let mut queue: std::collections::VecDeque<usize> = Default::default();
    let mut missing = 0usize;
    let beats = |a: f64, b: f64| if largest { a >= b } else { a <= b };
    for t in 0..series.len() {
        if series[t].is_nan() {
            missing += 1;
        } else {
            while queue.back().is_some_and(|&i| beats(series[t], series[i])) {
                queue.pop_back();
            }
            queue.push_back(t);
        }
        if t >= window {
            if series[t - window].is_nan() {
                missing -= 1;
            }
            if queue.front() == Some(&(t - window)) {
                queue.pop_front();
            }
        }
        if t + 1 >= window && missing == 0 {
            out[t] = series[queue[0]];
        }
    }
    out
}

/// The feature rows of one coin, stored only for the bars that have one.
/// A coin that traded for six months of a six-year panel takes a twelfth
/// of the memory of a full table.
struct CoinRows {
    /// For every bar the position of its row in `rows`, or `NO_ROW`.
    index: Vec<u32>,
    /// `width` values per row: the basic signals (never missing), then
    /// those of the optional groups (`NaN` where history is lacking).
    rows: Vec<f64>,
    width: usize,
    /// Volatility per bar, `NaN` without enough history.
    sigma: Vec<f64>,
}

const NO_ROW: u32 = u32::MAX;

impl CoinRows {
    fn get(&self, bar: usize) -> Option<&[f64]> {
        match self.index[bar] {
            NO_ROW => None,
            row => {
                let start = row as usize * self.width;
                Some(&self.rows[start..start + self.width])
            }
        }
    }
}

/// The features of one coin for every bar that has enough history and,
/// if `member` is given, at which the coin belongs to the universe.
fn coin_rows(
    panel: &Panel,
    coin: usize,
    config: &FeatureConfig,
    member: Option<&Array2<bool>>,
    market: &[f64],
) -> CoinRows {
    let (dense, sigma) = coin_features(panel, coin, config);
    let extra = group_features(panel, coin, config, &sigma, market);
    let extra_width = extra.len() / dense.len().max(1);
    let mut index = vec![NO_ROW; dense.len()];
    let mut rows = Vec::new();
    let mut count = 0u32;
    for (bar, row) in dense.iter().enumerate() {
        let wanted = member.is_none_or(|member| member[[bar, coin]]);
        if wanted && row.iter().all(|v| v.is_finite()) {
            index[bar] = count;
            count += 1;
            rows.extend_from_slice(row);
            rows.extend(
                extra[bar * extra_width..(bar + 1) * extra_width]
                    .iter()
                    .map(|v| if v.is_finite() { *v } else { f64::NAN }),
            );
        }
    }
    CoinRows {
        index,
        rows,
        width: COIN_FEATURES.len() + extra_width,
        sigma,
    }
}

/// The return of the average coin per bar: the plain average of the
/// one-bar log returns of all coins that traded.
fn market_returns(panel: &Panel) -> Vec<f64> {
    let (bars, coins) = (panel.n_bars(), panel.n_coins());
    let mut market = vec![f64::NAN; bars];
    for (t, average) in market.iter_mut().enumerate().skip(1) {
        let (mut sum, mut n) = (0.0, 0usize);
        for coin in 0..coins {
            let r = (panel.close[[t, coin]] / panel.close[[t - 1, coin]]).ln();
            if r.is_finite() {
                sum += r;
                n += 1;
            }
        }
        if n > 0 {
            *average = sum / n as f64;
        }
    }
    market
}

/// The signals of the optional groups of one coin, `bars x width` in one
/// flat table, `NaN` where there is not enough history. `market` is
/// [`market_returns`].
fn group_features(
    panel: &Panel,
    coin: usize,
    config: &FeatureConfig,
    sigma: &[f64],
    market: &[f64],
) -> Vec<f64> {
    let bars = panel.n_bars();
    let width: usize = config.groups.iter().map(|g| g.names().len()).sum();
    let mut out = vec![f64::NAN; bars * width];
    if width == 0 {
        return out;
    }
    let column = |table: &Array2<f64>| table.column(coin).to_vec();
    let close = column(&panel.close);
    let high = column(&panel.high);
    let volume = column(&panel.quote_volume);
    let (long, short, slow) =
        (config.long_window, config.short_window, config.slow_window);
    let quarter = 3 * slow;

    let mut returns = vec![f64::NAN; bars];
    for t in 1..bars {
        returns[t] = (close[t] / close[t - 1]).ln();
    }
    let map =
        |f: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..bars).map(f).collect() };
    let listed = close.iter().position(|v| v.is_finite()).unwrap_or(bars);

    let mut offset = 0;
    for group in &config.groups {
        match group {
            FeatureGroup::Slow => {
                let squared = map(&|t| returns[t] * returns[t]);
                let sigma_slow = rolling_sum(&squared, slow);
                let volume_long = rolling_sum(&volume, long);
                let volume_slow = rolling_sum(&volume, slow);
                let highest = rolling_extreme(&high, quarter, true);
                for t in long..bars {
                    let s = sigma[t];
                    if s.is_nan() || s <= 0.0 {
                        continue;
                    }
                    let ret = |k: usize| {
                        if t < k {
                            return f64::NAN;
                        }
                        (close[t] / close[t - k]).ln() / (s * (k as f64).sqrt())
                    };
                    let row = &mut out[t * width + offset..];
                    row[0] = ret(slow);
                    row[1] = ret(quarter);
                    // How far below the high of the last three months,
                    // in typical moves over that time (0: at the high).
                    row[2] = (close[t] / highest[t]).ln()
                        / (s * (quarter as f64).sqrt());
                    // Wilder or calmer this week than this month, and
                    // traded more or less.
                    row[3] = (s / (sigma_slow[t] / slow as f64).sqrt()).ln();
                    row[4] = ((volume_long[t] / long as f64)
                        / (volume_slow[t] / slow as f64))
                        .ln();
                    // Bars since the first candle, as a share of two
                    // years (1: two years or older).
                    let two_years = (24 * slow) as f64;
                    row[5] = ((t - listed) as f64 / two_years).min(1.0);
                }
            }
            FeatureGroup::Risk => {
                let with_market = map(&|t| returns[t] * market[t]);
                let market_squared = map(&|t| {
                    // Only bars at which the coin traded count.
                    if returns[t].is_nan() {
                        f64::NAN
                    } else {
                        market[t] * market[t]
                    }
                });
                let paired_market = map(&|t| {
                    if returns[t].is_nan() {
                        f64::NAN
                    } else {
                        market[t]
                    }
                });
                let cross = rolling_sum(&with_market, slow);
                let market_power = rolling_sum(&market_squared, slow);
                let own = |window: usize| rolling_sum(&returns, window);
                let (own_short, own_long) = (own(short), own(long));
                let market_short = rolling_sum(&paired_market, short);
                let market_long = rolling_sum(&paired_market, long);
                let jump = rolling_extreme(&returns, long, true);
                let cubed = map(&|t| returns[t].powi(3));
                let third = rolling_sum(&cubed, long);
                let volume_long = rolling_sum(&volume, long);
                for t in long..bars {
                    let s = sigma[t];
                    if s.is_nan() || s <= 0.0 {
                        continue;
                    }
                    let row = &mut out[t * width + offset..];
                    row[0] = s.ln();
                    row[1] = (volume_long[t] / long as f64).ln();
                    // How much the coin moves when the average coin
                    // moves 1%, measured over the slow window.
                    let beta = cross[t] / market_power[t];
                    row[2] = beta;
                    // The coin's own move: what is left of its return
                    // after taking out its share of the market's move.
                    let own = |coin_sum: f64, market_sum: f64, k: usize| {
                        (coin_sum - beta * market_sum) / (s * (k as f64).sqrt())
                    };
                    row[3] = own(own_short[t], market_short[t], short);
                    row[4] = own(own_long[t], market_long[t], long);
                    // The largest jump of the week, in typical moves:
                    // coins that just had a spectacular hour are bought
                    // like lottery tickets.
                    row[5] = jump[t] / s;
                    // Lopsidedness of the week's moves: positive if the
                    // big ones were up.
                    row[6] = third[t] / (long as f64 * s.powi(3));
                }
            }
            FeatureGroup::Positioning => {
                if let Some(positioning) = &panel.positioning {
                    let open_interest = column(&positioning.open_interest);
                    let accounts = column(&positioning.accounts);
                    let top_traders = column(&positioning.top_traders);
                    let volume_long = rolling_sum(&volume, long);
                    for t in long..bars {
                        let row = &mut out[t * width + offset..];
                        // Are positions being opened or closed? A price
                        // move on rising open interest is new money; on
                        // falling open interest it is people giving up.
                        let now = open_interest[t];
                        row[0] = (now / open_interest[t - short]).ln();
                        row[1] = (now / open_interest[t - long]).ln();
                        // Open positions in short windows of trading:
                        // how long it would take everybody to get out.
                        let traded =
                            volume_long[t] / long as f64 * short as f64;
                        row[2] = (now * close[t] / traded).ln();
                        // Which way the large accounts and the crowd
                        // lean, and whether the crowd has been piling in.
                        row[3] = top_traders[t].ln();
                        row[4] = accounts[t].ln();
                        row[5] = (accounts[t] / accounts[t - short]).ln();
                    }
                }
            }
            FeatureGroup::Premium => {
                if let Some(premium) = &panel.premium {
                    // In units of 4 basis points, so that an ordinary
                    // premium is a number around 1.
                    const SCALE: f64 = 2500.0;
                    let premium = column(premium);
                    let premium_short = rolling_sum(&premium, short);
                    let premium_long = rolling_sum(&premium, long);
                    for t in long..bars {
                        let row = &mut out[t * width + offset..];
                        row[0] = SCALE * premium[t];
                        row[1] = SCALE * premium_short[t] / short as f64;
                        row[2] = SCALE * premium_long[t] / long as f64;
                    }
                }
            }
            FeatureGroup::Flow => {
                if let Some(flow) = &panel.flow {
                    let day = |table: &Array2<f64>| {
                        rolling_sum(&column(table), short)
                    };
                    let (variance, return_flow, flow_squared, burst) = (
                        day(&flow.variance),
                        day(&flow.return_flow),
                        day(&flow.flow_squared),
                        day(&flow.burst),
                    );
                    let hourly =
                        rolling_sum(&map(&|t| returns[t] * returns[t]), short);
                    let late_return = column(&flow.late_return);
                    let late_flow = column(&flow.late_flow);
                    for t in short..bars {
                        let row = &mut out[t * width + offset..];
                        // Did prices move with what takers bought and
                        // sold? Strongly so in a thin market or when the
                        // flow knows something.
                        row[0] = return_flow[t]
                            / (variance[t] * flow_squared[t]).sqrt();
                        // The day's variance at 5 minutes against that
                        // at one hour: above 0 if moves reverted within
                        // the hour (noise), below 0 if they ran on.
                        row[1] = (variance[t] / hourly[t]).ln();
                        // The last quarter hour, which the hourly
                        // candle mixes into the rest.
                        row[2] = late_return[t] / sigma[t];
                        row[3] = late_flow[t];
                        // Trading in bursts (1 if even over the hour).
                        row[4] = (12.0 * burst[t] / short as f64).ln();
                    }
                }
            }
            FeatureGroup::Depth => {
                if let Some(depth) = &panel.depth {
                    let (bid_1, ask_1) =
                        (column(&depth.bid_1), column(&depth.ask_1));
                    let (bid_5, ask_5) =
                        (column(&depth.bid_5), column(&depth.ask_5));
                    let lean = map(&|t| (bid_1[t] / ask_1[t]).ln());
                    let book = map(&|t| bid_1[t] + ask_1[t]);
                    let (lean_day, book_day) =
                        (rolling_sum(&lean, short), rolling_sum(&book, short));
                    let volume_day = rolling_sum(&volume, short);
                    let n = short as f64;
                    for t in short..bars {
                        let row = &mut out[t * width + offset..];
                        // More waiting to buy than to sell near the
                        // price (above 0), and further out.
                        row[0] = lean[t];
                        row[1] = (bid_5[t] / ask_5[t]).ln();
                        // Has the book tilted over the day?
                        row[2] = lean[t] - lean_day[t] / n;
                        // How much waits within 1% against what trades
                        // in an hour: a thin book moves on little money.
                        row[3] = (book[t] / (volume_day[t] / n)).ln();
                        // Liquidity pulled or added over the day.
                        row[4] = (book[t] / (book_day[t] / n)).ln();
                    }
                }
            }
        }
        offset += group.names().len();
    }
    out
}

/// The per-coin features of one coin, `bars x COIN_FEATURES`, and its
/// volatility per bar. Rows without enough history are `NaN`.
fn coin_features(
    panel: &Panel,
    coin: usize,
    config: &FeatureConfig,
) -> (Vec<[f64; COIN_FEATURES.len()]>, Vec<f64>) {
    let bars = panel.n_bars();
    let column = |table: &Array2<f64>| table.column(coin).to_vec();
    let close = column(&panel.close);
    let high = column(&panel.high);
    let low = column(&panel.low);
    let volume = column(&panel.quote_volume);
    let taker = column(&panel.taker_buy_quote);
    let funding = column(&panel.funding);

    let (long, short) = (config.long_window, config.short_window);
    let mid = (long * short).isqrt().max(short);

    // One-bar log returns: ln(close[t] / close[t-1]).
    let mut returns = vec![f64::NAN; bars];
    for t in 1..bars {
        returns[t] = (close[t] / close[t - 1]).ln();
    }
    let squared: Vec<f64> = returns.iter().map(|r| r * r).collect();
    // Volatility as the root mean square return (the mean hourly return
    // is tiny next to its spread, so it is not subtracted).
    let vol = |window: usize| -> Vec<f64> {
        rolling_sum(&squared, window)
            .iter()
            .map(|s| (s / window as f64).sqrt())
            .collect()
    };
    let sigma_long = vol(long);
    let sigma_short = vol(short);
    let volume_short = rolling_sum(&volume, short);
    let volume_long = rolling_sum(&volume, long);
    let taker_short = rolling_sum(&taker, short);
    let funding_short = rolling_sum(&funding, short);
    let highest = rolling_extreme(&high, short, true);
    let lowest = rolling_extreme(&low, short, false);

    let mut rows = vec![[f64::NAN; COIN_FEATURES.len()]; bars];
    for t in long..bars {
        let sigma = sigma_long[t];
        // A dead coin (no price change for a week) has no "typical move".
        if sigma.is_nan() || sigma <= 0.0 {
            continue;
        }
        // Return over the last `k` bars in typical moves: a sum of `k`
        // independent moves is about sqrt(k) moves large.
        let ret = |k: usize| {
            (close[t] / close[t - k]).ln() / (sigma * (k as f64).sqrt())
        };
        let ratio = |a: f64, b: f64| (a / b).max(1e-3).ln();
        let last_funding = panel.last_funding[[t, coin]];
        let spread = high[t] - low[t];
        rows[t] = [
            ret(1),
            ret(4),
            ret(short),
            ret(mid),
            ret(long),
            // Is the coin wilder or calmer than usual?
            (sigma_short[t] / sigma).max(1e-3).ln(),
            // Is it trading more than usual?
            ratio(volume[t], volume_short[t] / short as f64),
            ratio(volume_short[t] / short as f64, volume_long[t] / long as f64),
            // Who was impatient, buyers (+) or sellers (-)?
            if volume[t] > 0.0 {
                2.0 * taker[t] / volume[t] - 1.0
            } else {
                0.0
            },
            if volume_short[t] > 0.0 {
                2.0 * taker_short[t] / volume_short[t] - 1.0
            } else {
                0.0
            },
            // Size of the last candle and where in it the price closed.
            (high[t] / low[t]).ln() / sigma,
            if spread > 0.0 {
                (close[t] - low[t]) / spread - 0.5
            } else {
                0.0
            },
            // Funding in basis points (hundredths of a percent): positive
            // means longs are crowded and pay to stay in.
            if last_funding.is_nan() {
                0.0
            } else {
                last_funding * 1e4
            },
            funding_short[t] * 1e4,
            // Where the price sits between the recent low (-0.5) and
            // high (+0.5).
            if highest[t] > lowest[t] {
                (close[t] / lowest[t]).ln() / (highest[t] / lowest[t]).ln()
                    - 0.5
            } else {
                0.0
            },
        ];
        for value in &mut rows[t] {
            *value = value.clamp(-2.0 * CLIP, 2.0 * CLIP);
        }
    }
    (rows, sigma_long)
}

/// Builds the samples of a panel, with every coin taking part at every
/// bar it has enough history for.
pub fn build_dataset(panel: &Panel, config: &FeatureConfig) -> Dataset {
    build_dataset_for(panel, config, None)
}

/// Builds the samples of a panel. `member` (`bars x coins`, see
/// [`top_by_volume`](super::top_by_volume)) says which coins take part
/// at which bar; "relative to the other coins" then means relative to
/// the members of that bar.
pub fn build_dataset_for(
    panel: &Panel,
    config: &FeatureConfig,
    member: Option<&Array2<bool>>,
) -> Dataset {
    assert!(config.horizon > 0, "horizon must be at least one bar");
    assert!(
        config.short_window > 0 && config.long_window > config.short_window,
        "need 0 < short_window < long_window"
    );
    let (bars, coins) = (panel.n_bars(), panel.n_coins());
    assert!(
        config.slow_window > config.long_window,
        "slow_window too short"
    );
    let group_names: Vec<&str> = config
        .groups
        .iter()
        .flat_map(|group| group.names().iter().copied())
        .collect();
    let n_coin_features = COIN_FEATURES.len() + group_names.len();
    let n_features = n_coin_features + MARKET_FEATURES.len();

    if let Some(member) = member {
        assert_eq!(member.dim(), (bars, coins), "member must be bars x coins");
    }
    let market_return = if config.groups.contains(&FeatureGroup::Risk) {
        market_returns(panel)
    } else {
        Vec::new()
    };
    let per_coin: Vec<CoinRows> = (0..coins)
        .map(|coin| coin_rows(panel, coin, config, member, &market_return))
        .collect();
    let mut sigma = Array2::from_elem((bars, coins), f64::NAN);
    for (coin, rows) in per_coin.iter().enumerate() {
        for t in 0..bars {
            sigma[[t, coin]] = rows.sigma[t];
        }
    }

    let mut x: Vec<Float> = Vec::new();
    let mut y: Vec<Float> = Vec::new();
    let mut bar = Vec::new();
    let mut coin_of = Vec::new();
    let mut relative_move = Vec::new();

    let enter_offset = config.delay;
    let exit_offset = config.delay + config.horizon;
    let horizon_scale = (config.horizon as f64).sqrt();

    for t in 0..bars {
        // Every coin with complete features takes part, whether or not
        // it still has a price later: who drops out is not known yet.
        let present: Vec<usize> = (0..coins)
            .filter(|&coin| per_coin[coin].get(t).is_some())
            .collect();
        if present.len() < config.min_coins.max(2) {
            continue;
        }
        let n = present.len() as f64;
        let row_of = |coin: usize| {
            per_coin[coin].get(t).expect("present coins have a row")
        };

        // The forward return in typical moves of the coin, for the coins
        // that have a price at both ends of the holding period.
        let forward: Vec<Option<f64>> = present
            .iter()
            .map(|&coin| {
                if t + exit_offset >= bars {
                    return None;
                }
                let enter = panel.close[[t + enter_offset, coin]];
                let exit = panel.close[[t + exit_offset, coin]];
                let typical = sigma[[t, coin]] * horizon_scale;
                // Funding a long position pays over the bars it is held,
                // booked like the backtest books it.
                let paid: f64 = if config.funding_in_target {
                    (t + enter_offset + 1..=t + exit_offset)
                        .map(|held| panel.funding[[held, coin]])
                        .sum()
                } else {
                    0.0
                };
                (enter.is_finite() && exit.is_finite())
                    .then(|| ((exit / enter).ln() - paid) / typical)
            })
            .collect();
        let known: Vec<f64> = forward.iter().flatten().copied().collect();
        // "Better than the other coins" needs other coins.
        let mean_forward = (known.len() >= config.min_coins.max(2))
            .then(|| known.iter().sum::<f64>() / known.len() as f64);

        // Averages over coins, per feature, over the coins that have it
        // (the basic features are never missing).
        let mut mean = vec![0.0; n_coin_features];
        let mut having = vec![0usize; n_coin_features];
        for &coin in &present {
            for (j, v) in row_of(coin).iter().enumerate() {
                if v.is_finite() {
                    mean[j] += v;
                    having[j] += 1;
                }
            }
        }
        for (m, &count) in mean.iter_mut().zip(&having) {
            *m /= count.max(1) as f64;
        }
        let dispersion = (present
            .iter()
            .map(|&coin| (row_of(coin)[RET_SHORT] - mean[RET_SHORT]).powi(2))
            .sum::<f64>()
            / n)
            .sqrt();
        // The clock at the moment of the decision: the close of bar `t`.
        let decision_ms = panel.open_time_ms(t + 1);
        let hours = decision_ms as f64 / HOUR_MS as f64;
        let hour_angle = TAU * (hours.rem_euclid(24.0)) / 24.0;
        // 1970-01-01 was a Thursday; the phase does not matter to a model.
        let weekday_angle = TAU * (hours.rem_euclid(168.0)) / 168.0;
        let market = [
            mean[0],
            mean[2],
            mean[4],
            mean[5],
            mean[8],
            dispersion,
            hour_angle.sin(),
            hour_angle.cos(),
            weekday_angle.sin(),
            weekday_angle.cos(),
        ];

        for (&coin, fwd) in present.iter().zip(&forward) {
            let row = row_of(coin);
            for (value, m) in row.iter().zip(&mean) {
                // A coin without the history for a signal counts as
                // average in it.
                let relative = if value.is_finite() { value - m } else { 0.0 };
                x.push(relative.clamp(-CLIP, CLIP) as Float);
            }
            x.extend(market.iter().map(|&v| v.clamp(-CLIP, CLIP) as Float));
            let relative = match (fwd, mean_forward) {
                (Some(fwd), Some(mean)) => fwd - mean,
                _ => f64::NAN,
            };
            y.push(relative.clamp(-CLIP, CLIP) as Float);
            bar.push(t);
            coin_of.push(coin);
            relative_move.push(relative);
        }
    }

    let samples = bar.len();
    let feature_names = COIN_FEATURES
        .iter()
        .chain(&group_names)
        .chain(&MARKET_FEATURES)
        .map(|name| (*name).to_owned())
        .collect();
    Dataset {
        feature_names,
        x: Array2::from_shape_vec((samples, n_features), x)
            .expect("one row of features per sample"),
        y: Array2::from_shape_vec((samples, 1), y)
            .expect("one target per sample"),
        bar,
        coin: coin_of,
        relative_move,
        sigma,
    }
}

/// Shifts and scales every feature column to mean 0 and spread 1, with
/// the numbers measured on the training rows only. Measuring them on all
/// rows would let the test period leak into training.
#[derive(Debug, Clone)]
pub struct Scaler {
    pub mean: Vec<Float>,
    pub std: Vec<Float>,
}

impl Scaler {
    pub fn fit(x: &Array2<Float>) -> Self {
        let n = x.nrows().max(1) as f64;
        let mut mean = Vec::new();
        let mut std = Vec::new();
        for column in x.columns() {
            let m = column.iter().map(|&v| wide(v)).sum::<f64>() / n;
            let variance =
                column.iter().map(|&v| (wide(v) - m).powi(2)).sum::<f64>() / n;
            mean.push(m as Float);
            // A constant column stays constant instead of dividing by 0.
            std.push(if variance > 1e-12 {
                variance.sqrt() as Float
            } else {
                1.0
            });
        }
        Self { mean, std }
    }

    pub fn transform(&self, x: &Array2<Float>) -> Array2<Float> {
        let mut out = x.clone();
        for (j, mut column) in out.columns_mut().into_iter().enumerate() {
            let (m, s) = (self.mean[j], self.std[j]);
            column.mapv_inplace(|v| (v - m) / s);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one-pass rolling extreme agrees with looking at every window.
    #[test]
    fn rolling_extreme_matches_the_slow_way() {
        // A fixed jumble of values with two gaps.
        let mut series: Vec<f64> = (0..200u64)
            .map(|i| ((i * 7919 + 13) % 101) as f64 - ((i * 31) % 17) as f64)
            .collect();
        series[40] = f64::NAN;
        series[41] = f64::NAN;
        series[150] = f64::NAN;
        for window in [1, 2, 7, 30] {
            for largest in [true, false] {
                let fast = rolling_extreme(&series, window, largest);
                for t in 0..series.len() {
                    let expected = if t + 1 < window {
                        f64::NAN
                    } else {
                        let slice = &series[t + 1 - window..=t];
                        if slice.iter().any(|v| v.is_nan()) {
                            f64::NAN
                        } else if largest {
                            slice.iter().copied().fold(f64::MIN, f64::max)
                        } else {
                            slice.iter().copied().fold(f64::MAX, f64::min)
                        }
                    };
                    assert!(
                        fast[t] == expected
                            || (fast[t].is_nan() && expected.is_nan()),
                        "window {window} at {t}: {} vs {expected}",
                        fast[t]
                    );
                }
            }
        }
    }
}
