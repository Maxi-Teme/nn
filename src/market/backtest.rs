//! Turns predictions into trades and counts the money.
//!
//! # The strategy
//!
//! At the close of every bar each coin has a prediction, in the units of
//! the training target: by how many typical moves the coin will beat the
//! average coin. The predictions become a portfolio:
//!
//! ```text
//! weight = (prediction - average prediction) / volatility
//! ```
//!
//! scaled so that all positions together add up to 1 ("one unit of gross
//! exposure", say 1000 USDT). Coins predicted above average are bought,
//! the others sold short. Dividing by volatility gives a wild coin a
//! smaller position, so the long and the short side carry the same
//! *risk*. That is what makes the portfolio insensitive to the market as
//! a whole: in USDT the calm side is larger (more Bitcoin against less
//! of a small coin), because a small coin moves more when the market
//! moves.
//!
//! With these weights the profit of a bar is, up to scaling, exactly the
//! sum of `prediction x target` over the coins: what the model was
//! trained to get right is what the portfolio earns.
//!
//! # What it costs
//!
//! - **Trading cost**: every change of a position pays `cost_bps`
//!   hundredths of a percent of the traded amount. On a zero-fee exchange
//!   this stands for half the gap between the best buy and sell price
//!   (the spread), which you lose when you trade at once instead of
//!   waiting. Candle closes are last traded prices that bounce between
//!   those two prices; a strategy that fades the last move partly "earns"
//!   that bounce in a backtest and cannot in reality. A cost of at least
//!   half the spread takes that fake profit out again.
//! - **Funding**: perpetual futures have longs and shorts pay each other
//!   every few hours. It is paid on the position held, at the recorded
//!   rates.
//!
//! The number to look at first is the **break-even cost**: what the
//! strategy earns per unit traded, before trading costs. If it is below
//! what trading really costs you, the strategy loses money however
//! pretty its curve looks at zero cost.

use std::ops::Range;

use ndarray::Array2;

use super::metrics::{mean_std, rank_correlation, t_statistic};
use super::panel::Panel;

/// How predictions are traded.
#[derive(Debug, Clone)]
pub struct BacktestConfig {
    /// Bars each prediction is held, as in
    /// [`FeatureConfig`](super::FeatureConfig). With more than one bar,
    /// the portfolio is the average of the last `horizon` target
    /// portfolios, so each prediction is held for its full horizon.
    pub horizon: usize,
    /// Bars between the prediction and the trade.
    pub delay: usize,
    /// How far to move toward the new target every bar: 1 jumps to it,
    /// 0.25 moves a quarter of the way. Smaller values trade much less
    /// and react more slowly.
    pub smoothing: f64,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            horizon: 1,
            delay: 0,
            smoothing: 1.0,
        }
    }
}

/// The bar-by-bar record of a backtest, per unit of gross exposure and
/// before trading costs.
#[derive(Debug, Clone, Default)]
pub struct Backtest {
    /// The bar each entry was held over (its price change is from the
    /// close before to the close of this bar).
    pub bar: Vec<usize>,
    /// Profit from price changes per bar, as a fraction.
    pub price: Vec<f64>,
    /// Funding received (negative: paid) per bar.
    pub funding: Vec<f64>,
    /// Amount traded per bar: 2 would be closing everything and opening
    /// the opposite.
    pub turnover: Vec<f64>,
    /// Rank correlation of predictions and realised moves (returns over
    /// the horizon divided by volatility), per bar that had at least
    /// three coins: the "information coefficient", IC.
    pub ic: Vec<f64>,
    /// The held bar of each entry of `ic`.
    pub ic_bar: Vec<usize>,
    /// Profit before trading costs (price change plus funding) that each
    /// coin contributed over the whole run.
    pub coin_profit: Vec<f64>,
    /// Amount traded in each coin over the whole run.
    pub coin_turnover: Vec<f64>,
}

/// The portfolio a row of predictions asks for:
/// `(prediction - mean) / sigma`, scaled so that the absolute weights sum
/// to 1 (or all 0 if there is nothing to rank). Coins with a `NaN`
/// prediction or volatility get weight 0 and do not count for the mean.
pub fn target_weights(predictions: &[f64], sigma: &[f64]) -> Vec<f64> {
    let usable: Vec<bool> = predictions
        .iter()
        .zip(sigma)
        .map(|(p, s)| p.is_finite() && s.is_finite() && *s > 0.0)
        .collect();
    let n = usable.iter().filter(|&&u| u).count();
    let mut weights = vec![0.0; predictions.len()];
    if n < 2 {
        return weights;
    }
    let mean = predictions
        .iter()
        .zip(&usable)
        .filter(|&(_, &u)| u)
        .map(|(p, _)| p)
        .sum::<f64>()
        / n as f64;
    for (i, weight) in weights.iter_mut().enumerate() {
        if usable[i] {
            *weight = (predictions[i] - mean) / sigma[i];
        }
    }
    let gross: f64 = weights.iter().map(|w| w.abs()).sum();
    if gross > 0.0 {
        weights.iter_mut().for_each(|w| *w /= gross);
    }
    weights
}

/// Trades `predictions` (`bars x coins`, `NaN` where there is none) over
/// the decision bars `bars`. `sigma` is the volatility table of the
/// [`Dataset`](super::Dataset).
pub fn run(
    panel: &Panel,
    sigma: &Array2<f64>,
    predictions: &Array2<f64>,
    bars: Range<usize>,
    config: &BacktestConfig,
) -> Backtest {
    assert!(config.horizon > 0, "horizon must be at least one bar");
    assert!(
        config.smoothing > 0.0 && config.smoothing <= 1.0,
        "smoothing must be in (0, 1]"
    );
    let coins = panel.n_coins();
    let mut result = Backtest {
        coin_profit: vec![0.0; coins],
        coin_turnover: vec![0.0; coins],
        ..Backtest::default()
    };
    let mut weights = vec![0.0; coins];
    // The last `horizon` target portfolios.
    let mut recent: Vec<Vec<f64>> = Vec::new();

    for t in bars {
        let enter = t + config.delay;
        let held = enter + 1;
        if held >= panel.n_bars() {
            break;
        }

        // A coin can be traded if it has a price now and at the end of
        // the bar it is held over.
        let row: Vec<f64> = (0..coins)
            .map(|coin| {
                let tradeable = panel.close[[enter, coin]].is_finite()
                    && panel.close[[held, coin]].is_finite();
                if tradeable {
                    predictions[[t, coin]]
                } else {
                    f64::NAN
                }
            })
            .collect();
        let sigma_row = sigma.row(t).to_vec();
        recent.push(target_weights(&row, &sigma_row));
        if recent.len() > config.horizon {
            recent.remove(0);
        }

        let mut turnover = 0.0;
        for (coin, weight) in weights.iter_mut().enumerate() {
            let desired = recent.iter().map(|w| w[coin]).sum::<f64>()
                / config.horizon as f64;
            let change = config.smoothing * (desired - *weight);
            turnover += change.abs();
            result.coin_turnover[coin] += change.abs();
            *weight += change;
        }

        let (mut price, mut funding) = (0.0, 0.0);
        for (coin, &weight) in weights.iter().enumerate() {
            let before = panel.close[[enter, coin]];
            let after = panel.close[[held, coin]];
            let moved = if before.is_finite() && after.is_finite() {
                weight * (after / before - 1.0)
            } else {
                0.0
            };
            // Longs (positive weight) pay a positive rate.
            let paid = -weight * panel.funding[[held, coin]];
            price += moved;
            funding += paid;
            result.coin_profit[coin] += moved + paid;
        }
        result.bar.push(held);
        result.price.push(price);
        result.funding.push(funding);
        result.turnover.push(turnover);

        // How well did the ranking match what happened over the horizon?
        let exit = enter + config.horizon;
        if exit < panel.n_bars() {
            let (mut predicted, mut realised) = (Vec::new(), Vec::new());
            for coin in 0..coins {
                let p = predictions[[t, coin]];
                let r = (panel.close[[exit, coin]]
                    / panel.close[[enter, coin]])
                .ln();
                if p.is_finite() && r.is_finite() {
                    predicted.push(p);
                    realised.push(r);
                }
            }
            if predicted.len() >= 3 {
                let ic = rank_correlation(&predicted, &realised);
                if ic.is_finite() {
                    result.ic.push(ic);
                    result.ic_bar.push(held);
                }
            }
        }
    }

    // Closing the last portfolio is a trade too.
    if let Some(last) = result.turnover.last_mut() {
        *last += weights.iter().map(|w| w.abs()).sum::<f64>();
        for (traded, weight) in result.coin_turnover.iter_mut().zip(&weights) {
            *traded += weight.abs();
        }
    }
    result
}

/// The numbers that summarise a [`Backtest`] at one trading cost.
#[derive(Debug, Clone)]
pub struct Summary {
    pub bars: usize,
    /// Mean information coefficient and how many standard errors it is
    /// from zero. With a horizon above one bar neighbouring values
    /// overlap, and the t-statistic overstates the evidence.
    pub ic: f64,
    pub ic_t: f64,
    /// Mean profit per bar before trading costs (price changes plus
    /// funding), in basis points of gross exposure.
    pub gross_bp: f64,
    /// The funding part of `gross_bp`.
    pub funding_bp: f64,
    /// Mean amount traded per bar.
    pub turnover: f64,
    /// Profit before trading costs per unit traded, in basis points: the
    /// trading cost at which the strategy earns exactly nothing.
    pub breakeven_bps: f64,
    /// Yearly profit after costs as a fraction of gross exposure (not
    /// compounded).
    pub net_annual: f64,
    /// Yearly Sharpe ratio after costs: mean profit over its standard
    /// deviation, the usual "profit per unit of risk". Above 1 is good,
    /// and a backtest that claims 5 is usually a bug.
    pub net_sharpe: f64,
    /// Yearly Sharpe ratio before trading costs.
    pub gross_sharpe: f64,
    /// Largest fall of the cumulated profit after costs from an earlier
    /// peak, as a fraction of gross exposure.
    pub max_drawdown: f64,
}

impl Backtest {
    /// The part of the record whose held bar passes `keep`, for example
    /// one calendar year. The per-coin totals are not split by time and
    /// come back empty.
    pub fn period(&self, keep: impl Fn(usize) -> bool) -> Backtest {
        let mut part = Backtest::default();
        for (i, &bar) in self.bar.iter().enumerate() {
            if keep(bar) {
                part.bar.push(bar);
                part.price.push(self.price[i]);
                part.funding.push(self.funding[i]);
                part.turnover.push(self.turnover[i]);
            }
        }
        for (&ic, &bar) in self.ic.iter().zip(&self.ic_bar) {
            if keep(bar) {
                part.ic.push(ic);
                part.ic_bar.push(bar);
            }
        }
        part
    }

    /// Appends a later stretch of trading, for example the next fold.
    pub fn extend(&mut self, later: Backtest) {
        self.bar.extend(later.bar);
        self.price.extend(later.price);
        self.funding.extend(later.funding);
        self.turnover.extend(later.turnover);
        self.ic.extend(later.ic);
        self.ic_bar.extend(later.ic_bar);
        let coins = later.coin_profit.len();
        self.coin_profit.resize(coins, 0.0);
        self.coin_turnover.resize(coins, 0.0);
        for coin in 0..coins {
            self.coin_profit[coin] += later.coin_profit[coin];
            self.coin_turnover[coin] += later.coin_turnover[coin];
        }
    }

    /// Profit per bar after paying `cost_bps` on everything traded.
    pub fn net(&self, cost_bps: f64) -> Vec<f64> {
        (0..self.price.len())
            .map(|i| {
                self.price[i] + self.funding[i]
                    - cost_bps * 1e-4 * self.turnover[i]
            })
            .collect()
    }

    pub fn summary(&self, cost_bps: f64, bars_per_year: f64) -> Summary {
        let bars = self.price.len();
        let gross = self.net(0.0);
        let net = self.net(cost_bps);
        let sharpe = |series: &[f64]| {
            let (mean, std) = mean_std(series);
            mean / std * bars_per_year.sqrt()
        };
        let (mut peak, mut cumulated, mut max_drawdown) = (0.0f64, 0.0, 0.0f64);
        for value in &net {
            cumulated += value;
            peak = peak.max(cumulated);
            max_drawdown = max_drawdown.max(peak - cumulated);
        }
        let total_turnover: f64 = self.turnover.iter().sum();
        let mean = |series: &[f64]| mean_std(series).0;
        Summary {
            bars,
            ic: mean(&self.ic),
            ic_t: t_statistic(&self.ic),
            gross_bp: mean(&gross) * 1e4,
            funding_bp: mean(&self.funding) * 1e4,
            turnover: mean(&self.turnover),
            breakeven_bps: gross.iter().sum::<f64>() / total_turnover * 1e4,
            net_annual: mean(&net) * bars_per_year,
            net_sharpe: sharpe(&net),
            gross_sharpe: sharpe(&gross),
            max_drawdown,
        }
    }
}
