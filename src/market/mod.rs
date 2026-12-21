//! Predicting which coins do better than the others over the next hours,
//! and testing honestly whether that prediction is worth anything.
//!
//! This is the one part of the library that is not about text. It reuses
//! the same machinery (autograd, [`Dense`](crate::Dense) layers, AdamW)
//! on rows of numbers instead of tokens. The pieces, in the order the
//! `market` example uses them:
//!
//! 1. [`Panel`]: candles and funding payments of many coins on one clock.
//! 2. [`top_by_volume`] (optional): which coins to trade at each bar,
//!    chosen from the past only, so that coins that died later are in
//!    the test.
//! 3. [`build_dataset`]: one sample per coin and bar, with features that
//!    were known at that moment and the coin's next return relative to
//!    the other coins as target.
//! 4. [`WalkForward`]: train on the past, validate on what follows, test
//!    once on what follows that; then move forward and repeat.
//! 5. [`Ridge`] and [`Regressor`]: a linear baseline and a small network.
//! 6. [`backtest::run`]: trade the predictions as a market-neutral
//!    portfolio and subtract trading costs and funding.
//!
//! # What to expect
//!
//! Prices are close to unpredictable, and what is predictable is small:
//! published results put it at around one basis point (0.01%) per trade
//! or less, below the fees of most exchanges. An edge here means a rank
//! correlation between prediction and outcome of 0.01 to 0.03, not 0.5.
//! Three rules keep you from fooling yourself:
//!
//! - **Baselines first.** Report the rule "fade the last hour" and ridge
//!   regression next to the network. Most of what a network finds, they
//!   find too.
//! - **Costs always.** Look at the break-even cost, not at the curve at
//!   zero cost.
//! - **Count your tries.** Every variant you test on the same history is
//!   another lottery ticket. Twenty tries make one "significant" result
//!   by luck alone. Keep the last months untouched until you think you
//!   are done, and run them once.

pub mod backtest;
pub mod carry;
mod features;
pub mod metrics;
mod panel;
mod regressor;
mod ridge;
pub mod trend;
mod universe;
mod walk_forward;

pub use backtest::{Backtest, BacktestConfig, Summary};
pub use features::{
    CLIP, Dataset, FeatureConfig, FeatureGroup, RET_1, RET_SHORT, Scaler,
    build_dataset, build_dataset_for,
};
pub use panel::{
    Candles, CoinHistory, Depth, Flow, HOUR_MS, Panel, Positioning,
    candle_files, format_time, parse_candles, parse_funding, parse_positioning,
    parse_values,
};
pub use regressor::{Epoch, Regressor, TrainConfig, train};
pub use ridge::Ridge;
pub use universe::{UniverseConfig, load_universe, not_crypto, top_by_volume};
pub use walk_forward::{Fold, WalkForward};
