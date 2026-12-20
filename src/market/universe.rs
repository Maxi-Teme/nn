//! Which coins to trade: decided anew every day from what was known then.
//!
//! Testing a strategy on the coins that are large *today* is a quiet way
//! of looking into the future. Today's list holds the winners of the last
//! years; the coins that collapsed or were delisted are not on it. A
//! strategy that buys what went up is flattered by a list on which
//! everything eventually went up, or at least survived.
//!
//! The fix is a universe that only uses the past: at every bar, the
//! `top` coins by traded value over the weeks before. A coin enters when
//! it has become large and leaves when it fades, and a coin that later
//! dies is traded, and lost on, for as long as it was large.

use std::fs;
use std::io;
use std::path::Path;

use ndarray::Array2;

use super::features::rolling_sum;
use super::panel::{
    CoinHistory, Panel, candle_files, parse_candles, parse_funding,
};

/// How the universe is chosen.
#[derive(Debug, Clone)]
pub struct UniverseConfig {
    /// Number of coins traded at any time.
    pub top: usize,
    /// Bars of traded value the ranking looks back over (default 30 days
    /// of hours). A coin needs a full window, so a new listing can enter
    /// after this long at the earliest.
    pub window: usize,
    /// Bars between two rankings (default one day). In between the
    /// members stay the same.
    pub refresh: usize,
}

impl UniverseConfig {
    pub fn new(top: usize) -> Self {
        Self {
            top,
            window: 720,
            refresh: 24,
        }
    }
}

/// For every bar and coin, whether the coin is one of the `top` most
/// traded as of that bar. `quote_volume` is `bars x coins` with `NaN`
/// where a coin did not trade.
///
/// The ranking at bar `t` sums the volume of bars `t - window + 1 ..= t`,
/// nothing later.
pub fn top_by_volume(
    quote_volume: &Array2<f64>,
    config: &UniverseConfig,
) -> Array2<bool> {
    assert!(config.window > 0 && config.refresh > 0, "empty window");
    let (bars, coins) = quote_volume.dim();
    let trailing: Vec<Vec<f64>> = (0..coins)
        .map(|coin| {
            rolling_sum(&quote_volume.column(coin).to_vec(), config.window)
        })
        .collect();

    let mut member = Array2::from_elem((bars, coins), false);
    let mut current: Vec<usize> = Vec::new();
    for t in 0..bars {
        if t % config.refresh == 0 {
            let mut ranked: Vec<(usize, f64)> = (0..coins)
                .map(|coin| (coin, trailing[coin][t]))
                .filter(|(_, volume)| volume.is_finite())
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            current = ranked.iter().take(config.top).map(|&(c, _)| c).collect();
        }
        for &coin in &current {
            member[[t, coin]] = true;
        }
    }
    member
}

/// Loads a folder with the candle files of many coins, most of which
/// never mattered, without holding them all in memory.
///
/// A first pass reads only the traded value of every coin and chooses
/// the universe. A second pass loads the full candles and funding of the
/// coins that were a member at least once. Returns their [`Panel`] and
/// the membership table for it (`bars x coins`).
pub fn load_universe(
    dir: &Path,
    step_ms: i64,
    config: &UniverseConfig,
) -> io::Result<(Panel, Array2<bool>)> {
    let names = candle_files(dir)?;
    let read = |name: &str| -> io::Result<_> {
        parse_candles(&fs::read_to_string(dir.join(format!("{name}.csv")))?)
    };

    // Pass 1: traded value only, on the clock of all coins together.
    let mut volumes = Vec::new();
    for name in &names {
        let candles = read(name)?;
        volumes.push((candles.open_time_ms, candles.quote_volume));
    }
    let times = || volumes.iter().flat_map(|(times, _)| times);
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("no candles in {}", dir.display()),
        )
    };
    let start_ms = *times().min().ok_or_else(invalid)?;
    let end_ms = *times().max().ok_or_else(invalid)?;
    let bars = ((end_ms - start_ms) / step_ms) as usize + 1;
    let mut table = Array2::from_elem((bars, names.len()), f64::NAN);
    for (coin, (times, volume)) in volumes.iter().enumerate() {
        for (time, value) in times.iter().zip(volume) {
            table[[((time - start_ms) / step_ms) as usize, coin]] = *value;
        }
    }
    drop(volumes);
    let member_all = top_by_volume(&table, config);
    drop(table);

    // Pass 2: everything, for the coins that were ever a member.
    let chosen: Vec<usize> = (0..names.len())
        .filter(|&coin| member_all.column(coin).iter().any(|&m| m))
        .collect();
    let mut parts = Vec::new();
    for &coin in &chosen {
        let name = &names[coin];
        let funding_path = dir.join(format!("{name}.funding.csv"));
        let funding = if funding_path.exists() {
            parse_funding(&fs::read_to_string(funding_path)?)?
        } else {
            Vec::new()
        };
        parts.push(CoinHistory {
            symbol: name.clone(),
            candles: read(name)?,
            funding,
        });
    }
    if parts.is_empty() {
        return Err(invalid());
    }
    let panel = Panel::from_parts(&parts, step_ms);

    // The panel's clock may start later than the clock of all coins.
    let offset = ((panel.start_ms - start_ms) / step_ms) as usize;
    let member =
        Array2::from_shape_fn((panel.n_bars(), chosen.len()), |(t, c)| {
            member_all[[t + offset, chosen[c]]]
        });
    Ok((panel, member))
}
