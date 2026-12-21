//! Tests of the market module: loading, features without look-ahead,
//! ridge, the regressor, walk-forward folds and backtest bookkeeping.

use ndarray::{Array2, array, s};
use nn::Float;
use nn::autograd::{GRADIENT_TOLERANCE, Tensor, check_gradients};
use nn::market::backtest::{self, BacktestConfig, target_weights};
use nn::market::metrics::{correlation, rank_correlation, ranks, wide};
use nn::market::{
    Candles, CoinHistory, FeatureConfig, FeatureGroup, HOUR_MS, Panel,
    Regressor, Ridge, Scaler, TrainConfig, UniverseConfig, WalkForward,
    build_dataset, build_dataset_for, format_time, load_universe, not_crypto,
    parse_candles, parse_funding, top_by_volume, train,
};
use nn::market::{Depth, Flow, Positioning, parse_positioning};

/// A small deterministic random generator (xorshift), so the synthetic
/// markets are the same on every run.
struct Random(u64);

impl Random {
    /// Uniform in `[0, 1)`.
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Roughly normal with mean 0 and spread 1 (sum of 12 uniforms).
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// A synthetic market of `coins` random walks. With `signal > 0` the
/// buying pressure of one bar (the taker imbalance) pushes the next bar's
/// return by `signal` typical moves, an effect a model can find.
fn synthetic_panel(bars: usize, coins: usize, signal: f64, seed: u64) -> Panel {
    let mut random = Random(seed);
    let parts: Vec<CoinHistory> = (0..coins)
        .map(|coin| {
            let sigma = 0.004 * (1.0 + coin as f64 * 0.3);
            let mut candles = Candles::default();
            let mut price = 100.0 * (1.0 + coin as f64);
            let mut imbalance = 0.0;
            for bar in 0..bars {
                let open = price;
                let step = sigma * (signal * imbalance + random.normal());
                price *= step.exp();
                let wick = 1.0 + 0.2 * sigma * random.uniform();
                imbalance = 2.0 * random.uniform() - 1.0;
                let volume = 1e6 * (0.5 + random.uniform());
                candles.open_time_ms.push(bar as i64 * HOUR_MS);
                candles.open.push(open);
                candles.high.push(open.max(price) * wick);
                candles.low.push(open.min(price) / wick);
                candles.close.push(price);
                candles.quote_volume.push(volume);
                candles
                    .taker_buy_quote
                    .push(volume * (1.0 + imbalance) / 2.0);
            }
            CoinHistory {
                symbol: format!("COIN{coin}"),
                candles,
                funding: Vec::new(),
                positioning: Vec::new(),
                premium: Vec::new(),
                flow: Vec::new(),
                depth: Vec::new(),
            }
        })
        .collect();
    Panel::from_parts(&parts, HOUR_MS)
}

// ------------------------------------------------------------ loading

#[test]
fn candle_files_parse_with_and_without_header() {
    let body = "1704067200000,42314.0,42603.2,42289.6,42503.5,8459.4,\
                359196345.0,88278,199033806.8\n";
    let header = "open_time_ms,open,high,low,close,volume,quote_volume,\
                  trades,taker_buy_quote_volume\n";
    let plain = parse_candles(body).unwrap();
    let with_header = parse_candles(&format!("{header}{body}")).unwrap();
    assert_eq!(plain, with_header);
    assert_eq!(plain.open_time_ms, [1_704_067_200_000]);
    assert_eq!(plain.close, [42503.5]);
    assert_eq!(plain.quote_volume, [359_196_345.0]);
    assert_eq!(plain.taker_buy_quote, [199_033_806.8]);

    assert!(parse_candles("1704067200000,1,2\n").is_err());
    assert!(parse_candles(&format!("{body}oops,1,2,3,4,5,6,7,8\n")).is_err());
}

#[test]
fn funding_files_parse() {
    let payments =
        parse_funding("time_ms,rate\n1704067200000,0.0001\n5,-0.0002\n")
            .unwrap();
    assert_eq!(payments, [(1_704_067_200_000, 0.0001), (5, -0.0002)]);
    assert!(parse_funding("1,0.1\nbroken\n").is_err());
}

#[test]
fn time_formats_as_utc_date() {
    assert_eq!(format_time(0), "1970-01-01 00:00");
    assert_eq!(format_time(1_704_067_200_000), "2024-01-01 00:00");
    assert_eq!(format_time(1_709_251_199_000), "2024-02-29 23:59");
    assert_eq!(format_time(1_796_079_600_000), "2026-11-30 23:00");
}

/// Coins that start late leave `NaN`, and a funding payment belongs to
/// the bar that ends when it is paid.
#[test]
fn panel_aligns_coins_and_funding() {
    let candles = |times: &[i64]| Candles {
        open_time_ms: times.iter().map(|t| t * HOUR_MS).collect(),
        open: vec![1.0; times.len()],
        high: vec![1.0; times.len()],
        low: vec![1.0; times.len()],
        close: times.iter().map(|&t| 10.0 + t as f64).collect(),
        quote_volume: vec![1.0; times.len()],
        taker_buy_quote: vec![0.5; times.len()],
    };
    let panel = Panel::from_parts(
        &[
            CoinHistory {
                symbol: "A".into(),
                candles: candles(&[0, 1, 2, 3]),
                // Paid at the end of bar 1 (3 ms late) and inside bar 3.
                funding: vec![
                    (2 * HOUR_MS + 3, 0.001),
                    (3 * HOUR_MS + HOUR_MS / 2, -0.002),
                ],
                // Two readings in bar 1 (the later one stays), one in
                // bar 3 without a top trader ratio, one after the end.
                positioning: vec![
                    (HOUR_MS, [100.0, 1.5, 2.0]),
                    (HOUR_MS + 55 * 60_000, [110.0, 1.6, 2.1]),
                    (3 * HOUR_MS, [120.0, f64::NAN, 2.2]),
                    (9 * HOUR_MS, [1.0, 1.0, 1.0]),
                ],
                // The premium at the close of bars 0 and 2.
                premium: vec![(0, 0.0004), (2 * HOUR_MS, -0.0002)],
                flow: Vec::new(),
                depth: Vec::new(),
            },
            CoinHistory {
                symbol: "B".into(),
                candles: candles(&[2, 3]),
                funding: Vec::new(),
                positioning: Vec::new(),
                premium: Vec::new(),
                flow: Vec::new(),
                depth: Vec::new(),
            },
        ],
        HOUR_MS,
    );
    assert_eq!(panel.symbols, ["A", "B"]);
    assert_eq!((panel.n_bars(), panel.n_coins()), (4, 2));
    assert_eq!(panel.close.column(0).to_vec(), [10.0, 11.0, 12.0, 13.0]);
    assert!(panel.close[[0, 1]].is_nan() && panel.close[[1, 1]].is_nan());
    assert_eq!(panel.close[[2, 1]], 12.0);

    assert_eq!(panel.funding.column(0).to_vec(), [0.0, 0.001, 0.0, -0.002]);
    assert!(panel.last_funding[[0, 0]].is_nan());
    assert_eq!(panel.last_funding[[1, 0]], 0.001);
    assert_eq!(panel.last_funding[[2, 0]], 0.001);
    assert_eq!(panel.last_funding[[3, 0]], -0.002);
    assert!(panel.last_funding.column(1).iter().all(|v| v.is_nan()));

    let positioning = panel.positioning.as_ref().unwrap();
    assert!(positioning.open_interest[[0, 0]].is_nan());
    assert_eq!(positioning.open_interest[[1, 0]], 110.0);
    assert_eq!(positioning.top_traders[[1, 0]], 1.6);
    assert_eq!(positioning.accounts[[1, 0]], 2.1);
    assert!(positioning.open_interest[[2, 0]].is_nan());
    assert_eq!(positioning.open_interest[[3, 0]], 120.0);
    assert!(positioning.top_traders[[3, 0]].is_nan());
    assert!(positioning.accounts.column(1).iter().all(|v| v.is_nan()));

    let premium = panel.premium.as_ref().unwrap();
    assert_eq!(premium[[0, 0]], 0.0004);
    assert!(premium[[1, 0]].is_nan());
    assert_eq!(premium[[2, 0]], -0.0002);
    assert!(premium.column(1).iter().all(|v| v.is_nan()));
}

#[test]
fn positioning_files_parse() {
    // As the exchange writes them: empty where nothing was recorded, and
    // zero open interest in its own notation.
    let text = "time_ms,open_interest,top_trader_ratio,account_ratio\n\
                1646708400000,54339.60000000,,2.21875\n\
                1652414400000,0E-8,1.5,\n";
    let readings = parse_positioning(text).unwrap();
    assert_eq!(readings.len(), 2);
    assert_eq!(readings[0].0, 1_646_708_400_000);
    assert_eq!(readings[0].1[0], 54339.6);
    assert!(readings[0].1[1].is_nan());
    assert_eq!(readings[0].1[2], 2.21875);
    assert_eq!(readings[1].1[0], 0.0);
    assert!(readings[1].1[2].is_nan());
    assert!(parse_positioning("1,abc,1,1\n").is_err());
}

// ----------------------------------------------------------- features

/// The central safety check: features of a bar must not change when
/// anything after that bar changes. If this fails, a backtest sees the
/// future and its results are worthless.
#[test]
fn features_do_not_see_the_future() {
    let config = FeatureConfig {
        long_window: 48,
        short_window: 12,
        ..FeatureConfig::default()
    };
    let panel = synthetic_panel(200, 6, 0.0, 7);
    let before = build_dataset(&panel, &config);

    // Rewrite every table from bar `cut + 1` on.
    let cut = 150;
    let mut changed = panel.clone();
    for table in [
        &mut changed.open,
        &mut changed.high,
        &mut changed.low,
        &mut changed.close,
        &mut changed.quote_volume,
        &mut changed.taker_buy_quote,
    ] {
        table
            .slice_mut(s![cut + 1.., ..])
            .mapv_inplace(|v| v * 1.37);
    }
    changed.funding.slice_mut(s![cut + 1.., ..]).fill(0.01);
    changed.last_funding.slice_mut(s![cut + 1.., ..]).fill(0.01);
    let after = build_dataset(&changed, &config);

    let rows = before.rows(&(0..cut + 1));
    assert_eq!(rows, after.rows(&(0..cut + 1)));
    assert!(rows.len() > 100, "the test needs samples before the cut");
    assert_eq!(
        before.x.slice(s![rows.clone(), ..]),
        after.x.slice(s![rows.clone(), ..]),
        "features changed when only the future changed"
    );
    // Targets may look ahead by exactly `horizon` bars and no further.
    let settled = before.rows(&(0..cut + 1 - config.horizon));
    assert_eq!(
        before.y.slice(s![settled.clone(), ..]),
        after.y.slice(s![settled, ..])
    );
    // And the change is visible after the cut, so the test can fail.
    let later = before.rows(&(cut + 1..200));
    assert_ne!(
        before.x.slice(s![later.clone(), ..]),
        after.x.slice(s![later, ..])
    );
}

/// The optional signal groups: same safety check, and a few values that
/// can be reasoned out.
#[test]
fn signal_groups_are_built_from_the_past_only() {
    let config = FeatureConfig {
        long_window: 48,
        short_window: 12,
        slow_window: 60,
        ..FeatureConfig::default()
    };
    assert_eq!(config.groups, [FeatureGroup::Slow, FeatureGroup::Risk]);
    assert_eq!(FeatureGroup::parse("slow"), Some(FeatureGroup::Slow));
    assert_eq!(FeatureGroup::parse("fast"), None);
    let panel = synthetic_panel(500, 6, 0.0, 5);
    let dataset = build_dataset(&panel, &config);
    let basic = build_dataset(
        &panel,
        &FeatureConfig {
            groups: Vec::new(),
            ..config.clone()
        },
    );
    // 15 basic signals, 6 slow, 7 risk, 10 for the market as a whole.
    assert_eq!(basic.n_features(), 25);
    assert_eq!(dataset.n_features(), 38);
    assert_eq!(dataset.feature_names.len(), 38);
    assert_eq!(dataset.feature_names[15], "ret_month");
    assert_eq!(dataset.feature_names[21], "sigma_level");
    assert_eq!(dataset.feature_names[28], "market_ret_1");
    assert!(dataset.x.iter().all(|v| v.is_finite()));
    // The groups add columns; samples and basic columns stay the same.
    assert_eq!(dataset.bar, basic.bar);
    assert_eq!(dataset.x.slice(s![.., ..15]), basic.x.slice(s![.., ..15]));
    assert_eq!(dataset.x.slice(s![.., 28..]), basic.x.slice(s![.., 15..]));

    let column = |name: &str| {
        dataset
            .feature_names
            .iter()
            .position(|n| n == name)
            .unwrap()
    };
    let at = |bar: usize, coin: usize, name: &str| {
        let row = dataset
            .rows(&(bar..bar + 1))
            .find(|&row| dataset.coin[row] == coin)
            .unwrap();
        wide(dataset.x[[row, column(name)]])
    };
    // Coin 5 is made 2.5 times as wild as coin 0, and it shows.
    let gap = at(300, 5, "sigma_level") - at(300, 0, "sigma_level");
    assert!((gap - 2.5f64.ln()).abs() < 0.3, "sigma gap {gap}");
    // All coins are equally old, so nobody is older than average.
    assert_eq!(at(300, 2, "age"), 0.0);
    // Three months back needs 180 bars of history: before that the
    // signal is missing and the coin counts as average.
    assert_eq!(at(100, 2, "ret_quarter"), 0.0);
    assert_ne!(at(300, 2, "ret_quarter"), 0.0);
    // Independent random walks follow the average coin by about their
    // share of it; the wild coin more than the calm one.
    assert!(at(300, 5, "beta") > at(300, 0, "beta"));

    // Rewrite everything after the cut: nothing before it moves.
    let cut = 400;
    let mut changed = panel.clone();
    for table in [
        &mut changed.open,
        &mut changed.high,
        &mut changed.low,
        &mut changed.close,
        &mut changed.quote_volume,
        &mut changed.taker_buy_quote,
    ] {
        table
            .slice_mut(s![cut + 1.., ..])
            .mapv_inplace(|v| v * 1.37);
    }
    let after = build_dataset(&changed, &config);
    let rows = dataset.rows(&(0..cut + 1));
    assert_eq!(
        dataset.x.slice(s![rows.clone(), ..]),
        after.x.slice(s![rows, ..]),
        "signals changed when only the future changed"
    );
    let later = dataset.rows(&(cut + 1..500));
    assert_ne!(
        dataset.x.slice(s![later.clone(), 15..28]),
        after.x.slice(s![later, 15..28])
    );
}

/// Positioning signals: open interest and long/short ratios, relative
/// to the other coins, and "average" where a coin has no record.
#[test]
fn positioning_signals_compare_coins() {
    let config = FeatureConfig {
        long_window: 48,
        short_window: 12,
        slow_window: 60,
        groups: vec![FeatureGroup::Positioning],
        ..FeatureConfig::default()
    };
    let mut panel = synthetic_panel(200, 6, 0.0, 13);
    // Without a record all six columns are zero.
    let without = build_dataset(&panel, &config);
    assert_eq!(without.n_features(), 15 + 6 + 10);
    assert!(without.x.slice(s![.., 15..21]).iter().all(|&v| v == 0.0));

    // Every coin has 1000 contracts open and two longs per short, except:
    // coin 0 doubled its open interest from bar 95 on, and coin 5 has no
    // record at all.
    let mut open_interest = Array2::from_elem((200, 6), 1000.0);
    open_interest.slice_mut(s![95.., 0]).fill(2000.0);
    open_interest.column_mut(5).fill(f64::NAN);
    let mut accounts = Array2::from_elem((200, 6), 2.0);
    accounts.column_mut(1).fill(4.0);
    accounts.column_mut(5).fill(f64::NAN);
    panel.positioning = Some(Positioning {
        open_interest,
        top_traders: Array2::from_elem((200, 6), f64::NAN),
        accounts,
    });
    let dataset = build_dataset(&panel, &config);
    let at = |bar: usize, coin: usize, name: &str| {
        let column = dataset
            .feature_names
            .iter()
            .position(|n| n == name)
            .unwrap();
        let row = dataset
            .rows(&(bar..bar + 1))
            .find(|&row| dataset.coin[row] == coin)
            .unwrap();
        wide(dataset.x[[row, column]])
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-5;
    // At bar 100 coin 0's open interest is twice that of 12 bars ago;
    // the other four with a record did not change. Relative to the
    // average of the five, coin 0 is 4/5 of ln 2 up and the others 1/5
    // down. Coin 5 has no record and counts as average.
    let doubled = 2f64.ln();
    assert!(close(at(100, 0, "oi_change_short"), 0.8 * doubled));
    assert!(close(at(100, 3, "oi_change_short"), -0.2 * doubled));
    assert_eq!(at(100, 5, "oi_change_short"), 0.0);
    // Twelve bars after the jump the short window no longer sees it, the
    // long one still does.
    assert!(close(at(110, 0, "oi_change_short"), 0.0));
    assert!(close(at(110, 0, "oi_change_long"), 0.8 * doubled));
    // The crowd is twice as long in coin 1 as in the other four.
    assert!(close(at(100, 1, "accounts"), 0.8 * doubled));
    assert!(close(at(100, 2, "accounts"), -0.2 * doubled));
    assert_eq!(at(100, 2, "accounts_change"), 0.0);
    // Nobody has a top trader ratio: the column is zero.
    assert_eq!(at(100, 1, "top_traders"), 0.0);
    // The basic columns do not care.
    assert_eq!(dataset.x.slice(s![.., ..15]), without.x.slice(s![.., ..15]));

    // The premium group: coin 2 trades 8 basis points above its coin
    // from bar 90 on, the other five at par.
    let mut premium = Array2::zeros((200, 6));
    premium.slice_mut(s![90.., 2]).fill(0.0008);
    panel.premium = Some(premium);
    let dataset = build_dataset(
        &panel,
        &FeatureConfig {
            groups: vec![FeatureGroup::Premium],
            ..config
        },
    );
    let at = |bar: usize, coin: usize, name: &str| {
        let column = dataset
            .feature_names
            .iter()
            .position(|n| n == name)
            .unwrap();
        let row = dataset
            .rows(&(bar..bar + 1))
            .find(|&row| dataset.coin[row] == coin)
            .unwrap();
        wide(dataset.x[[row, column]])
    };
    // 8 bp are 2 units; relative to the average of six coins 5/6 of it.
    assert!(close(at(95, 2, "premium"), 2.0 * 5.0 / 6.0));
    assert!(close(at(95, 0, "premium"), -2.0 / 6.0));
    // Six of the last twelve bars had the premium.
    assert!(close(at(95, 2, "premium_short"), 1.0 * 5.0 / 6.0));
    assert!(close(at(95, 2, "premium_long"), 0.25 * 5.0 / 6.0));
    assert_eq!(at(80, 2, "premium"), 0.0);
}

/// Flow signals from inside the hours: values that can be reasoned out,
/// and nothing from the future.
#[test]
fn flow_signals_compare_coins_and_use_the_past_only() {
    let config = FeatureConfig {
        long_window: 48,
        short_window: 12,
        slow_window: 60,
        groups: vec![FeatureGroup::Flow],
        ..FeatureConfig::default()
    };
    assert_eq!(FeatureGroup::parse("flow"), Some(FeatureGroup::Flow));
    let mut panel = synthetic_panel(200, 6, 0.0, 21);
    // Every hour: 5-minute variance 1e-4 and prices that follow the flow
    // with a correlation of 0.5, except coin 1, where they follow it
    // fully. Trading is even over the hour except in coin 2, where half
    // of it comes in one burst. Coin 3 had its last quarter hour 1%
    // up on heavy buying at bar 100. Coin 5 has no record.
    let full = |value: f64| Array2::from_elem((200, 6), value);
    let mut return_flow = full(0.5 * (1e-4f64 * 0.01).sqrt());
    return_flow.column_mut(1).fill((1e-4f64 * 0.01).sqrt());
    let mut burst = full(1.0 / 12.0);
    burst.column_mut(2).fill(0.5);
    let mut late_return = full(0.0);
    late_return[[100, 3]] = 0.01;
    let mut late_flow = full(0.0);
    late_flow[[100, 3]] = 0.6;
    let mut flow = Flow {
        variance: full(1e-4),
        return_flow,
        flow_squared: full(0.01),
        late_return,
        late_flow,
        burst,
    };
    for table in [
        &mut flow.variance,
        &mut flow.return_flow,
        &mut flow.flow_squared,
        &mut flow.late_return,
        &mut flow.late_flow,
        &mut flow.burst,
    ] {
        table.column_mut(5).fill(f64::NAN);
    }
    panel.flow = Some(flow);
    let dataset = build_dataset(&panel, &config);
    assert_eq!(dataset.n_features(), 15 + 5 + 10);
    let at = |bar: usize, coin: usize, name: &str| {
        let column = dataset
            .feature_names
            .iter()
            .position(|n| n == name)
            .unwrap();
        let row = dataset
            .rows(&(bar..bar + 1))
            .find(|&row| dataset.coin[row] == coin)
            .unwrap();
        wide(dataset.x[[row, column]])
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-4;
    // Of the five coins with a record coin 1 is 0.5 above the others in
    // correlation: 4/5 of it above the average of the five.
    assert!(close(at(100, 1, "flow_impact"), 0.4));
    assert!(close(at(100, 0, "flow_impact"), -0.1));
    assert_eq!(at(100, 5, "flow_impact"), 0.0, "no record: average");
    // Six times the even share is ln 6 of burst.
    assert!(close(at(100, 2, "burst"), 0.8 * 6f64.ln()));
    assert!(close(at(100, 3, "late_flow"), 0.8 * 0.6));
    assert!(at(100, 3, "late_move") > 0.0);
    assert!(close(at(101, 3, "late_flow"), 0.0), "only that hour");

    // Change everything after bar 150: nothing before it moves.
    let mut changed = panel.clone();
    if let Some(flow) = &mut changed.flow {
        for table in [&mut flow.variance, &mut flow.burst, &mut flow.late_flow]
        {
            table
                .slice_mut(s![151.., ..])
                .mapv_inplace(|v| v * 1.7 + 0.01);
        }
    }
    let after = build_dataset(&changed, &config);
    let rows = dataset.rows(&(0..151));
    assert_eq!(
        dataset.x.slice(s![rows.clone(), ..]),
        after.x.slice(s![rows, ..]),
        "flow signals changed when only the future changed"
    );
}

/// Order book signals: values that can be reasoned out, "average" for
/// a coin without a book, and nothing from the future.
#[test]
fn depth_signals_compare_coins_and_use_the_past_only() {
    let config = FeatureConfig {
        long_window: 48,
        short_window: 12,
        slow_window: 60,
        groups: vec![FeatureGroup::Depth],
        ..FeatureConfig::default()
    };
    assert_eq!(FeatureGroup::parse("depth"), Some(FeatureGroup::Depth));
    let mut panel = synthetic_panel(200, 6, 0.0, 34);
    // A book of 1 M on either side within 1% and 4 M within 5%, except:
    // coin 1 has twice as much waiting to buy near the price, coin 2's
    // book halved from bar 95 on, and coin 5 has no record.
    let full = |value: f64| Array2::from_elem((200, 6), value);
    let mut bid_1 = full(1e6);
    bid_1.column_mut(1).fill(2e6);
    let mut ask_1 = full(1e6);
    bid_1.slice_mut(s![95.., 2]).fill(0.5e6);
    ask_1.slice_mut(s![95.., 2]).fill(0.5e6);
    let mut depth = Depth {
        bid_1,
        ask_1,
        bid_5: full(4e6),
        ask_5: full(4e6),
    };
    for table in [
        &mut depth.bid_1,
        &mut depth.ask_1,
        &mut depth.bid_5,
        &mut depth.ask_5,
    ] {
        table.column_mut(5).fill(f64::NAN);
    }
    panel.depth = Some(depth);
    let dataset = build_dataset(&panel, &config);
    assert_eq!(dataset.n_features(), 15 + 5 + 10);
    let at = |bar: usize, coin: usize, name: &str| {
        let column = dataset
            .feature_names
            .iter()
            .position(|n| n == name)
            .unwrap();
        let row = dataset
            .rows(&(bar..bar + 1))
            .find(|&row| dataset.coin[row] == coin)
            .unwrap();
        wide(dataset.x[[row, column]])
    };
    let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
    let two = 2f64.ln();
    assert!(close(at(100, 1, "book_imbalance"), 0.8 * two));
    assert!(close(at(100, 0, "book_imbalance"), -0.2 * two));
    assert_eq!(at(100, 5, "book_imbalance"), 0.0, "no record: average");
    // Coin 2's book is half its day's average five bars after the drop
    // (12 bars, 5 of them halved: the average is 19/24 of the old book).
    let change = (0.5f64 / (19.0 / 24.0)).ln();
    assert!(close(at(99, 2, "book_change"), 0.8 * change));
    // A day later it is the new normal.
    assert!(close(at(110, 2, "book_change"), 0.0));

    let mut changed = panel.clone();
    if let Some(depth) = &mut changed.depth {
        depth
            .bid_1
            .slice_mut(s![151.., ..])
            .mapv_inplace(|v| v * 3.0);
    }
    let after = build_dataset(&changed, &config);
    let rows = dataset.rows(&(0..151));
    assert_eq!(
        dataset.x.slice(s![rows.clone(), ..]),
        after.x.slice(s![rows, ..]),
        "depth signals changed when only the future changed"
    );
}

/// Which coins have a sample is part of "not seeing the future": a coin
/// that stops trading tomorrow is still there today, with the same
/// features, and so are the others. Only its target is missing.
#[test]
fn a_coin_about_to_stop_trading_keeps_its_samples() {
    let config = FeatureConfig {
        horizon: 3,
        delay: 1,
        long_window: 48,
        short_window: 12,
        ..FeatureConfig::default()
    };
    let panel = synthetic_panel(200, 6, 0.0, 7);
    let before = build_dataset(&panel, &config);

    // Coin 2 trades for the last time in bar `cut`.
    let (cut, dying) = (150, 2);
    let mut stopped = panel.clone();
    for table in [
        &mut stopped.open,
        &mut stopped.high,
        &mut stopped.low,
        &mut stopped.close,
        &mut stopped.quote_volume,
        &mut stopped.taker_buy_quote,
    ] {
        table.slice_mut(s![cut + 1.., dying]).fill(f64::NAN);
    }
    let after = build_dataset(&stopped, &config);

    // Up to the last trade nothing about the samples changes.
    let rows = before.rows(&(0..cut + 1));
    assert_eq!(rows, after.rows(&(0..cut + 1)));
    assert_eq!(before.coin[rows.clone()], after.coin[rows.clone()]);
    assert_eq!(
        before.x.slice(s![rows.clone(), ..]),
        after.x.slice(s![rows.clone(), ..]),
    );
    // The target needs the prices of bars t + 1 and t + 4. From bar
    // `cut - 3` on the dying coin has none, and the others keep theirs,
    // relative to each other.
    for row in rows {
        let (bar, coin) = (after.bar[row], after.coin[row]);
        let expected = coin != dying || bar + 4 <= cut;
        assert_eq!(after.has_target(row), expected, "bar {bar} coin {coin}");
        assert_eq!(after.y[[row, 0]].is_finite(), expected);
    }
    let last = after.rows(&(cut..cut + 1));
    assert_eq!(last.len(), 6);
    assert_eq!(after.with_target(&last).len(), 5);
    let sum: f64 = after
        .with_target(&last)
        .iter()
        .map(|&row| after.relative_move[row])
        .sum();
    assert!(sum.abs() < 1e-12, "relative moves sum to {sum}");
    // After its last trade the coin has no samples.
    let gone = after.rows(&(cut + 1..200));
    assert!(after.coin[gone].iter().all(|&coin| coin != dying));
}

/// The target is what a long position earns: the price change minus the
/// funding it pays while it is held.
#[test]
fn target_counts_funding_paid_while_holding() {
    let config = FeatureConfig {
        horizon: 3,
        delay: 1,
        long_window: 48,
        short_window: 12,
        ..FeatureConfig::default()
    };
    assert!(config.funding_in_target);
    let price_only = FeatureConfig {
        funding_in_target: false,
        ..config.clone()
    };
    let mut panel = synthetic_panel(200, 6, 0.0, 11);
    let plain = build_dataset(&panel, &config);
    // Without funding both targets are the same.
    assert_eq!(
        plain.relative_move[..600],
        build_dataset(&panel, &price_only).relative_move[..600]
    );

    // Longs of coin 0 pay 0.3% in bar 102 and 0.2% in bar 104. A
    // prediction at bar 100 enters at the close of bar 101 and is held
    // over bars 102, 103 and 104; one at bar 101 is held over 103..=105.
    panel.funding[[102, 0]] = 0.003;
    panel.funding[[104, 0]] = 0.002;
    let total = build_dataset(&panel, &config);
    let price = build_dataset(&panel, &price_only);
    let moved = |bar: usize, coin: usize| {
        let row = total
            .rows(&(bar..bar + 1))
            .find(|&row| total.coin[row] == coin)
            .unwrap();
        total.relative_move[row] - price.relative_move[row]
    };
    // Coin 0 loses the funding in its own typical moves; the average of
    // the six coins falls by a sixth of that, so relative to the average
    // coin 0 loses five sixths and every other coin gains one sixth.
    let cost =
        |bar: usize, paid: f64| paid / (total.sigma[[bar, 0]] * 3f64.sqrt());
    assert!((moved(100, 0) + cost(100, 0.005) * 5.0 / 6.0).abs() < 1e-12);
    assert!((moved(100, 3) - cost(100, 0.005) / 6.0).abs() < 1e-12);
    assert!((moved(101, 0) + cost(101, 0.002) * 5.0 / 6.0).abs() < 1e-12);
    // Funding outside the holding period does not count.
    assert_eq!(moved(97, 0), 0.0);
    assert_eq!(moved(104, 0), 0.0);
    // The features do not move: funding in the short window before a
    // bar is a feature, funding after it is not known yet.
    let rows = total.rows(&(0..102));
    assert_eq!(
        total.x.slice(s![rows.clone(), ..]),
        plain.x.slice(s![rows, ..])
    );
}

#[test]
fn dataset_is_relative_and_sorted() {
    let panel = synthetic_panel(400, 6, 0.0, 3);
    let dataset = build_dataset(&panel, &FeatureConfig::default());
    assert!(!dataset.is_empty());
    assert_eq!(dataset.n_features(), dataset.feature_names.len());
    assert!(dataset.bar.is_sorted());
    assert!(dataset.x.iter().all(|v| v.is_finite()));

    // Within a bar the relative moves of all coins cancel.
    let bars = dataset.bar_range();
    let rows = dataset.rows(&(bars.start..bars.start + 1));
    assert_eq!(rows.len(), 6);
    let sum: f64 = dataset.relative_move[rows].iter().sum();
    assert!(sum.abs() < 1e-12, "relative moves sum to {sum}");

    // No samples before a full long window. The last bar has samples
    // (there is something to predict) but no targets (nothing is known
    // about what came next).
    assert!(bars.start >= 168);
    assert_eq!(bars.end, 400);
    let last = dataset.rows(&(399..400));
    assert_eq!(last.len(), 6);
    assert!(dataset.with_target(&last).is_empty());
    let all = dataset.with_target(&(0..dataset.len()));
    assert_eq!(all.len(), dataset.len() - 6);
    assert!(all.iter().all(|&row| dataset.y[[row, 0]].is_finite()));
}

#[test]
fn scaler_uses_the_given_rows() {
    let x: Array2<Float> = array![[1.0, 5.0], [3.0, 5.0]];
    let scaler = Scaler::fit(&x);
    let scaled = scaler.transform(&x);
    assert_eq!(scaled, array![[-1.0, 0.0], [1.0, 0.0]]);
}

// ----------------------------------------------------------- universe

/// Four coins with steady volumes 4 > 3 > 2 > 1; the last one becomes the
/// most traded from bar 30 on.
fn volumes_with_a_newcomer() -> Array2<f64> {
    Array2::from_shape_fn((80, 4), |(bar, coin)| match coin {
        3 if bar >= 30 => 10.0,
        _ => 4.0 - coin as f64,
    })
}

#[test]
fn universe_ranks_by_past_volume_only() {
    let config = UniverseConfig {
        top: 2,
        window: 10,
        refresh: 5,
        exclude: Vec::new(),
        min_age: 0,
    };
    let volume = volumes_with_a_newcomer();
    let member = top_by_volume(&volume, &config);
    let members = |bar: usize| -> Vec<usize> {
        (0..4).filter(|&coin| member[[bar, coin]]).collect()
    };
    // Nobody before the first ranking with a full window (bar 10).
    assert!(members(9).is_empty());
    assert_eq!(members(10), [0, 1]);
    // The newcomer overtakes coin 1 (window sum 30) after three bars at
    // 10, during bar 32. The next ranking is at bar 35; until then the
    // members stay.
    assert_eq!(members(34), [0, 1]);
    assert_eq!(members(35), [0, 3]);
    assert_eq!(members(79), [0, 3]);
    assert!(
        member
            .rows()
            .into_iter()
            .all(|row| { row.iter().filter(|&&m| m).count() <= config.top })
    );

    // Changing the future does not change the past.
    let mut changed = volume.clone();
    changed.slice_mut(s![41.., ..]).fill(1e9);
    let after = top_by_volume(&changed, &config);
    assert_eq!(member.slice(s![..41, ..]), after.slice(s![..41, ..]));

    // A coin that stops trading drops out at the next ranking.
    let mut dead = volume.clone();
    dead.slice_mut(s![50.., 0]).fill(f64::NAN);
    let member = top_by_volume(&dead, &config);
    assert!(member[[49, 0]] && !member[[50, 0]]);

    // A fresh listing has to wait: coin 3 lists at bar 30 and is the most
    // traded at once. Without a minimum age it is picked at the first
    // ranking with a full window (bar 40), with 25 bars not before bar 55.
    let mut fresh = volume;
    fresh.slice_mut(s![..30, 3]).fill(f64::NAN);
    let member = top_by_volume(&fresh, &config);
    assert!(!member[[39, 3]] && member[[40, 3]]);
    let seasoned = UniverseConfig {
        min_age: 25,
        ..config
    };
    let member = top_by_volume(&fresh, &seasoned);
    assert!(!member[[54, 3]] && member[[55, 3]]);
    assert!(member[[54, 0]] && member[[54, 1]]);
}

#[test]
fn dataset_only_holds_members() {
    let config = FeatureConfig {
        long_window: 48,
        short_window: 12,
        min_coins: 2,
        ..FeatureConfig::default()
    };
    let panel = synthetic_panel(200, 6, 0.0, 9);
    // Coins 0..3 are members in the first half, coins 3..6 in the second.
    let member = Array2::from_shape_fn((200, 6), |(bar, coin)| {
        (bar < 120) == (coin < 3)
    });
    let dataset = build_dataset_for(&panel, &config, Some(&member));
    assert!(dataset.len() > 300);
    for (&bar, &coin) in dataset.bar.iter().zip(&dataset.coin) {
        assert!(member[[bar, coin]], "bar {bar} holds non-member {coin}");
    }
    // Relative means relative to the members: their moves cancel.
    let rows = dataset.rows(&(100..101));
    assert_eq!(rows.len(), 3);
    assert!(dataset.relative_move[rows].iter().sum::<f64>().abs() < 1e-12);

    // Without a table every coin takes part.
    let all = build_dataset(&panel, &config);
    assert_eq!(all.rows(&(100..101)).len(), 6);
}

#[test]
fn universe_loader_skips_coins_that_never_mattered() {
    let dir = std::env::temp_dir()
        .join(format!("nn-test-{}-universe", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // BIG and MID trade from bar 0, TINY never matters, LATE starts at
    // bar 20.
    // GOLDUSDT trades more than all of them but is not a coin.
    let coins = [("BIG", 0, 30.0), ("LATE", 20, 20.0), ("MID", 0, 10.0)];
    let others = [("TINY", 0, 1.0), ("GOLDUSDT", 0, 99.0)];
    for (name, first, volume) in coins.iter().chain(&others) {
        let mut text = String::from("open_time_ms,o,h,l,c,v,qv,n,tb\n");
        for bar in *first..60 {
            let time = 1_700_000_000_000 + bar as i64 * HOUR_MS;
            text += &format!("{time},1,1,1,1,0,{volume},0,{}\n", volume / 2.0);
        }
        std::fs::write(dir.join(format!("{name}.csv")), text).unwrap();
    }
    std::fs::write(
        dir.join("BIG.funding.csv"),
        format!("time_ms,rate\n{},0.001\n", 1_700_000_000_000 + 2 * HOUR_MS),
    )
    .unwrap();

    let config = UniverseConfig {
        top: 2,
        window: 5,
        refresh: 5,
        exclude: vec!["GOLD".to_owned()],
        min_age: 0,
    };
    assert!(config.excludes("GOLDUSDT") && !config.excludes("BIG"));
    let (panel, member) = load_universe(&dir, HOUR_MS, &config).unwrap();
    let with_gold = UniverseConfig {
        exclude: Vec::new(),
        ..config.clone()
    };
    let (unfiltered, _) = load_universe(&dir, HOUR_MS, &with_gold).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(unfiltered.symbols.contains(&"GOLDUSDT".to_owned()));

    assert_eq!(panel.symbols, ["BIG", "LATE", "MID"]);
    assert_eq!(member.dim(), (60, 3));
    assert_eq!(panel.funding[[1, 0]], 0.001);
    let members = |bar: usize| -> Vec<usize> {
        (0..3).filter(|&coin| member[[bar, coin]]).collect()
    };
    assert_eq!(members(5), [0, 2]);
    // LATE has its first full window at bar 24 and is ranked at bar 25.
    assert_eq!(members(24), [0, 2]);
    assert_eq!(members(25), [0, 1]);
}

// ------------------------------------------------------------- models

#[test]
fn ridge_recovers_a_linear_rule() {
    let mut random = Random(11);
    let n = 400;
    let x = Array2::from_shape_fn((n, 3), |_| random.normal() as Float);
    let y = Array2::from_shape_fn((n, 1), |(i, _)| {
        2.0 * x[[i, 0]] - 0.5 * x[[i, 1]] + 0.25
    });
    let exact = Ridge::fit(&x, &y, 0.0);
    for (weight, expected) in exact.weights.iter().zip([2.0, -0.5, 0.0]) {
        assert!((weight - expected).abs() < 1e-4, "weights {exact:?}");
    }
    assert!((exact.intercept - 0.25).abs() < 1e-4);
    let predicted = exact.predict(&x);
    assert!((predicted[0] - wide(y[[0, 0]])).abs() < 1e-4);

    // A penalty shrinks the weights toward zero.
    let shrunk = Ridge::fit(&x, &y, 1.0);
    assert!(shrunk.weights[0].abs() < exact.weights[0].abs() * 0.7);
}

#[test]
fn losses_match_their_formulas_and_gradients() {
    let predictions = Tensor::param(array![[0.3], [-0.5], [2.0], [-3.0]]);
    let targets = Tensor::new(array![[0.0], [0.0], [0.0], [0.0]]);

    // (0.09 + 0.25 + 4 + 9) / 4
    assert!((predictions.mse(&targets).item() - 3.335).abs() < 1e-5);
    // (0.045 + 0.125 + 1.5 + 2.5) / 4
    assert!((predictions.huber(&targets, 1.0).item() - 1.0425).abs() < 1e-5);

    for loss in [
        (|p: &Tensor, t: &Tensor| p.mse(t)) as fn(&Tensor, &Tensor) -> Tensor,
        |p: &Tensor, t: &Tensor| p.huber(t, 1.0),
    ] {
        let error = check_gradients(std::slice::from_ref(&predictions), || {
            loss(&predictions, &targets)
        });
        assert!(error < GRADIENT_TOLERANCE, "gradient error {error}");
    }
}

#[test]
fn regressor_starts_at_zero_and_learns_an_interaction() {
    let mut random = Random(5);
    let sample = |n: usize, random: &mut Random| {
        let x = Array2::from_shape_fn((n, 2), |_| random.normal() as Float);
        // The product of two features: invisible to a linear model.
        let y = Array2::from_shape_fn((n, 1), |(i, _)| x[[i, 0]] * x[[i, 1]]);
        (x, y)
    };
    let (x_train, y_train) = sample(2000, &mut random);
    let (x_validation, y_validation) = sample(500, &mut random);

    let mut model = Regressor::new(2, &[16, 16]);
    assert!(model.predict(&x_validation).iter().all(|&p| p == 0.0));

    let config = TrainConfig {
        epochs: 60,
        batch_size: 64,
        learning_rate: 3e-3,
        weight_decay: 0.0,
        patience: 60,
        ..TrainConfig::default()
    };
    let history = train(
        &mut model,
        &x_train,
        &y_train,
        &x_validation,
        &y_validation,
        &config,
    );
    assert!(history.last().unwrap().train_loss < history[0].train_loss);

    let targets: Vec<f64> = y_validation.iter().map(|&v| wide(v)).collect();
    let network = correlation(&model.predict(&x_validation).to_vec(), &targets);
    let linear = Ridge::fit(&x_train, &y_train, 0.0);
    let ridge = correlation(&linear.predict(&x_validation).to_vec(), &targets);
    assert!(network > 0.8, "network correlation {network}");
    assert!(ridge.abs() < 0.2, "ridge correlation {ridge}");
}

/// The built-in list of perps that are not coins.
#[test]
fn stocks_and_metals_are_not_crypto() {
    let config = UniverseConfig::new(30);
    assert_eq!(config.exclude, not_crypto());
    for name in ["XAUUSDT", "TSLAUSDT", "QQQUSDT", "SKHYNIXUSDT", "PAXGUSDT"] {
        assert!(config.excludes(name), "{name} should be left out");
    }
    for name in ["BTCUSDT", "ETHUSDT", "1000PEPEUSDT", "HYPEUSDT", "LUNAUSDT"] {
        assert!(!config.excludes(name), "{name} should stay");
    }
    let mut names = not_crypto();
    let listed = names.len();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), listed, "a ticker is listed twice");
}

// ------------------------------------------------------- walk forward

#[test]
fn folds_keep_the_future_out() {
    let walk = WalkForward {
        min_train: 100,
        max_train: None,
        validation: 20,
        test: 30,
        gap: 2,
    };
    let folds = walk.folds(10..200);
    assert_eq!(folds.len(), 3);
    assert_eq!(folds[0].train, 10..110);
    assert_eq!(folds[0].validation, 112..132);
    assert_eq!(folds[0].test, 134..164);
    assert_eq!(folds[1].train, 10..140);
    assert_eq!(folds[1].test, 164..194);
    // The last test block is cut at the end of the data.
    assert_eq!(folds[2].test, 194..200);
    for fold in &folds {
        assert!(fold.train.end + walk.gap <= fold.validation.start);
        assert!(fold.validation.end + walk.gap <= fold.test.start);
    }

    let rolling = WalkForward {
        max_train: Some(100),
        ..walk
    };
    assert_eq!(rolling.folds(10..200)[1].train, 40..140);
    assert!(rolling.folds(0..100).is_empty());
}

// ----------------------------------------------------------- backtest

#[test]
fn ranks_and_rank_correlation() {
    assert_eq!(ranks(&[10.0, 30.0, 20.0, 30.0]), [0.0, 2.5, 1.0, 2.5]);
    let a = [1.0, 2.0, 3.0, 4.0];
    assert!(
        (rank_correlation(&a, &[1.0, 10.0, 100.0, 1000.0]) - 1.0).abs() < 1e-12
    );
    assert!((rank_correlation(&a, &[4.0, 3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
}

#[test]
fn target_weights_balance_risk_with_unit_exposure() {
    let predictions = [0.5, -0.1, f64::NAN, 0.3];
    let sigma = [0.01, 0.02, 0.01, 0.04];
    let weights = target_weights(&predictions, &sigma);
    assert_eq!(weights[2], 0.0);
    assert!((weights.iter().map(|w| w.abs()).sum::<f64>() - 1.0).abs() < 1e-12);
    // Long and short carry the same risk: weight x volatility cancels.
    let risk: f64 = weights.iter().zip(sigma).map(|(w, s)| w * s).sum();
    assert!(risk.abs() < 1e-12, "net risk {risk}");
    // Above-average predictions are bought, the wilder coin less so.
    assert!(weights[0] > 0.0 && weights[3] > 0.0 && weights[1] < 0.0);
    assert!(weights[0] > weights[3]);

    // Nothing to rank: no position.
    assert_eq!(target_weights(&[0.0, 0.0], &[0.01, 0.01]), [0.0, 0.0]);
    assert_eq!(target_weights(&[1.0, f64::NAN], &[0.01, 0.01]), [0.0, 0.0]);
    assert_eq!(target_weights(&[1.0, 2.0], &[0.01, f64::NAN]), [0.0, 0.0]);
}

/// Two coins, three bars, every number checked by hand.
#[test]
fn backtest_counts_price_funding_and_costs() {
    let table = |rows: [[f64; 2]; 3]| {
        Array2::from_shape_vec((3, 2), rows.concat()).unwrap()
    };
    let close = table([[100.0, 100.0], [110.0, 100.0], [110.0, 90.0]]);
    let panel = Panel {
        symbols: vec!["A".into(), "B".into()],
        start_ms: 0,
        step_ms: HOUR_MS,
        open: close.clone(),
        high: close.clone(),
        low: close.clone(),
        close,
        quote_volume: Array2::ones((3, 2)),
        taker_buy_quote: Array2::ones((3, 2)),
        // Coin A's longs pay 1% during bar 1.
        funding: table([[0.0, 0.0], [0.01, 0.0], [0.0, 0.0]]),
        last_funding: Array2::zeros((3, 2)),
        positioning: None,
        premium: None,
        flow: None,
        depth: None,
    };
    let sigma = Array2::from_elem((3, 2), 0.01);
    // Bar 0: long A, short B. Bar 1: the opposite.
    let predictions = table([[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]]);

    let result = backtest::run(
        &panel,
        &sigma,
        &predictions,
        0..3,
        &BacktestConfig::default(),
    );
    // Bar 0 -> 1: +0.5 of A rises 10%; pays 1% funding on 0.5.
    // Bar 1 -> 2: +0.5 of B falls 10%.
    let close_to = |a: &[f64], b: &[f64]| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
    };
    assert!(
        close_to(&result.price, &[0.05, -0.05]),
        "{:?}",
        result.price
    );
    assert!(close_to(&result.funding, &[-0.005, 0.0]));
    // Open 1, flip 2, plus 1 for closing at the end.
    assert!(close_to(&result.turnover, &[1.0, 3.0]));
    // Bar 0 -> 1: the average coin rose 5%. A beat it by 5% and was
    // bought, B fell 5% behind and was sold: both sides earned 0.025.
    // Bar 1 -> 2: the average coin fell 5%, and both sides were wrong.
    assert!(close_to(&result.long_picks, &[0.025, -0.025]));
    assert!(close_to(&result.short_picks, &[0.025, -0.025]));
    // A was held long, then short; B the other way round.
    assert!(close_to(&result.coin_position, &[0.0, 0.0]));
    assert!(close_to(&result.coin_exposure, &[1.0, 1.0]));

    // 10 bp on 4 units traded is 0.004 in total.
    let net: f64 = result.net(10.0).iter().sum();
    assert!((net - (-0.005 - 0.004)).abs() < 1e-12, "net {net}");
    let summary = result.summary(10.0, 8766.0);
    assert_eq!(summary.bars, 2);
    assert!((summary.breakeven_bps - (-0.005 / 4.0 * 1e4)).abs() < 1e-9);
    assert!((summary.turnover - 2.0).abs() < 1e-12);

    // Per coin: A earned 5% and paid 0.5% funding, B lost 5%; each coin
    // was opened, flipped and closed.
    assert!(close_to(&result.coin_profit, &[0.045, -0.05]));
    assert!(close_to(&result.coin_turnover, &[2.0, 2.0]));
    assert_eq!(result.bar, [1, 2]);
    let second = result.period(|bar| bar == 2);
    assert!(close_to(&second.price, &[-0.05]));
    assert!(close_to(&second.turnover, &[3.0]));

    // Two stretches glued together are one longer record.
    let mut twice = result.clone();
    twice.extend(result.clone());
    assert_eq!(twice.bar, [1, 2, 1, 2]);
    assert!(close_to(&twice.turnover, &[1.0, 3.0, 1.0, 3.0]));
    assert!(close_to(&twice.coin_turnover, &[4.0, 4.0]));
    assert!((twice.net(10.0).iter().sum::<f64>() - 2.0 * net).abs() < 1e-12);

    // Moving half of the way trades half as much at first.
    let slow = backtest::run(
        &panel,
        &sigma,
        &predictions,
        0..3,
        &BacktestConfig {
            smoothing: 0.5,
            ..BacktestConfig::default()
        },
    );
    assert!((slow.turnover[0] - 0.5).abs() < 1e-12);
    assert!((slow.price[0] - 0.025).abs() < 1e-12);
}

/// A coin that stops trading is held until its last price, and what it
/// did in its last bar counts. A backtest that only holds coins it knows
/// will still be there tomorrow sidesteps every collapse.
#[test]
fn backtest_holds_a_coin_until_it_stops_trading() {
    let table = |rows: [[f64; 3]; 4]| {
        Array2::from_shape_vec((4, 3), rows.concat()).unwrap()
    };
    // C halves in bar 1 and has no price after that.
    let nan = f64::NAN;
    let close = table([
        [100.0, 100.0, 100.0],
        [100.0, 100.0, 50.0],
        [100.0, 100.0, nan],
        [100.0, 100.0, nan],
    ]);
    let panel = Panel {
        symbols: vec!["A".into(), "B".into(), "C".into()],
        start_ms: 0,
        step_ms: HOUR_MS,
        open: close.clone(),
        high: close.clone(),
        low: close.clone(),
        close,
        quote_volume: Array2::ones((4, 3)),
        taker_buy_quote: Array2::ones((4, 3)),
        funding: Array2::zeros((4, 3)),
        last_funding: Array2::zeros((4, 3)),
        positioning: None,
        premium: None,
        flow: None,
        depth: None,
    };
    let sigma = Array2::from_elem((4, 3), 0.01);
    // The model likes C: weights -0.25, -0.25, +0.5. It keeps saying so
    // in bar 1, when C has its last price.
    let predictions =
        Array2::from_shape_fn(
            (4, 3),
            |(_, coin)| {
                if coin == 2 { 1.0 } else { -0.5 }
            },
        );
    let config = BacktestConfig {
        horizon: 2,
        ..BacktestConfig::default()
    };
    let result = backtest::run(&panel, &sigma, &predictions, 0..4, &config);
    // With a horizon of 2 the first bar holds half the target book:
    // +0.25 of C, which halves. Then C is held at its last price (no
    // further change), and is gone from bar 2 on.
    assert_eq!(result.bar, [1, 2, 3]);
    assert!((result.price[0] - (-0.125)).abs() < 1e-12);
    assert_eq!(result.price[1..], [0.0, 0.0]);
    assert!((result.coin_profit[2] - (-0.125)).abs() < 1e-12);
    // C: bought 0.25, bought 0.25 more, all 0.5 settled at once when the
    // price is gone (not half of it, as the horizon alone would do).
    assert!((result.coin_turnover[2] - 1.0).abs() < 1e-12);
    assert!((result.coin_exposure[2] - 0.75).abs() < 1e-12);
    // A and B: -0.125 each, then -0.25 each. Without C, A and B are
    // equal and there is nothing to rank: their targets are 0, and the
    // book of bar 2 is the average of (-0.25, -0.25) and (0, 0).
    assert!((result.turnover[0] - 0.5).abs() < 1e-12);
    assert!((result.turnover[1] - 0.5).abs() < 1e-12);
    assert!((result.turnover[2] - (0.5 + 0.25 + 0.25)).abs() < 1e-12);
}

/// End to end on a synthetic market with a planted effect: the models
/// find it out of sample, the backtest turns it into profit, and a rule
/// that looks at the wrong thing finds nothing.
#[test]
fn planted_signal_is_found_out_of_sample() {
    let panel = synthetic_panel(1500, 8, 0.3, 42);
    let dataset = build_dataset(&panel, &FeatureConfig::default());
    let folds = WalkForward {
        min_train: 700,
        max_train: None,
        validation: 200,
        test: 400,
        gap: 1,
    }
    .folds(dataset.bar_range());
    let fold = &folds[0];

    let part = |bars| {
        let rows = dataset.rows(bars);
        (
            dataset.x.slice(s![rows.clone(), ..]).to_owned(),
            dataset.y.slice(s![rows.clone(), ..]).to_owned(),
            rows,
        )
    };
    let (x_train, y_train, _) = part(&fold.train);
    let (x_validation, y_validation, _) = part(&fold.validation);
    let (x_test, _, test_rows) = part(&fold.test);
    let scaler = Scaler::fit(&x_train);
    let (x_train, x_validation, x_test_scaled) = (
        scaler.transform(&x_train),
        scaler.transform(&x_validation),
        scaler.transform(&x_test),
    );

    let ridge = Ridge::fit(&x_train, &y_train, 0.1);
    let mut network = Regressor::new(dataset.n_features(), &[16]);
    train(
        &mut network,
        &x_train,
        &y_train,
        &x_validation,
        &y_validation,
        &TrainConfig {
            batch_size: 128,
            ..TrainConfig::default()
        },
    );

    let taker = dataset
        .feature_names
        .iter()
        .position(|name| name == "taker_1")
        .unwrap();
    let largest = (0..ridge.weights.len())
        .max_by(|&a, &b| {
            ridge.weights[a].abs().total_cmp(&ridge.weights[b].abs())
        })
        .unwrap();
    assert_eq!(largest, taker, "ridge should lean on the planted feature");

    let ridge_test = ridge.predict(&x_test_scaled);
    let network_test = network.predict(&x_test_scaled);
    let shape = (panel.n_bars(), panel.n_coins());
    let mut tables = vec![Array2::from_elem(shape, f64::NAN); 3];
    for (i, row) in test_rows.enumerate() {
        let at = [dataset.bar[row], dataset.coin[row]];
        tables[0][at] = ridge_test[i];
        tables[1][at] = network_test[i];
        tables[2][at] = -wide(x_test[[i, nn::market::RET_1]]);
    }
    let summary = |table: &Array2<f64>| {
        backtest::run(
            &panel,
            &dataset.sigma,
            table,
            fold.test.clone(),
            &BacktestConfig::default(),
        )
        .summary(0.0, panel.bars_per_year())
    };
    let (ridge, network, fade) = (
        summary(&tables[0]),
        summary(&tables[1]),
        summary(&tables[2]),
    );
    assert!(ridge.ic > 0.1, "ridge IC {}", ridge.ic);
    assert!(ridge.ic_t > 5.0 && ridge.breakeven_bps > 0.0);
    assert!(network.ic > 0.07, "network IC {}", network.ic);
    assert!(network.gross_bp > 0.0);
    assert!(fade.ic.abs() < 0.05, "fade IC {}", fade.ic);
}
