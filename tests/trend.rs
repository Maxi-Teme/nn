//! Tests of the trend backtest: dates, the calendar, volatility that only
//! looks back, and the bookkeeping of positions, costs and funding.

use ndarray::Array2;
use nn::market::trend::{
    MacroPanel, Rule, TrendConfig, ewma_volatility, parse_daily, parse_date,
    run_trend,
};

#[test]
fn dates_count_days_since_1970() {
    assert_eq!(parse_date("1970-01-01"), Some(0));
    assert_eq!(parse_date("1970-01-02"), Some(1));
    assert_eq!(parse_date("2000-03-01"), Some(11_017));
    assert_eq!(parse_date("2026-12-21"), Some(20_808));
    assert_eq!(parse_date("1969-12-31"), Some(-1));
    // A timestamp after the date is ignored.
    assert_eq!(parse_date("2024-02-29 00:00:00"), parse_date("2024-02-29"));
    assert_eq!(parse_date("2024-13-01"), None);
    assert_eq!(parse_date("close"), None);
}

#[test]
fn daily_files_skip_a_header_and_reject_bad_rows() {
    let rows =
        parse_daily("date,close\n2020-01-02,10.5\n\n2020-01-03,11\n").unwrap();
    assert_eq!(rows, vec![(18_263, 10.5), (18_264, 11.0)]);
    assert!(parse_daily("2020-01-02,10\n2020-01-03,x\n").is_err());
}

/// Two assets: `A` trades every day, `B` skips day 2 and starts on day 1.
fn small_panel() -> MacroPanel {
    MacroPanel::from_series(
        vec!["A".into(), "B".into()],
        vec!["metal".into(), "crypto".into()],
        vec![true, true],
        &[
            vec![(0, 100.0), (1, 110.0), (2, 121.0), (3, 121.0)],
            vec![(1, 50.0), (3, 60.0)],
        ],
    )
}

#[test]
fn returns_are_zero_on_days_without_a_close() {
    let panel = small_panel();
    assert_eq!(panel.days, vec![0, 1, 2, 3]);
    let r = panel.returns();
    assert_eq!(r[[0, 0]], 0.0);
    assert!((r[[1, 0]] - 0.1).abs() < 1e-12);
    assert!(r[[0, 1]].is_nan(), "no history before the first close");
    assert_eq!(r[[1, 1]], 0.0);
    assert_eq!(r[[2, 1]], 0.0, "no close that day");
    assert!((r[[3, 1]] - 0.2).abs() < 1e-12);
}

/// `n` days of one asset with the given daily returns, on weekdays only
/// when `weekends` is false.
fn series(returns: &[f64], weekends: bool) -> Vec<(i64, f64)> {
    let mut price = 100.0;
    let mut day = 0i64;
    let mut rows = vec![(day, price)];
    for r in returns {
        day += 1;
        // 1970-01-01 was a Thursday: day 2 is a Saturday.
        while !weekends && matches!(day.rem_euclid(7), 2 | 3) {
            day += 1;
        }
        price *= 1.0 + r;
        rows.push((day, price));
    }
    rows
}

#[test]
fn volatility_only_uses_the_past_and_is_scaled_by_trading_days() {
    let calm = vec![0.01; 400];
    let mut jump = calm.clone();
    jump[300] = 0.5;
    let a = MacroPanel::from_series(
        vec!["X".into()],
        vec!["metal".into()],
        vec![true],
        &[series(&calm, false)],
    );
    let b = MacroPanel::from_series(
        vec!["X".into()],
        vec!["metal".into()],
        vec![true],
        &[series(&jump, false)],
    );
    let va = ewma_volatility(&a, &a.returns(), 60.0, 20);
    let vb = ewma_volatility(&b, &b.returns(), 60.0, 20);
    assert!(va[[10, 0]].is_nan(), "warm-up");
    // The jump is the return into row 301.
    for t in 0..=300 {
        assert_eq!(
            va[[t, 0]].to_bits(),
            vb[[t, 0]].to_bits(),
            "day {t} saw the jump"
        );
    }
    assert!(vb[[301, 0]] > va[[301, 0]]);
    // Constant 1% a day on a weekday calendar: about 1% times sqrt(261).
    let expected = 0.01 * a.trading_days_per_year(0).sqrt();
    assert!((va[[399, 0]] - expected).abs() < 1e-9);
    assert!((a.trading_days_per_year(0) - 261.0).abs() < 3.0);
    let weekly = MacroPanel::from_series(
        vec!["X".into()],
        vec!["crypto".into()],
        vec![true],
        &[series(&calm, true)],
    );
    assert!((weekly.trading_days_per_year(0) - 365.25).abs() < 1.0);
}

#[test]
fn a_series_that_stops_is_no_longer_held() {
    let mut rows = series(&[0.001; 600], true);
    let stopped: Vec<(i64, f64)> = rows.iter().copied().take(450).collect();
    rows.truncate(600);
    let panel = MacroPanel::from_series(
        vec!["LIVE".into(), "DEAD".into()],
        vec!["metal".into(), "metal".into()],
        vec![true, true],
        &[rows, stopped],
    );
    let returns = panel.returns();
    let vol = ewma_volatility(&panel, &returns, 60.0, 20);
    let book = run_trend(
        &panel,
        &returns,
        &vol,
        0..panel.n_days(),
        &[true, true],
        &TrendConfig::default(),
    );
    assert!(book.last_weights[0] > 0.0);
    assert_eq!(book.last_weights[1], 0.0);
}

/// Bookkeeping by hand: one asset rising 1% a day, rule always long,
/// decisions every day, traded a day late.
#[test]
fn positions_costs_and_funding_add_up() {
    let rising = series(&[0.01; 40], true);
    let panel = MacroPanel::from_series(
        vec!["X".into()],
        vec!["metal".into()],
        vec![true],
        &[rising],
    );
    let returns = panel.returns();
    // A flat volatility of 20% a year so the size is 0.4 / 0.2 = 2.
    let vol = Array2::from_elem(returns.dim(), 0.20);
    let config = TrendConfig {
        rule: Rule::LongOnly,
        lookback: 5,
        rebalance: 1,
        delay: 1,
        cost_bps: 10.0,
        funding: 0.365,
        ..TrendConfig::default()
    };
    let book =
        run_trend(&panel, &returns, &vol, 0..panel.n_days(), &[true], &config);
    // The first decision with a 5-day trend is at the close of day 5.
    assert_eq!(book.day[0], 5);
    assert_eq!(book.gross[0], 0.0, "nothing traded on the decision day");
    // Bought at the close of day 6: cost 2 units at 10 bp.
    assert!((book.costs[1] - 2.0 * 10e-4).abs() < 1e-12);
    assert_eq!(book.price[1], 0.0, "held from the close of day 6 on");
    // Day 7: 2 x 1% price, 2 x 0.1% funding paid; no more trading.
    assert!((book.price[2] - 0.02).abs() < 1e-12);
    assert!((book.funding[2] + 2.0 * 0.001).abs() < 1e-12);
    assert_eq!(book.costs[2], 0.0);
    assert!((book.gross[2] - 2.0).abs() < 1e-12);
    let total: f64 = book.total().iter().sum();
    let parts: f64 = book.price.iter().chain(&book.funding).sum::<f64>()
        - book.costs.iter().sum::<f64>();
    assert!((total - parts).abs() < 1e-12);
    assert!(
        (book.asset_profit[0]
            - (book.price.iter().sum::<f64>()
                + book.funding.iter().sum::<f64>()))
        .abs()
            < 1e-12
    );
}

#[test]
fn rules_follow_the_sign_of_the_trend() {
    // Down for 60 days.
    let falling = series(&[-0.005; 60], true);
    let panel = MacroPanel::from_series(
        vec!["X".into()],
        vec!["metal".into()],
        vec![true],
        &[falling],
    );
    let returns = panel.returns();
    let vol = Array2::from_elem(returns.dim(), 0.40);
    let run = |rule| {
        let config = TrendConfig {
            rule,
            lookback: 24,
            rebalance: 1,
            ..TrendConfig::default()
        };
        run_trend(&panel, &returns, &vol, 0..panel.n_days(), &[true], &config)
            .last_weights[0]
    };
    assert!((run(Rule::LongOnly) - 1.0).abs() < 1e-12);
    assert_eq!(run(Rule::LongFlat), 0.0, "long or out never shorts");
    assert!((run(Rule::LongShort) + 1.0).abs() < 1e-12);
    assert!((run(Rule::Blend) + 1.0).abs() < 1e-12);
}

#[test]
fn signals_do_not_see_the_future() {
    let mut returns = vec![0.002; 500];
    let base = series(&returns, false);
    returns[450] = -0.9;
    let crash = series(&returns, false);
    let run = |rows: Vec<(i64, f64)>| {
        let panel = MacroPanel::from_series(
            vec!["X".into()],
            vec!["equity".into()],
            vec![true],
            &[rows],
        );
        let r = panel.returns();
        let vol = ewma_volatility(&panel, &r, 60.0, 60);
        run_trend(
            &panel,
            &r,
            &vol,
            0..panel.n_days(),
            &[true],
            &TrendConfig::default(),
        )
    };
    let (a, b) = (run(base), run(crash));
    // Same book up to the crash day; the crash itself is lost by both.
    let cut = a.day.iter().position(|&t| t == 451).unwrap();
    assert_eq!(a.total()[..cut], b.total()[..cut]);
    assert!(b.total()[cut] < -0.5);
}

#[test]
fn a_book_over_later_assets_starts_with_them() {
    let panel = MacroPanel::from_series(
        vec!["OLD".into(), "NEW".into()],
        vec!["metal".into(), "crypto".into()],
        vec![true, true],
        &[
            series(&[0.001; 1500], true),
            series(&[0.002; 800], true)
                .into_iter()
                .map(|(d, p)| (d + 1200, p))
                .collect(),
        ],
    );
    let returns = panel.returns();
    let vol = ewma_volatility(&panel, &returns, 60.0, 60);
    let book = run_trend(
        &panel,
        &returns,
        &vol,
        0..panel.n_days(),
        &[false, true],
        &TrendConfig::default(),
    );
    // NEW needs a year of history before its first decision.
    assert!(panel.days[book.day[0]] >= 1200 + 365);
}
