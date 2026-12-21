//! Tests of the funding carry between two venues: loading, the gap,
//! features that only look back, and the bookkeeping of the backtest.

use ndarray::{Array2, array};
use nn::market::HOUR_MS;
use nn::market::carry::{
    CarryConfig, FundingPanel, Payments, carry_features, close_all,
    forward_mean, parse_payments, run_carry, trailing_mean,
};

fn hourly(rates: &[f64]) -> Payments {
    rates
        .iter()
        .enumerate()
        .map(|(t, &rate)| (t as i64 * HOUR_MS, rate, f64::NAN))
        .collect()
}

#[test]
fn payment_files_parse_with_and_without_premium() {
    let a = parse_payments("time_ms,rate,premium\n3600040,0.0001,-0.0002\n")
        .unwrap();
    assert_eq!(a.len(), 1);
    assert_eq!((a[0].0, a[0].1, a[0].2), (3_600_040, 0.0001, -0.0002));
    let b = parse_payments("time_ms,rate\n0,-1.2e-05\n3600000,0\n").unwrap();
    assert_eq!(b.len(), 2);
    assert!(b[0].2.is_nan());
    assert!(parse_payments("time_ms,rate\nx,1\n").is_err());
}

#[test]
fn venues_meet_on_the_hour_and_the_gap_is_a_minus_b() {
    // Venue a stamps payments a few milliseconds late and starts an hour
    // earlier; venue b lists the second coin only from hour 2 on.
    let a = vec![
        vec![
            (40, 3e-5, 1e-4),
            (HOUR_MS + 55, 2e-5, 2e-4),
            (2 * HOUR_MS + 10, 1e-5, 3e-4),
        ],
        hourly(&[5e-5, 5e-5, 5e-5]),
    ];
    let b = vec![
        vec![(HOUR_MS, 1e-5, f64::NAN), (2 * HOUR_MS, 4e-5, f64::NAN)],
        vec![(2 * HOUR_MS, -5e-5, f64::NAN)],
    ];
    let panel = FundingPanel::from_payments(
        vec!["X".into(), "Y".into()],
        ["a".into(), "b".into()],
        &a,
        &b,
    );
    assert_eq!(panel.n_bars(), 3);
    assert_eq!(panel.start_ms, 0);
    assert_eq!(panel.premium[[1, 0]], 2e-4);
    let gap = panel.gap();
    assert!(gap[[0, 0]].is_nan(), "b has no payment at hour 0");
    assert!((gap[[1, 0]] - 1e-5).abs() < 1e-15);
    assert!((gap[[2, 0]] + 3e-5).abs() < 1e-15);
    assert!(gap[[1, 1]].is_nan());
    assert!((gap[[2, 1]] - 1e-4).abs() < 1e-15);
}

#[test]
fn delisted_hours_with_zero_rate_and_premium_are_not_listed() {
    // Coin delisted on venue a after hour 1: rate and premium stay 0.
    // A rate of exactly 0 without a premium (venue b rounds) still counts.
    let a = vec![vec![
        (0, 2e-5, 1e-4),
        (HOUR_MS, 1e-5, 0.0),
        (2 * HOUR_MS, 0.0, 0.0),
        (3 * HOUR_MS, 0.0, 0.0),
    ]];
    let b = vec![hourly(&[0.0, 0.0, 9e-4, 9e-4])];
    let panel = FundingPanel::from_payments(
        vec!["X".into()],
        ["a".into(), "b".into()],
        &a,
        &b,
    );
    let gap = panel.gap();
    assert!((gap[[0, 0]] - 2e-5).abs() < 1e-15);
    assert!((gap[[1, 0]] - 1e-5).abs() < 1e-15);
    assert!(gap[[2, 0]].is_nan() && gap[[3, 0]].is_nan());
}

#[test]
fn trailing_means_look_back_and_forward_means_look_ahead() {
    let table = array![[1.0], [2.0], [f64::NAN], [4.0], [5.0], [6.0]];
    let back = trailing_mean(&table, 2);
    assert_eq!(back[[0, 0]], 1.0);
    assert_eq!(back[[1, 0]], 1.5);
    assert_eq!(back[[2, 0]], 2.0, "a gap counts as missing, not as 0");
    assert_eq!(back[[5, 0]], 5.5);
    // Changing the future does not change the past averages.
    let mut changed = table.clone();
    changed[[5, 0]] = 100.0;
    let again = trailing_mean(&changed, 2);
    for t in 0..5 {
        assert_eq!(again[[t, 0]].to_bits(), back[[t, 0]].to_bits());
    }
    let ahead = forward_mean(&table, 2);
    assert!(ahead[[0, 0]].is_nan(), "bar 2 is missing");
    assert!(ahead[[1, 0]].is_nan());
    assert_eq!(ahead[[3, 0]], 5.5);
    assert!(ahead[[4, 0]].is_nan(), "not enough bars left");
}

#[test]
fn features_only_use_the_past() {
    let n = 60;
    let rates: Vec<f64> = (0..n).map(|t| 1e-5 * (t as f64).sin()).collect();
    let make = |last: f64| {
        let mut a = hourly(&rates);
        a[n - 1].1 = last;
        FundingPanel::from_payments(
            vec!["X".into()],
            ["a".into(), "b".into()],
            &[a],
            &[hourly(&vec![0.0; n])],
        )
    };
    let (names, one) = carry_features(&make(1e-5));
    let (_, two) = carry_features(&make(9e-3));
    assert_eq!(names.len(), one.len());
    for (feature, (x, y)) in names.iter().zip(one.iter().zip(&two)) {
        for t in 0..n - 1 {
            let (p, q) = (x[[t, 0]], y[[t, 0]]);
            assert!(
                p.to_bits() == q.to_bits(),
                "{feature} at bar {t} saw the last bar"
            );
        }
    }
}

fn config(slots: usize, round_trip: f64) -> CarryConfig {
    CarryConfig {
        slots,
        hold: 24,
        round_trip,
        delay: 0,
    }
}

#[test]
fn carry_earns_the_gap_and_pays_for_opening_and_closing() {
    // One coin: venue a pays 1 bp an hour more than b for 6 hours, then
    // 1 bp less.
    let gap: Array2<f64> =
        Array2::from_shape_fn(
            (10, 1),
            |(t, _)| {
                if t < 6 { 1e-4 } else { -1e-4 }
            },
        );
    let mut positions = Vec::new();
    let mut book =
        run_carry(&gap, &gap, 0..9, &config(2, 2e-4), &mut positions);
    close_all(&mut book, &mut positions, &config(2, 2e-4));
    // Decided at bar 0, paid from bar 1: short on a for bars 1..=5
    // (earning 1 bp each on half the capital), turned at bar 6.
    assert_eq!(book.bar, (1..10).collect::<Vec<_>>());
    assert!((book.earned[0] - 0.5e-4).abs() < 1e-15);
    // Bar 6 is decided at bar 5, when the gap was still positive: the
    // position pays the reversed gap for one hour, then flips.
    assert!((book.earned[5] + 0.5e-4).abs() < 1e-15);
    assert!((book.earned[6] - 0.5e-4).abs() < 1e-15, "now long on a");
    assert_eq!(book.trades, 2);
    // Open, close and reopen at bar 6, close at the end: four halves of
    // a round trip, each on half the capital.
    let costs: f64 = book.costs.iter().sum();
    assert!((costs - 4.0 * 1e-4 * 0.5).abs() < 1e-15);
    assert_eq!(book.coin_short_a[0], 6, "bars 1 to 6");
    assert_eq!(book.open.iter().sum::<usize>(), 9);
}

#[test]
fn carry_skips_gaps_too_small_to_pay_for_the_trades() {
    // 0.1 bp an hour for 24 hours is 2.4 bp: less than a 13 bp round trip.
    let gap = Array2::from_elem((50, 1), 1e-5);
    let mut positions = Vec::new();
    let book = run_carry(&gap, &gap, 0..49, &config(1, 13e-4), &mut positions);
    assert_eq!(book.trades, 0);
    assert_eq!(book.net().iter().sum::<f64>(), 0.0);
    // At 1 bp an hour it pays, and the slot fills with the larger gap.
    let mut gap = Array2::from_elem((50, 2), 1e-4);
    gap.column_mut(1).fill(2e-4);
    let book = run_carry(&gap, &gap, 0..49, &config(1, 13e-4), &mut positions);
    assert_eq!(book.trades, 1);
    assert_eq!(positions, vec![0, 1]);
}

#[test]
fn a_coin_leaving_either_venue_is_closed() {
    let mut gap = Array2::from_elem((10, 1), 1e-4);
    gap[[5, 0]] = f64::NAN;
    let mut positions = Vec::new();
    let book = run_carry(&gap, &gap, 0..9, &config(1, 2e-4), &mut positions);
    // Open from bar 1; at bar 4 the coin has no rate for bar 5: closed,
    // nothing earned at bar 5, reopened at bar 5 for bar 6 on.
    assert_eq!(book.earned[4], 0.0);
    assert_eq!(book.trades, 2);
    assert_eq!(book.open[4], 0);
}
