//! Funding carry between Hyperliquid and Lighter: short a coin where
//! funding is high, long where it is low, and collect the gap.
//!
//! Get the data once (two to three hours, rate-limited APIs):
//!
//! ```sh
//! uv run scripts/download_dex_funding.py
//! ```
//!
//! Then:
//!
//! ```sh
//! cargo run --release --example carry
//! cargo run --release --example carry -- --slots 5 --cost-a-bps 2.5
//! cargo run --release --example carry -- --coins BTC,ETH,SOL --cost-b-bps 5
//! ```
//!
//! `--coins` keeps only the listed coins, `--exclude` drops some.
//!
//! Two ways to decide which coins to hold are tested walking forward
//! through time, each on data it has not seen: a rule (hold the coins
//! whose gap was largest over the last hours, the window and the
//! expected holding time picked on the 60 days before) and ridge
//! regression on the recent gaps, rates and premium. See
//! `nn::market::carry` for what the numbers include and what they leave
//! out.

mod common;

use std::path::PathBuf;

use common::Args;
use ndarray::Array2;
use nn::Float;
use nn::market::carry::{
    CarryBook, CarryConfig, FundingPanel, carry_features, close_all,
    forward_mean, run_carry, trailing_mean,
};
use nn::market::metrics::correlation;
use nn::market::{Ridge, Scaler, WalkForward};

/// Hours the rule averages the gap over; validation picks one.
const WINDOWS: [usize; 5] = [8, 24, 72, 168, 720];
/// Expected holding times in hours; validation picks one.
const HOLDS: [usize; 4] = [24, 72, 168, 336];
const LAMBDAS: [f64; 4] = [0.01, 0.1, 1.0, 10.0];
/// Hours ahead the ridge model predicts the average gap of.
const AHEAD: usize = 24;

fn main() {
    let mut args = Args::parse();
    let dir = args
        .corpus_arg()
        .unwrap_or_else(|| PathBuf::from("data/market/dex"));
    let venues: String = args.get("venues", "hyperliquid,lighter".to_owned());
    let slots: usize = args.get("slots", 10);
    let cost_a: f64 = args.get("cost-a-bps", 5.5);
    let cost_b: f64 = args.get("cost-b-bps", 1.0);
    let delay: usize = args.get("delay", 0);
    let only: String = args.get("coins", String::new());
    let exclude: String = args.get("exclude", String::new());
    let train_days: usize = args.get("train-days", 90);
    let validation_days: usize = args.get("validation-days", 60);
    let test_days: usize = args.get("test-days", 30);
    args.finish();

    let names: Vec<&str> = venues.split(',').map(str::trim).collect();
    let [a, b] = names[..] else {
        eprintln!("--venues needs two names, like hyperliquid,lighter");
        std::process::exit(1);
    };
    let panel = FundingPanel::load(&dir, [a, b]).unwrap_or_else(|error| {
        eprintln!(
            "cannot load funding from {}: {error}\nrun `uv run \
             scripts/download_dex_funding.py` first",
            dir.display()
        );
        std::process::exit(1);
    });
    let list = |text: &str| -> Vec<String> {
        text.split(',')
            .map(|c| c.trim().to_uppercase())
            .filter(|c| !c.is_empty())
            .collect()
    };
    let (only, exclude) = (list(&only), list(&exclude));
    let panel = panel.only(|coin| {
        let coin = coin.to_uppercase();
        (only.is_empty() || only.contains(&coin)) && !exclude.contains(&coin)
    });
    if panel.n_coins() == 0 {
        eprintln!("no coin left after --coins / --exclude");
        std::process::exit(1);
    }
    let round_trip = 2.0 * (cost_a + cost_b) * 1e-4;
    let gap = panel.gap();
    let both = |t: usize| {
        (0..panel.n_coins())
            .filter(|&c| gap[[t, c]].is_finite())
            .count()
    };
    let first = (0..panel.n_bars()).find(|&t| both(t) > 0).unwrap_or(0);
    println!(
        "{} coins with funding on {a} and {b}, {} .. {} ({} days on both)",
        panel.n_coins(),
        panel.date(0),
        panel.date(panel.n_bars() - 1),
        (panel.n_bars() - first) / 24,
    );
    println!(
        "a position is short on {a} and long on {b} if {a} pays more, the \
         other way round if less;\nround trip (open and close, four trades) \
         {:.1} bp of one leg: {cost_a} bp per trade on {a}, {cost_b} on {b}",
        round_trip * 1e4,
    );

    print_overview(&panel, &gap, first);

    // ------------------------------------------------- walk forward
    let folds = WalkForward {
        min_train: train_days * 24,
        max_train: None,
        validation: validation_days * 24,
        test: test_days * 24,
        gap: AHEAD + delay,
    }
    .folds(first..panel.n_bars());
    if folds.is_empty() {
        eprintln!(
            "not enough history for one fold: need more than {} days on \
             both venues",
            train_days + validation_days
        );
        std::process::exit(1);
    }
    let rule_signals: Vec<Array2<f64>> =
        WINDOWS.iter().map(|&w| trailing_mean(&gap, w)).collect();
    let (feature_names, features) = carry_features(&panel);
    let target = forward_mean(&gap, AHEAD) * 1e4;
    let config = |hold: usize| CarryConfig {
        slots,
        hold,
        round_trip,
        delay,
    };
    // Net profit of a signal on the bars `bars`, starting with no
    // position.
    let trial = |signal: &Array2<f64>, bars: std::ops::Range<usize>, hold| {
        let mut positions = Vec::new();
        let mut book =
            run_carry(&gap, signal, bars, &config(hold), &mut positions);
        close_all(&mut book, &mut positions, &config(hold));
        book.net().iter().sum::<f64>()
    };

    let mut rule = CarryBook::default();
    let mut ridge_book = CarryBook::default();
    let (mut rule_positions, mut ridge_positions) = (Vec::new(), Vec::new());
    let mut last_weights = Vec::new();
    println!(
        "\n{} folds: settings picked on {validation_days} days, then traded \
         for the next {test_days}",
        folds.len()
    );
    println!(
        "{:<24} {:>12} {:>8} {:>8}  {:>8} {:>8} {:>8}",
        "test block",
        "rule w/hold",
        "rule %",
        "slots",
        "lambda",
        "hold",
        "ridge %",
    );
    for fold in &folds {
        // The rule: window and holding time that earned most on the
        // validation block.
        let (mut best, mut pick) = (f64::NEG_INFINITY, (0, HOLDS[0]));
        for (i, signal) in rule_signals.iter().enumerate() {
            for hold in HOLDS {
                let net = trial(signal, fold.validation.clone(), hold);
                if net > best {
                    (best, pick) = (net, (i, hold));
                }
            }
        }
        let test = run_carry(
            &gap,
            &rule_signals[pick.0],
            fold.test.clone(),
            &config(pick.1),
            &mut rule_positions,
        );
        let rule_net = 100.0 * test.net().iter().sum::<f64>();
        let used = test.summary(slots).used;
        rule.extend(test);

        // Ridge: fitted on the training block, penalty by correlation on
        // validation, holding time by profit on validation.
        let rows = |bars: std::ops::Range<usize>, with_target: bool| {
            let mut picked = Vec::new();
            for t in bars {
                for coin in 0..panel.n_coins() {
                    let known =
                        features.iter().all(|f| f[[t, coin]].is_finite());
                    if known && (!with_target || target[[t, coin]].is_finite())
                    {
                        picked.push((t, coin));
                    }
                }
            }
            picked
        };
        let matrix = |picked: &[(usize, usize)]| {
            Array2::from_shape_fn((picked.len(), features.len()), |(i, j)| {
                features[j][[picked[i].0, picked[i].1]] as Float
            })
        };
        let train_rows = rows(fold.train.clone(), true);
        let validation_rows = rows(fold.validation.clone(), true);
        let mut ridge_signal =
            Array2::from_elem((panel.n_bars(), panel.n_coins()), f64::NAN);
        let (mut lambda, mut hold) = (f64::NAN, HOLDS[0]);
        let mut ridge_net = 0.0;
        if train_rows.len() > 100 && !validation_rows.is_empty() {
            let x = matrix(&train_rows);
            let y = Array2::from_shape_fn((train_rows.len(), 1), |(i, _)| {
                target[[train_rows[i].0, train_rows[i].1]] as Float
            });
            let scaler = Scaler::fit(&x);
            let x = scaler.transform(&x);
            let x_validation = scaler.transform(&matrix(&validation_rows));
            let y_validation: Vec<f64> = validation_rows
                .iter()
                .map(|&(t, c)| target[[t, c]])
                .collect();
            let (model, chosen, _) = LAMBDAS
                .iter()
                .map(|&lambda| {
                    let model = Ridge::fit(&x, &y, lambda);
                    let score = correlation(
                        &model.predict(&x_validation).to_vec(),
                        &y_validation,
                    );
                    (model, lambda, if score.is_nan() { -1.0 } else { score })
                })
                .max_by(|p, q| p.2.total_cmp(&q.2))
                .expect("lambdas");
            lambda = chosen;
            // Predictions for validation and test, in fractions per hour.
            let all = rows(fold.validation.start..fold.test.end, false);
            let predicted = model.predict(&scaler.transform(&matrix(&all)));
            for (&(t, coin), value) in all.iter().zip(predicted) {
                ridge_signal[[t, coin]] = value * 1e-4;
            }
            let (mut best, mut picked) = (f64::NEG_INFINITY, HOLDS[0]);
            for candidate in HOLDS {
                let net =
                    trial(&ridge_signal, fold.validation.clone(), candidate);
                if net > best {
                    (best, picked) = (net, candidate);
                }
            }
            hold = picked;
            last_weights =
                feature_names.iter().cloned().zip(model.weights).collect();
        }
        let test = run_carry(
            &gap,
            &ridge_signal,
            fold.test.clone(),
            &config(hold),
            &mut ridge_positions,
        );
        ridge_net += 100.0 * test.net().iter().sum::<f64>();
        ridge_book.extend(test);

        println!(
            "{:<24} {:>12} {:>+7.2}% {:>7.0}%  {:>8} {:>8} {:>+7.2}%",
            format!(
                "{}..{}",
                &panel.date(fold.test.start)[..10],
                &panel.date(fold.test.end - 1)[..10]
            ),
            format!("{}/{}", WINDOWS[pick.0], pick.1),
            rule_net,
            100.0 * used,
            lambda,
            hold,
            ridge_net,
        );
    }
    close_all(&mut rule, &mut rule_positions, &config(HOLDS[0]));
    close_all(&mut ridge_book, &mut ridge_positions, &config(HOLDS[0]));

    // ------------------------------------------------------ results
    let tested = folds[0].test.start..folds[folds.len() - 1].test.end;
    println!(
        "\nOut of sample, {} .. {}, in % a year of the capital (each of up \
         to {slots} coins\nholds 1/{slots} of it on either venue)",
        panel.date(tested.start),
        panel.date(tested.end - 1),
    );
    println!(
        "{:<8} {:>9} {:>9} {:>9} {:>7} {:>8} {:>11} {:>7}",
        "model",
        "net/year",
        "earned",
        "costs",
        "Sharpe",
        "max DD",
        "slots used",
        "opened",
    );
    for (name, book) in [("rule", &rule), ("ridge", &ridge_book)] {
        let s = book.summary(slots);
        println!(
            "{:<8} {:>8.1}% {:>8.1}% {:>8.1}% {:>7.2} {:>7.1}% {:>10.0}% {:>7}",
            name,
            100.0 * s.net_annual,
            100.0 * s.earned_annual,
            100.0 * s.costs_annual,
            s.sharpe,
            100.0 * s.max_drawdown,
            100.0 * s.used,
            book.trades,
        );
    }

    println!(
        "\nThe same trades at other costs, net % a year (settings still \
         picked at {cost_a} + {cost_b} bp)"
    );
    let alternatives = [
        (format!("{a} taker"), 5.5, 1.0),
        (format!("{a} maker"), 2.5, 1.0),
        ("no costs".to_owned(), 0.0, 0.0),
    ];
    print!("{:<8}", "model");
    for (label, x, y) in &alternatives {
        print!(" {:>22}", format!("{label} ({x}+{y} bp)"));
    }
    println!();
    for (name, book) in [("rule", &rule), ("ridge", &ridge_book)] {
        let s = book.summary(slots);
        print!("{name:<8}");
        for (_, x, y) in &alternatives {
            let factor = (x + y) / (cost_a + cost_b);
            print!(
                " {:>21.1}%",
                100.0 * (s.earned_annual - s.costs_annual * factor)
            );
        }
        println!();
    }

    print_by_month(&panel, &rule, &ridge_book);
    for (name, book) in [("rule", &rule), ("ridge", &ridge_book)] {
        print_by_coin(&panel, name, book, a);
    }
    if !last_weights.is_empty() {
        last_weights.sort_by(|p, q| q.1.abs().total_cmp(&p.1.abs()));
        println!(
            "\nRidge weights of the last fold (features scaled to spread 1):"
        );
        for (name, weight) in &last_weights {
            println!("  {name:<22} {weight:>+8.4} bp/h");
        }
    }
    println!(
        "\nNot counted: the basis (the two prices are not exactly equal and \
         the difference moves),\nmargin on two venues and the risk of one \
         leg being liquidated in a violent move,\nand that a coin with a \
         large gap is often thin on one venue, so a real position\nmay \
         move the price more than the cost assumed here."
    );
}

/// How large and how lasting the gaps are, before any trading.
fn print_overview(panel: &FundingPanel, gap: &Array2<f64>, first: usize) {
    println!(
        "\nHow well the average gap of the last hours predicts that of the \
         next hours\n(correlation over all coins; 1 = it lasts, 0 = noise):"
    );
    for window in [1, 8, 24, 168] {
        println!("  {window:>4} h  {:>6.2}", panel.persistence(window));
    }
    let per_year = 365.25 * 24.0 * 100.0;
    let mut coins: Vec<(usize, f64, f64, usize)> = (0..panel.n_coins())
        .filter_map(|coin| {
            let values: Vec<f64> = gap
                .column(coin)
                .iter()
                .skip(first)
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            if values.is_empty() {
                return None;
            }
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let same = values
                .iter()
                .filter(|v| v.signum() == mean.signum())
                .count();
            Some((coin, mean, same as f64 / values.len() as f64, values.len()))
        })
        .collect();
    coins.sort_by(|p, q| q.1.abs().total_cmp(&p.1.abs()));
    println!(
        "\nThe coins with the largest average gap ({} minus {}), in % a \
         year:",
        panel.venues[0], panel.venues[1]
    );
    println!(
        "{:<12} {:>9} {:>12} {:>7}",
        "coin", "gap/year", "same sign", "days"
    );
    for &(coin, mean, same, hours) in coins.iter().take(15) {
        println!(
            "{:<12} {:>+8.1}% {:>11.0}% {:>7}",
            panel.coins[coin],
            mean * per_year,
            100.0 * same,
            hours / 24
        );
    }
    let all: Vec<f64> = coins.iter().map(|c| c.1.abs()).collect();
    let median = {
        let mut sorted = all.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN)
    };
    println!(
        "median coin: {:.1}% a year either way. 'same sign': share of hours \
         the gap pointed the\nway of its average.",
        median * per_year
    );
}

/// Net profit of every calendar month, in % of the capital (not per
/// year).
fn print_by_month(panel: &FundingPanel, rule: &CarryBook, ridge: &CarryBook) {
    println!("\nBy month, net % of the capital");
    println!(
        "{:<8} {:>8} {:>8} {:>10}",
        "month", "rule", "ridge", "rule slots"
    );
    let month = |bar: usize| panel.date(bar)[..7].to_owned();
    let mut months: Vec<String> =
        rule.bar.iter().map(|&bar| month(bar)).collect();
    months.dedup();
    for m in months {
        let r = rule.period(|bar| month(bar) == m);
        let g = ridge.period(|bar| month(bar) == m);
        let open =
            r.open.iter().sum::<usize>() as f64 / r.open.len().max(1) as f64;
        println!(
            "{:<8} {:>+7.2}% {:>+7.2}% {:>10.1}",
            m,
            100.0 * r.net().iter().sum::<f64>(),
            100.0 * g.net().iter().sum::<f64>(),
            open,
        );
    }
}

/// The coins that earned and lost the most, before costs.
fn print_by_coin(panel: &FundingPanel, name: &str, book: &CarryBook, a: &str) {
    let total: f64 = book.coin_earned.iter().sum();
    let mut coins: Vec<usize> = (0..book.coin_earned.len())
        .filter(|&c| book.coin_hours[c] > 0)
        .collect();
    coins.sort_by(|&p, &q| book.coin_earned[q].total_cmp(&book.coin_earned[p]));
    println!(
        "\nBy coin ({name}): gap earned before costs, in % of the capital \
         over the whole test"
    );
    let line = |coin: usize| {
        println!(
            "  {:<12} {:>+7.2}%  {:>6} h held, {:>3.0}% of them short on {a}",
            panel.coins[coin],
            100.0 * book.coin_earned[coin],
            book.coin_hours[coin],
            100.0 * book.coin_short_a[coin] as f64
                / book.coin_hours[coin] as f64,
        );
    };
    let top = coins.len().min(8);
    coins[..top].iter().for_each(|&c| line(c));
    if coins.len() > 16 {
        println!("  ...");
    }
    coins[coins.len().saturating_sub(8).max(top)..]
        .iter()
        .for_each(|&c| line(c));
    let best: f64 = coins[..top].iter().map(|&c| book.coin_earned[c]).sum();
    println!(
        "  {} coins held; the {top} best earned {:.0}% of the total",
        coins.len(),
        100.0 * best / total
    );
}
