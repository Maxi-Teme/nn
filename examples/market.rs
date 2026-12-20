//! Can a model rank coins by their next hour? A walk-forward experiment.
//!
//! Trains a ridge regression and a small network to predict which
//! perpetual futures do better than the others over the next bars, and
//! trades the predictions as a market-neutral portfolio with costs and
//! funding. Two fixed rules ("fade the last hour", "follow the last day")
//! run alongside as the bar to clear. See `nn::market` for the method and
//! for what to expect.
//!
//! Get the data once (hourly candles and funding, free, no account):
//!
//! ```sh
//! uv run scripts/download_market_data.py
//! ```
//!
//! Then:
//!
//! ```sh
//! cargo run --release --example market
//! cargo run --release --example market -- --horizon 4 --cost-bps 0.5
//! cargo run --release --example market -- --delay 1      # trade one bar late
//! cargo run --release --example market -- --holdout-days 120
//! cargo run --release --example market -- data/market/binance-1h-all --universe 30
//! ```
//!
//! The last line needs `download_market_data.py --symbols all` and trades
//! the 30 most traded coins as of each day, dead coins included.
//!
//! `--holdout-days` leaves the most recent days out of everything. Use it
//! while you try ideas, and run without it once at the very end.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::Args;
use ndarray::{Array2, s};
use nn::Float;
use nn::market::backtest::{self, Backtest, BacktestConfig};
use nn::market::metrics::{correlation, wide};
use nn::market::{
    FeatureConfig, HOUR_MS, Panel, RET_1, RET_SHORT, Regressor, Ridge, Scaler,
    TrainConfig, UniverseConfig, WalkForward, build_dataset_for, candle_files,
    load_universe, train,
};

/// Ridge penalties tried per fold; the validation block picks one.
const RIDGE_LAMBDAS: [f64; 5] = [0.0, 0.01, 0.1, 1.0, 10.0];

/// Trading speeds tried per fold: the share of the way the portfolio
/// moves toward its new target every bar. The validation block picks the
/// one with the most profit after costs.
const SPEEDS: [f64; 5] = [1.0, 0.5, 0.25, 0.1, 0.05];

fn main() {
    let mut args = Args::parse();
    let dir = args
        .corpus_arg()
        .unwrap_or_else(|| PathBuf::from("data/market/binance-1h"));
    let step_hours: i64 = args.get("step-hours", 1);
    let symbols = args.get_opt("symbols");
    let universe: usize = args.get("universe", 0);
    let universe_days: usize = args.get("universe-days", 30);
    let horizon: usize = args.get("horizon", 1);
    let delay: usize = args.get("delay", 0);
    let cost_bps: f64 = args.get("cost-bps", 1.0);
    let train_days: usize = args.get("train-days", 365);
    let rolling_days: usize = args.get("rolling-days", 0);
    let validation_days: usize = args.get("validation-days", 60);
    let test_days: usize = args.get("test-days", 60);
    let holdout_days: usize = args.get("holdout-days", 0);
    let days: usize = args.get("days", 0);
    let hidden: String = args.get("hidden", "32,16".to_owned());
    let ensemble: usize = args.get("ensemble", 3);
    let defaults = TrainConfig::default();
    let config = TrainConfig {
        epochs: args.get("epochs", defaults.epochs),
        batch_size: args.get("batch-size", defaults.batch_size),
        learning_rate: args.get("learning-rate", defaults.learning_rate),
        weight_decay: args.get("weight-decay", defaults.weight_decay),
        huber_delta: args.get("huber-delta", defaults.huber_delta),
        patience: args.get("patience", defaults.patience),
    };
    args.finish();
    let hidden: Vec<usize> = hidden
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| part.trim().parse().expect("--hidden like 32,16"))
        .collect();

    // ------------------------------------------------------------ data
    let step_ms = step_hours * HOUR_MS;
    let only: Option<Vec<String>> = symbols.map(|list| {
        list.split(',')
            .map(|name| name.trim().to_uppercase())
            .collect()
    });
    let fail = |error: std::io::Error| -> ! {
        eprintln!(
            "cannot load candles from {}: {error}\n\
             run `uv run scripts/download_market_data.py` first",
            dir.display()
        );
        std::process::exit(1);
    };
    let per_day = (24 / step_hours) as usize;
    // With `--universe N` the coins to trade are picked anew every day:
    // the N most traded over the days before. Only coins that were ever
    // picked are loaded.
    let (panel, member) = if universe > 0 {
        let config = UniverseConfig {
            top: universe,
            window: universe_days * per_day,
            refresh: per_day,
        };
        let files = candle_files(&dir).map_or(0, |names| names.len());
        let (panel, member) = load_universe(&dir, step_ms, &config)
            .unwrap_or_else(|error| fail(error));
        println!(
            "universe: the {universe} most traded coins of the last \
             {universe_days} days, picked daily; {} of {files} coins were \
             ever picked",
            panel.n_coins(),
        );
        (panel, Some(member))
    } else {
        let panel = Panel::load_dir(&dir, step_ms, only.as_deref())
            .unwrap_or_else(|error| fail(error));
        (panel, None)
    };
    println!(
        "{} coins, {} bars of {step_hours} h, {} .. {}",
        panel.n_coins(),
        panel.n_bars(),
        panel.date(0),
        panel.date(panel.n_bars() - 1),
    );

    let features = FeatureConfig {
        horizon,
        delay,
        ..FeatureConfig::default()
    };
    let dataset = build_dataset_for(&panel, &features, member.as_ref());
    if dataset.is_empty() {
        eprintln!("no samples: too little history or too few coins");
        std::process::exit(1);
    }
    let mut bars = dataset.bar_range();
    bars.end = bars.end.saturating_sub(holdout_days * per_day);
    if days > 0 {
        bars.start = bars.start.max(bars.end.saturating_sub(days * per_day));
    }
    println!(
        "{} samples with {} features; horizon {horizon} bar(s), delay \
         {delay}; using {} .. {}{}",
        dataset.len(),
        dataset.n_features(),
        panel.date(bars.start),
        panel.date(bars.end - 1),
        if holdout_days > 0 {
            format!(" ({holdout_days} most recent days held out)")
        } else {
            String::new()
        },
    );

    let folds = WalkForward {
        min_train: train_days * per_day,
        max_train: (rolling_days > 0).then_some(rolling_days * per_day),
        validation: validation_days * per_day,
        test: test_days * per_day,
        gap: horizon + delay,
    }
    .folds(bars);
    if folds.is_empty() {
        eprintln!(
            "not enough history for one fold: need more than \
             {train_days} + {validation_days} days"
        );
        std::process::exit(1);
    }

    // ------------------------------------------------- walk forward
    let models = ["fade last bar", "follow last day", "ridge", "network"];
    let shape = (panel.n_bars(), panel.n_coins());
    let mut predictions: Vec<Array2<f64>> = models
        .iter()
        .map(|_| Array2::from_elem(shape, f64::NAN))
        .collect();
    // Predictions on the validation block of the fold at hand.
    let mut validation: Vec<Array2<f64>> = predictions.clone();
    // Every model traded at the speed its validation block picked, fold
    // after fold.
    let mut tuned: Vec<Backtest> = vec![Backtest::default(); models.len()];
    let mut last_ridge = None;
    let trade = BacktestConfig {
        horizon,
        delay,
        smoothing: 1.0,
    };

    println!(
        "\n{} folds: train from {} day(s), validate {validation_days}, \
         test {test_days}",
        folds.len(),
        train_days,
    );
    println!(
        "{:>4}  {:<24} {:>8} {:>9}  {:>7} {:>9}  {:>9} {:>9}  {:>10} \
         {:>8} {:>8}",
        "fold",
        "test block",
        "lambda",
        "ridge val",
        "epochs",
        "net val",
        "ridge IC",
        "net IC",
        "speed r/n",
        "ridge %",
        "net %",
    );
    println!(
        "      (the last two columns are the profit of the test block \
         after costs, in % of\n      the money in positions, at the \
         speed picked on validation)"
    );
    for (number, fold) in folds.iter().enumerate() {
        let started = Instant::now();
        let rows = |bars| dataset.rows(bars);
        let (train_rows, validation_rows, test_rows) =
            (rows(&fold.train), rows(&fold.validation), rows(&fold.test));
        let part = |rows: &std::ops::Range<usize>| {
            (
                dataset.x.slice(s![rows.clone(), ..]).to_owned(),
                dataset.y.slice(s![rows.clone(), ..]).to_owned(),
            )
        };
        let (x_train, y_train) = part(&train_rows);
        let (x_validation, y_validation) = part(&validation_rows);
        let (x_test, _) = part(&test_rows);

        // Scale with numbers from the training rows only.
        let scaler = Scaler::fit(&x_train);
        let x_train = scaler.transform(&x_train);
        let x_validation_scaled = scaler.transform(&x_validation);
        let x_test_scaled = scaler.transform(&x_test);
        let validation_targets = to_f64(&y_validation);

        // Ridge: the validation block picks the penalty.
        let (ridge, lambda, ridge_validation) = RIDGE_LAMBDAS
            .iter()
            .map(|&lambda| {
                let ridge = Ridge::fit(&x_train, &y_train, lambda);
                let predicted = ridge.predict(&x_validation_scaled).to_vec();
                let score = correlation(&predicted, &validation_targets);
                (ridge, lambda, if score.is_nan() { -1.0 } else { score })
            })
            .max_by(|a, b| a.2.total_cmp(&b.2))
            .expect("at least one lambda");

        // Network: several random starts, predictions averaged. The
        // average is steadier than any single start.
        let mut network_test = vec![0.0; x_test.nrows()];
        let mut network_validation = vec![0.0; x_validation.nrows()];
        let mut epochs = Vec::new();
        for _ in 0..ensemble.max(1) {
            let mut model = Regressor::new(dataset.n_features(), &hidden);
            let history = train(
                &mut model,
                &x_train,
                &y_train,
                &x_validation_scaled,
                &y_validation,
                &config,
            );
            let best = history
                .iter()
                .max_by(|a, b| {
                    a.validation_correlation
                        .total_cmp(&b.validation_correlation)
                })
                .filter(|epoch| epoch.validation_correlation > 0.0)
                .map_or(0, |epoch| epoch.number);
            epochs.push(best.to_string());
            add(&mut network_test, &model.predict(&x_test_scaled).to_vec());
            add(
                &mut network_validation,
                &model.predict(&x_validation_scaled).to_vec(),
            );
        }
        let network_score =
            correlation(&network_validation, &validation_targets);

        let ridge_test = ridge.predict(&x_test_scaled).to_vec();
        for (i, row) in test_rows.clone().enumerate() {
            let at = [dataset.bar[row], dataset.coin[row]];
            predictions[0][at] = -wide(x_test[[i, RET_1]]);
            predictions[1][at] = wide(x_test[[i, RET_SHORT]]);
            predictions[2][at] = ridge_test[i];
            predictions[3][at] = network_test[i];
        }
        // The same for the validation block, to pick each model's
        // trading speed where the test block cannot influence it.
        let ridge_validation_predictions =
            ridge.predict(&x_validation_scaled).to_vec();
        for (i, row) in validation_rows.clone().enumerate() {
            let at = [dataset.bar[row], dataset.coin[row]];
            validation[0][at] = -wide(x_validation[[i, RET_1]]);
            validation[1][at] = wide(x_validation[[i, RET_SHORT]]);
            validation[2][at] = ridge_validation_predictions[i];
            validation[3][at] = network_validation[i];
        }
        let mut speeds = Vec::new();
        let mut profits = Vec::new();
        for model in 0..models.len() {
            let at_speed = |table: &Array2<f64>, bars, smoothing| {
                let config = BacktestConfig {
                    smoothing,
                    ..trade.clone()
                };
                backtest::run(&panel, &dataset.sigma, table, bars, &config)
            };
            let speed = SPEEDS
                .iter()
                .map(|&speed| {
                    let profit: f64 = at_speed(
                        &validation[model],
                        fold.validation.clone(),
                        speed,
                    )
                    .net(cost_bps)
                    .iter()
                    .sum();
                    (speed, profit)
                })
                // The first of equals wins, so a model without a signal
                // stays at full speed (and trades nothing anyway).
                .fold((SPEEDS[0], f64::NEG_INFINITY), |best, tried| {
                    if tried.1 > best.1 { tried } else { best }
                })
                .0;
            let traded =
                at_speed(&predictions[model], fold.test.clone(), speed);
            profits.push(100.0 * traded.net(cost_bps).iter().sum::<f64>());
            tuned[model].extend(traded);
            speeds.push(speed);
        }
        for table in &mut validation {
            table
                .slice_mut(s![fold.validation.clone(), ..])
                .fill(f64::NAN);
        }

        let fold_ic = |model: usize| {
            backtest::run(
                &panel,
                &dataset.sigma,
                &predictions[model],
                fold.test.clone(),
                &trade,
            )
            .summary(cost_bps, panel.bars_per_year())
            .ic
        };
        println!(
            "{:>4}  {:<24} {:>8} {:>9.4}  {:>7} {:>9}  {:>9} {:>9}  \
             {:>10} {:>+8.1} {:>+8.1}  ({:.0} s)",
            number + 1,
            format!(
                "{}..{}",
                &panel.date(fold.test.start)[..10],
                &panel.date(fold.test.end - 1)[..10]
            ),
            lambda,
            ridge_validation,
            epochs.join("/"),
            or_dash(network_score),
            or_dash(fold_ic(2)),
            or_dash(fold_ic(3)),
            format!("{}/{}", speeds[2], speeds[3]),
            profits[2],
            profits[3],
            started.elapsed().as_secs_f64(),
        );
        last_ridge = Some(ridge);
    }

    // ------------------------------------------------------ results
    let tested = folds[0].test.start..folds[folds.len() - 1].test.end;
    println!(
        "\nOut of sample, {} .. {}, trading cost {cost_bps} bp per unit \
         traded",
        panel.date(tested.start),
        panel.date(tested.end - 1),
    );
    print_header();
    let run = |model: usize, smoothing: f64| {
        let config = BacktestConfig {
            smoothing,
            ..trade.clone()
        };
        backtest::run(
            &panel,
            &dataset.sigma,
            &predictions[model],
            tested.clone(),
            &config,
        )
    };
    for (model, name) in models.iter().enumerate() {
        print_row(name, &run(model, 1.0), cost_bps, &panel);
    }

    println!(
        "\nThe same, but every fold trades at the speed that earned most \
         after costs on its\nvalidation block (the share of the way to \
         the new portfolio moved per bar). These\nare the rows to judge \
         by."
    );
    print_header();
    for (name, result) in models.iter().zip(&tuned) {
        print_row(&format!("{name}, tuned"), result, cost_bps, &panel);
    }

    // Where does it come from? By year, and by how heavily a coin trades.
    for model in [2, 3] {
        let name = format!("{}, tuned", models[model]);
        if tuned[model].turnover.iter().sum::<f64>() > 0.0 {
            print_by_year(&name, &tuned[model], cost_bps, &panel);
            print_by_liquidity(&name, &tuned[model], &panel, tested.clone());
        }
    }

    if let Some(ridge) = last_ridge {
        let mut weights: Vec<(&String, f64)> =
            dataset.feature_names.iter().zip(ridge.weights).collect();
        weights.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        println!("\nLargest ridge weights of the last fold:");
        for (name, weight) in weights.iter().take(8) {
            println!("  {name:<18} {weight:>+8.4}");
        }
    }

    println!(
        "\nReading the table\n\
         - IC: rank correlation of prediction and outcome, averaged over \
         bars. 0.02 is\n  good. t(IC) above 2 is unlikely to be luck, if \
         this was your only try.\n\
         - gross bp: profit per bar before trading costs, in hundredths \
         of a percent of\n  the money in positions. IC and profit can \
         disagree: IC counts every bar the\n  same, profit is dominated \
         by the bars with big moves.\n\
         - By liquidity: profit and turnover are each group's share of \
         the total.\n\
         - break-even: profit before costs per unit traded. It must \
         exceed what a trade\n  really costs you: about half the spread \
         on a zero-fee venue, 4.5 bp as a\n  taker on Hyperliquid."
    );
}

/// A correlation to four digits, or a dash if there is none: a model that
/// found nothing predicts 0 everywhere and takes no position.
fn or_dash(value: f64) -> String {
    if value.is_nan() {
        "-".to_owned()
    } else {
        format!("{value:.4}")
    }
}

fn to_f64(column: &Array2<Float>) -> Vec<f64> {
    column.iter().map(|&v| wide(v)).collect()
}

/// `sum += part / n` is done by the caller keeping `n` fixed; ranking and
/// correlation do not care about the scale, so a plain sum is enough.
fn add(sum: &mut [f64], part: &[f64]) {
    for (s, p) in sum.iter_mut().zip(part) {
        *s += p;
    }
}

/// One row per calendar year: an edge that shrinks every year is being
/// competed away.
fn print_by_year(name: &str, result: &Backtest, cost_bps: f64, panel: &Panel) {
    println!("\nBy year ({name})");
    println!(
        "{:<6} {:>7} {:>6} {:>9} {:>9} {:>10} {:>8} {:>7}",
        "year",
        "IC",
        "t(IC)",
        "gross bp",
        "turnover",
        "break-even",
        "net/year",
        "Sharpe",
    );
    let year_of = |bar: usize| panel.date(bar)[..4].to_owned();
    let mut years: Vec<String> =
        result.bar.iter().map(|&bar| year_of(bar)).collect();
    years.dedup();
    for year in years {
        let s = result
            .period(|bar| year_of(bar) == year)
            .summary(cost_bps, panel.bars_per_year());
        println!(
            "{:<6} {:>7.4} {:>6.1} {:>9.3} {:>9.2} {:>7.2} bp {:>7.1}% {:>7.2}",
            year,
            s.ic,
            s.ic_t,
            s.gross_bp,
            s.turnover,
            s.breakeven_bps,
            s.net_annual * 100.0,
            s.net_sharpe,
        );
    }
}

/// The coins in three groups by traded volume. Heavily traded coins have
/// the narrowest spreads, so profit that sits there is the profit that
/// can actually be collected.
fn print_by_liquidity(
    name: &str,
    result: &Backtest,
    panel: &Panel,
    bars: std::ops::Range<usize>,
) {
    // Mean traded value per bar of every coin over the tested bars.
    let mut coins: Vec<(usize, f64)> = (0..panel.n_coins())
        .map(|coin| {
            let traded: Vec<f64> = panel
                .quote_volume
                .slice(s![bars.clone(), coin])
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            let mean = traded.iter().sum::<f64>() / traded.len().max(1) as f64;
            (coin, mean)
        })
        .collect();
    coins.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = result.coin_profit.iter().sum();

    println!(
        "\nBy liquidity ({name}): coins sorted by traded value per bar, in \
         thirds"
    );
    println!(
        "{:<13} {:>12} {:>9} {:>9} {:>10}  coins",
        "group", "traded/bar", "profit", "turnover", "break-even",
    );
    let third = coins.len().div_ceil(3).max(1);
    let labels = ["most traded", "middle", "least traded"];
    for (group, label) in coins.chunks(third).zip(labels) {
        let sum = |values: &[f64]| -> f64 {
            group.iter().map(|&(coin, _)| values[coin]).sum()
        };
        let (profit, traded) =
            (sum(&result.coin_profit), sum(&result.coin_turnover));
        let volume =
            group.iter().map(|&(_, v)| v).sum::<f64>() / group.len() as f64;
        const SHOWN: usize = 12;
        let mut names: Vec<String> = group
            .iter()
            .take(SHOWN)
            .map(|&(coin, _)| {
                panel.symbols[coin].trim_end_matches("USDT").to_owned()
            })
            .collect();
        if group.len() > SHOWN {
            names.push(format!("and {} more", group.len() - SHOWN));
        }
        println!(
            "{:<13} {:>10.1} M {:>8.0}% {:>8.0}% {:>7.2} bp  {}",
            label,
            volume / 1e6,
            100.0 * profit / total,
            100.0 * traded / result.coin_turnover.iter().sum::<f64>(),
            profit / traded * 1e4,
            names.join(" "),
        );
    }
}

fn print_header() {
    println!(
        "{:<22} {:>7} {:>6} {:>9} {:>9} {:>9} {:>10} {:>8} {:>7} {:>7}",
        "model",
        "IC",
        "t(IC)",
        "gross bp",
        "funding",
        "turnover",
        "break-even",
        "net/year",
        "Sharpe",
        "max DD",
    );
}

fn print_row(name: &str, result: &Backtest, cost_bps: f64, panel: &Panel) {
    let s = result.summary(cost_bps, panel.bars_per_year());
    if s.turnover == 0.0 {
        println!("{name:<22} never traded: no fold found a signal");
        return;
    }
    println!(
        "{:<22} {:>7.4} {:>6.1} {:>9.3} {:>9.3} {:>9.2} {:>8.2} bp \
         {:>7.1}% {:>7.2} {:>6.1}%",
        name,
        s.ic,
        s.ic_t,
        s.gross_bp,
        s.funding_bp,
        s.turnover,
        s.breakeven_bps,
        s.net_annual * 100.0,
        s.net_sharpe,
        s.max_drawdown * 100.0,
    );
}
