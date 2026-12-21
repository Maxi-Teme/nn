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
//! the 30 most traded coins as of each day, dead coins included. Perps
//! on stocks, funds, gold and the like are left out; `--exclude none`
//! keeps them, `--exclude tradfi,FOO,BAR` leaves out more.
//! `--min-age-days 180` passes over coins listed less than half a year
//! ago.
//!
//! The models are trained on what a position earns: the price change
//! minus the funding paid while holding it. `--target price` trains on
//! the price change alone.
//!
//! On top of the basic signals (the last hours to a week of price,
//! volume and funding) come optional groups: `slow` (the last one to
//! three months, coin age), `risk` (how wild, how heavily traded, how
//! tied to the market a coin is), `positioning` (open interest and
//! long/short ratios, if `download_market_data.py --metrics` has fetched
//! them) and `premium` (the perpetual against the coin's own price, with
//! `--premium`) and `flow` (what happened inside the hours, from
//! 5-minute candles, with `--flow`) and `depth` (the order book, with
//! `--depth`). `--signals none` or `--signals slow,risk` leaves groups
//! out, to see what each is worth.
//!
//! `--holdout-days` leaves the most recent days out of everything. Use it
//! while you try ideas, and run without it once at the very end.

mod common;

use std::path::PathBuf;
use std::time::Instant;

use common::Args;
use ndarray::{Array2, Axis, s};
use nn::Float;
use nn::market::backtest::{self, Backtest, BacktestConfig};
use nn::market::metrics::{correlation, wide};
use nn::market::{
    FeatureConfig, FeatureGroup, HOUR_MS, Panel, RET_1, RET_SHORT, Regressor,
    Ridge, Scaler, TrainConfig, UniverseConfig, WalkForward, build_dataset_for,
    candle_files, load_universe, not_crypto, train,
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
    let exclude: String = args.get("exclude", "tradfi".to_owned());
    let min_age_days: usize = args.get("min-age-days", 0);
    let horizon: usize = args.get("horizon", 1);
    let delay: usize = args.get("delay", 0);
    let cost_bps: f64 = args.get("cost-bps", 1.0);
    let target: String = args.get("target", "total".to_owned());
    let signals: String = args.get("signals", "auto".to_owned());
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
        // `--exclude`: tickers that are never picked. `tradfi` stands
        // for the built-in list of perps that do not follow a coin.
        let exclude: Vec<String> = exclude
            .split(',')
            .map(|name| name.trim().to_uppercase())
            .flat_map(|name| match name.as_str() {
                "" | "NONE" => Vec::new(),
                "TRADFI" => not_crypto(),
                _ => vec![name.trim_end_matches("USDT").to_owned()],
            })
            .collect();
        let config = UniverseConfig {
            top: universe,
            window: universe_days * per_day,
            refresh: per_day,
            exclude,
            min_age: min_age_days * per_day,
        };
        let files = candle_files(&dir).unwrap_or_default();
        let left_out =
            files.iter().filter(|name| config.excludes(name)).count();
        let (panel, member) = load_universe(&dir, step_ms, &config)
            .unwrap_or_else(|error| fail(error));
        println!(
            "universe: the {universe} most traded coins of the last \
             {universe_days} days, picked daily; {} of {} coins were ever \
             picked ({left_out} left out: perps on stocks, funds, metals \
             and the like, or named with --exclude){}",
            panel.n_coins(),
            files.len() - left_out,
            if min_age_days > 0 {
                format!(
                    "\na coin can be picked {min_age_days} days after its \
                     first candle at the earliest"
                )
            } else {
                String::new()
            },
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

    // `--target total` (default) trains on price change minus funding,
    // `--target price` on the price change alone.
    let funding_in_target = match target.as_str() {
        "total" => true,
        "price" => false,
        other => {
            eprintln!("--target must be total or price, not {other}");
            std::process::exit(1);
        }
    };
    // `--signals`: optional groups of signals on top of the basic ones
    // (`none` for the basic ones alone). `auto` takes slow and risk, and
    // positioning if the folder has `<SYMBOL>.metrics.csv` files.
    let signals = if signals == "auto" {
        let mut names = vec!["slow", "risk"];
        if panel.positioning.is_some() {
            names.push("positioning");
        }
        if panel.premium.is_some() {
            names.push("premium");
        }
        if panel.flow.is_some() {
            names.push("flow");
        }
        if panel.depth.is_some() {
            names.push("depth");
        }
        names.join(",")
    } else {
        signals
    };
    let groups: Vec<FeatureGroup> = signals
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty() && *name != "none")
        .map(|name| {
            FeatureGroup::parse(name).unwrap_or_else(|| {
                eprintln!(
                    "--signals knows slow, risk, positioning, premium, \
                     flow, depth, auto and none, not {name}"
                );
                std::process::exit(1);
            })
        })
        .collect();
    if groups.contains(&FeatureGroup::Positioning) {
        match &panel.positioning {
            Some(positioning) => {
                let with_record = (0..panel.n_coins())
                    .filter(|&coin| {
                        positioning
                            .open_interest
                            .column(coin)
                            .iter()
                            .any(|v| v.is_finite())
                    })
                    .count();
                println!(
                    "positioning data (open interest, long/short ratios) \
                     for {with_record} of {} coins",
                    panel.n_coins()
                );
            }
            None => {
                eprintln!(
                    "--signals positioning needs <SYMBOL>.metrics.csv files \
                     in {}:\nrun `uv run scripts/download_market_data.py \
                     --symbols all --metrics` first",
                    dir.display()
                );
                std::process::exit(1);
            }
        }
    }
    if groups.contains(&FeatureGroup::Premium) && panel.premium.is_none() {
        eprintln!(
            "--signals premium needs <SYMBOL>.premium.csv files in {}:\nrun \
             `uv run scripts/download_market_data.py --symbols all \
             --premium` first",
            dir.display()
        );
        std::process::exit(1);
    }
    if groups.contains(&FeatureGroup::Flow) && panel.flow.is_none() {
        eprintln!(
            "--signals flow needs <SYMBOL>.flow.csv files in {}:\nrun \
             `uv run scripts/download_market_data.py --symbols all \
             --flow` first",
            dir.display()
        );
        std::process::exit(1);
    }
    if groups.contains(&FeatureGroup::Depth) && panel.depth.is_none() {
        eprintln!(
            "--signals depth needs <SYMBOL>.depth.csv files in {}:\nrun \
             `uv run scripts/download_market_data.py --symbols all \
             --depth` first",
            dir.display()
        );
        std::process::exit(1);
    }
    println!("signals: basic{}", {
        let names: Vec<String> = groups
            .iter()
            .map(|g| format!("{g:?}").to_lowercase())
            .collect();
        if names.is_empty() {
            String::new()
        } else {
            format!(", {}", names.join(", "))
        }
    });
    let features = FeatureConfig {
        horizon,
        delay,
        funding_in_target,
        groups,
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
        "{} samples with {} features, {} of them without a target (the \
         coin stopped trading\nor the data ends before the holding \
         period is over; predicted and traded, not trained on)\ntarget: \
         {}; horizon {horizon} bar(s), delay {delay}; using {} .. {}{}",
        dataset.len(),
        dataset.n_features(),
        dataset.len() - dataset.with_target(&(0..dataset.len())).len(),
        if funding_in_target {
            "price change minus funding"
        } else {
            "price change only"
        },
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
        // Fit and score on the rows that have a target; predict for
        // all rows, also for coins about to stop trading.
        let fit_rows = dataset.with_target(&train_rows);
        let x_train = dataset.x.select(Axis(0), &fit_rows);
        let y_train = dataset.y.select(Axis(0), &fit_rows);
        let x_validation =
            dataset.x.slice(s![validation_rows.clone(), ..]).to_owned();
        let x_test = dataset.x.slice(s![test_rows.clone(), ..]).to_owned();
        // Positions within the validation block of the rows to score on.
        let scored: Vec<usize> = dataset
            .with_target(&validation_rows)
            .iter()
            .map(|row| row - validation_rows.start)
            .collect();
        let y_validation = dataset
            .y
            .slice(s![validation_rows.clone(), ..])
            .select(Axis(0), &scored);
        let pick = |values: &[f64]| -> Vec<f64> {
            scored.iter().map(|&i| values[i]).collect()
        };

        // Scale with numbers from the training rows only.
        let scaler = Scaler::fit(&x_train);
        let x_train = scaler.transform(&x_train);
        let x_validation_scaled = scaler.transform(&x_validation);
        let x_validation_scored = x_validation_scaled.select(Axis(0), &scored);
        let x_test_scaled = scaler.transform(&x_test);
        let validation_targets = to_f64(&y_validation);

        // Ridge: the validation block picks the penalty.
        let (ridge, lambda, ridge_validation) = RIDGE_LAMBDAS
            .iter()
            .map(|&lambda| {
                let ridge = Ridge::fit(&x_train, &y_train, lambda);
                let predicted = ridge.predict(&x_validation_scored).to_vec();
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
                &x_validation_scored,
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
            correlation(&pick(&network_validation), &validation_targets);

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

    // The same trades at other costs: what a taker pays differs a lot
    // between venues, and so does what is left.
    const COSTS: [f64; 4] = [0.0, 1.0, 2.0, 5.0];
    println!(
        "\nProfit per year of the tuned rows if a trade cost more or less \
         (same trades, speed\nstill picked at {cost_bps} bp)"
    );
    print!("{:<22}", "model");
    for cost in COSTS {
        print!(" {:>8}", format!("{cost} bp"));
    }
    println!();
    for (name, result) in models.iter().zip(&tuned) {
        print!("{:<22}", format!("{name}, tuned"));
        for cost in COSTS {
            let s = result.summary(cost, panel.bars_per_year());
            print!(" {:>7.1}%", s.net_annual * 100.0);
        }
        println!();
    }

    // Where does it come from? By year, and by how heavily a coin trades.
    for model in [2, 3] {
        let name = format!("{}, tuned", models[model]);
        if tuned[model].turnover.iter().sum::<f64>() > 0.0 {
            print_by_year(&name, &tuned[model], cost_bps, &panel);
            print_by_source(&name, &tuned[model], cost_bps, &panel);
            print_by_coin(&name, &tuned[model], &panel);
            print_by_liquidity(
                &name,
                &tuned[model],
                &panel,
                member.as_ref(),
                tested.clone(),
            );
        }
    }

    if let Some(ridge) = last_ridge {
        let mut weights: Vec<(&String, f64)> =
            dataset.feature_names.iter().zip(ridge.weights).collect();
        weights.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        println!("\nLargest ridge weights of the last fold:");
        for (name, weight) in weights.iter().take(12) {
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
         - Where the profit comes from: the average coin is the plain \
         average of the coins\n  ranked at that bar. Positions are sized \
         by risk, not by USDT, so a small rest\n  moves with the market.\n\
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
/// competed away. The last columns say where a year's result came from
/// (coins bought and coins sold short, each against the average coin,
/// and funding, in % per year) and how bad its worst day was.
fn print_by_year(name: &str, result: &Backtest, cost_bps: f64, panel: &Panel) {
    println!("\nBy year ({name})");
    println!(
        "{:<6} {:>7} {:>6} {:>9} {:>9} {:>10} {:>8} {:>7}  {:>7} {:>7} \
         {:>8} {:>10}",
        "year",
        "IC",
        "t(IC)",
        "gross bp",
        "turnover",
        "break-even",
        "net/year",
        "Sharpe",
        "long",
        "short",
        "funding",
        "worst day",
    );
    let year_of = |bar: usize| panel.date(bar)[..4].to_owned();
    let mut years: Vec<String> =
        result.bar.iter().map(|&bar| year_of(bar)).collect();
    years.dedup();
    let per_day = (panel.bars_per_year() / 365.25).round().max(1.0) as usize;
    for year in years {
        let part = result.period(|bar| year_of(bar) == year);
        let s = part.summary(cost_bps, panel.bars_per_year());
        let per_year = |series: &[f64]| {
            100.0 * series.iter().sum::<f64>() / series.len().max(1) as f64
                * panel.bars_per_year()
        };
        // The worst stretch of one day, after costs.
        let net = part.net(cost_bps);
        let worst = net
            .windows(per_day.min(net.len()).max(1))
            .map(|day| day.iter().sum::<f64>())
            .fold(0.0, f64::min);
        println!(
            "{:<6} {:>7.4} {:>6.1} {:>9.3} {:>9.2} {:>7.2} bp {:>7.1}% \
             {:>7.2}  {:>+6.1}% {:>+6.1}% {:>+7.1}% {:>+9.1}%",
            year,
            s.ic,
            s.ic_t,
            s.gross_bp,
            s.turnover,
            s.breakeven_bps,
            s.net_annual * 100.0,
            s.net_sharpe,
            per_year(&part.long_picks),
            per_year(&part.short_picks),
            per_year(&part.funding),
            100.0 * worst,
        );
    }
}

/// Splits the profit by where it came from. A long-short book earns in
/// two ways that say different things: by buying coins that then beat
/// the average coin, and by selling coins that then fall behind it.
/// Profit that sits only on the short side of small coins is the kind
/// that is hardest to collect: shorts get crowded, funding turns against
/// them, and a coin that doubles in an hour costs more than was at stake.
fn print_by_source(
    name: &str,
    result: &Backtest,
    cost_bps: f64,
    panel: &Panel,
) {
    let per_year = |series: &[f64]| {
        100.0 * series.iter().sum::<f64>() / series.len().max(1) as f64
            * panel.bars_per_year()
    };
    let long = per_year(&result.long_picks);
    let short = per_year(&result.short_picks);
    let price = per_year(&result.price);
    let funding = per_year(&result.funding);
    let costs = -cost_bps * 1e-4 * per_year(&result.turnover);
    println!(
        "\nWhere the profit comes from ({name}), in % per year of the money \
         in positions"
    );
    let line = |what: &str, value: f64| println!("  {what:<52} {value:>+7.1}%");
    line("coins bought, by beating the average coin", long);
    line(
        "coins sold short, by falling behind the average coin",
        short,
    );
    line("the market as a whole moving", price - long - short);
    line("funding", funding);
    line("trading costs", costs);
    line("total", price + funding + costs);
}

/// The coins that earned and lost the most. A result carried by three
/// coins is three lucky trades, not a method.
fn print_by_coin(name: &str, result: &Backtest, panel: &Panel) {
    let bars = result.price.len().max(1) as f64;
    let total: f64 = result.coin_profit.iter().sum();
    let book: f64 = result.coin_exposure.iter().sum();
    let mut coins: Vec<usize> = (0..result.coin_profit.len())
        .filter(|&coin| result.coin_exposure[coin] > 0.0)
        .collect();
    coins.sort_by(|&a, &b| {
        result.coin_profit[b].total_cmp(&result.coin_profit[a])
    });
    const SHOWN: usize = 10;
    println!(
        "\nBy coin ({name}): the {SHOWN} that earned and the {SHOWN} that \
         lost the most, before trading costs"
    );
    println!(
        "{:<14} {:>9} {:>9} {:>9}  {:<10}",
        "coin", "% / year", "of profit", "of book", "held"
    );
    let print = |coin: usize| {
        let (profit, exposure) =
            (result.coin_profit[coin], result.coin_exposure[coin]);
        let long = (1.0 + result.coin_position[coin] / exposure) / 2.0;
        let held = if long >= 0.5 {
            format!("{:.0}% long", 100.0 * long)
        } else {
            format!("{:.0}% short", 100.0 * (1.0 - long))
        };
        println!(
            "{:<14} {:>+9.2} {:>8.0}% {:>8.1}%  {held}",
            panel.symbols[coin].trim_end_matches("USDT"),
            100.0 * profit / bars * panel.bars_per_year(),
            100.0 * profit / total,
            100.0 * exposure / book,
        );
    };
    let top = coins.len().min(SHOWN);
    coins[..top].iter().for_each(|&coin| print(coin));
    if coins.len() > 2 * SHOWN {
        println!("  ...");
    }
    let rest = coins.len().saturating_sub(SHOWN).max(top);
    coins[rest..].iter().for_each(|&coin| print(coin));
    let best: f64 = coins[..top]
        .iter()
        .map(|&coin| result.coin_profit[coin])
        .sum();
    println!(
        "{} coins were held. The {top} best made {:.0}% of the profit. \
         'of book' is the coin's share of\nall positions over the whole \
         test, 'held' the direction it was mostly held in.",
        coins.len(),
        100.0 * best / total,
    );
}

/// The coins in three groups by traded volume, cut so that the strategy
/// did a third of its trading in each. Heavily traded coins have the
/// narrowest spreads, so profit that sits there is the profit that can
/// actually be collected.
fn print_by_liquidity(
    name: &str,
    result: &Backtest,
    panel: &Panel,
    member: Option<&Array2<bool>>,
    bars: std::ops::Range<usize>,
) {
    // Mean traded value per bar of every coin, over the tested bars at
    // which it was in the universe.
    let mut coins: Vec<(usize, f64)> = (0..panel.n_coins())
        .filter(|&coin| result.coin_turnover[coin] > 0.0)
        .map(|coin| {
            let traded: Vec<f64> = bars
                .clone()
                .filter(|&bar| member.is_none_or(|m| m[[bar, coin]]))
                .map(|bar| panel.quote_volume[[bar, coin]])
                .filter(|v| v.is_finite())
                .collect();
            let mean = traded.iter().sum::<f64>() / traded.len().max(1) as f64;
            (coin, mean)
        })
        .collect();
    coins.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = result.coin_profit.iter().sum();
    let turnover: f64 = result.coin_turnover.iter().sum();

    // Walk down the list and start a new group whenever a third of the
    // strategy's trading is used up.
    let mut groups: [Vec<(usize, f64)>; 3] = Default::default();
    let mut done = 0.0;
    for &(coin, volume) in &coins {
        let middle = done + result.coin_turnover[coin] / 2.0;
        let group = ((3.0 * middle / turnover) as usize).min(2);
        groups[group].push((coin, volume));
        done += result.coin_turnover[coin];
    }

    println!(
        "\nBy liquidity ({name}): coins sorted by traded value per bar \
         while they were traded,\nin three groups with a third of the \
         strategy's trading each"
    );
    println!(
        "{:<13} {:>6} {:>12} {:>9} {:>9} {:>10}  first coins",
        "group", "coins", "traded/bar", "profit", "turnover", "break-even",
    );
    let labels = ["most traded", "middle", "least traded"];
    for (group, label) in groups.iter().zip(labels) {
        if group.is_empty() {
            continue;
        }
        let sum = |values: &[f64]| -> f64 {
            group.iter().map(|&(coin, _)| values[coin]).sum()
        };
        let (profit, traded) =
            (sum(&result.coin_profit), sum(&result.coin_turnover));
        let volume =
            group.iter().map(|&(_, v)| v).sum::<f64>() / group.len() as f64;
        const SHOWN: usize = 8;
        let names: Vec<&str> = group
            .iter()
            .take(SHOWN)
            .map(|&(coin, _)| panel.symbols[coin].trim_end_matches("USDT"))
            .collect();
        println!(
            "{:<13} {:>6} {:>10.1} M {:>8.0}% {:>8.0}% {:>7.2} bp  {}",
            label,
            group.len(),
            volume / 1e6,
            100.0 * profit / total,
            100.0 * traded / turnover,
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
