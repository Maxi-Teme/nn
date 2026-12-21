//! Trend following across commodities, stock indices, currencies and
//! bonds, with rules fixed in advance. See `nn::market::trend`.
//!
//! Get the data once (a few MB, free):
//!
//! ```sh
//! uv run scripts/download_macro_data.py
//! ```
//!
//! Then:
//!
//! ```sh
//! cargo run --release --example trend
//! cargo run --release --example trend -- --funding 0.11 --cost-bps 10
//! ```
//!
//! Options: `--cost-bps 5` per unit traded, `--funding 0.05` a year paid
//! by longs on the DEX, `--asset-vol 0.40`, `--rebalance 7` calendar
//! days, `--delay 1` rows, `--start 1990-01-01`.
//!
//! Crypto is kept out of the main test and run at the end on its own,
//! as assets the rules have never been judged on.

mod common;

use std::path::PathBuf;

use common::Args;
use nn::market::trend::{
    MacroPanel, Rule, TrendBook, TrendConfig, ewma_volatility, parse_date,
    run_trend,
};

fn main() {
    let mut args = Args::parse();
    let dir = args
        .corpus_arg()
        .unwrap_or_else(|| PathBuf::from("data/macro"));
    let defaults = TrendConfig::default();
    let cost_bps: f64 = args.get("cost-bps", defaults.cost_bps);
    let funding: f64 = args.get("funding", 0.05);
    let asset_vol: f64 = args.get("asset-vol", defaults.asset_vol);
    let rebalance: i64 = args.get("rebalance", defaults.rebalance);
    let delay: usize = args.get("delay", defaults.delay);
    let start: String = args.get("start", "1990-01-01".to_owned());
    args.finish();

    let panel = MacroPanel::load(&dir, |_| true).unwrap_or_else(|error| {
        eprintln!(
            "cannot load {}: {error}\nrun `uv run scripts/download_macro_data.py` first",
            dir.display()
        );
        std::process::exit(1);
    });
    let returns = panel.returns();
    let volatility = ewma_volatility(&panel, &returns, 60.0, 60);
    let per_year = panel.days_per_year();
    let first_day = parse_date(&start).unwrap_or_else(|| {
        eprintln!("--start like 1990-01-01");
        std::process::exit(1);
    });
    let from = panel.days.partition_point(|&d| d < first_day);
    let days = from..panel.n_days();
    let config = |rule| TrendConfig {
        rule,
        cost_bps,
        funding,
        asset_vol,
        rebalance,
        delay,
        ..TrendConfig::default()
    };
    println!(
        "{} assets, {} .. {}, tested from {}; {cost_bps} bp per unit traded, \
         longs pay {:.0}% a year in funding (shorts receive it)",
        panel.n_assets(),
        panel.date(0),
        panel.date(panel.n_days() - 1),
        panel.date(from.min(panel.n_days() - 1)),
        100.0 * funding,
    );

    print_assets(&panel, &volatility);

    let not_crypto: Vec<bool> =
        panel.classes.iter().map(|c| c != "crypto").collect();
    let on_dex: Vec<bool> = (0..panel.n_assets())
        .map(|a| not_crypto[a] && panel.dex[a])
        .collect();
    let run = |allowed: &[bool], rule| {
        run_trend(
            &panel,
            &returns,
            &volatility,
            days.clone(),
            allowed,
            &config(rule),
        )
    };
    let all: Vec<(Rule, TrendBook)> = Rule::ALL
        .iter()
        .map(|&r| (r, run(&not_crypto, r)))
        .collect();
    let dex: Vec<(Rule, TrendBook)> =
        Rule::ALL.iter().map(|&r| (r, run(&on_dex, r))).collect();

    println!(
        "\nAll assets but crypto. Each asset sized to {:.0}% a year on its \
         own, 1/N of each.",
        100.0 * asset_vol
    );
    print_rules(&panel, &all, per_year);
    println!("\nOnly the assets that trade as perpetuals on a DEX:");
    print_rules(&panel, &dex, per_year);

    print_by_period(&panel, &all, "decade", |date| format!("{}0s", &date[..3]));
    print_by_period(&panel, &all, "year", |date| date[..4].to_owned());
    print_crises(&panel, &all);
    print_by_class(&panel, &all);

    println!(
        "\nFunding on the DEX assets: the same trades if longs pay more or \
         less a year (% a year after everything)"
    );
    print!("{:<22}", "rule");
    let rates = [0.0, 0.05, 0.11];
    for rate in rates {
        print!(" {:>9}", format!("{:.0}%", 100.0 * rate));
    }
    println!();
    for rule in Rule::ALL {
        print!("{:<22}", rule.name());
        for rate in rates {
            let book = run_trend(
                &panel,
                &returns,
                &volatility,
                days.clone(),
                &on_dex,
                &TrendConfig {
                    funding: rate,
                    ..config(rule)
                },
            );
            print!(" {:>8.1}%", 100.0 * book.summary(per_year).annual);
        }
        println!();
    }

    // Crypto, never looked at while the rules were chosen.
    let crypto: Vec<bool> =
        panel.classes.iter().map(|c| c == "crypto").collect();
    if crypto.iter().any(|&c| c) {
        println!(
            "\nCrypto alone, with the same rules (assets the rules were not judged on):"
        );
        let books: Vec<(Rule, TrendBook)> =
            Rule::ALL.iter().map(|&r| (r, run(&crypto, r))).collect();
        print_rules(&panel, &books, per_year);
        print_by_period(&panel, &books, "year", |date| date[..4].to_owned());
        // The one rule worth running live: spot coins or USDC, no funding.
        print_holdings(
            &panel,
            &books[1].1,
            "\"trend, long or out\" on crypto (spot, the rest in USDC)",
        );
        let with: Vec<bool> =
            (0..panel.n_assets()).map(|a| panel.dex[a]).collect();
        println!("\nThe DEX assets with crypto added:");
        let books: Vec<(Rule, TrendBook)> =
            Rule::ALL.iter().map(|&r| (r, run(&with, r))).collect();
        print_rules(&panel, &books, per_year);
    }

    // What the rule holds now.
    let (_, latest) = &dex[2];
    print_holdings(
        &panel,
        latest,
        "\"trend, long or short\" on the DEX assets",
    );
    println!(
        "\nThe rules were fixed before any result: 12-month trend (or 1, 3 and \
         12 months),\nsized by 60-day volatility, reset weekly, traded a day \
         late. Change them only\nfor a reason you could have given before \
         seeing these numbers."
    );
}

/// The positions of a rule's last decision, as shares of the capital.
fn print_holdings(panel: &MacroPanel, book: &TrendBook, what: &str) {
    println!(
        "\nWhat {what} holds after {} (share of the capital):",
        panel.date(book.last_decision)
    );
    let mut held: Vec<(usize, f64)> = book
        .last_weights
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, w)| *w != 0.0)
        .collect();
    if held.is_empty() {
        println!("  nothing");
    }
    held.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (asset, weight) in held {
        println!("  {:<12} {:>+7.0}%", panel.names[asset], 100.0 * weight);
    }
}

fn print_assets(panel: &MacroPanel, volatility: &ndarray::Array2<f64>) {
    println!(
        "\n{:<12} {:<7} {:>4} {:<11} {:>7} {:>9} {:>10}",
        "asset", "class", "DEX", "from", "years", "vol/year", "held/year"
    );
    for asset in 0..panel.n_assets() {
        let first = (0..panel.n_days())
            .find(|&t| panel.close[[t, asset]].is_finite())
            .unwrap_or(0);
        let last = (0..panel.n_days())
            .rev()
            .find(|&t| panel.close[[t, asset]].is_finite())
            .unwrap_or(0);
        let years = (panel.days[last] - panel.days[first]) as f64 / 365.25;
        let growth = panel.close[[last, asset]] / panel.close[[first, asset]];
        let vols: Vec<f64> = volatility
            .column(asset)
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        let vol = vols.iter().sum::<f64>() / vols.len().max(1) as f64;
        println!(
            "{:<12} {:<7} {:>4} {:<11} {:>7.1} {:>8.0}% {:>9.1}%",
            panel.names[asset],
            panel.classes[asset],
            if panel.dex[asset] { "yes" } else { "no" },
            panel.date(first),
            years,
            100.0 * vol,
            100.0 * (growth.powf(1.0 / years.max(0.1)) - 1.0),
        );
    }
    println!(
        "'held/year': what simply holding it earned a year, before funding."
    );
}

fn print_rules(panel: &MacroPanel, books: &[(Rule, TrendBook)], per_year: f64) {
    println!(
        "{:<22} {:>8} {:>8} {:>7} {:>8} {:>10} {:>9} {:>8} {:>8}",
        "rule",
        "return",
        "vol",
        "Sharpe",
        "max DD",
        "worst year",
        "leverage",
        "costs",
        "funding"
    );
    for (rule, book) in books {
        if book.day.is_empty() {
            continue;
        }
        let s = book.summary(per_year);
        let year_of = |t: usize| panel.date(t)[..4].to_owned();
        let mut years: Vec<String> =
            book.day.iter().map(|&t| year_of(t)).collect();
        years.dedup();
        let worst = years
            .iter()
            .map(|y| {
                book.period(|t| &year_of(t) == y)
                    .total()
                    .iter()
                    .fold(1.0, |w, r| w * (1.0 + r))
                    - 1.0
            })
            .fold(f64::INFINITY, f64::min);
        println!(
            "{:<22} {:>7.1}% {:>7.1}% {:>7.2} {:>7.1}% {:>9.1}% {:>8.1}x {:>7.1}% {:>7.1}%",
            rule.name(),
            100.0 * s.annual,
            100.0 * s.volatility,
            s.sharpe,
            100.0 * s.max_drawdown,
            100.0 * worst,
            s.leverage,
            100.0 * s.costs,
            100.0 * s.funding,
        );
    }
}

fn print_by_period(
    panel: &MacroPanel,
    books: &[(Rule, TrendBook)],
    label: &str,
    key: impl Fn(&str) -> String,
) {
    println!("\nBy {label}, % return (compounded over the {label})");
    print!("{:<8}", label);
    for (rule, _) in books {
        print!(" {:>21}", rule.name());
    }
    println!();
    let Some((_, first)) = books.first() else {
        return;
    };
    let mut periods: Vec<String> =
        first.day.iter().map(|&t| key(&panel.date(t))).collect();
    periods.dedup();
    for period in periods {
        print!("{period:<8}");
        for (_, book) in books {
            let part = book.period(|t| key(&panel.date(t)) == period);
            let growth = part.total().iter().fold(1.0, |w, r| w * (1.0 + r));
            print!(" {:>20.1}%", 100.0 * (growth - 1.0));
        }
        println!();
    }
}

/// The stretches when holding things hurt most.
fn print_crises(panel: &MacroPanel, books: &[(Rule, TrendBook)]) {
    let crises = [
        ("1990 Gulf war", "1990-07-16", "1990-10-11"),
        ("1998 LTCM, Russia", "1998-07-17", "1998-10-08"),
        ("2000-02 dot-com", "2000-03-24", "2002-10-09"),
        ("2008 financial crisis", "2007-10-09", "2009-03-09"),
        ("2011 euro crisis", "2011-04-29", "2011-10-03"),
        ("2015 China, oil", "2015-05-21", "2016-02-11"),
        ("2018 Q4", "2018-09-20", "2018-12-24"),
        ("2020 Covid", "2020-02-19", "2020-03-23"),
        ("2022 inflation", "2022-01-03", "2022-10-12"),
    ];
    println!("\nIn the worst stretches for stocks, % return");
    print!("{:<24}", "stretch");
    for (rule, _) in books {
        print!(" {:>21}", rule.name());
    }
    println!();
    for (name, from, to) in crises {
        let (Some(a), Some(b)) = (parse_date(from), parse_date(to)) else {
            continue;
        };
        print!("{name:<24}");
        for (_, book) in books {
            let part = book.period(|t| (a..=b).contains(&panel.days[t]));
            if part.day.is_empty() {
                print!(" {:>21}", "-");
                continue;
            }
            let growth = part.total().iter().fold(1.0, |w, r| w * (1.0 + r));
            print!(" {:>20.1}%", 100.0 * (growth - 1.0));
        }
        println!();
    }
}

fn print_by_class(panel: &MacroPanel, books: &[(Rule, TrendBook)]) {
    println!("\nProfit by asset class before costs, % of the capital a year");
    let mut classes: Vec<&String> = panel.classes.iter().collect();
    classes.sort();
    classes.dedup();
    print!("{:<8}", "class");
    for (rule, _) in books {
        print!(" {:>21}", rule.name());
    }
    println!();
    for class in classes {
        if class == "crypto" {
            continue;
        }
        print!("{class:<8}");
        for (_, book) in books {
            let years = book.day.len() as f64 / panel.days_per_year();
            let profit: f64 = (0..panel.n_assets())
                .filter(|&a| &panel.classes[a] == class)
                .map(|a| book.asset_profit[a])
                .sum();
            print!(" {:>20.1}%", 100.0 * profit / years.max(1e-9));
        }
        println!();
    }
}
