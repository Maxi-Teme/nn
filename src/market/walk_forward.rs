//! Walk-forward testing: the only honest way to test on a time series.
//!
//! Shuffling samples into a random train and test set, as one does for
//! images, is wrong here twice over. Neighbouring hours are nearly the
//! same sample, so the model would be tested on what it has practically
//! seen. And it would be trained on the future of its test rows. Instead
//! time is cut into consecutive blocks:
//!
//! ```text
//! fold 1: [ train .............. ] gap [ validate ] gap [ test ]
//! fold 2: [ train ......................... ] gap [ validate ] gap [ test ]
//! ```
//!
//! Each fold trains only on the past, uses the validation block to decide
//! when to stop and which settings to use, and is scored once on the test
//! block that follows. The test blocks of all folds line up into one long
//! out-of-sample history.
//!
//! The gaps ("purging") are as long as the prediction horizon: the target
//! of the last training bar is a return that reaches into the following
//! bars, and those must not be validation or test bars.

use std::ops::Range;

/// The bars of one fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fold {
    pub train: Range<usize>,
    pub validation: Range<usize>,
    pub test: Range<usize>,
}

/// How to cut the bars into folds. All lengths are in bars.
#[derive(Debug, Clone)]
pub struct WalkForward {
    /// Shortest training block (the first fold's).
    pub min_train: usize,
    /// Longest training block. `None` lets it grow with every fold
    /// (expanding window); a number drops the oldest bars (rolling
    /// window), for when old markets no longer resemble new ones.
    pub max_train: Option<usize>,
    pub validation: usize,
    pub test: usize,
    /// Bars left out between the blocks: horizon plus delay.
    pub gap: usize,
}

impl WalkForward {
    /// The folds that fit into `bars`. The last fold's test block may be
    /// shorter than `test`, but never empty.
    pub fn folds(&self, bars: Range<usize>) -> Vec<Fold> {
        assert!(
            self.min_train > 0 && self.validation > 0 && self.test > 0,
            "blocks must not be empty"
        );
        let mut folds = Vec::new();
        let mut test_start =
            bars.start + self.min_train + self.validation + 2 * self.gap;
        while test_start < bars.end {
            let validation_end = test_start - self.gap;
            let validation_start = validation_end - self.validation;
            let train_end = validation_start - self.gap;
            let train_start = match self.max_train {
                Some(max) => train_end.saturating_sub(max).max(bars.start),
                None => bars.start,
            };
            folds.push(Fold {
                train: train_start..train_end,
                validation: validation_start..validation_end,
                test: test_start..(test_start + self.test).min(bars.end),
            });
            test_start += self.test;
        }
        folds
    }
}
