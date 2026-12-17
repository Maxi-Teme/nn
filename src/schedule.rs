//! Learning-rate schedules: the learning rate as a function of the step.
//!
//! A fixed learning rate is a compromise: large enough to make progress
//! early, small enough to settle into a minimum late. Schedules change it
//! over time instead:
//!
//! - **Warmup** starts small and grows linearly. Adam's running averages
//!   are unreliable for the first few hundred steps, and transformers in
//!   particular can diverge if the first steps are full size.
//! - **Decay** shrinks the rate towards the end so the parameters stop
//!   bouncing around the minimum. Cosine decay is smooth and has no extra
//!   knobs; step decay is the classic "divide by 10 every N epochs".
//!
//! Use it by setting the optimizer's rate before every step:
//!
//! ```
//! use nn::Optimizer;
//! use nn::schedule::Schedule;
//!
//! let schedule = Schedule::warmup_cosine(1e-3, 100, 1000, 1e-5);
//! let mut optimizer = Optimizer::adam(schedule.at(0));
//! for step in 0..1000 {
//!     optimizer.set_learning_rate(schedule.at(step));
//!     // forward, backward, optimizer.step(&params) ...
//! }
//! ```

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub enum Schedule {
    /// The same rate at every step.
    Constant { learning_rate: f64 },
    /// `learning_rate * factor^(step / every)`, rounded down: drops by
    /// `factor` every `every` steps.
    StepDecay {
        learning_rate: f64,
        every: usize,
        factor: f64,
    },
    /// Linear warmup from 0 to `peak` over `warmup_steps`, then a half
    /// cosine from `peak` down to `min` at `total_steps`, and `min` after.
    WarmupCosine {
        peak: f64,
        warmup_steps: usize,
        total_steps: usize,
        min: f64,
    },
}

impl Schedule {
    pub fn constant(learning_rate: f64) -> Self {
        Self::Constant { learning_rate }
    }

    pub fn step_decay(learning_rate: f64, every: usize, factor: f64) -> Self {
        assert!(every > 0, "step decay needs every > 0");
        Self::StepDecay {
            learning_rate,
            every,
            factor,
        }
    }

    pub fn warmup_cosine(
        peak: f64,
        warmup_steps: usize,
        total_steps: usize,
        min: f64,
    ) -> Self {
        assert!(
            warmup_steps <= total_steps,
            "warmup must not be longer than training"
        );
        Self::WarmupCosine {
            peak,
            warmup_steps,
            total_steps,
            min,
        }
    }

    /// The learning rate for step `step` (counting from 0).
    pub fn at(&self, step: usize) -> f64 {
        match *self {
            Self::Constant { learning_rate } => learning_rate,
            Self::StepDecay {
                learning_rate,
                every,
                factor,
            } => learning_rate * factor.powi((step / every) as i32),
            Self::WarmupCosine {
                peak,
                warmup_steps,
                total_steps,
                min,
            } => {
                if step < warmup_steps {
                    // (step + 1) so the very first step is not 0.
                    return peak * (step + 1) as f64 / warmup_steps as f64;
                }
                if step >= total_steps {
                    return min;
                }
                // Progress through the decay phase, from 0 to 1.
                let progress = (step - warmup_steps) as f64
                    / (total_steps - warmup_steps) as f64;
                // cos goes from 1 to -1, so this goes from 1 to 0.
                let cosine = 0.5 * (1.0 + (PI * progress).cos());
                min + (peak - min) * cosine
            }
        }
    }
}
