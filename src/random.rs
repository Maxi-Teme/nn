//! One seedable random number generator for the whole library.
//!
//! Weight initialization, dropout masks and the shuffling of mini-batches
//! all draw from this generator. By default it starts from operating
//! system randomness, so every run differs. Call [`set_seed`] first to make
//! a run repeatable: the same seed gives the same initial weights, the same
//! batch order and the same dropout masks (like `torch.manual_seed`).
//!
//! Functions that sample data, such as
//! [`sample_batch`](crate::language_model::sample_batch), take a generator
//! as an argument instead; [`fork`] gives one that follows the seed.
//!
//! The generator is per thread. Training runs its random parts on the
//! thread that calls it, so a seed set there covers them.
//!
//! ```
//! use nn::random::set_seed;
//! use nn::Dense;
//!
//! set_seed(7);
//! let a = Dense::new(3, 2);
//! set_seed(7);
//! let b = Dense::new(3, 2);
//! assert_eq!(*a.weights.value(), *b.weights.value());
//! ```

use std::cell::RefCell;

use ndarray_rand::rand::SeedableRng;
use ndarray_rand::rand::rngs::StdRng;

thread_local! {
    static RNG: RefCell<StdRng> =
        RefCell::new(StdRng::from_rng(&mut ndarray_rand::rand::rng()));
}

/// Restarts this thread's generator from `seed`.
pub fn set_seed(seed: u64) {
    RNG.with(|rng| *rng.borrow_mut() = StdRng::seed_from_u64(seed));
}

/// A new generator, seeded from this thread's generator. For code that
/// takes a `&mut impl Rng`, such as
/// [`sample_batch`](crate::language_model::sample_batch): after
/// [`set_seed`], it draws the same numbers every run.
pub fn fork() -> StdRng {
    with_rng(StdRng::from_rng)
}

/// Runs `f` with this thread's generator.
///
/// # Panics
///
/// Panics if called again from inside `f`.
pub fn with_rng<R>(f: impl FnOnce(&mut StdRng) -> R) -> R {
    RNG.with(|rng| f(&mut rng.borrow_mut()))
}
