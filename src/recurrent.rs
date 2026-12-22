//! Recurrent layers: a [`Gru`] and an [`Lstm`].
//!
//! A recurrent layer reads a sequence one step at a time and carries a
//! *state* (a vector of `hidden` numbers) from each step to the next. At
//! every step the new state is computed from the old state and the
//! current input, with the same weights at every step. So the layer works
//! for any length of sequence, and what it learned about step 3 applies
//! to step 20 as well.
//!
//! A plain recurrent layer (`h' = tanh(x Wx + h Wh + b)`) is hard to
//! train: the gradient that flows back through many steps is multiplied by
//! `Wh` once per step and fades away or blows up. GRU and LSTM add *gates*,
//! numbers between 0 and 1 computed from the input and the state, that
//! decide per entry how much of the old state to keep. Where a gate keeps
//! the state, the gradient passes back unchanged, which lets these layers
//! learn dependencies over dozens of steps.
//!
//! Both layers are written with ordinary [`Tensor`] operations, one small
//! graph per time step, and autograd does backpropagation through time.
//!
//! # Layout
//!
//! Like every layer of [`Sequential`](crate::Sequential), they take one row
//! per sample. A row holds the sequence in time order with the `features`
//! of each step next to each other: `(steps, features)` flattened, so
//! `steps = row length / features`. A 3-D `(batch, steps, features)`
//! tensor is accepted as well. The output is either the last state,
//! `(batch, hidden)`, or every state, `(batch, steps * hidden)` in the
//! same layout as the input, so another recurrent layer can follow (see
//! [`Output`]).

use ndarray::{Array2, s};
use serde::{Deserialize, Serialize};

use crate::Float;
use crate::autograd::Tensor;
use crate::layer::random_uniform;

/// What a recurrent layer returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum Output {
    /// The state after the last step, `(batch, hidden)`: a summary of the
    /// whole sequence, for a [`Dense`](crate::Dense) layer to read.
    Last,
    /// The state after every step, `(batch, steps * hidden)`, to feed
    /// another recurrent layer.
    Sequence,
}

impl Output {
    fn n_outputs(self, steps: usize, hidden: usize) -> usize {
        match self {
            Self::Last => hidden,
            Self::Sequence => steps * hidden,
        }
    }
}

/// Reads `inputs` as `(batch, steps, features)`.
fn as_sequence(inputs: &Tensor, features: usize) -> Tensor {
    let shape = inputs.shape();
    match shape[..] {
        [_, _, f] if f == features => inputs.clone(),
        [n, width] if width % features == 0 && width > 0 => {
            inputs.reshape(&[n, width / features, features])
        }
        _ => panic!(
            "recurrent layer expected rows of steps x {features} features, \
             got shape {shape:?}"
        ),
    }
}

/// The `hidden` entries of gate `index` in a row of concatenated gates.
fn gate(gates: &Tensor, index: usize, hidden: usize) -> Tensor {
    gates.narrow(1, index * hidden..(index + 1) * hidden)
}

/// Gated recurrent unit (Cho et al. 2014), with the equations of PyTorch.
/// Per step, from input `x` and previous state `h`:
///
/// ```text
/// r  = sigmoid(x Wr + br + h Ur + cr)          reset gate
/// z  = sigmoid(x Wz + bz + h Uz + cz)          update gate
/// n  = tanh(x Wn + bn + r * (h Un + cn))       candidate state
/// h' = (1 - z) * n + z * h  =  n + z * (h - n)
/// ```
///
/// `z` near 1 keeps the old state, `z` near 0 replaces it with the
/// candidate; `r` decides how much of the old state the candidate sees.
/// The state starts at zero.
///
/// The three gates' weights are stored side by side, in the order `r`,
/// `z`, `n`: `input_weights` is `features x 3 hidden`, `state_weights`
/// is `hidden x 3 hidden`, and both biases are `1 x 3 hidden`. A GRU has
/// `3 * hidden * (features + hidden + 2)` parameters.
#[derive(Debug, Deserialize, Serialize)]
pub struct Gru {
    pub input_weights: Tensor,
    pub state_weights: Tensor,
    pub input_biases: Tensor,
    pub state_biases: Tensor,
    pub output: Output,
}

impl Gru {
    /// All weights and biases are drawn uniformly from `±1/sqrt(hidden)`,
    /// as in PyTorch.
    pub fn new(features: usize, hidden: usize, output: Output) -> Self {
        let bound = 1.0 / (hidden as Float).sqrt();
        let init =
            |rows| Tensor::param(random_uniform((rows, 3 * hidden), bound));
        Self {
            input_weights: init(features),
            state_weights: init(hidden),
            input_biases: init(1),
            state_biases: init(1),
            output,
        }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        let hidden = self.hidden();
        let x = as_sequence(inputs, self.features());
        let (n, steps) = (x.shape()[0], x.shape()[1]);
        // The input part of all gates for all steps in one product:
        // (batch, steps, 3 hidden).
        let projected = x.linear(&self.input_weights, &self.input_biases);

        let mut h = Tensor::new(Array2::<Float>::zeros((n, hidden)));
        let mut states = Vec::new();
        for t in 0..steps {
            let from_x =
                projected.narrow(1, t..t + 1).reshape(&[n, 3 * hidden]);
            let from_h = h.linear(&self.state_weights, &self.state_biases);
            // r and z in one go: (batch, 2 hidden).
            let rz = from_x
                .narrow(1, 0..2 * hidden)
                .add(&from_h.narrow(1, 0..2 * hidden))
                .sigmoid();
            let (r, z) = (gate(&rz, 0, hidden), gate(&rz, 1, hidden));
            let candidate = gate(&from_x, 2, hidden)
                .add(&r.mul(&gate(&from_h, 2, hidden)))
                .tanh();
            h = candidate.add(&z.mul(&h.sub(&candidate)));
            if self.output == Output::Sequence {
                states.push(h.clone());
            }
        }
        match self.output {
            Output::Last => h,
            Output::Sequence => Tensor::concat(&states, 1),
        }
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![
            self.input_weights.clone(),
            self.state_weights.clone(),
            self.input_biases.clone(),
            self.state_biases.clone(),
        ]
    }

    /// Inputs per step.
    pub fn features(&self) -> usize {
        self.input_weights.shape2().0
    }

    /// Size of the state.
    pub fn hidden(&self) -> usize {
        self.state_weights.shape2().0
    }

    /// Output columns for rows of `n_inputs = steps * features`.
    pub fn n_outputs(&self, n_inputs: usize) -> usize {
        self.output
            .n_outputs(n_inputs / self.features(), self.hidden())
    }
}

/// A copy with its own parameters (cloning a [`Tensor`] would share them).
impl Clone for Gru {
    fn clone(&self) -> Self {
        Self {
            input_weights: self.input_weights.deep_copy(),
            state_weights: self.state_weights.deep_copy(),
            input_biases: self.input_biases.deep_copy(),
            state_biases: self.state_biases.deep_copy(),
            output: self.output,
        }
    }
}

/// Long short-term memory (Hochreiter and Schmidhuber 1997), the layer the
/// GRU simplifies. Besides the state `h` it carries a *cell* `c`, a
/// memory that is only changed by adding and gating, never squashed
/// through a weight matrix. Per step, from input `x`:
///
/// ```text
/// i  = sigmoid(x Wi + h Ui + bi)       input gate: how much to write
/// f  = sigmoid(x Wf + h Uf + bf)       forget gate: how much to keep
/// o  = sigmoid(x Wo + h Uo + bo)       output gate: how much to show
/// g  = tanh(x Wg + h Ug + bg)          what to write
/// c' = f * c + i * g
/// h' = o * tanh(c')
/// ```
///
/// Both `h` and `c` start at zero. The gates' weights are stored side by
/// side in the order `i`, `f`, `o`, `g` (the three sigmoid gates first,
/// so one sigmoid covers them): `input_weights` is `features x 4 hidden`,
/// `state_weights` is `hidden x 4 hidden`, `biases` is `1 x 4 hidden`. An
/// LSTM has `4 * hidden * (features + hidden + 1)` parameters.
#[derive(Debug, Deserialize, Serialize)]
pub struct Lstm {
    pub input_weights: Tensor,
    pub state_weights: Tensor,
    pub biases: Tensor,
    pub output: Output,
}

impl Lstm {
    /// Weights are drawn uniformly from `±1/sqrt(hidden)`, as in PyTorch.
    /// Biases start at zero, except the forget gate's, which start at 1:
    /// the cell then keeps its contents by default at the start of
    /// training, which helps with long sequences (Jozefowicz et al. 2015).
    pub fn new(features: usize, hidden: usize, output: Output) -> Self {
        let bound = 1.0 / (hidden as Float).sqrt();
        let init =
            |rows| Tensor::param(random_uniform((rows, 4 * hidden), bound));
        let mut biases = Array2::<Float>::zeros((1, 4 * hidden));
        biases.slice_mut(s![.., hidden..2 * hidden]).fill(1.0);
        Self {
            input_weights: init(features),
            state_weights: init(hidden),
            biases: Tensor::param(biases),
            output,
        }
    }

    pub fn forward(&self, inputs: &Tensor) -> Tensor {
        let hidden = self.hidden();
        let x = as_sequence(inputs, self.features());
        let (n, steps) = (x.shape()[0], x.shape()[1]);
        // The input part of all gates for all steps, plus the biases:
        // (batch, steps, 4 hidden).
        let projected = x.linear(&self.input_weights, &self.biases);

        let zeros = || Tensor::new(Array2::<Float>::zeros((n, hidden)));
        let (mut h, mut c) = (zeros(), zeros());
        let mut states = Vec::new();
        for t in 0..steps {
            let gates = projected
                .narrow(1, t..t + 1)
                .reshape(&[n, 4 * hidden])
                .add(&h.matmul(&self.state_weights));
            let ifo = gates.narrow(1, 0..3 * hidden).sigmoid();
            let write = gate(&gates, 3, hidden).tanh();
            c = gate(&ifo, 1, hidden)
                .mul(&c)
                .add(&gate(&ifo, 0, hidden).mul(&write));
            h = gate(&ifo, 2, hidden).mul(&c.tanh());
            if self.output == Output::Sequence {
                states.push(h.clone());
            }
        }
        match self.output {
            Output::Last => h,
            Output::Sequence => Tensor::concat(&states, 1),
        }
    }

    pub fn params(&self) -> Vec<Tensor> {
        vec![
            self.input_weights.clone(),
            self.state_weights.clone(),
            self.biases.clone(),
        ]
    }

    /// Inputs per step.
    pub fn features(&self) -> usize {
        self.input_weights.shape2().0
    }

    /// Size of the state (and of the cell).
    pub fn hidden(&self) -> usize {
        self.state_weights.shape2().0
    }

    /// Output columns for rows of `n_inputs = steps * features`.
    pub fn n_outputs(&self, n_inputs: usize) -> usize {
        self.output
            .n_outputs(n_inputs / self.features(), self.hidden())
    }
}

/// A copy with its own parameters (cloning a [`Tensor`] would share them).
impl Clone for Lstm {
    fn clone(&self) -> Self {
        Self {
            input_weights: self.input_weights.deep_copy(),
            state_weights: self.state_weights.deep_copy(),
            biases: self.biases.deep_copy(),
            output: self.output,
        }
    }
}
