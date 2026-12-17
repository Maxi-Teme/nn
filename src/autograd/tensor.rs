//! The [`Tensor`] type and the backward pass.

use crate::Float;
use std::cell::{Cell, Ref, RefCell, RefMut};
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use ndarray::Array2;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::ops::Op;

/// A matrix that remembers how it was computed, so gradients can flow back
/// through it.
///
/// A `Tensor` is a cheap handle (a reference-counted pointer) to a node of
/// the computation graph. Cloning it does **not** copy the data: both
/// handles point to the same node. That is what lets a layer keep its
/// weights as `Tensor`s and an optimizer update them in place.
///
/// There are three kinds of tensors:
///
/// - **Parameters** ([`Tensor::param`]): leaves that require a gradient.
///   Weights and biases. After [`Tensor::backward`] they hold their
///   gradient.
/// - **Constants** ([`Tensor::new`]): leaves without a gradient. Inputs,
///   labels and masks.
/// - **Results** of operations such as [`Tensor::matmul`]. They require a
///   gradient if any of their inputs does, and remember the operation and
///   its inputs so the backward pass can reach those inputs.
#[derive(Clone)]
pub struct Tensor(Rc<Node>);

struct Node {
    /// The forward value. In a `RefCell` so an optimizer can change a
    /// parameter in place while layers keep handles to it.
    value: RefCell<Array2<Float>>,
    /// `d loss / d value`, filled in by the backward pass. Same shape as
    /// `value`.
    grad: RefCell<Option<Array2<Float>>>,
    /// The operation that produced this node, holding handles to its inputs.
    /// [`Op::Leaf`] for parameters and constants.
    op: Op,
    requires_grad: bool,
}

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Runs `f` without recording a graph.
///
/// Inside `f`, operations still compute their values but do not keep
/// handles to their inputs, so no gradient can flow and no memory is held
/// for a backward pass. Use it for inference and evaluation.
///
/// ```
/// use ndarray::array;
/// use nn::autograd::{Tensor, no_grad};
///
/// let w = Tensor::param(array![[2.0]]);
/// let y = no_grad(|| w.scale(3.0));
/// assert!(!y.requires_grad());
/// ```
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R {
    /// Restores the previous setting even if `f` panics.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|enabled| enabled.set(self.0));
        }
    }

    let _restore = Restore(GRAD_ENABLED.with(|enabled| enabled.replace(false)));
    f()
}

/// Whether operations currently record a graph (false inside [`no_grad`]).
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|enabled| enabled.get())
}

impl Tensor {
    /// A constant: a leaf that never gets a gradient.
    pub fn new(value: Array2<Float>) -> Self {
        Self::leaf(value, false)
    }

    /// A parameter: a leaf whose gradient is computed by
    /// [`backward`](Self::backward).
    pub fn param(value: Array2<Float>) -> Self {
        Self::leaf(value, true)
    }

    /// A 1x1 constant.
    pub fn scalar(value: Float) -> Self {
        Self::new(Array2::from_elem((1, 1), value))
    }

    fn leaf(value: Array2<Float>, requires_grad: bool) -> Self {
        Self(Rc::new(Node {
            value: RefCell::new(value),
            grad: RefCell::new(None),
            op: Op::Leaf,
            requires_grad,
        }))
    }

    /// Wraps the result of an operation. Called by every op in `ops.rs`.
    ///
    /// The op (and with it the handles to its inputs) is only kept if a
    /// gradient can flow through it: some input requires a gradient and we
    /// are not inside [`no_grad`]. Otherwise the result is a plain constant
    /// and the inputs can be freed.
    pub(super) fn from_op(value: Array2<Float>, op: Op) -> Self {
        let requires_grad = is_grad_enabled()
            && op.inputs().iter().any(|input| input.requires_grad());
        let op = if requires_grad { op } else { Op::Leaf };

        Self(Rc::new(Node {
            value: RefCell::new(value),
            grad: RefCell::new(None),
            op,
            requires_grad,
        }))
    }

    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    /// True for parameters and constants, false for results of operations
    /// that are part of a graph.
    pub fn is_leaf(&self) -> bool {
        matches!(self.0.op, Op::Leaf)
    }

    /// Borrows the value.
    ///
    /// # Panics
    ///
    /// Panics if the value is currently borrowed mutably via
    /// [`value_mut`](Self::value_mut).
    pub fn value(&self) -> Ref<'_, Array2<Float>> {
        self.0.value.borrow()
    }

    /// Borrows the value mutably, for optimizers and initialization.
    ///
    /// Changing the value of a tensor that is part of a recorded graph makes
    /// that graph's gradients wrong, so only do this between training steps.
    pub fn value_mut(&self) -> RefMut<'_, Array2<Float>> {
        self.0.value.borrow_mut()
    }

    /// `(rows, columns)`.
    pub fn shape(&self) -> (usize, usize) {
        self.value().dim()
    }

    /// The single entry of a 1x1 tensor, such as a loss.
    ///
    /// # Panics
    ///
    /// Panics if the tensor is not 1x1.
    pub fn item(&self) -> Float {
        let value = self.value();
        assert_eq!(value.dim(), (1, 1), "item() needs a 1x1 tensor");
        value[(0, 0)]
    }

    /// The gradient from the last [`backward`](Self::backward), if any.
    ///
    /// Only leaves keep their gradient. Intermediate results drop theirs
    /// during the backward pass to save memory.
    pub fn grad(&self) -> Option<Ref<'_, Array2<Float>>> {
        Ref::filter_map(self.0.grad.borrow(), Option::as_ref).ok()
    }

    /// Clears the gradient. Gradients of leaves add up over several
    /// [`backward`](Self::backward) calls, so call this on every parameter
    /// before each training step.
    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }

    /// Multiplies the gradient by `factor`, if there is one. Used by
    /// gradient clipping.
    pub fn scale_grad(&self, factor: Float) {
        if let Some(grad) = self.0.grad.borrow_mut().as_mut() {
            *grad *= factor;
        }
    }

    /// A constant with a copy of the current value, cut off from the graph.
    pub fn detach(&self) -> Self {
        Self::new(self.value().clone())
    }

    /// A new parameter with a copy of the value. Unlike `clone`, which
    /// returns another handle to the same node, the copy can be trained
    /// independently.
    pub fn deep_copy(&self) -> Self {
        Self::leaf(self.value().clone(), self.requires_grad())
    }

    /// True if both handles point to the same node.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    /// Computes `d self / d leaf` for every leaf that requires a gradient
    /// and adds it to that leaf's [`grad`](Self::grad).
    ///
    /// `self` must be a 1x1 tensor, typically a loss.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not 1x1 or does not require a gradient (nothing
    /// it was computed from is a parameter, or it was built in
    /// [`no_grad`]).
    pub fn backward(&self) {
        assert_eq!(
            self.shape(),
            (1, 1),
            "backward() needs a 1x1 tensor such as a loss; use \
             backward_with() for other shapes"
        );
        self.backward_with(Array2::ones((1, 1)));
    }

    /// Like [`backward`](Self::backward), for a tensor of any shape:
    /// `seed` is the gradient of some scalar with respect to `self`.
    ///
    /// # Panics
    ///
    /// Panics if `seed` does not have the shape of `self`, or if `self` does
    /// not require a gradient.
    pub fn backward_with(&self, seed: Array2<Float>) {
        assert_eq!(seed.dim(), self.shape(), "seed must match the shape");
        assert!(
            self.requires_grad(),
            "backward() on a tensor that does not require a gradient: no \
             parameter was involved, or it was computed inside no_grad()"
        );

        // Sorted so that every node comes after all of its inputs. Walking
        // it backwards therefore visits a node only after every node that
        // used it has passed its gradient on: the node's gradient is
        // complete when we get to it.
        let order = self.topological_order();

        // A second backward over the same graph must not add to stale
        // intermediate gradients.
        for tensor in &order {
            if !tensor.is_leaf() {
                tensor.zero_grad();
            }
        }

        self.accumulate_grad(seed);

        for tensor in order.iter().rev() {
            if tensor.is_leaf() {
                continue;
            }
            // Take the gradient out: intermediate gradients are not needed
            // once they have been passed to the inputs.
            let Some(grad) = tensor.0.grad.borrow_mut().take() else {
                continue;
            };
            let value = tensor.value();
            // The chain rule for one node.
            for update in tensor.0.op.backward(&grad, &value) {
                match update.region {
                    None => update.input.accumulate_grad(update.grad),
                    Some((rows, cols)) => update.input.accumulate_grad_region(
                        rows,
                        cols,
                        &update.grad,
                    ),
                }
            }
        }
    }

    /// Adds `grad` to this tensor's gradient. A tensor used twice (as in
    /// `x * x`) receives a contribution from each use, and the sum is its
    /// gradient: that is the multivariable chain rule.
    fn accumulate_grad(&self, grad: Array2<Float>) {
        debug_assert_eq!(grad.dim(), self.shape(), "gradient shape mismatch");
        let mut slot = self.0.grad.borrow_mut();
        match slot.as_mut() {
            Some(existing) => *existing += &grad,
            None => *slot = Some(grad),
        }
    }

    /// Adds `grad` to the block `rows x cols` of this tensor's gradient.
    fn accumulate_grad_region(
        &self,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        grad: &Array2<Float>,
    ) {
        let shape = self.shape();
        let mut slot = self.0.grad.borrow_mut();
        let full = slot.get_or_insert_with(|| Array2::zeros(shape));
        let mut block = full.slice_mut(ndarray::s![rows, cols]);
        block += grad;
    }

    /// Every tensor that `self` depends on and that requires a gradient,
    /// including `self`, each before the tensors computed from it.
    ///
    /// An iterative depth-first search, so deep graphs cannot overflow the
    /// stack.
    fn topological_order(&self) -> Vec<Tensor> {
        let mut order = Vec::new();
        let mut visited = HashSet::new();
        // `(tensor, inputs_done)`: a tensor is pushed twice, first to visit
        // its inputs, then (with `true`) to be emitted after them.
        let mut stack = vec![(self.clone(), false)];

        while let Some((tensor, inputs_done)) = stack.pop() {
            if inputs_done {
                order.push(tensor);
                continue;
            }
            if !visited.insert(tensor.id()) {
                continue;
            }
            stack.push((tensor.clone(), true));
            for input in tensor.0.op.inputs() {
                if input.requires_grad() && !visited.contains(&input.id()) {
                    stack.push((input.clone(), false));
                }
            }
        }

        order
    }

    /// Address of the node, unique while the node is alive.
    fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }
}

/// Frees a graph without recursion.
///
/// Dropping a node drops its op, which drops the handles to its inputs,
/// which may drop those nodes, and so on. Done naively that recursion is as
/// deep as the graph and can overflow the stack for long chains. Instead,
/// the inputs are moved to a list and freed one by one.
impl Drop for Node {
    fn drop(&mut self) {
        let mut pending =
            std::mem::replace(&mut self.op, Op::Leaf).into_inputs();
        while let Some(tensor) = pending.pop() {
            // Only the last handle frees the node; take its inputs first so
            // its own drop has nothing left to recurse into.
            if let Ok(mut node) = Rc::try_unwrap(tensor.0) {
                pending.extend(
                    std::mem::replace(&mut node.op, Op::Leaf).into_inputs(),
                );
            }
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("op", &self.0.op.name())
            .field("requires_grad", &self.requires_grad())
            .field("value", &*self.value())
            .finish()
    }
}

/// A tensor is saved as its value only.
impl Serialize for Tensor {
    fn serialize<S: Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        self.value().serialize(serializer)
    }
}

/// A loaded tensor is always a parameter: models only save their
/// parameters.
impl<'de> Deserialize<'de> for Tensor {
    fn deserialize<D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Self, D::Error> {
        Array2::deserialize(deserializer).map(Tensor::param)
    }
}
