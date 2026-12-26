//! SwiGLU MLP block (forward inlined for activation capture).

use super::linear::Linear;

pub(super) struct Mlp {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}