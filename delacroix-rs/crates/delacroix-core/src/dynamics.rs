//! How messages move concepts: Woelfel's Galileo math, straight to the
//! destination [Woelfel & Fink 1980, ch. 8; Saltiel & Woelfel 1975].
//!
//! Each concept has a rest position (where the text puts it), a current
//! position and a mass, on **every** axis of the Galileo space, real and
//! imaginary. Mass is the information already behind a concept (its vector
//! length): heavy concepts resist being moved.
//!
//! **Inertia rule.** A concept of mass `m` that receives messages of force
//! `F_k`, each putting it at `P_k`, ends at the information-weighted average
//! `x' = (m·x + Σ F_k·P_k) / (m + Σ |F_k|)`: one step, no time step, no
//! springs, no settling loop, and no overshoot however many messages arrive
//! together or in what order.
//!
//! **Signature.** Every pull follows the space's signature `g` (+1 real, −1
//! imaginary): toward `P` along the real axes, away from it along the
//! imaginary axes, because moving apart on an imaginary axis *shrinks* the
//! squared distance `Σ_real Δ² − Σ_imaginary Δ²`. That is intended
//! (CLAUDE.md §6). A negative force (a denial) pushes the other way.
//!
//! **Elasticity.** Concepts linked to a moved concept are dragged along by
//! `elasticity · min(max(W_ji, 0), 1)` of its displacement (elastic
//! induction/deduction bonds, pp. 158–159): a link of 1 or more drags
//! rigidly, never harder than the move itself.
//!
//! Messages are staged ([`Dynamics::shift`], [`Dynamics::converge_on`]) and
//! then applied together ([`Dynamics::move_to_destination`]).

use crate::mat::Mat32;
use crate::space::{Coords, Points};
use serde::{Deserialize, Serialize};

/// The state of every concept, on every axis.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Dynamics {
    /// Where the text puts each concept.
    pub rest: Points,
    /// Where each concept is now.
    pub current: Points,
    /// Staged pull of each concept, `Σ F_k · g · (P_k − x)` (same axes as
    /// `current`; zero between messages).
    pub velocity: Coords,
    /// Mass of each concept (+ "remains the same").
    pub mass: Vec<f64>,
    /// Staged `Σ |F_k|` per concept.
    #[serde(skip)]
    weight: Vec<f64>,
    /// Concepts staged as anchors of a pull (not dragged).
    #[serde(skip)]
    held: Vec<bool>,
}

impl Dynamics {
    /// At rest: current = rest, nothing staged.
    pub fn new(rest: Points, mass: Vec<f64>) -> Self {
        let velocity = Coords::zeros(rest.n(), rest.dims());
        Dynamics { current: rest.clone(), rest, velocity, mass, weight: Vec::new(), held: Vec::new() }
    }

    /// Number of concepts.
    pub fn n(&self) -> usize {
        self.current.n()
    }

    /// Number of axes, real and imaginary.
    pub fn dims(&self) -> usize {
        self.current.dims()
    }

    /// Number of real axes (the rest are imaginary).
    pub fn real_dims(&self) -> usize {
        self.current.real_dims
    }

    /// Mass-weighted centre `P = Σ m x / Σ m` of some concepts (eq. 8.4).
    pub fn centre(&self, concepts: &[u32]) -> Vec<f64> {
        let mut p = vec![0.0; self.dims()];
        let total: f64 = concepts.iter().map(|&i| self.mass[i as usize]).sum();
        for &i in concepts {
            let m = self.mass[i as usize] / total;
            for (pk, x) in p.iter_mut().zip(self.current.row(i as usize)) {
                *pk += m * x;
            }
        }
        p
    }

    /// Stage a message of force `force` that puts `movers` at `target`.
    /// `fixed` concepts anchor it: they are not dragged.
    pub fn shift(&mut self, movers: &[u32], target: &[f64], force: f64, fixed: &[u32]) {
        let n = self.n();
        self.weight.resize(n, 0.0);
        self.held.resize(n, false);
        let r = self.real_dims();
        for &i in movers {
            let i = i as usize;
            self.weight[i] += force.abs();
            let x = self.current.row(i).to_vec();
            for (k, (v, (p, xk))) in self.velocity.row_mut(i).iter_mut().zip(target.iter().zip(&x)).enumerate() {
                let g = if k < r { 1.0 } else { -1.0 };
                *v += g * force * (p - xk);
            }
        }
        for &f in fixed {
            self.held[f as usize] = true;
        }
    }

    /// Stage a message that puts the concepts at their own mass-weighted
    /// centre (eq. 8.4). A negative force pushes them apart.
    pub fn converge_on(&mut self, concepts: &[u32], force: f64) {
        if !concepts.is_empty() {
            let p = self.centre(concepts);
            self.shift(concepts, &p, force, &[]);
        }
    }

    /// Move every concept to its destination by the inertia rule, drag the
    /// concepts linked to it, and clear what was staged.
    pub fn move_to_destination(&mut self, w: &Mat32, elasticity: f64) {
        let (n, dims) = (self.n(), self.dims());
        self.weight.resize(n, 0.0);
        self.held.resize(n, false);
        let moved: Vec<usize> = (0..n).filter(|&i| self.weight[i] > 0.0).collect();
        for &i in &moved {
            let share = 1.0 / (self.mass[i].max(0.0) + self.weight[i]);
            self.velocity.row_mut(i).iter_mut().for_each(|v| *v *= share);
        }
        let mut drag = Coords::zeros(n, dims);
        if elasticity > 0.0 && !moved.is_empty() {
            for j in (0..n).filter(|&j| self.weight[j] == 0.0 && !self.held[j]) {
                for &i in &moved {
                    let link = (w.get(j, i) as f64).clamp(0.0, 1.0);
                    if link > 0.0 {
                        for (d, v) in drag.row_mut(j).iter_mut().zip(self.velocity.row(i)) {
                            *d += elasticity * link * v;
                        }
                    }
                }
            }
        }
        for ((x, v), d) in self.current.coords.data.iter_mut().zip(&mut self.velocity.data).zip(&drag.data) {
            *x += *v + d;
            *v = 0.0;
        }
        // Nothing staged is kept: a saved and reloaded state compares equal.
        self.weight.clear();
        self.held.clear();
    }
}
