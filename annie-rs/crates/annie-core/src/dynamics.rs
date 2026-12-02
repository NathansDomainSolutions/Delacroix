//! Concepts as masses on springs [Woelfel & Fink 1980, pp. 149–159].
//!
//! Each concept has a rest position (where the text puts it), a current
//! position, a velocity and a mass, on **every** axis of the Galileo space,
//! real and imaginary. Messages give impulses; the system then settles as a
//! damped oscillator `m·a + C·v + K·g·(x − rest) = 0` (eq. 8.10, p. 159).
//! Heavy concepts resist being moved: mass is memory.
//!
//! Forces follow the space's signature `g` (+1 real, −1 imaginary): a force
//! that pulls toward a point along the real axes pushes away from it along
//! the imaginary axes, because moving apart on an imaginary axis *shrinks*
//! the squared distance `Σ_real Δ² − Σ_imaginary Δ²`. That is intended
//! (CLAUDE.md §6): it is the instability that lets concepts split into
//! groups. Nothing here damps it out except the damping `C`.

use crate::mat::Mat32;
use crate::space::{Coords, Points};
use serde::{Deserialize, Serialize};

/// The physical state of every concept, on every axis.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Dynamics {
    /// Where the text puts each concept.
    pub rest: Points,
    /// Where each concept is now.
    pub current: Points,
    /// Velocity of each concept (same axes as `current`).
    pub velocity: Coords,
    /// Mass of each concept (+ "remains the same").
    pub mass: Vec<f64>,
}

impl Dynamics {
    /// At rest: current = rest, no velocity.
    pub fn new(rest: Points, mass: Vec<f64>) -> Self {
        let velocity = Coords::zeros(rest.n(), rest.dims());
        Dynamics { current: rest.clone(), rest, velocity, mass }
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

    /// Give impulses `Δv_i` to the implicated concepts. Every other concept
    /// `j` (except `fixed` ones) is dragged by
    /// `elasticity · Σ_i min(max(W_ji, 0), 1) · Δv_i` (elastic
    /// induction/deduction bonds, pp. 158–159): a link of 1 or more drags
    /// rigidly, never harder than the push itself.
    pub fn kick(&mut self, impulses: &[(u32, Vec<f64>)], fixed: &[u32], w: &Mat32, elasticity: f64) {
        let dims = self.dims();
        let implicated = |j: u32| impulses.iter().any(|(i, _)| *i == j) || fixed.contains(&j);
        if elasticity > 0.0 {
            for j in 0..self.n() as u32 {
                if implicated(j) {
                    continue;
                }
                let mut drag = vec![0.0; dims];
                for (i, dv) in impulses {
                    let link = (w.get(j as usize, *i as usize) as f64).clamp(0.0, 1.0);
                    if link > 0.0 {
                        for (d, v) in drag.iter_mut().zip(dv) {
                            *d += elasticity * link * v;
                        }
                    }
                }
                for (v, d) in self.velocity.row_mut(j as usize).iter_mut().zip(&drag) {
                    *v += d;
                }
            }
        }
        for (i, dv) in impulses {
            for (v, d) in self.velocity.row_mut(*i as usize).iter_mut().zip(dv) {
                *v += d;
            }
        }
    }

    /// Converge the concepts on their mass-weighted centre:
    /// `Δv_i = force · g · (P − x_i) / m_i`. A negative force pushes them apart.
    pub fn converge(&mut self, concepts: &[u32], force: f64, w: &Mat32, elasticity: f64) {
        if concepts.is_empty() {
            return;
        }
        let p = self.centre(concepts);
        self.pull(concepts, &p, force, &[], w, elasticity);
    }

    /// Pull `movers` toward a target point with the signature: toward it on
    /// the real axes, away from it on the imaginary axes, so the signed
    /// squared distance to the target shrinks. `fixed` concepts are not dragged.
    pub fn pull(&mut self, movers: &[u32], target: &[f64], force: f64, fixed: &[u32], w: &Mat32, elasticity: f64) {
        let g: Vec<f64> = (0..self.dims()).map(|k| self.current.sign(k)).collect();
        let impulses: Vec<(u32, Vec<f64>)> = movers
            .iter()
            .map(|&i| {
                let m = self.mass[i as usize];
                let dv = target
                    .iter()
                    .zip(self.current.row(i as usize))
                    .zip(&g)
                    .map(|((p, x), gk)| gk * force * (p - x) / m)
                    .collect();
                (i, dv)
            })
            .collect();
        self.kick(&impulses, fixed, w, elasticity);
    }

    /// Woelfel's destination in one step, no springs and no time step: the
    /// inertia rule of Saltiel & Woelfel (1975). A concept of mass `m` (the
    /// information already behind it) that receives a message of force `F`
    /// ends at the information-weighted average of where it was and where
    /// the message puts it, `x' = (m·x + F·P)/(m + F)`, so it moves the share
    /// `F/(m + F)` of the way: heavy concepts barely move, light ones move
    /// most of the way, and none overshoots.
    ///
    /// The share is applied axis by axis with the signature `g`, as every
    /// force here is (CLAUDE.md §6): toward `P` on real axes, away from it on
    /// imaginary axes, so the signed squared distance to `P` shrinks. A
    /// negative force (a denial) pushes the other way. The displacements are
    /// staged as impulses (so elastic dragging of linked concepts works as in
    /// [`Dynamics::kick`]); [`Dynamics::move_to_destination`] applies them.
    pub fn shift(&mut self, movers: &[u32], target: &[f64], force: f64, fixed: &[u32], w: &Mat32, elasticity: f64) {
        let g: Vec<f64> = (0..self.dims()).map(|k| self.current.sign(k)).collect();
        let impulses: Vec<(u32, Vec<f64>)> = movers
            .iter()
            .map(|&i| {
                let m = self.mass[i as usize].max(0.0);
                let share = if m + force.abs() > 0.0 { force / (m + force.abs()) } else { 0.0 };
                let dx = target
                    .iter()
                    .zip(self.current.row(i as usize))
                    .zip(&g)
                    .map(|((p, x), gk)| gk * share * (p - x))
                    .collect();
                (i, dx)
            })
            .collect();
        self.kick(&impulses, fixed, w, elasticity);
    }

    /// [`Dynamics::shift`] toward the concepts' own mass-weighted centre
    /// (eq. 8.4). A negative force pushes them apart.
    pub fn converge_on(&mut self, concepts: &[u32], force: f64, w: &Mat32, elasticity: f64) {
        if concepts.is_empty() {
            return;
        }
        let p = self.centre(concepts);
        self.shift(concepts, &p, force, &[], w, elasticity);
    }

    /// Move every concept by its staged displacement and clear it.
    pub fn move_to_destination(&mut self) {
        for (x, v) in self.current.coords.data.iter_mut().zip(&mut self.velocity.data) {
            *x += *v;
            *v = 0.0;
        }
    }

    /// Semi-implicit Euler steps of `m·a + C·v + K·g·(x − rest) = 0`:
    /// `v += dt · (−K·g·(x − rest) − C v) / m`, then `x += dt · v`. Along a
    /// real axis the spring pulls back to rest; along an imaginary axis it
    /// pushes away (the signature), and only the damping slows that.
    pub fn settle(&mut self, steps: usize, dt: f64, damping: f64, stiffness: f64) {
        let r = self.real_dims();
        for _ in 0..steps {
            for i in 0..self.n() {
                let m = self.mass[i];
                let (x, rest) = (self.current.row(i).to_vec(), self.rest.row(i));
                let v = self.velocity.row_mut(i);
                for k in 0..v.len() {
                    let g = if k < r { 1.0 } else { -1.0 };
                    v[k] += dt * (-stiffness * g * (x[k] - rest[k]) - damping * v[k]) / m;
                }
                let v = v.to_vec();
                for (xk, vk) in self.current.row_mut(i).iter_mut().zip(v) {
                    *xk += dt * vk;
                }
            }
        }
    }
}
