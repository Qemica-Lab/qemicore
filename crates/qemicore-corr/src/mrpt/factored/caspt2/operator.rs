//! The zeroth-order operator `P_SD (F − E_0) P_SD` on the flat vector of
//! amplitudes, and the right-hand side `P_SD H|0⟩`.
//!
//! In the basis of `caspt2/basis.rs` the label-preserving part of `F` is
//! diagonal: a group's function `k` has the denominator
//! `d_k + Σ_a ε_a − Σ_i ε_i`, with `d_k` the template's eigenvalue and the
//! sums over the group's external electrons and holes. The label-changing
//! part connects a group to the groups with one label more or fewer through
//! the tables of `caspt2/coupling.rs`.
//!
//! # Determinism
//!
//! The output is written piece by piece (`caspt2/layout.rs`), each piece by
//! one worker. A piece's element is one serial sum — its diagonal term,
//! then the groups below it in the order of the tables, then the groups
//! above it in the order of the tables and of the added labels — so the
//! product is the same bit for bit on any number of threads.

use qemicore_common::{Result, ctx::Ctx};
use rayon::prelude::*;

use super::super::algebra::{Active, Space};
use super::super::classes::{self, Labels, Shape};
use super::super::problem::Integrals;
use super::Fock;
use super::basis::Contracted;
use super::coupling::Coupling;
use super::layout::{Layout, Piece};
use crate::mrpt::Class;
use crate::mrpt::frame::{dot, internal};

/// Everything the operator is applied from.
pub(super) struct Operator<'a> {
    pub(super) shape: &'a Shape,
    pub(super) layout: &'a Layout,
    pub(super) bases: &'a [Contracted],
    pub(super) fock: &'a Fock,
    couplings: &'a [Coupling],
    /// For each template, the tables in which it is the upper one.
    above: Vec<Vec<usize>>,
    /// For each template, the tables in which it is the lower one.
    below: Vec<Vec<usize>>,
}

/// The labels left when one is removed, and the one removed.
fn remove(labels: [usize; 2], count: usize, paired: bool, slot: usize) -> ([usize; 2], usize) {
    match (count, paired) {
        (2, false) => ([labels[1 - slot]; 2], labels[slot]),
        (2, true) => (labels, labels[0]),
        _ => ([0, 0], labels[0]),
    }
}

/// The labels after `label` is added to a set of `count`.
fn insert(labels: [usize; 2], count: usize, label: usize) -> [usize; 2] {
    if count == 0 {
        [label, label]
    } else {
        [labels[0].min(label), labels[0].max(label)]
    }
}

/// The values a label added to a set of `count` labels may take for the
/// result to have it at `slot`, with the pair one orbital twice or not.
fn additions(
    labels: [usize; 2],
    count: usize,
    paired: bool,
    slot: usize,
    orbitals: usize,
) -> std::ops::Range<usize> {
    let own = labels[0];
    match (count, paired, slot) {
        (0, ..) => 0..orbitals,
        (_, true, _) => own..own + 1,
        (_, false, 0) => 0..own,
        _ => own + 1..orbitals,
    }
}

/// `y += factor · K x` with `K` row-major, `y.len() × x.len()`.
fn forward(matrix: &[f64], factor: f64, x: &[f64], y: &mut [f64]) {
    for (value, row) in y.iter_mut().zip(matrix.chunks(x.len())) {
        *value += factor * dot(row, x);
    }
}

/// `y += factor · Kᵀ x` with `K` row-major, `x.len() × y.len()`.
fn backward(matrix: &[f64], factor: f64, x: &[f64], y: &mut [f64]) {
    for (&component, row) in x.iter().zip(matrix.chunks(y.len())) {
        let scaled = factor * component;
        if scaled != 0.0 {
            for (value, &element) in y.iter_mut().zip(row) {
                *value += scaled * element;
            }
        }
    }
}

impl<'a> Operator<'a> {
    /// Index the tables by template. Without `coupled` the label-changing
    /// part is left out.
    pub(super) fn new(
        shape: &'a Shape,
        layout: &'a Layout,
        bases: &'a [Contracted],
        fock: &'a Fock,
        couplings: &'a [Coupling],
    ) -> Self {
        let mut above = vec![Vec::new(); shape.templates.len()];
        let mut below = vec![Vec::new(); shape.templates.len()];
        for (at, coupling) in couplings.iter().enumerate() {
            above[coupling.upper].push(at);
            below[coupling.lower].push(at);
        }
        Self {
            shape,
            layout,
            bases,
            fock,
            couplings,
            above,
            below,
        }
    }

    /// Orbital-energy cost of a group's holes and external electrons.
    fn shift(&self, class: Class, labels: Labels) -> f64 {
        let mut shift = 0.0;
        for &i in &labels.holes[..class.core_holes()] {
            shift -= self.fock.core_energies[i];
        }
        for &a in &labels.particles[..class.external_electrons()] {
            shift += self.fock.external_energies[a];
        }
        shift
    }

    /// Split a vector into the pieces' stretches.
    fn stretches<'v>(&self, mut vector: &'v mut [f64]) -> Vec<(&Piece, &'v mut [f64])> {
        let mut out = Vec::with_capacity(self.layout.pieces.len());
        for piece in &self.layout.pieces {
            let (head, tail) = vector.split_at_mut(piece.range.len());
            out.push((piece, head));
            vector = tail;
        }
        out
    }

    /// The diagonal denominators: the diagonal of the operator.
    ///
    /// # Errors
    /// Cancellation.
    pub(super) fn diagonal(&self, ctx: &Ctx, out: &mut [f64]) -> Result<()> {
        self.stretches(out)
            .into_par_iter()
            .try_for_each(|(piece, target)| {
                ctx.check_cancelled()?;
                self.layout.each(piece, |labels, template, start| {
                    let shift = self.shift(piece.class, labels);
                    let local = start - piece.range.start;
                    for (value, &own) in
                        target[local..].iter_mut().zip(&self.bases[template].values)
                    {
                        *value = own + shift;
                    }
                    Ok(())
                })
            })
    }

    /// `y = P_SD (F − E_0) P_SD x`, unshifted.
    ///
    /// # Errors
    /// Cancellation, and an internal error when a table names a group the
    /// layout does not hold.
    pub(super) fn apply(&self, ctx: &Ctx, x: &[f64], y: &mut [f64]) -> Result<()> {
        self.stretches(y)
            .into_par_iter()
            .try_for_each(|(piece, target)| self.piece(ctx, piece, x, target))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "a group's diagonal term, its lower and its upper neighbours, in the order summed"
    )]
    fn piece(&self, ctx: &Ctx, piece: &Piece, x: &[f64], target: &mut [f64]) -> Result<()> {
        let class = piece.class;
        let (holes, particles) = (class.core_holes(), class.external_electrons());
        let (core, external) = (self.fock.core, self.fock.external);
        let lost = || internal("a coupling names a group outside the first-order space");
        self.layout.each(piece, |labels, template, start| {
            ctx.check_cancelled()?;
            let kept = self.bases[template].kept;
            let local = start - piece.range.start;
            let out = &mut target[local..local + kept];
            let shift = self.shift(class, labels);
            for ((value, &own), &component) in out
                .iter_mut()
                .zip(&self.bases[template].values)
                .zip(&x[start..start + kept])
            {
                *value = (own + shift) * component;
            }
            let own = &self.shape.templates[template];
            // The groups with one label fewer.
            for &at in &self.above[template] {
                let coupling = &self.couplings[at];
                let (rest_holes, hole) = match coupling.hole {
                    Some(slot) => remove(labels.holes, holes, own.paired_holes, slot),
                    None => (labels.holes, 0),
                };
                let (rest_particles, particle) = match coupling.particle {
                    Some(slot) => remove(labels.particles, particles, own.paired_particles, slot),
                    None => (labels.particles, 0),
                };
                let lower = self.shape.templates[coupling.lower].class;
                let (found, from) = self
                    .layout
                    .locate(
                        lower,
                        Labels {
                            holes: rest_holes,
                            particles: rest_particles,
                        },
                    )
                    .ok_or_else(lost)?;
                if found != coupling.lower {
                    return Err(lost());
                }
                let source = &x[from..from + coupling.columns];
                match (coupling.hole, coupling.particle) {
                    (Some(_), None) => forward(coupling.matrix(hole), 1.0, source, out),
                    (None, Some(_)) => forward(coupling.matrix(particle), 1.0, source, out),
                    _ => {
                        let factor = self.fock.external_core(particle, hole);
                        if factor != 0.0 {
                            forward(coupling.matrix(0), factor, source, out);
                        }
                    }
                }
            }
            // The groups with one label more.
            for &at in &self.below[template] {
                let coupling = &self.couplings[at];
                let upper = &self.shape.templates[coupling.upper];
                let hole_range = coupling.hole.map_or(0..1, |slot| {
                    additions(labels.holes, holes, upper.paired_holes, slot, core)
                });
                let particle_range = coupling.particle.map_or(0..1, |slot| {
                    additions(
                        labels.particles,
                        particles,
                        upper.paired_particles,
                        slot,
                        external,
                    )
                });
                for hole in hole_range {
                    let more_holes = if coupling.hole.is_some() {
                        insert(labels.holes, holes, hole)
                    } else {
                        labels.holes
                    };
                    for particle in particle_range.clone() {
                        let more_particles = if coupling.particle.is_some() {
                            insert(labels.particles, particles, particle)
                        } else {
                            labels.particles
                        };
                        let (found, from) = self
                            .layout
                            .locate(
                                upper.class,
                                Labels {
                                    holes: more_holes,
                                    particles: more_particles,
                                },
                            )
                            .ok_or_else(lost)?;
                        if found != coupling.upper {
                            return Err(lost());
                        }
                        let source = &x[from..from + coupling.rows];
                        match (coupling.hole, coupling.particle) {
                            (Some(_), None) => backward(coupling.matrix(hole), 1.0, source, out),
                            (None, Some(_)) => {
                                backward(coupling.matrix(particle), 1.0, source, out);
                            }
                            _ => {
                                let factor = self.fock.external_core(particle, hole);
                                if factor != 0.0 {
                                    backward(coupling.matrix(0), factor, source, out);
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// Fill `out` with `P_SD H|0⟩` in the kept functions and return, per
    /// piece, the squared norm of `H|0⟩` over the piece's groups before it
    /// is projected.
    ///
    /// # Errors
    /// Cancellation.
    pub(super) fn interaction(
        &self,
        ctx: &Ctx,
        active: &Active,
        spaces: &[Space],
        integrals: &Integrals,
        out: &mut [f64],
    ) -> Result<Vec<f64>> {
        let m = active.orbitals;
        let longest = self.shape.longest();
        let family = self.shape.largest_family();
        self.stretches(out)
            .into_par_iter()
            .map(|(piece, target)| -> Result<f64> {
                let mut coefficients = vec![0.0; family];
                let mut vector = vec![0.0; longest];
                let mut norm = 0.0;
                self.layout.each(piece, |labels, template, start| {
                    ctx.check_cancelled()?;
                    let own = &self.shape.templates[template];
                    for block in &own.blocks {
                        let space = &spaces[block.space];
                        let loaded = &mut coefficients[..space.primitives];
                        classes::fill(piece.class, block, labels, m, integrals, loaded);
                        space.combine(loaded, &mut vector[block.offset..block.offset + space.rank]);
                    }
                    let loaded = &vector[..own.length];
                    norm += dot(loaded, loaded);
                    let basis = &self.bases[template];
                    let local = start - piece.range.start;
                    for (k, value) in target[local..local + basis.kept].iter_mut().enumerate() {
                        *value = dot(basis.vector(k), loaded);
                    }
                    Ok(())
                })?;
                Ok(norm)
            })
            .collect()
    }
}
