//! The part of the generalised Fock operator that changes the core and
//! external labels, between the kept functions of two templates.
//!
//! `F_N = Σ_ti f_ti (E_ti + E_it) + Σ_at f_at (E_at + E_ta)
//!      + Σ_ai f_ai (E_ai + E_ia)`.
//! `E_ti` empties one more core orbital, `E_at` fills one more external
//! orbital and `E_ai` does both, so each maps a function of one label set —
//! the **lower** group — into the group with that label added — the
//! **upper** one; `E_it`, `E_ta` and `E_ia` are their adjoints and need no
//! table of their own. Images with three holes or three external electrons,
//! and images in a spin arrangement the upper group has no block for, lie
//! outside the first-order space and are projected away, as are the images
//! of `E_it`, `E_ta` and `E_ia` that land in the active space.
//!
//! A matrix element `⟨Y'_μ|E|Y_k⟩` between kept functions of the two groups
//! depends on the labels only through which of them coincide and how the
//! new label sorts among the old ones — orbitals that take no part are
//! doubly occupied or empty on both sides. So one table per (upper
//! template, label removed) serves every label set.
//!
//! # How a table is built
//!
//! Without a density matrix and without a sign convention between blocks.
//! A kept function of the lower group is a combination of the functions as
//! listed, `Y_k = Σ_ν e_kν E_pq E_rs|0⟩`; so `E Y_k` is a combination of
//! products of *three* excitation operators applied to the reference. Each
//! spin component of such a product is a string of six ladder operators,
//! brought to the canonical form of `factored/classes.rs` — external
//! creators, active operators, core annihilators — by the same routine that
//! builds the functions themselves; its active string is applied to the
//! reference determinant by determinant, and the result is projected on the
//! upper group's kept functions. The upper functions were built the same
//! way, so both sides carry the same convention by construction.

use qemicore_common::{Result, ctx::Ctx};
use rayon::prelude::*;

use super::super::algebra::{Active, Space, Spin};
use super::super::classes::{self, Orbital, Product, Shape, Template};
use super::Fock;
use super::basis::Contracted;
use crate::mrpt::Class;
use crate::mrpt::frame::dot;

/// The table of one way of removing labels from an upper template.
#[derive(Debug)]
pub(super) struct Coupling {
    /// Template of the group with the label.
    pub(super) upper: usize,
    /// Template of the group without it.
    pub(super) lower: usize,
    /// Which of the upper group's holes the lower group lacks: its position
    /// among the upper group's distinct holes.
    pub(super) hole: Option<usize>,
    /// Which of the upper group's external electrons the lower group lacks.
    pub(super) particle: Option<usize>,
    /// Kept functions of the upper template.
    pub(super) rows: usize,
    /// Kept functions of the lower template.
    pub(super) columns: usize,
    /// For one label removed: per value of that label, `Σ_t f_t ⟨Y'|E_t|Y⟩`,
    /// `rows × columns` row-major. For two: the one matrix `⟨Y'|E_ai|Y⟩`,
    /// to be scaled by `f_ai`.
    matrices: Vec<f64>,
}

impl Coupling {
    /// The matrix for a value of the removed label; `0` when two labels
    /// are removed.
    pub(super) fn matrix(&self, label: usize) -> &[f64] {
        let size = self.rows * self.columns;
        &self.matrices[label * size..(label + 1) * size]
    }
}

/// One way of removing labels from an upper template, before its table is
/// built.
#[derive(Debug, Clone, Copy)]
pub(super) struct Planned {
    pub(super) upper: usize,
    pub(super) lower: usize,
    pub(super) hole: Option<usize>,
    pub(super) particle: Option<usize>,
}

/// Every way of removing one hole, one external electron or one of each
/// from a template that leaves a template of the first-order space.
pub(super) fn plan(shape: &Shape) -> Vec<Planned> {
    let mut out = Vec::new();
    for (upper, template) in shape.templates.iter().enumerate() {
        let class = template.class;
        let slots = |count: usize, paired: bool| -> Vec<usize> {
            match (count, paired) {
                (0, _) => Vec::new(),
                (1, _) | (_, true) => vec![0],
                _ => vec![0, 1],
            }
        };
        let holes = slots(class.core_holes(), template.paired_holes);
        let particles = slots(class.external_electrons(), template.paired_particles);
        let mut push = |hole: Option<usize>, particle: Option<usize>| {
            let lower_class = Class::from_counts(
                class.core_holes() - usize::from(hole.is_some()),
                class.external_electrons() - usize::from(particle.is_some()),
            );
            let lower = lower_class.and_then(|lower| {
                shape.template(
                    lower,
                    template.paired_holes && hole.is_none(),
                    template.paired_particles && particle.is_none(),
                )
            });
            if let Some(lower) = lower {
                out.push(Planned {
                    upper,
                    lower,
                    hole,
                    particle,
                });
            }
        };
        for &hole in &holes {
            push(Some(hole), None);
        }
        for &particle in &particles {
            push(None, Some(particle));
        }
        for &hole in &holes {
            for &particle in &particles {
                push(Some(hole), Some(particle));
            }
        }
    }
    out
}

/// Where the labels of a lower group sit among those of the upper one.
fn relabel(removed: Option<usize>, paired: bool) -> [usize; 2] {
    match removed {
        // The lower group has one label fewer: its only label is the upper
        // group's other one, or the same orbital when the upper pair is one
        // orbital twice.
        Some(slot) if !paired => [1 - slot, 1 - slot],
        Some(_) => [0, 0],
        None => [0, 1],
    }
}

/// `⟨Y'_μ|E|Ω_ν⟩` for one listed function of the lower template and every
/// operator of the coupling: `operators × rows`, with one operator per
/// active orbital when a single label is removed and one otherwise.
#[allow(
    clippy::too_many_lines,
    reason = "the operator strings of one product, their images and the projection read in order"
)]
fn images(
    active: &Active,
    spaces: &[Space],
    upper: &Template,
    basis: &Contracted,
    planned: &Planned,
    product: &Product,
) -> Result<Vec<f64>> {
    let m = active.orbitals;
    let holes = relabel(planned.hole, upper.paired_holes);
    let particles = relabel(planned.particle, upper.paired_particles);
    let place = |orbital: Orbital| match orbital {
        Orbital::Hole(slot) => Orbital::Hole(holes[slot.min(1)]),
        Orbital::Particle(slot) => Orbital::Particle(particles[slot.min(1)]),
        Orbital::Active(t) => Orbital::Active(t),
    };
    let operators = if planned.hole.is_some() && planned.particle.is_some() {
        1
    } else {
        m
    };
    let rows = basis.kept;
    let mut out = vec![0.0; operators * rows];
    let mut parts: Vec<Vec<f64>> = upper
        .blocks
        .iter()
        .map(|block| vec![0.0; active.sectors[spaces[block.space].sector].dimension()])
        .collect();
    let mut touched = vec![false; upper.blocks.len()];
    let mut scratch = Vec::new();
    let mut vector = vec![0.0; upper.length];
    for (t, target) in out.chunks_mut(rows.max(1)).enumerate().take(operators) {
        for (part, flag) in parts.iter_mut().zip(&mut touched) {
            if *flag {
                part.fill(0.0);
                *flag = false;
            }
        }
        for own in 0..2 {
            for first in 0..2 {
                for second in 0..2 {
                    let mut ops: Vec<(Orbital, Spin, bool)> = Vec::with_capacity(6);
                    match (planned.hole, planned.particle) {
                        (Some(hole), None) => {
                            ops.push((Orbital::Active(t), own, true));
                            ops.push((Orbital::Hole(hole), own, false));
                        }
                        (None, Some(particle)) => {
                            ops.push((Orbital::Particle(particle), own, true));
                            ops.push((Orbital::Active(t), own, false));
                        }
                        (Some(hole), Some(particle)) => {
                            ops.push((Orbital::Particle(particle), own, true));
                            ops.push((Orbital::Hole(hole), own, false));
                        }
                        (None, None) => {}
                    }
                    if let Some((p, q)) = product.left {
                        ops.push((place(p), first, true));
                        ops.push((place(q), first, false));
                    } else if first != 0 {
                        continue;
                    }
                    let (r, s) = product.right;
                    ops.push((place(r), second, true));
                    ops.push((place(s), second, false));
                    let Some((hole_spins, particle_spins, sign, string)) =
                        classes::canonical(&ops)?
                    else {
                        continue;
                    };
                    // A spin arrangement the upper group has no block for is
                    // outside the first-order space.
                    let Some(at) = upper.blocks.iter().position(|block| {
                        block.hole_spins == hole_spins && block.particle_spins == particle_spins
                    }) else {
                        continue;
                    };
                    let sector = spaces[upper.blocks[at].space].sector;
                    scratch.clear();
                    scratch.resize(parts[at].len(), 0.0);
                    active.apply(&string, sector, &mut scratch)?;
                    for (value, &x) in parts[at].iter_mut().zip(&scratch) {
                        *value += sign * x;
                    }
                    touched[at] = true;
                }
            }
        }
        if !touched.iter().any(|&flag| flag) {
            continue;
        }
        vector.fill(0.0);
        for ((block, part), _) in upper
            .blocks
            .iter()
            .zip(&parts)
            .zip(&touched)
            .filter(|&(_, &flag)| flag)
        {
            let space = &spaces[block.space];
            space.project(
                part,
                1.0,
                &mut vector[block.offset..block.offset + space.rank],
            );
        }
        for (k, value) in target.iter_mut().enumerate() {
            *value = dot(basis.vector(k), &vector);
        }
    }
    Ok(out)
}

/// Build every table.
///
/// # Errors
/// Cancellation, and an internal error when an operator string cannot be
/// brought to the canonical form or leaves its sector.
pub(super) fn build(
    ctx: &Ctx,
    shape: &Shape,
    active: &Active,
    spaces: &[Space],
    bases: &[Contracted],
    fock: &Fock,
) -> Result<Vec<Coupling>> {
    let m = active.orbitals;
    let empty = active.sector.alpha + active.sector.beta == 0;
    let mut out = Vec::new();
    for planned in plan(shape) {
        ctx.check_cancelled()?;
        let (upper, lower) = (
            &shape.templates[planned.upper],
            &shape.templates[planned.lower],
        );
        let (above, below) = (&bases[planned.upper], &bases[planned.lower]);
        let (rows, columns) = (above.kept, below.kept);
        if rows == 0 || columns == 0 {
            continue;
        }
        let list = classes::products(lower, m, empty);
        // One listed function per worker; each returns its own column of
        // every operator's table.
        let listed: Vec<Vec<f64>> = below
            .sources
            .par_iter()
            .map(|&at| -> Result<Vec<f64>> {
                ctx.check_cancelled()?;
                images(active, spaces, upper, above, &planned, &list[at])
            })
            .collect::<Result<_>>()?;
        let double = planned.hole.is_some() && planned.particle.is_some();
        let operators = if double { 1 } else { m };
        // `⟨Y'_μ|E_t|Y_k⟩ = Σ_ν e_kν ⟨Y'_μ|E_t|Ω_ν⟩`, `operators × rows ×
        // columns`.
        let size = rows * columns;
        let mut elements = vec![0.0; operators * size];
        let sources = below.sources.len();
        for (t, table) in elements.chunks_mut(size).enumerate() {
            ctx.check_cancelled()?;
            for (nu, column) in listed.iter().enumerate() {
                let image = &column[t * rows..(t + 1) * rows];
                for k in 0..columns {
                    let factor = below.expansion[k * sources + nu];
                    if factor != 0.0 {
                        for (mu, &value) in image.iter().enumerate() {
                            table[mu * columns + k] += factor * value;
                        }
                    }
                }
            }
        }
        drop(listed);
        let matrices = if double {
            elements
        } else {
            let (labels, element): (usize, &dyn Fn(usize, usize) -> f64) = if planned.hole.is_some()
            {
                (fock.core, &|label, t| fock.active_core(t, label))
            } else {
                (fock.external, &|label, t| fock.external_active(label, t))
            };
            let mut contracted = vec![0.0; labels * size];
            for (label, matrix) in contracted.chunks_mut(size).enumerate() {
                ctx.check_cancelled()?;
                for (t, table) in elements.chunks(size).enumerate() {
                    let factor = element(label, t);
                    if factor != 0.0 {
                        for (value, &x) in matrix.iter_mut().zip(table) {
                            *value += factor * x;
                        }
                    }
                }
            }
            contracted
        };
        out.push(Coupling {
            upper: planned.upper,
            lower: planned.lower,
            hole: planned.hole,
            particle: planned.particle,
            rows,
            columns,
            matrices,
        });
    }
    Ok(out)
}
