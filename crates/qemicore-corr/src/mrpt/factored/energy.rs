//! The three contractions, group by group, from the templates.
//!
//! One group is one set of core and external labels. Its part of `H|0⟩` is
//! loaded block by block as coefficients over the block's primitives and
//! turned into an explicit vector in the block's orthonormal basis; from
//! there the three energies are the frame's, on vectors a few numbers long:
//!
//! - strongly contracted: `−N/(xᵀ(H_act − E)x / N + Δε)` with `N = xᵀx`;
//! - uncontracted: each block resolved on the eigenvectors of its sector;
//! - partially contracted: `x` resolved on the template's eigenfunctions.
//!
//! `Δε` is the orbital-energy cost of the group's holes and external
//! electrons, the only place the labels enter besides the integrals.
//!
//! # Determinism
//!
//! Work is split by class and first label, a split that does not depend on
//! the thread pool. Each piece sums its groups serially in a fixed order
//! and the pieces are added serially in theirs, so every number is the same
//! bit for bit on any number of threads.
//!
//! The squared norm of `H|0⟩` outside the active space, which the coupling
//! floor is relative to, is a sum over all groups and has to be known
//! before any group is judged against it; it is taken in a first pass over
//! the groups.

use qemicore_common::{Result, ctx::Ctx};
use rayon::prelude::*;

use super::super::frame::{dot, numeric, spectral};
use super::super::nevpt2::{Settings, Variant};
use super::super::{COUPLING_FLOOR, Class};
use super::algebra::{Active, Space};
use super::classes::{self, Labels, Partial, Shape, Template};
use super::problem::Problem;

/// Everything a group is evaluated from.
pub(super) struct Tables<'a> {
    pub(super) shape: &'a Shape,
    pub(super) problem: &'a Problem,
    pub(super) active: &'a Active,
    pub(super) spaces: &'a [Space],
    /// One entry per template when the partially contracted energy was
    /// requested, and empty otherwise.
    pub(super) partials: &'a [Partial],
    pub(super) settings: &'a Settings,
}

/// Energy, first-order norm and smallest denominator, summed over groups.
#[derive(Debug, Clone, Copy)]
struct Sum {
    energy: f64,
    weight: f64,
    smallest: f64,
}

impl Sum {
    const EMPTY: Self = Self {
        energy: 0.0,
        weight: 0.0,
        smallest: f64::INFINITY,
    };

    fn add(&mut self, [energy, smallest, weight]: [f64; 3]) {
        self.energy += energy;
        self.weight += weight;
        self.smallest = self.smallest.min(smallest);
    }
}

/// What one piece of work contributes.
#[derive(Debug, Clone, Copy)]
struct Tally {
    strong: Sum,
    partial: Sum,
    full: Sum,
    /// Groups with a nonzero perturber.
    perturbers: usize,
}

/// Buffers one worker reuses across its groups.
struct Scratch {
    coefficients: Vec<f64>,
    vector: Vec<f64>,
    image: Vec<f64>,
    projections: Vec<f64>,
}

/// The three energies with what is counted beside them.
pub(super) struct Energies {
    pub(super) strong: Variant,
    pub(super) partial: Option<Variant>,
    pub(super) full: Option<Variant>,
    pub(super) perturbers: usize,
}

/// Call `visit` with every group of `class` whose first label is `outer`.
fn each_group(
    class: Class,
    outer: usize,
    core: usize,
    external: usize,
    mut visit: impl FnMut(Labels) -> Result<()>,
) -> Result<()> {
    let labels = |i: usize, j: usize, a: usize, b: usize| Labels {
        holes: [i, j],
        particles: [a, b],
    };
    match class {
        Class::TwoCoreTwoExternal => {
            for b in outer..external {
                for i in 0..core {
                    for j in i..core {
                        visit(labels(i, j, outer, b))?;
                    }
                }
            }
        }
        Class::CoreTwoExternal => {
            for b in outer..external {
                for i in 0..core {
                    visit(labels(i, i, outer, b))?;
                }
            }
        }
        Class::TwoCoreExternal => {
            for i in 0..core {
                for j in i..core {
                    visit(labels(i, j, outer, outer))?;
                }
            }
        }
        Class::TwoExternal => {
            for b in outer..external {
                visit(labels(0, 0, outer, b))?;
            }
        }
        Class::TwoCore => {
            for j in outer..core {
                visit(labels(outer, j, 0, 0))?;
            }
        }
        Class::CoreExternal => {
            for i in 0..core {
                visit(labels(i, i, outer, outer))?;
            }
        }
        Class::External => visit(labels(0, 0, outer, outer))?,
        Class::Core => visit(labels(outer, outer, 0, 0))?,
    }
    Ok(())
}

impl Tables<'_> {
    fn scratch(&self) -> Scratch {
        let length = self.shape.longest();
        Scratch {
            coefficients: vec![0.0; self.shape.largest_family()],
            vector: vec![0.0; length],
            image: vec![0.0; length],
            projections: vec![0.0; self.shape.largest_sector().max(length)],
        }
    }

    /// The template of a group, when its class has any block.
    fn template(&self, class: Class, labels: Labels) -> Option<usize> {
        self.shape.template(
            class,
            class.core_holes() == 2 && labels.holes[0] == labels.holes[1],
            class.external_electrons() == 2 && labels.particles[0] == labels.particles[1],
        )
    }

    /// Load a group's part of `H|0⟩` into `scratch.vector` and return its
    /// squared norm.
    fn load(&self, template: &Template, labels: Labels, scratch: &mut Scratch) -> f64 {
        let m = self.active.orbitals;
        for block in &template.blocks {
            let space = &self.spaces[block.space];
            let coefficients = &mut scratch.coefficients[..space.primitives];
            classes::fill(
                template.class,
                block,
                labels,
                m,
                &self.problem.integrals,
                coefficients,
            );
            space.combine(
                coefficients,
                &mut scratch.vector[block.offset..block.offset + space.rank],
            );
        }
        let vector = &scratch.vector[..template.length];
        dot(vector, vector)
    }

    /// Orbital-energy cost of a group's holes and external electrons.
    fn shift(&self, class: Class, labels: Labels) -> f64 {
        let mut shift = 0.0;
        for &i in &labels.holes[..class.core_holes()] {
            shift -= self.problem.core_energies[i];
        }
        for &a in &labels.particles[..class.external_electrons()] {
            shift += self.problem.external_energies[a];
        }
        shift
    }

    /// Squared norm of the part of `H|0⟩` one piece of work holds.
    fn norm(&self, ctx: &Ctx, class: Class, outer: usize) -> Result<f64> {
        let layout = &self.shape.layout;
        let mut scratch = self.scratch();
        let mut total = 0.0;
        each_group(
            class,
            outer,
            layout.core - layout.frozen,
            layout.external,
            |labels| {
                ctx.check_cancelled()?;
                if let Some(at) = self.template(class, labels) {
                    total += self.load(&self.shape.templates[at], labels, &mut scratch);
                }
                Ok(())
            },
        )?;
        Ok(total)
    }

    /// The strongly contracted term of the group loaded in `scratch`.
    fn strong(
        &self,
        template: &Template,
        norm: f64,
        shift: f64,
        floor: f64,
        scratch: &mut Scratch,
    ) -> Result<[f64; 3]> {
        let length = template.length;
        scratch.image[..length].fill(0.0);
        for block in &template.blocks {
            let space = &self.spaces[block.space];
            let range = block.offset..block.offset + space.rank;
            space.excite(
                self.active,
                &scratch.vector[range.clone()],
                &mut scratch.image[range],
            );
        }
        let expectation = dot(&scratch.vector[..length], &scratch.image[..length]);
        let gap = expectation / norm + shift;
        if !gap.is_finite() || !norm.is_finite() {
            return Err(numeric(
                "corr/mrpt/nevpt2",
                "nonfinite perturber norm or energy".into(),
            ));
        }
        if gap <= 0.0 {
            return Err(numeric(
                "corr/mrpt/nevpt2",
                format!(
                    "a strongly contracted {} perturber lies {:.3e} Eh below the reference in \
                     the Dyall Hamiltonian, so the second-order energy is not defined",
                    template.class.label(),
                    -gap
                ),
            ));
        }
        // A perturber carrying no more than roundoff of `H|0⟩` has an energy
        // but no say in the smallest denominator.
        let coupled = norm > floor;
        Ok([
            -norm / gap,
            if coupled { gap } else { f64::INFINITY },
            norm / (gap * gap),
        ])
    }

    /// The uncontracted term of the group loaded in `scratch`, or `None`
    /// when every block is empty.
    fn full(
        &self,
        template: &Template,
        shift: f64,
        interaction: f64,
        scratch: &mut Scratch,
    ) -> Result<Option<[f64; 3]>> {
        let mut out: Option<[f64; 3]> = None;
        let origin = shift - self.active.energy;
        for block in &template.blocks {
            let space = &self.spaces[block.space];
            let part = &scratch.vector[block.offset..block.offset + space.rank];
            if part.iter().all(|&x| x == 0.0) {
                continue;
            }
            let values = &self.active.spectra[space.sector].0;
            let projections = &mut scratch.projections[..values.len()];
            space.resolve(self.active, part, projections);
            let term = spectral(
                values,
                origin,
                projections,
                interaction,
                "uncontracted NEVPT2",
            )?;
            let sum = out.get_or_insert([0.0, f64::INFINITY, 0.0]);
            sum[0] += term[0];
            sum[1] = sum[1].min(term[1]);
            sum[2] += term[2];
        }
        Ok(out)
    }

    /// The partially contracted term of the group loaded in `scratch`, or
    /// `None` when no contracted function is kept.
    fn partial(
        template: &Template,
        partial: &Partial,
        shift: f64,
        interaction: f64,
        scratch: &mut Scratch,
    ) -> Result<Option<[f64; 3]>> {
        if partial.kept == 0 {
            return Ok(None);
        }
        let length = template.length;
        let vector = &scratch.vector[..length];
        let projections = &mut scratch.projections[..partial.kept];
        for (value, row) in projections.iter_mut().zip(partial.vectors.chunks(length)) {
            *value = dot(row, vector);
        }
        spectral(
            &partial.values,
            shift,
            projections,
            interaction,
            "partially contracted NEVPT2",
        )
        .map(Some)
    }

    /// Every group of one piece of work.
    fn tally(&self, ctx: &Ctx, class: Class, outer: usize, interaction: f64) -> Result<Tally> {
        let layout = &self.shape.layout;
        let floor = COUPLING_FLOOR * interaction;
        let mut scratch = self.scratch();
        let mut tally = Tally {
            strong: Sum::EMPTY,
            partial: Sum::EMPTY,
            full: Sum::EMPTY,
            perturbers: 0,
        };
        each_group(
            class,
            outer,
            layout.core - layout.frozen,
            layout.external,
            |labels| {
                ctx.check_cancelled()?;
                let Some(at) = self.template(class, labels) else {
                    return Ok(());
                };
                let template = &self.shape.templates[at];
                let norm = self.load(template, labels, &mut scratch);
                if norm == 0.0 {
                    return Ok(());
                }
                let shift = self.shift(class, labels);
                tally
                    .strong
                    .add(self.strong(template, norm, shift, floor, &mut scratch)?);
                tally.perturbers += 1;
                if self.settings.uncontracted
                    && let Some(term) = self.full(template, shift, interaction, &mut scratch)?
                {
                    tally.full.add(term);
                }
                if let Some(partial) = self.partials.get(at)
                    && let Some(term) =
                        Self::partial(template, partial, shift, interaction, &mut scratch)?
                {
                    tally.partial.add(term);
                }
                Ok(())
            },
        )?;
        Ok(tally)
    }
}

fn variant(
    reference_energy: f64,
    work: &[(Class, usize)],
    tallies: &[Tally],
    pick: impl Fn(&Tally) -> Sum,
) -> Result<Variant> {
    let mut classes = [0.0; 8];
    let mut correction = 0.0;
    let mut first_order_norm = 0.0;
    let mut smallest = f64::INFINITY;
    for (&(class, _), tally) in work.iter().zip(tallies) {
        let sum = pick(tally);
        classes[class.index()] += sum.energy;
        correction += sum.energy;
        first_order_norm += sum.weight;
        smallest = smallest.min(sum.smallest);
    }
    let total = reference_energy + correction;
    if !total.is_finite() || !first_order_norm.is_finite() {
        return Err(numeric(
            "corr/mrpt/nevpt2",
            "nonfinite second-order energy".into(),
        ));
    }
    Ok(Variant {
        correction,
        total,
        classes,
        smallest_denominator: smallest.is_finite().then_some(smallest),
        first_order_norm,
        reference_weight: 1.0 / (1.0 + first_order_norm),
    })
}

/// Evaluate every group.
///
/// # Errors
/// A numeric error when a perturber or a zeroth-order state the
/// perturbation couples to does not lie above the reference; cancellation.
pub(super) fn run(ctx: &Ctx, tables: &Tables<'_>) -> Result<Energies> {
    let layout = &tables.shape.layout;
    let (core, external) = (layout.core - layout.frozen, layout.external);
    // One piece of work per class and first label, in a fixed order.
    let mut work: Vec<(Class, usize)> = Vec::new();
    for class in Class::ALL {
        if !tables
            .shape
            .templates
            .iter()
            .any(|template| template.class == class)
        {
            continue;
        }
        let pieces = match (class.external_electrons(), class.core_holes()) {
            (0, 0) => 0,
            (0, _) => core,
            _ => external,
        };
        work.extend((0..pieces).map(|outer| (class, outer)));
    }
    let norms: Vec<f64> = work
        .par_iter()
        .map(|&(class, outer)| tables.norm(ctx, class, outer))
        .collect::<Result<_>>()?;
    let interaction = norms.iter().fold(0.0, |sum, norm| sum + norm);
    if !interaction.is_finite() {
        return Err(numeric(
            "corr/mrpt",
            "nonfinite Hamiltonian action on the reference".into(),
        ));
    }
    let tallies: Vec<Tally> = work
        .par_iter()
        .map(|&(class, outer)| tables.tally(ctx, class, outer, interaction))
        .collect::<Result<_>>()?;
    let reference_energy = tables.problem.state.energy;
    let settings = tables.settings;
    Ok(Energies {
        strong: variant(reference_energy, &work, &tallies, |tally| tally.strong)?,
        partial: settings
            .partially_contracted
            .then(|| variant(reference_energy, &work, &tallies, |tally| tally.partial))
            .transpose()?,
        full: settings
            .uncontracted
            .then(|| variant(reference_energy, &work, &tallies, |tally| tally.full))
            .transpose()?,
        perturbers: tallies.iter().map(|tally| tally.perturbers).sum(),
    })
}
