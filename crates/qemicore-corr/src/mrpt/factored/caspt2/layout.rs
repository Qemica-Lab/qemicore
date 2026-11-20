//! Where each label set's amplitudes sit in one flat vector.
//!
//! The unknowns are the amplitudes of every group's kept functions. A group
//! is a class with its core and external labels; its length is the number
//! of functions its template keeps, which depends on whether its two holes
//! or its two external electrons are the same orbital. Within a class the
//! groups are ordered by external labels `a ≤ b` first and core labels
//! `i ≤ j` second, both lexicographic, so the position of any group follows
//! from its labels in closed form and no table over label sets is stored.
//!
//! A **piece** is the stretch of one class with one first label — the first
//! external label where the class has one, the first core label otherwise.
//! Pieces are contiguous, disjoint and in order; they are the units of
//! parallel work, and because that split depends on the orbital counts
//! alone every number computed over them is the same on any number of
//! threads.

use std::ops::Range;

use qemicore_common::Result;

use super::super::classes::{Labels, Shape};
use crate::mrpt::Class;
use crate::mrpt::frame::{internal, unsupported};

/// One class's stretch of the vector.
#[derive(Debug, Clone, Copy)]
struct Stretch {
    base: usize,
    holes: usize,
    particles: usize,
    /// Template by `[paired holes][paired particles]`.
    template: [[Option<usize>; 2]; 2],
    /// Functions kept by the same.
    kept: [[usize; 2]; 2],
    /// Length of all hole sets under one particle set, by whether the
    /// particle set is one orbital twice.
    block: [usize; 2],
}

/// One unit of parallel work: a class and its first label.
#[derive(Debug, Clone)]
pub(super) struct Piece {
    pub(super) class: Class,
    pub(super) first: usize,
    pub(super) range: Range<usize>,
}

/// The position of every group.
#[derive(Debug)]
pub(super) struct Layout {
    core: usize,
    external: usize,
    classes: [Option<Stretch>; 8],
    /// Unknowns in all.
    pub(super) size: usize,
    pub(super) pieces: Vec<Piece>,
}

/// Label sets of `count` labels over `n` orbitals: those of two different
/// orbitals (or of one label, or none), and those of one orbital twice.
fn sets(count: usize, n: usize) -> (u128, u128) {
    let n = n as u128;
    match count {
        0 => (1, 0),
        1 => (n, 0),
        _ => (n * n.saturating_sub(1) / 2, n),
    }
}

/// Label sets ordered before `labels`: unpaired, paired; and whether
/// `labels` itself is one orbital twice.
fn before(count: usize, n: usize, labels: [usize; 2]) -> (usize, usize, bool) {
    match count {
        0 => (0, 0, false),
        1 => (labels[0], 0, false),
        _ => {
            let [x, y] = labels;
            let index = x * n - x * x.saturating_sub(1) / 2 + (y - x);
            let paired = x + usize::from(y > x);
            (index - paired, paired, x == y)
        }
    }
}

impl Layout {
    /// Lay the classes out for templates keeping `kept(template)` functions.
    ///
    /// # Errors
    /// [`qemicore_common::QError::Unsupported`] when the number of unknowns
    /// does not fit a machine word.
    pub(super) fn new(shape: &Shape, kept: &dyn Fn(usize) -> usize) -> Result<Self> {
        let layout = &shape.layout;
        let (core, external) = (layout.core - layout.frozen, layout.external);
        let overflow = || unsupported("a first-order space too large to index".into());
        let narrow = |value: u128| usize::try_from(value).map_err(|_| overflow());
        let mut classes = [None; 8];
        let mut pieces = Vec::new();
        let mut base = 0_usize;
        for class in Class::ALL {
            let (holes, particles) = (class.core_holes(), class.external_electrons());
            let mut template = [[None; 2]; 2];
            let mut sizes = [[0_usize; 2]; 2];
            for paired_holes in [false, true] {
                for paired_particles in [false, true] {
                    let at = shape.template(class, paired_holes, paired_particles);
                    template[usize::from(paired_holes)][usize::from(paired_particles)] = at;
                    sizes[usize::from(paired_holes)][usize::from(paired_particles)] =
                        at.map_or(0, kept);
                }
            }
            if template.iter().flatten().all(Option::is_none) {
                continue;
            }
            let (hole_plain, hole_paired) = sets(holes, core);
            let (particle_plain, particle_paired) = sets(particles, external);
            let mut block = [0_usize; 2];
            for (paired, value) in block.iter_mut().enumerate() {
                *value = narrow(
                    hole_plain * sizes[0][paired] as u128 + hole_paired * sizes[1][paired] as u128,
                )?;
            }
            let total = narrow(
                particle_plain
                    .checked_mul(block[0] as u128)
                    .and_then(|plain| {
                        plain.checked_add(particle_paired.checked_mul(block[1] as u128)?)
                    })
                    .ok_or_else(overflow)?,
            )?;
            let stretch = Stretch {
                base,
                holes,
                particles,
                template,
                kept: sizes,
                block,
            };
            classes[class.index()] = Some(stretch);
            let end = base.checked_add(total).ok_or_else(overflow)?;
            let firsts = if particles > 0 { external } else { core };
            let start_of = |first: usize| {
                if first == firsts {
                    return end;
                }
                let labels = if particles > 0 {
                    Labels {
                        holes: [0, 0],
                        particles: [first, first],
                    }
                } else {
                    Labels {
                        holes: [first, first],
                        particles: [0, 0],
                    }
                };
                stretch.offset(core, external, labels)
            };
            for first in 0..firsts {
                pieces.push(Piece {
                    class,
                    first,
                    range: start_of(first)..start_of(first + 1),
                });
            }
            base = end;
        }
        let mut covered = 0;
        for piece in &pieces {
            if piece.range.start != covered || piece.range.end < covered {
                return Err(internal("the pieces do not tile the first-order space"));
            }
            covered = piece.range.end;
        }
        if covered != base {
            return Err(internal("the pieces do not cover the first-order space"));
        }
        Ok(Self {
            core,
            external,
            classes,
            size: base,
            pieces,
        })
    }

    /// The template of a group and where its amplitudes start, when its
    /// class has any function.
    pub(super) fn locate(&self, class: Class, labels: Labels) -> Option<(usize, usize)> {
        let stretch = self.classes[class.index()].as_ref()?;
        let paired_holes = stretch.holes == 2 && labels.holes[0] == labels.holes[1];
        let paired_particles = stretch.particles == 2 && labels.particles[0] == labels.particles[1];
        let template = stretch.template[usize::from(paired_holes)][usize::from(paired_particles)]?;
        Some((template, stretch.offset(self.core, self.external, labels)))
    }

    /// Call `visit` with the labels, template and first position of every
    /// group of a piece that has a template, in position order.
    pub(super) fn each(
        &self,
        piece: &Piece,
        mut visit: impl FnMut(Labels, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let Some(stretch) = self.classes[piece.class.index()].as_ref() else {
            return Ok(());
        };
        let (core, external) = (self.core, self.external);
        let mut at = piece.range.start;
        let mut group = |holes: [usize; 2], particles: [usize; 2]| -> Result<()> {
            let paired_holes = usize::from(stretch.holes == 2 && holes[0] == holes[1]);
            let paired_particles =
                usize::from(stretch.particles == 2 && particles[0] == particles[1]);
            let start = at;
            at += stretch.kept[paired_holes][paired_particles];
            match stretch.template[paired_holes][paired_particles] {
                Some(template) => visit(Labels { holes, particles }, template, start),
                None => Ok(()),
            }
        };
        let first = piece.first;
        match (stretch.particles, stretch.holes) {
            (2, holes) => (first..external)
                .try_for_each(|b| hole_sets(holes, core, [first, b], &mut group))?,
            (1, holes) => hole_sets(holes, core, [first, first], &mut group)?,
            (_, 2) => (first..core).try_for_each(|j| group([first, j], [0, 0]))?,
            _ => group([first, first], [0, 0])?,
        }
        if at != piece.range.end {
            return Err(internal("a piece disagrees with its length"));
        }
        Ok(())
    }
}

/// Call `group` with every hole set of `count` holes under one particle set.
fn hole_sets(
    count: usize,
    core: usize,
    particles: [usize; 2],
    group: &mut dyn FnMut([usize; 2], [usize; 2]) -> Result<()>,
) -> Result<()> {
    match count {
        0 => group([0, 0], particles),
        1 => (0..core).try_for_each(|i| group([i, i], particles)),
        _ => (0..core).try_for_each(|i| (i..core).try_for_each(|j| group([i, j], particles))),
    }
}

impl Stretch {
    fn offset(&self, core: usize, external: usize, labels: Labels) -> usize {
        let (plain, paired, same) = before(self.particles, external, labels.particles);
        let pairing = usize::from(same);
        let (inner_plain, inner_paired, _) = before(self.holes, core, labels.holes);
        self.base
            + plain * self.block[0]
            + paired * self.block[1]
            + inner_plain * self.kept[0][pairing]
            + inner_paired * self.kept[1][pairing]
    }
}
