//! The eight classes as templates: which blocks a set of core and external
//! labels has, what `H|0⟩` is in each, and which internally contracted
//! functions span it.
//!
//! # The canonical form
//!
//! Write the reference as `|0⟩ = Ψ†|core⟩` with `Ψ†` the creator string of
//! the active part. Every term of `H|0⟩` outside the active space can be
//! brought, by anticommuting operators on different spin orbitals, to
//!
//! `X† · O · C |0⟩`,
//!
//! with `X†` the external creators in ascending `(orbital, spin)` order, `C`
//! the core annihilators in ascending order, and `O` a string on active
//! spin orbitals only. A **block** is one choice of `X†` and `C` — one
//! occupation of the non-active spin orbitals, the frame's key — and its
//! content is the active-space vector `O|Ψ⟩`; the fixed sign
//! `(−1)^{|C|·N_act}` of moving `C` through `Ψ†` is common to everything in
//! a block and is dropped. The blocks sharing the *spatial* labels form a
//! group: one strongly contracted perturber, in every spin arrangement.
//! This is the spin adaptation used: none is imposed. The perturber is the
//! projection of `H|0⟩` on all determinants with those spatial labels,
//! which is the spin-free definition evaluated in the `M_S` component of
//! the reference, so singlets and high-spin references are treated alike.
//!
//! # `H|0⟩` by class
//!
//! With the core contracted into `F^c`, spin orbitals `P = (p, σ_p)`,
//! `⟨PQ|RS⟩ = (pr|qs) δ_{σ_p σ_r} δ_{σ_q σ_s}` and
//! `⟨PQ‖RS⟩ = ⟨PQ|RS⟩ − ⟨PQ|SR⟩`, the active operator `O` of the block with
//! holes `I < J` and particles `A < B` is
//!
//! | class        | `O`                                                         | family               |
//! |--------------|-------------------------------------------------------------|----------------------|
//! | `V(0)_ij,ab` | `−⟨AB‖IJ⟩`                                                  | identity             |
//! | `V(−1)_i,ab` | `Σ_U ⟨AB‖IU⟩ a_U`                                           | `a_u`                |
//! | `V(+1)_ij,a` | `−Σ_T ⟨AT‖IJ⟩ a†_T`                                         | `a†_t`               |
//! | `V(−2)_ab`   | `Σ_uv (au|bv) a_{vσ_B} a_{uσ_A}`                            | `a_v a_u`            |
//! | `V(+2)_ij`   | `−Σ_tu (ti|uj) a†_{tσ_I} a†_{uσ_J}`                         | `a†_t a†_u`          |
//! | `V(0)_i,a`   | `F^c_ai δ_{σ_A σ_I} + Σ_TU ⟨AT‖IU⟩ a†_T a_U`                | `1`, `a†_t a_u`      |
//! | `V(−1)_a`    | `Σ_u F^c_au a_{uσ} + Σ_tuv,τ (au|tv) a†_{tτ} a_{vτ} a_{uσ}` | `a_u`, `a†_t a_v a_u`|
//! | `V(+1)_i`    | `Σ_t F^c_ti a†_{tσ} + Σ_tuv,τ (ti|uv) a†_{tσ} a†_{uτ} a_{vτ}`| `a†_t`, `a†_t a†_u a_v`|
//!
//! Each row is the corresponding part of
//! `Σ F^c_PQ a†_P a_Q + ¼ Σ ⟨PQ‖RS⟩ a†_P a†_Q a_S a_R` with the stated
//! operators outside the active space, reordered; the two-index forms use
//! `½ Σ_UV ⟨AB‖UV⟩ a_V a_U = Σ_UV ⟨AB|UV⟩ a_V a_U`.
//!
//! # Internally contracted functions
//!
//! The functions of `mrpt/contracted.rs`, the same table, built here by
//! bringing each spin component of `E_pq E_rs` to the canonical form and
//! applying its active string to the reference. Their coefficients carry no
//! integral, so the span they define is the same for every set of labels of
//! one template, and it is orthonormalised and the Dyall Hamiltonian
//! diagonalised in it once per template instead of once per group.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};

use super::super::frame::{Layout, dot, internal, unsupported};
use super::super::{Class, NORM_THRESHOLD, contracted};
use super::algebra::{self, Active, Family, Ladder, Space, Spin};
use super::problem::Integrals;
use crate::casci::{self, Sector};

/// The outer labels of one group, each counted within its own space. A
/// class with one hole or one particle uses the first entry.
#[derive(Debug, Clone, Copy)]
pub(super) struct Labels {
    /// Correlated core orbitals emptied, ascending.
    pub(super) holes: [usize; 2],
    /// External orbitals filled, ascending.
    pub(super) particles: [usize; 2],
}

/// One spin arrangement of a template's holes and particles.
#[derive(Debug, Clone, Copy)]
pub(super) struct Block {
    /// Index into [`Shape::spaces`].
    pub(super) space: usize,
    /// Where the block starts in the group's vector.
    pub(super) offset: usize,
    family: Family,
    pub(super) hole_spins: [Spin; 2],
    pub(super) particle_spins: [Spin; 2],
}

/// The blocks of every group of one class with one coincidence pattern of
/// its labels.
#[derive(Debug, Clone)]
pub(super) struct Template {
    pub(super) class: Class,
    /// The two holes are the same orbital.
    pub(super) paired_holes: bool,
    /// The two particles are the same orbital.
    pub(super) paired_particles: bool,
    pub(super) blocks: Vec<Block>,
    /// Length of a group's vector: the blocks' ranks together.
    pub(super) length: usize,
    /// Determinants of a group: the blocks' sector dimensions together.
    pub(super) support: usize,
    /// Internally contracted functions listed for a group.
    pub(super) functions: usize,
    /// Groups with this template.
    pub(super) groups: u128,
}

/// The size of one primitive space.
#[derive(Debug, Clone, Copy)]
pub(super) struct SpaceShape {
    pub(super) family: Family,
    /// Index into [`Shape::sectors`].
    pub(super) sector: usize,
    pub(super) primitives: usize,
    pub(super) dimension: usize,
    pub(super) rank: usize,
}

/// Everything that follows from the orbital counts alone.
#[derive(Debug, Clone)]
pub(super) struct Shape {
    pub(super) layout: Layout,
    /// The reference sector first, then every sector a block runs over.
    pub(super) sectors: Vec<(Sector, usize)>,
    pub(super) spaces: Vec<SpaceShape>,
    pub(super) templates: Vec<Template>,
}

fn pairs(count: usize) -> u128 {
    let count = count as u128;
    count * count.saturating_sub(1) / 2
}

/// Spin arrangements of `count` labels in canonical order: both spins of
/// one orbital as `(α, β)`, two different orbitals in all four ways.
fn arrangements(count: usize, paired: bool) -> Vec<[Spin; 2]> {
    match (count, paired) {
        (0, _) => vec![[0, 0]],
        (1, _) => vec![[0, 0], [1, 0]],
        (_, true) => vec![[0, 1]],
        (_, false) => vec![[0, 0], [0, 1], [1, 0], [1, 1]],
    }
}

/// The primitive family of a block, when a two-electron operator reaches
/// that spin arrangement.
fn family(class: Class, holes: [Spin; 2], particles: [Spin; 2]) -> Option<Family> {
    let other = |one: Spin, pair: [Spin; 2]| {
        if one == pair[0] {
            Some(pair[1])
        } else if one == pair[1] {
            Some(pair[0])
        } else {
            None
        }
    };
    Some(match class {
        Class::TwoCoreTwoExternal => {
            if holes[0] + holes[1] != particles[0] + particles[1] {
                return None;
            }
            Family::Identity
        }
        Class::CoreTwoExternal => Family::Annihilate(other(holes[0], particles)?),
        Class::TwoCoreExternal => Family::Create(other(particles[0], holes)?),
        Class::TwoExternal => Family::AnnihilatePair(particles[0], particles[1]),
        Class::TwoCore => Family::CreatePair(holes[0], holes[1]),
        Class::CoreExternal => {
            if holes[0] == particles[0] {
                Family::Single
            } else {
                Family::Flip(holes[0], particles[0])
            }
        }
        Class::External => Family::AnnihilateDressed(particles[0]),
        Class::Core => Family::CreateDressed(holes[0]),
    })
}

/// One function of the table: `E_left E_right|0⟩`, or `E_right|0⟩`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Product {
    pub(super) left: Option<(Orbital, Orbital)>,
    pub(super) right: (Orbital, Orbital),
}

/// An orbital of a product, by its role in the group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Orbital {
    /// A core orbital of the group, by position among its distinct holes.
    Hole(usize),
    Active(usize),
    /// An external orbital of the group, by position among its distinct
    /// particles.
    Particle(usize),
}

/// The functions of a group, in the order of the table of
/// `mrpt/contracted.rs`.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per row of the table; splitting it would hide the table"
)]
pub(super) fn products(template: &Template, active: usize, empty: bool) -> Vec<Product> {
    use Orbital::{Active as T, Hole, Particle};
    let pair = |left, right| Product {
        left: Some(left),
        right,
    };
    let (i, j) = (Hole(0), Hole(usize::from(!template.paired_holes)));
    let (a, b) = (
        Particle(0),
        Particle(usize::from(!template.paired_particles)),
    );
    let mut out = Vec::new();
    match template.class {
        Class::TwoCoreTwoExternal => {
            out.push(pair((a, i), (b, j)));
            if i != j && a != b {
                out.push(pair((a, j), (b, i)));
            }
        }
        Class::CoreTwoExternal => {
            for t in 0..active {
                out.push(pair((a, T(t)), (b, i)));
                if a != b {
                    out.push(pair((b, T(t)), (a, i)));
                }
            }
        }
        Class::TwoCoreExternal => {
            for t in 0..active {
                out.push(pair((T(t), i), (a, j)));
                if i != j {
                    out.push(pair((T(t), j), (a, i)));
                }
            }
        }
        Class::TwoExternal => {
            for t in 0..active {
                for u in 0..active {
                    if a != b || t <= u {
                        out.push(pair((a, T(t)), (b, T(u))));
                    }
                }
            }
        }
        Class::TwoCore => {
            for t in 0..active {
                for u in 0..active {
                    if i != j || t <= u {
                        out.push(pair((T(t), i), (T(u), j)));
                    }
                }
            }
        }
        Class::CoreExternal => {
            for t in 0..active {
                for u in 0..active {
                    out.push(pair((a, i), (T(t), T(u))));
                    out.push(pair((T(t), i), (a, T(u))));
                }
            }
            if empty {
                out.push(Product {
                    left: None,
                    right: (a, i),
                });
            }
        }
        Class::External => {
            for t in 0..active {
                for u in 0..active {
                    for v in 0..active {
                        out.push(pair((a, T(t)), (T(u), T(v))));
                    }
                }
            }
        }
        Class::Core => {
            for t in 0..active {
                for u in 0..active {
                    for v in 0..active {
                        out.push(pair((T(t), i), (T(u), T(v))));
                    }
                }
            }
            if empty {
                for t in 0..active {
                    out.push(Product {
                        left: None,
                        right: (T(t), i),
                    });
                }
            }
        }
    }
    out
}

impl Shape {
    /// Count the sectors, primitive spaces and templates of a partition.
    ///
    /// # Errors
    /// [`qemicore_common::QError::Unsupported`] when a block of a class
    /// that has groups runs over a sector above the determinant ceiling of
    /// [`crate::casci`].
    pub(super) fn new(layout: Layout) -> Result<Self> {
        let c = layout.core - layout.frozen;
        let (m, v) = (layout.active, layout.external);
        let reference = casci::dimension(m, layout.sector)?;
        let mut shape = Self {
            layout,
            sectors: vec![(layout.sector, reference)],
            spaces: Vec::new(),
            templates: Vec::new(),
        };
        let empty = layout.sector.alpha + layout.sector.beta == 0;
        for class in Class::ALL {
            let (holes, particles) = (class.core_holes(), class.external_electrons());
            for paired_holes in [false, true] {
                for paired_particles in [false, true] {
                    if (paired_holes && holes < 2) || (paired_particles && particles < 2) {
                        continue;
                    }
                    let count = |labels: usize, paired: bool, size: usize| match (labels, paired) {
                        (0, _) => 1,
                        (1, _) | (_, true) => size as u128,
                        (_, false) => pairs(size),
                    };
                    let groups =
                        count(holes, paired_holes, c) * count(particles, paired_particles, v);
                    if groups == 0 {
                        continue;
                    }
                    let mut template = Template {
                        class,
                        paired_holes,
                        paired_particles,
                        blocks: Vec::new(),
                        length: 0,
                        support: 0,
                        functions: 0,
                        groups,
                    };
                    for hole_spins in arrangements(holes, paired_holes) {
                        for particle_spins in arrangements(particles, paired_particles) {
                            let Some(family) = family(class, hole_spins, particle_spins) else {
                                continue;
                            };
                            let Some(sector) = family.target(layout.sector, m) else {
                                continue;
                            };
                            let space = shape.space(family, sector)?;
                            template.blocks.push(Block {
                                space,
                                offset: template.length,
                                family,
                                hole_spins,
                                particle_spins,
                            });
                            template.length += shape.spaces[space].rank;
                            template.support += shape.spaces[space].dimension;
                        }
                    }
                    if template.blocks.is_empty() {
                        continue;
                    }
                    template.functions = products(&template, m, empty).len();
                    shape.templates.push(template);
                }
            }
        }
        Ok(shape)
    }

    /// The space of a family, added with its sector when new.
    fn space(&mut self, family: Family, sector: Sector) -> Result<usize> {
        if let Some(at) = self.spaces.iter().position(|space| space.family == family) {
            return Ok(at);
        }
        let m = self.layout.active;
        let known = self.sectors.iter().position(|&(known, _)| known == sector);
        let at = if let Some(at) = known {
            at
        } else {
            let dimension = casci::dimension(m, sector).map_err(|_| {
                unsupported(format!(
                    "a perturber sector of ({}, {}) electrons in {m} active orbitals; at most {} \
                     determinants per sector",
                    sector.alpha,
                    sector.beta,
                    casci::MAX_DETERMINANTS
                ))
            })?;
            self.sectors.push((sector, dimension));
            self.sectors.len() - 1
        };
        let dimension = self.sectors[at].1;
        let primitives = family.count(m);
        self.spaces.push(SpaceShape {
            family,
            sector: at,
            primitives,
            dimension,
            rank: algebra::rank(primitives, dimension),
        });
        Ok(self.spaces.len() - 1)
    }

    /// The template of a class for labels that do or do not coincide.
    pub(super) fn template(
        &self,
        class: Class,
        paired_holes: bool,
        paired_particles: bool,
    ) -> Option<usize> {
        self.templates.iter().position(|template| {
            template.class == class
                && template.paired_holes == paired_holes
                && template.paired_particles == paired_particles
        })
    }

    /// Largest family over all spaces.
    pub(super) fn largest_family(&self) -> usize {
        self.spaces
            .iter()
            .map(|space| space.primitives)
            .max()
            .unwrap_or(0)
    }

    /// Longest group vector over all templates.
    pub(super) fn longest(&self) -> usize {
        self.templates
            .iter()
            .map(|template| template.length)
            .max()
            .unwrap_or(0)
    }

    /// Dimension of the largest sector.
    pub(super) fn largest_sector(&self) -> usize {
        self.sectors.iter().map(|&(_, d)| d).max().unwrap_or(1)
    }
}

/// The coefficients of `H|0⟩` over a block's primitives: the table of the
/// module documentation, one arm per class.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per row of the table; splitting it would hide the table"
)]
pub(super) fn fill(
    class: Class,
    block: &Block,
    labels: Labels,
    m: usize,
    ints: &Integrals,
    out: &mut [f64],
) {
    let ([i, j], [a, b]) = (labels.holes, labels.particles);
    let ([si, sj], [sa, sb]) = (block.hole_spins, block.particle_spins);
    match (class, block.family) {
        (Class::TwoCoreTwoExternal, _) => {
            let mut value = 0.0;
            if sa == si && sb == sj {
                value -= ints.vcvc(a, i, b, j);
            }
            if sa == sj && sb == si {
                value += ints.vcvc(a, j, b, i);
            }
            out[0] = value;
        }
        (Class::CoreTwoExternal, Family::Annihilate(su)) => {
            let direct = sa == si && sb == su;
            let exchange = sa == su && sb == si;
            for (u, value) in out.iter_mut().enumerate() {
                *value = 0.0;
                if direct {
                    *value += ints.vcvm(a, i, b, u);
                }
                if exchange {
                    *value -= ints.vcvm(b, i, a, u);
                }
            }
        }
        (Class::TwoCoreExternal, Family::Create(st)) => {
            let direct = sa == si && st == sj;
            let exchange = sa == sj && st == si;
            for (t, value) in out.iter_mut().enumerate() {
                *value = 0.0;
                if direct {
                    *value -= ints.vcmc(a, i, t, j);
                }
                if exchange {
                    *value += ints.vcmc(a, j, t, i);
                }
            }
        }
        (Class::TwoExternal, _) => {
            for u in 0..m {
                for v in 0..m {
                    out[u * m + v] = ints.vmvm(a, u, b, v);
                }
            }
        }
        (Class::TwoCore, _) => {
            for t in 0..m {
                for u in 0..m {
                    out[t * m + u] = -ints.mcmc(t, i, u, j);
                }
            }
        }
        (Class::CoreExternal, Family::Single) => {
            out[0] = ints.fock_vc(a, i);
            for spin in 0..2 {
                for t in 0..m {
                    for u in 0..m {
                        let mut value = ints.vcmm(a, i, t, u);
                        if spin == si {
                            value -= ints.vmmc(a, u, t, i);
                        }
                        out[1 + (spin * m + t) * m + u] = value;
                    }
                }
            }
        }
        (Class::CoreExternal, _) => {
            for t in 0..m {
                for u in 0..m {
                    out[t * m + u] = -ints.vmmc(a, u, t, i);
                }
            }
        }
        (Class::External, _) => {
            for (u, value) in out[..m].iter_mut().enumerate() {
                *value = ints.fock_vm(a, u);
            }
            for spin in 0..2 {
                for t in 0..m {
                    for v in 0..m {
                        for u in 0..m {
                            out[m + ((spin * m + t) * m + v) * m + u] = ints.vmmm(a, u, t, v);
                        }
                    }
                }
            }
        }
        (Class::Core, _) => {
            for (t, value) in out[..m].iter_mut().enumerate() {
                *value = ints.fock_mc(t, i);
            }
            for spin in 0..2 {
                for t in 0..m {
                    for u in 0..m {
                        for v in 0..m {
                            out[m + ((spin * m + t) * m + u) * m + v] = ints.mcmm(t, i, u, v);
                        }
                    }
                }
            }
        }
        // `family` pairs each class with the families above and no other.
        (Class::CoreTwoExternal | Class::TwoCoreExternal, _) => out.fill(0.0),
    }
}

/// The span of a template's internally contracted functions with the Dyall
/// Hamiltonian diagonal in it.
#[derive(Debug)]
pub(super) struct Partial {
    /// Functions kept after linear dependence is removed.
    pub(super) kept: usize,
    /// Eigenvalues of `Xᵀ(H_act − E)X` over the orthonormal functions `X`.
    pub(super) values: Vec<f64>,
    /// The eigenfunctions over a group's vector, one per row.
    pub(super) vectors: Vec<f64>,
}

/// Bring one spin component of a product to the canonical form: the block
/// it belongs to by its hole and particle spins, the sign of the
/// reordering, and the active string. `None` when the component vanishes.
pub(super) fn canonical(
    ops: &[(Orbital, Spin, bool)],
) -> Result<Option<([Spin; 2], [Spin; 2], f64, Vec<Ladder>)>> {
    // Sort key: external creators first, by orbital then spin; the active
    // operators in their order; core annihilators last, by orbital then spin.
    let key = |at: usize| -> Result<(usize, usize, usize)> {
        let (orbital, spin, create) = ops[at];
        match (orbital, create) {
            (Orbital::Particle(slot), true) => Ok((0, slot, spin)),
            (Orbital::Active(_), _) => Ok((1, at, 0)),
            (Orbital::Hole(slot), false) => Ok((2, slot, spin)),
            _ => Err(internal(
                "a contracted function outside the first-order space",
            )),
        }
    };
    let keys: Vec<(usize, usize, usize)> = (0..ops.len()).map(key).collect::<Result<_>>()?;
    let mut inversions = 0;
    for first in 0..keys.len() {
        for second in first + 1..keys.len() {
            if keys[first] == keys[second] {
                // The same spin orbital created or annihilated twice.
                return Ok(None);
            }
            if keys[first] > keys[second] {
                inversions += 1;
            }
        }
    }
    let mut holes: Vec<(usize, Spin)> = Vec::new();
    let mut particles: Vec<(usize, Spin)> = Vec::new();
    let mut string = Vec::new();
    for &(orbital, spin, create) in ops {
        match orbital {
            Orbital::Hole(slot) => holes.push((slot, spin)),
            Orbital::Particle(slot) => particles.push((slot, spin)),
            Orbital::Active(t) => string.push(Ladder {
                bit: 2 * t + spin,
                create,
            }),
        }
    }
    holes.sort_unstable();
    particles.sort_unstable();
    let spins = |list: &[(usize, Spin)]| {
        [
            list.first().map_or(0, |&(_, spin)| spin),
            list.get(1).map_or(0, |&(_, spin)| spin),
        ]
    };
    let sign = if inversions % 2 == 0 { 1.0 } else { -1.0 };
    Ok(Some((spins(&holes), spins(&particles), sign, string)))
}

/// One function of a template as a vector over a group, or `None` when it
/// vanishes identically.
pub(super) fn function(
    active: &Active,
    spaces: &[Space],
    template: &Template,
    product: &Product,
) -> Result<Vec<f64>> {
    let mut vector = vec![0.0; template.length];
    for first in 0..2 {
        for second in 0..2 {
            let (r, s) = product.right;
            let mut ops = Vec::with_capacity(4);
            if let Some((p, q)) = product.left {
                ops.push((p, first, true));
                ops.push((q, first, false));
            } else if first != 0 {
                continue;
            }
            ops.push((r, second, true));
            ops.push((s, second, false));
            let Some((hole_spins, particle_spins, sign, string)) = canonical(&ops)? else {
                continue;
            };
            let block = template.blocks.iter().find(|block| {
                block.hole_spins == hole_spins && block.particle_spins == particle_spins
            });
            let Some(block) = block else {
                // A spin arrangement without a block has no sector to live
                // in, so the string must annihilate the reference.
                if algebra::reached(active.sector, active.orbitals, &string).is_some() {
                    return Err(internal("an internally contracted function left its group"));
                }
                continue;
            };
            let space = &spaces[block.space];
            let mut image = vec![0.0; active.sectors[space.sector].dimension()];
            active.apply(&string, space.sector, &mut image)?;
            let lost = space.project(
                &image,
                sign,
                &mut vector[block.offset..block.offset + space.rank],
            );
            if lost > 1e-12 * dot(&image, &image).max(1.0) {
                return Err(internal(
                    "an internally contracted function outside its primitives",
                ));
            }
        }
    }
    Ok(vector)
}

impl Partial {
    /// Build, orthonormalise and diagonalise a template's functions, by the
    /// procedure of `mrpt/contracted.rs`: discard under [`NORM_THRESHOLD`],
    /// normalise, canonical orthonormalisation above `threshold`, repeated
    /// once symmetrically.
    ///
    /// # Errors
    /// Cancellation, eigensolver failures, and an internal error when a
    /// function leaves its group or its primitives.
    pub(super) fn build(
        ctx: &Ctx,
        active: &Active,
        spaces: &[Space],
        template: &Template,
        threshold: f64,
    ) -> Result<Self> {
        let empty = active.sector.alpha + active.sector.beta == 0;
        let list = products(template, active.orbitals, empty);
        let length = template.length;
        let mut raw = Vec::new();
        for product in &list {
            ctx.check_cancelled()?;
            let mut vector = function(active, spaces, template, product)?;
            let norm_squared = dot(&vector, &vector);
            if norm_squared > NORM_THRESHOLD {
                let scale = norm_squared.sqrt().recip();
                for x in &mut vector {
                    *x *= scale;
                }
                raw.push(vector);
            }
        }
        let first = contracted::contract(ctx, &raw, length, threshold, false)?;
        drop(raw);
        let basis = contracted::contract(ctx, &first, length, 0.5, true)?;
        drop(first);
        let kept = basis.len();
        if kept == 0 {
            return Ok(Self {
                kept,
                values: Vec::new(),
                vectors: Vec::new(),
            });
        }
        let mut matrix = Matrix::square(kept);
        let mut image = vec![0.0; length];
        for (k, x) in basis.iter().enumerate() {
            ctx.check_cancelled()?;
            image.fill(0.0);
            for block in &template.blocks {
                let space = &spaces[block.space];
                let range = block.offset..block.offset + space.rank;
                space.excite(active, &x[range.clone()], &mut image[range]);
            }
            for (j, bra) in basis.iter().enumerate() {
                matrix.set(j, k, dot(bra, &image));
            }
        }
        for j in 0..kept {
            for k in 0..j {
                let mean = 0.5 * (matrix.get(j, k) + matrix.get(k, j));
                matrix.set(j, k, mean);
                matrix.set(k, j, mean);
            }
        }
        let (values, rotation) = linalg::eigh(ctx, &matrix)?;
        let mut vectors = vec![0.0; kept * length];
        for (k, row) in vectors.chunks_mut(length).enumerate() {
            for (j, x) in basis.iter().enumerate() {
                let factor = rotation.get(j, k);
                if factor != 0.0 {
                    for (value, &component) in row.iter_mut().zip(x) {
                        *value += factor * component;
                    }
                }
            }
        }
        Ok(Self {
            kept,
            values,
            vectors,
        })
    }
}
