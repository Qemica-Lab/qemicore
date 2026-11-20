//! Automatic auxiliary (density-fitting) basis sets by pivoted Cholesky of the
//! one-centre product space.
//!
//! [`crate::df`] fits over whatever auxiliary set it is handed, and the
//! vendored ones cover a handful of orbital families. This module makes one
//! for **any** orbital basis, element by element, from the orbital basis
//! alone, following Lehtola (2021) for the primitive set and Lehtola (2023)
//! for the two optional reductions:
//!
//! 1. **Decontract.** The distinct primitives `(l, α)` of an atom's shells.
//! 2. **Candidates.** The product of two primitives on one centre has the
//!    radial part `r^(l₁+l₂) exp(-(α₁+α₂) r²)` and couples to every `L` with
//!    `|l₁-l₂| ≤ L ≤ l₁+l₂` and `l₁+l₂+L` even (the product has the parity of
//!    `l₁+l₂`). For each such `L` the candidate is the solid-harmonic Gaussian
//!    `r^L exp(-α_eff r²)` whose `⟨r⟩` over its square matches the product's
//!    ([`effective_exponent_factor`]); for `L = l₁+l₂` that is the product
//!    itself.
//! 3. **Select.** For each `L`, a pivoted Cholesky decomposition of the
//!    Coulomb metric of the normalized candidates, stopped when the largest
//!    remaining diagonal is at or below [`Options::threshold`]. The pivots are
//!    the auxiliary primitives.
//! 4. **Prune** (optional, [`Options::l_increment`]): drop every `L` above
//!    `max(2·l_occ, l_occ + l_orbital + l_inc)`.
//! 5. **Contract** (optional, [`Options::contraction`]): per `L`, the
//!    eigenvectors of the atom's fitted three-index Gram matrix with
//!    eigenvalue at or above the given `ε` become general contractions over
//!    the primitives of that `L`.
//!
//! The result is an ordinary [`BasisSet`] of spherical shells, usable wherever
//! a named fitting set is.
//!
//! # What this is for
//!
//! Coverage, not speed. The unpruned primitive set is several times the size
//! of a hand-optimized `JKFIT` set (the published ratio of auxiliary to
//! orbital functions is 8 to 12 unpruned, 4.3 to 6.0 pruned and contracted at
//! `ε = 1e-5`), so a vendored set is the better choice where one exists. The
//! generator is the answer for an orbital basis or an element with none.
//!
//! # What products on one centre cannot represent
//!
//! The candidates are products of functions on **one** atom. A product of
//! functions on two atoms needs auxiliary angular momentum on each of them
//! that the atom's own products may not contain: an `s`-only hydrogen yields
//! `s` auxiliary functions and nothing else. With an unpolarized orbital
//! basis the fitting error therefore stops falling with the threshold, and a
//! tabulated set, which carries polarization functions, fits better. With a
//! polarized basis the generated set is the tighter one. Measured by
//! `examples/autoaux_errors.rs` at the default threshold, error of the
//! converged Hartree-Fock plus MP2 energy per electron when the fitted
//! integrals replace the exact ones:
//!
//! | Molecule, orbital basis | generated | `N_aux` | def2-universal-JKFIT | `N_aux` |
//! |---|---:|---:|---:|---:|
//! | H2O, STO-3G | `79 μEh` | 89 | `-7.8 μEh` | 113 |
//! | H2O, 6-31G | `76 μEh` | 134 | `3.3 μEh` | 113 |
//! | H2O, cc-pVDZ | `1.3 μEh` | 251 | `4.3 μEh` | 113 |
//! | LiH, cc-pVDZ | `0.6 μEh` | 228 | `30 μEh` | 69 |
//! | H2, cc-pVDZ | `0.9 μEh` | 52 | `150 μEh` | 36 |
//!
//! Lehtola (2021) reports the same pattern on W4-17: errors up to
//! `6e-3 Eh` with a double-ζ orbital basis, called unacceptably large, and
//! tens of microhartree at most from triple-ζ on. A caller that offers this
//! generator as a fallback should say so for an orbital basis without
//! polarization functions.
//!
//! # All shell products, not the prescreened subset
//!
//! Both papers also describe a *reduced* candidate list: only the shell
//! products that are pivots of a Cholesky decomposition of the atom's
//! two-electron integrals. That decomposition holds `rank × n²` doubles for
//! the decontracted atom, which is gigabytes for a quadruple-ζ heavy element,
//! and the 2023 paper reports that the full list contracts to a similar size.
//! This module always uses every shell product.
//!
//! # Determinism
//!
//! The primitive stage is closed-form arithmetic on the exponents, serial,
//! with every list sorted and every tie broken by index, so the set is a
//! function of the orbital basis and the options alone. The contraction stage
//! evaluates integrals through [`crate::df::three_centre`], whose values do
//! not depend on the thread count, and accumulates them serially.
//!
//! # Cartesian orbital shells
//!
//! A Cartesian shell of angular momentum `l` spans the solid harmonics
//! `l, l-2, …`, all with the radial power `r^l`. Its products are enumerated
//! with every one of those angular parts and the true radial power, so a
//! Cartesian `d` shell contributes the `s`-type products of its `r²`
//! component as well.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM;

/// Default Cholesky threshold of the primitive selection.
///
/// The value both papers generate their sets with. It is compared with the
/// remaining diagonal of the Coulomb metric of *normalized* candidates, so it
/// is dimensionless: the squared Coulomb norm of what the selected functions
/// cannot represent of the worst remaining candidate.
pub const DEFAULT_THRESHOLD: f64 = 1e-7;

/// Highest angular momentum an auxiliary shell may carry.
///
/// The three-centre and two-centre kernels of [`crate::df`] are the native
/// McMurchie-Davidson engine's, bounded at its ceiling for every shell,
/// auxiliary shells included. An unpruned set reaches twice the orbital
/// basis's highest angular momentum, so an orbital basis with `g` functions
/// needs [`Options::l_increment`] or [`Options::l_cap`] to stay below it.
pub const MAX_AUXILIARY_L: u32 = MAX_ANGULAR_MOMENTUM;

/// Eigenvalue floor of the normalized primitive metric in the contraction.
///
/// The contraction orthonormalizes the primitives of one `L` in the Coulomb
/// metric before it diagonalizes. Directions at or below this are dropped
/// first; it is [`crate::df::METRIC_THRESHOLD`], so a direction dropped here
/// is one the fit itself would discard.
pub const CONTRACTION_METRIC_FLOOR: f64 = 1e-10;

/// What to generate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Cholesky threshold of the primitive selection, in `(0, 1)`.
    /// [`DEFAULT_THRESHOLD`] by default; larger gives a smaller, coarser set.
    pub threshold: f64,
    /// `Some(l_inc)` drops every auxiliary `L` above
    /// `max(2·l_occ, l_occ + l_orbital + l_inc)`, where `l_occ` is the highest
    /// angular momentum occupied in the element's ground state
    /// ([`occupied_l`]) and `l_orbital` the highest in its orbital shells.
    /// `None` (default) keeps every `L` up to `2·l_orbital`.
    pub l_increment: Option<u32>,
    /// `Some(l)` drops every auxiliary `L` above `l`, whatever the rule above
    /// says. An explicit truncation the caller asks for; `None` by default.
    pub l_cap: Option<u32>,
    /// `Some(ε)` contracts the primitives of each `L`, keeping the
    /// eigenvectors of the atom's fitted three-index Gram matrix with
    /// eigenvalue at or above `ε`. `None` (default) returns the primitives.
    pub contraction: Option<f64>,
}

impl Default for Options {
    /// The unpruned, uncontracted primitive set at [`DEFAULT_THRESHOLD`].
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            l_increment: None,
            l_cap: None,
            contraction: None,
        }
    }
}

impl Options {
    /// The 2023 paper's "small" set: `l_inc = 0`, `ε = 1e-4`.
    #[must_use]
    pub const fn small() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            l_increment: Some(0),
            l_cap: None,
            contraction: Some(1e-4),
        }
    }

    /// The 2023 paper's "large" set: `l_inc = 1`, `ε = 1e-5`.
    #[must_use]
    pub const fn large() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            l_increment: Some(1),
            l_cap: None,
            contraction: Some(1e-5),
        }
    }

    /// The 2023 paper's "verylarge" set: `l_inc = 1`, `ε = 1e-6`.
    #[must_use]
    pub const fn very_large() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            l_increment: Some(1),
            l_cap: None,
            contraction: Some(1e-6),
        }
    }

    fn validate(&self) -> Result<()> {
        if !(self.threshold.is_finite() && self.threshold > 0.0 && self.threshold < 1.0) {
            return Err(QError::InvalidInput {
                field: "autoaux.threshold".into(),
                message: format!(
                    "threshold {} must lie strictly between 0 and 1: it is compared with the \
                     remaining diagonal of a metric whose diagonal is 1",
                    self.threshold
                ),
            });
        }
        if let Some(epsilon) = self.contraction
            && !(epsilon.is_finite() && epsilon > 0.0)
        {
            return Err(QError::InvalidInput {
                field: "autoaux.contraction".into(),
                message: format!("contraction threshold {epsilon} must be positive and finite"),
            });
        }
        Ok(())
    }
}

/// What was generated for one atom, per auxiliary angular momentum `L`
/// (index `L`, from 0 to the highest kept).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomReport {
    /// Index of the atom in the molecule.
    pub atom: usize,
    /// Atomic number.
    pub z: u32,
    /// Distinct candidate exponents offered to the selection.
    pub candidates: Vec<usize>,
    /// Primitive shells the pivoted Cholesky selected.
    pub primitives: Vec<usize>,
    /// Shells in the returned set: the primitives, or the contractions kept.
    pub shells: Vec<usize>,
    /// Highest `L` the orbital products reach, `2·l_orbital`, before pruning.
    pub l_product: u32,
}

/// A generated auxiliary set and how it was arrived at.
#[derive(Debug, Clone)]
pub struct Generated {
    /// The auxiliary basis: spherical shells, atom by atom in the molecule's
    /// order, `L` ascending within an atom, exponents descending within an
    /// `L` (contractions by descending eigenvalue).
    pub basis: BasisSet,
    /// One entry per atom that carries orbital shells, in atom order.
    pub atoms: Vec<AtomReport>,
}

/// Highest angular momentum occupied in the ground state of element `z`, as
/// the pruning rule of Lehtola (2023) uses it.
///
/// The ranges are those of Yang, Rendell and Frisch (2007), which that paper
/// follows: 0 for `Z ≤ 2`, 1 for `3 ≤ Z ≤ 18`, 2 for `19 ≤ Z ≤ 54` and 3 from
/// `Z = 55`. They count K and Ca with the `d` elements and Cs and Ba with the
/// `f` elements on purpose.
#[must_use]
pub const fn occupied_l(z: u32) -> u32 {
    match z {
        0..=2 => 0,
        3..=18 => 1,
        19..=54 => 2,
        _ => 3,
    }
}

/// The factor that turns the product exponent `α₁+α₂` into the candidate's:
/// `[Γ(L+2) Γ(n+3/2) / (Γ(n+2) Γ(L+3/2))]²` for a product of radial power
/// `n = l₁+l₂` represented at angular momentum `L ≤ n`.
///
/// `⟨r⟩` over the square of `r^k exp(-a r²)` is `Γ(k+2) / (Γ(k+3/2) √(2a))`;
/// equating it for the product (`k = n`, `a = α₁+α₂`) and the candidate
/// (`k = L`) gives the factor. The ratio of Gamma functions telescopes to
/// `∏_{k=L+1}^{n} (k+1/2)/(k+1)`, which is how it is evaluated. It is 1 for
/// `L = n` and 0.1376 for two `g` shells coupled to `L = 0`.
#[must_use]
pub fn effective_exponent_factor(l: u32, n: u32) -> f64 {
    let mut ratio = 1.0_f64;
    for k in (l + 1)..=n {
        let k = f64::from(k);
        ratio *= (k + 0.5) / (k + 1.0);
    }
    ratio * ratio
}

/// Coulomb metric of two normalized solid-harmonic Gaussians of the same
/// angular momentum on one centre: `[2√(ab)/(a+b)]^(L+1/2)`.
///
/// In Fourier space the function is `k^L exp(-k²/4a)` times a harmonic, so the
/// repulsion is `∫ k^(2L) exp(-k²(1/4a + 1/4b)) dk ∝ [(a+b)/(4ab)]^-(L+1/2)`;
/// dividing by the two self-repulsions leaves the expression above. A unit
/// test holds it to the native two-centre kernel.
fn coulomb_overlap(l: u32, a: f64, b: f64) -> f64 {
    let x = 2.0 * (a * b).sqrt() / (a + b);
    // x^L by repeated multiplication and one square root, so the value does
    // not depend on the platform's `pow`.
    let mut power = x.sqrt();
    for _ in 0..l {
        power *= x;
    }
    power
}

/// One decontracted orbital primitive: its radial power, exponent and the
/// angular momenta its shell spans.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Primitive {
    /// Radial power `r^n`, the shell's angular momentum.
    n: u32,
    /// Whether the shell is spherical (spans `n` alone) or Cartesian (spans
    /// `n, n-2, …`).
    pure: bool,
    exponent: f64,
}

impl Primitive {
    /// Angular momenta the primitive's shell spans.
    fn angular(self) -> impl Iterator<Item = u32> {
        let lowest = if self.pure { self.n } else { self.n % 2 };
        (lowest..=self.n).step_by(2)
    }
}

/// The distinct primitives of an atom's shells, in a fixed order: radial
/// power ascending, spherical before Cartesian, exponent descending.
fn decontract(shells: &[&Shell]) -> Vec<Primitive> {
    let mut primitives: Vec<Primitive> = shells
        .iter()
        .flat_map(|shell| {
            shell.exponents.iter().map(|&exponent| Primitive {
                n: shell.l,
                pure: shell.pure || shell.l < 2,
                exponent,
            })
        })
        .collect();
    primitives.sort_by(|a, b| {
        a.n.cmp(&b.n)
            .then(b.pure.cmp(&a.pure))
            .then(b.exponent.total_cmp(&a.exponent))
    });
    primitives.dedup_by(|a, b| {
        a.n == b.n && a.pure == b.pure && a.exponent.to_bits() == b.exponent.to_bits()
    });
    primitives
}

/// Distinct candidate exponents for every `L` up to `l_keep`, each list
/// descending.
fn candidates(primitives: &[Primitive], l_keep: u32) -> Vec<Vec<f64>> {
    let mut lists: Vec<Vec<f64>> = (0..=l_keep).map(|_| Vec::new()).collect();
    for (i, first) in primitives.iter().enumerate() {
        for second in &primitives[..=i] {
            let n = first.n + second.n;
            let sum = first.exponent + second.exponent;
            for (l, list) in (0_u32..).zip(lists.iter_mut()) {
                // Each L once per primitive pair, whichever of the shells'
                // angular parts reach it: the triangle rule and parity.
                let reached = first.angular().any(|la| {
                    second
                        .angular()
                        .any(|lb| la.abs_diff(lb) <= l && l <= la + lb && (la + lb + l) % 2 == 0)
                });
                if reached {
                    list.push(effective_exponent_factor(l, n) * sum);
                }
            }
        }
    }
    for list in &mut lists {
        list.sort_by(|a, b| b.total_cmp(a));
        list.dedup_by(|a, b| a.to_bits() == b.to_bits());
    }
    lists
}

/// The exponents a pivoted Cholesky decomposition of the candidates' Coulomb
/// metric selects, descending.
///
/// The candidates arrive descending and distinct. As in the paper they are
/// first ordered by increasing sum of off-diagonal metric elements (ties by
/// position), and each pivot is the candidate with the largest remaining
/// diagonal, the earliest in that order on a tie; the first pivot is
/// therefore the candidate that overlaps the others least. Selection stops
/// when the largest remaining diagonal is at or below `threshold`.
fn select(l: u32, exponents: &[f64], threshold: f64) -> Vec<f64> {
    let count = exponents.len();
    let mut order: Vec<usize> = (0..count).collect();
    let crowding: Vec<f64> = (0..count)
        .map(|i| {
            (0..count)
                .filter(|&j| j != i)
                .map(|j| coulomb_overlap(l, exponents[i], exponents[j]))
                .sum()
        })
        .collect();
    order.sort_by(|&a, &b| crowding[a].total_cmp(&crowding[b]).then(a.cmp(&b)));
    let ordered: Vec<f64> = order.iter().map(|&i| exponents[i]).collect();

    // Remaining diagonal; a chosen pivot is held at exactly zero.
    let mut diagonal = vec![1.0_f64; count];
    // Cholesky vectors, one per pivot, each `count` long.
    let mut vectors: Vec<Vec<f64>> = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    loop {
        let mut pivot = 0;
        let mut largest = f64::NEG_INFINITY;
        for (i, &d) in diagonal.iter().enumerate() {
            // Strictly greater: the earliest index wins a tie.
            if d > largest {
                largest = d;
                pivot = i;
            }
        }
        if count == 0 || largest <= threshold {
            break;
        }
        let root = largest.sqrt();
        let mut column = vec![0.0_f64; count];
        for (i, slot) in column.iter_mut().enumerate() {
            if diagonal[i] == 0.0 && i != pivot {
                // An earlier pivot: its residual row is zero by construction.
                continue;
            }
            let mut value = coulomb_overlap(l, ordered[i], ordered[pivot]);
            for vector in &vectors {
                value -= vector[i] * vector[pivot];
            }
            *slot = value / root;
        }
        for (i, d) in diagonal.iter_mut().enumerate() {
            if *d != 0.0 {
                *d -= column[i] * column[i];
            }
        }
        diagonal[pivot] = 0.0;
        vectors.push(column);
        pivots.push(pivot);
    }
    let mut chosen: Vec<f64> = pivots.iter().map(|&p| ordered[p]).collect();
    chosen.sort_by(|a, b| b.total_cmp(a));
    chosen
}

/// One auxiliary shell of an atom, before it is placed on a centre.
#[derive(Debug, Clone)]
struct TemplateShell {
    l: u32,
    exponents: Vec<f64>,
    /// Coefficients against normalized primitives, as [`Shell::new`] takes.
    coefficients: Vec<f64>,
}

/// The auxiliary set of one kind of atom.
#[derive(Debug, Clone)]
struct Template {
    shells: Vec<TemplateShell>,
    candidates: Vec<usize>,
    primitives: Vec<usize>,
    counts: Vec<usize>,
    l_product: u32,
}

/// Everything the set of an atom depends on: its element (through the
/// pruning rule) and its shells' angular momenta, kinds, exponents and
/// coefficients, by bits.
type Signature = (u32, Vec<(u32, bool, Vec<u64>, Vec<u64>)>);

fn signature(z: u32, shells: &[&Shell]) -> Signature {
    (
        z,
        shells
            .iter()
            .map(|s| {
                (
                    s.l,
                    s.pure,
                    s.exponents.iter().map(|e| e.to_bits()).collect(),
                    s.coefficients.iter().map(|c| c.to_bits()).collect(),
                )
            })
            .collect(),
    )
}

/// Generate the set of one atom from its orbital shells.
fn atom_template(ctx: &Ctx, z: u32, shells: &[&Shell], options: &Options) -> Result<Template> {
    let primitives = decontract(shells);
    let l_orbital = primitives.iter().map(|p| p.n).max().unwrap_or(0);
    let l_product = 2 * l_orbital;
    let mut l_keep = l_product;
    if let Some(increment) = options.l_increment {
        let occupied = occupied_l(z);
        l_keep = l_keep.min((2 * occupied).max(occupied + l_orbital + increment));
    }
    if let Some(cap) = options.l_cap {
        l_keep = l_keep.min(cap);
    }
    if l_keep > MAX_AUXILIARY_L {
        return Err(QError::Unsupported {
            what: format!(
                "an automatic auxiliary basis with angular momentum l = {l_keep} (element \
                 Z = {z}, orbital shells up to l = {l_orbital})"
            ),
            hint: Some(format!(
                "the density-fitting integrals are bounded at l = {MAX_AUXILIARY_L} for \
                 auxiliary shells; prune the set (Options::l_increment) or cap it \
                 (Options::l_cap) at or below that"
            )),
        });
    }

    let lists = candidates(&primitives, l_keep);
    let mut selected: Vec<Vec<f64>> = Vec::with_capacity(lists.len());
    for (l, list) in (0_u32..).zip(&lists) {
        ctx.check_cancelled()?;
        selected.push(select(l, list, options.threshold));
    }
    let candidate_counts = lists.iter().map(Vec::len).collect();
    let primitive_counts: Vec<usize> = selected.iter().map(Vec::len).collect();

    let shells_out: Vec<TemplateShell> = match options.contraction {
        None => (0_u32..)
            .zip(&selected)
            .flat_map(|(l, exponents)| {
                exponents.iter().map(move |&exponent| TemplateShell {
                    l,
                    exponents: vec![exponent],
                    coefficients: vec![1.0],
                })
            })
            .collect(),
        Some(epsilon) => contract(ctx, shells, &selected, epsilon)?,
    };
    let counts = (0_u32..)
        .zip(&selected)
        .map(|(l, _)| shells_out.iter().filter(|s| s.l == l).count())
        .collect();
    Ok(Template {
        shells: shells_out,
        candidates: candidate_counts,
        primitives: primitive_counts,
        counts,
        l_product,
    })
}

/// Contract the selected primitives of every `L` on one atom.
///
/// With `I = (μν|P)` the atom's three-index integrals over all products of
/// its orbital functions and `V` the primitive metric, the fitted integrals
/// are `J Jᵀ` with `J = I V^(-1/2)`. `W = Jᵀ J` is block diagonal in `(L, M)`
/// and the same for every `M` of an `L`, because the orbital shells span
/// rotation-invariant spaces; the block is taken as the average over `M`.
/// Its eigenvectors with eigenvalue at or above `epsilon`, carried back
/// through `V^(-1/2)`, are the contractions.
fn contract(
    ctx: &Ctx,
    shells: &[&Shell],
    selected: &[Vec<f64>],
    epsilon: f64,
) -> Result<Vec<TemplateShell>> {
    let ctx = ctx.child("ints/autoaux/contract");
    // The atom alone: its orbital shells and its auxiliary primitives, on one
    // centre. Integrals on one centre do not depend on where it is.
    let centre = shells
        .first()
        .map(|s| s.center)
        .ok_or_else(|| QError::Internal {
            location: "ints/autoaux/contract".into(),
            message: "contraction of an atom without shells".into(),
        })?;
    let orbital = BasisSet {
        shells: shells
            .iter()
            .map(|s| Shell {
                atom: 0,
                ..(*s).clone()
            })
            .collect(),
        name: "autoaux atom".into(),
    };
    let mut primitive_shells = Vec::new();
    for (l, exponents) in (0_u32..).zip(selected) {
        for &exponent in exponents {
            primitive_shells.push(Shell::new_pure(l, vec![exponent], &[1.0], centre, 0)?);
        }
    }
    if primitive_shells.is_empty() {
        return Ok(Vec::new());
    }
    let auxiliary = BasisSet {
        shells: primitive_shells,
        name: "autoaux primitives".into(),
    };
    let raw = crate::df::three_centre(&ctx, &orbital, &auxiliary)?;
    let offsets = auxiliary.shell_offsets();

    let mut out = Vec::new();
    let mut first_shell = 0;
    for (l, exponents) in (0_u32..).zip(selected) {
        ctx.check_cancelled()?;
        let count = exponents.len();
        let shell_offsets = &offsets[first_shell..first_shell + count];
        first_shell += count;
        if count == 0 {
            continue;
        }
        let block = Block::new(
            &raw,
            shell_offsets,
            auxiliary.shells[first_shell - 1].size(),
        );
        for coefficients in block.contractions(&ctx, epsilon)? {
            out.push(TemplateShell {
                l,
                exponents: exponents.clone(),
                coefficients,
            });
        }
    }
    Ok(out)
}

/// The primitives of one `L` on one atom, as the contraction sees them.
struct Block {
    /// Coulomb norm of each primitive as the kernel has it.
    norms: Vec<f64>,
    /// Metric of the Coulomb-normalized primitives.
    metric: Matrix<f64>,
    /// `Σ_μν (μν|P)(μν|Q)` over the Coulomb-normalized primitives, averaged
    /// over the components `M`.
    gram: Matrix<f64>,
}

impl Block {
    /// `shell_offsets` are the first functions of the block's primitive
    /// shells in `raw`, each `components` functions long.
    fn new(raw: &crate::df::ThreeCentre, shell_offsets: &[usize], components: usize) -> Self {
        let count = shell_offsets.len();
        let pairs = raw.nbf * raw.nbf;
        let norms: Vec<f64> = shell_offsets
            .iter()
            .map(|&o| raw.metric.get(o, o).sqrt())
            .collect();
        let mut metric = Matrix::zeros(count, count);
        let mut gram = Matrix::zeros(count, count);
        for p in 0..count {
            for q in 0..=p {
                let scale = components as f64 * norms[p] * norms[q];
                let mut v = 0.0_f64;
                let mut g = 0.0_f64;
                for m in 0..components {
                    let (fp, fq) = (shell_offsets[p] + m, shell_offsets[q] + m);
                    v += raw.metric.get(fp, fq);
                    for pair in 0..pairs {
                        g = raw.three[pair * raw.naux + fp]
                            .mul_add(raw.three[pair * raw.naux + fq], g);
                    }
                }
                metric.set(p, q, v / scale);
                metric.set(q, p, v / scale);
                gram.set(p, q, g / scale);
                gram.set(q, p, g / scale);
            }
        }
        Self {
            norms,
            metric,
            gram,
        }
    }

    /// Symmetric inverse root of the metric over the eigen-directions above
    /// [`CONTRACTION_METRIC_FLOOR`].
    fn inverse_root(&self, ctx: &Ctx) -> Result<Matrix<f64>> {
        let count = self.norms.len();
        let (values, vectors) = linalg::eigh(ctx, &self.metric)?;
        let mut inverse_root = Matrix::zeros(count, count);
        for (k, &value) in values.iter().enumerate() {
            if value <= CONTRACTION_METRIC_FLOOR {
                continue;
            }
            let weight = 1.0 / value.sqrt();
            for p in 0..count {
                for q in 0..count {
                    let add = weight * vectors.get(p, k) * vectors.get(q, k);
                    inverse_root.set(p, q, inverse_root.get(p, q) + add);
                }
            }
        }
        Ok(inverse_root)
    }

    /// The contractions kept at `epsilon`, largest eigenvalue first, each as
    /// coefficients over the overlap-normalized primitives of the block.
    fn contractions(&self, ctx: &Ctx, epsilon: f64) -> Result<Vec<Vec<f64>>> {
        let count = self.norms.len();
        let inverse_root = self.inverse_root(ctx)?;
        let product = inverse_root.matmul(&self.gram)?.matmul(&inverse_root)?;
        let mut w = Matrix::zeros(count, count);
        for p in 0..count {
            for q in 0..=p {
                let value = 0.5 * (product.get(p, q) + product.get(q, p));
                w.set(p, q, value);
                w.set(q, p, value);
            }
        }
        let (weights, rotation) = linalg::eigh(ctx, &w)?;
        // Largest eigenvalue first; a tie goes to the solver's order.
        let mut kept: Vec<usize> = (0..count).filter(|&k| weights[k] >= epsilon).collect();
        kept.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
        Ok(kept
            .into_iter()
            .map(|k| {
                // C = V^(-1/2) U over Coulomb-normalized primitives; dividing
                // by each primitive's Coulomb norm restates it over the
                // overlap-normalized primitives a shell is built from.
                let mut coefficients: Vec<f64> = (0..count)
                    .map(|p| {
                        let mut c = 0.0_f64;
                        for q in 0..count {
                            c = inverse_root.get(p, q).mul_add(rotation.get(q, k), c);
                        }
                        c / self.norms[p]
                    })
                    .collect();
                // An eigenvector's sign is the solver's; fix it so the set
                // does not depend on that: the coefficient largest in
                // magnitude (the earliest on a tie) is positive.
                let mut lead = 0;
                for (p, c) in coefficients.iter().enumerate() {
                    if c.abs() > coefficients[lead].abs() {
                        lead = p;
                    }
                }
                if coefficients[lead] < 0.0 {
                    for c in &mut coefficients {
                        *c = -*c;
                    }
                }
                coefficients
            })
            .collect())
    }
}

/// Generate an auxiliary basis for `basis` on `mol`.
///
/// One set per atom, from that atom's orbital shells alone; atoms with the
/// same element and the same shells get the same set. An atom without orbital
/// shells gets none. The molecule supplies the atomic numbers, which only the
/// pruning rule reads.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a threshold outside `(0, 1)`, a
/// contraction threshold that is not positive and finite, or a shell whose
/// atom index is not in `mol`; [`QError::Numeric`] if the orbital basis has no
/// shells or the options leave no auxiliary function; [`QError::Unsupported`]
/// if the set would carry a shell above [`MAX_AUXILIARY_L`] or the orbital
/// basis a shell above the native kernel's ceiling; and propagates the
/// integral, eigensolver, memory and cancellation failures of the contraction.
pub fn generate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    options: &Options,
) -> Result<Generated> {
    let ctx = ctx.child("ints/autoaux");
    options.validate()?;
    if basis.shells.is_empty() {
        return Err(QError::Numeric {
            operation: "autoaux::generate".into(),
            message: "the orbital basis has no shells".into(),
        });
    }
    if let Some(shell) = basis.shells.iter().find(|s| s.atom >= mol.atoms.len()) {
        return Err(QError::InvalidInput {
            field: "basis.shell.atom".into(),
            message: format!(
                "a shell sits on atom {} but the molecule has {} atoms",
                shell.atom,
                mol.atoms.len()
            ),
        });
    }
    crate::backend::native::check_angular_momentum(basis)?;

    let mut templates: Vec<(Signature, Template)> = Vec::new();
    let mut shells = Vec::new();
    let mut atoms = Vec::new();
    for (index, atom) in mol.atoms.iter().enumerate() {
        let own: Vec<&Shell> = basis.shells.iter().filter(|s| s.atom == index).collect();
        if own.is_empty() {
            continue;
        }
        let key = signature(atom.z, &own);
        let known = templates.iter().position(|(k, _)| *k == key);
        let position = if let Some(position) = known {
            position
        } else {
            templates.push((key, atom_template(&ctx, atom.z, &own, options)?));
            templates.len() - 1
        };
        let template = &templates[position].1;
        for shell in &template.shells {
            shells.push(Shell::new_pure(
                shell.l,
                shell.exponents.clone(),
                &shell.coefficients,
                atom.position,
                index,
            )?);
        }
        atoms.push(AtomReport {
            atom: index,
            z: atom.z,
            candidates: template.candidates.clone(),
            primitives: template.primitives.clone(),
            shells: template.counts.clone(),
            l_product: template.l_product,
        });
    }
    if shells.is_empty() {
        return Err(QError::Numeric {
            operation: "autoaux::generate".into(),
            message: "the options leave no auxiliary function".into(),
        });
    }
    let describe = |label: &str, value: Option<String>| {
        value.map_or_else(String::new, |v| format!(", {label} {v}"))
    };
    let name = format!(
        "autoaux(cholesky {:e}{}{}{}) of {}",
        options.threshold,
        describe("l_inc", options.l_increment.map(|v| v.to_string())),
        describe("l_cap", options.l_cap.map(|v| v.to_string())),
        describe("contracted", options.contraction.map(|v| format!("{v:e}"))),
        basis.name
    );
    Ok(Generated {
        basis: BasisSet { shells, name },
        atoms,
    })
}

/// The spellings that stand for a generated set wherever a fitting set is
/// named, each with the options it generates with: the unpruned primitive
/// set, and the three published pruned and contracted settings.
pub const NAMED: [(&str, Options); 4] = [
    (
        "auto",
        Options {
            threshold: DEFAULT_THRESHOLD,
            l_increment: None,
            l_cap: None,
            contraction: None,
        },
    ),
    ("auto-small", Options::small()),
    ("auto-large", Options::large()),
    ("auto-very-large", Options::very_large()),
];

/// The spelling and the options `name` stands for, if it is one of
/// [`NAMED`] (ASCII case is ignored).
#[must_use]
pub fn named(name: &str) -> Option<(&'static str, Options)> {
    NAMED
        .iter()
        .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
        .copied()
}

/// The fitting basis `name` stands for on `mol`: the set generated from
/// `basis` for one of the spellings of [`NAMED`], the vendored set of that
/// name otherwise — the same `BasisSet::build` call a caller made before
/// the spellings existed.
///
/// # Errors
/// As [`generate`] for a generated set and as [`BasisSet::build`] for a
/// vendored one.
pub fn fitting_basis(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, name: &str) -> Result<BasisSet> {
    match named(name) {
        Some((_, options)) => Ok(generate(ctx, mol, basis, &options)?.basis),
        None => BasisSet::build(name, mol),
    }
}

#[cfg(test)]
mod tests;
