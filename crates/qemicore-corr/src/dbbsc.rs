//! Density-based basis-set correction (DBBSC): an additive estimate of what
//! a correlated energy in a finite orbital basis is missing, from the
//! Hartree–Fock density alone, plus the CABS singles correction for the
//! Hartree–Fock energy itself.
//!
//! # What is computed
//!
//! A wavefunction expanded in a finite basis `B` has no electron–electron
//! cusp, as if its electrons repelled through an interaction that stays
//! finite at coalescence. Loos, Pradines, Scemama, Toulouse and Giner
//! measure that interaction point by point with the reference determinant
//! and hand the missing short-range correlation to a density functional:
//!
//! ```text
//! E ≈ E_method^B + Ē^B[n_HF]                                    (Eq. 1)
//!
//! W(r, r)  = f(r, r) / n₂(r, r)                                 (Eq. 4)
//! f(r, r)  = 2 Σ_{pq ∈ B} Σ_{i ∈ α, j ∈ β}  φ_p φ_q (pi|qj) φ_i φ_j   (Eq. 6, 16a)
//! n₂(r, r) = 2 n_α(r) n_β(r)                                    (Eq. 5, 16b)
//! μ(r)     = (√π / 2) W(r, r)                                   (Eq. 9)
//!
//! Ē^B      = ∫ e_c^PBE(n_α, n_β, ∇n) / (1 + β μ³) dr            (Eq. 13, 14a)
//! β        = 3 e_c^PBE / (2√π (1 − √2) n₂')                     (Eq. 14b)
//! ```
//!
//! `p, q` run over every orbital of the basis and `i, j` over the correlated
//! (not frozen) occupied orbitals of each spin; with frozen core the
//! densities `n_σ` are those of the correlated orbitals only. `e_c^PBE` is
//! the PBE correlation energy per unit volume, so `β` here is the papers'
//! `β` with their per-particle `ε` and `n₂/n` multiplied through by `n`.
//! `μ → ∞` as the basis is completed and the correction vanishes; `μ → 0`
//! gives back PBE correlation. The form of `β` fixes the exact large-`μ`
//! limit `2√π(1 − √2) n₂ / (3μ³)`.
//!
//! The on-top pair density `n₂'` in `β` is one of two published choices
//! ([`OnTop`]): the uniform-gas estimate `4 n_α n_β g₀(r_s)` ("PBE-UEG",
//! the functional of the 2019 paper and the default), or the reference's
//! own `2 n_α n_β` extrapolated to the exact cusp, `n₂ / (1 + 2/(√π μ))`
//! ("PBE-OT"). For a single determinant the effective spin polarisation of
//! the 2020 paper, `√(1 − 2n₂/n²)`, is `|ζ|`, so the actual spin densities
//! are used.
//!
//! Where the opposite-spin pair density vanishes — a one-electron system, or
//! far from the minority spin — `W` is infinite by definition and the point
//! contributes nothing. Where `f ≤ 0` (it happens in the tails of open-shell
//! atoms; never in the closed-shell tests) the reference implementation in
//! Quantum Package also sets `W` to infinity, and so does this module;
//! [`DensityCorrection::uncorrected_points`] counts those points.
//!
//! # CABS singles
//!
//! The functional corrects the correlation energy. The Hartree–Fock energy
//! has its own basis-set error, which the published "DBBSC-CCSD(T)" recipes
//! remove with the CABS singles of explicitly correlated theory:
//! `E_S = 2 Σ_iA |f_iA|² / (ε_i − ε_A)` with `A` over the semicanonical
//! virtual-plus-CABS space. [`cabs_singles`] is the same quantity
//! [`crate::mp2_f12`] reports, computed without the geminal integrals, and
//! like it uses whatever auxiliary basis the caller passes.
//!
//! # What is not here
//!
//! * A pseudopotential (ECP) reference: refused. The sources say nothing
//!   about pseudo-valence densities.
//! * CABS singles for open shells: refused. The density correction itself
//!   takes any single determinant (RHF, ROHF, UHF).
//! * Multideterminant references, the LDA and spin-unpolarised functionals,
//!   and self-consistency.
//! * Density fitting: the electron-repulsion integrals are a dense array, as
//!   for [`crate::mp2::run`], and the half-transformed block
//!   `(pi|qj)` is held in core.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_dft::basis_eval;
use qemicore_dft::functional::pbe::PbeCorrelation;
use qemicore_dft::functional::{Density, Functional};
use qemicore_dft::grid::MolecularGrid;
use qemicore_ints::f12::{self, Operator};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use rayon::prelude::*;

use crate::mp2_f12::{self, CabsInfo, Coef, T4};

/// Grid points whose basis table is held at once.
const SLAB: usize = 4096;

/// Grid points per parallel task. Each task writes its own slots, so this is
/// a scheduling knob and cannot reach the numbers.
const POINT_CHUNK: usize = 64;

/// Correlated density below which a point is skipped. Quantum Package's
/// `ec_md_pbe_on_top_general` uses the same value.
pub const DENSITY_FLOOR: f64 = 1e-10;

/// Opposite-spin on-top pair density `2 n_α n_β` at or below which the
/// effective interaction is infinite and the point is skipped (Eq. 4).
/// Quantum Package's `mu_of_r_hf` applies the same number to its own on-top
/// pair density, whose normalisation was not checked against this one.
pub const PAIR_FLOOR: f64 = 1e-12;

/// The on-top pair density that fixes the large-`μ` limit of the functional.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnTop {
    /// `n²(1 − ζ²) g₀(r_s)`, the uniform-electron-gas estimate: "PBE-UEG".
    #[default]
    Ueg,
    /// The reference's own on-top pair density extrapolated to the exact
    /// cusp, `n₂ / (1 + 2/(√π μ))`: "PBE-OT".
    Extrapolated,
}

impl OnTop {
    /// The functional's published name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Ueg => "PBE-UEG",
            Self::Extrapolated => "PBE-OT",
        }
    }
}

/// Settings of the correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DbbscSettings {
    /// Which on-top pair density enters `β`.
    pub on_top: OnTop,
    /// Lowest orbitals of each spin left out of the correlated treatment
    /// being corrected; the correction is then the frozen-core one.
    pub frozen_core: usize,
    /// Eigenvalue of the projected auxiliary overlap below which a CABS
    /// direction is dropped (CABS singles only).
    pub cabs_threshold: f64,
}

// Written out so the card can bind each default to a literal.
#[allow(clippy::derivable_impls)]
impl Default for DbbscSettings {
    fn default() -> Self {
        Self {
            on_top: OnTop::Ueg,   // the functional of Loos et al. 2019
            frozen_core: 0,       // all-electron; set it to match the correlated method
            cabs_threshold: 1e-8, // as mp2_f12
        }
    }
}

/// A single-determinant reference in its orbital basis.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// The orbital basis the reference was converged in.
    pub basis: &'a BasisSet,
    /// Alpha MO coefficients, `nbf × nmo`, occupied first.
    pub alpha: &'a Matrix<f64>,
    /// Beta MO coefficients; the same matrix for RHF and ROHF.
    pub beta: &'a Matrix<f64>,
    /// Occupied alpha orbitals.
    pub n_alpha: usize,
    /// Occupied beta orbitals.
    pub n_beta: usize,
    /// Whether the reference was computed with a pseudopotential. Refused.
    pub effective_core: bool,
}

impl<'a> Reference<'a> {
    /// A closed-shell (RHF) reference with `occupied` doubly occupied orbitals.
    #[must_use]
    pub fn restricted(basis: &'a BasisSet, coefficients: &'a Matrix<f64>, occupied: usize) -> Self {
        Self::restricted_open(basis, coefficients, occupied, occupied)
    }

    /// A restricted open-shell (ROHF) reference: one orbital set, `n_alpha`
    /// and `n_beta` of it occupied.
    #[must_use]
    pub fn restricted_open(
        basis: &'a BasisSet,
        coefficients: &'a Matrix<f64>,
        n_alpha: usize,
        n_beta: usize,
    ) -> Self {
        Self {
            basis,
            alpha: coefficients,
            beta: coefficients,
            n_alpha,
            n_beta,
            effective_core: false,
        }
    }

    /// An unrestricted (UHF) reference.
    #[must_use]
    pub fn unrestricted(
        basis: &'a BasisSet,
        alpha: &'a Matrix<f64>,
        n_alpha: usize,
        beta: &'a Matrix<f64>,
        n_beta: usize,
    ) -> Self {
        Self {
            basis,
            alpha,
            beta,
            n_alpha,
            n_beta,
            effective_core: false,
        }
    }
}

/// The density-functional part of the correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DensityCorrection {
    /// `Ē^B[n_HF]`, to be added to the correlated energy. Never positive.
    pub energy: f64,
    /// Integral of the correlated density on the grid: the number of
    /// correlated electrons, to quadrature accuracy.
    pub electrons: f64,
    /// Mean of `μ(r)` over the points that carry a correction, weighted by
    /// the opposite-spin on-top pair density `n_α n_β`, inverse Bohr. Grows
    /// as the basis is completed.
    ///
    /// The pair density is the weight because `μ` is a property of electron
    /// pairs: weighted by the density instead, the mean of an open-shell
    /// atom is dominated by the tail where the minority spin has vanished
    /// and `μ` diverges, and depends on where the grid ends.
    pub mean_mu: f64,
    /// Grid points.
    pub points: usize,
    /// Points with opposite-spin pair density above [`PAIR_FLOOR`] where
    /// `f ≤ 0`, treated as `μ = ∞`.
    pub uncorrected_points: usize,
    /// The functional used.
    pub on_top: OnTop,
    /// Frozen orbitals per spin.
    pub frozen_core: usize,
}

/// The CABS singles correction of a closed-shell reference.
#[derive(Debug, Clone, PartialEq)]
pub struct CabsSingles {
    /// `E_S`, to be added to the Hartree–Fock energy. Never positive.
    pub energy: f64,
    /// The complementary auxiliary basis it was computed in.
    pub cabs: CabsInfo,
}

/// Both parts, for a closed-shell reference.
#[derive(Debug, Clone, PartialEq)]
pub struct BasisSetCorrection {
    /// The density-functional correction of the correlation energy.
    pub density: DensityCorrection,
    /// The CABS singles correction of the Hartree–Fock energy, when an
    /// auxiliary basis was given.
    pub cabs_singles: Option<CabsSingles>,
    /// `density.energy + cabs_singles.energy`: what to add to the total
    /// energy of the correlated method.
    pub total: f64,
    /// What the corrected energy still carries.
    pub budget: Budget,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "dbbsc".into(),
        message,
    }
}

/// `g₀(r_s)`, the on-top pair-distribution function of the uniform electron
/// gas at density `n` (Gori-Giorgi and Savin 2006, Eq. 46; `½` for the
/// non-interacting gas).
#[must_use]
pub fn ueg_on_top(n: f64) -> f64 {
    use std::f64::consts::PI;
    // Eq. 46 and the text under it: C, D, E, d as printed; B = −2 a_HD − d
    // with a_HD = −α(π² + 6 ln 2 − 3)/(5π) ≈ −0.36583 and α = (4/9π)^{1/3}.
    const C: f64 = 0.08193;
    const D: f64 = -0.01277;
    const E: f64 = 0.001_859;
    const DECAY: f64 = 0.7524;
    let alpha = (4.0 / (9.0 * PI)).cbrt();
    let a_hd = -alpha * (PI * PI + 6.0 * std::f64::consts::LN_2 - 3.0) / (5.0 * PI);
    let b = -2.0 * a_hd - DECAY;
    let rs = (3.0 / (4.0 * PI * n)).cbrt();
    let series = E
        .mul_add(rs, D)
        .mul_add(rs, C)
        .mul_add(rs, -b)
        .mul_add(rs, 1.0);
    0.5 * series * (-DECAY * rs).exp()
}

/// One grid point's ingredients.
#[derive(Debug, Clone, Copy)]
struct PointDensity {
    alpha: f64,
    beta: f64,
    grad_alpha: [f64; 3],
    grad_beta: [f64; 3],
    /// `Σ φ_p φ_q (pi|qj) φ_i φ_j`, half of the papers' `f`.
    interaction: f64,
}

/// What a point contributes: the energy per unit volume, `μ` when the point
/// carries a correction, and whether it was dropped for `f ≤ 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PointValue {
    energy: f64,
    mu: Option<f64>,
    uncorrected: bool,
}

fn point_value(point: &PointDensity, on_top: OnTop) -> PointValue {
    const NONE: PointValue = PointValue {
        energy: 0.0,
        mu: None,
        uncorrected: false,
    };
    let sqrt_pi = std::f64::consts::PI.sqrt();
    let n = point.alpha + point.beta;
    let product = point.alpha * point.beta;
    if n < DENSITY_FLOOR || 2.0 * product <= PAIR_FLOOR {
        return NONE;
    }
    if point.interaction <= 0.0 {
        return PointValue {
            uncorrected: true,
            ..NONE
        };
    }
    // W = f / n₂ with f = 2·interaction and n₂ = 2 n_α n_β.
    let mu = 0.5 * sqrt_pi * point.interaction / product;
    let dot = |a: &[f64; 3], b: &[f64; 3]| a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]));
    let pbe = PbeCorrelation
        .evaluate(&Density {
            rho_alpha: point.alpha,
            rho_beta: point.beta,
            sigma_aa: dot(&point.grad_alpha, &point.grad_alpha),
            sigma_ab: dot(&point.grad_alpha, &point.grad_beta),
            sigma_bb: dot(&point.grad_beta, &point.grad_beta),
        })
        .e;
    let pair = match on_top {
        // n²(1 − ζ²) = 4 n_α n_β.
        OnTop::Ueg => 4.0 * product * ueg_on_top(n),
        OnTop::Extrapolated => 2.0 * product / (1.0 + 2.0 / (sqrt_pi * mu)),
    };
    let beta = 3.0 * pbe / (2.0 * sqrt_pi * (1.0 - std::f64::consts::SQRT_2) * pair);
    PointValue {
        energy: pbe / (beta * mu * mu).mul_add(mu, 1.0),
        mu: Some(mu),
        uncorrected: false,
    }
}

/// The reference prepared for the point loop.
struct Prepared {
    nbf: usize,
    /// MO coefficients, row-major `nbf × nmo`, per spin.
    coefficients: [Vec<f64>; 2],
    nmo: [usize; 2],
    /// Correlated occupied orbitals per spin, as a range of MO indices.
    active: [std::ops::Range<usize>; 2],
    /// `(p i|q j)`, `p` over alpha MOs, `i` over correlated alpha occupied,
    /// `q` over beta MOs, `j` over correlated beta occupied.
    integrals: T4,
}

struct Scratch {
    orbitals: [Vec<f64>; 2],
    /// `φ_q φ_j` over beta, `q`-major.
    pairs: Vec<f64>,
}

impl Prepared {
    fn scratch(&self) -> Scratch {
        Scratch {
            orbitals: [vec![0.0; self.nmo[0]], vec![0.0; self.nmo[1]]],
            pairs: vec![0.0; self.nmo[1] * self.active[1].len()],
        }
    }

    fn sample(&self, values: &[f64], gradients: &[f64], scratch: &mut Scratch) -> PointDensity {
        let mut density = [0.0_f64; 2];
        let mut gradient = [[0.0_f64; 3]; 2];
        for spin in 0..2 {
            let nmo = self.nmo[spin];
            let c = &self.coefficients[spin];
            let orbitals = &mut scratch.orbitals[spin];
            orbitals.fill(0.0);
            for (mu, &value) in values.iter().enumerate() {
                if value == 0.0 {
                    continue;
                }
                for (orbital, coefficient) in orbitals.iter_mut().zip(&c[mu * nmo..(mu + 1) * nmo])
                {
                    *orbital = value.mul_add(*coefficient, *orbital);
                }
            }
            for i in self.active[spin].clone() {
                let phi = orbitals[i];
                density[spin] = phi.mul_add(phi, density[spin]);
                let mut slope = [0.0_f64; 3];
                for mu in 0..self.nbf {
                    let coefficient = c[mu * nmo + i];
                    for (axis, s) in slope.iter_mut().enumerate() {
                        *s = gradients[mu * 3 + axis].mul_add(coefficient, *s);
                    }
                }
                for (g, s) in gradient[spin].iter_mut().zip(slope) {
                    *g = (2.0 * phi).mul_add(s, *g);
                }
            }
        }

        let [oa, ob] = [self.active[0].len(), self.active[1].len()];
        let [alpha, beta] = &scratch.orbitals;
        for (q, row) in scratch.pairs.chunks_exact_mut(ob).enumerate() {
            for (slot, j) in row.iter_mut().zip(self.active[1].clone()) {
                *slot = beta[q] * beta[j];
            }
        }
        let block = self.nmo[1] * ob;
        let mut interaction = 0.0;
        for (p, &phi_p) in alpha.iter().enumerate() {
            for (i, orbital) in self.active[0].clone().enumerate() {
                let start = (p * oa + i) * block;
                let inner: f64 = self.integrals.v[start..start + block]
                    .iter()
                    .zip(&scratch.pairs)
                    .map(|(g, pair)| g * pair)
                    .sum();
                interaction = (phi_p * alpha[orbital]).mul_add(inner, interaction);
            }
        }
        PointDensity {
            alpha: density[0],
            beta: density[1],
            grad_alpha: gradient[0],
            grad_beta: gradient[1],
            interaction,
        }
    }
}

/// Checks; returns the correlated occupied counts per spin.
fn check(reference: &Reference<'_>, eri: &[f64], settings: &DbbscSettings) -> Result<[usize; 2]> {
    if reference.effective_core {
        return Err(QError::Unsupported {
            what: "density-based basis-set correction of a pseudopotential reference".into(),
            hint: Some(
                "the correction is defined and tested for all-electron densities only; no source \
                 covers pseudo-valence densities"
                    .into(),
            ),
        });
    }
    let nbf = reference.basis.n_functions();
    for (name, c, occupied) in [
        ("alpha", reference.alpha, reference.n_alpha),
        ("beta", reference.beta, reference.n_beta),
    ] {
        if c.rows() != nbf || c.cols() == 0 || c.cols() > nbf || occupied > c.cols() {
            return Err(invalid(
                "reference",
                format!(
                    "{name} coefficients {}x{} with {occupied} occupied orbitals do not describe \
                     a determinant over {nbf} basis functions",
                    c.rows(),
                    c.cols()
                ),
            ));
        }
    }
    if nbf.checked_pow(4) != Some(eri.len()) {
        return Err(invalid(
            "eri",
            format!(
                "{} integrals are not the dense array over {nbf} basis functions",
                eri.len()
            ),
        ));
    }
    let frozen = settings.frozen_core;
    if frozen > reference.n_alpha.min(reference.n_beta) {
        return Err(invalid(
            "method.frozen_core",
            format!(
                "{frozen} frozen orbitals exceed the occupied orbitals ({} alpha, {} beta)",
                reference.n_alpha, reference.n_beta
            ),
        ));
    }
    Ok([reference.n_alpha - frozen, reference.n_beta - frozen])
}

/// The density-functional basis-set correction `Ē^B[n_HF]` of a
/// single-determinant reference, by quadrature on `grid`.
///
/// `eri` is the dense `(μν|λσ)` array over the reference's basis, as
/// [`crate::mp2::run`] takes it. A reference with no opposite-spin pair among
/// its correlated orbitals has no correction and returns zero.
///
/// # Errors
/// [`QError::Unsupported`] for a pseudopotential reference;
/// [`QError::InvalidInput`] for coefficients, integrals or a frozen-core
/// count that do not fit the basis, and for an empty grid;
/// [`QError::Numeric`] for a non-finite integrand; and whatever the basis
/// evaluation and cancellation raise.
pub fn density_correction(
    ctx: &Ctx,
    reference: &Reference<'_>,
    eri: &[f64],
    grid: &MolecularGrid,
    settings: DbbscSettings,
) -> Result<DensityCorrection> {
    let ctx = ctx.child("corr/dbbsc");
    let [oa, ob] = check(reference, eri, &settings)?;
    let points = grid.len();
    if points == 0 || grid.weights.len() != points {
        return Err(invalid(
            "grid",
            "the quadrature grid is empty or inconsistent".into(),
        ));
    }
    let empty = DensityCorrection {
        energy: 0.0,
        electrons: 0.0,
        mean_mu: 0.0,
        points,
        uncorrected_points: 0,
        on_top: settings.on_top,
        frozen_core: settings.frozen_core,
    };
    if oa == 0 || ob == 0 {
        // No opposite-spin pair: n₂ = 0 everywhere, W = ∞ (Eq. 4).
        return Ok(empty);
    }

    let nbf = reference.basis.n_functions();
    let frozen = settings.frozen_core;
    let all = |c: &Matrix<f64>| Coef::from_matrix(c, 0..c.cols());
    let (ca, cb) = (all(reference.alpha), all(reference.beta));
    let occupied_a = Coef::from_matrix(reference.alpha, frozen..reference.n_alpha);
    let occupied_b = Coef::from_matrix(reference.beta, frozen..reference.n_beta);
    let integrals = T4::transform(
        &ctx,
        eri.to_vec(),
        [nbf; 4],
        [&ca, &occupied_a, &cb, &occupied_b],
    )?;
    let prepared = Prepared {
        nbf,
        nmo: [ca.cols, cb.cols],
        coefficients: [ca.data, cb.data],
        active: [frozen..reference.n_alpha, frozen..reference.n_beta],
        integrals,
    };

    let (sums, uncorrected_points) =
        integrate(&ctx, &prepared, reference.basis, grid, settings.on_top)?;
    Ok(DensityCorrection {
        energy: sums[0],
        electrons: sums[1],
        mean_mu: if sums[3] > 0.0 {
            sums[2] / sums[3]
        } else {
            0.0
        },
        uncorrected_points,
        ..empty
    })
}

/// The quadrature: `[E, N, ∫ n_α n_β μ, ∫ n_α n_β]` (the last two over the
/// corrected points) and the number of points dropped for `f ≤ 0`.
fn integrate(
    ctx: &Ctx,
    prepared: &Prepared,
    basis: &BasisSet,
    grid: &MolecularGrid,
    on_top: OnTop,
) -> Result<([f64; 4], usize)> {
    // Per point: w e, w n, w n_α n_β μ and w n_α n_β over the corrected
    // points, and the f ≤ 0 flag. One slot per point, written by one task.
    let mut terms = vec![[0.0_f64; 5]; grid.len()];
    for (slab, out) in terms.chunks_mut(SLAB).enumerate() {
        ctx.check_cancelled()?;
        let start = slab * SLAB;
        let range = start..start + out.len();
        let table = basis_eval::evaluate(ctx, basis, &grid.points[range.clone()], true)?;
        let weights = &grid.weights[range];
        out.par_chunks_mut(POINT_CHUNK).enumerate().try_for_each(
            |(chunk, slots)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = prepared.scratch();
                for (offset, slot) in slots.iter_mut().enumerate() {
                    let p = chunk * POINT_CHUNK + offset;
                    let gradients = table.gradients_at(p).ok_or_else(|| {
                        numeric("the basis table carries no gradients".to_string())
                    })?;
                    let point = prepared.sample(table.row(p), gradients, &mut scratch);
                    let value = point_value(&point, on_top);
                    let weight = weights[p];
                    let n = point.alpha + point.beta;
                    let (mu_weight, mu) = value
                        .mu
                        .map_or((0.0, 0.0), |mu| (weight * point.alpha * point.beta, mu));
                    *slot = [
                        weight * value.energy,
                        weight * n,
                        mu_weight * mu,
                        mu_weight,
                        f64::from(u8::from(value.uncorrected)),
                    ];
                    if slot.iter().any(|x| !x.is_finite()) {
                        return Err(numeric(format!(
                            "non-finite integrand at grid point {} (n_alpha {:e}, n_beta {:e}, \
                             interaction {:e})",
                            start + p,
                            point.alpha,
                            point.beta,
                            point.interaction
                        )));
                    }
                }
                Ok(())
            },
        )?;
    }

    // Folded serially in point order: the arithmetic of a single loop.
    let mut sums = [0.0_f64; 4];
    let mut uncorrected_points = 0_usize;
    for term in &terms {
        for (sum, value) in sums.iter_mut().zip(term) {
            *sum += value;
        }
        if term[4] != 0.0 {
            uncorrected_points += 1;
        }
    }
    Ok((sums, uncorrected_points))
}

/// The CABS singles correction of a closed-shell canonical RHF reference:
/// the second-order effect of the Fock coupling between the occupied
/// orbitals and the complement of the orbital basis in `auxiliary`.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell molecule and for an auxiliary
/// basis that adds nothing to the orbital basis; [`QError::InvalidInput`]
/// for a non-positive threshold, an inconsistent reference, and a reference
/// whose occupied Fock block (rebuilt here) is not diagonal with the given
/// orbital energies; [`QError::Numeric`] for a virtual or CABS level at or
/// below an occupied one; integral and cancellation failures propagate.
pub fn cabs_singles(
    ctx: &Ctx,
    reference: mp2_f12::Reference<'_>,
    auxiliary: &BasisSet,
    cabs_threshold: f64,
) -> Result<CabsSingles> {
    let ctx = ctx.child("corr/dbbsc/cabs_singles");
    if reference.molecule.multiplicity != 1 {
        return Err(QError::Unsupported {
            what: "open-shell CABS singles".into(),
            hint: Some(
                "the CABS singles correction here is closed shell only; the density correction \
                 (dbbsc::density_correction) takes open-shell references"
                    .into(),
            ),
        });
    }
    if !(cabs_threshold.is_finite() && cabs_threshold > 0.0) {
        return Err(invalid(
            "method.dbbsc.cabs_threshold",
            format!("must be finite and positive; got {cabs_threshold}"),
        ));
    }
    let nmo = reference.coefficients.cols();
    let o = reference.occupied;
    let n = reference.basis.n_functions();
    if reference.coefficients.rows() != n
        || reference.orbital_energies.len() != nmo
        || o == 0
        || o > nmo
    {
        return Err(invalid(
            "reference",
            format!(
                "coefficients {}x{nmo}, {} orbital energies and {o} occupied orbitals do not \
                 form a closed-shell reference over {n} basis functions",
                reference.coefficients.rows(),
                reference.orbital_energies.len()
            ),
        ));
    }
    let (fock, cabs) = ri_fock(&ctx, &reference, auxiliary, cabs_threshold)?;
    let np = nmo + cabs.retained;

    // The reference must be canonical RHF in the OBS.
    for i in 0..o {
        for j in 0..o {
            let f = fock.at(i, j);
            let expected = if i == j {
                reference.orbital_energies[i]
            } else {
                0.0
            };
            if (f - expected).abs() > 1e-6 {
                return Err(invalid(
                    "reference",
                    format!(
                        "the occupied Fock block rebuilt over the orbital basis has F[{i},{j}] = \
                         {f:.8}, not {expected:.8}: the reference is not a converged canonical \
                         RHF in this basis"
                    ),
                ));
            }
        }
    }

    // Semicanonical virtual + CABS block.
    let nv = np - o;
    let mut fvv = Matrix::zeros(nv, nv);
    for a in 0..nv {
        for c in 0..nv {
            fvv.set(a, c, 0.5 * (fock.at(o + a, o + c) + fock.at(o + c, o + a)));
        }
    }
    let (levels, vectors) = eigh(&ctx, &fvv)?;
    let mut energy = 0.0;
    for (i, &ei) in reference.orbital_energies.iter().enumerate().take(o) {
        for (a, &ea) in levels.iter().enumerate() {
            let mut f = 0.0;
            for c in 0..nv {
                f += fock.at(i, o + c) * vectors.get(c, a);
            }
            let denominator = ei - ea;
            if denominator.is_nan() || denominator >= 0.0 {
                return Err(numeric(format!(
                    "a semicanonical virtual or CABS level {ea:.6} lies at or below occupied \
                     level {ei:.6}"
                )));
            }
            energy += 2.0 * f * f / denominator;
        }
    }
    Ok(CabsSingles { energy, cabs })
}

/// The closed-shell Fock matrix over the RI orbitals — the orbital-basis MOs
/// followed by the CABS — and the CABS it was built in.
fn ri_fock(
    ctx: &Ctx,
    reference: &mp2_f12::Reference<'_>,
    auxiliary: &BasisSet,
    cabs_threshold: f64,
) -> Result<(Coef, CabsInfo)> {
    let obs = reference.basis;
    let n = obs.n_functions();
    let nmo = reference.coefficients.cols();
    let o = reference.occupied;
    let union = BasisSet {
        shells: obs
            .shells
            .iter()
            .chain(&auxiliary.shells)
            .cloned()
            .collect(),
        name: format!("{} + {}", obs.name, auxiliary.name),
    };
    let total = union.n_functions();

    let engine = MdEngine::new();
    let one = |operator| {
        engine.one_electron(ctx, reference.molecule, &union, operator, Derivative::Value)
    };
    let overlap = one(OneElectronOperator::Overlap)?;
    let kinetic = one(OneElectronOperator::Kinetic)?;
    let nuclear = one(OneElectronOperator::NuclearAttraction)?;
    let (cabs, smallest) = mp2_f12::cabs(ctx, &overlap, n, cabs_threshold)?;
    let ncabs = cabs.cols;
    let np = nmo + ncabs;

    // RI orbitals: the OBS MOs then the CABS, over the RI basis.
    let mut ri = Coef::zeros(total, np);
    for i in 0..n {
        for p in 0..nmo {
            ri.set(i, p, reference.coefficients.get(i, p));
        }
    }
    for i in 0..total {
        for c in 0..ncabs {
            ri.set(i, nmo + c, cabs.at(i, c));
        }
    }

    // Fock operator over the RI basis from the occupied density.
    let mut density = Coef::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut d = 0.0;
            for i in 0..o {
                d += reference.coefficients.get(mu, i) * reference.coefficients.get(nu, i);
            }
            density.set(mu, nu, 2.0 * d);
        }
    }
    let uoou = f12::run(ctx, Operator::Coulomb, [&union, obs, obs, &union])?;
    let uuoo = f12::run(ctx, Operator::Coulomb, [&union, &union, obs, obs])?;
    ctx.check_cancelled()?;
    let mut fock_ao = Coef::zeros(total, total); // T + V_ne + J − K
    for p in 0..total {
        for q in 0..total {
            let (mut j, mut k) = (0.0, 0.0);
            for mu in 0..n {
                for nu in 0..n {
                    let d = density.at(mu, nu);
                    j += uuoo[((p * total + q) * n + mu) * n + nu] * d;
                    k += uoou[((p * n + mu) * n + nu) * total + q] * d;
                }
            }
            fock_ao.set(p, q, kinetic.get(p, q) + nuclear.get(p, q) + j - 0.5 * k);
        }
    }
    drop((uoou, uuoo));
    Ok((
        ri.sandwich(&fock_ao),
        CabsInfo {
            auxiliary: auxiliary.name.clone(),
            obs_functions: n,
            ri_functions: total,
            retained: ncabs,
            smallest_retained: smallest,
            threshold: cabs_threshold,
        },
    ))
}

/// The basis-set correction of a closed-shell reference: the density
/// correction for the correlation energy and, when `auxiliary` is given, the
/// CABS singles for the Hartree–Fock energy. Add
/// [`BasisSetCorrection::total`] to the total energy of the correlated
/// method (MP2, CCSD, CCSD(T), …) computed in the same basis with the same
/// frozen core.
///
/// # Errors
/// As [`density_correction`] and [`cabs_singles`]; an open-shell molecule is
/// refused here whether or not an auxiliary basis is given.
pub fn run(
    ctx: &Ctx,
    reference: mp2_f12::Reference<'_>,
    eri: &[f64],
    grid: &MolecularGrid,
    auxiliary: Option<&BasisSet>,
    settings: DbbscSettings,
) -> Result<BasisSetCorrection> {
    if reference.molecule.multiplicity != 1 {
        return Err(QError::Unsupported {
            what: "open-shell basis-set correction with CABS singles".into(),
            hint: Some(
                "dbbsc::run is closed shell only; dbbsc::density_correction gives the \
                 density-functional part for ROHF and UHF references"
                    .into(),
            ),
        });
    }
    let density = density_correction(
        ctx,
        &Reference::restricted(reference.basis, reference.coefficients, reference.occupied),
        eri,
        grid,
        settings,
    )?;
    let cabs_singles = auxiliary
        .map(|auxiliary| cabs_singles(ctx, reference, auxiliary, settings.cabs_threshold))
        .transpose()?;
    let singles = cabs_singles.as_ref().map_or(0.0, |s| s.energy);

    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        source: Some(format!(
            "correlation basis-set error left by the {} correction: a fifth of the correction \
             (heuristic; the G2 atomisation-energy errors of Loos et al. 2019 fall to about a \
             seventh with it)",
            settings.on_top.name()
        )),
        ..ErrorTerm::symmetric(
            TermKind::Basis,
            0.2 * density.energy.abs(),
            ConfidenceBasis::Heuristic,
        )
    });
    match &cabs_singles {
        Some(s) => budget.push(ErrorTerm {
            source: Some(format!(
                "CABS incompleteness: the complement is taken from {} ({} orbitals), not an \
                 OptRI set; a tenth of the CABS singles (heuristic)",
                s.cabs.auxiliary, s.cabs.retained
            )),
            ..ErrorTerm::symmetric(
                TermKind::Factorization,
                0.1 * s.energy.abs(),
                ConfidenceBasis::Heuristic,
            )
        }),
        None => budget.push(ErrorTerm {
            source: Some(
                "the Hartree-Fock basis-set error is not corrected (no auxiliary basis for the \
                 CABS singles) and is not estimated here"
                    .into(),
            ),
            ..ErrorTerm::symmetric(TermKind::Basis, 0.0, ConfidenceBasis::Heuristic)
        }),
    }
    Ok(BasisSetCorrection {
        total: density.energy + singles,
        density,
        cabs_singles,
        budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(alpha: f64, beta: f64, interaction: f64) -> PointDensity {
        PointDensity {
            alpha,
            beta,
            grad_alpha: [0.01, 0.0, 0.0],
            grad_beta: [0.01, 0.0, 0.0],
            interaction,
        }
    }

    #[test]
    fn the_uniform_gas_on_top_function_has_its_published_limits() {
        // High density: g0 -> 1/2 (1 - 0.7317 r_s), the slope 2 a_HD.
        let n = |rs: f64| 3.0 / (4.0 * std::f64::consts::PI * rs.powi(3));
        assert!((ueg_on_top(n(1e-6)) - 0.5).abs() < 1e-6);
        let slope = (ueg_on_top(n(1e-4)) - 0.5) / 1e-4;
        assert!((slope + 0.5 * 0.7317).abs() < 1e-4, "{slope}");
        // Hand evaluation of Eq. 46 at r_s = 2 with B = 0.7317 - 0.7524:
        // 1/2 (1 + 0.0207*2 + 0.08193*4 - 0.01277*8 + 0.001859*16) e^{-1.5048}.
        let by_hand = 0.5 * (1.0 + 0.0414 + 0.32772 - 0.10216 + 0.029_744) * (-1.5048_f64).exp();
        // (0.7317 is the slope to four digits; B itself is -0.020730.)
        assert!((ueg_on_top(n(2.0)) - by_hand).abs() < 1e-5);
        // Positive and decreasing over the range molecules sample.
        let mut last = 0.5;
        for k in 1..200 {
            let g = ueg_on_top(n(0.1 * f64::from(k)));
            assert!(g > 0.0 && g < last);
            last = g;
        }
    }

    #[test]
    fn the_functional_interpolates_between_pbe_and_the_on_top_limit() {
        let sqrt_pi = std::f64::consts::PI.sqrt();
        let (a, b) = (0.2, 0.15);
        let pbe = PbeCorrelation
            .evaluate(&Density {
                rho_alpha: a,
                rho_beta: b,
                sigma_aa: 1e-4,
                sigma_ab: 1e-4,
                sigma_bb: 1e-4,
            })
            .e;
        assert!(pbe < 0.0);
        for on_top in [OnTop::Ueg, OnTop::Extrapolated] {
            // mu -> 0: PBE correlation.
            let small = point_value(&point(a, b, 1e-9), on_top);
            assert!((small.energy - pbe).abs() < 1e-12 * pbe.abs().max(1.0));
            // Large mu: 2 sqrt(pi) (1 - sqrt 2) n2 / (3 mu^3).
            let large = point_value(&point(a, b, 30.0), on_top);
            let mu = large.mu.expect("corrected");
            assert!((mu - 0.5 * sqrt_pi * 30.0 / (a * b)).abs() < 1e-9 * mu);
            let pair = match on_top {
                OnTop::Ueg => 4.0 * a * b * ueg_on_top(a + b),
                OnTop::Extrapolated => 2.0 * a * b / (1.0 + 2.0 / (sqrt_pi * mu)),
            };
            let limit =
                2.0 * sqrt_pi * (1.0 - std::f64::consts::SQRT_2) * pair / (3.0 * mu.powi(3));
            assert!((large.energy / limit - 1.0).abs() < 1e-6, "{on_top:?}");
            // Monotone in mu and never positive.
            let mut last = pbe;
            for k in 1..40 {
                let v = point_value(&point(a, b, 0.01 * f64::from(k)), on_top).energy;
                assert!(v <= 0.0 && v > last, "{on_top:?} {k}");
                last = v;
            }
        }
    }

    #[test]
    fn points_without_a_finite_interaction_carry_nothing() {
        // No minority-spin density: W is infinite by definition.
        let v = point_value(&point(0.3, 0.0, 1.0), OnTop::Ueg);
        assert_eq!((v.energy, v.mu, v.uncorrected), (0.0, None, false));
        // Below the density floor.
        let v = point_value(&point(1e-11, 1e-11, 1.0), OnTop::Ueg);
        assert_eq!((v.energy, v.mu, v.uncorrected), (0.0, None, false));
        // f <= 0 with a pair density: dropped and flagged.
        let v = point_value(&point(0.3, 0.2, -1e-3), OnTop::Extrapolated);
        assert_eq!((v.energy, v.mu, v.uncorrected), (0.0, None, true));
    }
}
