//! Wavefunction-in-DFT by projection-based embedding.
//!
//! The method of Manby, Stoll, Goodpaster and Miller. A converged low-level
//! closed-shell calculation on the whole molecule — Kohn–Sham with any
//! functional the SCF driver accepts, or Hartree–Fock — is split into a
//! subsystem `A`, treated again at a higher level, and an environment `B`,
//! kept frozen. Unlike embedding schemes that approximate a non-additive
//! kinetic potential, nothing here is approximate at the low level: with the
//! high level set equal to the low level the total energy of the whole
//! molecule is recovered, which is the method's defining property and the
//! first thing tested.
//!
//! # Partition
//!
//! The occupied orbitals are localised by Pipek–Mezey with Löwdin charges —
//! Jacobi sweeps over orbital pairs, each rotated by the closed-form angle
//! that maximises `Σ_i Σ_atoms q_atom(i)²`, with `q_atom(i)` the population
//! of orbital `i` on the symmetrically orthogonalised functions of an atom.
//! A localised orbital belongs to `A` when more than half of it sits on
//! `A`'s atoms. An orbital within [`AMBIGUITY_BAND`] of one half — a bond cut
//! exactly in the middle — is refused: which side it falls on would be
//! decided by round-off. This gives per-spin densities and, spin-summed,
//! `γ_A = 2 C_A C_Aᵀ` and `γ_B = 2 C_B C_Bᵀ`.
//!
//! # Embedded operator
//!
//! With `g[γ] = J[γ] − (x/2) K[γ] + v_xc[γ]` the low-level two-electron
//! operator (`x` its exact-exchange fraction) and `P_B = S C_B C_Bᵀ S` the
//! projector onto the environment's occupied orbitals,
//!
//! ```text
//! v_emb     = g[γ_A + γ_B] − g[γ_A]
//! h^{A-in-B} = h + v_emb + μ P_B
//! ```
//!
//! The level shift `μ` ([`ProjectionSettings::level_shift`], `1e6` Eh by
//! default) lifts the environment's orbitals out of reach, so the subsystem's
//! electrons stay orthogonal to them without any orbital being deleted.
//! `P_B` is the projector itself, with eigenvalues 0 and 1, so `μ` is the
//! shift an environment orbital receives.
//!
//! The subsystem's `n_A` electron pairs are then converged in `h^{A-in-B}`
//! with the high level's own mean field — Hartree–Fock for a wavefunction
//! method, the low-level functional for a same-level check — in the basis of
//! the reference's own orbitals, where `μ P_B` is exactly diagonal. The
//! chosen wavefunction method runs on that determinant with `h^{A-in-B}` as
//! its one-electron operator and all orbitals, shifted ones included (their
//! amplitudes are of order `1/μ`).
//!
//! # Energy
//!
//! With `E_low[γ] = tr[γ h] + ½ tr[γ (J − (x/2) K)] + E_xc[γ]`,
//!
//! ```text
//! E = E_high[Ψ_A; h^{A-in-B}] − tr[γ_A v_emb] + E_low[γ_A + γ_B] − E_low[γ_A] + E_nuc
//! ```
//!
//! where `E_high[Ψ_A; h^{A-in-B}]` is the high-level energy of the subsystem
//! with `h^{A-in-B}` as its one-electron operator: the embedded determinant's
//! energy plus the correlation energy. Writing the first term as its bare
//! energy plus `tr[γ_Ψ (v_emb + μ P_B)]` shows what this is: the low-level
//! energy with the subsystem's own energy replaced, plus the first-order
//! response `tr[(γ_Ψ − γ_A) v_emb]` of the interaction to the change in the
//! subsystem's density, plus `μ tr[γ_Ψ P_B]`. For a mean-field high level
//! `γ_Ψ` is the embedded determinant's density and this is the expression of
//! the original paper; for a correlated one the correlated density enters
//! through the correlation energy of the embedded Hamiltonian.
//!
//! The last piece, `μ tr[γ_emb P_B]`, vanishes as `μ → ∞` and is what a
//! finite shift costs. To first order in `1/μ` the energy at infinite shift
//! is the energy at `μ` plus that same quantity (the leak is of order
//! `1/μ²`, its penalty and the energy's deficit both of order `1/μ`, and
//! `dE/dμ = tr[γ P_B]` for a variational `γ`). It is reported as
//! [`ProjectionResult::level_shift_correction`] and added in
//! [`ProjectionResult::energy_shift_corrected`]; the headline energy does
//! not include it.
//!
//! # Truncated virtual space
//!
//! [`run_concentric`] hands the correlated method the subsystem's occupied
//! orbitals and the first shells of a concentric localisation of its
//! virtuals (Claudino and Mayhall; `concentric` submodule docs) instead of
//! every orbital. It is opt-in: [`run`] keeps the full space, bit for bit.
//! The environment's level-shifted orbitals are not virtuals and are
//! removed there, so with every shell kept the result differs from
//! [`run`]'s by their contribution, of order `1/μ`.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::cc::{self, CcsdSettings};
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use crate::Reference;
use crate::linear::{self, congruence, mebibytes, symmetrized, trace_product};
use crate::reference::Shape;
use crate::scf::{self, MeanField, ScfSettings};
use crate::solve::{self, Solver};

mod concentric;

pub use concentric::{
    ConcentricSettings, VirtualTruncation, workspace_bytes as concentric_workspace_bytes,
};

/// Half-width of the band around a subsystem population of one half inside
/// which a localised orbital is refused as ambiguous.
pub const AMBIGUITY_BAND: f64 = 0.01;

/// Largest pair rotation, in radians, a localisation sweep may still make
/// when it is declared converged.
pub const LOCALIZATION_TOLERANCE: f64 = 1e-10;

/// Jacobi sweeps the localisation may take.
pub const MAX_LOCALIZATION_SWEEPS: usize = 2000;

/// Size of a pair's share of the localisation functional below which the
/// pair is left alone: the functional is flat there (two orbitals on one
/// atom) and an angle computed from it would be round-off.
const FLAT_PAIR: f64 = 1e-12;

/// The level of theory the subsystem is treated at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighLevel {
    /// The low level itself. The total energy is then the whole molecule's
    /// low-level energy; this is the method's exactness check, not a way to
    /// compute anything new.
    SameAsLowLevel,
    /// A wavefunction method on the embedded Hartree–Fock determinant.
    /// [`Solver::MeanField`] is Hartree–Fock-in-DFT.
    Wavefunction(Solver),
}

/// Settings for a projection-embedding calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectionSettings {
    /// What the subsystem is treated with.
    pub high_level: HighLevel,
    /// The level shift `μ` of the environment's occupied orbitals, in
    /// Hartree.
    pub level_shift: f64,
    /// Convergence of the embedded self-consistent field.
    pub scf: ScfSettings,
    /// Coupled-cluster convergence, and the frozen core of every correlated
    /// method: the lowest embedded orbitals of the subsystem.
    pub ccsd: CcsdSettings,
}

impl Default for ProjectionSettings {
    fn default() -> Self {
        Self {
            high_level: HighLevel::Wavefunction(Solver::CcsdT),
            level_shift: 1e6,
            scf: ScfSettings {
                convergence: 1e-8,
                ..ScfSettings::default()
            },
            ccsd: CcsdSettings::default(),
        }
    }
}

/// What a projection-embedding calculation produced.
#[derive(Debug, Clone)]
pub struct ProjectionResult {
    /// Total energy at the level shift used, nuclear repulsion included.
    pub energy_total: f64,
    /// `energy_total + level_shift_correction`: the first-order estimate of
    /// the energy at infinite level shift.
    pub energy_shift_corrected: f64,
    /// `μ tr[γ_emb P_B]`, evaluated with the embedded determinant's density.
    pub level_shift_correction: f64,
    /// The whole molecule's low-level total energy, recomputed here from the
    /// reference orbitals.
    pub low_level_energy: f64,
    /// `E_low[γ_A]`: the subsystem's low-level electronic energy, in the
    /// bare one-electron operator.
    pub low_level_subsystem_energy: f64,
    /// Electronic energy of the embedded determinant in `h^{A-in-B}`.
    pub embedded_mean_field_energy: f64,
    /// Correlation energy of the high-level method on that determinant.
    pub correlation_energy: f64,
    /// The `(T)` part of the correlation energy, for CCSD(T).
    pub triples_energy: Option<f64>,
    /// `T₁` diagnostic of the subsystem, for the coupled-cluster methods.
    pub t1_diagnostic: Option<f64>,
    /// `−tr[γ_A v_emb]`.
    pub density_correction: f64,
    /// `tr[(γ_emb − γ_A) v_emb]`, with the embedded determinant's density:
    /// how far the subsystem's mean field moved in the embedding potential.
    pub polarization_energy: f64,
    /// Occupied orbitals assigned to the subsystem.
    pub subsystem_orbitals: usize,
    /// Occupied orbitals assigned to the environment.
    pub environment_orbitals: usize,
    /// Population of each localised occupied orbital on the subsystem's
    /// atoms: the subsystem's orbitals first, then the environment's.
    pub subsystem_populations: Vec<f64>,
    /// Jacobi sweeps the localisation took.
    pub localization_sweeps: usize,
    /// Fock builds the embedded self-consistent field took.
    pub scf_iterations: u32,
    /// Largest element of the commutator `FD − DF` it stopped at.
    pub scf_residual: f64,
    /// Exact-exchange fraction of the low level.
    pub exact_exchange: f64,
    /// The low level's name: the functional's, or `hartree-fock`.
    pub low_level: &'static str,
    /// The level shift used.
    pub level_shift: f64,
    /// What the concentric localisation kept of the virtual space; `None`
    /// from [`run`], which keeps all of it.
    pub virtual_truncation: Option<VirtualTruncation>,
}

/// A subsystem converged in its embedding potential, before any correlated
/// treatment.
#[derive(Debug, Clone)]
pub(crate) struct Embedded {
    /// Occupied orbitals of the subsystem.
    pub(crate) subsystem: usize,
    /// Occupied orbitals of the environment.
    pub(crate) environment: usize,
    /// `h + v_emb + μ P_B` in the atomic-orbital basis.
    pub(crate) one_body: Matrix<f64>,
    /// The embedded canonical orbitals, `nbf × nmo`, ascending in energy:
    /// the subsystem's occupied first, the level-shifted ones last.
    pub(crate) coefficients: Matrix<f64>,
    /// Their energies.
    pub(crate) orbital_energies: Vec<f64>,
    /// Electronic energy of the embedded determinant in `one_body`.
    pub(crate) mean_field_energy: f64,
    /// `μ tr[γ_emb P_B]`.
    pub(crate) leak: f64,
    /// `E_low[γ_A + γ_B]`, electronic.
    pub(crate) low_full: f64,
    /// `E_low[γ_A]`, electronic.
    pub(crate) low_subsystem: f64,
    /// `−tr[γ_A v_emb]`.
    pub(crate) density_correction: f64,
    /// `tr[(γ_emb − γ_A) v_emb]`.
    pub(crate) polarization: f64,
    /// Subsystem populations of the localised orbitals, subsystem first.
    pub(crate) populations: Vec<f64>,
    /// Localisation sweeps.
    pub(crate) sweeps: usize,
    /// Embedded SCF iterations.
    pub(crate) iterations: u32,
    /// Embedded SCF residual.
    pub(crate) residual: f64,
    /// Exact-exchange fraction of the low level.
    pub(crate) exact_exchange: f64,
    /// Name of the low level.
    pub(crate) low_level: &'static str,
}

impl Embedded {
    /// What to add to a high-level energy of the subsystem in `one_body`
    /// to get the molecule's electronic energy.
    pub(crate) fn add_back(&self) -> f64 {
        self.density_correction + self.low_full - self.low_subsystem
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/projection".into(),
        message,
    }
}

/// The low level's two-electron operator and energy.
struct LowLevel<'a> {
    /// The exchange-correlation term; `None` for Hartree–Fock.
    xc: Option<&'a dyn FockContribution>,
    /// Exact-exchange fraction.
    exchange: f64,
    /// The molecule's integrals.
    eri: &'a [f64],
}

impl<'a> LowLevel<'a> {
    /// The low level of a reference: a functional's term, or Hartree–Fock.
    fn new(xc: Option<&'a dyn FockContribution>, eri: &'a [f64]) -> Result<Self> {
        let exchange = xc.map_or(1.0, FockContribution::exact_exchange);
        if !(exchange.is_finite() && (0.0..=1.0).contains(&exchange)) {
            return Err(invalid(
                "embed.projection.low_level",
                format!("the exact-exchange fraction must lie in [0, 1]; got {exchange}"),
            ));
        }
        Ok(Self { xc, exchange, eri })
    }

    /// `g[γ]` and `½ tr[γ (J − (x/2) K)] + E_xc[γ]` for a spin-summed
    /// density.
    fn evaluate(&self, ctx: &Ctx, gamma: &Matrix<f64>) -> Result<(Matrix<f64>, f64)> {
        let (coulomb, exchange) = linear::coulomb_exchange(ctx, self.eri, gamma)?;
        let mut g = coulomb.axpy(-0.5 * self.exchange, &exchange)?;
        let mut energy = 0.5 * trace_product(gamma, &g);
        if let Some(xc) = self.xc {
            let evaluated = xc.evaluate(ctx, &Density::Restricted(gamma))?;
            let Some(potential) = evaluated.fock else {
                return Err(QError::Unsupported {
                    what: format!(
                        "projection embedding with the energy-only term `{}` as the low level",
                        xc.name()
                    ),
                    hint: Some(
                        "the low level must be a functional of the density with a potential; \
                         a dispersion correction is added to the total afterwards, not embedded"
                            .into(),
                    ),
                });
            };
            g = g.axpy(1.0, potential.alpha())?;
            energy += evaluated.energy;
        }
        if !energy.is_finite() || !g.all_finite() {
            return Err(numeric(
                "the low-level operator or energy is not finite".into(),
            ));
        }
        Ok((symmetrized(&g), energy))
    }
}

/// Occupied orbitals localised and divided between subsystem and
/// environment.
struct Partition {
    /// The subsystem's localised orbitals, `nbf × n_A`.
    subsystem: Matrix<f64>,
    /// The environment's, `nbf × n_B`.
    environment: Matrix<f64>,
    /// Subsystem populations, subsystem orbitals first.
    populations: Vec<f64>,
    /// Sweeps taken.
    sweeps: usize,
}

/// Pipek–Mezey localisation with Löwdin charges, then assignment by
/// population on the subsystem's atoms.
fn partition(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: Shape,
    in_subsystem: &[bool],
) -> Result<Partition> {
    let (nbf, occupied) = (shape.nbf, shape.occupied);
    let half = linear::lowdin(ctx, reference.overlap)?.half;
    let mut c = linear::columns(reference.coefficients, 0..occupied)?;
    // The same orbitals in the orthogonalised basis, rotated alongside.
    let mut t = half.matmul(&c)?;
    let atoms = reference.function_atoms;

    let mut sweeps = 0;
    let mut by_atom = vec![[0.0_f64; 3]; reference.atoms];
    loop {
        ctx.check_cancelled()?;
        let mut largest = 0.0_f64;
        for i in 0..occupied {
            for j in (i + 1)..occupied {
                by_atom.fill([0.0; 3]);
                for mu in 0..nbf {
                    let (x, y) = (t.get(mu, i), t.get(mu, j));
                    let entry = &mut by_atom[atoms[mu]];
                    entry[0] += x * x;
                    entry[1] += y * y;
                    entry[2] += x * y;
                }
                // The pair's share of the functional is a cos4θ + b sin4θ
                // plus a constant; it is largest at 4θ = atan2(b, a).
                let (mut a, mut b) = (0.0, 0.0);
                for [qii, qjj, qij] in &by_atom {
                    let d = 0.5 * (qii - qjj);
                    a += 0.5 * (d * d - qij * qij);
                    b += d * qij;
                }
                if a.hypot(b) < FLAT_PAIR {
                    continue;
                }
                let theta = 0.25 * b.atan2(a);
                if theta.abs() < LOCALIZATION_TOLERANCE {
                    continue;
                }
                largest = largest.max(theta.abs());
                let (sine, cosine) = theta.sin_cos();
                for m in [&mut c, &mut t] {
                    for mu in 0..nbf {
                        let (x, y) = (m.get(mu, i), m.get(mu, j));
                        m.set(mu, i, cosine * x + sine * y);
                        m.set(mu, j, -sine * x + cosine * y);
                    }
                }
            }
        }
        sweeps += 1;
        if largest < LOCALIZATION_TOLERANCE {
            break;
        }
        if sweeps >= MAX_LOCALIZATION_SWEEPS {
            return Err(numeric(format!(
                "the orbital localisation did not converge in {MAX_LOCALIZATION_SWEEPS} sweeps: \
                 the last still rotated a pair by {largest:.3e} rad"
            )));
        }
    }

    let mut inside = Vec::new();
    let mut outside = Vec::new();
    for i in 0..occupied {
        let mut population = 0.0;
        for mu in 0..nbf {
            if in_subsystem[atoms[mu]] {
                population += t.get(mu, i) * t.get(mu, i);
            }
        }
        if (population - 0.5).abs() < AMBIGUITY_BAND {
            return Err(QError::Unsupported {
                what: format!(
                    "a subsystem boundary through the middle of a localised orbital: orbital \
                     {i} has {population:.4} of its density on the subsystem's atoms"
                ),
                hint: Some(
                    "which side it belongs to would be decided by round-off; move the boundary \
                     so that no bond is cut symmetrically"
                        .into(),
                ),
            });
        }
        if population > 0.5 {
            inside.push((i, population));
        } else {
            outside.push((i, population));
        }
    }
    let populations = inside.iter().chain(&outside).map(|(_, p)| *p).collect();
    Ok(Partition {
        subsystem: linear::columns(&c, inside.iter().map(|(i, _)| *i))?,
        environment: linear::columns(&c, outside.iter().map(|(i, _)| *i))?,
        populations,
        sweeps,
    })
}

/// `2 C Cᵀ`.
fn spin_summed(c: &Matrix<f64>) -> Result<Matrix<f64>> {
    let product = c.matmul(&c.transpose())?;
    Ok(symmetrized(&product.axpy(1.0, &product)?))
}

/// Storage a projection embedding is admitted for, in bytes: forty
/// `nbf × nbf` matrices, rounded up to a mebibyte. The caller's integrals
/// are additional and the correlated method admits its own workspace.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize) -> Result<u64> {
    mebibytes(linear::squares(40, nbf))
}

/// Refuse settings and a subsystem that cannot be honoured.
fn check(
    reference: &Reference<'_>,
    subsystem: &[usize],
    settings: &ProjectionSettings,
) -> Result<Vec<bool>> {
    if !(settings.level_shift.is_finite()
        && settings.level_shift >= 1e2
        && settings.level_shift <= 1e8)
    {
        return Err(invalid(
            "embed.projection.level_shift",
            format!(
                "the level shift must lie in [1e2, 1e8] Eh; got {:e}. Below that the \
                 environment's orbitals are not out of reach, above it the shift costs every \
                 other number its digits",
                settings.level_shift
            ),
        ));
    }
    settings.scf.validate()?;
    if subsystem.is_empty() {
        return Err(invalid(
            "embed.projection.subsystem",
            "the subsystem has no atoms".into(),
        ));
    }
    let mut inside = vec![false; reference.atoms];
    for &atom in subsystem {
        if atom >= reference.atoms {
            return Err(invalid(
                "embed.projection.subsystem",
                format!(
                    "the subsystem names atom {atom}; the molecule has {} atoms, numbered from 0",
                    reference.atoms
                ),
            ));
        }
        if inside[atom] {
            return Err(invalid(
                "embed.projection.subsystem",
                format!("the subsystem names atom {atom} twice"),
            ));
        }
        inside[atom] = true;
    }
    Ok(inside)
}

/// The working basis: the reference's own orbitals, the subsystem's
/// localised ones first, then the environment's, then the virtuals. The
/// environment's projector is diagonal in it.
fn working_basis(reference: &Reference<'_>, shape: Shape, parts: &Partition) -> Matrix<f64> {
    let (n_a, n_b) = (parts.subsystem.cols(), parts.environment.cols());
    let mut basis = Matrix::zeros(shape.nbf, shape.nmo);
    for (slot, (source, column)) in (0..n_a)
        .map(|k| (&parts.subsystem, k))
        .chain((0..n_b).map(|k| (&parts.environment, k)))
        .chain((shape.occupied..shape.nmo).map(|k| (reference.coefficients, k)))
        .enumerate()
    {
        for mu in 0..shape.nbf {
            basis.set(mu, slot, source.get(mu, column));
        }
    }
    basis
}

/// Converge the subsystem's `pairs` electron pairs in the working basis,
/// from the localised subsystem orbitals, with `term` as the two-electron
/// operator.
fn embedded_scf(
    ctx: &Ctx,
    basis: &Matrix<f64>,
    h_work: &Matrix<f64>,
    pairs: usize,
    term: &LowLevel<'_>,
    settings: ScfSettings,
) -> Result<MeanField> {
    let n = h_work.rows();
    let mut guess = Matrix::zeros(n, n);
    for k in 0..pairs {
        guess.set(k, k, 1.0);
    }
    let transposed = basis.transpose();
    scf::solve(
        ctx,
        "embed/projection/embedded-scf",
        h_work,
        pairs,
        Some(&guess),
        settings,
        &mut |density| {
            let ao = basis.matmul(density)?.matmul(&transposed)?;
            let gamma = symmetrized(&ao.axpy(1.0, &ao)?);
            let (g, energy) = term.evaluate(ctx, &gamma)?;
            Ok((congruence(&g, basis)?, energy))
        },
    )
}

/// Localise, partition, build the embedding potential and converge the
/// subsystem's determinant in it.
///
/// # Errors
/// As [`run`], without the correlated method's.
pub(crate) fn embed(
    ctx: &Ctx,
    reference: &Reference<'_>,
    low_level: Option<&dyn FockContribution>,
    subsystem: &[usize],
    settings: &ProjectionSettings,
) -> Result<Embedded> {
    ctx.check_cancelled()?;
    let in_subsystem = check(reference, subsystem, settings)?;
    let shape = reference.validate("projection embedding")?;
    let low = LowLevel::new(low_level, reference.eri)?;
    let exchange = low.exchange;
    let _workspace = Reservation::new(ctx, workspace_bytes(shape.nbf)?)?;

    let parts = partition(ctx, reference, shape, &in_subsystem)?;
    let (n_a, n_b) = (parts.subsystem.cols(), parts.environment.cols());
    if n_a == 0 {
        return Err(invalid(
            "embed.projection.subsystem",
            "no occupied orbital localises on the subsystem's atoms: there is nothing to \
             treat at the high level"
                .into(),
        ));
    }
    let gamma_a = spin_summed(&parts.subsystem)?;
    let gamma_b = if n_b == 0 {
        Matrix::zeros(shape.nbf, shape.nbf)
    } else {
        spin_summed(&parts.environment)?
    };
    let gamma_full = gamma_a.axpy(1.0, &gamma_b)?;

    let h = reference.core_hamiltonian;
    let (g_full, two_full) = low.evaluate(ctx, &gamma_full)?;
    let (g_a, two_a) = low.evaluate(ctx, &gamma_a)?;
    let v_emb = g_full.axpy(-1.0, &g_a)?;
    let low_full = trace_product(&gamma_full, h) + two_full;
    let low_subsystem = trace_product(&gamma_a, h) + two_a;
    let density_correction = -trace_product(&gamma_a, &v_emb);

    let basis = working_basis(reference, shape, &parts);
    let h_bare_embedded = h.axpy(1.0, &v_emb)?;
    let mut h_work = congruence(&h_bare_embedded, &basis)?;
    for b in n_a..n_a + n_b {
        h_work.set(b, b, h_work.get(b, b) + settings.level_shift);
    }
    let hartree_fock = LowLevel {
        xc: None,
        exchange: 1.0,
        eri: reference.eri,
    };
    let term = if settings.high_level == HighLevel::SameAsLowLevel {
        &low
    } else {
        &hartree_fock
    };
    let mean_field = embedded_scf(ctx, &basis, &h_work, n_a, term, settings.scf)?;

    let mut leaked = 0.0;
    for b in n_a..n_a + n_b {
        leaked += mean_field.density.get(b, b);
    }
    let leak = 2.0 * settings.level_shift * leaked;
    let embedded_ao = basis
        .matmul(&mean_field.density)?
        .matmul(&basis.transpose())?;
    let gamma_embedded = symmetrized(&embedded_ao.axpy(1.0, &embedded_ao)?);
    let polarization = trace_product(&gamma_embedded.axpy(-1.0, &gamma_a)?, &v_emb);

    // The projector in atomic orbitals, for methods that take the operator
    // there: μ S C_B C_Bᵀ S.
    let one_body = if n_b == 0 {
        h_bare_embedded
    } else {
        let sc = reference.overlap.matmul(&parts.environment)?;
        let projector = sc.matmul(&sc.transpose())?;
        symmetrized(&h_bare_embedded.axpy(settings.level_shift, &projector)?)
    };
    let coefficients = basis.matmul(&mean_field.coefficients)?;
    if !mean_field.energy.is_finite() || !polarization.is_finite() || !coefficients.all_finite() {
        return Err(numeric(
            "the embedded determinant or its energy is not finite".into(),
        ));
    }
    Ok(Embedded {
        subsystem: n_a,
        environment: n_b,
        one_body,
        coefficients,
        orbital_energies: mean_field.orbital_energies,
        mean_field_energy: mean_field.energy,
        leak,
        low_full,
        low_subsystem,
        density_correction,
        polarization,
        populations: parts.populations,
        sweeps: parts.sweeps,
        iterations: mean_field.iterations,
        residual: mean_field.residual,
        exact_exchange: exchange,
        low_level: low_level.map_or("hartree-fock", FockContribution::name),
    })
}

/// Projection embedding of the atoms `subsystem` of `reference` in the rest.
///
/// `reference` must be the converged closed-shell determinant of the low
/// level: Kohn–Sham orbitals of `low_level` when one is given — the same
/// functional and grid object the SCF was run with — or Hartree–Fock
/// orbitals when it is `None`. This function cannot tell whether the
/// orbitals belong to the functional it is handed; the caller who ran the
/// SCF can, and [`ProjectionResult::low_level_energy`] is there to compare
/// with that SCF's energy.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell reference, a subsystem boundary
/// through the middle of a localised orbital, an energy-only low-level term
/// and anything the high-level method refuses (its size ceiling, a
/// non-canonical reference for `(T)`); [`QError::InvalidInput`] for an
/// inconsistent reference, a subsystem that is empty, names an atom twice or
/// an atom the molecule does not have, or holds no occupied orbital, and
/// settings out of range;
/// [`QError::Numeric`] for a localisation that does not converge;
/// [`QError::ScfNoConvergence`] from the embedded self-consistent field;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    low_level: Option<&dyn FockContribution>,
    subsystem: &[usize],
    settings: ProjectionSettings,
) -> Result<ProjectionResult> {
    embed_and_correlate(ctx, reference, low_level, subsystem, settings, None)
}

/// [`run`] with the correlated method restricted to the subsystem's occupied
/// orbitals and the first `concentric.shells` shells of a concentric
/// localisation of its virtual orbitals (module docs).
/// [`ProjectionResult::virtual_truncation`] reports what was retained.
///
/// # Errors
/// As [`run`], and [`QError::InvalidInput`] for no shells, a threshold
/// outside `(0, 1e-2]`, and a high level that is not a correlated
/// wavefunction method — there is then no virtual space to truncate;
/// [`QError::Numeric`] when the environment's level-shifted orbitals cannot
/// be told from the subsystem's virtuals.
pub fn run_concentric(
    ctx: &Ctx,
    reference: &Reference<'_>,
    low_level: Option<&dyn FockContribution>,
    subsystem: &[usize],
    settings: ProjectionSettings,
    concentric: ConcentricSettings,
) -> Result<ProjectionResult> {
    concentric::check(&concentric)?;
    if matches!(
        settings.high_level,
        HighLevel::SameAsLowLevel | HighLevel::Wavefunction(Solver::MeanField)
    ) {
        return Err(invalid(
            "embed.projection.concentric",
            "a truncated virtual space needs a correlated high level (MP2, CCSD, CCSD(T) or \
             exact diagonalisation): a mean-field high level uses no virtual orbital"
                .into(),
        ));
    }
    embed_and_correlate(
        ctx,
        reference,
        low_level,
        subsystem,
        settings,
        Some(concentric),
    )
}

/// [`run`] and [`run_concentric`].
fn embed_and_correlate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    low_level: Option<&dyn FockContribution>,
    subsystem: &[usize],
    settings: ProjectionSettings,
    concentric: Option<ConcentricSettings>,
) -> Result<ProjectionResult> {
    let ctx = ctx.child("embed/projection");
    let embedded = embed(&ctx, reference, low_level, subsystem, &settings)?;
    let truncated = match concentric {
        None => None,
        Some(concentric) => {
            let inside = check(reference, subsystem, &settings)?;
            Some(concentric::truncate(
                &ctx,
                reference,
                &inside,
                &embedded,
                settings.level_shift,
                &concentric,
            )?)
        }
    };
    let (coefficients, orbital_energies) = truncated.as_ref().map_or(
        (&embedded.coefficients, &embedded.orbital_energies),
        |kept| (&kept.coefficients, &kept.orbital_energies),
    );
    let correlated = match settings.high_level {
        HighLevel::SameAsLowLevel | HighLevel::Wavefunction(Solver::MeanField) => None,
        HighLevel::Wavefunction(solver) => {
            let subsystem_reference = cc::Reference {
                core_hamiltonian: &embedded.one_body,
                overlap: reference.overlap,
                eri: reference.eri,
                coefficients,
                alpha: embedded.subsystem,
                beta: embedded.subsystem,
            };
            Some(solve::correlation(
                &ctx,
                &subsystem_reference,
                orbital_energies,
                embedded.mean_field_energy,
                solver,
                settings.ccsd,
            )?)
        }
    };
    let correlation_energy = correlated.as_ref().map_or(0.0, |c| c.correlation);
    let energy_total = reference.nuclear_repulsion
        + embedded.mean_field_energy
        + correlation_energy
        + embedded.add_back();
    if !energy_total.is_finite() {
        return Err(numeric("the embedding energy is not finite".into()));
    }
    ctx.check_cancelled()?;
    Ok(ProjectionResult {
        energy_total,
        energy_shift_corrected: energy_total + embedded.leak,
        level_shift_correction: embedded.leak,
        low_level_energy: reference.nuclear_repulsion + embedded.low_full,
        low_level_subsystem_energy: embedded.low_subsystem,
        embedded_mean_field_energy: embedded.mean_field_energy,
        correlation_energy,
        triples_energy: correlated.as_ref().and_then(|c| c.triples),
        t1_diagnostic: correlated.as_ref().and_then(|c| c.t1_diagnostic),
        density_correction: embedded.density_correction,
        polarization_energy: embedded.polarization,
        subsystem_orbitals: embedded.subsystem,
        environment_orbitals: embedded.environment,
        subsystem_populations: embedded.populations,
        localization_sweeps: embedded.sweeps,
        scf_iterations: embedded.iterations,
        scf_residual: embedded.residual,
        exact_exchange: embedded.exact_exchange,
        low_level: embedded.low_level,
        level_shift: settings.level_shift,
        virtual_truncation: truncated.map(|kept| kept.report),
    })
}
