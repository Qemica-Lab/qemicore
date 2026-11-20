//! Neutral excitations of closed-shell molecules from the Bethe–Salpeter
//! equation on top of G₀W₀. **Research track**, not a deliverable.
//!
//! # What is computed
//!
//! The Bethe–Salpeter equation with the statically screened interaction of
//! the reference, in the occupied–virtual pair space and the Casida form
//! every molecular BSE code uses (Blase, Duchemin and Jacquemin 2018):
//!
//! ```text
//! | A  B | |X|     | 1  0 | |X|
//! | B  A | |Y| = Ω | 0 −1 | |Y|
//!
//! A_{ia,jb} = δ_ij δ_ab (E_a − E_i) + 2κ (ia|jb) − W_{ij,ab}
//! B_{ia,jb} =                         2κ (ia|jb) − W_{ib,ja}
//! W_{pq,rs} = Σ_PQ B^P_pq [(1 − Π(0))⁻¹]_PQ B^Q_rs
//! ```
//!
//! with `E` the quasiparticle energies (from [`crate::gw`]), `κ = 1` for
//! singlets and `0` for triplets, `(ia|jb)` the bare exchange term and
//! `W(ω = 0)` the static RPA-screened Coulomb interaction of the reference
//! ([`crate::gw::screening::static_screening`]), built from the mean-field
//! orbital energies as in G₀W₀. The Tamm–Dancoff approximation keeps `A`
//! alone; the full problem is solved in its symmetric form
//! `(A−B)^{1/2}(A+B)(A−B)^{1/2} F = Ω² F`, which needs both `A ± B`
//! positive definite and refuses otherwise ([`QError::ScfUnstable`], as the
//! TDDFT solver does): a triplet instability of the screened kernel is not
//! rare and is a statement about the system.
//!
//! The limits that tie this to methods the workspace already has, and that
//! `tests/gw.rs` checks: with the screening switched off
//! ([`Screening::Unscreened`], `W = v`) and the Hartree–Fock orbital
//! energies in place of `E`, `A` and `B` are those of TDHF, and the
//! Tamm–Dancoff problem is CIS.
//!
//! Everything is dense, `O((ov)²)` memory and `O((ov)³)` time, which bounds
//! this to tiny molecules ([`DENSE_CEILING`]).
//!
//! # Error budget
//!
//! Per excitation, heuristic: half the excitonic shift `|Ω − (E_a − E_i)|`
//! of the dominant pair as the method term (static screening, no dynamical
//! correction to the kernel), and the fitting term of [`crate::gw`]. The
//! error of the quasiparticle energies the caller supplies is not carried —
//! it enters `Ω` almost one for one, and the caller has it on each
//! [`crate::gw::Quasiparticle`].
//!
//! # What is not here
//!
//! - Open shells (refused by name), spin–orbit coupling.
//! - Dynamical screening of the kernel, and `W` from the quasiparticle
//!   energies instead of the mean-field ones.
//! - Oscillator strengths: the transition dipoles need the dipole integrals,
//!   which a caller at the workflow level has; the eigenvectors are not
//!   returned yet.
//! - An iterative (Davidson) solver; the dense one is all there is.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::gw::mo::{MoTensor, admit};
use crate::gw::screening;
use crate::gw::{Interaction, METHOD_FRACTION};

/// Most occupied–virtual pairs the dense problem is formed for.
pub const DENSE_CEILING: usize = 1200;

/// Spin symmetry of the excitations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// Singlets: the bare exchange term `2(ia|jb)` is in the kernel.
    Singlet,
    /// Triplets: it is not.
    Triplet,
}

/// The screening of the direct kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screening {
    /// `W(ω = 0)` from the RPA of the reference: the BSE.
    Static,
    /// The bare Coulomb interaction: TDHF (CIS under Tamm–Dancoff) when the
    /// diagonal is the Hartree–Fock one. A validation limit.
    Unscreened,
}

/// Settings of a BSE calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BseSettings {
    /// Singlet or triplet.
    pub spin: Spin,
    /// Tamm–Dancoff approximation (`B = 0`).
    pub tamm_dancoff: bool,
    /// Lowest excitations returned.
    pub states: usize,
    /// Lowest orbitals excluded from the pair space and the screening.
    pub frozen_core: Option<usize>,
    /// The screening of the direct term.
    pub screening: Screening,
}

#[allow(clippy::derivable_impls)]
impl Default for BseSettings {
    fn default() -> Self {
        Self {
            spin: Spin::Singlet,
            tamm_dancoff: false, // full BSE
            states: 5,
            frozen_core: None, // all-electron
            screening: Screening::Static,
        }
    }
}

/// The reference of a BSE calculation.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// MO coefficients, `nbf × nmo`.
    pub coefficients: &'a Matrix<f64>,
    /// Mean-field orbital energies, which screen `W`.
    pub orbital_energies: &'a [f64],
    /// Quasiparticle energies of every orbital, the diagonal of `A`
    /// (e.g. [`crate::gw::GwResult::spectrum`]).
    pub quasiparticle_energies: &'a [f64],
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// Unpaired electrons; anything but zero is refused.
    pub unpaired: usize,
}

/// One excitation.
#[derive(Debug, Clone)]
pub struct Excitation {
    /// Excitation energy `Ω`, Hartree.
    pub energy: f64,
    /// Occupied orbital of the dominant pair.
    pub hole: usize,
    /// Virtual orbital of the dominant pair.
    pub particle: usize,
    /// `|X_ia|²` of the dominant pair.
    pub weight: f64,
    /// The error budget of `energy`.
    pub budget: Budget,
}

/// What a BSE calculation produced.
#[derive(Debug, Clone)]
pub struct BseResult {
    /// The lowest excitations, ascending.
    pub excitations: Vec<Excitation>,
    /// Their spin.
    pub spin: Spin,
    /// Whether `B` was dropped.
    pub tamm_dancoff: bool,
    /// The screening used.
    pub screening: Screening,
    /// Occupied–virtual pairs.
    pub dimension: usize,
    /// `E_LUMO − E_HOMO` of the quasiparticle energies, Hartree.
    pub quasiparticle_gap: f64,
    /// Orbitals excluded.
    pub frozen_core: usize,
}

fn check(
    interaction: &Interaction<'_>,
    reference: &Reference<'_>,
    settings: &BseSettings,
) -> Result<usize> {
    if reference.unpaired != 0 {
        return Err(QError::Unsupported {
            what: "open-shell BSE".into(),
            hint: Some("closed-shell references only".into()),
        });
    }
    let nmo = reference.coefficients.cols();
    let invalid = |field: &str, message: String| QError::InvalidInput {
        field: field.into(),
        message,
    };
    if reference.orbital_energies.len() != nmo || reference.quasiparticle_energies.len() != nmo {
        return Err(invalid(
            "bse.reference",
            format!(
                "{nmo} orbitals, {} orbital energies and {} quasiparticle energies",
                reference.orbital_energies.len(),
                reference.quasiparticle_energies.len()
            ),
        ));
    }
    if reference.occupied == 0 || reference.occupied >= nmo {
        return Err(invalid(
            "bse.reference.occupied",
            format!("{} occupied of {nmo} orbitals", reference.occupied),
        ));
    }
    if interaction.nbf != reference.coefficients.rows() {
        return Err(invalid(
            "bse.interaction",
            format!(
                "the interaction is over {} basis functions and the orbitals over {}",
                interaction.nbf,
                reference.coefficients.rows()
            ),
        ));
    }
    let frozen = settings.frozen_core.unwrap_or(0);
    if frozen >= reference.occupied {
        return Err(invalid(
            "bse.frozen_core",
            format!(
                "{frozen} frozen of {} occupied orbitals leaves no pair",
                reference.occupied
            ),
        ));
    }
    let pairs = (reference.occupied - frozen) * (nmo - reference.occupied);
    if pairs > DENSE_CEILING {
        return Err(QError::Unsupported {
            what: format!(
                "dense BSE over {pairs} occupied-virtual pairs (ceiling {DENSE_CEILING})"
            ),
            hint: Some("freeze the core or use a smaller basis".into()),
        });
    }
    if settings.states == 0 || settings.states > pairs {
        return Err(invalid(
            "bse.states",
            format!("{} states from {pairs} pairs", settings.states),
        ));
    }
    for i in frozen..reference.occupied {
        for a in reference.occupied..nmo {
            let gap = reference.quasiparticle_energies[a] - reference.quasiparticle_energies[i];
            if !(gap.is_finite() && gap > 0.0) {
                return Err(invalid(
                    "bse.reference.quasiparticle_energies",
                    format!("level {a} is at or below occupied level {i} (gap {gap:.3e} Ha)"),
                ));
            }
        }
    }
    Ok(frozen)
}

/// `Σ_P x^P_pq y^P_rs` for row-major three-index arrays over all MOs.
fn contract(x: &MoTensor, y: &MoTensor, p: usize, q: usize, r: usize, s: usize) -> f64 {
    (0..x.naux).map(|k| x.get(k, p, q) * y.get(k, r, s)).sum()
}

/// `S^{±1/2}` of a symmetric positive definite matrix from its
/// eigendecomposition, refusing a non-positive eigenvalue.
fn half_powers(ctx: &Ctx, m: &Matrix<f64>, spin: Spin) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let (values, vectors) = linalg::eigh(ctx, m)?;
    if let Some(&lowest) = values.first()
        && (lowest <= 0.0 || lowest.is_nan())
    {
        return Err(QError::ScfUnstable {
            kind: format!(
                "BSE {} imaginary-rotation (A-B; full BSE needs it positive definite, the \
                 Tamm-Dancoff problem does not)",
                spin_name(spin)
            ),
            lowest_eigenvalue: lowest,
        });
    }
    let n = values.len();
    let mut root = Matrix::zeros(n, n);
    let mut inverse = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let (mut a, mut b) = (0.0, 0.0);
            for (k, v) in values.iter().enumerate() {
                let product = vectors.get(i, k) * vectors.get(j, k);
                a += product * v.sqrt();
                b += product / v.sqrt();
            }
            root.set(i, j, a);
            root.set(j, i, a);
            inverse.set(i, j, b);
            inverse.set(j, i, b);
        }
    }
    Ok((root, inverse))
}

fn spin_name(spin: Spin) -> &'static str {
    match spin {
        Spin::Singlet => "singlet",
        Spin::Triplet => "triplet",
    }
}

/// `B̃^k_pq = Σ_P L_Pk B^P_pq` with `(1 − Π(0))⁻¹ = L Lᵀ`: the three-index
/// factor of the statically screened interaction.
fn screened_factor(
    ctx: &Ctx,
    mo: &MoTensor,
    energies: &[f64],
    frozen: usize,
    occupied: usize,
) -> Result<MoTensor> {
    let (naux, nmo) = (mo.naux, mo.nmo);
    let gaps = screening::gaps(energies, frozen, occupied)?;
    let ov = mo.occupied_virtual(frozen, occupied);
    let mut w = screening::screened(ctx, &ov, naux, &gaps, 0.0)?;
    screening::cholesky(naux, &mut w, "bse static screening")?;
    admit(ctx, naux * nmo * nmo)?;
    let block = nmo * nmo;
    let mut data = vec![0.0; naux * block];
    for k in 0..naux {
        ctx.check_cancelled()?;
        let out = &mut data[k * block..(k + 1) * block];
        for p in k..naux {
            let l = w[p * naux + k];
            for (acc, b) in out.iter_mut().zip(&mo.data[p * block..(p + 1) * block]) {
                *acc += l * b;
            }
        }
    }
    Ok(MoTensor { naux, nmo, data })
}

/// `A` and `B` (zero under Tamm–Dancoff) over the pairs `(i, a)`, indexed
/// `(i − frozen)·nvir + (a − occupied)`.
fn matrices(
    ctx: &Ctx,
    bare: &MoTensor,
    screened: &MoTensor,
    levels: &[f64],
    frozen: usize,
    occupied: usize,
    settings: &BseSettings,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let nmo = bare.nmo;
    let nvir = nmo - occupied;
    let n = (occupied - frozen) * nvir;
    let kappa = match settings.spin {
        Spin::Singlet => 2.0,
        Spin::Triplet => 0.0,
    };
    admit(ctx, 4 * n * n)?;
    let index = |i: usize, a: usize| (i - frozen) * nvir + (a - occupied);
    let mut a_matrix = Matrix::zeros(n, n);
    let mut b_matrix = Matrix::zeros(n, n);
    for i in frozen..occupied {
        ctx.check_cancelled()?;
        for a in occupied..nmo {
            let x = index(i, a);
            for j in frozen..occupied {
                for b in occupied..nmo {
                    let y = index(j, b);
                    if y > x {
                        continue;
                    }
                    let exchange = kappa * contract(bare, bare, i, a, j, b);
                    let mut value = exchange - contract(screened, screened, i, j, a, b);
                    if x == y {
                        value += levels[a] - levels[i];
                    }
                    a_matrix.set(x, y, value);
                    a_matrix.set(y, x, value);
                    if !settings.tamm_dancoff {
                        let coupling = exchange - contract(screened, screened, i, b, j, a);
                        b_matrix.set(x, y, coupling);
                        b_matrix.set(y, x, coupling);
                    }
                }
            }
        }
    }
    Ok((a_matrix, b_matrix))
}

/// The full problem in its symmetric form: excitation energies and the `X`
/// amplitudes in columns, ascending.
fn full(
    ctx: &Ctx,
    a_matrix: &Matrix<f64>,
    b_matrix: &Matrix<f64>,
    spin: Spin,
) -> Result<(Vec<f64>, Matrix<f64>)> {
    let n = a_matrix.rows();
    let minus = a_matrix.axpy(-1.0, b_matrix)?;
    let plus = a_matrix.axpy(1.0, b_matrix)?;
    let (root, inverse) = half_powers(ctx, &minus, spin)?;
    let m = symmetrise(&root.matmul(&plus)?.matmul(&root)?);
    let (squares, f) = linalg::eigh(ctx, &m)?;
    if let Some(&lowest) = squares.first()
        && (lowest <= 0.0 || lowest.is_nan())
    {
        return Err(QError::ScfUnstable {
            kind: format!(
                "BSE {} real (A+B; the value is omega squared of the full problem)",
                spin_name(spin)
            ),
            lowest_eigenvalue: lowest,
        });
    }
    let omegas: Vec<f64> = squares.iter().map(|w| w.sqrt()).collect();
    // X + Y = S F / √Ω, X − Y = √Ω S⁻¹ F, X = half the sum.
    let t = root.matmul(&f)?;
    let u = inverse.matmul(&f)?;
    let mut x = Matrix::zeros(n, n);
    for (s, omega) in omegas.iter().enumerate() {
        for k in 0..n {
            x.set(
                k,
                s,
                0.5 * (t.get(k, s) / omega.sqrt() + u.get(k, s) * omega.sqrt()),
            );
        }
    }
    Ok((omegas, x))
}

/// BSE excitation energies over `interaction` from `reference`.
///
/// # Errors
/// [`QError::Unsupported`] for an open shell or more than [`DENSE_CEILING`]
/// pairs; [`QError::InvalidInput`] for an inconsistent reference, zero or too
/// many states, or quasiparticle levels out of order;
/// [`QError::ScfUnstable`] when full BSE meets `A − B` or `A + B` not
/// positive definite; eigensolver, memory and cancellation errors propagate.
pub fn run(
    ctx: &Ctx,
    interaction: Interaction<'_>,
    reference: Reference<'_>,
    settings: &BseSettings,
) -> Result<BseResult> {
    let ctx = ctx.child("corr/bse");
    let frozen = check(&interaction, &reference, settings)?;
    let occupied = reference.occupied;
    let nvir = reference.coefficients.cols() - occupied;
    let mo = MoTensor::transform(&ctx, &interaction, reference.coefficients)?;
    let screened_mo = match settings.screening {
        Screening::Unscreened => None,
        Screening::Static => Some(screened_factor(
            &ctx,
            &mo,
            reference.orbital_energies,
            frozen,
            occupied,
        )?),
    };
    let screened = screened_mo.as_ref().unwrap_or(&mo);
    let e = reference.quasiparticle_energies;
    let (a_matrix, b_matrix) = matrices(&ctx, &mo, screened, e, frozen, occupied, settings)?;
    let dimension = a_matrix.rows();
    let (energies, amplitudes) = if settings.tamm_dancoff {
        linalg::eigh(&ctx, &a_matrix)?
    } else {
        full(&ctx, &a_matrix, &b_matrix, settings.spin)?
    };
    let fit = crate::gw::factorization(&interaction);
    let excitations = (0..settings.states)
        .map(|s| {
            let (k, weight) = amplitudes
                .column(s)
                .iter()
                .enumerate()
                .map(|(k, x)| (k, x * x))
                .fold((0, -1.0), |best, c| if c.1 > best.1 { c } else { best });
            let hole = frozen + k / nvir;
            let particle = occupied + k % nvir;
            let mut budget = Budget::new();
            budget.push(ErrorTerm {
                source: Some(format!(
                    "static-screening BSE: {METHOD_FRACTION} x the excitonic shift from the \
                     dominant quasiparticle transition"
                )),
                ..ErrorTerm::symmetric(
                    TermKind::Method,
                    METHOD_FRACTION * (energies[s] - (e[particle] - e[hole])),
                    ConfidenceBasis::Heuristic,
                )
            });
            budget.push(ErrorTerm {
                source: Some(format!("BSE {}", fit.1)),
                ..ErrorTerm::symmetric(TermKind::Factorization, fit.0, ConfidenceBasis::Heuristic)
            });
            Excitation {
                energy: energies[s],
                hole,
                particle,
                weight,
                budget,
            }
        })
        .collect();
    Ok(BseResult {
        excitations,
        spin: settings.spin,
        tamm_dancoff: settings.tamm_dancoff,
        screening: settings.screening,
        dimension,
        quasiparticle_gap: e[occupied] - e[occupied - 1],
        frozen_core: frozen,
    })
}

/// `(M + Mᵀ)/2`: the product `S(A+B)S` is symmetric up to rounding.
fn symmetrise(m: &Matrix<f64>) -> Matrix<f64> {
    let n = m.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let v = 0.5 * (m.get(i, j) + m.get(j, i));
            out.set(i, j, v);
            out.set(j, i, v);
        }
    }
    out
}
