//! Coupled cluster in frozen natural orbitals, with the second-order
//! correction, and natural auxiliary functions for the factorised form.
//!
//! The virtual block of the unrelaxed MP2 density, diagonalised, orders the
//! virtual space by how much each natural orbital takes part in the
//! correlation. The naturals whose occupation is at or above a threshold are
//! kept and **semicanonicalised** — the Fock operator, diagonal in the
//! canonical virtuals, is rotated into the kept space and diagonalised again
//! — and CCSD and `(T)` then run in that space with the methods of this
//! crate, unchanged: [`super::ccsd`] and [`super::triples`] over the dense
//! array, [`super::factorized`] over three-index factors,
//! [`super::unrestricted`] for an open shell. The occupied orbitals are
//! untouched. `(T)` needs a canonical reference and has one: the kept
//! virtuals diagonalise the Fock operator among themselves, and its
//! occupied–virtual block stays zero because every kept virtual is a
//! combination of canonical virtuals.
//!
//! # The correction, and what it is not
//!
//! MP2 is evaluated twice, in the full virtual space (where the density came
//! from) and in the kept one (where the coupled-cluster iteration starts),
//! and the difference `E_MP2(full) − E_MP2(kept)` is added to the
//! coupled-cluster correlation energy. For MP2 itself that difference is
//! exact; for a coupled-cluster energy it is an **estimate** of what the
//! dropped virtuals would have contributed, exact through second order and
//! not beyond, and `(T)` receives no correction at all. [`Truncation`]
//! itemises every piece so the uncorrected energy can be read off, and
//! carries one error term, labelled a heuristic: the correction's own
//! magnitude ([`ERROR_FRACTION`]).
//!
//! # Occupations
//!
//! The threshold is compared with the eigenvalues of the *spin-summed*
//! virtual density, which lie in `[0, 2]`, as [`crate::fno`] compares it for
//! MP2. For an open shell each spin has its own density, in `[0, 1]`; it is
//! doubled before the comparison, so a closed shell run through the
//! unrestricted entry point keeps exactly what the closed-shell one keeps.
//! The unrestricted solver takes one orbital count for both spins, so the
//! spin whose `occupied + kept` is smaller keeps further naturals, in
//! occupation order, until the two counts agree.
//!
//! # Natural auxiliary functions
//!
//! On the factorised route the vectors themselves can be truncated (Kállay
//! 2014): `W_PQ = Σ_{p≥q} B^P_pq B^Q_pq` over every pair of the orbitals the
//! coupled-cluster calculation correlates — the correlated occupied and the
//! *kept* virtual ones — is diagonalised, the eigenvectors with eigenvalue
//! at or above a threshold are kept, and the atomic-orbital factors are
//! rotated onto them, `B'^R_μν = Σ_Q V_QR B^Q_μν`. Every block the
//! factorised methods assemble then has fewer vectors. All pairs enter, not
//! the occupied–virtual ones alone: those suffice for MP2, but coupled
//! cluster also reads `B_ij` and `B_ab`, and functions chosen from `B_ia`
//! only lose them (measured on water in cc-pVDZ: 3e-2 Eh with no function
//! above rounding dropped). The pairs are counted once, `p ≥ q`, as in
//! Gyevi-Nagy, Kállay and Nagy 2021, whose thresholds this one is therefore
//! comparable with. The second-order
//! correction covers this truncation too, because the kept-space MP2 it
//! subtracts is the one over the kept vectors; [`NaturalAuxiliary`] itemises
//! the part of the correction that belongs to the vectors.
//!
//! # Storage
//!
//! The dense entry points hold the `(ia|jb)` block of the full virtual space
//! (`o²v²`, the transform's own intermediates beside it) and then run the
//! dense method at the kept count. The factorised one holds `B^Q_ia` over
//! the full virtual space, `N·o·v`, and one `v × v` density per correlated
//! occupied orbital; the pair amplitudes are formed and discarded one pair
//! at a time ([`preparation_bytes`]). With natural auxiliary functions it
//! further holds `W` and its eigenvectors, `2N²`, the kept-space blocks
//! `N·o·v'` and `N·n'(n'+1)/2` with `n' = o + v'`, and the rotated factors
//! `N'·nbf²` for as long as the
//! coupled-cluster methods run ([`auxiliary_bytes`]).
//!
//! # Determinism
//!
//! The pair loop is parallel over the first occupied index; each task owns
//! its sums and they are combined in index order, and every product inside a
//! task is the tensor crate's blocked kernel on the calling thread. The
//! result does not depend on the thread count.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::ccsd::{CcsdResult, CcsdSettings};
use super::factorized::{self, Dimensions, FactorizedCcsd, FactorizedTriples, Factors, MeanField};
use super::tensor::ORDER;
use super::triples::TriplesResult;
use super::unrestricted::{self, SpinOrbitals, UccsdResult, UtriplesResult};
use crate::ao2mo::{self, OrbitalSet};

/// The share of the second-order correction's magnitude budgeted as the
/// error the truncation leaves on a coupled-cluster energy: all of it.
///
/// A heuristic, labelled as one on the term. The correction is exact for MP2
/// and an estimate for coupled cluster; what remains after it is the
/// difference between how coupled cluster and MP2 use the dropped virtuals,
/// plus all of `(T)`'s share, which nothing corrects. Measured against the
/// canonical CCSD(T) energy on the molecules of this crate's tests, at
/// thresholds from `1e-2` to `1e-4`, the corrected error is 0.03 to 0.45 of
/// the correction with a polarised basis and a frozen core (water, hydrogen
/// fluoride and the hydroxyl radical in cc-pVDZ; 0.12 to 0.26 for water in
/// cc-pVTZ) and up to 0.55 without either (water and hydrogen fluoride in
/// 6-31G, all electrons); the published reaction-energy statistics (Gyevi-Nagy, Kállay
/// and Nagy 2021: mean error 0.61 kJ/mol uncorrected, 0.13 corrected) put it
/// near a fifth. A share of one half was the first choice and the 6-31G
/// cases exceed it, so the term is the correction's own size: no case
/// measured here exceeds that, and it is not a bound.
pub const ERROR_FRACTION: f64 = 1.0;

/// Error budgeted for dropped natural auxiliary functions, per correlated
/// occupied orbital, in units of the largest eigenvalue of `W` dropped.
///
/// A heuristic, labelled as one on the term, and separate from
/// [`ERROR_FRACTION`] because the second-order correction does not track
/// this error: measured on water and hydrogen fluoride in cc-pVDZ with
/// cc-pVDZ-RIFIT, the correction's auxiliary part changes sign from one
/// threshold to the next, and for water at the published threshold of
/// `5e-2` it is a twentieth of the error it is meant to estimate. The error
/// itself, after the correction, is between `2e-4` and `2.4e-3` of the
/// largest dropped eigenvalue per correlated occupied orbital on those
/// molecules, for thresholds from `1e-4` to `5e-2`. The constant covers
/// that with a margin of two and is not a bound.
pub const NAF_ERROR_PER_OCCUPIED: f64 = 5e-3;

/// What a frozen-natural-orbital coupled-cluster calculation is asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FnoSettings {
    /// Spin-summed occupation below which a virtual natural orbital is
    /// dropped, strictly between 0 and 1.
    pub threshold: f64,
    /// Eigenvalue of `W`, in Hartree, below which a natural auxiliary
    /// function is dropped; `None` keeps every vector. Read by
    /// [`run_factorized`] only.
    pub auxiliary_threshold: Option<f64>,
    /// Whether `(T)` follows CCSD.
    pub triples: bool,
}

/// What a natural-auxiliary-function truncation did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NaturalAuxiliary {
    /// Eigenvalue of `W` below which a function was dropped, in Hartree.
    pub threshold: f64,
    /// Vectors the factors arrived with.
    pub vectors: usize,
    /// Natural auxiliary functions kept.
    pub kept: usize,
    /// The largest eigenvalue dropped, in Hartree; zero when none was.
    pub largest_discarded: f64,
    /// MP2 correlation energy in the kept virtual space over every vector,
    /// in Hartree.
    pub mp2_all_vectors: f64,
    /// `mp2_all_vectors − E_MP2(kept virtuals, kept vectors)`, in Hartree:
    /// the part of the second-order correction that belongs to the vectors.
    pub correction: f64,
    /// [`NAF_ERROR_PER_OCCUPIED`] times the largest dropped eigenvalue times
    /// the number of correlated occupied orbitals, in Hartree.
    pub error_estimate: f64,
}

/// What the truncation did, and the second-order energies that measure it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truncation {
    /// Spin-summed occupation below which a virtual natural was dropped.
    pub threshold: f64,
    /// Virtual orbitals before the truncation, `[α, β]`; equal for a closed
    /// shell.
    pub virtuals: [usize; 2],
    /// Virtual naturals kept, `[α, β]`; equal for a closed shell.
    pub kept: [usize; 2],
    /// The spin-summed occupation the dropped naturals carried between
    /// them.
    pub discarded_occupation: f64,
    /// MP2 correlation energy in the full virtual space, over every vector,
    /// in Hartree.
    pub mp2_full: f64,
    /// MP2 correlation energy in the space the coupled-cluster calculation
    /// ran in — kept virtuals and, with natural auxiliary functions, kept
    /// vectors — in Hartree.
    pub mp2_truncated: f64,
    /// `mp2_full − mp2_truncated`, in Hartree: what is added to the
    /// coupled-cluster correlation energy.
    pub correction: f64,
    /// The natural-auxiliary-function truncation, when one was asked for.
    pub auxiliary: Option<NaturalAuxiliary>,
    /// [`ERROR_FRACTION`] of `|correction|`, plus the auxiliary truncation's
    /// own estimate when there is one, in Hartree.
    pub error_estimate: f64,
}

impl Truncation {
    /// The error-budget term the truncation contributes: an
    /// `ActiveSpace` term, as the MP2 truncation's is, but labelled a
    /// heuristic — for MP2 the correction is the residual, computed; for
    /// coupled cluster it is an estimate of it.
    #[must_use]
    pub fn error_term(&self) -> ErrorTerm {
        let mut term = ErrorTerm::symmetric(
            TermKind::ActiveSpace,
            self.error_estimate,
            ConfidenceBasis::Heuristic,
        );
        let auxiliary = self.auxiliary.map_or_else(String::new, |naf| {
            format!(
                "; {} of {} natural auxiliary functions kept (eigenvalue ≥ {:e} Eh), \
                 budgeted at {NAF_ERROR_PER_OCCUPIED} of the largest dropped eigenvalue \
                 ({:.3e} Eh) per correlated occupied orbital, {:.3e} Eh",
                naf.kept, naf.vectors, naf.threshold, naf.largest_discarded, naf.error_estimate
            )
        });
        term.source = Some(format!(
            "frozen natural orbitals: {} of {} virtuals kept (occupation ≥ {:e}, {:.2e} \
             discarded){auxiliary}; the MP2 correction {:+.3e} Eh is added to the \
             coupled-cluster energy, and {ERROR_FRACTION} of its magnitude is budgeted for \
             what it does not recover — coupled cluster beyond second order in the dropped \
             space, and (T), which is not corrected. A scale observed on test molecules, \
             not a bound",
            self.kept[0],
            self.virtuals[0],
            self.threshold,
            self.discarded_occupation,
            self.correction
        ));
        term
    }
}

/// Closed-shell CCSD and `(T)` in frozen natural orbitals, dense.
#[derive(Debug, Clone)]
pub struct FnoCoupledCluster {
    /// CCSD in the kept space.
    pub ccsd: CcsdResult,
    /// `(T)` in the kept space, when asked for.
    pub triples: Option<TriplesResult>,
    /// The truncation and its second-order account.
    pub truncation: Truncation,
    /// The correlation energy reported: the coupled-cluster one in the kept
    /// space plus [`Truncation::correction`], in Hartree.
    pub correlation: f64,
}

/// Closed-shell CCSD and `(T)` in frozen natural orbitals, from factors.
#[derive(Debug, Clone)]
pub struct FnoFactorizedCoupledCluster {
    /// CCSD in the kept space.
    pub ccsd: FactorizedCcsd,
    /// `(T)` in the kept space, when asked for.
    pub triples: Option<FactorizedTriples>,
    /// The truncation and its second-order account.
    pub truncation: Truncation,
    /// The correlation energy reported, corrected, in Hartree.
    pub correlation: f64,
}

/// Unrestricted CCSD and `(T)` in frozen natural orbitals, dense.
#[derive(Debug, Clone)]
pub struct FnoUnrestrictedCoupledCluster {
    /// UCCSD in the kept space.
    pub ccsd: UccsdResult,
    /// `(T)` in the kept space, when asked for.
    pub triples: Option<UtriplesResult>,
    /// The truncation and its second-order account.
    pub truncation: Truncation,
    /// The correlation energy reported, corrected, in Hartree.
    pub correlation: f64,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn overflow() -> QError {
    invalid(
        "corr.fno",
        "frozen-natural-orbital workspace count overflows".into(),
    )
}

fn check_settings(settings: FnoSettings, factorised: bool) -> Result<()> {
    if !(settings.threshold > 0.0 && settings.threshold < 1.0) {
        return Err(invalid(
            "corr.fno_threshold",
            format!(
                "a frozen-natural-orbital threshold is an occupation strictly between 0 \
                 and 1; got {:e}",
                settings.threshold
            ),
        ));
    }
    match settings.auxiliary_threshold {
        Some(_) if !factorised => Err(QError::Unsupported {
            what: "natural auxiliary functions on dense integrals".into(),
            hint: Some(
                "the truncation acts on three-index factors; the dense entry points hold \
                 none. Use `run_factorized`"
                    .into(),
            ),
        }),
        Some(value) if !(value.is_finite() && value > 0.0) => Err(invalid(
            "corr.naf_threshold",
            format!(
                "a natural-auxiliary-function threshold is a positive eigenvalue of W in \
                 Hartree; got {value:e}"
            ),
        )),
        None | Some(_) => Ok(()),
    }
}

/// The frozen count and the orbital counts of one spin, checked.
fn spaces(
    coefficients: &Matrix<f64>,
    energies: &[f64],
    occupied: usize,
    frozen_core: Option<usize>,
) -> Result<(usize, usize, usize)> {
    let nmo = coefficients.cols();
    let frozen = frozen_core.unwrap_or(0);
    if energies.len() != nmo || energies.iter().any(|e| !e.is_finite()) {
        return Err(invalid(
            "corr.reference",
            format!(
                "{} orbital energies for {nmo} molecular orbitals, or one of them is not \
                 finite",
                energies.len()
            ),
        ));
    }
    if frozen >= occupied || occupied >= nmo {
        return Err(invalid(
            "corr.reference",
            format!(
                "{occupied} occupied orbitals of {nmo} with {frozen} frozen leave no \
                 correlated occupied orbital or no virtual one: frozen natural orbitals \
                 need both"
            ),
        ));
    }
    Ok((frozen, occupied - frozen, nmo - occupied))
}

fn denominator(value: f64) -> Result<f64> {
    if value.is_finite() && value < 0.0 {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "cc/fno".into(),
            message: format!(
                "orbital energy denominator {value:.6e} is not finite and negative; the \
                 reference has a virtual orbital at or below an occupied one, so it is not \
                 a ground state"
            ),
        })
    }
}

/// What the closed-shell pair loop accumulated.
struct PairSums {
    /// The MP2 correlation energy.
    energy: f64,
    /// The spin-summed virtual density, `v × v` row-major; empty unless
    /// asked for.
    density: Vec<f64>,
}

/// Closed-shell MP2 one occupied pair at a time: the energy and, when
/// `density`, the spin-summed virtual block of the unrelaxed density,
/// `P_ab = 2 Σ_ijc t_ij^ac (2 t_ij^bc − t_ij^cb)`.
///
/// `fill(i, j, k)` writes the pair's integrals `k[a·v + b] = (ia|jb)`. Only
/// `i ≤ j` is visited: the mirror pair's amplitudes are the transpose.
fn closed_shell_pairs<F>(
    ctx: &Ctx,
    occupied: &[f64],
    virtuals: &[f64],
    density: bool,
    fill: F,
) -> Result<PairSums>
where
    F: Fn(usize, usize, &mut [f64]) -> Result<()> + Sync,
{
    let (o, v) = (occupied.len(), virtuals.len());
    let vv = v * v;
    let per_occupied = (0..o)
        .into_par_iter()
        .map(|i| -> Result<(f64, Vec<f64>)> {
            let mut k = vec![0.0; vv];
            let mut t = vec![0.0; vv];
            let mut w = vec![0.0; if density { vv } else { 0 }];
            let mut d = vec![0.0; if density { vv } else { 0 }];
            let mut energy = 0.0;
            for j in i..o {
                ctx.check_cancelled()?;
                fill(i, j, &mut k)?;
                let mut pair = 0.0;
                for a in 0..v {
                    for b in 0..v {
                        let delta =
                            denominator(occupied[i] + occupied[j] - virtuals[a] - virtuals[b])?;
                        let amplitude = k[a * v + b] / delta;
                        t[a * v + b] = amplitude;
                        pair += amplitude * (2.0 * k[a * v + b] - k[b * v + a]);
                    }
                }
                energy += if i == j { pair } else { 2.0 * pair };
                if !density {
                    continue;
                }
                let product = |op_a: Op, op_b: Op, out: &mut [f64]| -> Result<()> {
                    gemm::gemm(
                        ORDER,
                        Mode::Overwrite,
                        op_a,
                        MatRef::new(&t, v, v, v)?,
                        op_b,
                        MatRef::new(&t, v, v, v)?,
                        MatMut::new(out, v, v, v)?,
                    )
                };
                // Pair (i, j): 2 T Tᵀ − T T. Its mirror (j, i), whose
                // amplitudes are Tᵀ: 2 Tᵀ T − (T T)ᵀ.
                product(Op::N, Op::T, &mut w)?;
                for (acc, x) in d.iter_mut().zip(&w) {
                    *acc += 2.0 * x;
                }
                product(Op::N, Op::N, &mut w)?;
                for (acc, x) in d.iter_mut().zip(&w) {
                    *acc -= x;
                }
                if i != j {
                    for a in 0..v {
                        for b in 0..v {
                            d[a * v + b] -= w[b * v + a];
                        }
                    }
                    product(Op::T, Op::N, &mut w)?;
                    for (acc, x) in d.iter_mut().zip(&w) {
                        *acc += 2.0 * x;
                    }
                }
            }
            Ok((energy, d))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut sums = PairSums {
        energy: 0.0,
        density: vec![0.0; if density { vv } else { 0 }],
    };
    for (energy, d) in &per_occupied {
        sums.energy += energy;
        for (acc, x) in sums.density.iter_mut().zip(d) {
            *acc += 2.0 * x;
        }
    }
    Ok(sums)
}

/// One spin's virtual naturals: occupations, largest first, and the
/// rotation from the canonical virtuals, one natural per column.
struct Naturals {
    occupations: Vec<f64>,
    rotation: Matrix<f64>,
}

/// Diagonalise a virtual density given row-major, symmetrised first.
fn naturals(ctx: &Ctx, density: &[f64], v: usize) -> Result<Naturals> {
    let mut p = Matrix::zeros(v, v);
    for a in 0..v {
        for b in 0..=a {
            let value = 0.5 * (density[a * v + b] + density[b * v + a]);
            p.set(a, b, value);
            p.set(b, a, value);
        }
    }
    let (values, vectors) = linalg::eigh(&ctx.child("corr/fno/density"), &p)?;
    let mut rotation = Matrix::zeros(v, v);
    let mut occupations = Vec::with_capacity(v);
    for (slot, k) in (0..v).rev().enumerate() {
        for a in 0..v {
            rotation.set(a, slot, vectors.get(a, k));
        }
        occupations.push(values[k]);
    }
    Ok(Naturals {
        occupations,
        rotation,
    })
}

impl Naturals {
    /// Naturals at or above `threshold`, at least one.
    fn count(&self, threshold: f64) -> usize {
        self.occupations
            .iter()
            .filter(|n| **n >= threshold)
            .count()
            .max(1)
    }

    /// The occupation of everything after the first `kept`.
    fn discarded(&self, kept: usize) -> f64 {
        self.occupations[kept..].iter().fold(0.0, |a, b| a + b)
    }
}

/// The kept space of one spin: the rotation from the canonical virtuals to
/// the semicanonical kept ones, and their orbital energies.
struct Kept {
    /// `v × kept`, row-major: `u[a·kept + k]`.
    rotation: Vec<f64>,
    energies: Vec<f64>,
    /// Naturals kept.
    count: usize,
}

/// Rotate the Fock operator, diagonal in the canonical virtuals with
/// `virtual_energies`, into the first `kept` naturals and diagonalise it
/// there.
fn semicanonical(
    ctx: &Ctx,
    naturals: &Naturals,
    virtual_energies: &[f64],
    kept: usize,
) -> Result<Kept> {
    let v = virtual_energies.len();
    let rotation = &naturals.rotation;
    let mut fock = Matrix::zeros(kept, kept);
    for p in 0..kept {
        for q in 0..=p {
            let mut acc = 0.0;
            for (a, energy) in virtual_energies.iter().enumerate() {
                acc += rotation.get(a, p) * energy * rotation.get(a, q);
            }
            fock.set(p, q, acc);
            fock.set(q, p, acc);
        }
    }
    let (energies, w) = linalg::eigh(&ctx.child("corr/fno/fock"), &fock)?;
    let mut u = vec![0.0; v * kept];
    for a in 0..v {
        for k in 0..kept {
            let mut acc = 0.0;
            for p in 0..kept {
                acc += rotation.get(a, p) * w.get(p, k);
            }
            u[a * kept + k] = acc;
        }
    }
    Ok(Kept {
        rotation: u,
        energies,
        count: kept,
    })
}

/// The occupied columns of `canonical` as they are, then the kept virtuals,
/// and the orbital energies of those columns.
fn assemble(
    canonical: &Matrix<f64>,
    energies: &[f64],
    occupied: usize,
    kept: &Kept,
) -> (Matrix<f64>, Vec<f64>) {
    let (nbf, nmo) = (canonical.rows(), canonical.cols());
    let v = nmo - occupied;
    let mut out = Matrix::zeros(nbf, occupied + kept.count);
    for i in 0..occupied {
        for mu in 0..nbf {
            out.set(mu, i, canonical.get(mu, i));
        }
    }
    for k in 0..kept.count {
        for mu in 0..nbf {
            let mut acc = 0.0;
            for a in 0..v {
                acc += canonical.get(mu, occupied + a) * kept.rotation[a * kept.count + k];
            }
            out.set(mu, occupied + k, acc);
        }
    }
    let mut all = energies[..occupied].to_vec();
    all.extend_from_slice(&kept.energies);
    (out, all)
}

fn second_order(result: Option<f64>) -> Result<f64> {
    result.ok_or_else(|| QError::Internal {
        location: "corr/cc/fno".into(),
        message: "the kept space is not canonical: no MP2 energy was reported in it".into(),
    })
}

fn truncation(
    settings: FnoSettings,
    virtuals: [usize; 2],
    kept: [usize; 2],
    discarded_occupation: f64,
    mp2_full: f64,
    mp2_truncated: f64,
    auxiliary: Option<NaturalAuxiliary>,
) -> Truncation {
    let correction = mp2_full - mp2_truncated;
    Truncation {
        threshold: settings.threshold,
        virtuals,
        kept,
        discarded_occupation,
        mp2_full,
        mp2_truncated,
        correction,
        auxiliary,
        error_estimate: ERROR_FRACTION * correction.abs()
            + auxiliary.map_or(0.0, |naf| naf.error_estimate),
    }
}

/// CCSD, and `(T)` when asked for, in frozen natural orbitals of a
/// closed-shell reference over the dense integrals.
///
/// `orbital_energies` are the canonical ones of `reference.coefficients`, one
/// per column: the reference type does not carry them and the MP2 density
/// needs them. The coupled-cluster methods rebuild the Fock matrix in the
/// kept space and measure it, so a set that does not belong to the orbitals
/// is caught there, as a non-canonical reference.
///
/// # Errors
/// [`QError::InvalidInput`] for a threshold outside `(0, 1)`, energies that
/// do not match the orbitals, or a reference with no correlated occupied or
/// no virtual orbital; [`QError::Unsupported`] for a natural-auxiliary
/// threshold, which belongs to [`run_factorized`]; [`QError::Numeric`] for a
/// reference that is not a ground state; and everything [`super::ccsd::run`]
/// and [`super::triples::run`] return, for the kept space.
pub fn run(
    ctx: &Ctx,
    reference: &super::Reference<'_>,
    orbital_energies: &[f64],
    settings: CcsdSettings,
    fno: FnoSettings,
) -> Result<FnoCoupledCluster> {
    let ctx = ctx.child("corr/cc/fno");
    ctx.check_cancelled()?;
    check_settings(fno, false)?;
    if reference.alpha != reference.beta {
        return Err(QError::Unsupported {
            what: format!(
                "closed-shell frozen natural orbitals on a reference with {} alpha and {} \
                 beta occupied orbitals",
                reference.alpha, reference.beta
            ),
            hint: Some("an open shell goes to `run_unrestricted`".into()),
        });
    }
    let occupied = reference.alpha;
    let (frozen, _, v) = spaces(
        reference.coefficients,
        orbital_energies,
        occupied,
        settings.frozen_core,
    )?;
    let g = ao2mo::occupied_virtual(
        &ctx,
        reference.eri,
        reference.coefficients,
        occupied,
        frozen,
    )?;
    let sums = closed_shell_pairs(
        &ctx,
        &orbital_energies[frozen..occupied],
        &orbital_energies[occupied..],
        true,
        |i, j, k| {
            for a in 0..v {
                for b in 0..v {
                    k[a * v + b] = g.get(i, a, j, b);
                }
            }
            Ok(())
        },
    )?;
    drop(g);
    let found = naturals(&ctx, &sums.density, v)?;
    let count = found.count(fno.threshold);
    let kept = semicanonical(&ctx, &found, &orbital_energies[occupied..], count)?;
    let (coefficients, _) = assemble(reference.coefficients, orbital_energies, occupied, &kept);
    let truncated = super::Reference {
        coefficients: &coefficients,
        ..*reference
    };
    let ccsd = super::ccsd::run(&ctx, &truncated, settings)?;
    let mp2 = second_order(ccsd.mp2_correlation)?;
    let triples = fno
        .triples
        .then(|| super::triples::run(&ctx, &truncated, &ccsd))
        .transpose()?;
    let truncation = truncation(
        fno,
        [v; 2],
        [count; 2],
        found.discarded(count),
        sums.energy,
        mp2,
        None,
    );
    let correlation =
        triples.as_ref().map_or(ccsd.correlation, |t| t.correlation) + truncation.correction;
    Ok(FnoCoupledCluster {
        ccsd,
        triples,
        truncation,
        correlation,
    })
}

/// Bytes [`run_factorized`] is admitted for before the coupled-cluster
/// methods run, beside the caller's factors: `B^Q_ia` over the full virtual
/// space, `N·o·v`; one `v × v` density per correlated occupied orbital and
/// the summed one; and per thread four `v × v` pair arrays and the
/// transform's `nbf × v` scratch. Rounded up to a mebibyte.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn preparation_bytes(dimensions: Dimensions, threads: usize) -> Result<u64> {
    let (o, v, n, nbf, t) = (
        dimensions.active_occupied as u128,
        dimensions.virtuals as u128,
        dimensions.vectors as u128,
        dimensions.basis_functions as u128,
        threads.max(1) as u128,
    );
    let doubles = n
        .checked_mul(o)
        .and_then(|x| x.checked_mul(v))
        .and_then(|x| x.checked_add((o + 1).checked_mul(v)?.checked_mul(v)?))
        .and_then(|x| x.checked_add(t.checked_mul(4 * v * v + nbf * v)?))
        .ok_or_else(overflow)?;
    mebibytes(doubles)
}

/// Bytes the natural-auxiliary-function step of [`run_factorized`] is
/// admitted for, beside [`preparation_bytes`] and the caller's factors, with
/// `dimensions.virtuals` the *kept* count `v'` and `n' = o + v'`: the
/// kept-space blocks `N·o·v'` and `N·n'(n'+1)/2`, `W` and its eigenvectors
/// `2N²`, per thread the transform's `nbf·n' + n'²` scratch, and the rotated
/// factors, counted at their largest, `N·nbf²` — how many functions are kept
/// is known only when `W` has been diagonalised. Rounded up to a mebibyte.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn auxiliary_bytes(dimensions: Dimensions, threads: usize) -> Result<u64> {
    let (o, v, n, nbf, t) = (
        dimensions.active_occupied as u128,
        dimensions.virtuals as u128,
        dimensions.vectors as u128,
        dimensions.basis_functions as u128,
        threads.max(1) as u128,
    );
    let correlated = o + v;
    let doubles = n
        .checked_mul(o)
        .and_then(|x| x.checked_mul(v))
        .and_then(|x| x.checked_add(n.checked_mul(correlated.checked_mul(correlated + 1)? / 2)?))
        .and_then(|x| x.checked_add(n.checked_mul(n)?.checked_mul(2)?))
        .and_then(|x| x.checked_add(n.checked_mul(nbf)?.checked_mul(nbf)?))
        .and_then(|x| {
            x.checked_add(t.checked_mul(nbf.checked_mul(correlated)? + correlated * correlated)?)
        })
        .ok_or_else(overflow)?;
    mebibytes(doubles)
}

fn mebibytes(doubles: u128) -> Result<u64> {
    doubles
        .checked_mul(8)
        .map(|bytes| bytes.div_ceil(1 << 20) << 20)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(overflow)
}

/// Columns `columns` of a coefficient matrix, row-major `nbf × count`.
fn row_major(coefficients: &Matrix<f64>, columns: std::ops::Range<usize>) -> Vec<f64> {
    let (nbf, count) = (coefficients.rows(), columns.len());
    let mut out = vec![0.0; nbf * count];
    for (slot, p) in columns.enumerate() {
        for mu in 0..nbf {
            out[mu * count + slot] = coefficients.get(mu, p);
        }
    }
    out
}

/// `B^Q_ia = Σ_μν C_μi B^Q_μν C_νa` over the correlated occupied and every
/// virtual orbital, `[Q][i][a]`: one task per vector.
fn occupied_virtual_factors(
    ctx: &Ctx,
    factors: &Factors<'_>,
    coefficients: &Matrix<f64>,
    correlated: std::ops::Range<usize>,
    virtuals: std::ops::Range<usize>,
) -> Result<Vec<f64>> {
    let nbf = factors.nbf;
    let (o, v) = (correlated.len(), virtuals.len());
    let c_occupied = row_major(coefficients, correlated);
    let c_virtual = row_major(coefficients, virtuals);
    let mut out = vec![0.0; factors.vectors * o * v];
    out.par_chunks_mut(o * v)
        .zip(factors.data.par_chunks(nbf * nbf))
        .try_for_each_init(
            || vec![0.0; nbf * v],
            |half, (block, vector)| -> Result<()> {
                ctx.check_cancelled()?;
                // half[μ][a] = Σ_ν B_μν C_νa
                gemm::gemm(
                    ORDER,
                    Mode::Overwrite,
                    Op::N,
                    MatRef::new(vector, nbf, nbf, nbf)?,
                    Op::N,
                    MatRef::new(&c_virtual, nbf, v, v)?,
                    MatMut::new(half, nbf, v, v)?,
                )?;
                // block[i][a] = Σ_μ C_μi half[μ][a]
                gemm::gemm(
                    ORDER,
                    Mode::Overwrite,
                    Op::T,
                    MatRef::new(&c_occupied, nbf, o, o)?,
                    Op::N,
                    MatRef::new(half, nbf, v, v)?,
                    MatMut::new(block, o, v, v)?,
                )
            },
        )?;
    Ok(out)
}

/// The pair integrals `(ia|jb) = Σ_Q B^Q_ia B^Q_jb` from a block
/// `[Q][i][a]` of `n` vectors, as [`closed_shell_pairs`] reads them.
fn factored_fill(
    block: &[f64],
    n: usize,
    o: usize,
    v: usize,
) -> impl Fn(usize, usize, &mut [f64]) -> Result<()> + Sync + '_ {
    move |i, j, k| {
        gemm::gemm(
            ORDER,
            Mode::Overwrite,
            Op::T,
            MatRef::new(&block[i * v..], n, v, o * v)?,
            Op::N,
            MatRef::new(&block[j * v..], n, v, o * v)?,
            MatMut::new(k, v, v, v)?,
        )
    }
}

/// The natural auxiliary functions of a kept-space block and the factors
/// rotated onto them.
struct Rotated {
    /// `kept × nbf²`.
    data: Vec<f64>,
    kept: usize,
    largest_discarded: f64,
}

/// `B^Q_pq` over the columns `correlated` of `coefficients`, the pairs
/// `p ≥ q` only: `[Q][p(p+1)/2 + q]`, one task per vector.
fn packed_factors(
    ctx: &Ctx,
    factors: &Factors<'_>,
    coefficients: &Matrix<f64>,
    correlated: std::ops::Range<usize>,
) -> Result<Vec<f64>> {
    let nbf = factors.nbf;
    let m = correlated.len();
    let width = m * (m + 1) / 2;
    let c = row_major(coefficients, correlated);
    let mut out = vec![0.0; factors.vectors * width];
    out.par_chunks_mut(width)
        .zip(factors.data.par_chunks(nbf * nbf))
        .try_for_each_init(
            || (vec![0.0; nbf * m], vec![0.0; m * m]),
            |(half, square), (packed, vector)| -> Result<()> {
                ctx.check_cancelled()?;
                gemm::gemm(
                    ORDER,
                    Mode::Overwrite,
                    Op::N,
                    MatRef::new(vector, nbf, nbf, nbf)?,
                    Op::N,
                    MatRef::new(&c, nbf, m, m)?,
                    MatMut::new(half, nbf, m, m)?,
                )?;
                gemm::gemm(
                    ORDER,
                    Mode::Overwrite,
                    Op::T,
                    MatRef::new(&c, nbf, m, m)?,
                    Op::N,
                    MatRef::new(half, nbf, m, m)?,
                    MatMut::new(square, m, m, m)?,
                )?;
                let mut slot = 0;
                for p in 0..m {
                    for q in 0..=p {
                        packed[slot] = square[p * m + q];
                        slot += 1;
                    }
                }
                Ok(())
            },
        )?;
    Ok(out)
}

/// Diagonalise `W = Σ_{p≥q} B^P_pq B^Q_pq` over `block`, one row of packed
/// pairs per vector, keep the eigenvectors at or above `threshold`, largest
/// first and at least one, and rotate the atomic-orbital factors onto them.
fn natural_auxiliary(
    ctx: &Ctx,
    factors: &Factors<'_>,
    block: &[f64],
    threshold: f64,
) -> Result<Rotated> {
    let n = factors.vectors;
    let width = block.len() / n;
    let mut w = vec![0.0; n * n];
    gemm::gemm_par(
        ORDER,
        Mode::Overwrite,
        Op::N,
        MatRef::new(block, n, width, width)?,
        Op::T,
        MatRef::new(block, n, width, width)?,
        MatMut::new(&mut w, n, n, n)?,
    )?;
    let mut matrix = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..=p {
            let value = 0.5 * (w[p * n + q] + w[q * n + p]);
            matrix.set(p, q, value);
            matrix.set(q, p, value);
        }
    }
    drop(w);
    let (values, vectors) = linalg::eigh(&ctx.child("corr/fno/naf"), &matrix)?;
    let kept = values.iter().filter(|x| **x >= threshold).count().max(1);
    let largest_discarded = if kept < n {
        values[n - kept - 1].max(0.0)
    } else {
        0.0
    };
    // V, `n × kept` row-major, the largest eigenvalue first.
    let mut v = vec![0.0; n * kept];
    for (slot, k) in (n - kept..n).rev().enumerate() {
        for q in 0..n {
            v[q * kept + slot] = vectors.get(q, k);
        }
    }
    let pairs = factors.nbf * factors.nbf;
    let mut data = vec![0.0; kept * pairs];
    gemm::gemm_par(
        ORDER,
        Mode::Overwrite,
        Op::T,
        MatRef::new(&v, n, kept, kept)?,
        Op::N,
        MatRef::new(factors.data, n, pairs, pairs)?,
        MatMut::new(&mut data, kept, pairs, pairs)?,
    )?;
    // The product of symmetric vectors is symmetric to rounding; make it so
    // to the bit, as the factorised methods check each vector.
    let nbf = factors.nbf;
    data.par_chunks_mut(pairs).for_each(|vector| {
        for mu in 0..nbf {
            for nu in 0..mu {
                let value = 0.5 * (vector[mu * nbf + nu] + vector[nu * nbf + mu]);
                vector[mu * nbf + nu] = value;
                vector[nu * nbf + mu] = value;
            }
        }
    });
    Ok(Rotated {
        data,
        kept,
        largest_discarded,
    })
}

/// CCSD, and `(T)` when asked for, in frozen natural orbitals of a
/// closed-shell reference over three-index factors, with natural auxiliary
/// functions when `fno.auxiliary_threshold` is given.
///
/// The mean field must be [`MeanField::Canonical`]: the MP2 density needs
/// orbital energies, and the kept virtuals are made semicanonical with them.
/// A mean field built from the factors is refused by name.
///
/// # Errors
/// As [`run`] for the settings and the reference; [`QError::Unsupported`]
/// for [`MeanField::Factors`]; [`QError::MemoryExceeded`] when
/// [`preparation_bytes`] or [`auxiliary_bytes`] does not fit the budget; and
/// everything [`factorized::ccsd::run`] and [`factorized::triples::run`]
/// return, for the kept space and the kept vectors.
#[allow(
    clippy::too_many_lines,
    reason = "one sequence — density, naturals, auxiliary functions, the two methods — whose \
              reservations are held and released in the order a reader wants to see"
)]
pub fn run_factorized(
    ctx: &Ctx,
    reference: &factorized::Reference<'_>,
    settings: CcsdSettings,
    fno: FnoSettings,
) -> Result<FnoFactorizedCoupledCluster> {
    let ctx = ctx.child("corr/cc/fno/factorized");
    ctx.check_cancelled()?;
    check_settings(fno, true)?;
    let MeanField::Canonical { orbital_energies } = reference.mean_field else {
        return Err(QError::Unsupported {
            what: "frozen natural orbitals with the mean field built from the factors".into(),
            hint: Some(
                "the MP2 density and the semicanonical kept virtuals need canonical orbital \
                 energies; state them with `MeanField::Canonical`"
                    .into(),
            ),
        });
    };
    if reference.alpha != reference.beta {
        return Err(QError::Unsupported {
            what: format!(
                "factorised frozen natural orbitals on a reference with {} alpha and {} beta \
                 occupied orbitals",
                reference.alpha, reference.beta
            ),
            hint: Some(
                "the factorised coupled-cluster methods are closed-shell; an open shell goes \
                 to `run_unrestricted`, over the dense integrals"
                    .into(),
            ),
        });
    }
    let factors = reference.factors;
    let occupied = reference.alpha;
    let canonical = reference.coefficients;
    let (frozen, o, v) = spaces(canonical, orbital_energies, occupied, settings.frozen_core)?;
    let nbf = canonical.rows();
    let n = factors.vectors;
    if factors.nbf != nbf || factors.data.len() != n * nbf * nbf || n == 0 {
        return Err(invalid(
            "corr.factors",
            format!(
                "{n} vectors over {} basis functions in {} elements do not match orbitals \
                 over {nbf}",
                factors.nbf,
                factors.data.len()
            ),
        ));
    }
    let full = Dimensions {
        basis_functions: nbf,
        orbitals: canonical.cols(),
        active_occupied: o,
        virtuals: v,
        vectors: n,
    };
    let preparation =
        Reservation::new(&ctx, preparation_bytes(full, rayon::current_num_threads())?)?;
    let block = occupied_virtual_factors(
        &ctx,
        &factors,
        canonical,
        frozen..occupied,
        occupied..canonical.cols(),
    )?;
    let (eo, ev) = (
        &orbital_energies[frozen..occupied],
        &orbital_energies[occupied..],
    );
    let sums = closed_shell_pairs(&ctx, eo, ev, true, factored_fill(&block, n, o, v))?;
    let found = naturals(&ctx, &sums.density, v)?;
    let count = found.count(fno.threshold);
    let kept = semicanonical(&ctx, &found, ev, count)?;
    let (coefficients, energies) = assemble(canonical, orbital_energies, occupied, &kept);

    // Natural auxiliary functions of the kept space.
    let auxiliary = fno
        .auxiliary_threshold
        .map(|threshold| -> Result<(Rotated, NaturalAuxiliary)> {
            let _held = Reservation::new(
                &ctx,
                auxiliary_bytes(
                    Dimensions {
                        virtuals: count,
                        ..full
                    },
                    rayon::current_num_threads(),
                )?,
            )?;
            // B^Q_ia' = Σ_a B^Q_ia U_aa', the rows (Q, i).
            let mut rotated = vec![0.0; n * o * count];
            gemm::gemm_par(
                ORDER,
                Mode::Overwrite,
                Op::N,
                MatRef::new(&block, n * o, v, v)?,
                Op::N,
                MatRef::new(&kept.rotation, v, count, count)?,
                MatMut::new(&mut rotated, n * o, count, count)?,
            )?;
            let all = closed_shell_pairs(
                &ctx,
                eo,
                &kept.energies,
                false,
                factored_fill(&rotated, n, o, count),
            )?;
            drop(rotated);
            // Every pair of the orbitals the calculation correlates.
            let packed = packed_factors(&ctx, &factors, &coefficients, frozen..occupied + count)?;
            let naf = natural_auxiliary(&ctx, &factors, &packed, threshold)?;
            let account = NaturalAuxiliary {
                threshold,
                vectors: n,
                kept: naf.kept,
                largest_discarded: naf.largest_discarded,
                mp2_all_vectors: all.energy,
                correction: 0.0,
                error_estimate: NAF_ERROR_PER_OCCUPIED * naf.largest_discarded * o as f64,
            };
            Ok((naf, account))
        })
        .transpose()?;
    drop(block);
    drop(preparation);

    // The rotated factors are held while the methods run; they reserve
    // their own workspaces beside them.
    let held = auxiliary
        .as_ref()
        .map(|(naf, _)| Reservation::new(&ctx, (naf.data.len() as u64).saturating_mul(8)))
        .transpose()?;
    let truncated = factorized::Reference {
        coefficients: &coefficients,
        mean_field: MeanField::Canonical {
            orbital_energies: &energies,
        },
        factors: auxiliary.as_ref().map_or(factors, |(naf, _)| Factors {
            vectors: naf.kept,
            data: &naf.data,
            ..factors
        }),
        ..*reference
    };
    let ccsd = factorized::ccsd::run(&ctx, &truncated, settings)?;
    let mp2 = second_order(ccsd.ccsd.mp2_correlation)?;
    let triples = fno
        .triples
        .then(|| factorized::triples::run(&ctx, &truncated, &ccsd.ccsd))
        .transpose()?;
    drop(held);
    let auxiliary = auxiliary.map(|(_, account)| NaturalAuxiliary {
        correction: account.mp2_all_vectors - mp2,
        ..account
    });
    let truncation = truncation(
        fno,
        [v; 2],
        [count; 2],
        found.discarded(count),
        sums.energy,
        mp2,
        auxiliary,
    );
    let correlation = triples
        .as_ref()
        .map_or(ccsd.ccsd.correlation, |t| t.triples.correlation)
        + truncation.correction;
    Ok(FnoFactorizedCoupledCluster {
        ccsd,
        triples,
        truncation,
        correlation,
    })
}

/// One spin block's amplitudes for an occupied pair, `t[a·v_ket + b]`, and
/// its MP2 energy contribution.
fn spin_pair(
    g: &ao2mo::OvOv,
    energies: [&[f64]; 4],
    [i, j]: [usize; 2],
    same_spin: bool,
    t: &mut [f64],
) -> Result<f64> {
    let [occupied_bra, virtual_bra, occupied_ket, virtual_ket] = energies;
    let (va, vb) = (g.nvir, g.nvir_ket);
    let mut energy = 0.0;
    for a in 0..va {
        for b in 0..vb {
            let delta =
                denominator(occupied_bra[i] + occupied_ket[j] - virtual_bra[a] - virtual_ket[b])?;
            let direct = g.get(i, a, j, b);
            let numerator = if same_spin {
                direct - g.get(i, b, j, a)
            } else {
                direct
            };
            let amplitude = numerator / delta;
            t[a * vb + b] = amplitude;
            energy += amplitude * direct;
        }
    }
    Ok(energy)
}

/// `out += scale · op_a(T) op_b(T)` for a `rows × cols` pair matrix.
fn accumulate(
    t: &[f64],
    [rows, cols]: [usize; 2],
    transpose_first: bool,
    scale: f64,
    scratch: &mut [f64],
    out: &mut [f64],
) -> Result<()> {
    let (op_a, op_b, n) = if transpose_first {
        (Op::T, Op::N, cols)
    } else {
        (Op::N, Op::T, rows)
    };
    let scratch = &mut scratch[..n * n];
    gemm::gemm(
        ORDER,
        Mode::Overwrite,
        op_a,
        MatRef::new(t, rows, cols, cols)?,
        op_b,
        MatRef::new(t, rows, cols, cols)?,
        MatMut::new(scratch, n, n, n)?,
    )?;
    for (acc, x) in out.iter_mut().zip(scratch.iter()) {
        *acc += scale * x;
    }
    Ok(())
}

/// Unrestricted MP2 from the three spin blocks of `(ia|jb)`: the energy and
/// both spins' virtual densities, each in `[0, 1]`.
///
/// ```text
/// D^α_ab = ½ Σ_ijc t_ij^ac t_ij^bc  +  Σ_iJC t_iJ^aC t_iJ^bC
/// ```
///
/// with antisymmetrised same-spin amplitudes, and the β density likewise.
fn unrestricted_second_order(
    ctx: &Ctx,
    blocks: [&ao2mo::OvOv; 3],
    occupied: [&[f64]; 2],
    virtuals: [&[f64]; 2],
) -> Result<(f64, [Vec<f64>; 2])> {
    let [aa, bb, ab] = blocks;
    let v = [virtuals[0].len(), virtuals[1].len()];
    let largest = v[0].max(v[1]);
    let mut t = vec![0.0; largest * largest];
    let mut scratch = vec![0.0; largest * largest];
    let mut density = [vec![0.0; v[0] * v[0]], vec![0.0; v[1] * v[1]]];
    let mut energy = 0.0;
    for (spin, g) in [aa, bb].into_iter().enumerate() {
        let (n, e_occ, e_vir) = (v[spin], occupied[spin], virtuals[spin]);
        for i in 0..g.nocc {
            ctx.check_cancelled()?;
            for j in 0..g.nocc {
                let t = &mut t[..n * n];
                energy += 0.5 * spin_pair(g, [e_occ, e_vir, e_occ, e_vir], [i, j], true, t)?;
                accumulate(t, [n, n], false, 0.5, &mut scratch, &mut density[spin])?;
            }
        }
    }
    let energies = [occupied[0], virtuals[0], occupied[1], virtuals[1]];
    for i in 0..ab.nocc {
        ctx.check_cancelled()?;
        for j in 0..ab.nocc_ket {
            let t = &mut t[..v[0] * v[1]];
            energy += spin_pair(ab, energies, [i, j], false, t)?;
            let [alpha, beta] = &mut density;
            accumulate(t, v, false, 1.0, &mut scratch, alpha)?;
            accumulate(t, v, true, 1.0, &mut scratch, beta)?;
        }
    }
    Ok((energy, density))
}

/// UCCSD, and `(T)` when asked for, in frozen natural orbitals of an
/// unrestricted reference over the dense integrals.
///
/// `orbital_energies` are the canonical ones of each spin, `[α, β]`. Each
/// spin has its own naturals, from its own virtual density; see the module
/// documentation for how the threshold reads them and why one spin may keep
/// more than the threshold asks.
///
/// # Errors
/// As [`run`] for the settings and the reference, with the frozen core
/// applied to both spins and each spin needing a correlated occupied and a
/// virtual orbital; and everything [`unrestricted::ccsd::run`] and
/// [`unrestricted::triples::run`] return, for the kept space.
pub fn run_unrestricted(
    ctx: &Ctx,
    reference: &unrestricted::Reference<'_>,
    orbital_energies: [&[f64]; 2],
    settings: CcsdSettings,
    fno: FnoSettings,
) -> Result<FnoUnrestrictedCoupledCluster> {
    let ctx = ctx.child("corr/cc/fno/unrestricted");
    ctx.check_cancelled()?;
    check_settings(fno, false)?;
    let spins = [reference.alpha, reference.beta];
    let mut frozen = 0;
    let mut v = [0; 2];
    for (spin, orbitals) in spins.iter().enumerate() {
        let (f, _, virtuals) = spaces(
            orbitals.coefficients,
            orbital_energies[spin],
            orbitals.occupied,
            settings.frozen_core,
        )?;
        frozen = f;
        v[spin] = virtuals;
    }
    if spins[0].coefficients.cols() != spins[1].coefficients.cols() {
        return Err(invalid(
            "corr.reference",
            "the alpha and beta orbital sets differ in size".into(),
        ));
    }
    let set = |spin: usize| OrbitalSet {
        coefficients: spins[spin].coefficients,
        occupied: spins[spin].occupied,
        active: frozen,
    };
    let aa = ao2mo::occupied_virtual_pair(&ctx, reference.eri, set(0), set(0))?;
    let bb = ao2mo::occupied_virtual_pair(&ctx, reference.eri, set(1), set(1))?;
    let ab = ao2mo::occupied_virtual_pair(&ctx, reference.eri, set(0), set(1))?;
    let window = |spin: usize| {
        let occupied = spins[spin].occupied;
        (
            &orbital_energies[spin][frozen..occupied],
            &orbital_energies[spin][occupied..],
        )
    };
    let ((eo_a, ev_a), (eo_b, ev_b)) = (window(0), window(1));
    let (mp2_full, densities) =
        unrestricted_second_order(&ctx, [&aa, &bb, &ab], [eo_a, eo_b], [ev_a, ev_b])?;
    drop((aa, bb, ab));

    // Each spin's naturals, read in the spin-summed convention; then one
    // orbital count for both spins, the larger of the two.
    let mut found = Vec::with_capacity(2);
    for (spin, density) in densities.iter().enumerate() {
        let doubled: Vec<f64> = density.iter().map(|x| 2.0 * x).collect();
        found.push(naturals(&ctx, &doubled, v[spin])?);
    }
    let orbitals = (0..2)
        .map(|spin| spins[spin].occupied + found[spin].count(fno.threshold))
        .max()
        .unwrap_or(0);
    let counts = [orbitals - spins[0].occupied, orbitals - spins[1].occupied];
    let mut coefficients = Vec::with_capacity(2);
    let mut discarded = 0.0;
    for spin in 0..2 {
        let occupied = spins[spin].occupied;
        let kept = semicanonical(
            &ctx,
            &found[spin],
            &orbital_energies[spin][occupied..],
            counts[spin],
        )?;
        discarded += 0.5 * found[spin].discarded(counts[spin]);
        coefficients.push(
            assemble(
                spins[spin].coefficients,
                orbital_energies[spin],
                occupied,
                &kept,
            )
            .0,
        );
    }
    let truncated = unrestricted::Reference {
        alpha: SpinOrbitals {
            coefficients: &coefficients[0],
            occupied: spins[0].occupied,
        },
        beta: SpinOrbitals {
            coefficients: &coefficients[1],
            occupied: spins[1].occupied,
        },
        ..*reference
    };
    let ccsd = unrestricted::ccsd::run(&ctx, &truncated, settings)?;
    let mp2 = second_order(ccsd.mp2_correlation)?;
    let triples = fno
        .triples
        .then(|| unrestricted::triples::run(&ctx, &truncated, &ccsd))
        .transpose()?;
    let truncation = truncation(fno, v, counts, discarded, mp2_full, mp2, None);
    let correlation =
        triples.as_ref().map_or(ccsd.correlation, |t| t.correlation) + truncation.correction;
    Ok(FnoUnrestrictedCoupledCluster {
        ccsd,
        triples,
        truncation,
        correlation,
    })
}
