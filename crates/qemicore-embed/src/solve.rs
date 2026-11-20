//! The high-level solvers an embedded problem is handed to.
//!
//! An embedded problem, whichever method produced it, is a closed-shell
//! determinant in some one-electron operator with the molecule's own
//! two-electron integrals — exactly what `qemicore_corr`'s methods take. This
//! module is the one place they are called from, so each solver's ceiling and
//! refusal is its own, unchanged, and no method here re-implements any of
//! them.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::ao2mo::{self, OvOv};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples};
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

/// The treatment of an embedded problem.
///
/// Each method in this crate says which of these it accepts; one it does not
/// is refused by name rather than replaced by another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Solver {
    /// The closed-shell determinant of the embedded problem itself: no
    /// correlation. With it an embedding of a Hartree–Fock reference
    /// reproduces that reference, which is the method's exactness check.
    MeanField,
    /// Second-order Møller–Plesset theory on the embedded determinant.
    Mp2,
    /// Exact diagonalisation in the embedded space, within
    /// [`qemicore_corr::casci::MAX_DETERMINANTS`].
    Casci,
    /// Coupled-cluster singles and doubles, within
    /// [`qemicore_corr::cc::MAX_ACTIVE_ORBITALS`].
    Ccsd,
    /// CCSD with the perturbative triples correction.
    CcsdT,
}

impl Solver {
    /// The name used in messages and reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::MeanField => "mean-field",
            Self::Mp2 => "MP2",
            Self::Casci => "CASCI",
            Self::Ccsd => "CCSD",
            Self::CcsdT => "CCSD(T)",
        }
    }
}

/// What a correlated treatment added to an embedded determinant.
#[derive(Debug, Clone)]
pub(crate) struct Correlated {
    /// Correlation energy relative to the embedded determinant.
    pub(crate) correlation: f64,
    /// The `T₁` diagnostic, for the coupled-cluster solvers.
    pub(crate) t1_diagnostic: Option<f64>,
    /// The `(T)` part of `correlation`, for CCSD(T).
    pub(crate) triples: Option<f64>,
}

/// The correlation energy of `solver` on the determinant `reference`
/// describes, whose mean-field energy in that Hamiltonian is
/// `mean_field_energy` and whose canonical orbital energies are
/// `orbital_energies`.
///
/// # Errors
/// Every refusal of the solver chosen: [`QError::Unsupported`] above its
/// ceiling, [`QError::MemoryExceeded`], [`QError::Numeric`] for amplitudes
/// that do not converge, and [`QError::Cancelled`].
pub(crate) fn correlation(
    ctx: &Ctx,
    reference: &cc::Reference<'_>,
    orbital_energies: &[f64],
    mean_field_energy: f64,
    solver: Solver,
    settings: CcsdSettings,
) -> Result<Correlated> {
    let plain = |correlation: f64| Correlated {
        correlation,
        t1_diagnostic: None,
        triples: None,
    };
    match solver {
        Solver::MeanField => Ok(plain(0.0)),
        Solver::Mp2 => {
            let result = mp2::run(
                ctx,
                reference.eri,
                reference.coefficients,
                orbital_energies,
                reference.alpha,
                Mp2Settings {
                    frozen_core: settings.frozen_core,
                    ..Mp2Settings::default()
                },
            )?;
            Ok(plain(result.correlation))
        }
        Solver::Casci => {
            let frozen = settings.frozen_core.unwrap_or(0);
            let nmo = reference.coefficients.cols();
            if frozen > reference.alpha {
                return Err(QError::InvalidInput {
                    field: "embed.frozen_core".into(),
                    message: format!(
                        "{frozen} frozen orbitals but only {} are occupied",
                        reference.alpha
                    ),
                });
            }
            let pairs = reference.alpha - frozen;
            let sector = Sector {
                alpha: pairs,
                beta: pairs,
            };
            determinant_ceiling(nmo - frozen, sector)?;
            let space = ActiveSpace {
                core: (0..frozen).collect(),
                active: (frozen..nmo).collect(),
                electrons: 2 * pairs,
            };
            let h = active::hamiltonian(
                ctx,
                reference.core_hamiltonian,
                reference.eri,
                reference.coefficients,
                &space,
            )?;
            let exact = casci::run(ctx, &h, sector)?;
            Ok(plain(exact.energy - mean_field_energy))
        }
        Solver::Ccsd | Solver::CcsdT => {
            let singles_doubles = ccsd::run(ctx, reference, settings)?;
            if (singles_doubles.reference_energy - mean_field_energy).abs()
                > 1e-7 * mean_field_energy.abs().max(1.0)
            {
                return Err(QError::Internal {
                    location: "embed/solve".into(),
                    message: format!(
                        "the coupled-cluster reference energy {:.12} is not the embedded \
                         mean-field energy {mean_field_energy:.12}",
                        singles_doubles.reference_energy
                    ),
                });
            }
            if solver == Solver::Ccsd {
                return Ok(Correlated {
                    correlation: singles_doubles.correlation,
                    t1_diagnostic: Some(singles_doubles.t1_diagnostic),
                    triples: None,
                });
            }
            let perturbative = triples::run(ctx, reference, &singles_doubles)?;
            Ok(Correlated {
                correlation: perturbative.correlation,
                t1_diagnostic: Some(singles_doubles.t1_diagnostic),
                triples: Some(perturbative.correction),
            })
        }
    }
}

/// Refuse an exact diagonalisation above the dense solver's ceiling, by
/// name and before anything is built.
///
/// # Errors
/// [`QError::Unsupported`] naming the space and the ceiling.
pub(crate) fn determinant_ceiling(orbitals: usize, sector: Sector) -> Result<usize> {
    casci::dimension(orbitals, sector).map_err(|_| QError::Unsupported {
        what: format!(
            "exact diagonalisation of {} electrons in {orbitals} orbitals; the dense solver's \
             ceiling is {} determinants and 32 orbitals",
            sector.alpha + sector.beta,
            casci::MAX_DETERMINANTS
        ),
        hint: Some(
            "choose a smaller fragment or an active window, or a coupled-cluster solver".into(),
        ),
    })
}

/// The identity matrix as the overlap of an orthonormal working basis.
pub(crate) fn unit_overlap(n: usize) -> Matrix<f64> {
    Matrix::identity(n)
}

/// Largest difference between a correlation energy recomputed from
/// amplitudes and the one their solver reported, relative to the larger of
/// that energy and one Hartree.
const AMPLITUDE_CONSISTENCY: f64 = 1e-9;

/// The amplitudes of a correlated treatment of an embedded determinant, for
/// an energy functional that partitions them.
#[derive(Debug, Clone)]
pub(crate) struct Amplitudes {
    /// Correlated occupied orbitals, `o`.
    pub(crate) occupied: usize,
    /// Virtual orbitals, `v`.
    pub(crate) virtuals: usize,
    /// Singles, `[i·v + a]`; zero for MP2.
    pub(crate) t1: Vec<f64>,
    /// Doubles, `[((i·o + j)·v + a)·v + b]`.
    pub(crate) t2: Vec<f64>,
    /// `(ia|jb)` over the same orbitals.
    pub(crate) integrals: OvOv,
    /// The solver's own correlation energy of the whole embedded problem,
    /// without `(T)`.
    pub(crate) correlation: f64,
    /// The `T₁` diagnostic, for the coupled-cluster solvers.
    pub(crate) t1_diagnostic: Option<f64>,
    /// For CCSD(T): the `(T)` energy resolved by one occupied index of each
    /// of its two factors, `o × o` row-major (see [`triples_by_occupied`]);
    /// its trace is the solver's `(T)` correction.
    pub(crate) triples: Option<Vec<f64>>,
}

/// The amplitudes of `solver` — MP2, CCSD or CCSD(T) — on the determinant
/// `reference` describes, whose orbitals are canonical with energies
/// `orbital_energies`.
///
/// The MP2 amplitudes are formed here from the integrals and the orbital
/// energies and their energy is checked against [`mp2::run`]; the
/// coupled-cluster ones are the solver's, and the `(T)` resolution is
/// checked against [`triples::run`]. Nothing is frozen.
///
/// # Errors
/// As [`correlation`]; [`QError::Numeric`] for a reference that violates the
/// Brillouin condition or has a vanishing denominator;
/// [`QError::Internal`] for a solver without amplitudes and for amplitudes
/// whose energy is not the solver's.
pub(crate) fn amplitudes(
    ctx: &Ctx,
    reference: &cc::Reference<'_>,
    orbital_energies: &[f64],
    solver: Solver,
    settings: CcsdSettings,
) -> Result<Amplitudes> {
    let o = reference.alpha;
    let v = reference.coefficients.cols() - o;
    let integrals = ao2mo::occupied_virtual(ctx, reference.eri, reference.coefficients, o, 0)?;
    let inconsistent = |what: &str, ours: f64, theirs: f64| QError::Internal {
        location: "embed/solve".into(),
        message: format!("the {what} recomputed here is {ours:.12}, the solver's {theirs:.12}"),
    };
    match solver {
        Solver::Mp2 => {
            let t2 = first_order_doubles(&integrals, orbital_energies)?;
            let t1 = vec![0.0; o * v];
            let ours = pair_energy(&integrals, &t1, &t2);
            let theirs = mp2::run(
                ctx,
                reference.eri,
                reference.coefficients,
                orbital_energies,
                o,
                Mp2Settings::default(),
            )?
            .correlation;
            if (ours - theirs).abs() > AMPLITUDE_CONSISTENCY * theirs.abs().max(1.0) {
                return Err(inconsistent("MP2 energy", ours, theirs));
            }
            Ok(Amplitudes {
                occupied: o,
                virtuals: v,
                t1,
                t2,
                integrals,
                correlation: theirs,
                t1_diagnostic: None,
                triples: None,
            })
        }
        Solver::Ccsd | Solver::CcsdT => {
            let singles_doubles = ccsd::run(ctx, reference, settings)?;
            if singles_doubles.active_occupied != o || singles_doubles.virtuals != v {
                return Err(QError::Internal {
                    location: "embed/solve".into(),
                    message: "the coupled-cluster amplitudes do not have the problem's shape"
                        .into(),
                });
            }
            if singles_doubles.brillouin_violation > cc::CANONICAL_TOLERANCE {
                return Err(QError::Numeric {
                    operation: "embed/solve".into(),
                    message: format!(
                        "the embedded determinant violates the Brillouin condition by {:.3e} Eh; \
                         the projected energy omits the singles Fock term",
                        singles_doubles.brillouin_violation
                    ),
                });
            }
            let ours = pair_energy(&integrals, &singles_doubles.t1, &singles_doubles.t2);
            let theirs = singles_doubles.correlation;
            if (ours - theirs).abs() > AMPLITUDE_CONSISTENCY * theirs.abs().max(1.0) {
                return Err(inconsistent("CCSD energy", ours, theirs));
            }
            let resolved = if solver == Solver::CcsdT {
                let perturbative = triples::run(ctx, reference, &singles_doubles)?;
                let resolved =
                    triples_by_occupied(ctx, reference, orbital_energies, &singles_doubles)?;
                let mut trace = 0.0;
                for i in 0..o {
                    trace += resolved[i * o + i];
                }
                let theirs = perturbative.correction;
                if (trace - theirs).abs() > AMPLITUDE_CONSISTENCY * theirs.abs().max(1.0) {
                    return Err(inconsistent("(T) energy", trace, theirs));
                }
                Some(resolved)
            } else {
                None
            };
            Ok(Amplitudes {
                occupied: o,
                virtuals: v,
                t1_diagnostic: Some(singles_doubles.t1_diagnostic),
                t1: singles_doubles.t1,
                t2: singles_doubles.t2,
                integrals,
                correlation: theirs,
                triples: resolved,
            })
        }
        Solver::MeanField | Solver::Casci => Err(QError::Internal {
            location: "embed/solve".into(),
            message: format!("the {} solver has no amplitudes", solver.name()),
        }),
    }
}

/// First-order doubles `(ia|jb) / (ε_i + ε_j − ε_a − ε_b)` over canonical
/// orbitals with energies `orbital_energies`, occupied first, laid out
/// `[((i·o + j)·v + a)·v + b]`.
///
/// # Errors
/// [`QError::Numeric`] for a denominator below `1e-8` Eh in magnitude.
pub(crate) fn first_order_doubles(integrals: &OvOv, orbital_energies: &[f64]) -> Result<Vec<f64>> {
    let (o, v) = (integrals.nocc, integrals.nvir);
    let mut t2 = vec![0.0; o * o * v * v];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let gap = orbital_energies[i] + orbital_energies[j]
                        - orbital_energies[o + a]
                        - orbital_energies[o + b];
                    if gap.abs() < 1e-8 {
                        return Err(QError::Numeric {
                            operation: "embed/solve".into(),
                            message: format!(
                                "an MP2 denominator of {gap:.3e} Eh: the determinant has no gap"
                            ),
                        });
                    }
                    t2[((i * o + j) * v + a) * v + b] = integrals.get(i, a, j, b) / gap;
                }
            }
        }
    }
    Ok(t2)
}

/// `Σ_ijab (t_ij^ab + t_i^a t_j^b) [2(ia|jb) − (ib|ja)]`.
fn pair_energy(integrals: &OvOv, t1: &[f64], t2: &[f64]) -> f64 {
    let (o, v) = (integrals.nocc, integrals.nvir);
    let mut energy = 0.0;
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let tau = t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b];
                    energy += tau * (2.0 * integrals.get(i, a, j, b) - integrals.get(i, b, j, a));
                }
            }
        }
    }
    energy
}

/// Largest `o³v³` a resolved `(T)` evaluation stores, in elements: three
/// such arrays are held.
pub(crate) const MAX_RESOLVED_TRIPLES: usize = 1 << 24;

/// The `(T)` energy resolved by occupied orbital: the `o × o` matrix
///
/// ```text
/// M_{i′i} = Σ_jk Σ_abc Z_{i′jk}^{abc} V_{ijk}^{abc} / (3 D_{ijk}^{abc}),
/// ```
///
/// with `W`, `V`, `Z` and `D` as in [`qemicore_corr::cc::triples`]. Its
/// trace is the `(T)` correction; `Σ_{ii′} P_{ii′} M_{i′i}` is the share of
/// a projector `P` on the occupied orbitals, and the shares of projectors
/// that add up to the identity add up to the correction.
///
/// `W` is stored whole, `o³v³`, so this is for clusters, not molecules: the
/// triples module's own evaluation stores nothing of that size and is what
/// the caller checks the trace against.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_RESOLVED_TRIPLES`];
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "four six-index loops that are one formula; a helper per loop would only hide which \
              index is which"
)]
fn triples_by_occupied(
    ctx: &Ctx,
    reference: &cc::Reference<'_>,
    orbital_energies: &[f64],
    amplitudes: &ccsd::CcsdResult,
) -> Result<Vec<f64>> {
    let (o, v) = (amplitudes.active_occupied, amplitudes.virtuals);
    let n = o + v;
    let size = o
        .checked_pow(3)
        .and_then(|o3| v.checked_pow(3).and_then(|v3| o3.checked_mul(v3)))
        .filter(|size| *size <= MAX_RESOLVED_TRIPLES)
        .ok_or_else(|| QError::Unsupported {
            what: format!(
                "the fragment-resolved (T) energy for {o} occupied and {v} virtual cluster \
                 orbitals; it stores o^3 v^3 amplitudes and its ceiling is \
                 {MAX_RESOLVED_TRIPLES} of them"
            ),
            hint: Some("raise the bath threshold, or use the CCSD solver".into()),
        })?;
    let _workspace = Reservation::new(
        ctx,
        crate::linear::mebibytes((size as u128).checked_mul(3))?,
    )?;
    let mo = ao2mo::full(ctx, reference.eri, reference.coefficients)?;
    let g = |p: usize, q: usize, r: usize, s: usize| mo[((p * n + q) * n + r) * n + s];
    let t2 = |i: usize, j: usize, a: usize, b: usize| amplitudes.t2[((i * o + j) * v + a) * v + b];
    let at = |i: usize, j: usize, k: usize, a: usize, b: usize, c: usize| {
        ((((i * o + j) * o + k) * v + a) * v + b) * v + c
    };

    // The unsymmetrised term, then its six simultaneous permutations.
    let mut bare = vec![0.0; size];
    for i in 0..o {
        ctx.check_cancelled()?;
        for j in 0..o {
            for k in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        for c in 0..v {
                            let mut acc = 0.0;
                            for d in 0..v {
                                acc += g(i, o + a, o + b, o + d) * t2(k, j, c, d);
                            }
                            for l in 0..o {
                                acc -= g(i, o + a, j, l) * t2(l, k, b, c);
                            }
                            bare[at(i, j, k, a, b, c)] = acc;
                        }
                    }
                }
            }
        }
    }
    let mut w = vec![0.0; size];
    for i in 0..o {
        for j in 0..o {
            for k in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        for c in 0..v {
                            w[at(i, j, k, a, b, c)] = bare[at(i, j, k, a, b, c)]
                                + bare[at(i, k, j, a, c, b)]
                                + bare[at(j, i, k, b, a, c)]
                                + bare[at(j, k, i, b, c, a)]
                                + bare[at(k, i, j, c, a, b)]
                                + bare[at(k, j, i, c, b, a)];
                        }
                    }
                }
            }
        }
    }
    // V / (3D), in the bare term's storage.
    let t1 = |i: usize, a: usize| amplitudes.t1[i * v + a];
    let mut weighted = bare;
    for i in 0..o {
        for j in 0..o {
            for k in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        for c in 0..v {
                            let gap =
                                orbital_energies[i] + orbital_energies[j] + orbital_energies[k]
                                    - orbital_energies[o + a]
                                    - orbital_energies[o + b]
                                    - orbital_energies[o + c];
                            let value = w[at(i, j, k, a, b, c)]
                                + g(i, o + a, j, o + b) * t1(k, c)
                                + g(i, o + a, k, o + c) * t1(j, b)
                                + g(j, o + b, k, o + c) * t1(i, a);
                            weighted[at(i, j, k, a, b, c)] = value / (3.0 * gap);
                        }
                    }
                }
            }
        }
    }
    let mut resolved = vec![0.0; o * o];
    for first in 0..o {
        ctx.check_cancelled()?;
        for j in 0..o {
            for k in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        for c in 0..v {
                            let z = 4.0 * w[at(first, j, k, a, b, c)]
                                + w[at(first, j, k, b, c, a)]
                                + w[at(first, j, k, c, a, b)]
                                - 2.0
                                    * (w[at(first, j, k, c, b, a)]
                                        + w[at(first, j, k, a, c, b)]
                                        + w[at(first, j, k, b, a, c)]);
                            for i in 0..o {
                                resolved[first * o + i] += z * weighted[at(i, j, k, a, b, c)];
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(resolved)
}
