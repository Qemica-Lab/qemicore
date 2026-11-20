//! A periodic Hartree–Fock state handed to the fragment solvers: the
//! Gaussian-Bloch bridge, and the composite it exists for.
//!
//! [`crate::sie`] takes a molecule. A crystal sampled on a k-mesh *is* a
//! molecule-shaped problem — the Born–von Kármán supercell the mesh is the Γ
//! point of, with real orbitals — once three things are said: which basis
//! its matrices are in, which two-electron operator it has, and which
//! one-electron operator makes the periodic Fock matrix its own. This module
//! says them, runs the molecular embedding on the result for the fragments
//! chosen, and assembles
//!
//! ```text
//! E/cell ≈ E_HF + E_MP2(k-mesh) + (1/c) Σ_x [E_x(CCSD(T)) − E_x(MP2)],
//! ```
//!
//! the fragments `x` covering `c` primitive cells, with both fragment
//! energies from the same clusters.
//!
//! # The supercell as a molecule
//!
//! [`Supercell`] is plain data, in the real basis of the atom-centred
//! functions of every cell of the supercell, each summed over the
//! supercell's own images:
//!
//! * the overlap, the lattice-summed kinetic energy and nuclear attraction,
//!   and the converged Fock matrix;
//! * the two-electron integrals of the periodic Coulomb kernel `ψ` *without*
//!   its zero-wavevector component, which is what periodic density fitting
//!   gives ([`integrals`] contracts real fitted factors);
//! * the Madelung constant `ξ` of the supercell lattice.
//!
//! The kernel that is `1/r` at short range is `ψ + ξ` (the probe-charge
//! treatment the mean field in `qemicore_gbloch::rhf` applies to exchange).
//! Here it is applied to every integral:
//!
//! ```text
//! (μν|λσ) = (μν|λσ)_ψ + ξ S_μν S_λσ.
//! ```
//!
//! The added term is `ξ N̂(N̂ − 1)/2`, a number at fixed electron count. With
//! `D = C_occ C_occᵀ` and `N_occ` doubly occupied orbitals, the Fock matrix
//! of this Hamiltonian is
//!
//! ```text
//! T + V + 2J[D] − K[D] = F_periodic + 2 ξ N_occ S,
//! ```
//!
//! the periodic one — whose Coulomb term drops the constant against the
//! nuclei's and whose exchange carries `ξ S D S` — shifted uniformly. So the
//! one-electron operator is taken as `h = F_periodic − 2J[D] + K[D]`, which
//! is `T + V − 2 ξ N_occ S`, and the periodic determinant is the
//! Hartree–Fock solution of a genuine two-body Hamiltonian with the periodic
//! orbital energies. What that fixes:
//!
//! * MP2 in the whole supercell is the Γ-point MP2 of the periodic code:
//!   occupied–virtual pair densities carry no charge, and the gaps are the
//!   periodic ones.
//! * CCSD does not depend on `ξ` at all (the Hamiltonian changes by a
//!   function of `N̂`); MP2 and `(T)` do, through the gap.
//! * In a large cell everything tends to the molecule's.
//!
//! The identity above is *measured*: [`molecular_form`] rebuilds the Fock
//! matrix from the integrals and the orbitals of the supplied one and
//! refuses a difference above [`FOCK_TOLERANCE`]. A Kohn–Sham matrix, an
//! unconverged state, factors of another cell, a wrong Madelung constant or
//! a metal filled across its gap all fail there.
//!
//! # From a k-mesh
//!
//! [`fold`] makes a [`Supercell`] from a converged `qemicore_gbloch` state on
//! any Γ-centred mesh; the Γ point of a cell is the mesh of one point. With
//! `χ_μT = (1/N) Σ_k e^{−ik·T} φ_μk` the supercell function of the copy of
//! `μ` in cell `T`,
//!
//! ```text
//! A[μT, νT′]   = (1/N) Σ_k e^{ik·(T − T′)} A_μν(k)              A = S, T + V, F
//! 𝔅_qR[μT, νT′] = N^{−3/2} Σ_{k₂ − k₁ ≡ q} e^{ik₁·T} e^{−ik₂·T′} B_Rμν(k₁, k₂)
//! (μT νT′|λU σU′)_ψ = Σ_qR 𝔅_qR[μT, νT′] conj(𝔅_qR[σU′, λU]).
//! ```
//!
//! Nothing is approximated: the sums are finite and the results are real up
//! to rounding, which is measured ([`Folded::imaginary`]) and refused above
//! [`FOLD_TOLERANCE`]. Functions are ordered cell by cell, the cells as
//! `(i·n₂ + j)·n₃ + k` over the mesh divisions, and atom `a` of cell `c` is
//! atom `c · atoms + a`: the order of the replicated cell.
//!
//! # The fragments
//!
//! The fragments are atoms of the supercell and need not cover it: each
//! one's cluster and share of the correlation energy are those of
//! [`crate::sie`] in a complete partition, and by translational symmetry the
//! atoms of one primitive cell stand for every cell. Local orbitals are the
//! symmetrically orthogonalised functions of the supercell.
//!
//! # What is refused
//!
//! Everything [`crate::sie`] refuses; a supercell above
//! [`MAX_FUNCTIONS`] (the integrals are dense); a Fock matrix that is not
//! that of the supplied Hamiltonian; in [`fold`], a state that is not
//! converged, is smeared, lost overlap directions, or whose fit does not
//! hold every k-pair.
//!
//! # Sources
//!
//! The composite is the layered scheme the systematically improvable and
//! regional embeddings use for solids (Nusspickel and Booth 2022; Lau,
//! Knizia and Berkelbach 2021): a high-level fragment energy with the
//! long-range remainder from full-system MP2. Neither paper's numbers are
//! reproduced here, and neither's finite-size extrapolation is implemented:
//! the periodic MP2 energy is whatever the caller passes. The treatment of
//! the kernel is this module's own statement of the probe-charge constant of
//! Paier and co-workers, applied to the correlated Hamiltonian.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::cc::CcsdSettings;
use qemicore_gbloch::fitting::{Fitted, Pairs};
use qemicore_gbloch::overlap::OneElectron;
use qemicore_gbloch::rhf::RhfResult;
use qemicore_gbloch::{C, CMatrix, Cell, KPoints};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::Reference;
use crate::fragment::{self, LocalOrbitals};
use crate::linear::{self, mebibytes, symmetrized};
use crate::sie::{self, SieFragment, SieSettings};
use crate::solve::Solver;

/// Largest supercell, in basis functions: the two-electron integrals are
/// held dense, `8 · n⁴` bytes — 134 MiB here.
pub const MAX_FUNCTIONS: usize = 64;

/// Largest element, in Hartree, by which the supplied Fock matrix may differ
/// from the one rebuilt from the supplied integrals and its own orbitals.
pub const FOCK_TOLERANCE: f64 = 1e-6;

/// Largest imaginary part a folded matrix or integral may have, relative to
/// the largest element of its kind (or one, if that is larger).
pub const FOLD_TOLERANCE: f64 = 1e-8;

/// A converged closed-shell periodic Hartree–Fock state in the real basis of
/// its Born–von Kármán supercell (module docs). Plain data: nothing here
/// names the engine that made it.
#[derive(Debug, Clone, Copy)]
pub struct Supercell<'a> {
    /// Kinetic energy plus lattice-summed nuclear attraction, the latter
    /// without its zero-wavevector component; `n × n`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap, `n × n`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// The converged Fock matrix, with the Madelung term in its exchange.
    pub fock: &'a Matrix<f64>,
    /// `(μν|λσ)` of the periodic kernel without its zero-wavevector
    /// component, flat `n⁴`, indexed `((μ·n + ν)·n + λ)·n + σ`.
    pub eri: &'a [f64],
    /// Madelung constant `ξ` of the supercell lattice, in Hartree.
    pub madelung: f64,
    /// Doubly occupied orbitals of the supercell.
    pub occupied: usize,
    /// The supercell atom each function is centred on.
    pub function_atoms: &'a [usize],
    /// Atoms in the supercell.
    pub atoms: usize,
}

/// The supercell as the molecular correlation code takes it.
#[derive(Debug, Clone)]
pub struct MolecularForm {
    /// `F − 2J[D] + K[D]`: the one-electron operator whose Hartree–Fock
    /// solution with [`MolecularForm::eri`] is the periodic determinant.
    pub core_hamiltonian: Matrix<f64>,
    /// The integrals with the Madelung term, `(μν|λσ)_ψ + ξ S_μν S_λσ`.
    pub eri: Vec<f64>,
    /// Canonical orbitals of the Fock matrix, real, in columns, ascending.
    pub coefficients: Matrix<f64>,
    /// Their energies: the periodic band energies of the supercell.
    pub orbital_energies: Vec<f64>,
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// Lowest virtual minus highest occupied orbital energy, in Hartree.
    pub gap: f64,
    /// Largest element of `F − (T + V − 2ξN_occ S + 2J[D] − K[D])`, in
    /// Hartree: how far the supplied Fock matrix is from the Hartree–Fock
    /// one of the supplied Hamiltonian.
    pub fock_defect: f64,
}

/// Settings of the fragment correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The high-level solver: CCSD(T), CCSD, or MP2 — with which the
    /// correction is zero by construction.
    pub solver: Solver,
    /// As [`SieSettings::bath_threshold`].
    pub bath_threshold: f64,
    /// As [`SieSettings::bno_threshold`]: zero makes every cluster the whole
    /// supercell.
    pub bno_threshold: f64,
    /// Coupled-cluster convergence; its frozen core must be `None`.
    pub ccsd: CcsdSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            solver: Solver::CcsdT,
            bath_threshold: 1e-6,
            bno_threshold: 1e-6,
            ccsd: CcsdSettings::default(),
        }
    }
}

/// One fragment's cluster solved at both levels.
#[derive(Debug, Clone)]
pub struct FragmentCorrection {
    /// The cluster and the fragment's share with the high-level solver.
    pub high: SieFragment,
    /// The same cluster with MP2.
    pub mp2: SieFragment,
    /// `high.correlation_energy − mp2.correlation_energy`.
    pub correction: f64,
}

/// The fragment correction of a periodic state.
#[derive(Debug, Clone)]
pub struct Correction {
    /// One entry per fragment, in the order given.
    pub fragments: Vec<FragmentCorrection>,
    /// Sum of the fragments' high-level shares, `(T)` included.
    pub high: f64,
    /// The `(T)` part of that sum, for CCSD(T).
    pub triples: Option<f64>,
    /// Sum of the fragments' MP2 shares in the same clusters.
    pub mp2: f64,
    /// `high − mp2`, summed fragment by fragment.
    pub correction: f64,
    /// The high-level solver.
    pub solver: Solver,
    /// The bath natural orbital threshold used.
    pub bno_threshold: f64,
    /// Whether the fragments contain every atom of the supercell: `high` and
    /// `mp2` are then correlation energies of the supercell.
    pub covers_supercell: bool,
    /// Whether every cluster is the whole supercell.
    pub full_bath: bool,
    /// As [`MolecularForm::fock_defect`].
    pub fock_defect: f64,
    /// As [`MolecularForm::gap`].
    pub gap: f64,
    /// The Madelung constant used.
    pub madelung: f64,
}

/// The composite energy per primitive cell and its terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Composite {
    /// Hartree–Fock energy per cell, as passed.
    pub reference_energy: f64,
    /// Periodic MP2 correlation energy per cell, as passed.
    pub periodic_mp2: f64,
    /// The fragments' high-level energy per cell.
    pub fragment_high: f64,
    /// The fragments' MP2 energy per cell, same clusters.
    pub fragment_mp2: f64,
    /// `fragment_high − fragment_mp2`.
    pub correction: f64,
    /// `periodic_mp2 + correction`.
    pub correlation_energy: f64,
    /// `reference_energy + correlation_energy`.
    pub energy_total: f64,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn unsupported(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.into()),
    }
}

/// Refuse a supercell above [`MAX_FUNCTIONS`].
fn check_size(functions: usize) -> Result<()> {
    if functions > MAX_FUNCTIONS {
        return Err(unsupported(
            format!(
                "the periodic embedding bridge for a supercell of {functions} basis functions; \
                 its ceiling is {MAX_FUNCTIONS}"
            ),
            "the supercell's two-electron integrals are held dense; use a smaller mesh or basis",
        ));
    }
    Ok(())
}

/// Storage [`molecular_form`] and [`run`] are admitted for on top of the
/// caller's arrays, in bytes, for `functions` supercell functions: one dense
/// integral array and twenty matrices, rounded up to a mebibyte.
/// [`crate::sie`] admits its own on top.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(functions: usize) -> Result<u64> {
    let count = || -> Option<u128> {
        let n = functions as u128;
        n.checked_pow(4)?
            .checked_add(linear::squares(20, functions)?)
    };
    mebibytes(count())
}

/// `(μν|λσ) = Σ_R B_Rμν B_Rλσ` from real fitted factors `rank × n × n`,
/// row-major, each slab symmetric: the integrals a [`Supercell`] takes, for
/// a caller that holds Γ-point factors as plain data.
///
/// # Errors
/// [`QError::InvalidInput`] for factors that are not whole `n × n` slabs,
/// are not finite or are not symmetric within `1e-8` of their largest
/// element; [`QError::Unsupported`] above [`MAX_FUNCTIONS`];
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn integrals(ctx: &Ctx, factors: &[f64], functions: usize) -> Result<Vec<f64>> {
    let ctx = ctx.child("embed/periodic-sie");
    check_size(functions)?;
    let n = functions;
    let square = n * n;
    if n == 0 || factors.is_empty() || !factors.len().is_multiple_of(square) {
        return Err(invalid(
            "embed.periodic_sie.factors",
            format!(
                "{} factor elements are not whole slabs of {n} x {n}",
                factors.len()
            ),
        ));
    }
    if factors.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "embed.periodic_sie.factors",
            "a fitted factor is not finite".into(),
        ));
    }
    let largest = factors.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let _workspace = Reservation::new(&ctx, workspace_bytes(n)?)?;
    let mut eri = vec![0.0; square * square];
    let mut slab = vec![0.0; square];
    for (index, raw) in factors.chunks_exact(square).enumerate() {
        ctx.check_cancelled()?;
        for mu in 0..n {
            for nu in 0..n {
                let (a, b) = (raw[mu * n + nu], raw[nu * n + mu]);
                if (a - b).abs() > 1e-8 * largest.max(1.0) {
                    return Err(invalid(
                        "embed.periodic_sie.factors",
                        format!(
                            "factor {index} is not symmetric: elements ({mu}, {nu}) and ({nu}, \
                             {mu}) differ by {:.3e}; real Γ-point factors of real functions are",
                            (a - b).abs()
                        ),
                    ));
                }
                slab[mu * n + nu] = 0.5 * (a + b);
            }
        }
        for (pair, &left) in slab.iter().enumerate() {
            if left == 0.0 {
                continue;
            }
            for (target, &right) in eri[pair * square..(pair + 1) * square]
                .iter_mut()
                .zip(&slab)
            {
                *target += left * right;
            }
        }
    }
    Ok(eri)
}

/// Decide what the arrays of a supercell decide.
fn validate(supercell: &Supercell<'_>) -> Result<usize> {
    let field = "embed.periodic_sie.supercell";
    let n = supercell.overlap.rows();
    check_size(n)?;
    if n == 0 {
        return Err(invalid(field, "the supercell has no basis function".into()));
    }
    for (name, matrix) in [
        ("overlap", supercell.overlap),
        ("core Hamiltonian", supercell.core_hamiltonian),
        ("Fock", supercell.fock),
    ] {
        if matrix.rows() != n || matrix.cols() != n {
            return Err(invalid(
                field,
                format!(
                    "the {name} matrix is {}x{}, not {n}x{n}",
                    matrix.rows(),
                    matrix.cols()
                ),
            ));
        }
        if !matrix.all_finite() {
            return Err(invalid(
                field,
                format!("the {name} matrix has a non-finite element"),
            ));
        }
        if !matrix.is_symmetric(1e-10 * matrix.max_abs().max(1.0)) {
            return Err(invalid(
                field,
                format!("the {name} matrix is not symmetric"),
            ));
        }
    }
    if n.checked_pow(4) != Some(supercell.eri.len()) {
        return Err(invalid(
            field,
            format!(
                "the integral array holds {} elements, not n^4 for {n} functions",
                supercell.eri.len()
            ),
        ));
    }
    if supercell.eri.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            field,
            "the integral array has a non-finite element".into(),
        ));
    }
    if !supercell.madelung.is_finite() {
        return Err(invalid(field, "the Madelung constant is not finite".into()));
    }
    if supercell.occupied == 0 || supercell.occupied >= n {
        return Err(invalid(
            field,
            format!(
                "{} doubly occupied orbitals out of {n}: the correction needs an occupied and an \
                 empty orbital",
                supercell.occupied
            ),
        ));
    }
    Ok(n)
}

/// The supercell as a molecular problem (module docs): its integrals with
/// the Madelung term, the one-electron operator that makes the periodic
/// Fock matrix its own, and real canonical orbitals.
///
/// # Errors
/// [`QError::InvalidInput`] for arrays that disagree with one another, are
/// not finite or not symmetric, and for no occupied or no empty orbital;
/// [`QError::Unsupported`] above [`MAX_FUNCTIONS`] and for a Fock matrix
/// that differs from the rebuilt one by more than [`FOCK_TOLERANCE`];
/// [`QError::Numeric`] for an overlap that is not positive definite;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn molecular_form(ctx: &Ctx, supercell: &Supercell<'_>) -> Result<MolecularForm> {
    let ctx = ctx.child("embed/periodic-sie");
    ctx.check_cancelled()?;
    let n = validate(supercell)?;
    let _workspace = Reservation::new(&ctx, workspace_bytes(n)?)?;
    let (s, xi, occupied) = (supercell.overlap, supercell.madelung, supercell.occupied);

    // (μν|λσ)_ψ + ξ S_μν S_λσ.
    let mut eri = supercell.eri.to_vec();
    let square = n * n;
    for mu in 0..n {
        for nu in 0..n {
            let left = xi * s.get(mu, nu);
            let row = &mut eri[(mu * n + nu) * square..(mu * n + nu + 1) * square];
            for lambda in 0..n {
                for sigma in 0..n {
                    row[lambda * n + sigma] += left * s.get(lambda, sigma);
                }
            }
        }
    }

    // Real canonical orbitals of the periodic Fock matrix.
    let x = linear::lowdin(&ctx, s)?.inverse_half;
    let (orbital_energies, rotation) =
        linalg::eigh(&ctx, &symmetrized(&linear::congruence(supercell.fock, &x)?))?;
    let coefficients = x.matmul(&rotation)?;
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..=mu {
            let mut acc = 0.0;
            for i in 0..occupied {
                acc += coefficients.get(mu, i) * coefficients.get(nu, i);
            }
            density.set(mu, nu, acc);
            density.set(nu, mu, acc);
        }
    }
    let (coulomb, exchange) = linear::coulomb_exchange(&ctx, &eri, &density)?;
    let mean_field = coulomb.axpy(1.0, &coulomb)?.axpy(-1.0, &exchange)?;
    let rebuilt = supercell
        .core_hamiltonian
        .axpy(-2.0 * xi * occupied as f64, s)?
        .axpy(1.0, &mean_field)?;
    let fock_defect = supercell.fock.axpy(-1.0, &rebuilt)?.max_abs();
    if fock_defect.is_nan() || fock_defect > FOCK_TOLERANCE {
        return Err(unsupported(
            format!(
                "a fragment correction on a Fock matrix that is not the Hartree-Fock one of the \
                 supplied supercell Hamiltonian: the two differ by {fock_defect:.3e} Eh, above \
                 {FOCK_TOLERANCE:e}"
            ),
            "the bridge takes a converged closed-shell Hartree-Fock insulator with the integrals, \
             the Madelung constant and the occupation of its own supercell",
        ));
    }
    let core_hamiltonian = symmetrized(&supercell.fock.axpy(-1.0, &mean_field)?);
    let gap = orbital_energies[occupied] - orbital_energies[occupied - 1];
    Ok(MolecularForm {
        core_hamiltonian,
        eri,
        coefficients,
        orbital_energies,
        occupied,
        gap,
        fock_defect,
    })
}

/// The fragment correction `Σ_x [E_x(high) − E_x(MP2)]` of a periodic
/// Hartree–Fock state over `fragments`, each a list of supercell atoms,
/// disjoint but not necessarily covering the supercell, in Löwdin orbitals
/// of the supercell.
///
/// Both levels use the clusters of [`crate::sie`] at the thresholds given.
/// With MP2 as the high level nothing is solved twice and the correction is
/// exactly zero.
///
/// # Errors
/// As [`molecular_form`] and [`crate::sie::run`] without its refusal of an
/// incomplete partition; [`QError::Internal`] if the two levels disagree on
/// a cluster.
pub fn run(
    ctx: &Ctx,
    supercell: &Supercell<'_>,
    fragments: &[Vec<usize>],
    settings: Settings,
) -> Result<Correction> {
    let form = molecular_form(ctx, supercell)?;
    let ctx = ctx.child("embed/periodic-sie");
    let reference = Reference {
        core_hamiltonian: &form.core_hamiltonian,
        overlap: supercell.overlap,
        eri: &form.eri,
        coefficients: &form.coefficients,
        alpha: form.occupied,
        beta: form.occupied,
        function_atoms: supercell.function_atoms,
        atoms: supercell.atoms,
        nuclear_repulsion: 0.0,
    };
    let (_, unassigned) = fragment::validate_atoms(fragments, supercell.atoms)?;
    let level = |solver: Solver| {
        sie::shares(
            &ctx,
            &reference,
            fragments,
            LocalOrbitals::Lowdin,
            SieSettings {
                solver,
                bath_threshold: settings.bath_threshold,
                bno_threshold: settings.bno_threshold,
                ccsd: settings.ccsd,
            },
            false,
        )
    };
    let low = level(Solver::Mp2)?;
    let high = if settings.solver == Solver::Mp2 {
        low.clone()
    } else {
        level(settings.solver)?
    };
    let mut out = Vec::with_capacity(fragments.len());
    let (mut correction, mut full_bath) = (0.0, true);
    for (index, (high, mp2)) in high.fragments.iter().zip(&low.fragments).enumerate() {
        if high.cluster_occupied != mp2.cluster_occupied
            || high.cluster_virtual != mp2.cluster_virtual
        {
            return Err(QError::Internal {
                location: "embed/periodic-sie".into(),
                message: format!(
                    "fragment {index}: the two levels were solved in different clusters"
                ),
            });
        }
        full_bath &= high.frozen_occupied == 0 && high.discarded_virtual == 0;
        let difference = high.correlation_energy - mp2.correlation_energy;
        correction += difference;
        out.push(FragmentCorrection {
            high: high.clone(),
            mp2: mp2.clone(),
            correction: difference,
        });
    }
    if !correction.is_finite() {
        return Err(QError::Numeric {
            operation: "embed/periodic-sie".into(),
            message: "the fragment correction is not finite".into(),
        });
    }
    Ok(Correction {
        fragments: out,
        high: high.correlation_energy,
        triples: high.triples_energy,
        mp2: low.correlation_energy,
        correction,
        solver: settings.solver,
        bno_threshold: settings.bno_threshold,
        covers_supercell: unassigned.is_empty(),
        full_bath,
        fock_defect: form.fock_defect,
        gap: form.gap,
        madelung: supercell.madelung,
    })
}

/// The composite energy per primitive cell: `reference_energy` and
/// `periodic_mp2` per cell from the periodic code (the MP2 on whatever mesh,
/// or extrapolation, the caller trusts) plus the fragment correction divided
/// by `cells`, the number of primitive cells the fragments' atoms make up —
/// one, for the atoms of one cell; the cells of the supercell, for all of
/// its atoms.
///
/// # Errors
/// [`QError::InvalidInput`] for `cells` of zero or an energy that is not
/// finite.
pub fn composite(
    reference_energy: f64,
    periodic_mp2: f64,
    correction: &Correction,
    cells: usize,
) -> Result<Composite> {
    if cells == 0 {
        return Err(invalid(
            "embed.periodic_sie.cells",
            "the fragments cover no primitive cell".into(),
        ));
    }
    let per_cell = 1.0 / cells as f64;
    let fragment_high = correction.high * per_cell;
    let fragment_mp2 = correction.mp2 * per_cell;
    let difference = correction.correction * per_cell;
    let correlation_energy = periodic_mp2 + difference;
    let energy_total = reference_energy + correlation_energy;
    if !energy_total.is_finite() {
        return Err(invalid(
            "embed.periodic_sie.composite",
            "a term of the composite energy is not finite".into(),
        ));
    }
    Ok(Composite {
        reference_energy,
        periodic_mp2,
        fragment_high,
        fragment_mp2,
        correction: difference,
        correlation_energy,
        energy_total,
    })
}

/// A `qemicore_gbloch` Hartree–Fock state folded to its supercell, owned.
#[derive(Debug, Clone)]
pub struct Folded {
    /// `T + V` in the supercell basis.
    pub core_hamiltonian: Matrix<f64>,
    /// The overlap.
    pub overlap: Matrix<f64>,
    /// The Fock matrix.
    pub fock: Matrix<f64>,
    /// The integrals without the zero-wavevector component.
    pub eri: Vec<f64>,
    /// The Madelung constant of the supercell, from the state.
    pub madelung: f64,
    /// Doubly occupied orbitals of the supercell.
    pub occupied: usize,
    /// The supercell atom of each function.
    pub function_atoms: Vec<usize>,
    /// Atoms in the supercell.
    pub atoms: usize,
    /// Primitive cells in the supercell: the k-points of the mesh.
    pub cells: usize,
    /// Atoms per primitive cell; cell `c` holds atoms `c · atoms_per_cell ..`.
    pub atoms_per_cell: usize,
    /// Hartree–Fock energy per primitive cell, from the state.
    pub energy_per_cell: f64,
    /// Largest imaginary part left by the fold, relative to the largest
    /// element of its kind.
    pub imaginary: f64,
}

impl Folded {
    /// The state as [`run`] takes it.
    #[must_use]
    pub fn supercell(&self) -> Supercell<'_> {
        Supercell {
            core_hamiltonian: &self.core_hamiltonian,
            overlap: &self.overlap,
            fock: &self.fock,
            eri: &self.eri,
            madelung: self.madelung,
            occupied: self.occupied,
            function_atoms: &self.function_atoms,
            atoms: self.atoms,
        }
    }
}

/// `e^{ix}`.
fn phase(x: f64) -> C {
    C::new(x.cos(), x.sin())
}

/// Track the largest imaginary part and the largest magnitude seen.
#[derive(Debug, Clone, Copy, Default)]
struct Realness {
    imaginary: f64,
    largest: f64,
}

impl Realness {
    fn see(&mut self, value: C) -> f64 {
        self.imaginary = self.imaginary.max(value.im.abs());
        self.largest = self.largest.max(value.abs());
        value.re
    }

    fn relative(self) -> f64 {
        self.imaginary / self.largest.max(1.0)
    }
}

/// `(1/N) Σ_k e^{ik·(T − T′)} A(k)` in the supercell basis.
fn fold_one_body(blocks: &[CMatrix], phases: &[Vec<C>], n: usize) -> (Matrix<f64>, Realness) {
    let cells = phases.len();
    let mut out = Matrix::zeros(cells * n, cells * n);
    let mut realness = Realness::default();
    let weight = 1.0 / cells as f64;
    for t in 0..cells {
        for u in 0..cells {
            for mu in 0..n {
                for nu in 0..n {
                    let mut acc = C::ZERO;
                    for (k, block) in blocks.iter().enumerate() {
                        acc += phases[t][k] * phases[u][k].conj() * block.get(mu, nu);
                    }
                    out.set(t * n + mu, u * n + nu, realness.see(acc.scale(weight)));
                }
            }
        }
    }
    (symmetrized(&out), realness)
}

/// A converged closed-shell `qemicore_gbloch` Hartree–Fock state on a
/// Γ-centred mesh, folded exactly to the real basis of the supercell the
/// mesh is the Γ point of (module docs). `one_electron` and `fitted` are
/// the lattice sums and the fit the state was converged with.
///
/// # Errors
/// [`QError::InvalidInput`] for lattice sums, a fit or a state of another
/// cell or mesh, a fit that does not hold every k-pair, and a state that is
/// not converged; [`QError::Unsupported`] for a smeared state, one that lost
/// overlap directions, a supercell above [`MAX_FUNCTIONS`], and a fold that
/// is not real within [`FOLD_TOLERANCE`]; [`QError::MemoryExceeded`] and
/// [`QError::Cancelled`].
#[allow(clippy::too_many_lines)] // Checks, the one-body folds, then the factor fold: in order.
pub fn fold(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    state: &RhfResult,
) -> Result<Folded> {
    let ctx = ctx.child("embed/periodic-sie");
    ctx.check_cancelled()?;
    let field = "embed.periodic_sie.fold";
    let (n, cells) = (cell.basis().n_functions(), kpoints.len());
    let per_k = |blocks: &[CMatrix]| {
        blocks.len() == cells && blocks.iter().all(|m| m.rows() == n && m.cols() == n)
    };
    if !(per_k(&one_electron.overlap)
        && per_k(&one_electron.kinetic)
        && per_k(&fitted.nuclear)
        && per_k(&state.fock)
        && fitted.functions() == n
        && fitted.rank.len() == cells
        && state.auxiliary_retained == fitted.rank)
    {
        return Err(invalid(
            field,
            "the lattice sums, the fit and the state are not of this cell and mesh".into(),
        ));
    }
    fitted.require(Pairs::All, "the embedding bridge")?;
    if !state.converged {
        return Err(invalid(
            field,
            "the Hartree-Fock state is not converged".into(),
        ));
    }
    if let Some(smeared) = &state.smearing {
        return Err(unsupported(
            format!(
                "the embedding bridge on a state with {} occupations",
                smeared.scheme.name()
            ),
            "the fragment solvers take a closed-shell determinant: use fixed occupations on an \
             insulator",
        ));
    }
    if state.overlap_dropped.iter().any(|&dropped| dropped > 0) {
        return Err(unsupported(
            "the embedding bridge on a state whose overlap lost directions to linear dependence"
                .into(),
            "the supercell's local orbitals must span exactly the state's; use a basis without \
             near-dependent functions",
        ));
    }
    let size = n
        .checked_mul(cells)
        .ok_or_else(|| invalid(field, "the supercell size overflows".into()))?;
    check_size(size)?;
    // The integrals with their imaginary parts, and the folded factors of
    // one transfer.
    let rank = fitted.rank.iter().max().copied().unwrap_or(0);
    let bytes = || -> Option<u128> {
        let square = (size as u128).checked_mul(size as u128)?;
        square
            .checked_mul(square)?
            .checked_mul(2)?
            .checked_add(square.checked_mul(rank as u128)?.checked_mul(4)?)
    };
    let _workspace = Reservation::new(&ctx, mebibytes(bytes())?)?;

    // e^{ik·T} for every cell T of the supercell, cells as (i·n₂ + j)·n₃ + k.
    let divisions = kpoints.divisions();
    let vectors = cell.vectors();
    let mut phases: Vec<Vec<C>> = Vec::with_capacity(cells);
    for i in 0..divisions[0] {
        for j in 0..divisions[1] {
            for k in 0..divisions[2] {
                let steps = [f64::from(i), f64::from(j), f64::from(k)];
                let translation = [0, 1, 2].map(|c| {
                    steps[0] * vectors[0][c] + steps[1] * vectors[1][c] + steps[2] * vectors[2][c]
                });
                phases.push(
                    kpoints
                        .cartesian()
                        .iter()
                        .map(|point| {
                            phase(
                                point[0] * translation[0]
                                    + point[1] * translation[1]
                                    + point[2] * translation[2],
                            )
                        })
                        .collect(),
                );
            }
        }
    }
    if phases.len() != cells {
        return Err(invalid(
            field,
            "the mesh divisions do not multiply to its number of k-points".into(),
        ));
    }

    let core: Vec<CMatrix> = one_electron
        .kinetic
        .iter()
        .zip(&fitted.nuclear)
        .map(|(kinetic, nuclear)| kinetic.add_scaled(1.0, nuclear))
        .collect();
    let (overlap, overlap_real) = fold_one_body(&one_electron.overlap, &phases, n);
    let (core_hamiltonian, core_real) = fold_one_body(&core, &phases, n);
    let (fock, fock_real) = fold_one_body(&state.fock, &phases, n);
    let mut imaginary = overlap_real
        .relative()
        .max(core_real.relative())
        .max(fock_real.relative());

    // The factors of each transfer q, folded, and their contraction.
    let square = size * size;
    let mut eri = vec![0.0; square * square];
    let mut eri_imaginary = vec![0.0; square * square];
    let scale = (cells as f64).powf(-1.5);
    for transfer in 0..cells {
        let rank = fitted.rank[transfer];
        let mut folded = vec![C::ZERO; rank * square];
        for k1 in 0..cells {
            ctx.check_cancelled()?;
            let Some(k2) = (0..cells).find(|&k2| kpoints.transfer(k1, k2) == transfer) else {
                return Err(invalid(
                    field,
                    "the mesh is not closed under momentum transfer".into(),
                ));
            };
            let block = fitted.tensor(k1, k2)?;
            if block.len() != rank * n * n {
                return Err(invalid(
                    field,
                    "a fitted tensor does not have the rank of its transfer".into(),
                ));
            }
            for (r, slab) in block.chunks_exact(n * n).enumerate() {
                let target = &mut folded[r * square..(r + 1) * square];
                for t in 0..cells {
                    for u in 0..cells {
                        let weight = (phases[t][k1] * phases[u][k2].conj()).scale(scale);
                        for mu in 0..n {
                            for nu in 0..n {
                                target[(t * n + mu) * size + u * n + nu] +=
                                    weight * slab[mu * n + nu];
                            }
                        }
                    }
                }
            }
        }
        // (ab|cd) += 𝔅[a, b] conj(𝔅[d, c]).
        let mut swapped = vec![C::ZERO; square];
        for slab in folded.chunks_exact(square) {
            ctx.check_cancelled()?;
            for c in 0..size {
                for d in 0..size {
                    swapped[c * size + d] = slab[d * size + c].conj();
                }
            }
            for (pair, &left) in slab.iter().enumerate() {
                if left == C::ZERO {
                    continue;
                }
                let real = &mut eri[pair * square..(pair + 1) * square];
                let imag = &mut eri_imaginary[pair * square..(pair + 1) * square];
                for ((re, im), &right) in real.iter_mut().zip(imag.iter_mut()).zip(&swapped) {
                    let value = left * right;
                    *re += value.re;
                    *im += value.im;
                }
            }
        }
    }
    let largest = eri.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let stray = eri_imaginary.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    imaginary = imaginary.max(stray / largest.max(1.0));
    if imaginary.is_nan() || imaginary > FOLD_TOLERANCE {
        return Err(unsupported(
            format!(
                "the embedding bridge on a mesh whose fold to the supercell is not real: a \
                 relative imaginary part of {imaginary:.3e}, above {FOLD_TOLERANCE:e}"
            ),
            "the fold is real for a Γ-centred mesh closed under k → −k with one fit for every \
             transfer",
        ));
    }

    let atoms_per_cell = cell.atoms().len();
    let per_function = fragment::function_atoms(cell.basis());
    let function_atoms = (0..cells)
        .flat_map(|c| per_function.iter().map(move |a| c * atoms_per_cell + a))
        .collect();
    Ok(Folded {
        core_hamiltonian,
        overlap,
        fock,
        eri,
        madelung: state.madelung,
        occupied: state.occupied * cells,
        function_atoms,
        atoms: atoms_per_cell * cells,
        cells,
        atoms_per_cell,
        energy_per_cell: state.energy_total,
        imaginary,
    })
}
