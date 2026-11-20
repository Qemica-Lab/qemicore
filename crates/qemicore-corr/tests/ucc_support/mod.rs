//! Shared fixtures for the unrestricted coupled-cluster tests: a molecule
//! taken natively from geometry to a converged UHF or ROHF determinant, with
//! everything a `cc::unrestricted::Reference` borrows, and full configuration
//! interaction in the same Hamiltonian.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::unrestricted::{self, SpinOrbitals};
use qemicore_corr::cc::{self, CcsdSettings};
use qemicore_corr::sci;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, rohf, uhf};
use qemicore_tensor::dense::Matrix;

/// A single determinant with its own α and β orbitals, and the Hamiltonian
/// it was converged in.
pub(crate) struct Open {
    pub(crate) core: Matrix<f64>,
    pub(crate) overlap: Matrix<f64>,
    pub(crate) eri: Vec<f64>,
    /// α and β coefficient matrices.
    pub(crate) coefficients: [Matrix<f64>; 2],
    /// α and β orbital energies as the SCF reported them.
    pub(crate) orbital_energies: [Vec<f64>; 2],
    /// Occupied α and β orbitals.
    pub(crate) occupied: [usize; 2],
    pub(crate) nuclear: f64,
    pub(crate) scf_total: f64,
    pub(crate) scf_electronic: f64,
    /// `⟨S²⟩` as the SCF reported it.
    pub(crate) s_squared: f64,
}

impl Open {
    /// The reference as the unrestricted entry points take it.
    pub(crate) fn reference(&self) -> unrestricted::Reference<'_> {
        self.reference_with(&self.coefficients[0], &self.coefficients[1], self.occupied)
    }

    /// The same Hamiltonian with other orbitals or occupations.
    pub(crate) fn reference_with<'a>(
        &'a self,
        alpha: &'a Matrix<f64>,
        beta: &'a Matrix<f64>,
        occupied: [usize; 2],
    ) -> unrestricted::Reference<'a> {
        unrestricted::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            alpha: SpinOrbitals {
                coefficients: alpha,
                occupied: occupied[0],
            },
            beta: SpinOrbitals {
                coefficients: beta,
                occupied: occupied[1],
            },
        }
    }

    /// The determinant with the roles of the two spins exchanged.
    pub(crate) fn spin_flipped(&self) -> unrestricted::Reference<'_> {
        self.reference_with(
            &self.coefficients[1],
            &self.coefficients[0],
            [self.occupied[1], self.occupied[0]],
        )
    }

    /// Molecular orbitals of each spin.
    pub(crate) fn nmo(&self) -> usize {
        self.coefficients[0].cols()
    }

    /// The exact electronic energy of this Hamiltonian in the reference's
    /// `(N_α, N_β)` sector: full configuration interaction by `casci`, an
    /// eigensolve over determinants that shares no code with the amplitude
    /// equations.
    ///
    /// Full CI does not depend on the orbitals it is expanded in, so the α
    /// orbitals serve for both spins here even though the reference's β
    /// orbitals differ. With `frozen > 0` that is no longer true — the
    /// lowest `frozen` α orbitals are then doubly occupied and removed, and
    /// the result is the frozen-core full CI *in the α orbitals*, comparable
    /// with a coupled-cluster calculation only when both spins share those
    /// core orbitals (an ROHF or RHF determinant).
    pub(crate) fn full_ci_electronic(&self, ctx: &Ctx, frozen: usize) -> f64 {
        let sector = Sector {
            alpha: self.occupied[0] - frozen,
            beta: self.occupied[1] - frozen,
        };
        let space = ActiveSpace {
            core: (0..frozen).collect(),
            active: (frozen..self.nmo()).collect(),
            electrons: sector.alpha + sector.beta,
        };
        let h = active::hamiltonian(ctx, &self.core, &self.eri, &self.coefficients[0], &space)
            .expect("active Hamiltonian");
        casci::run(ctx, &h, sector).expect("full CI").energy
    }

    /// The all-electron exact energy and its `⟨S²⟩` by [`selected_full_ci`],
    /// in the α orbitals, started from the determinant of those orbitals
    /// that is nearest the reference: every occupied α orbital, and for β
    /// the α orbitals that overlap the occupied β space most. For a doublet
    /// whose unpaired α orbital lies below a doubly occupied one, that is
    /// not the determinant with the lowest orbitals filled, and starting
    /// there would find the lowest state of another symmetry.
    pub(crate) fn selected_full_ci(&self, ctx: &Ctx) -> (f64, f64) {
        let [alpha, beta] = &self.coefficients;
        let overlaps = alpha
            .transpose()
            .matmul(&self.overlap.matmul(beta).expect("S C"))
            .expect("C S C");
        let mut weights: Vec<(usize, f64)> = (0..self.nmo())
            .map(|p| {
                let weight = (0..self.occupied[1])
                    .map(|j| overlaps.get(p, j).powi(2))
                    .sum::<f64>();
                (p, weight)
            })
            .collect();
        weights.sort_by(|x, y| y.1.total_cmp(&x.1));
        let mut start = 0_u64;
        for p in 0..self.occupied[0] {
            start |= 1 << (2 * p);
        }
        for (p, _) in &weights[..self.occupied[1]] {
            start |= 1 << (2 * p + 1);
        }
        selected_full_ci(
            ctx,
            &self.core,
            &self.eri,
            alpha,
            Sector {
                alpha: self.occupied[0],
                beta: self.occupied[1],
            },
            Some(start),
        )
    }
}

/// The lowest state of the `(N_α, N_β)` sector that the determinant `start`
/// overlaps, and its `⟨S²⟩`: selected CI with a selection threshold of zero,
/// which is full configuration interaction within the symmetry block the
/// starting determinant belongs to, by a sparse eigensolver that shares
/// nothing with the amplitude equations. It reaches sectors the dense solver
/// of `casci` is too slow for in a test build, and it is how a singlet is
/// told from the `M_s = 0` component of a lower triplet: a closed-shell
/// determinant does not overlap the triplet.
///
/// `start` is in the bit convention of `casci` over the orbitals of
/// `coefficients` — bit `2p` is orbital `p` with α spin, `2p + 1` with β —
/// and `None` is the determinant with the lowest orbitals of each spin
/// filled.
pub(crate) fn selected_full_ci(
    ctx: &Ctx,
    core: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    sector: Sector,
    start: Option<u64>,
) -> (f64, f64) {
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..coefficients.cols()).collect(),
        electrons: sector.alpha + sector.beta,
    };
    let h = active::hamiltonian(ctx, core, eri, coefficients, &space).expect("Hamiltonian");
    let settings = sci::Settings {
        epsilon_variational: 0.0,
        epsilon_perturbative: 0.0,
        residual_tolerance: 1e-10,
        ..sci::Settings::default()
    };
    let start: Vec<u64> = start.into_iter().collect();
    let result = sci::run(ctx, &h, sector, &start, &settings).expect("selected CI");
    // Nothing was left outside the selected space for perturbation theory.
    assert_eq!(result.energy_pt2.to_bits(), 0.0_f64.to_bits());
    (result.energy_variational, result.spin_squared)
}

/// Atoms from `(symbol, [x, y, z])` in bohr.
pub(crate) fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// The Hamiltonian in atomic orbitals: core matrix, overlap, two-electron
/// integrals.
fn hamiltonian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
) -> (Matrix<f64>, Matrix<f64>, Vec<f64>) {
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, mol, basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let eri = engine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    (
        kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
    )
}

fn scf_settings(follow: bool) -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        max_iterations: 400,
        stability: StabilitySettings {
            mode: if follow {
                StabilityMode::Follow
            } else {
                StabilityMode::Off
            },
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    }
}

/// Geometry to converged UHF, natively, the way the job layer builds the
/// reference of an open-shell correlated method. With `follow`, an unstable
/// solution is left along its descent direction and re-converged, which is
/// how a symmetry-broken singlet is reached.
pub(crate) fn unrestricted(ctx: &Ctx, mol: &Molecule, basis: &str, follow: bool) -> Open {
    let basis = BasisSet::build(basis, mol).expect("basis");
    let (core, overlap, eri) = hamiltonian(ctx, mol, &basis);
    let scf = uhf::run(ctx, mol, &basis, &MdEngine::new(), scf_settings(follow)).expect("uhf");
    Open {
        core,
        overlap,
        eri,
        occupied: [scf.alpha.n_occupied, scf.beta.n_occupied],
        coefficients: [scf.alpha.coefficients, scf.beta.coefficients],
        orbital_energies: [scf.alpha.orbital_energies, scf.beta.orbital_energies],
        nuclear: scf.energy_nuclear,
        scf_total: scf.energy_total,
        scf_electronic: scf.energy_electronic,
        s_squared: scf.s_squared,
    }
}

/// Geometry to converged ROHF, natively: one orbital set, read by both
/// spins with unequal occupations.
pub(crate) fn restricted_open(ctx: &Ctx, mol: &Molecule, basis: &str) -> Open {
    let basis = BasisSet::build(basis, mol).expect("basis");
    let (core, overlap, eri) = hamiltonian(ctx, mol, &basis);
    let scf = rohf::run(ctx, mol, &basis, &MdEngine::new(), scf_settings(false)).expect("rohf");
    let s_squared = scf.s_squared();
    Open {
        core,
        overlap,
        eri,
        occupied: [scf.occupation.alpha, scf.occupation.beta],
        coefficients: [scf.coefficients.clone(), scf.coefficients],
        orbital_energies: [scf.orbital_energies.clone(), scf.orbital_energies],
        nuclear: scf.energy_nuclear,
        scf_total: scf.energy_total,
        scf_electronic: scf.energy_electronic,
        s_squared,
    }
}

/// The orbitals with columns `p` and `q` mixed by a plane rotation.
pub(crate) fn rotated(coefficients: &Matrix<f64>, p: usize, q: usize, angle: f64) -> Matrix<f64> {
    let (sine, cosine) = angle.sin_cos();
    let mut out = coefficients.clone();
    for row in 0..out.rows() {
        let (a, b) = (coefficients.get(row, p), coefficients.get(row, q));
        out.set(row, p, cosine * a + sine * b);
        out.set(row, q, -sine * a + cosine * b);
    }
    out
}

/// Tight convergence for comparisons at the 1e-9 Eh level.
pub(crate) fn tight() -> CcsdSettings {
    CcsdSettings {
        energy_tolerance: 1e-12,
        residual_tolerance: 1e-10,
        ..cc::CcsdSettings::default()
    }
}
