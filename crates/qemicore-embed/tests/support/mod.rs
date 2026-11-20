//! Shared fixtures for the embedding tests: a molecule taken natively from
//! geometry to a converged closed-shell SCF, with everything an
//! `embed::Reference` borrows, and the independent whole-molecule
//! calculations the embeddings are compared with.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc;
use qemicore_embed::{Reference, UnrestrictedReference, fragment};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::dense::Matrix;

/// A converged closed-shell reference and the Hamiltonian it was converged
/// in.
pub(crate) struct Molecular {
    pub(crate) core: Matrix<f64>,
    pub(crate) overlap: Matrix<f64>,
    pub(crate) eri: Vec<f64>,
    pub(crate) coefficients: Matrix<f64>,
    pub(crate) orbital_energies: Vec<f64>,
    pub(crate) occupied: usize,
    pub(crate) nuclear: f64,
    pub(crate) scf_total: f64,
    pub(crate) function_atoms: Vec<usize>,
    pub(crate) atoms: usize,
}

impl Molecular {
    /// The reference as the embedding entry points take it.
    pub(crate) fn reference(&self) -> Reference<'_> {
        Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            alpha: self.occupied,
            beta: self.occupied,
            function_atoms: &self.function_atoms,
            atoms: self.atoms,
            nuclear_repulsion: self.nuclear,
        }
    }

    /// The same determinant as the coupled-cluster entry points take it.
    pub(crate) fn cc_reference(&self) -> cc::Reference<'_> {
        cc::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            alpha: self.occupied,
            beta: self.occupied,
        }
    }

    /// Molecular orbitals in the reference.
    pub(crate) fn nmo(&self) -> usize {
        self.coefficients.cols()
    }

    /// The exact total energy in this basis: full configuration interaction
    /// by `casci` in the canonical molecular orbitals, nuclear repulsion
    /// included. No embedding code is involved.
    pub(crate) fn full_ci_total(&self, ctx: &Ctx) -> f64 {
        let space = ActiveSpace {
            core: Vec::new(),
            active: (0..self.nmo()).collect(),
            electrons: 2 * self.occupied,
        };
        let h = active::hamiltonian(ctx, &self.core, &self.eri, &self.coefficients, &space)
            .expect("active Hamiltonian");
        casci::run(
            ctx,
            &h,
            Sector {
                alpha: self.occupied,
                beta: self.occupied,
            },
        )
        .expect("full CI")
        .energy
            + self.nuclear
    }
}

/// Atoms from `(symbol, [x, y, z])` in bohr.
pub(crate) fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

/// The same atoms rotated about a skew axis and translated: a rigid motion
/// with no special relation to any molecular axis.
pub(crate) fn moved(atoms: &[(&'static str, [f64; 3])]) -> Vec<(&'static str, [f64; 3])> {
    // Rotation by 0.7 rad about (1, 2, 3)/√14, by Rodrigues' formula.
    let axis = [1.0_f64, 2.0, 3.0].map(|x| x / 14.0_f64.sqrt());
    let (sine, cosine) = 0.7_f64.sin_cos();
    atoms
        .iter()
        .map(|(symbol, r)| {
            let dot = axis[0] * r[0] + axis[1] * r[1] + axis[2] * r[2];
            let cross = [
                axis[1] * r[2] - axis[2] * r[1],
                axis[2] * r[0] - axis[0] * r[2],
                axis[0] * r[1] - axis[1] * r[0],
            ];
            let shift = [0.3, -1.1, 2.4];
            let mut out = [0.0; 3];
            for k in 0..3 {
                out[k] =
                    cosine * r[k] + sine * cross[k] + (1.0 - cosine) * dot * axis[k] + shift[k];
            }
            (*symbol, out)
        })
        .collect()
}

/// SCF settings converged well below the tolerances the comparisons use.
pub(crate) fn scf_settings() -> ScfSettings {
    let mut settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// Geometry to a converged closed-shell SCF, natively: Hartree–Fock, or
/// Kohn–Sham when a term is given.
pub(crate) fn molecular(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    term: Option<&dyn FockContribution>,
) -> Molecular {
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
    let scf = rhf::run_with(ctx, mol, basis, &engine, scf_settings(), term).expect("scf");
    Molecular {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        orbital_energies: scf.orbital_energies,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
        scf_total: scf.energy_total,
        function_atoms: fragment::function_atoms(basis),
        atoms: mol.atoms.len(),
    }
}

/// Hartree–Fock in a named basis.
pub(crate) fn hartree_fock(ctx: &Ctx, atoms: &[(&str, [f64; 3])], basis: &str) -> Molecular {
    let mol = molecule(atoms);
    let basis = BasisSet::build(basis, &mol).expect("basis");
    molecular(ctx, &mol, &basis, None)
}

/// A linear chain of `n` hydrogen atoms along z, `spacing` bohr apart.
pub(crate) fn hydrogen_chain(n: usize, spacing: f64) -> Vec<(&'static str, [f64; 3])> {
    (0..n)
        .map(|k| ("H", [0.0, 0.0, spacing * k as f64]))
        .collect()
}

/// Run `work` in a pool of `threads` workers.
pub(crate) fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(work)
}

/// Bohr per ångström.
pub(crate) const ANGSTROM: f64 = 1.889_726_124_625_770_2;

/// Methanol with its O–H bond `oh` ångström long, in bohr: C, O, the
/// hydroxyl H, then the three methyl H. A plausible staggered geometry
/// (C–O 1.421 Å, C–H 1.09 Å), not an optimised one; nothing here depends on
/// it being a minimum.
pub(crate) fn methanol(oh: f64) -> Vec<(&'static str, [f64; 3])> {
    let oxygen = [-0.0469, -0.7580, 0.0];
    let direction = [0.9109_f64, -0.2940];
    let length = direction[0].hypot(direction[1]);
    let hydroxyl = [
        oxygen[0] + direction[0] / length * oh,
        oxygen[1] + direction[1] / length * oh,
        0.0,
    ];
    [
        ("C", [-0.0469, 0.6630, 0.0]),
        ("O", oxygen),
        ("H", hydroxyl),
        ("H", [-1.0919, 0.9810, 0.0]),
        ("H", [0.4459, 1.0680, 0.8900]),
        ("H", [0.4459, 1.0680, -0.8900]),
    ]
    .into_iter()
    .map(|(symbol, r)| (symbol, r.map(|x| x * ANGSTROM)))
    .collect()
}

/// The equilibrium O–H length used for methanol, in ångström.
pub(crate) const METHANOL_OH: f64 = 0.957;

/// A small quadrature for the density-functional tests: 30 radial shells
/// and degree-11 spheres, unpruned. The exactness statements tested hold for
/// any grid — the embedding and the SCF it is compared with share one — so
/// its quality is not what is being tested, and a coarse one keeps the suite
/// fast.
pub(crate) fn small_grid() -> qemicore_dft::grid::GridSettings {
    qemicore_dft::grid::GridSettings {
        radial: 30,
        angular_degree: 11,
        prune: false,
    }
}

/// A PBE exchange-correlation term for `mol` on [`small_grid`].
pub(crate) fn pbe(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
) -> qemicore_dft::contribution::XcContribution {
    qemicore_dft::contribution::XcContribution::new(
        ctx,
        mol,
        basis,
        Box::new(qemicore_dft::functional::pbe::Pbe),
        small_grid(),
    )
    .expect("exchange-correlation term")
}

/// A converged unrestricted Hartree–Fock reference and its Hamiltonian.
pub(crate) struct OpenShell {
    pub(crate) core: Matrix<f64>,
    pub(crate) overlap: Matrix<f64>,
    pub(crate) eri: Vec<f64>,
    pub(crate) alpha_coefficients: Matrix<f64>,
    pub(crate) beta_coefficients: Matrix<f64>,
    pub(crate) alpha: usize,
    pub(crate) beta: usize,
    pub(crate) nuclear: f64,
    pub(crate) scf_total: f64,
    pub(crate) function_atoms: Vec<usize>,
    pub(crate) atoms: usize,
}

impl OpenShell {
    /// The reference as the unrestricted embedding takes it.
    pub(crate) fn reference(&self) -> UnrestrictedReference<'_> {
        UnrestrictedReference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            alpha_coefficients: &self.alpha_coefficients,
            beta_coefficients: &self.beta_coefficients,
            alpha: self.alpha,
            beta: self.beta,
            function_atoms: &self.function_atoms,
            atoms: self.atoms,
            nuclear_repulsion: self.nuclear,
        }
    }

    /// The same determinant as the unrestricted coupled-cluster module
    /// takes it.
    pub(crate) fn cc_reference(&self) -> cc::unrestricted::Reference<'_> {
        cc::unrestricted::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            alpha: cc::unrestricted::SpinOrbitals {
                coefficients: &self.alpha_coefficients,
                occupied: self.alpha,
            },
            beta: cc::unrestricted::SpinOrbitals {
                coefficients: &self.beta_coefficients,
                occupied: self.beta,
            },
        }
    }

    /// The exact total energy in this basis and `(N_α, N_β)` sector: full
    /// configuration interaction by `casci` over the α orbitals as the
    /// spatial basis (any orthonormal basis of the space gives the same
    /// eigenvalue), nuclear repulsion included. No embedding code is
    /// involved.
    pub(crate) fn full_ci_total(&self, ctx: &Ctx) -> f64 {
        let nmo = self.alpha_coefficients.cols();
        let space = ActiveSpace {
            core: Vec::new(),
            active: (0..nmo).collect(),
            electrons: self.alpha + self.beta,
        };
        let h = active::hamiltonian(ctx, &self.core, &self.eri, &self.alpha_coefficients, &space)
            .expect("active Hamiltonian");
        casci::run(
            ctx,
            &h,
            Sector {
                alpha: self.alpha,
                beta: self.beta,
            },
        )
        .expect("full CI")
        .energy
            + self.nuclear
    }
}

/// Geometry to a converged UHF determinant of the given charge and
/// multiplicity, natively.
pub(crate) fn unrestricted_hartree_fock(
    ctx: &Ctx,
    atoms: &[(&str, [f64; 3])],
    basis: &str,
    charge: i32,
    multiplicity: u32,
) -> OpenShell {
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule");
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let eri = engine
        .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let scf = uhf::run(ctx, &mol, &basis, &engine, scf_settings()).expect("uhf");
    OpenShell {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        alpha_coefficients: scf.alpha.coefficients,
        beta_coefficients: scf.beta.coefficients,
        alpha: scf.alpha.n_occupied,
        beta: scf.beta.n_occupied,
        nuclear: scf.energy_nuclear,
        scf_total: scf.energy_total,
        function_atoms: fragment::function_atoms(&basis),
        atoms: mol.atoms.len(),
    }
}
