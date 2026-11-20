//! Shared fixtures for the property-operator tests: water from geometry to
//! converged orbitals, densities from the mean-field and configuration-
//! interaction layers, and the reference value of every exported property
//! computed by this crate's existing density-based routines.
//!
//! Nothing here calls the code under test, `qemicore_props::operators`.

#![allow(
    dead_code,
    unreachable_pub,
    reason = "each test target uses the part of this module it needs"
)]

use std::collections::BTreeMap;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, OneParticleDensity, Reference};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::operators::{Orbitals, Sector};
use qemicore_props::{dipole, expectation, lowdin, mulliken, quadrupole, spin_populations};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::dense::Matrix;

/// Water, in bohr, deliberately away from the coordinate origin and from its
/// own centre of nuclear charge so that no origin term vanishes by accident.
pub const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.30, -0.10, 0.2217]),
    ("H", [0.30, 1.3309, -0.8867]),
    ("H", [0.30, -1.5309, -0.8867]),
];

pub fn water(charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        WATER
            .iter()
            .map(|(symbol, [x, y, z])| Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

pub fn settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    }
}

/// Neutral water in STO-3G: the closed-shell orbitals every test partitions,
/// and the integrals an active-space Hamiltonian is built from.
pub struct Water {
    pub neutral: Molecule,
    pub basis: BasisSet,
    pub engine: MdEngine,
    pub overlap: Matrix<f64>,
    pub core_hamiltonian: Matrix<f64>,
    pub eri: Vec<f64>,
    /// Restricted Hartree–Fock orbitals of the neutral molecule.
    pub coefficients: Matrix<f64>,
    pub occupied: usize,
}

impl Water {
    pub fn new(ctx: &Ctx) -> Self {
        let neutral = water(0, 1);
        let basis = BasisSet::build("STO-3G", &neutral).expect("basis");
        let engine = MdEngine::new();
        let one = |operator| {
            engine
                .one_electron(ctx, &neutral, &basis, operator, Derivative::Value)
                .expect("one-electron integrals")
        };
        let overlap = one(OneElectronOperator::Overlap);
        let core_hamiltonian = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian");
        let eri = engine
            .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
            .expect("two-electron integrals");
        let scf = rhf::run(ctx, &neutral, &basis, &engine, settings()).expect("rhf");
        Self {
            neutral,
            basis,
            engine,
            overlap,
            core_hamiltonian,
            eri,
            coefficients: scf.coefficients,
            occupied: scf.n_occupied,
        }
    }

    pub fn orbitals<'a>(
        &'a self,
        core: &'a [usize],
        active: &'a [usize],
        sector: Sector,
    ) -> Orbitals<'a> {
        Orbitals {
            coefficients: &self.coefficients,
            core,
            active,
            sector,
        }
    }

    /// The unrestricted spin densities of the cation, in the AO basis.
    pub fn cation_uhf(&self, ctx: &Ctx) -> (Matrix<f64>, Matrix<f64>) {
        let cation = water(1, 2);
        let scf = uhf::run(ctx, &cation, &self.basis, &self.engine, settings()).expect("uhf");
        (scf.alpha.density, scf.beta.density)
    }

    /// `Cᵀ S P S C` over all orbitals: an AO spin density in the orthonormal
    /// orbital basis, where it is the one-particle matrix of the state.
    pub fn in_orbitals(&self, density: &Matrix<f64>) -> Matrix<f64> {
        let sc = self.overlap.matmul(&self.coefficients).expect("S C");
        sc.transpose()
            .matmul(density)
            .expect("C^T S P")
            .matmul(&sc)
            .expect("C^T S P S C")
    }

    /// The active-space Hamiltonian of a partition and the ground state of
    /// `sector` in it, by the classical stack's configuration interaction.
    pub fn casci(
        &self,
        ctx: &Ctx,
        core: &[usize],
        active: &[usize],
        sector: Sector,
    ) -> (ActiveHamiltonian, Reference, OneParticleDensity) {
        let space = ActiveSpace {
            core: core.to_vec(),
            active: active.to_vec(),
            electrons: sector.alpha + sector.beta,
        };
        let hamiltonian = active::hamiltonian(
            ctx,
            &self.core_hamiltonian,
            &self.eri,
            &self.coefficients,
            &space,
        )
        .expect("active Hamiltonian");
        let ci_sector = casci::Sector {
            alpha: sector.alpha,
            beta: sector.beta,
        };
        let reference = casci::run(ctx, &hamiltonian, ci_sector).expect("casci");
        let density = casci::one_particle_density(ctx, active.len(), ci_sector, &reference)
            .expect("one-particle density");
        (hamiltonian, reference, density)
    }
}

/// `C_c C_cᵀ + C_a D C_aᵀ`: the AO spin density an active one-particle
/// matrix denotes, written here from the coefficient columns with the
/// general matrix product and not through the module under test.
pub fn ao_density(
    coefficients: &Matrix<f64>,
    core: &[usize],
    active: &[usize],
    density: &Matrix<f64>,
) -> Matrix<f64> {
    let pick = |which: &[usize]| {
        let mut out = Matrix::zeros(coefficients.rows(), which.len());
        for (slot, &k) in which.iter().enumerate() {
            for mu in 0..coefficients.rows() {
                out.set(mu, slot, coefficients.get(mu, k));
            }
        }
        out
    };
    let (c, a) = (pick(core), pick(active));
    let active_part = a
        .matmul(density)
        .expect("C D")
        .matmul(&a.transpose())
        .expect("C D C^T");
    if core.is_empty() {
        return active_part;
    }
    c.matmul(&c.transpose())
        .expect("C C^T")
        .axpy(1.0, &active_part)
        .expect("core + active")
}

/// The AO spin densities `(Pα, Pβ)` an active pair `(Dα, Dβ)` denotes:
/// frozen core plus the active part, virtuals empty.
pub fn ao_densities(
    water: &Water,
    core: &[usize],
    active: &[usize],
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> (Matrix<f64>, Matrix<f64>) {
    (
        ao_density(&water.coefficients, core, active, alpha),
        ao_density(&water.coefficients, core, active, beta),
    )
}

pub const AXES: [&str; 3] = ["x", "y", "z"];

/// Every property the operator module exports, from the AO spin densities by
/// the routines this crate had before it: `dipole`, `quadrupole`, `mulliken`,
/// `lowdin`, `spin_populations` and the density trace.
pub fn reference_values(
    ctx: &Ctx,
    water: &Water,
    mol: &Molecule,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> BTreeMap<String, f64> {
    let total = alpha.axpy(1.0, beta).expect("total density");
    let (basis, overlap, engine) = (&water.basis, &water.overlap, &water.engine);
    let mut out = BTreeMap::new();
    let trace =
        |density: &Matrix<f64>| expectation::density_matrix(ctx, density, overlap).expect("Tr(PS)");
    out.insert("electrons".to_string(), trace(&total));
    out.insert("spin_z".to_string(), 0.5 * (trace(alpha) - trace(beta)));

    let moment = dipole(ctx, engine, mol, basis, &total).expect("dipole");
    for (k, axis) in AXES.iter().enumerate() {
        out.insert(format!("dipole_{axis}"), moment.au[k]);
    }
    let second = quadrupole(ctx, engine, mol, basis, &total).expect("quadrupole");
    for (k, a) in AXES.iter().enumerate() {
        for (l, b) in AXES.iter().enumerate().skip(k) {
            out.insert(format!("quadrupole_{a}{b}"), second.traceless_au[k][l]);
        }
    }

    let mulliken_total = mulliken(&total, overlap, basis, mol).expect("mulliken");
    let mulliken_spin = spin_populations(alpha, beta, overlap, basis, mol).expect("spin");
    let lowdin_total = lowdin(ctx, &total, overlap, basis, mol).expect("lowdin");
    let lowdin_alpha = lowdin(ctx, alpha, overlap, basis, mol).expect("lowdin alpha");
    let lowdin_beta = lowdin(ctx, beta, overlap, basis, mol).expect("lowdin beta");
    for (atom, spin) in mulliken_spin.iter().enumerate() {
        out.insert(
            format!("mulliken_population_{atom}"),
            mulliken_total.populations[atom],
        );
        out.insert(
            format!("mulliken_charge_{atom}"),
            mulliken_total.charges[atom],
        );
        out.insert(format!("mulliken_spin_{atom}"), *spin);
        out.insert(
            format!("lowdin_population_{atom}"),
            lowdin_total.populations[atom],
        );
        out.insert(format!("lowdin_charge_{atom}"), lowdin_total.charges[atom]);
        out.insert(
            format!("lowdin_spin_{atom}"),
            lowdin_alpha.populations[atom] - lowdin_beta.populations[atom],
        );
    }
    out
}

/// `diag(1, …, 1, 0, …, 0)` with `occupied` ones.
pub fn occupation(orbitals: usize, occupied: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(orbitals, orbitals);
    for p in 0..occupied {
        out.set(p, p, 1.0);
    }
    out
}
