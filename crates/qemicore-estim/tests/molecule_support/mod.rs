//! Small molecules taken from geometry to a full-space Hamiltonian in the
//! Hartree–Fock orbitals natively, for the measurement tests: H2, linear
//! H4 and LiH in STO-3G at the 1 Å geometries of Yen, Ganeshram and
//! Izmaylov (arXiv:2201.01471) and of Choi, Loaiza and Izmaylov
//! (Quantum 7, 889 (2023)), whose tabulated variances the tests compare
//! with.
#![allow(
    dead_code,
    unreachable_pub,
    reason = "each test binary uses a different subset of this shared module"
)]

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_estim::Observable;
use qemicore_estim::sector::{Simulator, State};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_ops::{Complex, jordan_wigner};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_sim::statevector::Statevector;

/// A molecule's electronic Hamiltonian over all its Hartree–Fock orbitals
/// and its ground state in the closed-shell sector.
pub struct System {
    pub hamiltonian: ActiveHamiltonian,
    pub sector: Sector,
    /// The exact ground state's electronic energy, nuclei not included.
    pub energy: f64,
    pub reference: casci::Reference,
}

impl System {
    pub fn orbitals(&self) -> usize {
        self.hamiltonian.one_body.rows()
    }

    pub fn qubits(&self) -> usize {
        2 * self.orbitals()
    }

    /// The Jordan–Wigner Hamiltonian as one observable.
    pub fn observable(&self) -> Observable {
        let sum =
            jordan_wigner::hamiltonian(&self.hamiltonian.one_body, &self.hamiltonian.two_body)
                .expect("hamiltonian");
        Observable::from_pauli_sum(&sum).expect("observable")
    }

    pub fn simulator(&self, ctx: &Ctx) -> Simulator {
        Simulator::new(ctx, self.orbitals(), self.sector).expect("simulator")
    }

    /// The ground state in the sector.
    pub fn ground(&self, ctx: &Ctx, simulator: &Simulator) -> State {
        simulator
            .from_determinants(
                ctx,
                &self.reference.determinants,
                &self.reference.coefficients,
            )
            .expect("ground state")
    }

    /// The ground state on the register.
    pub fn ground_statevector(&self, ctx: &Ctx) -> Statevector {
        let simulator = self.simulator(ctx);
        simulator
            .to_statevector(ctx, &self.ground(ctx, &simulator))
            .expect("statevector")
    }

    /// The Hartree–Fock determinant: the lowest orbitals doubly occupied.
    pub fn hartree_fock_word(&self) -> u64 {
        (1u64 << (2 * self.sector.alpha)) - 1
    }

    pub fn hartree_fock(&self, ctx: &Ctx) -> Statevector {
        let word = usize::try_from(self.hartree_fock_word()).expect("word");
        Statevector::basis(ctx, self.qubits(), word).expect("determinant")
    }

    /// The ground state cut to the Hartree–Fock determinant and its single
    /// and double excitations, renormalised: a stand-in for a
    /// configuration-interaction singles-and-doubles proxy (it is the
    /// projection of the exact state, not the variational CISD state).
    pub fn singles_doubles(&self, ctx: &Ctx) -> Statevector {
        let reference = self.hartree_fock_word();
        let full = self.ground_statevector(ctx);
        let kept: Vec<Complex> = full
            .amplitudes()
            .iter()
            .enumerate()
            .map(|(word, z)| {
                if (word as u64 ^ reference).count_ones() <= 4 {
                    *z
                } else {
                    Complex::ZERO
                }
            })
            .collect();
        let norm = kept.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        Statevector::from_amplitudes(
            self.qubits(),
            kept.iter().map(|z| z.scale(1.0 / norm)).collect(),
        )
        .expect("proxy")
    }
}

/// Restricted Hartree–Fock in STO-3G, then the Hamiltonian over every
/// orbital and its lowest closed-shell state.
pub fn system(ctx: &Ctx, atoms: &[(&str, [f64; 3])]) -> System {
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| {
                Atom::new(symbol, Point::angstrom(*x, *y, *z)).expect("atom")
            })
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let eri = engine
        .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let mut settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let scf = rhf::run_with(ctx, &mol, &basis, &engine, settings, None).expect("scf");
    let orbitals = scf.coefficients.cols();
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..orbitals).collect(),
        electrons: 2 * scf.n_occupied,
    };
    let (hamiltonian, _) =
        active::hamiltonian_symmetric(ctx, &core, &eri, &scf.coefficients, &space)
            .expect("hamiltonian");
    let sector = Sector {
        alpha: scf.n_occupied,
        beta: scf.n_occupied,
    };
    let reference = casci::run(ctx, &hamiltonian, sector).expect("ground state");
    System {
        energy: reference.energy,
        hamiltonian,
        sector,
        reference,
    }
}

/// H2 at 1 Å.
pub fn h2(ctx: &Ctx) -> System {
    system(ctx, &[("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.0])])
}

/// Linear H4 with 1 Å between neighbours.
pub fn h4(ctx: &Ctx) -> System {
    system(
        ctx,
        &[
            ("H", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.0, 1.0]),
            ("H", [0.0, 0.0, 2.0]),
            ("H", [0.0, 0.0, 3.0]),
        ],
    )
}

/// LiH at 1 Å.
pub fn lih(ctx: &Ctx) -> System {
    system(ctx, &[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.0])])
}
