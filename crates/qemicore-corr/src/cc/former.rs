//! Whole calculations on the kernels as they were, against the same
//! calculations on the blocked product.
//!
//! In 2026-11 the matrix-shaped contractions of every coupled-cluster route
//! moved onto the tensor crate's blocked kernel in its fused order. The
//! equations, the convergence criteria and the iteration logic did not
//! change; the order of the arithmetic inside a contraction did, so every
//! energy moved in its last bits. The former kernels are kept for the tests
//! ([`crate::cc::tensor::reference`]), and these run each route twice — once
//! on a pool whose threads use them, once as it ships — and hold the two to
//! rounding: the same number of iterations, energies within
//! [`ENERGY_AGREEMENT`], amplitudes within [`AMPLITUDE_AGREEMENT`]. A change
//! of equations, of an index order or of a sign anywhere in a kernel is
//! orders of magnitude outside both.
//!
//! The molecules are the smallest that exercise every kernel with more than
//! one term per sum: water and the amidogen radical in 6-31G.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::dense::Matrix;

use super::factorized::{self, Factors};
use super::tensor::reference;
use super::unrestricted::{self, SpinOrbitals};
use super::{CcsdSettings, Reference, ccsd, eom, triples};

/// Largest difference, in Hartree, between an energy on the blocked product
/// and the same energy on the former kernels.
///
/// The differences measured on these molecules (2026-11, aarch64) are
/// 8e-19 to 8e-16 Eh: the rounding of the contractions, carried through an
/// iteration converged far below this bound. It leaves four orders of
/// magnitude for a target that rounds a product another way, and is still
/// far below what a wrong index or sign in a kernel produces.
const ENERGY_AGREEMENT: f64 = 1e-11;

/// Largest difference between a converged amplitude on the blocked product
/// and on the former kernels.
const AMPLITUDE_AGREEMENT: f64 = 1e-10;

/// Workers of the pool the former kernels run on.
const THREADS: usize = 2;

/// A converged determinant and the Hamiltonian it was converged in.
struct Fixture {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    /// α and β coefficients; the same matrix twice for a closed shell.
    coefficients: [Matrix<f64>; 2],
    occupied: [usize; 2],
    energies: Vec<f64>,
}

impl Fixture {
    fn new(ctx: &Ctx, atoms: &[(&str, [f64; 3])], multiplicity: u32) -> Self {
        let mol = Molecule::new(
            atoms
                .iter()
                .map(|(symbol, [x, y, z])| {
                    Atom::new(symbol, Point::bohr(*x, *y, *z)).expect("atom")
                })
                .collect(),
            0,
            multiplicity,
        )
        .expect("molecule");
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        let engine = MdEngine::new();
        let one = |operator| {
            engine
                .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
                .expect("one-electron integrals")
        };
        let kinetic = one(OneElectronOperator::Kinetic);
        let potential = one(OneElectronOperator::NuclearAttraction);
        let eri = engine
            .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
            .expect("two-electron integrals");
        let settings = ScfSettings {
            convergence: 1e-10,
            max_iterations: 200,
            ..ScfSettings::default()
        };
        let (coefficients, occupied, energies) = if multiplicity == 1 {
            let scf = rhf::run(ctx, &mol, &basis, &engine, settings).expect("rhf");
            (
                [scf.coefficients.clone(), scf.coefficients],
                [scf.n_occupied; 2],
                scf.orbital_energies,
            )
        } else {
            let scf = uhf::run(ctx, &mol, &basis, &engine, settings).expect("uhf");
            (
                [scf.alpha.coefficients, scf.beta.coefficients],
                [scf.alpha.n_occupied, scf.beta.n_occupied],
                scf.alpha.orbital_energies,
            )
        };
        Self {
            core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
            overlap: one(OneElectronOperator::Overlap),
            eri,
            coefficients,
            occupied,
            energies,
        }
    }

    fn water(ctx: &Ctx) -> Self {
        Self::new(
            ctx,
            &[
                ("O", [0.0, -0.143_225_816_552, 0.0]),
                ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
                ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
            ],
            1,
        )
    }

    fn amidogen(ctx: &Ctx) -> Self {
        Self::new(
            ctx,
            &[
                ("N", [0.0, 0.0, 0.0]),
                ("H", [1.508, 1.166, 0.0]),
                ("H", [-1.508, 1.166, 0.0]),
            ],
            2,
        )
    }

    fn closed(&self) -> Reference<'_> {
        Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients[0],
            alpha: self.occupied[0],
            beta: self.occupied[1],
        }
    }

    fn open(&self) -> unrestricted::Reference<'_> {
        unrestricted::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            alpha: SpinOrbitals {
                coefficients: &self.coefficients[0],
                occupied: self.occupied[0],
            },
            beta: SpinOrbitals {
                coefficients: &self.coefficients[1],
                occupied: self.occupied[1],
            },
        }
    }
}

/// Convergence well below [`ENERGY_AGREEMENT`], so that what is compared is
/// the arithmetic and not where two iterations happened to stop.
fn tight() -> CcsdSettings {
    CcsdSettings {
        frozen_core: Some(1),
        energy_tolerance: 1e-12,
        residual_tolerance: 1e-10,
        ..CcsdSettings::default()
    }
}

/// Both energies agree to rounding, and are not one code path run twice.
fn agree(what: &str, blocked: f64, former: f64) {
    let difference = blocked - former;
    println!("{what}: blocked {blocked:.17e}, former {former:.17e}, difference {difference:e}");
    assert!(
        difference.abs() <= ENERGY_AGREEMENT,
        "{what}: {blocked:.17e} on the blocked product, {former:.17e} on the former kernels"
    );
    assert!(former.abs() > 1e-6, "{what} is trivially small: {former:e}");
}

fn largest_gap(blocked: &[f64], former: &[f64]) -> f64 {
    assert_eq!(blocked.len(), former.len());
    blocked
        .iter()
        .zip(former)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn closed_shell_ccsd_and_triples_agree_with_the_former_kernels() {
    let ctx = Ctx::new();
    let water = Fixture::water(&ctx);
    let reference = water.closed();
    let both = || {
        let ccsd = ccsd::run(&ctx, &reference, tight()).expect("ccsd");
        let triples = triples::run(&ctx, &reference, &ccsd).expect("(T)");
        (ccsd, triples)
    };
    let (blocked, blocked_t) = both();
    let (former, former_t) = reference::run(THREADS, both);
    assert_eq!(blocked.iterations, former.iterations);
    agree("dense CCSD", blocked.correlation, former.correlation);
    agree("dense (T)", blocked_t.correction, former_t.correction);
    let gap = largest_gap(&blocked.t2, &former.t2).max(largest_gap(&blocked.t1, &former.t1));
    println!("dense amplitudes: largest difference {gap:e}");
    assert!(gap <= AMPLITUDE_AGREEMENT, "{gap:e}");
    // The integrals did not move at all: the transformation kept its order.
    assert_eq!(
        blocked.reference_energy.to_bits(),
        former.reference_energy.to_bits()
    );
    assert_eq!(
        blocked.mp2_correlation.map(f64::to_bits),
        former.mp2_correlation.map(f64::to_bits)
    );
}

#[test]
fn factorised_ccsd_and_triples_agree_with_the_former_kernels() {
    let ctx = Ctx::new();
    let water = Fixture::water(&ctx);
    let nbf = water.coefficients[0].rows();
    let cholesky =
        qemicore_ints::cholesky::decompose(&ctx, &water.eri, nbf, 1e-8).expect("cholesky");
    let reference = factorized::Reference {
        core_hamiltonian: &water.core,
        overlap: &water.overlap,
        factors: Factors::from_cholesky(&cholesky, 1e-8),
        mean_field: factorized::MeanField::Canonical {
            orbital_energies: &water.energies,
        },
        coefficients: &water.coefficients[0],
        alpha: water.occupied[0],
        beta: water.occupied[1],
    };
    let both = || {
        let ccsd = factorized::ccsd::run(&ctx, &reference, tight()).expect("ccsd");
        let triples = factorized::triples::run(&ctx, &reference, &ccsd.ccsd).expect("(T)");
        (ccsd.ccsd, triples.triples)
    };
    let (blocked, blocked_t) = both();
    let (former, former_t) = reference::run(THREADS, both);
    assert_eq!(blocked.iterations, former.iterations);
    agree("factorised CCSD", blocked.correlation, former.correlation);
    agree("factorised (T)", blocked_t.correction, former_t.correction);
    let gap = largest_gap(&blocked.t2, &former.t2).max(largest_gap(&blocked.t1, &former.t1));
    println!("factorised amplitudes: largest difference {gap:e}");
    assert!(gap <= AMPLITUDE_AGREEMENT, "{gap:e}");
}

#[test]
fn unrestricted_ccsd_and_triples_agree_with_the_former_kernels() {
    let ctx = Ctx::new();
    let radical = Fixture::amidogen(&ctx);
    let reference = radical.open();
    let both = || {
        let ccsd = unrestricted::ccsd::run(&ctx, &reference, tight()).expect("uccsd");
        let triples = unrestricted::triples::run(&ctx, &reference, &ccsd).expect("u(T)");
        (ccsd, triples)
    };
    let (blocked, blocked_t) = both();
    let (former, former_t) = reference::run(THREADS, both);
    assert_eq!(blocked.iterations, former.iterations);
    agree("unrestricted CCSD", blocked.correlation, former.correlation);
    agree(
        "unrestricted (T)",
        blocked_t.correction,
        former_t.correction,
    );
    let gap = largest_gap(&blocked.t2_opposite_spin, &former.t2_opposite_spin)
        .max(largest_gap(
            &blocked.t2_same_spin[0],
            &former.t2_same_spin[0],
        ))
        .max(largest_gap(
            &blocked.t2_same_spin[1],
            &former.t2_same_spin[1],
        ))
        .max(largest_gap(&blocked.t1[0], &former.t1[0]))
        .max(largest_gap(&blocked.t1[1], &former.t1[1]));
    println!("unrestricted amplitudes: largest difference {gap:e}");
    assert!(gap <= AMPLITUDE_AGREEMENT, "{gap:e}");
}

/// The excited states read the ground-state amplitudes and multiply by the
/// transformed Hamiltonian through the shared contraction.
#[test]
fn equation_of_motion_energies_agree_with_the_former_kernels() {
    let ctx = Ctx::new();
    let water = Fixture::water(&ctx);
    let reference = water.closed();
    let settings = eom::EomSettings {
        singlets: 2,
        triplets: 1,
        residual_tolerance: 1e-9,
        energy_tolerance: 1e-12,
        ..eom::EomSettings::default()
    };
    let run = || {
        let ground = ccsd::run(&ctx, &reference, tight()).expect("ccsd");
        eom::run(&ctx, &reference, &ground, None, &settings).expect("eom")
    };
    let blocked = run();
    let former = reference::run(THREADS, run);
    assert_eq!(blocked.states.len(), former.states.len());
    for (new, old) in blocked.convergence.iter().zip(&former.convergence) {
        assert_eq!(new.iterations, old.iterations);
    }
    for (index, (new, old)) in blocked.states.iter().zip(&former.states).enumerate() {
        agree(
            &format!("EOM-EE-CCSD state {index}"),
            new.excitation_energy,
            old.excitation_energy,
        );
    }
}
