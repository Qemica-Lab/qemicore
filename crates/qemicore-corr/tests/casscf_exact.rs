//! CASSCF against results that are exact by construction.
//!
//! No external number appears here: no published CASSCF energy is asserted,
//! because none is known to this author with its geometry and basis to the
//! digits a test needs. Every reference is one of
//!
//! - **Full CI.** With every orbital active there is nothing to rotate, so
//!   CASSCF is the full-CI energy of `casci` from any starting orbitals.
//! - **The derivative it claims to zero.** The orbital gradient is compared
//!   with a central difference of the CASCI energy — computed through
//!   `active::hamiltonian` and `casci::run`, neither of which this method's
//!   gradient code touches — under the plane rotation of each orbital pair.
//! - **The variational principle.** `E_FCI ≤ E_CASSCF ≤ E_CASCI ≤ E_HF`, and
//!   a larger active space is never higher.
//! - **Invariance.** The energy depends on the core, active and virtual
//!   subspaces, not on the orbitals that span them.
//! - **Separability.** Two distant CAS(2,2) molecules as one CAS(4,4) have
//!   twice the energy, and a stretched bond reaches two atoms.

mod cc_support;

use cc_support::{Molecular, molecular, molecule, rotated};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::ao2mo;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, CasscfResult, Settings};
use qemicore_corr::sci;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

/// Convergence well below the 1e-8 Eh the comparisons are made at.
fn tight() -> Settings {
    Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        ..Settings::default()
    }
}

fn reference_with<'a>(mol: &'a Molecular, coefficients: &'a Matrix<f64>) -> casscf::Reference<'a> {
    casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    }
}

fn closed(electrons: usize) -> Sector {
    Sector {
        alpha: electrons / 2,
        beta: electrons / 2,
    }
}

/// Total CASCI energy in the given orbitals, through the existing modules.
fn casci_total(
    ctx: &Ctx,
    mol: &Molecular,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
    sector: Sector,
) -> f64 {
    let h = active::hamiltonian(ctx, &mol.core, &mol.eri, coefficients, space).expect("active");
    casci::run(ctx, &h, sector).expect("casci").energy + mol.nuclear
}

fn casscf_window(
    ctx: &Ctx,
    mol: &Molecular,
    electrons: usize,
    orbitals: usize,
    settings: Settings,
) -> (ActiveSpace, CasscfResult) {
    let space = active::window(mol.occupied, mol.nmo(), electrons, orbitals).expect("window");
    let result = casscf::run(
        ctx,
        &reference_with(mol, &mol.coefficients),
        &space,
        closed(electrons),
        settings,
    )
    .expect("casscf");
    (space, result)
}

fn h2(separation: f64, z: f64) -> [(&'static str, [f64; 3]); 2] {
    [("H", [0.0, 0.0, z]), ("H", [separation, 0.0, z])]
}

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn water(ctx: &Ctx) -> Molecular {
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    molecular(ctx, &molecule(&atoms, 0), "6-31G")
}

#[test]
fn with_every_orbital_active_it_is_full_ci_in_one_iteration_from_any_orbitals() {
    let ctx = Ctx::new();
    let chain = [
        ("H", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.0, 1.8]),
        ("H", [0.0, 0.0, 3.6]),
        ("H", [0.0, 0.0, 5.4]),
    ];
    for mol in [molecular(&ctx, &molecule(&chain, 0), "STO-3G"), lih(&ctx)] {
        let n = mol.nmo();
        let electrons = 2 * mol.occupied;
        let exact = mol.full_ci_electronic(&ctx, 0) + mol.nuclear;
        let space = ActiveSpace {
            core: Vec::new(),
            active: (0..n).collect(),
            electrons,
        };
        // The self-consistent orbitals, and a set that is nobody's solution.
        let scrambled = rotated(
            &rotated(&mol.coefficients, 0, n - 1, -0.7),
            mol.occupied - 1,
            mol.occupied,
            0.4,
        );
        for start in [&mol.coefficients, &scrambled] {
            let result = casscf::run(
                &ctx,
                &reference_with(&mol, start),
                &space,
                closed(electrons),
                Settings::default(),
            )
            .expect("casscf");
            assert!(
                (result.energy_total - exact).abs() < 1e-10,
                "{} against {exact}",
                result.energy_total
            );
            assert_eq!(result.iterations, 1);
            assert_eq!(result.rotations, 0);
            assert_eq!(result.gradient_norm.to_bits(), 0.0_f64.to_bits());
            assert_eq!(result.lowest_curvature, None);
            assert!(exact < mol.scf_total - 1e-3);
        }
    }
}

/// The central difference of the CASCI energy under the plane rotation of
/// columns `p` and `a`.
fn numerical_derivative(
    ctx: &Ctx,
    mol: &Molecular,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
    sector: Sector,
    (a, p): (usize, usize),
    delta: f64,
) -> f64 {
    let at = |angle: f64| casci_total(ctx, mol, &rotated(coefficients, p, a, angle), space, sector);
    (at(delta) - at(-delta)) / (2.0 * delta)
}

#[test]
fn the_gradient_is_the_derivative_of_the_casci_energy_under_rotation() {
    let ctx = Ctx::new();
    let mol = lih(&ctx);
    // Orbitals that solve nothing, so no block of the gradient is small by
    // accident: mixed core–active, active–virtual, core–virtual and within.
    let mut start = mol.coefficients.clone();
    for (p, q, angle) in [
        (0, 1, 0.2),
        (1, 3, 0.3),
        (2, 4, -0.25),
        (0, 5, 0.1),
        (3, 4, 0.6),
    ] {
        start = rotated(&start, p, q, angle);
    }
    let space = ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 2,
    };
    let reference = reference_with(&mol, &start);
    let gradient =
        casscf::orbital_gradient(&ctx, &reference, &space, closed(2), 0).expect("gradient");
    // Core against two active and three virtual; two active against three.
    assert_eq!(gradient.rotations.len(), 5 + 6);
    assert!((gradient.energy - casci_total(&ctx, &mol, &start, &space, closed(2))).abs() < 1e-10);
    let mut largest = 0.0_f64;
    for (&pair, &value) in gradient.rotations.iter().zip(&gradient.values) {
        let numeric = numerical_derivative(&ctx, &mol, &start, &space, closed(2), pair, 1e-4);
        assert!(
            (numeric - value).abs() < 1e-7,
            "{pair:?}: {value} against {numeric}"
        );
        largest = largest.max(value.abs());
    }
    assert!(largest > 1e-2, "the test point must not be stationary");

    // A frozen core removes its rotations and changes nothing else.
    let frozen =
        casscf::orbital_gradient(&ctx, &reference, &space, closed(2), 1).expect("gradient");
    assert_eq!(frozen.rotations.len(), 6);
    assert!(frozen.rotations.iter().all(|&(a, p)| a != 0 && p != 0));
    for (pair, value) in frozen.rotations.iter().zip(&frozen.values) {
        let index = gradient
            .rotations
            .iter()
            .position(|other| other == pair)
            .expect("the rotation exists unfrozen");
        assert_eq!(value.to_bits(), gradient.values[index].to_bits());
    }
}

#[test]
fn the_gradient_holds_for_open_shell_sectors() {
    let ctx = Ctx::new();
    let mol = lih(&ctx);
    let start = rotated(&rotated(&mol.coefficients, 0, 2, 0.15), 1, 4, -0.3);
    // A high-spin pair, and the three-electron cation in the same integrals.
    for (electrons, sector, active) in [
        (4, Sector { alpha: 2, beta: 0 }, vec![1, 2, 3]),
        (3, Sector { alpha: 1, beta: 0 }, vec![1, 2]),
    ] {
        let space = ActiveSpace {
            core: vec![0],
            active,
            electrons: sector.alpha + sector.beta,
        };
        let reference = casscf::Reference {
            electrons,
            ..reference_with(&mol, &start)
        };
        let gradient =
            casscf::orbital_gradient(&ctx, &reference, &space, sector, 0).expect("gradient");
        for (&pair, &value) in gradient.rotations.iter().zip(&gradient.values) {
            let numeric = numerical_derivative(&ctx, &mol, &start, &space, sector, pair, 1e-4);
            assert!(
                (numeric - value).abs() < 1e-7,
                "{sector:?} {pair:?}: {value} against {numeric}"
            );
        }
        let result = casscf::run(&ctx, &reference, &space, sector, tight()).expect("casscf");
        assert!(result.energy_total < gradient.energy - 1e-4);
        assert!(result.gradient_norm < 1e-8);
        // The highest projection of two or one unpaired electrons: S(S+1).
        let spin = 0.5 * sector.alpha as f64;
        assert!((result.spin_squared - spin * (spin + 1.0)).abs() < 1e-10);
    }
}

#[test]
fn hydrogen_in_a_larger_basis_is_below_casci_and_stationary_by_finite_differences() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&h2(1.4, 0.0), 0), "cc-pVDZ");
    let (space, result) = casscf_window(&ctx, &mol, 2, 2, tight());
    let fixed = casci_total(&ctx, &mol, &mol.coefficients, &space, closed(2));
    assert!(fixed < mol.scf_total - 1e-3);
    assert!(
        result.energy_total < fixed - 1e-2,
        "{}",
        result.energy_total
    );
    assert_eq!(result.rotations, 2 * 8);
    assert!(result.lowest_curvature.expect("rotations exist") > 0.0);

    // The returned orbitals reproduce the energy through the existing
    // modules, and no rotation of them changes it to first order.
    let again = casci_total(&ctx, &mol, &result.coefficients, &space, closed(2));
    assert!((again - result.energy_total).abs() < 1e-10);
    for active in 0..2 {
        for virtual_orbital in 2..mol.nmo() {
            let slope = numerical_derivative(
                &ctx,
                &mol,
                &result.coefficients,
                &space,
                closed(2),
                (virtual_orbital, active),
                1e-3,
            );
            assert!(slope.abs() < 1e-6, "({virtual_orbital}, {active}): {slope}");
        }
    }
    // The history is a descent.
    for pair in result.history.windows(2) {
        assert!(pair[1].energy <= pair[0].energy + 1e-11);
    }
}

#[test]
fn the_energy_does_not_depend_on_rotations_inside_a_subspace() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let (space, plain) = casscf_window(&ctx, &mol, 4, 4, tight());
    assert_eq!(space.core, vec![0, 1, 2]);
    assert_eq!(space.active, vec![3, 4, 5, 6]);
    for (p, q, angle) in [(0, 2, 0.5), (3, 6, 0.3), (8, 11, -0.6)] {
        let start = rotated(&mol.coefficients, p, q, angle);
        let result = casscf::run(
            &ctx,
            &reference_with(&mol, &start),
            &space,
            closed(4),
            tight(),
        )
        .expect("casscf");
        assert!(
            (result.energy_total - plain.energy_total).abs() < 1e-9,
            "rotation ({p}, {q}): {} against {}",
            result.energy_total,
            plain.energy_total
        );
    }
}

#[test]
fn energies_are_ordered_as_the_variational_principle_requires() {
    let ctx = Ctx::new();

    // LiH, all electrons: full CI is CAS(4,6).
    let mol = lih(&ctx);
    let exact = mol.full_ci_electronic(&ctx, 0) + mol.nuclear;
    let (space, small) = casscf_window(&ctx, &mol, 2, 2, tight());
    let (_, large) = casscf_window(&ctx, &mol, 2, 5, tight());
    let fixed = casci_total(&ctx, &mol, &mol.coefficients, &space, closed(2));
    assert!(exact < large.energy_total - 1e-6);
    assert!(large.energy_total < small.energy_total - 1e-6);
    assert!(small.energy_total < fixed - 1e-6);
    assert!(fixed < mol.scf_total - 1e-6);

    // BeH2 with the 1s core frozen in both: full CI over the other six
    // orbitals bounds a CASSCF whose core is the same frozen orbital.
    let beh2 = [
        ("Be", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.0, 2.5]),
        ("H", [0.0, 0.0, -2.5]),
    ];
    let mol = molecular(&ctx, &molecule(&beh2, 0), "STO-3G");
    let exact = mol.full_ci_electronic(&ctx, 1) + mol.nuclear;
    let frozen = Settings {
        frozen_core: 1,
        ..tight()
    };
    let (space, result) = casscf_window(&ctx, &mol, 4, 4, frozen);
    assert_eq!(space.core, vec![0]);
    let fixed = casci_total(&ctx, &mol, &mol.coefficients, &space, closed(4));
    assert!(exact < result.energy_total - 1e-6);
    assert!(result.energy_total < fixed - 1e-6);
    assert!(fixed < mol.scf_total - 1e-6);
    // The frozen column is the supplied one, bit for bit.
    for mu in 0..mol.coefficients.rows() {
        assert_eq!(
            result.coefficients.get(mu, 0).to_bits(),
            mol.coefficients.get(mu, 0).to_bits()
        );
    }
}

/// Natural orbitals and the two-particle density of a CAS(4,4) result
/// against the identities they must satisfy.
fn check_densities(mol: &Molecular, result: &CasscfResult, name: &str) {
    // Natural orbitals: orthonormal, occupations between 0 and 2 that
    // hold the active electrons, and correlated — not 2, 2, 0, 0.
    let metric = result
        .natural_orbitals
        .transpose()
        .matmul(&mol.overlap)
        .and_then(|m| m.matmul(&result.natural_orbitals))
        .expect("metric");
    let mut sum = 0.0;
    for (k, &occupation) in result.natural_occupations.iter().enumerate() {
        sum += occupation;
        assert!((-1e-12..=2.0 + 1e-12).contains(&occupation));
        for l in 0..4 {
            let target = if k == l { 1.0 } else { 0.0 };
            assert!((metric.get(k, l) - target).abs() < 1e-10);
        }
    }
    assert!((sum - 4.0).abs() < 1e-10);
    assert!(result.natural_occupations.windows(2).all(|w| w[0] >= w[1]));
    assert!(result.natural_occupations[3] > 1e-3, "{name}");

    // The two-particle density carries the energy and the one-particle
    // trace.
    let h = &result.active_hamiltonian;
    let density = result
        .density
        .alpha
        .axpy(1.0, &result.density.beta)
        .expect("density");
    let mut energy = h.core_energy;
    for p in 0..4 {
        for q in 0..4 {
            energy += h.one_body.get(p, q) * density.get(p, q);
            let mut trace = 0.0;
            for r in 0..4 {
                trace += result.two_particle_density[((p * 4 + q) * 4 + r) * 4 + r];
                for s in 0..4 {
                    let index = ((p * 4 + q) * 4 + r) * 4 + s;
                    energy += 0.5 * h.two_body[index] * result.two_particle_density[index];
                }
            }
            assert!((trace - 3.0 * density.get(p, q)).abs() < 1e-10);
        }
    }
    assert!((energy - result.energy_electronic).abs() < 1e-9, "{name}");
}

#[test]
fn water_and_stretched_nitrogen_are_ordered_and_the_result_is_consistent() {
    let ctx = Ctx::new();
    let nitrogen = [("N", [0.0; 3]), ("N", [0.0, 0.0, 3.2])];
    for (name, mol) in [
        ("water", water(&ctx)),
        (
            "nitrogen",
            molecular(&ctx, &molecule(&nitrogen, 0), "STO-3G"),
        ),
    ] {
        let (space, result) = casscf_window(&ctx, &mol, 4, 4, tight());
        let fixed = casci_total(&ctx, &mol, &mol.coefficients, &space, closed(4));
        assert!(result.energy_total < fixed - 1e-5, "{name}");
        assert!(fixed < mol.scf_total - 1e-4, "{name}");

        // Components add up, and the returned orbitals and Hamiltonians are
        // the ones the energy belongs to.
        let electronic = result.energy_core + result.energy_active;
        assert!((electronic - result.energy_electronic).abs() < 1e-12);
        assert!((result.energy_electronic + mol.nuclear - result.energy_total).abs() < 1e-12);
        let again = casci_total(&ctx, &mol, &result.coefficients, &space, closed(4));
        assert!((again - result.energy_total).abs() < 1e-9, "{name}");
        let solved = casci::run(&ctx, &result.active_hamiltonian, closed(4)).expect("casci");
        assert!((solved.energy - result.energy_electronic).abs() < 1e-10);
        let full = ao2mo::full(&ctx, &mol.eri, &result.coefficients).expect("transform");
        for (ours, theirs) in result.orbital_hamiltonian.two_body.iter().zip(&full) {
            assert!((ours - theirs).abs() < 1e-10);
        }
        let one = ao2mo::one_electron(&mol.core, &result.coefficients).expect("transform");
        for (ours, theirs) in result
            .orbital_hamiltonian
            .one_body
            .as_slice()
            .iter()
            .zip(one.as_slice())
        {
            assert!((ours - theirs).abs() < 1e-10);
        }
        assert_eq!(
            result.orbital_hamiltonian.core_energy.to_bits(),
            0.0_f64.to_bits()
        );

        // Selected CI with no threshold, started from one determinant in
        // the same active Hamiltonian, is the same state by another solver.
        let selected = sci::run(
            &ctx,
            &result.active_hamiltonian,
            closed(4),
            &[],
            &sci::Settings {
                epsilon_variational: 0.0,
                ..sci::Settings::default()
            },
        )
        .expect("sci");
        assert!((selected.energy_variational - result.energy_electronic).abs() < 1e-9);
        // Both are singlets, by the same expectation value on two vectors.
        assert!(result.spin_squared.abs() < 1e-9 && selected.spin_squared.abs() < 1e-9);
        for (ours, theirs) in result
            .natural_occupations
            .iter()
            .zip(&selected.natural_occupations)
        {
            assert!((ours - theirs).abs() < 1e-6, "{name}");
        }

        check_densities(&mol, &result, name);

        // Leading determinants: sorted by weight, the first one dominant.
        let leading = &result.leading_determinants;
        assert!(
            leading
                .windows(2)
                .all(|w| w[0].coefficient.abs() >= w[1].coefficient.abs())
        );
        assert_eq!(leading[0].determinant.count_ones(), 4);
        assert!(leading[0].coefficient.abs() > 0.5);
        assert!(result.orthonormality_error < 1e-10);
        assert!(result.budget.total().0.is_nan(), "the budget is partial");
    }
}

#[test]
fn two_distant_hydrogen_molecules_have_twice_the_energy_of_one() {
    let ctx = Ctx::new();
    let one = molecular(&ctx, &molecule(&h2(1.4, 0.0), 0), "6-31G");
    let (_, monomer) = casscf_window(&ctx, &one, 2, 2, tight());
    let atoms: Vec<_> = h2(1.4, 0.0).into_iter().chain(h2(1.4, 100.0)).collect();
    let two = molecular(&ctx, &molecule(&atoms, 0), "6-31G");
    let (_, dimer) = casscf_window(&ctx, &two, 4, 4, tight());
    assert!(
        (dimer.energy_total - 2.0 * monomer.energy_total).abs() < 1e-8,
        "{} against twice {}",
        dimer.energy_total,
        monomer.energy_total
    );
    assert!(monomer.energy_total < one.scf_total - 1e-2);
}

/// The energy of one hydrogen atom in a basis: the lowest eigenvalue of its
/// one-electron Hamiltonian, from integrals and a symmetric eigensolve only.
fn hydrogen_atom(ctx: &Ctx, basis: &str) -> f64 {
    let atom = Molecule::new(
        vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
        0,
        2,
    )
    .expect("atom");
    let basis = BasisSet::build(basis, &atom).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &atom, &basis, operator, Derivative::Value)
            .expect("integrals")
    };
    let h = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let x = linalg::sqrt_inv_sym(ctx, &one(OneElectronOperator::Overlap), 1e-10).expect("metric");
    let orthogonal = x
        .transpose()
        .matmul(&h)
        .and_then(|m| m.matmul(&x))
        .expect("h");
    linalg::eigh(ctx, &orthogonal).expect("eigh").0[0]
}

#[test]
fn a_stretched_bond_reaches_two_atoms_where_hartree_fock_does_not() {
    let ctx = Ctx::new();
    let atom = hydrogen_atom(&ctx, "6-31G");
    assert!((-0.5..-0.49).contains(&atom), "{atom}");
    let mut previous = f64::NEG_INFINITY;
    for separation in [1.4, 3.0, 6.0, 30.0] {
        let mol = molecular(&ctx, &molecule(&h2(separation, 0.0), 0), "6-31G");
        let (_, result) = casscf_window(&ctx, &mol, 2, 2, tight());
        assert!(result.energy_total <= mol.scf_total);
        // Past the minimum the curve rises monotonically to its limit.
        assert!(result.energy_total > previous);
        assert!(result.energy_total < 2.0 * atom + 1e-9);
        previous = result.energy_total;
        if separation > 20.0 {
            assert!(
                (result.energy_total - 2.0 * atom).abs() < 1e-7,
                "{} against two atoms at {}",
                result.energy_total,
                2.0 * atom
            );
            assert!(mol.scf_total > 2.0 * atom + 0.2, "{}", mol.scf_total);
            // One electron on each atom: both natural orbitals half filled.
            assert!((result.natural_occupations[0] - 1.0).abs() < 1e-4);
        }
    }
}
