//! Property operators against the density-based property routines.
//!
//! The claim under test is one identity: for any state of an active space,
//! `constant + Σ_pq (alpha[p,q]·Dα[q,p] + beta[p,q]·Dβ[q,p])` is the property
//! of the *total* AO density — frozen core plus active part. The right-hand
//! side is computed by code that predates the operators and shares nothing
//! with them: `props::dipole`, `props::quadrupole`, `props::mulliken`,
//! `props::lowdin`, `props::spin_populations`. The densities come from the
//! mean-field and configuration-interaction layers:
//!
//! - restricted Hartree–Fock, every orbital active;
//! - an unrestricted Hartree–Fock cation, expressed in the neutral
//!   molecule's orbitals, every orbital active — a state with spin density
//!   and a net charge whose one-particle matrices are full, not diagonal;
//! - configuration-interaction ground states with a frozen core, with and
//!   without a discarded virtual, in a doublet sector.

mod operators_support;

use operators_support::{Water, ao_densities, occupation, reference_values};
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{DEBYE_ANGSTROM_PER_AU_QUADRUPOLE, DEBYE_PER_AU_DIPOLE};
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_props::operators::{
    self, ActiveFrame, MomentUnits, OperatorSet, Origin, Request, Scheme, Sector, Weights,
};
use qemicore_props::{dipole, expectation, quadrupole};
use qemicore_tensor::dense::Matrix;

const TOLERANCE: f64 = 1e-10;

fn everything() -> Request {
    Request {
        quadrupole: true,
        ..Request::default()
    }
}

/// Every operator of `set` on `(Dα, Dβ)` against the reference from the
/// total densities. Returns how many were compared.
fn assert_matches(
    ctx: &Ctx,
    set: &OperatorSet,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    reference: &std::collections::BTreeMap<String, f64>,
) -> usize {
    for operator in &set.operators {
        let value = operator.expectation(ctx, alpha, beta).expect("expectation");
        let expected = reference
            .get(&operator.name)
            .unwrap_or_else(|| panic!("no reference for {}", operator.name));
        assert!(
            (value - expected).abs() < TOLERANCE,
            "{}: operator {value}, density routine {expected}",
            operator.name
        );
    }
    set.operators.len()
}

fn charge_sum(ctx: &Ctx, set: &OperatorSet, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> [f64; 2] {
    let mut sums = [0.0; 2];
    for operator in &set.operators {
        let value = operator.expectation(ctx, alpha, beta).expect("expectation");
        if operator.name.starts_with("mulliken_charge_") {
            sums[0] += value;
        }
        if operator.name.starts_with("lowdin_charge_") {
            sums[1] += value;
        }
    }
    sums
}

#[test]
fn restricted_hartree_fock_with_every_orbital_active() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let active: Vec<usize> = (0..7).collect();
    let sector = Sector { alpha: 5, beta: 5 };
    let orbitals = water.orbitals(&[], &active, sector);
    let set = operators::run(
        &ctx,
        &water.engine,
        &water.neutral,
        &water.basis,
        &orbitals,
        &everything(),
    )
    .expect("operators");
    assert_eq!((set.orbitals, set.core_orbitals), (7, 0));

    let occupied = occupation(7, water.occupied);
    let (pa, pb) = ao_densities(&water, &[], &active, &occupied, &occupied);
    // The module's own map from an active matrix to an AO density agrees.
    let frame = ActiveFrame::with_overlap(&ctx, &water.overlap, &orbitals).expect("frame");
    let mapped = frame.spin_density(&ctx, &occupied).expect("spin density");
    assert!(mapped.axpy(-1.0, &pa).unwrap().max_abs() < 1e-13);
    let reference = reference_values(&ctx, &water, &water.neutral, &pa, &pb);
    // 2 scalars, 3 + 6 moments, 3 atoms × 3 × 2 schemes.
    assert_eq!(
        assert_matches(&ctx, &set, &occupied, &occupied, &reference),
        29
    );

    // No frozen core: nothing but the nuclear term is constant.
    for operator in &set.operators {
        assert!(operator.frozen_core.abs() < 1e-15, "{}", operator.name);
    }
    // A closed shell has no spin density anywhere, and the charges of a
    // neutral molecule sum to zero in both schemes.
    for name in ["spin_z", "mulliken_spin_0", "lowdin_spin_1"] {
        let value = set
            .get(name)
            .unwrap()
            .expectation(&ctx, &occupied, &occupied);
        assert!(value.unwrap().abs() < 1e-12, "{name}");
    }
    let sums = charge_sum(&ctx, &set, &occupied, &occupied);
    assert!(
        sums[0].abs() < TOLERANCE && sums[1].abs() < TOLERANCE,
        "{sums:?}"
    );
}

#[test]
fn an_unrestricted_cation_in_the_neutral_orbitals() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let (pa, pb) = water.cation_uhf(&ctx);
    // The neutral orbitals span the whole basis, so the unrestricted
    // densities are represented exactly — by full, non-diagonal matrices.
    let (da, db) = (water.in_orbitals(&pa), water.in_orbitals(&pb));
    let off_diagonal = (0..7)
        .flat_map(|p| (0..p).map(move |q| (p, q)))
        .fold(0.0f64, |acc, (p, q)| acc.max(da.get(p, q).abs()));
    assert!(off_diagonal > 1e-4, "the test needs off-diagonal weight");

    let active: Vec<usize> = (0..7).collect();
    let sector = Sector { alpha: 5, beta: 4 };
    let orbitals = water.orbitals(&[], &active, sector);
    let set = operators::run(
        &ctx,
        &water.engine,
        &cation,
        &water.basis,
        &orbitals,
        &everything(),
    )
    .expect("operators");
    // The reference is taken from the unrestricted AO densities themselves,
    // not from anything that passed through the orbital basis.
    let reference = reference_values(&ctx, &water, &cation, &pa, &pb);
    assert_eq!(assert_matches(&ctx, &set, &da, &db, &reference), 29);

    // One unpaired electron, somewhere: the spin populations sum to it.
    let spin: f64 = (0..3)
        .map(|atom| reference[&format!("mulliken_spin_{atom}")])
        .sum();
    assert!((spin - 1.0).abs() < 1e-9, "{spin}");
    assert!(
        reference["mulliken_spin_0"].abs() > 0.5,
        "the radical is on oxygen"
    );
    // The charges sum to the molecular charge.
    let sums = charge_sum(&ctx, &set, &da, &db);
    assert!((sums[0] - 1.0).abs() < TOLERANCE && (sums[1] - 1.0).abs() < TOLERANCE);
}

/// A configuration-interaction ground state of the cation in `core` and
/// `active`, checked against the total densities.
fn check_casci(core: &[usize], active: &[usize], sector: Sector) {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let (_, reference_state, density) = water.casci(&ctx, core, active, sector);
    assert!(
        reference_state
            .coefficients
            .iter()
            .filter(|c| c.abs() > 1e-3)
            .count()
            > 1,
        "the test needs a multi-determinant state"
    );
    let orbitals = water.orbitals(core, active, sector);
    let set = operators::run(
        &ctx,
        &water.engine,
        &cation,
        &water.basis,
        &orbitals,
        &everything(),
    )
    .expect("operators");
    let (pa, pb) = ao_densities(&water, core, active, &density.alpha, &density.beta);
    let reference = reference_values(&ctx, &water, &cation, &pa, &pb);
    assert_eq!(
        assert_matches(&ctx, &set, &density.alpha, &density.beta, &reference),
        29
    );

    // The electron-number operator: the active electrons from the blocks,
    // two per frozen orbital from the constant, the molecule's count in all.
    let number = set.get("electrons").unwrap();
    let value = number
        .expectation(&ctx, &density.alpha, &density.beta)
        .unwrap();
    let active_electrons = (sector.alpha + sector.beta) as f64;
    assert!((value - number.constant - active_electrons).abs() < 1e-12);
    assert!((number.constant - 2.0 * core.len() as f64).abs() < 1e-15);
    assert!((value - f64::from(cation.n_electrons().unwrap())).abs() < 1e-12);
    let sz = set.get("spin_z").unwrap();
    let value = sz.expectation(&ctx, &density.alpha, &density.beta).unwrap();
    assert!((value - 0.5 * (sector.alpha as f64 - sector.beta as f64)).abs() < 1e-12);
    assert!(sz.constant.abs() < 1e-15, "a paired core has no spin");

    // The frozen core is a real share of every spin-free constant.
    let charge = set.get("mulliken_charge_0").unwrap();
    assert!(charge.frozen_core < -1.0, "{}", charge.frozen_core);
    assert!((charge.constant - charge.frozen_core - 8.0).abs() < 1e-12);
    let sums = charge_sum(&ctx, &set, &density.alpha, &density.beta);
    assert!((sums[0] - 1.0).abs() < TOLERANCE && (sums[1] - 1.0).abs() < TOLERANCE);
}

#[test]
fn configuration_interaction_with_a_frozen_core() {
    // One frozen orbital and every other orbital active: 300 determinants.
    check_casci(&[0], &[1, 2, 3, 4, 5, 6], Sector { alpha: 4, beta: 3 });
}

#[test]
fn configuration_interaction_in_a_truncated_window() {
    // Two frozen orbitals, four active, the highest virtual discarded: the
    // density has no weight there by construction, and the operators have
    // no matrix elements to it.
    check_casci(&[0, 1], &[2, 3, 4, 5], Sector { alpha: 3, beta: 2 });
}

#[test]
fn the_dipole_of_an_ion_moves_with_its_origin_and_a_neutral_one_does_not() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let (core, active) = ([0usize, 1], [2usize, 3, 4, 5]);
    let shift = [0.7, -1.1, 2.3];

    let moments = |mol: &Molecule, sector: Sector, origin: Origin| {
        let orbitals = water.orbitals(&core, &active, sector);
        let frame =
            ActiveFrame::new(&ctx, &water.engine, mol, &water.basis, &orbitals).expect("frame");
        let (_, _, density) = water.casci(&ctx, &core, &active, sector);
        let operators = operators::dipole(
            &ctx,
            &water.engine,
            mol,
            &water.basis,
            &frame,
            origin,
            MomentUnits::Atomic,
        )
        .expect("dipole");
        let values: Vec<f64> = operators
            .iter()
            .map(|o| o.expectation(&ctx, &density.alpha, &density.beta).unwrap())
            .collect();
        (values, operators[0].origin.expect("a moment has an origin"))
    };

    // The cation, total charge +1: μ(O′) − μ(O) = −Q (O′ − O), the closed-form
    // shift the dipole module documents.
    let cation = operators_support::water(1, 2);
    let sector = Sector { alpha: 3, beta: 2 };
    let (centred, centre) = moments(&cation, sector, Origin::NuclearCharge);
    let moved_to = [
        centre[0] + shift[0],
        centre[1] + shift[1],
        centre[2] + shift[2],
    ];
    let (moved, stated) = moments(&cation, sector, Origin::Point(moved_to));
    assert!(
        stated
            .iter()
            .zip(&moved_to)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "the origin travels with the operator"
    );
    for k in 0..3 {
        assert!(
            (moved[k] - centred[k] + shift[k]).abs() < TOLERANCE,
            "axis {k}: {} against {}",
            moved[k] - centred[k],
            -shift[k]
        );
    }
    // About the coordinate origin it is the raw moment Σ Z R − Tr(P r).
    let (raw, _) = moments(&cation, sector, Origin::Point([0.0; 3]));
    for k in 0..3 {
        assert!((raw[k] - centred[k] - centre[k]).abs() < TOLERANCE);
    }

    // The neutral molecule: no dependence at all.
    let sector = Sector { alpha: 3, beta: 3 };
    let (centred, _) = moments(&water.neutral, sector, Origin::NuclearCharge);
    let (moved, _) = moments(&water.neutral, sector, Origin::Point(shift));
    for k in 0..3 {
        assert!((moved[k] - centred[k]).abs() < TOLERANCE);
    }
}

#[test]
fn debye_units_and_the_scaling_of_an_operator() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let (core, active) = ([0usize, 1], [2usize, 3, 4, 5]);
    let sector = Sector { alpha: 3, beta: 2 };
    let orbitals = water.orbitals(&core, &active, sector);
    let (_, _, density) = water.casci(&ctx, &core, &active, sector);
    let set = operators::run(
        &ctx,
        &water.engine,
        &cation,
        &water.basis,
        &orbitals,
        &Request {
            quadrupole: true,
            units: MomentUnits::Debye,
            ..Request::default()
        },
    )
    .expect("operators");
    let (pa, pb) = ao_densities(&water, &core, &active, &density.alpha, &density.beta);
    let total = pa.axpy(1.0, &pb).unwrap();
    let value = |name: &str| {
        set.get(name)
            .unwrap()
            .expectation(&ctx, &density.alpha, &density.beta)
            .unwrap()
    };

    let debye = dipole(&ctx, &water.engine, &cation, &water.basis, &total)
        .unwrap()
        .debye();
    for (k, axis) in operators_support::AXES.iter().enumerate() {
        assert!((value(&format!("dipole_{axis}")) - debye[k]).abs() < TOLERANCE);
        assert_eq!(set.get(&format!("dipole_{axis}")).unwrap().units, "debye");
    }
    let buckingham = quadrupole(&ctx, &water.engine, &cation, &water.basis, &total)
        .unwrap()
        .debye_angstrom();
    assert!((value("quadrupole_xy") - buckingham[0][1]).abs() < TOLERANCE);
    assert!((value("quadrupole_zz") - buckingham[2][2]).abs() < TOLERANCE);
    assert_eq!(set.get("quadrupole_zz").unwrap().units, "debye*angstrom");
    // Traceless, as an operator identity on this state.
    let trace = value("quadrupole_xx") + value("quadrupole_yy") + value("quadrupole_zz");
    assert!(trace.abs() < 1e-9, "{trace}");

    // `scaled` is the same change of units applied afterwards.
    let atomic = operators::run(
        &ctx,
        &water.engine,
        &cation,
        &water.basis,
        &orbitals,
        &everything(),
    )
    .unwrap();
    let scaled = atomic
        .get("dipole_z")
        .unwrap()
        .scaled(DEBYE_PER_AU_DIPOLE, "debye")
        .unwrap();
    let direct = scaled
        .expectation(&ctx, &density.alpha, &density.beta)
        .unwrap();
    assert!((direct - debye[2]).abs() < TOLERANCE);
    let scaled = atomic
        .get("quadrupole_yz")
        .unwrap()
        .scaled(DEBYE_ANGSTROM_PER_AU_QUADRUPOLE, "debye*angstrom")
        .unwrap();
    let direct = scaled
        .expectation(&ctx, &density.alpha, &density.beta)
        .unwrap();
    assert!((direct - buckingham[1][2]).abs() < TOLERANCE);
    assert!(atomic.get("dipole_z").unwrap().scaled(0.0, "x").is_err());
    assert!(
        atomic
            .get("dipole_z")
            .unwrap()
            .scaled(f64::NAN, "x")
            .is_err()
    );
}

#[test]
fn any_one_electron_matrix_is_exported_through_the_generic_entry() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let (core, active) = ([0usize, 1], [2usize, 3, 4, 5]);
    let sector = Sector { alpha: 3, beta: 2 };
    let orbitals = water.orbitals(&core, &active, sector);
    let frame = ActiveFrame::with_overlap(&ctx, &water.overlap, &orbitals).expect("frame");
    let (_, _, density) = water.casci(&ctx, &core, &active, sector);
    let (pa, pb) = ao_densities(&water, &core, &active, &density.alpha, &density.beta);

    // The kinetic energy and the nuclear attraction: matrices no builder of
    // the module knows, with spin-free, spin-density and weighted traces.
    for operator in [
        OneElectronOperator::Kinetic,
        OneElectronOperator::NuclearAttraction,
    ] {
        let ao = water
            .engine
            .one_electron(
                &ctx,
                &water.neutral,
                &water.basis,
                operator,
                Derivative::Value,
            )
            .unwrap();
        let trace_alpha = expectation::density_matrix(&ctx, &pa, &ao).unwrap();
        let trace_beta = expectation::density_matrix(&ctx, &pb, &ao).unwrap();
        for weights in [
            Weights::electrons(),
            Weights::spin(),
            Weights::charge(3.25),
            Weights {
                alpha: 0.3,
                beta: -1.7,
                constant: -0.4,
            },
        ] {
            let exported = frame
                .one_electron(&ctx, "generic", "hartree", &ao, weights)
                .unwrap();
            let value = exported
                .expectation(&ctx, &density.alpha, &density.beta)
                .unwrap();
            let expected =
                weights.constant + weights.alpha * trace_alpha + weights.beta * trace_beta;
            assert!(
                (value - expected).abs() < TOLERANCE,
                "{value} against {expected}"
            );
            assert!(exported.alpha.is_symmetric(0.0) && exported.beta.is_symmetric(0.0));
        }
    }
}

#[test]
fn the_separate_builders_agree_with_run_and_keep_its_order() {
    let ctx = Ctx::new();
    let water = Water::new(&ctx);
    let cation = operators_support::water(1, 2);
    let (core, active) = ([0usize, 1], [2usize, 3, 4, 5]);
    let orbitals = water.orbitals(&core, &active, Sector { alpha: 3, beta: 2 });
    let set = operators::run(
        &ctx,
        &water.engine,
        &cation,
        &water.basis,
        &orbitals,
        &everything(),
    )
    .unwrap();
    let names: Vec<&str> = set.operators.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(
        &names[..11],
        &[
            "electrons",
            "spin_z",
            "dipole_x",
            "dipole_y",
            "dipole_z",
            "quadrupole_xx",
            "quadrupole_yy",
            "quadrupole_zz",
            "quadrupole_xy",
            "quadrupole_xz",
            "quadrupole_yz",
        ]
    );
    assert_eq!(
        &names[11..14],
        &[
            "mulliken_population_0",
            "mulliken_charge_0",
            "mulliken_spin_0"
        ]
    );
    assert_eq!(names[20], "lowdin_population_0");

    let frame = ActiveFrame::new(&ctx, &water.engine, &cation, &water.basis, &orbitals).unwrap();
    assert_eq!(frame.orbital_hash(), set.orbital_hash);
    let lowdin = operators::atomic(&ctx, &cation, &water.basis, &frame, Scheme::Lowdin).unwrap();
    assert_eq!(lowdin[4], *set.get("lowdin_charge_1").unwrap());
    // A spin population is the population with the β block negated and no
    // constant: `alpha = +O`, `beta = −O`.
    let (population, spin) = (&lowdin[0], &lowdin[2]);
    for p in 0..4 {
        for q in 0..4 {
            let (a, b) = (spin.alpha.get(p, q), population.alpha.get(p, q));
            assert_eq!(a.to_bits(), b.to_bits());
            let (a, b) = (spin.beta.get(p, q), -population.beta.get(p, q));
            assert!((a - b).abs() < f64::MIN_POSITIVE);
        }
    }
    assert!(spin.constant.abs() < f64::MIN_POSITIVE);
    // A spin-free operator has equal blocks.
    assert_eq!(population.alpha, population.beta);
}
