//! Second-order SCF and level shifting.
//!
//! Two claims are under test and they are different in kind.
//!
//! *Second-order SCF converges what DIIS cannot.* CN and NO are the evidence:
//! both used to exhaust sixty iterations with the residual pinned near `1e-2`,
//! oscillating rather than descending. That is measured here as a fact about the
//! method, not asserted.
//!
//! *Neither feature changes the answer.* A rescue that quietly moved converged
//! energies would be worse than no rescue, so the same systems are run with and
//! without each feature and required to agree — and on a system DIIS already
//! handles, required to agree *bitwise*, which is the strongest form of "this
//! did not touch anything".

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{rohf, uhf};

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, [x, y, z])| {
                Atom::new(symbol, Point::angstrom(*x, *y, *z)).expect("atom")
            })
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// CN radical at its experimental bond length: the reference hard case.
fn cyanide_radical() -> Molecule {
    molecule(&[("C", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, 1.172])], 0, 2)
}

/// NO radical, the other one.
fn nitric_oxide() -> Molecule {
    molecule(&[("N", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.154])], 0, 2)
}

fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.757, 0.587]),
            ("H", [0.0, -0.757, 0.587]),
        ],
        0,
        1,
    )
}

fn run_uhf(mol: &Molecule, settings: ScfSettings) -> qemicore_common::Result<uhf::UhfResult> {
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    uhf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings)
}

fn run_rhf(mol: &Molecule, settings: ScfSettings) -> qemicore_common::Result<rhf::RhfResult> {
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    rhf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings)
}

fn diis_only() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.second_order.mode = SecondOrderMode::Off;
    settings
}

/// The headline: two radicals that DIIS alone cannot converge.
///
/// The `Off` run is part of the test rather than a comment. Without it this
/// would only show that the SCF converges, not that second-order SCF is why.
#[test]
fn second_order_converges_the_radicals_diis_cannot() {
    for (name, mol) in [("CN", cyanide_radical()), ("NO", nitric_oxide())] {
        let without = run_uhf(&mol, diis_only());
        assert!(
            without.is_err(),
            "{name}: DIIS alone converged, so this system no longer demonstrates \
             what the test claims — pick a harder one"
        );

        let with = run_uhf(&mol, ScfSettings::default())
            .unwrap_or_else(|e| panic!("{name}: second-order SCF failed: {e}"));
        assert!(
            with.residual < ScfSettings::default().convergence,
            "{name}: reported convergence at residual {:e}",
            with.residual
        );
        assert!(
            with.energy_total.is_finite(),
            "{name}: converged to a non-finite energy"
        );
    }
}

/// UHF must sit at or below ROHF: same wavefunction space, fewer constraints.
///
/// A reference-free check, and the one that would catch a Newton step that
/// converged smoothly to the wrong stationary point — the specific failure a
/// second-order method is prone to.
#[test]
fn the_converged_radicals_respect_the_variational_bound() {
    let mut compared = 0;
    for (name, mol) in [("CN", cyanide_radical()), ("NO", nitric_oxide())] {
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let unrestricted = run_uhf(&mol, ScfSettings::default()).expect("uhf");
        let restricted = rohf::run(
            &Ctx::new(),
            &mol,
            &basis,
            &MdEngine::new(),
            ScfSettings::default(),
        );

        // ROHF has no second-order path, so on CN it still fails — measured, not
        // assumed. NO is the one that supplies the comparison.
        if let Ok(restricted) = restricted {
            compared += 1;
            assert!(
                unrestricted.energy_total <= restricted.energy_total + 1e-9,
                "{name}: UHF {:.8} is above ROHF {:.8}",
                unrestricted.energy_total,
                restricted.energy_total
            );
        }
    }
    assert!(
        compared > 0,
        "no ROHF reference converged, so this test compared nothing"
    );
}

/// Forcing the second-order path from the start must land on the same answer as
/// DIIS. Two different routes, one stationary point.
#[test]
fn the_two_paths_agree_where_both_converge() {
    let mut always = ScfSettings::default();
    always.second_order.mode = SecondOrderMode::Always;

    let by_diis = run_rhf(&water(), diis_only()).expect("diis");
    let by_newton = run_rhf(&water(), always).expect("newton");

    let difference = (by_diis.energy_total - by_newton.energy_total).abs();
    assert!(
        difference < 1e-9,
        "DIIS gives {:.10}, Newton gives {:.10}, differing by {difference:e}",
        by_diis.energy_total,
        by_newton.energy_total
    );
}

/// The never-worse guarantee, stated as strongly as it can be: on a system DIIS
/// handles, enabling second-order SCF changes not one bit.
///
/// It can only engage after a stall, and there is no stall, so the arithmetic is
/// the arithmetic that ran before this module existed. Anything less than bitwise
/// equality here would mean the default had silently perturbed every result in
/// the suite.
#[test]
fn enabling_second_order_is_inert_when_diis_succeeds() {
    let with = run_rhf(&water(), ScfSettings::default()).expect("default");
    let without = run_rhf(&water(), diis_only()).expect("diis only");

    assert_eq!(
        with.energy_total.to_bits(),
        without.energy_total.to_bits(),
        "the default changed a result DIIS already converged: {:.17} vs {:.17}",
        with.energy_total,
        without.energy_total
    );
    assert_eq!(
        with.iterations, without.iterations,
        "iteration count changed"
    );
}

/// A level shift must change the path and not the destination.
#[test]
fn a_level_shift_reaches_the_same_energy() {
    let unshifted = run_rhf(&water(), diis_only()).expect("unshifted");

    for shift in [0.2, 0.5, 1.0] {
        let mut settings = diis_only();
        settings.level_shift = shift;
        settings.max_iterations = 200;
        let shifted = run_rhf(&water(), settings).unwrap_or_else(|e| panic!("shift {shift}: {e}"));

        let difference = (shifted.energy_total - unshifted.energy_total).abs();
        assert!(
            difference < 1e-9,
            "shift {shift} moved the energy by {difference:e}"
        );
    }
}

/// Occupied orbital energies must survive a level shift untouched.
///
/// The energy agreeing is necessary but not sufficient — it would still agree if
/// the shift had leaked into the occupied block and the driver had reported the
/// shifted eigenvalues. This checks the quantity that would actually be wrong.
#[test]
fn a_level_shift_leaves_occupied_orbital_energies_alone() {
    let unshifted = run_rhf(&water(), diis_only()).expect("unshifted");

    let mut settings = diis_only();
    settings.level_shift = 0.5;
    settings.max_iterations = 200;
    let shifted = run_rhf(&water(), settings).expect("shifted");

    for i in 0..unshifted.n_occupied {
        let difference = (shifted.orbital_energies[i] - unshifted.orbital_energies[i]).abs();
        assert!(
            difference < 1e-8,
            "occupied orbital {i} moved by {difference:e}: {} vs {}",
            unshifted.orbital_energies[i],
            shifted.orbital_energies[i]
        );
    }
}

/// A level shift must not rescue by breaking aufbau: the shift is added to the
/// virtual space defined by the *current* density, so a converged run must still
/// have its occupied orbitals below its virtual ones.
#[test]
fn a_level_shift_preserves_the_orbital_ordering() {
    let mut settings = diis_only();
    settings.level_shift = 0.5;
    settings.max_iterations = 200;
    let shifted = run_rhf(&water(), settings).expect("shifted");

    let homo = shifted.homo().expect("homo");
    let lumo = shifted.lumo().expect("lumo");
    assert!(homo < lumo, "HOMO {homo} is not below LUMO {lumo}");
}

/// What a level shift actually costs on a system that never needed it.
///
/// Stretched N2 converges in 6 iterations unshifted and reaches the identical
/// energy shifted — taking 22, 52 and 108 iterations at shifts of 0.5, 2 and 5.
/// That monotone slowdown is the mechanism working as designed (every step is
/// damped, including the ones that were fine), and it is the reason the shift is
/// off by default rather than a free safety net.
#[test]
fn a_level_shift_costs_iterations_it_does_not_earn_back() {
    let stretched = molecule(&[("N", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, 2.2])], 0, 1);

    // Shifts up to 1.5 converge under DIIS alone with the iteration count
    // rising monotonically (6, 12, 17, 22, 26, 30, 34 on this system). From
    // about 1.75 the shifted DIIS iteration used to fall into a limit cycle
    // near a residual of 3e-7 — and WHICH shifts escaped it flipped with the
    // last bits of the integrals, so a ladder ending at 2.0 was asserting on
    // rounding. The cycle is now broken by DIIS's restart on stall (see
    // `a_large_level_shift_no_longer_stalls_diis`); this ladder stays below
    // the cycle so it measures the shift's cost and not the restart's.
    let mut previous = 0;
    let mut reference = None;
    for shift in [0.0, 0.5, 1.5] {
        let mut settings = diis_only();
        settings.level_shift = shift;
        settings.max_iterations = 300;
        let result = run_rhf(&stretched, settings).unwrap_or_else(|e| panic!("shift {shift}: {e}"));

        let energy = *reference.get_or_insert(result.energy_total);
        assert!(
            (result.energy_total - energy).abs() < 1e-9,
            "shift {shift} moved the energy to {:.10} from {energy:.10}",
            result.energy_total
        );
        assert!(
            result.iterations > previous,
            "shift {shift} took {} iterations, not more than the previous {previous}",
            result.iterations
        );
        previous = result.iterations;
    }
}

/// The shifts that used to cycle forever converge, because DIIS restarts.
///
/// With a level shift of 2 Ha or more on stretched N₂, DIIS alone settled into
/// a limit cycle near a residual of 3e-7 and never converged — and which
/// shifts did so depended on the last bits of the integrals. The subspace
/// reset on stall breaks the cycle. Every shift here converges, to the same
/// energy the unshifted run finds, within the old ceiling.
#[test]
fn a_large_level_shift_no_longer_stalls_diis() {
    let stretched = molecule(&[("N", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, 2.2])], 0, 1);
    let mut plain = diis_only();
    plain.max_iterations = 400;
    let reference = run_rhf(&stretched, plain).expect("unshifted").energy_total;
    for shift in [1.75, 2.0, 2.5, 3.0] {
        let mut settings = diis_only();
        settings.level_shift = shift;
        settings.max_iterations = 400;
        let result = run_rhf(&stretched, settings).unwrap_or_else(|e| panic!("shift {shift}: {e}"));
        assert!(
            (result.energy_total - reference).abs() < 1e-9,
            "shift {shift} landed at {:.10}, not {reference:.10}",
            result.energy_total
        );
    }
}

/// The case where damping earns its keep: it changes which solution is found.
///
/// At a stretched O–H distance, plain UHF collapses onto the restricted solution
/// — its energy matches ROHF's to every digit, which is the signature of a
/// spin-polarized solution that was available and missed. A shift of 0.5 damps
/// the early steps enough to find it, landing 0.016 Ha lower.
///
/// Note what this is not: a convergence fix. The unshifted run converged, and
/// reported a clean residual, while sitting on the wrong solution. That failure
/// mode belongs to stability analysis, and the shift only happens to dodge it
/// here.
#[test]
fn a_level_shift_can_find_a_lower_solution_than_no_shift() {
    let stretched = molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.93, 1.59]),
            ("H", [0.0, -1.93, 1.59]),
        ],
        0,
        1,
    );

    // Second-order SCF left on: a level shift damps every step, so the shifted
    // run is slow near convergence and needs the stall rescue to finish. The
    // question here is which *solution* is found, not which method finds it.
    let plain = run_uhf(&stretched, ScfSettings::default()).expect("unshifted");

    let settings = ScfSettings {
        level_shift: 0.5,
        max_iterations: 300,
        ..ScfSettings::default()
    };
    let shifted = run_uhf(&stretched, settings).expect("shifted");

    assert!(
        shifted.energy_total < plain.energy_total - 1e-4,
        "the shifted run found {:.8}, not below the unshifted {:.8}",
        shifted.energy_total,
        plain.energy_total
    );
}

/// Level shifting does not rescue the radicals, and saying so is the point.
///
/// It is the older and simpler tool, so the natural question is whether the
/// second-order machinery was necessary. Measured: at shifts of 0.5, 2 and 5,
/// with 200 iterations allowed, CN still fails. Only the Newton path converges
/// it.
#[test]
fn a_level_shift_does_not_rescue_what_second_order_scf_does() {
    for shift in [0.5, 2.0, 5.0] {
        let mut settings = diis_only();
        settings.level_shift = shift;
        settings.max_iterations = 200;
        assert!(
            run_uhf(&cyanide_radical(), settings).is_err(),
            "a level shift of {shift} converged CN, which would make the \
             second-order path unnecessary for this case — reassess"
        );
    }
}

fn run_rohf(mol: &Molecule, settings: ScfSettings) -> qemicore_common::Result<rohf::RohfResult> {
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    rohf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings)
}

/// The ROHF second-order path reaches the same solution DIIS does.
///
/// This test used to assert that DIIS *could not* converge CN as ROHF, and that
/// was true when it was written. Fixing the DIIS conditioning collapse — it was
/// returning wildly scaled extrapolations once its error vectors went nearly
/// parallel — made DIIS reach the same solution in 21 iterations on its own.
///
/// So the claim is now agreement rather than rescue. The rescue claim still
/// holds for CN and NO as UHF, which is tested above; ROHF no longer needs it
/// here, and saying otherwise would be repeating something that stopped being
/// true.
#[test]
fn the_two_rohf_paths_agree_on_a_hard_radical() {
    let mut without = diis_only();
    without.stability.mode = StabilityMode::Off;
    let mut with = ScfSettings::default();
    with.stability.mode = StabilityMode::Off;

    let by_diis = run_rohf(&cyanide_radical(), without).expect("diis");
    let by_newton = run_rohf(&cyanide_radical(), with).expect("second-order");

    assert!(by_diis.residual < without.convergence);
    let difference = (by_diis.energy_total - by_newton.energy_total).abs();
    assert!(
        difference < 1e-9,
        "DIIS gives {:.10}, the second-order path gives {:.10}",
        by_diis.energy_total,
        by_newton.energy_total
    );
}

/// The solution the Newton path finds must be a genuine ROHF minimum, not
/// merely a point where the iteration stopped moving.
///
/// Second-order methods are prone to converging neatly onto saddles, so the
/// curvature is checked rather than assumed. Only the spin-flip class is
/// negative here, and ROHF cannot follow that one by construction.
#[test]
fn the_rohf_newton_solution_is_a_real_minimum() {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Check;
    let report = run_rohf(&cyanide_radical(), settings)
        .expect("rohf")
        .stability
        .expect("a report");

    assert!(
        !report.is_followable(qemicore_scf::stability::DEFAULT_THRESHOLD),
        "the Newton path stopped on a real saddle: {:e}",
        report.internal
    );
}

/// UHF must still sit at or below the ROHF solution the Newton path found.
#[test]
fn the_rohf_newton_solution_respects_the_variational_bound() {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    let restricted = run_rohf(&cyanide_radical(), settings).expect("rohf");
    let unrestricted = run_uhf(&cyanide_radical(), settings).expect("uhf");

    assert!(
        unrestricted.energy_total <= restricted.energy_total + 1e-9,
        "UHF {:.8} is above ROHF {:.8}",
        unrestricted.energy_total,
        restricted.energy_total
    );
}

/// Never worse, for ROHF too: on a system DIIS handles, enabling the
/// second-order path changes nothing at all.
#[test]
fn enabling_second_order_is_inert_for_rohf_when_diis_succeeds() {
    let triplet = molecule(&[("O", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.208])], 0, 3);

    let mut with = ScfSettings::default();
    with.stability.mode = StabilityMode::Off;
    let mut without = diis_only();
    without.stability.mode = StabilityMode::Off;

    let with = run_rohf(&triplet, with).expect("default");
    let without = run_rohf(&triplet, without).expect("diis only");

    assert_eq!(
        with.energy_total.to_bits(),
        without.energy_total.to_bits(),
        "the default changed a result DIIS already converged: {:.17} vs {:.17}",
        with.energy_total,
        without.energy_total
    );
    assert_eq!(
        with.iterations, without.iterations,
        "iteration count changed"
    );
}

/// Forcing the Newton path from the start must reach the same ROHF answer as
/// DIIS: two routes, one stationary point.
#[test]
fn the_two_rohf_paths_agree_where_both_converge() {
    let triplet = molecule(
        &[
            ("C", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.99, 0.32]),
            ("H", [0.0, -0.99, 0.32]),
        ],
        0,
        3,
    );

    let mut always = ScfSettings::default();
    always.second_order.mode = SecondOrderMode::Always;
    always.stability.mode = StabilityMode::Off;
    always.max_iterations = 200;
    let mut plain = diis_only();
    plain.stability.mode = StabilityMode::Off;

    let by_diis = run_rohf(&triplet, plain).expect("diis");
    let by_newton = run_rohf(&triplet, always).expect("newton");

    let difference = (by_diis.energy_total - by_newton.energy_total).abs();
    assert!(
        difference < 1e-9,
        "DIIS gives {:.10}, Newton gives {:.10}, differing by {difference:e}",
        by_diis.energy_total,
        by_newton.energy_total
    );
}
