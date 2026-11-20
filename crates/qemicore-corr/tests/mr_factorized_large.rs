//! The factorised multireference stack at sizes an unoptimised build cannot
//! reach in a test suite: the larger active spaces of the dense tests, a
//! fuller threshold table, and one molecule the dense path cannot hold
//! comfortably — ethylene in cc-pVTZ, 116 orbitals, CAS(6,6), with no
//! four-index array at any step.
//!
//! `#[ignore]`d for that reason alone. Run in release,
//!
//! ```sh
//! cargo test --release -p qemicore-corr --test mr_factorized_large -- --ignored --nocapture
//! ```
//!
//! The numbers recorded in the comments are from one such run.

mod factorized_support;
mod mr_factorized_support;

use std::time::Instant;

use factorized_support::molecule;
use mr_factorized_support::{System, closed, largest_difference, nitrogen, theories, tight, water};
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, factorized};
use qemicore_corr::cc::factorized::Factors;
use qemicore_corr::mrpt::{self, factorized as pt};
use qemicore_corr::{Fitting, Mp2Settings, mp2};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, df};
use qemicore_mol::Molecule;
use qemicore_scf::driver::{DEFAULT_AUXILIARY, FockBuild};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

const MEBIBYTE: f64 = 1_048_576.0;

/// One case both ways with Cholesky vectors at `1e-12`; prints the
/// differences and asserts `1e-9` Eh on every energy. The strongly
/// contracted energy is asserted only when `unique`: inside a degenerate
/// block of orbital energies it depends on the semicanonical orbitals
/// chosen, and the two routes' Fock matrices differ in their last bits.
fn agree(
    name: &str,
    system: &System,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    unique: bool,
) {
    let ctx = Ctx::new();
    let clock = Instant::now();
    let cholesky = system.mol.cholesky(&ctx, 1e-12);
    let factors = Factors::from_cholesky(&cholesky, 1e-12);
    let settings = casscf::Settings {
        frozen_core: frozen,
        max_iterations: 200,
        ..tight()
    };
    let dense = system.casscf(&ctx, space, sector, settings);
    let dense_seconds = clock.elapsed().as_secs_f64();
    let clock = Instant::now();
    let reference = system.factorised(factors, &system.mol.coefficients);
    let fact = factorized::run(&ctx, &reference, space, sector, settings).expect("factorised");
    let fact_seconds = clock.elapsed().as_secs_f64();
    println!(
        "{name}: CASSCF {:.10} Eh, difference {:.1e}, occupations {:.1e}, iterations {} and {} \
         (dense), gradient {:.1e} and {:.1e}; {fact_seconds:.1} s against {dense_seconds:.1} s",
        fact.energy_total,
        fact.energy_total - dense.energy_total,
        largest_difference(&fact.natural_occupations, &dense.natural_occupations),
        fact.iterations,
        dense.iterations,
        fact.gradient_norm,
        dense.gradient_norm
    );
    assert!((fact.energy_total - dense.energy_total).abs() < 1e-9);
    assert!(largest_difference(&fact.natural_occupations, &dense.natural_occupations) < 1e-7);
    // The same algorithm on numbers that differ in their last bits: the
    // same path, give or take the iteration at which a gradient norm of the
    // size of the tolerance crosses it.
    assert!(fact.iterations.abs_diff(dense.iterations) <= 1);
    let theories = theories(frozen);
    let old = mrpt::run(&ctx, &dense, &theories).expect("dense theories");
    let new = pt::run(
        &ctx,
        &fact,
        &pt::Reference::from_casscf(&fact, &reference),
        &theories,
    )
    .expect("factorised theories");
    for (a, b) in new.baseline.entries.iter().zip(&old.entries) {
        let difference = a.correction - b.correction;
        println!(
            "  {:<12} {:.10} Eh, difference {difference:.1e}",
            a.method, a.correction
        );
        if unique || a.method != "SC-NEVPT2" {
            assert!(difference.abs() < 1e-9, "{}: {difference:e}", a.method);
        }
    }
}

// Measured (release, 2026-10-14), factorised against dense:
//
// - H2O/6-31G CAS(6,6): CASSCF difference -2.0e-13 Eh, 41 iterations each,
//   corrections within 8e-16 Eh;
// - H2O/cc-pVDZ CAS(6,6), frozen 1s: CASSCF difference below 1e-13 Eh, 55
//   iterations against 56 (gradient norms 9.0e-9 and 8.0e-9 at a tolerance
//   of 1e-8), corrections within 3e-14 Eh;
// - N2/cc-pVDZ CAS(6,6): CASSCF difference 2.3e-12 Eh, 12 iterations each,
//   corrections within 6e-13 Eh, the strongly contracted one included.
#[test]
#[ignore = "CAS(6,6) with both contractions and CASPT2, both ways: minutes unoptimised"]
fn the_larger_active_spaces_of_the_dense_tests_agree() {
    let ctx = Ctx::new();
    let small = System::new(&ctx, &water(), "6-31G");
    agree(
        "H2O/6-31G CAS(6,6)",
        &small,
        &small.window(6, 6),
        closed(6),
        0,
        true,
    );
    let polarised = System::new(&ctx, &water(), "cc-pVDZ");
    agree(
        "H2O/cc-pVDZ CAS(6,6) frozen 1s",
        &polarised,
        &polarised.window(6, 6),
        closed(6),
        1,
        true,
    );
    let n2 = System::new(&ctx, &nitrogen(2.2), "cc-pVDZ");
    agree(
        "N2/cc-pVDZ CAS(6,6)",
        &n2,
        &n2.window(6, 6),
        closed(6),
        0,
        false,
    );
}

// Measured (release, 2026-10-14), errors of the totals against dense in Eh:
//
// threshold  vectors  CASSCF    SC-NEVPT2  PC-NEVPT2  CASPT2    budgeted
// 1e-2       60       +1.09e-2  +1.02e-2   +1.02e-2   +1.04e-2  6.29e-2
// 1e-3       78       +6.10e-5  +2.46e-4   +2.46e-4   +2.48e-4  5.92e-3
// 1e-4       123      +3.97e-6  +3.14e-5   +3.16e-5   +3.22e-5  6.89e-4
// 1e-5       148      +1.01e-8  +3.30e-6   +3.31e-6   +3.42e-6  6.93e-5
// 1e-6       173      -2.05e-8  +7.79e-7   +7.83e-7   +7.95e-7  6.35e-6
// 1e-7       201      +4.72e-9  +7.63e-8   +7.64e-8   +8.06e-8  6.75e-7
// 1e-8       232      +2.44e-9  +6.30e-9   +6.32e-9   +6.65e-9  6.30e-8
//
// 22 macro-iterations at every threshold.
#[test]
#[ignore = "seven decompositions of water/cc-pVDZ with CASSCF and three theories each"]
fn the_threshold_table_in_a_polarised_basis() {
    let ctx = Ctx::new();
    let system = System::new(&ctx, &water(), "cc-pVDZ");
    let space = system.window(4, 4);
    let sector = closed(4);
    let settings = casscf::Settings {
        frozen_core: 1,
        ..tight()
    };
    let theories = theories(1);
    let dense = system.casscf(&ctx, &space, sector, settings);
    let old = mrpt::run(&ctx, &dense, &theories).expect("dense theories");
    println!(
        "threshold  vectors  CASSCF      SC-NEVPT2   PC-NEVPT2   CASPT2      budgeted  iterations"
    );
    let mut previous: Option<Vec<f64>> = None;
    for threshold in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8] {
        let cholesky = system.mol.cholesky(&ctx, threshold);
        let factors = Factors::from_cholesky(&cholesky, threshold);
        let reference = system.factorised(factors, &system.mol.coefficients);
        let fact = factorized::run(&ctx, &reference, &space, sector, settings).expect("casscf");
        let new = pt::run(
            &ctx,
            &fact,
            &pt::Reference::from_casscf(&fact, &reference),
            &theories,
        )
        .expect("theories");
        let found: Vec<f64> = new
            .baseline
            .entries
            .iter()
            .zip(&old.entries)
            .map(|(a, b)| a.energy_total - b.energy_total)
            .collect();
        println!(
            "{threshold:<9.0e}  {:<7}  {:<+10.2e}  {:<+10.2e}  {:<+10.2e}  {:<+10.2e}  {:.2e}  {}",
            cholesky.rank,
            found[0],
            found[1],
            found[2],
            found[3],
            fact.factorization.error_estimate,
            fact.iterations
        );
        for error in &found {
            assert!(
                error.abs() <= fact.factorization.error_estimate,
                "{error:e}"
            );
        }
        // The second-order totals fall monotonically. The CASSCF energy
        // does too until its error is a few 1e-8 Eh, where it changes sign.
        if let Some(previous) = &previous {
            for (k, (a, b)) in previous.iter().zip(&found).enumerate() {
                assert!(
                    b.abs() < a.abs() || (k == 0 && b.abs() < 1e-7),
                    "{a:e} -> {b:e}"
                );
            }
        }
        previous = Some(found);
    }
}

/// Planar ethylene, in bohr: `r(CC) = 1.339 Å`, `r(CH) = 1.087 Å`,
/// `∠HCC = 121.3°`, displaced by `x` along the axis perpendicular to it.
fn ethylene() -> Vec<(&'static str, [f64; 3])> {
    const ANGSTROM: f64 = 1.889_726_124_625_770_2;
    let (cc, ch) = (1.339 * ANGSTROM, 1.087 * ANGSTROM);
    let angle = 121.3_f64.to_radians();
    let (along, across) = (-ch * angle.cos(), ch * angle.sin());
    let mut atoms = vec![("C", [0.0, 0.0, cc / 2.0]), ("C", [0.0, 0.0, -cc / 2.0])];
    for side in [1.0, -1.0] {
        for end in [1.0, -1.0] {
            atoms.push(("H", [0.0, side * across, end * (cc / 2.0 + along)]));
        }
    }
    atoms
}

/// A molecule taken to a density-fitted SCF, with the two fits the
/// multireference methods read: no four-index array is made.
struct Fitted {
    mol: Molecule,
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    coefficients: Matrix<f64>,
    orbital_energies: Vec<f64>,
    occupied: usize,
    nuclear: f64,
    scf_total: f64,
    jk: df::Fitted,
    ri: df::Fitted,
}

const ORBITAL_BASIS: &str = "cc-pVTZ";
const RI: &str = "cc-pVTZ-RIFIT";

impl Fitted {
    fn new(ctx: &Ctx, atoms: &[(&str, [f64; 3])]) -> Self {
        let mol = molecule(atoms, 0);
        let basis = BasisSet::build(ORBITAL_BASIS, &mol).expect("basis");
        let engine = MdEngine::new();
        let one = |operator| {
            engine
                .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
                .expect("one-electron integrals")
        };
        let core = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian");
        let overlap = one(OneElectronOperator::Overlap);
        let scf = rhf::run(
            ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings {
                convergence: 1e-10,
                max_iterations: 200,
                fock: FockBuild::DensityFitted {
                    auxiliary: DEFAULT_AUXILIARY,
                },
                ..ScfSettings::default()
            },
        )
        .expect("scf");
        let fit = |name: &str| {
            let auxiliary = BasisSet::build(name, &mol).expect("auxiliary basis");
            df::fit(ctx, &basis, &auxiliary).expect("fit")
        };
        Self {
            jk: fit(DEFAULT_AUXILIARY),
            ri: fit(RI),
            core,
            overlap,
            coefficients: scf.coefficients,
            orbital_energies: scf.orbital_energies,
            occupied: scf.n_occupied,
            nuclear: scf.energy_nuclear,
            scf_total: scf.energy_total,
            mol,
        }
    }

    fn fitting<'a>(&self, auxiliary: &'a str) -> Fitting<'a> {
        Fitting {
            auxiliary,
            n_atoms: self.mol.atoms.len(),
        }
    }

    fn reference<'a>(&'a self, coefficients: &'a Matrix<f64>) -> factorized::Reference<'a> {
        factorized::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            factors: Factors::from_fitted(&self.jk, self.fitting(DEFAULT_AUXILIARY)),
            coefficients,
            electrons: 2 * self.occupied,
            nuclear_repulsion: self.nuclear,
        }
    }

    fn space(&self) -> ActiveSpace {
        active::window(self.occupied, self.coefficients.cols(), 6, 6).expect("window")
    }
}

/// CASSCF(6,6) and the three theories with the conventional division of
/// fitting sets; prints timings and the admitted storage.
fn baseline(
    ctx: &Ctx,
    name: &str,
    system: &Fitted,
    frozen: usize,
) -> (factorized::FactorizedCasscf, pt::FactorizedBaseline) {
    let space = system.space();
    let settings = casscf::Settings {
        max_iterations: 200,
        ..casscf::Settings::default()
    };
    let reference = system.reference(&system.coefficients);
    let clock = Instant::now();
    let result = factorized::run(ctx, &reference, &space, closed(6), settings).expect("casscf");
    let seconds = clock.elapsed().as_secs_f64();
    println!(
        "{name}: {} orbitals, {} rotations, {} + {} vectors; DF-RHF {:.9} Eh; CASSCF(6,6) \
         {:.9} Eh in {} iterations, gradient {:.1e}, {seconds:.1} s, {:.0} MiB admitted",
        system.coefficients.cols(),
        result.rotations,
        system.jk.naux,
        system.ri.naux,
        system.scf_total,
        result.energy_total,
        result.iterations,
        result.gradient_norm,
        result.workspace_bytes as f64 / MEBIBYTE
    );
    let own = pt::Reference {
        correlation: Some(Factors::from_fitted(&system.ri, system.fitting(RI))),
        ..pt::Reference::from_casscf(&result, &reference)
    };
    let theories = theories(frozen);
    let clock = Instant::now();
    let sc = pt::evaluate_nevpt2(ctx, &own, theories.nevpt2.as_ref().expect("settings"))
        .expect("nevpt2");
    let nevpt2_seconds = clock.elapsed().as_secs_f64();
    let clock = Instant::now();
    let found = pt::run(ctx, &result, &own, &theories).expect("theories");
    let both_seconds = clock.elapsed().as_secs_f64();
    let caspt2 = pt::evaluate_caspt2(ctx, &own, theories.caspt2.as_ref().expect("settings"))
        .expect("caspt2");
    println!(
        "  NEVPT2 {nevpt2_seconds:.1} s in {:.0} MiB; CASPT2 {:.1} s in {:.0} MiB, {} unknowns, \
         {} iterations",
        sc.workspace_bytes as f64 / MEBIBYTE,
        both_seconds - nevpt2_seconds,
        caspt2.workspace_bytes as f64 / MEBIBYTE,
        caspt2.report.solve.as_ref().expect("solve").unknowns,
        caspt2.report.solve.as_ref().expect("solve").iterations
    );
    for entry in &found.baseline.entries {
        println!(
            "  {:<12} {:.9} Eh, correction {:.9}",
            entry.method, entry.energy_total, entry.correction
        );
    }
    (result, found)
}

// Measured (release, 2026-10-14, a 14-core laptop under load from other
// jobs; two runs):
//
// - C2H4/cc-pVTZ: 116 orbitals, 1185 rotations, 222 JKFIT and 282 RIFIT
//   vectors. CASSCF(6,6) -78.137406285 Eh in 15 iterations, 33 s and 55 s,
//   131 MiB admitted; the dense CASSCF states 6973 MiB with its integrals.
//   NEVPT2 1.0 s in 30 MiB; CASPT2 5.7 s in 91 MiB, 497442 unknowns.
//   SC-NEVPT2 -0.253644993, PC-NEVPT2 -0.255404778, CASPT2 -0.267812095 Eh.
// - Rotated inside the core and the external space: CASCI energy change
//   2.8e-14 Eh, corrections change by at most 5.0e-15 Eh.
// - C2H4 + He: 130 orbitals, 1452 rotations. CASSCF 61 s and 77 s, 190 MiB;
//   CASPT2 767066 unknowns in 117 MiB. Each correction gains the atom's
//   RI-MP2 energy, -0.0331254206 Eh, within 5.2e-9 Eh.
#[test]
#[ignore = "ethylene/cc-pVTZ, 116 orbitals, CAS(6,6), alone and beside a helium atom: \
            measured once in release"]
#[allow(
    clippy::too_many_lines,
    reason = "one molecule followed from the SCF through CASSCF, the theories and the two consistency checks"
)]
fn ethylene_in_cc_pvtz_beyond_the_dense_reach() {
    const FROZEN: usize = 2;
    let ctx = Ctx::new();
    let clock = Instant::now();
    let alone = Fitted::new(&ctx, &ethylene());
    let (nbf, nmo) = (alone.coefficients.rows(), alone.coefficients.cols());
    println!("SCF and two fits: {:.1} s", clock.elapsed().as_secs_f64());
    assert_eq!(nbf, 116);

    // What the dense path states it needs, without making it: more than a
    // budget of two gibibytes, which admits everything here many times over.
    let space = alone.space();
    let dense_need = casscf::workspace_bytes(nbf, nmo, space.core.len(), 6, 0, closed(6))
        .expect("count")
        + 8 * (nbf as u64).pow(4);
    let limited = Ctx::new().with_memory_limit(1 << 31);
    println!(
        "the dense CASSCF needs {:.0} MiB with its integrals",
        dense_need as f64 / MEBIBYTE
    );
    assert!(dense_need > 1 << 31);
    let (result, found) = baseline(&limited, "C2H4/cc-pVTZ", &alone, FROZEN);
    assert!(result.workspace_bytes < 1 << 28);

    // 1. Rotations inside the core and inside the virtual space change
    //    nothing: the CASCI energy and the gradient at the rotated orbitals,
    //    and the two theories that do not depend on the orbitals inside a
    //    subspace.
    let occupied = alone.occupied;
    let mut rotated = factorized_support::rotated(&result.coefficients, 2, 4, 0.7);
    rotated = factorized_support::rotated(&rotated, occupied + 5, occupied + 9, -0.4);
    let reference = alone.reference(&rotated);
    let gradient =
        factorized::orbital_gradient(&limited, &reference, &space, closed(6), 0).expect("gradient");
    let norm = gradient.values.iter().map(|x| x * x).sum::<f64>().sqrt();
    println!(
        "rotated inside the subspaces: energy change {:.1e}, gradient norm {norm:.1e} against {:.1e}",
        gradient.energy - result.energy_total,
        result.gradient_norm
    );
    assert!((gradient.energy - result.energy_total).abs() < 1e-10);
    assert!((norm - result.gradient_norm).abs() < 1e-8);
    let own = pt::Reference {
        coefficients: &rotated,
        correlation: Some(Factors::from_fitted(&alone.ri, alone.fitting(RI))),
        ..pt::Reference::from_casscf(&result, &alone.reference(&result.coefficients))
    };
    let again = pt::run(&limited, &result, &own, &theories(FROZEN)).expect("rotated theories");
    for (a, b) in again.baseline.entries.iter().zip(&found.baseline.entries) {
        let difference = a.correction - b.correction;
        println!("  {:<12} changes by {difference:.1e}", a.method);
        if a.method != "SC-NEVPT2" {
            assert!(difference.abs() < 1e-9, "{}: {difference:e}", a.method);
        }
    }

    // 2. A helium atom a hundred bohr away adds its own MP2 energy to every
    //    second-order correction — RI-MP2 of the atom alone, by the MP2
    //    module, over the same correlation-fitting set.
    let mut atoms = ethylene();
    atoms.push(("He", [100.0, 0.0, 0.0]));
    let beside = Fitted::new(&ctx, &atoms);
    let (_, with_spectator) = baseline(&limited, "C2H4 + He", &beside, FROZEN);
    let helium = Fitted::new(&ctx, &[("He", [0.0; 3])]);
    let atom = mp2::run_fitted(
        &ctx,
        &helium.ri,
        &helium.coefficients,
        &helium.orbital_energies,
        helium.occupied,
        Mp2Settings {
            frozen_core: None,
            ..Mp2Settings::default()
        },
        helium.fitting(RI),
    )
    .expect("RI-MP2 of the atom");
    println!("He RI-MP2 correlation energy: {:.10} Eh", atom.correlation);
    for (a, b) in with_spectator
        .baseline
        .entries
        .iter()
        .zip(&found.baseline.entries)
        .skip(1)
    {
        let added = a.correction - b.correction;
        println!(
            "  {:<12} gains {added:.10} Eh, {:.1e} from the atom's MP2",
            a.method,
            added - atom.correlation
        );
        assert!((added - atom.correlation).abs() < 1e-7, "{}", a.method);
    }
}
