//! Direct-RPA correlation energies and σ-functionals on He, H₂, LiH and
//! water in cc-pVDZ over cc-pVDZ-RIFIT.
//!
//! * **PySCF 2.13** (`pyscf.gw.rpa.RPA`), generated once (`fixtures/RPA.md`),
//!   for the direct RPA: the correlation energy on three frequency rules and
//!   with a frozen core, and the fitted Hartree–Fock ("EXX") energy, on
//!   Hartree–Fock orbitals and, for H₂, on PBE orbitals.
//! * **No external program** for the σ-functionals: none is installed here.
//!   The fixture's σ numbers are an independent NumPy evaluation over
//!   PySCF's dielectric matrix that integrates the published spline by
//!   quadrature, where the module integrates it in closed form. Internal
//!   limits carry the rest: a vanishing spline is the direct RPA bit for
//!   bit, and the eigenvalue sum reproduces the log-determinant.

// Generated numbers (fixtures/RPA.md), kept as the generator wrote them.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal, clippy::excessive_precision, dead_code, missing_docs)]
#[path = "fixtures/rpa_pyscf.rs"]
mod fixture;

use std::sync::OnceLock;

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ErrorTerm, TermKind};
use qemicore_corr::gw::Interaction;
use qemicore_corr::rpa::{
    self, Correction, Parametrisation, Reference, RpaResult, RpaSettings, Spline,
};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::GridSettings;
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_ints::df::{self, Fitted};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::rhf::{self, RhfResult};
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;

const CHOLESKY_THRESHOLD: f64 = 1e-10;
const AUXILIARY: &str = "cc-pVDZ-RIFIT";

/// A converged closed-shell reference with everything the tests run over.
struct System {
    scf: RhfResult,
    /// `T + V`.
    core: Matrix<f64>,
    fitted: Fitted,
    cholesky: Cholesky,
}

fn build(atoms: &[(&str, [f64; 3])], pbe: bool) -> System {
    let ctx = Ctx::new();
    let molecule = Molecule::new(
        atoms
            .iter()
            .map(|(s, [x, y, z])| Atom::new(s, Point::angstrom(*x, *y, *z)).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("cc-pVDZ", &molecule).expect("basis");
    let engine = MdEngine::new();
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let xc = pbe.then(|| {
        XcContribution::new(&ctx, &molecule, &basis, Box::new(Pbe), GridSettings::fine())
            .expect("pbe")
    });
    let scf = rhf::run_with(
        &ctx,
        &molecule,
        &basis,
        &engine,
        settings,
        xc.as_ref().map(|x| x as &dyn FockContribution),
    )
    .expect("scf");
    let eri = match &scf.eri {
        Some(eri) => eri.to_vec(),
        None => engine
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri"),
    };
    let one = |operator| {
        engine
            .one_electron(&ctx, &molecule, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let cholesky =
        cholesky::decompose(&ctx, &eri, basis.n_functions(), CHOLESKY_THRESHOLD).expect("cholesky");
    let auxiliary = BasisSet::build(AUXILIARY, &molecule).expect("auxiliary");
    let fitted = df::fit(&ctx, &basis, &auxiliary).expect("fit");
    System {
        scf,
        core,
        fitted,
        cholesky,
    }
}

fn helium() -> &'static System {
    static CELL: OnceLock<System> = OnceLock::new();
    CELL.get_or_init(|| build(&[("He", [0.0, 0.0, 0.0])], false))
}

const H2_GEOMETRY: [(&str, [f64; 3]); 2] = [("H", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 0.74])];

fn hydrogen() -> &'static System {
    static CELL: OnceLock<System> = OnceLock::new();
    CELL.get_or_init(|| build(&H2_GEOMETRY, false))
}

fn hydrogen_pbe() -> &'static System {
    static CELL: OnceLock<System> = OnceLock::new();
    CELL.get_or_init(|| build(&H2_GEOMETRY, true))
}

fn lithium_hydride() -> &'static System {
    static CELL: OnceLock<System> = OnceLock::new();
    CELL.get_or_init(|| build(&[("Li", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.5957])], false))
}

fn water() -> &'static System {
    static CELL: OnceLock<System> = OnceLock::new();
    CELL.get_or_init(|| {
        build(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 0.757, 0.587]),
                ("H", [0.0, -0.757, 0.587]),
            ],
            false,
        )
    })
}

impl System {
    fn fit(&self) -> Interaction<'_> {
        Interaction::fitted(&self.fitted, AUXILIARY)
    }

    fn exact(&self) -> Interaction<'_> {
        Interaction::cholesky(&self.cholesky, CHOLESKY_THRESHOLD)
    }

    /// The Hartree–Fock functional on these orbitals over `interaction`.
    fn exx(&self, interaction: &Interaction<'_>) -> f64 {
        rpa::hartree_fock_energy(
            &Ctx::new(),
            interaction,
            &self.scf.coefficients,
            self.scf.n_occupied,
            &self.core,
            self.scf.energy_nuclear,
        )
        .expect("exx")
    }

    fn reference(&self, exchange_energy: f64) -> Reference<'_> {
        Reference {
            coefficients: &self.scf.coefficients,
            orbital_energies: &self.scf.orbital_energies,
            occupied: self.scf.n_occupied,
            unpaired: 0,
            exchange_energy,
        }
    }

    fn try_run(
        &self,
        interaction: Interaction<'_>,
        settings: &RpaSettings,
    ) -> Result<RpaResult, QError> {
        rpa::run(
            &Ctx::new(),
            interaction,
            self.reference(self.scf.energy_total),
            settings,
        )
    }

    fn run(&self, settings: &RpaSettings) -> RpaResult {
        self.try_run(self.fit(), settings).expect("rpa")
    }
}

/// A rule with the check's refusal out of the way, for comparisons at rules
/// PySCF was run on whatever their convergence.
fn rule(quadrature: usize, scale: f64) -> RpaSettings {
    RpaSettings {
        quadrature,
        scale,
        quadrature_tolerance: Some(1e-2),
        ..RpaSettings::default()
    }
}

fn systems() -> [(&'static str, &'static System, &'static fixture::Case); 4] {
    [
        ("He", helium(), &fixture::HE),
        ("H2", hydrogen(), &fixture::H2),
        ("LiH", lithium_hydride(), &fixture::LIH),
        ("H2O", water(), &fixture::H2O),
    ]
}

/// Bitwise equality of two doubles.
fn same(a: f64, b: f64) {
    assert_eq!(a.to_bits(), b.to_bits(), "{a:e} against {b:e}");
}

fn term(result: &RpaResult, kind: TermKind) -> f64 {
    result
        .budget
        .terms
        .iter()
        .find(|t| t.kind == kind)
        .map_or(f64::NAN, ErrorTerm::magnitude)
}

#[test]
fn direct_rpa_matches_pyscf_on_hartree_fock_orbitals() {
    for (name, system, want) in systems() {
        assert!(
            (system.scf.energy_total - want.scf).abs() < 1e-8,
            "{name} SCF"
        );
        assert_eq!(system.fitted.naux, want.naux, "{name} auxiliary functions");
        let mut worst = 0.0_f64;
        for (quadrature, scale, reference) in [
            (40, 0.5, want.rpa_40),
            (50, 2.5, want.rpa_50),
            (200, 0.5, want.rpa_200),
        ] {
            let got = system.run(&rule(quadrature, scale));
            let d = got.rpa_correlation - reference;
            println!(
                "{name} dRPA nw={quadrature} x0={scale}: {:.12} ({d:+.2e}), spread {:.1e}",
                got.rpa_correlation, got.quadrature_spread
            );
            worst = worst.max(d.abs());
            assert_eq!(got.correlation.to_bits(), got.rpa_correlation.to_bits());
            same(got.total, system.scf.energy_total + got.correlation);
            assert!(got.sigma_correction.is_none() && got.rpa_from_eigenvalues.is_none());
            assert_eq!(got.functional, "RPA");
        }
        if let Some(reference) = want.rpa_frozen {
            let got = system.run(&RpaSettings {
                frozen_core: Some(1),
                ..rule(50, 2.5)
            });
            let d = got.rpa_correlation - reference;
            println!(
                "{name} dRPA frozen core: {:.12} ({d:+.2e})",
                got.rpa_correlation
            );
            worst = worst.max(d.abs());
            assert_eq!(got.frozen_core, 1);
        }
        // Same orbitals to the SCF convergence of the two programs, the same
        // auxiliary functions, the same rule.
        assert!(worst < 2e-9, "{name}: {worst:e} from PySCF");

        // The reference energy PySCF's RPA reports is the Hartree-Fock
        // functional fitted in the RPA's auxiliary basis.
        let fitted = system.exx(&system.fit());
        println!(
            "{name} EXX over the fit: {fitted:.10} ({:+.2e}); fit error {:+.2e}",
            fitted - want.exx_fitted,
            fitted - system.scf.energy_total
        );
        assert!((fitted - want.exx_fitted).abs() < 1e-8, "{name} fitted EXX");
        // Over the exact integrals it is the SCF energy itself.
        let exact = system.exx(&system.exact());
        assert!(
            (exact - system.scf.energy_total).abs() < 1e-8,
            "{name}: EXX {exact} against the SCF energy {}",
            system.scf.energy_total
        );
    }
}

#[test]
fn the_default_rule_is_converged_and_the_fit_error_is_inside_its_budget() {
    let water = water();
    let fitted = water.run(&RpaSettings::default());
    let exact = water
        .try_run(water.exact(), &RpaSettings::default())
        .expect("rpa over Cholesky");
    let converged = water.run(&rule(200, 0.5)).rpa_correlation;
    println!(
        "water dRPA default rule: {:.12}, {:+.2e} from 200 points, spread {:.1e}; \
         fit {:+.2e} from the Cholesky interaction",
        fitted.rpa_correlation,
        fitted.rpa_correlation - converged,
        fitted.quadrature_spread,
        fitted.rpa_correlation - exact.rpa_correlation
    );
    assert_eq!((fitted.quadrature, fitted.check_quadrature), (50, 34));
    assert!((fitted.rpa_correlation - converged).abs() < 1e-10);
    assert!((fitted.rpa_correlation - fixture::H2O.rpa_200).abs() < 2e-9);
    // Far inside the default tolerance, which is per occupied orbital.
    assert!(fitted.quadrature_spread < 1e-3 * 5.0 * rpa::RPA_QUADRATURE_TOLERANCE);
    same(term(&fitted, TermKind::Numeric), fitted.quadrature_spread);
    same(
        term(&fitted, TermKind::Method),
        rpa::METHOD_FRACTION * fitted.correlation.abs(),
    );
    let fit_error = (fitted.rpa_correlation - exact.rpa_correlation).abs();
    let budgeted = term(&fitted, TermKind::Factorization);
    same(budgeted, 5.0 * rpa::RI_ERROR_PER_OCCUPIED);
    assert!(fit_error < budgeted, "{fit_error:e} against {budgeted:e}");
    same(
        term(&exact, TermKind::Factorization),
        10.0 * CHOLESKY_THRESHOLD,
    );
    assert_eq!(fitted.interaction, "density fitting over cc-pVDZ-RIFIT");
    assert_eq!(fitted.rank, 84);
    assert!(fitted.rpa_correlation < 0.0);
}

#[test]
fn the_frequency_check_refuses_a_rule_that_is_not_converged() {
    let water = water();
    let coarse = RpaSettings {
        quadrature: 6,
        ..RpaSettings::default()
    };
    match water.try_run(water.fit(), &coarse) {
        Err(QError::Numeric { operation, message }) => {
            assert_eq!(operation, "rpa frequency quadrature");
            assert!(message.contains("raise rpa.quadrature"), "{message}");
        }
        other => panic!("a six-point rule was accepted: {other:?}"),
    }
    // Loosened, the same rule runs and reports what it differs by. The
    // spread falls as the rule grows and stays above the rule's own error
    // (against 96 points): it prices the smaller rule.
    let loose = |quadrature: usize, correction: Correction| {
        water.run(&RpaSettings {
            quadrature,
            quadrature_tolerance: Some(1.0),
            correction,
            ..RpaSettings::default()
        })
    };
    let converged = loose(96, Correction::None).rpa_correlation;
    let mut last = f64::INFINITY;
    for quadrature in [6, 12, 24, 48] {
        let got = loose(quadrature, Correction::None);
        let error = (got.rpa_correlation - converged).abs();
        println!(
            "water dRPA {quadrature:>2} points (check {:>2}): spread {:.2e}, error {error:.2e}",
            got.check_quadrature, got.quadrature_spread
        );
        assert_eq!(got.check_quadrature, rpa::check_points(quadrature));
        assert!(got.quadrature_spread < last);
        // 1e-10: the rounding floor of ln det + Tr on water is 5e-11 Ha.
        assert!(error <= got.quadrature_spread + 1e-10);
        last = got.quadrature_spread;
    }
    assert!(last < 1e-10);
    // PySCF's default rule passes the default tolerance on water.
    let pyscf = water.run(&RpaSettings {
        quadrature: 40,
        scale: 0.5,
        ..RpaSettings::default()
    });
    assert!(pyscf.quadrature_spread < 5.0 * rpa::RPA_QUADRATURE_TOLERANCE);

    // A sigma-functional's rule converges
    // slowly: the ladder the looser default tolerance is sized on.
    let sigma = Correction::Sigma(Parametrisation::Pbe0S1);
    let reference = loose(100, sigma.clone());
    let mut spreads = Vec::new();
    for quadrature in [25, 50] {
        let got = loose(quadrature, sigma.clone());
        println!(
            "water {} {quadrature:>3} points: {:.9}, spread {:.2e}, {:+.2e} from 100 points",
            got.functional,
            got.correlation,
            got.quadrature_spread,
            got.correlation - reference.correlation
        );
        spreads.push(got.quadrature_spread);
    }
    println!(
        "water {} 100 points: {:.9}, spread {:.2e}",
        reference.functional, reference.correlation, reference.quadrature_spread
    );
    // Orders of magnitude above the direct RPA's on the same rule, inside
    // the sigma tolerance, outside the RPA one.
    assert!(spreads[1] > 1e3 * last);
    assert!(spreads[1] < 5.0 * rpa::SIGMA_QUADRATURE_TOLERANCE);
    assert!(spreads[1] > 5.0 * rpa::RPA_QUADRATURE_TOLERANCE);
    match water.try_run(
        water.fit(),
        &RpaSettings {
            quadrature_tolerance: Some(rpa::RPA_QUADRATURE_TOLERANCE),
            correction: sigma,
            ..RpaSettings::default()
        },
    ) {
        Err(QError::Numeric { operation, .. }) => {
            assert_eq!(operation, "rpa frequency quadrature");
        }
        other => panic!("the sigma rule passed the RPA tolerance: {other:?}"),
    }
}

#[test]
fn a_vanishing_spline_is_the_direct_rpa_bit_for_bit() {
    for (name, system, _) in systems() {
        let plain = system.run(&RpaSettings::default());
        let zero = system.run(&RpaSettings {
            correction: Correction::Spline(Spline::zero()),
            ..RpaSettings::default()
        });
        assert_eq!(
            zero.rpa_correlation.to_bits(),
            plain.rpa_correlation.to_bits()
        );
        assert_eq!(zero.correlation.to_bits(), plain.correlation.to_bits());
        assert_eq!(zero.total.to_bits(), plain.total.to_bits());
        assert_eq!(zero.sigma_correction, Some(0.0));
        assert_eq!(
            zero.quadrature_spread.to_bits(),
            plain.quadrature_spread.to_bits()
        );
        // The eigenvalue sum is the log-determinant to rounding.
        let from_eigenvalues = zero.rpa_from_eigenvalues.expect("eigenvalues");
        let d = from_eigenvalues - plain.rpa_correlation;
        println!(
            "{name}: eigenvalue sum - log-determinant {d:+.1e}; largest sigma {:.4}",
            zero.largest_eigenvalue.expect("eigenvalues")
        );
        assert!(d.abs() < 1e-10, "{name}: {d:e}");
        assert_eq!(zero.functional, "σ(custom spline)");
    }
}

#[test]
fn the_spline_integrals_match_a_quadrature_of_the_published_function() {
    for (p, row) in Parametrisation::ALL.iter().zip(&fixture::SPLINE_INTEGRALS) {
        let spline = p.spline().expect("published table");
        for (&sigma, &want) in fixture::SPLINE_POINTS.iter().zip(row) {
            let got = spline.integral(sigma);
            assert!(
                (got - want).abs() <= 1e-13 * want.abs().max(1e-3),
                "{p:?} H({sigma}) = {got:e} against {want:e}"
            );
        }
    }
}

#[test]
fn sigma_functionals_match_the_independent_evaluation_on_hartree_fock_orbitals() {
    for (name, system, want) in systems() {
        let plain = system.run(&RpaSettings::default());
        let mut worst = 0.0_f64;
        // Every parametrisation on the two-electron systems; four of the
        // nine (one per published set and functional family) on the larger
        // two, where a run takes most of a second in a debug build.
        let heavy = system.fitted.naux > 30;
        for (index, (p, &reference)) in Parametrisation::ALL.iter().zip(&want.sigma).enumerate() {
            if heavy && ![0, 4, 5, 7].contains(&index) {
                continue;
            }
            let got = system.run(&RpaSettings {
                correction: Correction::Sigma(*p),
                ..RpaSettings::default()
            });
            let d = got.correlation - reference;
            println!(
                "{name} {}: {:.12} ({d:+.2e}), correction {:+.6}, spread {:.1e}",
                got.functional,
                got.correlation,
                got.sigma_correction.expect("correction"),
                got.quadrature_spread
            );
            worst = worst.max(d.abs());
            assert_eq!(got.functional, p.label());
            // The direct-RPA part does not depend on the correction.
            assert_eq!(
                got.rpa_correlation.to_bits(),
                plain.rpa_correlation.to_bits()
            );
            same(
                got.correlation,
                got.rpa_correlation + got.sigma_correction.expect("correction"),
            );
            same(got.total, system.scf.energy_total + got.correlation);
        }
        assert!(worst < 2e-9, "{name}: {worst:e}");
    }
}

#[test]
fn kohn_sham_orbitals_give_the_pyscf_rpa_and_the_sigma_functionals_made_for_them() {
    let h2 = hydrogen_pbe();
    let reference = [
        h2.scf.energy_total - fixture::H2_PBE_ENERGY,
        h2.scf.orbital_energies[0] - fixture::H2_PBE_HOMO,
        h2.scf.orbital_energies[1] - fixture::H2_PBE_LUMO,
    ];
    println!(
        "H2 PBE reference against PySCF (grid level 9): E {:+.2e}  HOMO {:+.2e}  LUMO {:+.2e}",
        reference[0], reference[1], reference[2]
    );
    // The two PBE references differ by their grids, and everything below
    // inherits that.
    assert!(reference.iter().all(|d| d.abs() < 1e-6));

    let exx = h2.exx(&h2.fit());
    println!("EXX {exx:.10} ({:+.2e})", exx - fixture::H2_PBE_EXX_FITTED);
    assert!((exx - fixture::H2_PBE_EXX_FITTED).abs() < 1e-6);
    // Not the Kohn-Sham energy: the Hartree-Fock functional on its orbitals.
    assert!(exx > h2.scf.energy_total + 0.02);

    let run = |correction: Correction| {
        rpa::run(
            &Ctx::new(),
            h2.fit(),
            h2.reference(exx),
            &RpaSettings {
                correction,
                ..RpaSettings::default()
            },
        )
        .expect("rpa")
    };
    let plain = run(Correction::None);
    let d = plain.rpa_correlation - fixture::H2_PBE_RPA;
    println!("RPA@PBE {:.10} ({d:+.2e})", plain.rpa_correlation);
    assert!(d.abs() < 1e-6);
    same(plain.total, exx + plain.correlation);
    same(plain.exchange_energy, exx);
    for (p, want) in [
        Parametrisation::PbeP1,
        Parametrisation::PbeW1,
        Parametrisation::PbeS1,
        Parametrisation::PbeS2,
    ]
    .into_iter()
    .zip(fixture::H2_PBE_SIGMA)
    {
        assert_eq!(p.reference_functional(), "PBE");
        let got = run(Correction::Sigma(p));
        let d = got.correlation - want;
        println!("{} {:.10} ({d:+.2e})", got.functional, got.correlation);
        assert!(d.abs() < 1e-6, "{p:?}");
    }
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let water = water();
    let settings = RpaSettings {
        correction: Correction::Sigma(Parametrisation::Pbe0S1),
        ..RpaSettings::default()
    };
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| water.run(&settings))
    };
    let (one, three) = (run(1), run(3));
    assert_eq!(
        one.rpa_correlation.to_bits(),
        three.rpa_correlation.to_bits()
    );
    assert_eq!(one.correlation.to_bits(), three.correlation.to_bits());
    assert_eq!(
        one.quadrature_spread.to_bits(),
        three.quadrature_spread.to_bits()
    );
}

#[test]
fn refusals() {
    let water = water();
    let ctx = Ctx::new();
    let defaults = RpaSettings::default();
    let energy = water.scf.energy_total;

    // Open shells, by name.
    let open = Reference {
        unpaired: 1,
        ..water.reference(energy)
    };
    match rpa::run(&ctx, water.fit(), open, &defaults) {
        Err(QError::Unsupported { what, .. }) => assert!(what.contains("open-shell")),
        other => panic!("open shell accepted: {other:?}"),
    }

    let invalid = |result: Result<RpaResult, QError>, wanted: &str| match result {
        Err(QError::InvalidInput { field, .. }) => assert_eq!(field, wanted),
        other => panic!("expected {wanted} to be refused: {other:?}"),
    };
    for (settings, field) in [
        (
            RpaSettings {
                frozen_core: Some(5),
                ..defaults.clone()
            },
            "rpa.frozen_core",
        ),
        (
            RpaSettings {
                quadrature: 2,
                ..defaults.clone()
            },
            "rpa.quadrature",
        ),
        (
            RpaSettings {
                scale: 0.0,
                ..defaults.clone()
            },
            "rpa.scale",
        ),
        (
            RpaSettings {
                quadrature_tolerance: Some(f64::NAN),
                ..defaults.clone()
            },
            "rpa.quadrature_tolerance",
        ),
    ] {
        invalid(water.try_run(water.fit(), &settings), field);
    }

    // A reference that is not a gapped ground state: a virtual level below
    // an occupied one.
    let mut energies = water.scf.orbital_energies.clone();
    energies[5] = energies[4] - 0.1;
    let inverted = Reference {
        orbital_energies: &energies,
        ..water.reference(energy)
    };
    invalid(
        rpa::run(&ctx, water.fit(), inverted, &defaults),
        "rpa.reference.orbital_energies",
    );
    let short = Reference {
        orbital_energies: &energies[..10],
        ..water.reference(energy)
    };
    invalid(
        rpa::run(&ctx, water.fit(), short, &defaults),
        "rpa.reference",
    );
    let nothing_occupied = Reference {
        occupied: 0,
        ..water.reference(energy)
    };
    invalid(
        rpa::run(&ctx, water.fit(), nothing_occupied, &defaults),
        "rpa.reference.occupied",
    );
    let not_finite = water.reference(f64::NAN);
    invalid(
        rpa::run(&ctx, water.fit(), not_finite, &defaults),
        "rpa.reference",
    );
    // An interaction over another molecule's basis.
    invalid(
        rpa::run(&ctx, helium().fit(), water.reference(energy), &defaults),
        "rpa.interaction",
    );
    // The reference energy helper checks its own inputs.
    match rpa::hartree_fock_energy(
        &ctx,
        &water.fit(),
        &water.scf.coefficients,
        water.scf.n_occupied,
        &helium().core,
        0.0,
    ) {
        Err(QError::InvalidInput { field, .. }) => assert_eq!(field, "rpa.core_hamiltonian"),
        other => panic!("a mismatched core Hamiltonian was accepted: {other:?}"),
    }
}
