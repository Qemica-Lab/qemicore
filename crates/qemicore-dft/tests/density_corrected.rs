//! Density-corrected DFT: a functional's energy on the Hartree–Fock and LDA
//! densities, and the density sensitivity formed from the two.
//!
//! `qemicore_dft::density_corrected` builds no integral: it moves between
//! energy expressions that share everything but their exchange-correlation
//! term and their fraction of exact exchange. What has to be shown is that
//! the number it returns *is* the functional's energy on that density, and
//! the oracle is a program that evaluates it the long way: PySCF's
//! `energy_tot(dm=…)` with the Hartree–Fock and the self-consistent LDA
//! density matrices (PySCF 2.13.0, libxc 7.0.0, unpruned (200, 1454) grid,
//! generated once — `r2scan_scf/README.md`; no test runs Python).
//!
//! Water and its cation in 6-31G: about twenty seconds in a debug build.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::density_corrected::{
    OnDensity, SENSITIVITY_CUTOFF_KCAL_PER_MOL, Source, classify, energy_on_density,
    exact_exchange_energy,
};
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::functional::r2scan::{MINIMUM_RADIAL, R2scan, R2scan0};
use qemicore_dft::grid::GridSettings;
use qemicore_ints::MdEngine;
use qemicore_ints::two_electron::build_jk;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::uhf;
use qemicore_tensor::dense::Matrix;

/// Water, in Bohr: the geometry of the PySCF reference.
fn water(charge: i32) -> Molecule {
    Molecule::new(
        [
            ("O", [0.0, 0.0, 0.221_103_6]),
            ("H", [0.0, 1.430_522_5, -0.882_525_7]),
            ("H", [0.0, -1.430_522_5, -0.882_525_7]),
        ]
        .into_iter()
        .map(|(symbol, r): (&str, [f64; 3])| {
            Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom")
        })
        .collect(),
        charge,
        if charge == 0 { 1 } else { 2 },
    )
    .expect("molecule")
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

/// One grid for every functional here: r²SCAN's radial floor at the fine
/// level's angular degree.
fn grid() -> GridSettings {
    GridSettings {
        radial: MINIMUM_RADIAL,
        angular_degree: 41,
        prune: true,
    }
}

fn term(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    functional: Box<dyn Functional>,
) -> XcContribution {
    XcContribution::new(ctx, mol, basis, functional, grid()).expect("contribution")
}

fn functional(name: &str) -> Box<dyn Functional> {
    match name {
        "PBE" => Box::new(Pbe),
        "PBE0" => Box::new(Pbe0),
        "r2SCAN" => Box::new(R2scan),
        "r2SCAN0" => Box::new(R2scan0),
        other => panic!("no such functional here: {other}"),
    }
}

/// PySCF, water/6-31G: (functional, self-consistent, on the HF density, on
/// the SVWN5 density), Hartree.
const PYSCF_WATER: [(&str, f64, f64, f64); 4] = [
    (
        "PBE",
        -76.297_968_114_394,
        -76.295_025_463_664,
        -76.297_261_907_957,
    ),
    (
        "PBE0",
        -76.300_980_356_373,
        -76.299_526_433_650,
        -76.300_008_642_910,
    ),
    (
        "r2SCAN",
        -76.342_672_721_384,
        -76.341_030_339_088,
        -76.341_669_424_340,
    ),
    (
        "r2SCAN0",
        -76.332_394_036_088,
        -76.331_485_701_929,
        -76.330_983_325_435,
    ),
];

/// PySCF, water cation/6-31G, UHF and unrestricted SVWN5 densities.
const PYSCF_CATION: [(&str, f64, f64); 2] = [
    ("PBE", -75.839_127_373_756, -75.841_600_844_192),
    ("r2SCAN0", -75.880_145_849_795, -75.879_892_948_477),
];

/// Agreement with PySCF's energies on a fixed density: both quadratures are
/// converged well below a microhartree and nothing else differs. Measured:
/// `1.7e-7` Hartree at worst for water, `5.1e-7` for the cation.
const TOLERANCE: f64 = 2e-6;

/// Closed-shell water: every functional's energy on the Hartree–Fock density
/// and on the LDA density is PySCF's, and so is the density sensitivity.
///
/// The exact-exchange energy of each density comes from one exchange build
/// on the integrals the Hartree–Fock run kept. The pure functionals need it
/// for the Hartree–Fock density only (the LDA source has no exact exchange
/// either); the hybrids need it for both.
#[test]
fn water_on_the_hartree_fock_and_lda_densities_is_pyscfs() {
    let ctx = Ctx::new();
    let mol = water(0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();

    let mut keep = settings();
    keep.keep_integrals = true;
    let hf = rhf::run(&ctx, &mol, &basis, &engine, keep).expect("rhf");
    let eri = hf.eri.as_ref().expect("integrals kept");
    let hf_half = hf.density.axpy(-0.5, &hf.density).expect("half");

    let lda_term = term(&ctx, &mol, &basis, Box::new(Svwn));
    let lda = rhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&lda_term)).expect("lda");
    let lda_half = lda.density.axpy(-0.5, &lda.density).expect("half");

    let exchange = |half: &Matrix<f64>| {
        let (_, k) = build_jk(&ctx, half, eri).expect("exchange");
        exact_exchange_energy(half, &k, half, &k).expect("exchange energy")
    };
    let (hf_exchange, lda_exchange) = (exchange(&hf_half), exchange(&lda_half));
    println!("E_x^exact: HF density {hf_exchange:.8}, LDA density {lda_exchange:.8}");

    for (name, self_consistent, on_hf_reference, on_lda_reference) in PYSCF_WATER {
        let target = term(&ctx, &mol, &basis, functional(name));
        let on_hf = energy_on_density(
            &ctx,
            &target,
            &Source::hartree_fock(hf.energy_total),
            &hf_half,
            &hf_half,
            Some(hf_exchange),
        )
        .expect("on the HF density");
        let on_lda = energy_on_density(
            &ctx,
            &target,
            &Source::kohn_sham(lda.energy_total, &lda_term),
            &lda_half,
            &lda_half,
            Some(lda_exchange),
        )
        .expect("on the LDA density");
        let sensitivity = classify(on_lda.total, on_hf.total).expect("sensitivity");
        let reference = classify(on_lda_reference, on_hf_reference).expect("sensitivity");
        println!(
            "{name}: on HF {:.8} ({:+.1e} from PySCF), on LDA {:.8} ({:+.1e}), S {:.4} kcal/mol \
             (PySCF {:.4})",
            on_hf.total,
            on_hf.total - on_hf_reference,
            on_lda.total,
            on_lda.total - on_lda_reference,
            sensitivity.kcal_per_mol,
            reference.kcal_per_mol
        );
        assert!((on_hf.total - on_hf_reference).abs() < TOLERANCE, "{name}");
        assert!(
            (on_lda.total - on_lda_reference).abs() < TOLERANCE,
            "{name}"
        );
        assert!((sensitivity.kcal_per_mol - reference.kcal_per_mol).abs() < 5e-3);
        // Water at equilibrium is the textbook density-insensitive case.
        assert!(sensitivity.kcal_per_mol < SENSITIVITY_CUTOFF_KCAL_PER_MOL);
        assert!(!sensitivity.sensitive);
        // A functional's energy on any density but its own lies above its
        // self-consistent minimum.
        assert!(on_hf.total > self_consistent && on_lda.total > self_consistent);

        // The parts are what they say they are.
        let OnDensity {
            xc,
            source_xc,
            exact_fraction,
            source_exact_fraction,
            exact_exchange_shift,
            total,
        } = on_hf;
        assert_eq!(source_xc.to_bits(), 0.0_f64.to_bits());
        assert_eq!(source_exact_fraction.to_bits(), 1.0_f64.to_bits());
        assert!((exact_exchange_shift - (exact_fraction - 1.0) * hf_exchange).abs() < 1e-14);
        assert!((total - (hf.energy_total + xc + exact_exchange_shift)).abs() < 1e-12);
    }

    // A pure functional on a pure functional's density needs no exchange
    // energy at all, and says so by not asking.
    let pbe = term(&ctx, &mol, &basis, Box::new(Pbe));
    let source = Source::kohn_sham(lda.energy_total, &lda_term);
    let without = energy_on_density(&ctx, &pbe, &source, &lda_half, &lda_half, None)
        .expect("no exchange needed");
    assert_eq!(without.exact_exchange_shift.to_bits(), 0.0_f64.to_bits());
    assert!((without.total - PYSCF_WATER[0].3).abs() < TOLERANCE);

    // The source's own functional on its own density is the source's energy.
    let itself =
        energy_on_density(&ctx, &lda_term, &source, &lda_half, &lda_half, None).expect("identity");
    assert!((itself.total - lda.energy_total).abs() < 1e-12);

    // Moving between different exact-exchange fractions without the exchange
    // energy is refused, by name.
    for source in [Source::hartree_fock(hf.energy_total), source] {
        let hybrid = term(&ctx, &mol, &basis, Box::new(R2scan0));
        let error = energy_on_density(&ctx, &hybrid, &source, &hf_half, &hf_half, None)
            .expect_err("the exchange energy is needed");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("r2SCAN0"), "{error}");
    }
}

/// The unrestricted route: the water cation on its UHF and unrestricted LDA
/// densities, a GGA and a meta-GGA hybrid.
#[test]
fn the_water_cation_on_the_uhf_and_lda_densities_is_pyscfs() {
    let ctx = Ctx::new();
    let basis_molecule = water(0);
    let mol = water(1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();

    // The integrals depend on the basis and the geometry only: the neutral
    // molecule's restricted run is the cheapest way to have them kept.
    let mut keep = settings();
    keep.keep_integrals = true;
    let neutral = rhf::run(&ctx, &basis_molecule, &basis, &engine, keep).expect("rhf");
    let eri = neutral.eri.as_ref().expect("integrals kept");
    let exchange = |alpha: &Matrix<f64>, beta: &Matrix<f64>| {
        let (_, k_alpha) = build_jk(&ctx, alpha, eri).expect("exchange");
        let (_, k_beta) = build_jk(&ctx, beta, eri).expect("exchange");
        exact_exchange_energy(alpha, &k_alpha, beta, &k_beta).expect("exchange energy")
    };

    let hf = uhf::run(&ctx, &mol, &basis, &engine, settings()).expect("uhf");
    let lda_term = term(&ctx, &mol, &basis, Box::new(Svwn));
    let lda = uhf::run_with(&ctx, &mol, &basis, &engine, settings(), Some(&lda_term)).expect("lda");

    for (name, on_hf_reference, on_lda_reference) in PYSCF_CATION {
        let target = term(&ctx, &mol, &basis, functional(name));
        let on_hf = energy_on_density(
            &ctx,
            &target,
            &Source::hartree_fock(hf.energy_total),
            &hf.alpha.density,
            &hf.beta.density,
            Some(exchange(&hf.alpha.density, &hf.beta.density)),
        )
        .expect("on the UHF density");
        let on_lda = energy_on_density(
            &ctx,
            &target,
            &Source::kohn_sham(lda.energy_total, &lda_term),
            &lda.alpha.density,
            &lda.beta.density,
            Some(exchange(&lda.alpha.density, &lda.beta.density)),
        )
        .expect("on the LDA density");
        let sensitivity = classify(on_lda.total, on_hf.total).expect("sensitivity");
        println!(
            "cation {name}: on UHF {:.8} ({:+.1e} from PySCF), on LDA {:.8} ({:+.1e}), S {:.4} \
             kcal/mol",
            on_hf.total,
            on_hf.total - on_hf_reference,
            on_lda.total,
            on_lda.total - on_lda_reference,
            sensitivity.kcal_per_mol
        );
        assert!((on_hf.total - on_hf_reference).abs() < TOLERANCE, "{name}");
        assert!(
            (on_lda.total - on_lda_reference).abs() < TOLERANCE,
            "{name}"
        );
    }
}
