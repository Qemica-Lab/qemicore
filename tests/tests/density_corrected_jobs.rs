//! Density-corrected DFT (`method.density = "hf"`) and the density
//! sensitivity (`method.density_sensitivity`), through the job layer.
//!
//! - **The library, to the bit.** A job is Hartree–Fock converged with the
//!   job's own settings, one exchange build on its density over the dense
//!   integrals, the functional's quadrature on the job's grid and
//!   [`qemicore_dft::density_corrected::energy_on_density`], composed here
//!   the same way: restricted and unrestricted, pure and hybrid; and with
//!   the sensitivity, SVWN converged on the same grid and the published
//!   classification.
//! - **PySCF.** Water in 6-31G on the Hartree–Fock and SVWN densities, the
//!   reference of the library's own test
//!   (`crates/qemicore-dft/tests/density_corrected.rs`).
//! - **Dispersion** is added afterwards, to the functional's energy.
//! - **Identity.** A job that names no density, or `"self-consistent"`, is
//!   the document it was.
//! - **Refusals.** Everything but the single-point energy, by name.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, DensityCorrectedInfo, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::density_corrected::{
    SENSITIVITY_CUTOFF_KCAL_PER_MOL, Source, classify, energy_on_density, exact_exchange_energy,
};
use qemicore_dft::dispersion::d3::Derivatives;
use qemicore_dft::dispersion::d4;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::functional::r2scan::R2scan;
use qemicore_ints::two_electron::build_jk;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_tensor::dense::Matrix;

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const OH: &str = "O 0 0 0\nH 0 0 0.97";
const BOHR: f64 = 0.529_177_210_903;

fn job(geom: &str, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A Kohn–Sham job in STO-3G with extra members of `method`.
fn ks(geom: &str, mult: u32, method: &str, functional: &str, extra: &str) -> JobSpec {
    job(
        geom,
        mult,
        &format!(
            r#""method":{{"method":"{method}","functional":"{functional}","basis":"STO-3G"{extra}}}"#
        ),
    )
}

const HF_DENSITY: &str = r#","density":"hf""#;
const WITH_SENSITIVITY: &str = r#","density":"hf","density_sensitivity":true"#;

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

fn refusals(spec: &JobSpec) -> [QError; 3] {
    [
        refusal(workflow::execute(&Ctx::new(), spec)),
        workflow::plan(spec, u64::MAX).expect_err("plan"),
        workflow::settings::canonical_spec(spec).expect_err("canonical"),
    ]
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> serde_json::Value {
    serde_json::to_value(workflow::settings::canonical_spec(spec).expect("canonical"))
        .expect("json")
}

fn molecule(spec: &JobSpec) -> Molecule {
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult).expect("mol")
}

fn block(result: &CalcResult) -> &DensityCorrectedInfo {
    result
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.density_corrected.as_ref())
        .expect("the density-corrected block")
}

/// What the library returns for a job, composed here.
struct Direct {
    hf: f64,
    on_hf: f64,
    xc: f64,
    exact_exchange: f64,
    lda: f64,
    on_lda: f64,
}

fn exchange(ctx: &Ctx, alpha: &Matrix<f64>, beta: Option<&Matrix<f64>>, eri: &[f64]) -> f64 {
    let (_, k_alpha) = build_jk(ctx, alpha, eri).expect("exchange");
    match beta {
        None => exact_exchange_energy(alpha, &k_alpha, alpha, &k_alpha),
        Some(beta) => {
            let (_, k_beta) = build_jk(ctx, beta, eri).expect("exchange");
            exact_exchange_energy(alpha, &k_alpha, beta, &k_beta)
        }
    }
    .expect("exchange energy")
}

/// The library's recipe on the job's own resolved settings and grid.
fn direct(spec: &JobSpec, functional: Box<dyn Functional>) -> Direct {
    let ctx = Ctx::new();
    let resolved = workflow::resolve(spec).expect("resolve");
    let grid = resolved.grid.expect("a functional has a grid");
    let mol = molecule(spec);
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let target = XcContribution::new(&ctx, &mol, &basis, functional, grid).expect("quadrature");
    let lda_term = XcContribution::new(&ctx, &mol, &basis, Box::new(Svwn), grid).expect("lda");
    let mut lda_settings = ScfSettings {
        keep_integrals: false,
        ..resolved.scf
    };
    lda_settings.stability.mode = StabilityMode::Off;
    let keep = ScfSettings {
        keep_integrals: true,
        ..resolved.scf
    };
    if spec.mol.mult == 1 {
        let hf = rhf::run(&ctx, &mol, &basis, &engine, keep).expect("rhf");
        let half = hf.density.axpy(-0.5, &hf.density).expect("half");
        let exact = exchange(&ctx, &half, None, &eri);
        let on_hf = energy_on_density(
            &ctx,
            &target,
            &Source::hartree_fock(hf.energy_total),
            &half,
            &half,
            Some(exact),
        )
        .expect("on the HF density");
        let lda = rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            lda_settings,
            Some(&lda_term as &dyn FockContribution),
        )
        .expect("lda");
        let lda_half = lda.density.axpy(-0.5, &lda.density).expect("half");
        let on_lda = energy_on_density(
            &ctx,
            &target,
            &Source::kohn_sham(lda.energy_total, &lda_term),
            &lda_half,
            &lda_half,
            Some(exchange(&ctx, &lda_half, None, &eri)),
        )
        .expect("on the LDA density");
        Direct {
            hf: hf.energy_total,
            on_hf: on_hf.total,
            xc: on_hf.xc,
            exact_exchange: exact,
            lda: lda.energy_total,
            on_lda: on_lda.total,
        }
    } else {
        let hf = uhf::run(&ctx, &mol, &basis, &engine, keep).expect("uhf");
        let exact = exchange(&ctx, &hf.alpha.density, Some(&hf.beta.density), &eri);
        let on_hf = energy_on_density(
            &ctx,
            &target,
            &Source::hartree_fock(hf.energy_total),
            &hf.alpha.density,
            &hf.beta.density,
            Some(exact),
        )
        .expect("on the UHF density");
        let lda = uhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            lda_settings,
            Some(&lda_term as &dyn FockContribution),
        )
        .expect("lda");
        let on_lda = energy_on_density(
            &ctx,
            &target,
            &Source::kohn_sham(lda.energy_total, &lda_term),
            &lda.alpha.density,
            &lda.beta.density,
            Some(exchange(
                &ctx,
                &lda.alpha.density,
                Some(&lda.beta.density),
                &eri,
            )),
        )
        .expect("on the LDA density");
        Direct {
            hf: hf.energy_total,
            on_hf: on_hf.total,
            xc: on_hf.xc,
            exact_exchange: exact,
            lda: lda.energy_total,
            on_lda: on_lda.total,
        }
    }
}

/// The job's block and energies against the library's recipe, to the bit.
fn assert_is_direct(label: &str, result: &CalcResult, found: &Direct, sensitivity: bool) {
    let info = block(result);
    assert_eq!(info.density, "hf", "{label}");
    assert_eq!(result.energy.scf.to_bits(), found.hf.to_bits(), "{label}");
    assert_eq!(info.energy_hf.to_bits(), found.hf.to_bits(), "{label}");
    assert_eq!(
        info.energy_on_hf_density.to_bits(),
        found.on_hf.to_bits(),
        "{label}: {} against {}",
        info.energy_on_hf_density,
        found.on_hf
    );
    assert_eq!(info.xc_energy.to_bits(), found.xc.to_bits(), "{label}");
    assert_eq!(
        info.exact_exchange_energy.to_bits(),
        found.exact_exchange.to_bits(),
        "{label}"
    );
    assert!(info.statement.contains("not variational"), "{label}");
    match (&info.sensitivity, sensitivity) {
        (None, false) => {}
        (Some(listed), true) => {
            let expected = classify(found.on_lda, found.on_hf).expect("sensitivity");
            assert_eq!(listed.energy_lda.to_bits(), found.lda.to_bits(), "{label}");
            assert_eq!(
                listed.energy_on_lda_density.to_bits(),
                found.on_lda.to_bits(),
                "{label}"
            );
            assert_eq!(
                listed.sensitivity_kcal_per_mol.to_bits(),
                expected.kcal_per_mol.to_bits(),
                "{label}"
            );
            assert_eq!(listed.sensitive, expected.sensitive, "{label}");
            assert_eq!(listed.cutoff_kcal_per_mol, SENSITIVITY_CUTOFF_KCAL_PER_MOL);
            assert_eq!(SENSITIVITY_CUTOFF_KCAL_PER_MOL, 2.0);
            println!(
                "{label}: E[n_HF] {:.8}, E[n_LDA] {:.8}, S = {:.4} kcal/mol ({})",
                found.on_hf,
                found.on_lda,
                listed.sensitivity_kcal_per_mol,
                if listed.sensitive {
                    "sensitive"
                } else {
                    "not sensitive"
                }
            );
        }
        other => panic!("{label}: {:?}", other.0),
    }
    // What is not estimated is named in the budget.
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|omission| omission.contains("Hartree-Fock density")),
        "{label}: {:?}",
        result.unc.omitted
    );
}

/// **A restricted job is the library's recipe, to the bit**, for a pure
/// functional and for a hybrid, with and without the sensitivity.
#[test]
fn a_restricted_job_is_the_library_recipe_to_the_bit() {
    for (name, functional, exact) in [
        ("PBE", Box::new(Pbe) as Box<dyn Functional>, 0.0),
        ("PBE0", Box::new(Pbe0), 0.25),
    ] {
        let spec = ks(WATER, 1, "RHF", name, WITH_SENSITIVITY);
        let result = run(&spec);
        let found = direct(&spec, functional);
        assert_eq!(result.plan.level, format!("HF-{name}/STO-3G"));
        assert_eq!(
            result.energy.total.to_bits(),
            found.on_hf.to_bits(),
            "{name}"
        );
        assert_is_direct(name, &result, &found, true);
        let info = block(&result);
        assert_eq!(info.functional, name);
        assert_eq!(info.exact_exchange_fraction, exact, "{name}");
        assert!((info.grid_electrons - 10.0).abs() < 1e-4, "{name}");
        // The functional on the Hartree-Fock density is neither energy the
        // self-consistent jobs report, and lies above the functional's own
        // minimum.
        let own = run(&ks(WATER, 1, "RHF", name, ""));
        assert!(
            own.diag
                .mean_field
                .as_ref()
                .is_none_or(|m| m.density_corrected.is_none())
        );
        assert!(result.energy.total > own.energy.total, "{name}");
        assert!(result.energy.total - own.energy.total < 2e-2, "{name}");
        assert_ne!(result.energy.total, result.energy.scf, "{name}");
        // Without the sensitivity the same energy, and no LDA cycle.
        let alone = run(&ks(WATER, 1, "RHF", name, HF_DENSITY));
        assert_eq!(alone.energy.total.to_bits(), result.energy.total.to_bits());
        assert_is_direct(name, &alone, &found, false);
        let report = qemicore::common::report::markdown::render(&result).expect("report");
        assert!(report.contains("Density-corrected DFT"), "{report}");
        assert!(report.contains("Density sensitivity"), "{report}");
    }
}

/// **An unrestricted job likewise**: the hydroxyl radical on its UHF
/// density, a hybrid, with the sensitivity from unrestricted SVWN.
#[test]
fn an_unrestricted_job_is_the_library_recipe_to_the_bit() {
    let spec = ks(OH, 2, "UHF", "PBE0", WITH_SENSITIVITY);
    let result = run(&spec);
    let found = direct(&spec, Box::new(Pbe0));
    assert_eq!(result.plan.level, "HF-PBE0/STO-3G");
    assert_eq!(result.energy.total.to_bits(), found.on_hf.to_bits());
    assert_is_direct("OH PBE0", &result, &found, true);
    assert!((block(&result).grid_electrons - 9.0).abs() < 1e-4);
}

/// **A meta-GGA keeps its grid floor, and dispersion is added to the
/// functional's energy afterwards**: r²SCAN-D4 on the Hartree–Fock density.
#[test]
fn a_meta_gga_keeps_its_floor_and_dispersion_is_added_afterwards() {
    let spec = ks(
        WATER,
        1,
        "RHF",
        "r2SCAN",
        r#","density":"hf","dispersion":"d4""#,
    );
    let result = run(&spec);
    let bare = ks(WATER, 1, "RHF", "r2SCAN", HF_DENSITY);
    let found = direct(&bare, Box::new(R2scan));
    assert_eq!(result.plan.level, "HF-r2SCAN+D4/STO-3G");
    let info = block(&result);
    assert_eq!((info.grid.radial, info.grid.angular_degree), (150, 29));
    assert_eq!(info.grid.floor, Some((150, 29)));
    assert_eq!(info.energy_on_hf_density.to_bits(), found.on_hf.to_bits());
    let row = d4::parameters_for_functional("r2SCAN").expect("row");
    let dispersion = d4::run(
        &Ctx::new(),
        &molecule(&spec).atoms,
        0,
        &row,
        d4::default_cutoffs(),
        Derivatives::Energy,
    )
    .expect("d4");
    assert_eq!(
        result.energy.total.to_bits(),
        dispersion
            .add_to_energy(found.on_hf)
            .expect("sum")
            .to_bits()
    );
    assert_eq!(
        result.dispersion.as_ref().expect("block").energy.to_bits(),
        dispersion.energy.to_bits()
    );
    // A grid below the floor is refused as on the self-consistent job.
    let coarse = job(
        WATER,
        1,
        r#""method":{"method":"RHF","functional":"r2SCAN","basis":"STO-3G","density":"hf"},"engine":{"grid":{"preset":"fine"}}"#,
    );
    let error = refusal(workflow::execute(&Ctx::new(), &coarse));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("engine.grid"), "{error}");
}

/// **PySCF**: water in 6-31G, PBE and PBE0 on the Hartree–Fock and the SVWN
/// densities, the reference of the library's own test (PySCF 2.13.0,
/// `energy_tot(dm=…)`, unpruned (200, 1454) grid).
#[test]
fn the_energies_on_both_densities_agree_with_pyscf() {
    // Bohr, as the reference was generated.
    let geom = format!(
        "O 0 0 {:.15}\nH 0 {:.15} {:.15}\nH 0 {:.15} {:.15}",
        0.221_103_6 * BOHR,
        1.430_522_5 * BOHR,
        -0.882_525_7 * BOHR,
        -1.430_522_5 * BOHR,
        -0.882_525_7 * BOHR
    );
    for (name, on_hf, on_lda) in [
        ("PBE", -76.295_025_463_664, -76.297_261_907_957),
        ("PBE0", -76.299_526_433_650, -76.300_008_642_910),
    ] {
        let spec = job(
            &geom,
            1,
            &format!(
                r#""method":{{"method":"RHF","functional":"{name}","basis":"6-31G","density":"hf","density_sensitivity":true}},"engine":{{"grid":{{"radial":150,"angular_degree":41}}}}"#
            ),
        );
        let result = run(&spec);
        let info = block(&result);
        let sensitivity = info.sensitivity.as_ref().expect("sensitivity");
        println!(
            "{name}: on HF {:.9} ({:+.1e} from PySCF), on LDA {:.9} ({:+.1e}), S {:.4} kcal/mol",
            result.energy.total,
            result.energy.total - on_hf,
            sensitivity.energy_on_lda_density,
            sensitivity.energy_on_lda_density - on_lda,
            sensitivity.sensitivity_kcal_per_mol
        );
        assert!((result.energy.total - on_hf).abs() < 2e-6, "{name}");
        assert!(
            (sensitivity.energy_on_lda_density - on_lda).abs() < 2e-6,
            "{name}"
        );
        let reference = classify(on_lda, on_hf).expect("sensitivity");
        assert!(
            (sensitivity.sensitivity_kcal_per_mol - reference.kcal_per_mol).abs() < 5e-3,
            "{name}"
        );
        // Water at equilibrium is the textbook density-insensitive case.
        assert!(!sensitivity.sensitive, "{name}");
    }
}

/// **Identity.** A job that names no density, or the self-consistent one,
/// is the document it was; the Hartree–Fock density and the sensitivity are
/// each in the identity.
#[test]
fn an_absent_density_keeps_the_identity() {
    let plain = ks(WATER, 1, "RHF", "PBE", "");
    let document = canonical(&plain);
    for absent in ["density", "density_sensitivity"] {
        assert!(document["method"].get(absent).is_none(), "{absent}");
    }
    assert_eq!(
        id(&plain),
        id(&ks(
            WATER,
            1,
            "RHF",
            "PBE",
            r#","density":"self-consistent""#
        ))
    );
    assert_eq!(
        id(&plain),
        id(&ks(
            WATER,
            1,
            "RHF",
            "PBE",
            r#","density":"Self-Consistent""#
        ))
    );
    // A Hartree-Fock job gains no key either.
    let hf = job(WATER, 1, r#""method":{"method":"RHF","basis":"STO-3G"}"#);
    assert!(canonical(&hf)["method"].get("density").is_none());

    let corrected = ks(WATER, 1, "RHF", "PBE", HF_DENSITY);
    let sensitive = ks(WATER, 1, "RHF", "PBE", WITH_SENSITIVITY);
    assert_ne!(id(&plain), id(&corrected));
    assert_ne!(id(&corrected), id(&sensitive));
    assert_ne!(id(&corrected), id(&hf));
    assert_eq!(
        id(&corrected),
        id(&ks(
            WATER,
            1,
            "RHF",
            "PBE",
            r#","density":"HF","density_sensitivity":false"#
        ))
    );
    let written = canonical(&sensitive);
    assert_eq!(written["method"]["density"], "hf");
    assert_eq!(written["method"]["density_sensitivity"], true);
    assert_eq!(written["engine"]["fock"], "dense");
    assert!(
        canonical(&corrected)["method"]
            .get("density_sensitivity")
            .is_none()
    );
    // A canonical document resolves to itself.
    let again: JobSpec = serde_json::from_value(written).expect("document");
    assert_eq!(id(&again), id(&sensitive));
}

/// **Refusals, by name, from every entry point.**
#[test]
fn everything_but_the_single_point_energy_is_refused_by_name() {
    for (body, code, needle) in [
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"prop":"gradient"}"#,
            "UNSUPPORTED",
            "task.prop",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"prop":"optimize"}"#,
            "UNSUPPORTED",
            "task.prop",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"prop":"frequencies"}"#,
            "UNSUPPORTED",
            "task.prop",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"prop":"polarizability"}"#,
            "UNSUPPORTED",
            "task.prop",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"prop":"dipole"}"#,
            "UNSUPPORTED",
            "task.prop",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"prop":"excitations","excitations":{"roots":2}}"#,
            "UNSUPPORTED",
            "task.prop",
        ),
        (
            r#""method":{"functional":"wB97M-V","basis":"STO-3G","density":"hf"}"#,
            "UNSUPPORTED",
            "range-separated",
        ),
        (
            r#""method":{"functional":"B2PLYP","basis":"STO-3G","density":"hf"}"#,
            "UNSUPPORTED",
            "double hybrid",
        ),
        (
            r#""method":{"method":"ROHF","functional":"PBE","basis":"STO-3G","density":"hf"}"#,
            "UNSUPPORTED",
            "method.method",
        ),
        (
            r#""method":{"method":"X2C-RKS","functional":"PBE","basis":"STO-3G","density":"hf"}"#,
            "UNSUPPORTED",
            "method.method",
        ),
        (
            r#""method":{"method":"ECP-HF","functional":"PBE","basis":"STO-3G","density":"hf"}"#,
            "UNSUPPORTED",
            "method.method",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf","solvent":"water"}"#,
            "UNSUPPORTED",
            "method.solvent",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"engine":{"fock":"df"}"#,
            "UNSUPPORTED",
            "engine.fock",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"engine":{"fock":"direct"}"#,
            "UNSUPPORTED",
            "engine.fock",
        ),
        (
            r#""method":{"functional":"PBE","basis":"cc-pV[DT]Z","density":"hf"}"#,
            "UNSUPPORTED",
            "basis-set ladder",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"target":"1 kcal/mol"}"#,
            "UNSUPPORTED",
            "task.target",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"hf"},"task":{"molden":true}"#,
            "UNSUPPORTED",
            "task.molden",
        ),
        (
            r#""method":{"basis":"STO-3G","density":"hf","xc":{"exact":0.25,"terms":[[0.75,"pbe_x"],[1.0,"pbe_c"]]}}"#,
            "UNSUPPORTED",
            "method.xc",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density":"lda"}"#,
            "INVALID_INPUT",
            "method.density",
        ),
        (
            r#""method":{"functional":"PBE","basis":"STO-3G","density_sensitivity":true}"#,
            "INVALID_INPUT",
            "method.density_sensitivity",
        ),
        (
            r#""method":{"basis":"STO-3G","density":"hf"}"#,
            "INVALID_INPUT",
            "method.density",
        ),
        (
            r#""method":{"method":"MP2","basis":"STO-3G","density":"hf"}"#,
            "INVALID_INPUT",
            "method.density",
        ),
    ] {
        for error in refusals(&job(WATER, 1, body)) {
            assert_eq!(error.code(), code, "{body}: {error}");
            assert!(error.to_string().contains(needle), "{body}: {error}");
        }
    }
    // A cell job, by its own door.
    let cell = JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": "H\n1.0\n3.7 0 0\n0 3.7 0\n0 0 3.7\nH\n1\nDirect\n0.5 0.5 0.5\n", "format": "poscar"},
            "method": {"method": "PW-DFT", "functional": "PBE", "density": "hf"},
            "cell": {"periodic": [true, true, true], "plane_wave": {
                "cutoff_ha": 4.0, "kmesh": {"divisions": [1, 1, 1]},
                "spin": {"polarised": true, "fixed_moment": 1.0},
                "allow_low_cutoff": true, "extra_bands": 1
            }}
        })
        .to_string(),
    )
    .expect("cell job");
    let error = refusal(workflow::execute(&Ctx::new(), &cell));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("method.density"), "{error}");
    // The capabilities document states the route and its limits.
    let document = workflow::capabilities_document().expect("capabilities");
    let caps = &document["density_corrected"];
    assert_eq!(
        caps["density"]["values"],
        serde_json::json!(["self-consistent", "hf"])
    );
    assert_eq!(caps["density_sensitivity"]["cutoff_kcal_per_mol"], 2.0);
    assert!(
        caps["refused"]
            .as_str()
            .expect("refused")
            .contains("not variational")
    );
}
