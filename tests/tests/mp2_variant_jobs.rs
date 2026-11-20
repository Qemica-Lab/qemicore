//! Named MP2 variants through the job layer: `method.method` = `SCS-MP2`,
//! `SOS-MP2`, `kappa-MP2`, `sigma2-MP2`.
//!
//! The variants are validated where they live, in `qemicore-corr`
//! (`mp2::variant`). What is held here is the wiring: that each name reaches
//! the library with its published parameters on the reference plain MP2
//! takes, dense and fitted; that the result names the variant and keeps the
//! components before any coefficient; that the calibration of conventional
//! MP2 is not applied; and that what a variant is not wired with is refused.
//!
//! # The references
//!
//! - **Identity.** A spin-component-scaled total is the published
//!   coefficients on the components of the plain MP2 job, which are the
//!   same bits in both results; the reference energy is the plain job's.
//! - **Direct.** A regularised total is the library call on the job's own
//!   converged reference, to the bit.
//! - **Limit.** A regularised variant tends to conventional MP2 as its
//!   strength grows.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::TermKind;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::Mp2Settings;
use qemicore_corr::mp2::{self, Mp2Variant};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692";
const HYDROXYL: &str = "O 0 0 0\nH 0 0 0.97";

fn job(geom: &str, multiplicity: u32, rest: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{},"mult":{multiplicity}}},{rest}}}"#,
        serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn refusal(spec: &JobSpec) -> QError {
    match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was expected to be refused"),
    }
}

fn method(name: &str, basis: &str, extra: &str, engine: &str) -> String {
    format!(r#""method":{{"method":"{name}","basis":"{basis}"{extra}}},"engine":{{{engine}}}"#)
}

/// The job's own reference, converged again through the library.
fn library(variant: Mp2Variant) -> mp2::Mp2Result {
    let mol = qemicore_mol::io::parse(
        WATER,
        qemicore_mol::io::Format::classify(WATER).expect("format"),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    let ctx = Ctx::new();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("scf");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    mp2::run_variant(
        &ctx,
        &eri,
        &scf.coefficients,
        &scf.orbital_energies,
        scf.n_occupied,
        Mp2Settings::default(),
        variant,
    )
    .expect("the variant")
}

/// **The two scaled variants are the published coefficients on plain MP2's
/// components**, on an RHF reference (water) and a UHF one (the hydroxyl
/// radical), dense and fitted. The components and the reference energy are
/// the plain job's to the bit; the level names the variant.
#[test]
fn scaled_variants_are_the_published_coefficients_on_the_plain_components() {
    for (geom, multiplicity, basis, engine) in [
        (WATER, 1, "6-31G", ""),
        (HYDROXYL, 2, "6-31G", ""),
        (WATER, 1, "cc-pVDZ", r#""fock":"df""#),
        (HYDROXYL, 2, "cc-pVDZ", r#""fock":"df""#),
    ] {
        let plain = run(&job(geom, multiplicity, &method("MP2", basis, "", engine)));
        let components = plain.correlation.as_ref().expect("plain block");
        assert!(components.variant.is_none(), "plain MP2 names no variant");
        for (name, c_os, c_ss) in [
            ("SCS-MP2", 6.0_f64 / 5.0, 1.0_f64 / 3.0),
            ("SOS-MP2", 1.3, 0.0),
        ] {
            let label = format!("{name}/{basis}, multiplicity {multiplicity}");
            let result = run(&job(geom, multiplicity, &method(name, basis, "", engine)));
            assert_eq!(result.plan.level, format!("{name}/{basis}"), "{label}");
            assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
            let block = result.correlation.as_ref().expect("block");
            assert_eq!(block.same_spin.to_bits(), components.same_spin.to_bits());
            assert_eq!(
                block.opposite_spin.to_bits(),
                components.opposite_spin.to_bits()
            );
            let variant = block.variant.as_ref().expect("the variant");
            assert_eq!(variant.name, name);
            assert_eq!(variant.opposite_spin_coefficient.to_bits(), c_os.to_bits());
            assert_eq!(variant.same_spin_coefficient.to_bits(), c_ss.to_bits());
            assert!(variant.kappa.is_none() && variant.sigma.is_none());
            assert!(variant.conventional.is_none());
            let expected = c_os * components.opposite_spin + c_ss * components.same_spin;
            let correlation = result.energy.correlation.expect("correlation");
            assert!((correlation - expected).abs() < 1e-14, "{label}");
            assert!((result.energy.total - plain.energy.scf - expected).abs() < 1e-12);
            assert_eq!(
                result
                    .fitting
                    .as_ref()
                    .and_then(|f| f.correlation.as_ref())
                    .is_some(),
                !engine.is_empty(),
                "{label}: the fitted route reports its fit"
            );
            // Conventional MP2's calibration is not transferred: the method
            // term is the library's heuristic on the variant's own total.
            let term = result
                .unc
                .terms
                .iter()
                .find(|t| t.kind == TermKind::Method)
                .expect("a method term");
            assert!(term.calibration.is_none(), "{label}");
            assert!((term.plus - 0.5 * expected.abs()).abs() < 1e-14, "{label}");
            assert!(
                term.source
                    .as_deref()
                    .is_some_and(|s| s.contains("not applied")),
                "{label}"
            );
        }
        // The plain job keeps its calibrated term.
        assert!(
            plain
                .unc
                .terms
                .iter()
                .any(|t| t.kind == TermKind::Method && t.calibration.is_some())
        );
    }
}

/// **The regularised variants are the library's, at the published
/// strengths.** Water in 6-31G: the totals are `mp2::run_variant` on the
/// job's own reference to the bit; the conventional components beside them
/// are the plain MP2 job's; and a large strength recovers conventional MP2.
#[test]
fn regularised_variants_are_the_library_calls_at_the_published_strengths() {
    let plain = run(&job(WATER, 1, &method("MP2", "6-31G", "", "")));
    let components = plain.correlation.as_ref().expect("plain block");
    let plain_total = plain.energy.correlation.expect("correlation");
    for (name, expected) in [
        ("kappa-MP2", Mp2Variant::kappa_recommended()),
        ("sigma2-MP2", Mp2Variant::sigma_squared_recommended()),
    ] {
        let result = run(&job(WATER, 1, &method(name, "6-31G", "", "")));
        let reference = library(expected);
        assert_eq!(result.plan.level, format!("{name}/6-31G"));
        let block = result.correlation.as_ref().expect("block");
        let variant = block.variant.as_ref().expect("the variant");
        assert_eq!(variant.name, name);
        match expected {
            Mp2Variant::Kappa { kappa } => {
                assert_eq!(variant.kappa, Some(kappa));
                assert_eq!(kappa.to_bits(), 1.1_f64.to_bits());
            }
            Mp2Variant::SigmaSquared { sigma } => {
                assert_eq!(variant.sigma, Some(sigma));
                assert_eq!(sigma.to_bits(), 0.4_f64.to_bits());
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            variant.opposite_spin_coefficient.to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(variant.same_spin_coefficient.to_bits(), 1.0_f64.to_bits());
        let correlation = result.energy.correlation.expect("correlation");
        assert_eq!(
            correlation.to_bits(),
            reference.correlation.to_bits(),
            "{name}"
        );
        assert_eq!(block.same_spin.to_bits(), reference.same_spin.to_bits());
        assert_eq!(
            block.opposite_spin.to_bits(),
            reference.opposite_spin.to_bits()
        );
        // The conventional components of the same pair sum are plain MP2's.
        let conventional = variant.conventional.expect("the conventional components");
        assert_eq!(
            conventional.same_spin.to_bits(),
            components.same_spin.to_bits()
        );
        assert_eq!(
            conventional.opposite_spin.to_bits(),
            components.opposite_spin.to_bits()
        );
        // Regularisation damps every pair term: less correlation energy.
        assert!(correlation > plain_total && correlation < 0.0, "{name}");
        eprintln!("water/6-31G {name}: {correlation:.10} against MP2 {plain_total:.10}");
    }
    // The limit of large strength, and a strength of the caller's.
    let strong = run(&job(
        WATER,
        1,
        &method("kappa-MP2", "6-31G", r#","mp2":{"kappa":1e6}"#, ""),
    ));
    let limit = strong.energy.correlation.expect("correlation");
    assert!(
        (limit - plain_total).abs() < 1e-12,
        "{limit} against {plain_total}"
    );
    let chosen = run(&job(
        WATER,
        1,
        &method("sigma2-MP2", "6-31G", r#","mp2":{"sigma":0.7}"#, ""),
    ));
    let reference = library(Mp2Variant::SigmaSquared { sigma: 0.7 });
    assert_eq!(
        chosen.energy.correlation.expect("correlation").to_bits(),
        reference.correlation.to_bits()
    );
    // An open shell runs the unrestricted route.
    let radical = run(&job(HYDROXYL, 2, &method("kappa-MP2", "6-31G", "", "")));
    let plain_radical = run(&job(HYDROXYL, 2, &method("MP2", "6-31G", "", "")));
    let block = radical.correlation.as_ref().expect("block");
    let conventional = block
        .variant
        .as_ref()
        .and_then(|v| v.conventional)
        .expect("conventional");
    let plain_block = plain_radical.correlation.as_ref().expect("block");
    assert_eq!(
        conventional.opposite_spin.to_bits(),
        plain_block.opposite_spin.to_bits()
    );
    assert!(radical.energy.correlation > plain_radical.energy.correlation);
}

/// **The identity is the variant and its strength**: the default and the
/// same number spelled out are one job, another strength is another, a
/// spelling is not, and plain MP2 keeps the document it had.
#[test]
fn the_identity_is_the_variant_and_its_strength() {
    let id = |rest: &str| {
        workflow::plan(&job(WATER, 1, rest), u64::MAX)
            .expect("plan")
            .run_id
    };
    let defaulted = id(&method("kappa-MP2", "6-31G", "", ""));
    assert_eq!(
        defaulted,
        id(&method("kappa-MP2", "6-31G", r#","mp2":{"kappa":1.1}"#, ""))
    );
    assert_eq!(defaulted, id(&method("KAPPA-mp2", "6-31G", "", "")));
    assert_ne!(
        defaulted,
        id(&method(
            "kappa-MP2",
            "6-31G",
            r#","mp2":{"kappa":1.45}"#,
            ""
        ))
    );
    let ids = [
        id(&method("MP2", "6-31G", "", "")),
        id(&method("SCS-MP2", "6-31G", "", "")),
        id(&method("SOS-MP2", "6-31G", "", "")),
        defaulted,
        id(&method("sigma2-MP2", "6-31G", "", "")),
    ];
    for (i, a) in ids.iter().enumerate() {
        for b in &ids[i + 1..] {
            assert_ne!(a, b, "{ids:?}");
        }
    }
    let canonical = workflow::plan(&job(WATER, 1, &method("MP2", "6-31G", "", "")), u64::MAX)
        .expect("plan")
        .spec
        .to_json()
        .expect("json");
    assert!(!canonical.contains("\"mp2\""), "{canonical}");
    assert!(!canonical.contains("dispersion_parameters"));
}

/// **What a variant is not wired with is refused by name**, at the run and
/// at the plan: frozen natural orbitals, a ladder, the contract, a
/// derivative, an environment; and a strength on a method that does not
/// read it.
#[test]
fn what_a_variant_is_not_wired_with_is_refused() {
    for (rest, needle) in [
        (
            method("SCS-MP2", "6-31G", r#","fno_threshold":1e-4"#, ""),
            "method.fno_threshold",
        ),
        (method("SOS-MP2", "cc-pV[DT]Z", "", ""), "ladder"),
        (
            format!(
                r#"{},"task":{{"prop":"gradient"}}"#,
                method("kappa-MP2", "6-31G", "", "")
            ),
            "task.prop",
        ),
        (
            format!(
                r#"{},"task":{{"prop":"optimize"}}"#,
                method("SCS-MP2", "6-31G", "", "")
            ),
            "task.prop",
        ),
        (
            format!(
                r#"{},"task":{{"target":"1 kcal/mol"}}"#,
                method("sigma2-MP2", "6-31G", "", "")
            ),
            "task.target",
        ),
        (
            method("SCS-MP2", "6-31G", r#","solvent":"cpcm""#, ""),
            "method.solvent",
        ),
        (
            method("SCS-MP2", "6-31G", r#","dispersion":"d3bj""#, ""),
            "method.dispersion",
        ),
        (
            method("SCS-MP2", "6-31G", "", r#""cholesky_threshold":1e-6"#),
            "engine.cholesky_threshold",
        ),
    ] {
        let spec = job(WATER, 1, &rest);
        let error = refusal(&spec);
        assert!(
            matches!(&error, QError::Unsupported { what, .. } if what.contains(needle)),
            "{rest}: {error}"
        );
        assert!(
            workflow::plan(&spec, u64::MAX).is_err(),
            "{rest}: the plan refuses too"
        );
    }
    for (rest, field) in [
        (
            method("MP2", "6-31G", r#","mp2":{"kappa":1.1}"#, ""),
            "method.mp2.kappa",
        ),
        (
            method("kappa-MP2", "6-31G", r#","mp2":{"sigma":0.4}"#, ""),
            "method.mp2.sigma",
        ),
        (
            method("RHF", "6-31G", r#","mp2":{"sigma":0.4}"#, ""),
            "method.mp2.sigma",
        ),
        (
            method("kappa-MP2", "6-31G", r#","mp2":{"kappa":-1.0}"#, ""),
            "method.mp2",
        ),
    ] {
        let error = refusal(&job(WATER, 1, &rest));
        assert!(
            matches!(&error, QError::InvalidInput { field: f, .. } if f == field),
            "{rest}: {error}"
        );
    }
}
