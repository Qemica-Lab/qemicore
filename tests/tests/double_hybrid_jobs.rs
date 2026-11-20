//! Double-hybrid functionals through the job layer (`method.functional`
//! naming a definition of `qemicore_dft::functional::double_hybrid`).
//!
//! The pieces are validated where they live: the definitions and their
//! mixtures in `qemicore-dft`, the scaled second-order energy in
//! `qemicore-corr`, the dispersion models in `qemicore-dft`. What is held
//! here is the driver.
//!
//! # The references
//!
//! - **Identity.** The job's total is `E_KS(mixture) + c_O E_OS + c_S E_SS +
//!   E_disp`, assembled in the test from public pieces the driver does not
//!   share: a Kohn–Sham job on the same mixture written out as `method.xc`,
//!   the definition's coefficients, the job's own unscaled components, and
//!   the dispersion library called directly with the definition's
//!   parameters.
//! - **External.** `tests/fixtures/double-hybrid/pyscf-reference.json`:
//!   PySCF 2.13.0 on its level-9 grid, each functional's self-consistent
//!   step as an explicit xc string and the spin components from explicit
//!   sums over `(ia|jb)` on the Kohn–Sham orbitals (see the README beside
//!   it). Water and the hydroxyl radical in 6-31G; a Hartree–Fock energy
//!   per system confirms both programs hold the same basis and geometry.
//!   The fixture carries no dispersion term (the PySCF installation has
//!   neither dftd3 nor dftd4), so the comparison is of the Kohn–Sham
//!   energy, the two components and their scaled sum.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_dft::dispersion::d3::{self, Cutoffs, Derivatives};
use qemicore_dft::dispersion::d4;
use qemicore_dft::functional::double_hybrid::{DispersionModel, DoubleHybrid};
use qemicore_mol::Molecule;
use serde_json::Value;

const REFERENCE: &str = include_str!("../fixtures/double-hybrid/pyscf-reference.json");

/// The quadrature the comparison with the fixture runs on: finer than the
/// `fine` preset, unpruned, so that what is left is the difference between
/// two converged grids.
const GRID: &str = r#""grid":{"radial":120,"angular_degree":41,"prune":false}"#;

/// Agreement asked of the Kohn–Sham energy against PySCF's level-9 grid.
const SCF_TOLERANCE: f64 = 1e-6;

/// Agreement asked of each second-order component.
const COMPONENT_TOLERANCE: f64 = 1e-7;

fn reference() -> Value {
    serde_json::from_str(REFERENCE).expect("the fixture parses")
}

fn geometry(system: &Value) -> String {
    system["geometry_angstrom"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let xyz = atom[1].as_array().expect("coordinates");
            format!(
                "{} {} {} {}",
                atom[0].as_str().expect("symbol"),
                xyz[0],
                xyz[1],
                xyz[2]
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn job(geom: &str, multiplicity: u64, rest: &str) -> JobSpec {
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

fn molecule(geom: &str, multiplicity: u32) -> Molecule {
    qemicore_mol::io::parse(
        geom,
        qemicore_mol::io::Format::classify(geom).expect("format"),
        0,
        multiplicity,
    )
    .expect("molecule")
}

fn method(multiplicity: u64) -> &'static str {
    if multiplicity == 1 { "RHF" } else { "UHF" }
}

/// The mixture of a definition's self-consistent step as a `method.xc`
/// block: the same three numbers through the composed-functional route,
/// which knows nothing of double hybrids.
fn composed(definition: &DoubleHybrid) -> String {
    format!(
        r#""xc":{{"label":"step","exact":{},"terms":[[{},"{}"],[{},"{}"]]}}"#,
        definition.exact_exchange,
        definition.exchange.0,
        definition.exchange.1,
        definition.correlation.0,
        definition.correlation.1
    )
}

/// The definition's dispersion energy from the library, called directly.
fn dispersion(definition: &DoubleHybrid, mol: &Molecule) -> f64 {
    let Some(term) = definition.dispersion.as_ref() else {
        return 0.0;
    };
    let parameters = term.parameters().expect("parameters");
    let ctx = Ctx::new();
    match term.model {
        DispersionModel::D3Bj => d3::run(
            &ctx,
            &mol.atoms,
            &parameters,
            Cutoffs::default(),
            Derivatives::Energy,
        ),
        DispersionModel::D4 => d4::run(
            &ctx,
            &mol.atoms,
            mol.charge,
            &parameters,
            d4::default_cutoffs(),
            Derivatives::Energy,
        ),
    }
    .expect("dispersion")
    .energy
}

/// **The total is the sum of its published pieces, assembled
/// independently.** For a restricted and an unrestricted job, dense and
/// fitted, with and without a dispersion term: the Kohn–Sham energy is that
/// of the same mixture written out as `method.xc`, to the bit; the scaled
/// second-order terms are the definition's coefficients on the job's own
/// unscaled components; the dispersion energy is the library's for the
/// definition's parameters; and the total is their sum.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one comparison per term of the sum, read top to bottom"
)]
fn the_total_is_the_sum_of_the_pieces_assembled_independently() {
    let water = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692";
    let hydroxyl = "O 0 0 0\nH 0 0 0.97";
    let methylene = "C 0 0 0\nH 0 0.99 0.37\nH 0 -0.99 0.37";
    for (geom, multiplicity, functional, engine, frozen) in [
        (water, 1_u64, "B2PLYP", "", ""),
        (
            water,
            1,
            "revDSD-PBEP86-D4",
            "",
            r#","frozen_core":"conventional""#,
        ),
        (water, 1, "revDOD-PBEP86-D3BJ", r#","fock":"df""#, ""),
        (hydroxyl, 2, "DSD-BLYP-D3BJ", "", ""),
        // Triplet methylene for the fitted unrestricted route: the fitted
        // cycle of the hydroxyl radical, with its degenerate pi hole, does
        // not converge within the default ceiling in cc-pVDZ.
        (
            methylene,
            3,
            "B2PLYP-D4",
            r#","fock":"df""#,
            r#","frozen_core":1"#,
        ),
    ] {
        let definition = DoubleHybrid::named(functional).expect("definition");
        eprintln!("{functional}, multiplicity {multiplicity}");
        let grid = r#""grid":{"preset":"coarse"}"#;
        // The fitted route needs a basis with a matched RI set.
        let basis = if engine.is_empty() {
            "6-31G"
        } else {
            "cc-pVDZ"
        };
        let result = run(&job(
            geom,
            multiplicity,
            &format!(
                r#""method":{{"method":"{}","functional":"{functional}","basis":"{basis}"{frozen}}},"engine":{{{grid}{engine}}}"#,
                method(multiplicity)
            ),
        ));
        let step = run(&job(
            geom,
            multiplicity,
            &format!(
                r#""method":{{"method":"{}","basis":"{basis}",{}}},"engine":{{{grid}{engine}}}"#,
                method(multiplicity),
                composed(definition)
            ),
        ));
        let label = format!("{functional} on {basis}, multiplicity {multiplicity}");
        assert_eq!(
            result.energy.scf.to_bits(),
            step.energy.scf.to_bits(),
            "{label}: the Kohn-Sham step is the mixture's"
        );
        assert_eq!(result.plan.level, format!("{}/{basis}", definition.name));
        let correlation = result.correlation.as_ref().expect("the second-order block");
        let sum = correlation
            .double_hybrid
            .as_ref()
            .expect("the itemised sum");
        let variant = correlation.variant.as_ref().expect("the variant");
        let (c_os, c_ss) = definition.mp2_scaling();
        assert_eq!(variant.name, "scaled MP2");
        assert_eq!(variant.opposite_spin_coefficient.to_bits(), c_os.to_bits());
        assert_eq!(variant.same_spin_coefficient.to_bits(), c_ss.to_bits());
        assert!(correlation.opposite_spin < 0.0 && correlation.same_spin < 0.0);
        let expected_frozen = usize::from(!frozen.is_empty());
        assert_eq!(correlation.frozen_core, expected_frozen, "{label}");
        assert_eq!(sum.frozen_core, expected_frozen);
        assert_eq!(sum.functional, definition.name);
        assert_eq!(sum.scf.to_bits(), step.energy.scf.to_bits());
        assert!(!sum.singles);
        assert_eq!(sum.conventions, definition.conventions);
        let os = c_os * correlation.opposite_spin;
        let ss = c_ss * correlation.same_spin;
        assert_eq!(sum.opposite_spin.to_bits(), os.to_bits(), "{label}");
        assert_eq!(sum.same_spin.to_bits(), ss.to_bits(), "{label}");
        let mol = molecule(geom, u32::try_from(multiplicity).expect("multiplicity"));
        let disp = dispersion(definition, &mol);
        assert_eq!(sum.dispersion.is_some(), definition.dispersion.is_some());
        assert_eq!(
            sum.dispersion.unwrap_or(0.0).to_bits(),
            disp.to_bits(),
            "{label}"
        );
        let total = step.energy.scf + os + ss + disp;
        assert!(
            (result.energy.total - total).abs() < 1e-12,
            "{label}: {} against {total}",
            result.energy.total
        );
        assert_eq!(result.energy.total.to_bits(), sum.total.to_bits());
        let reported = result.energy.correlation.expect("energy.correlation");
        assert!((reported - (os + ss)).abs() < 1e-14, "{label}");
        // The dispersion block is the definition's term, not a named row.
        match (result.dispersion.as_ref(), definition.dispersion.as_ref()) {
            (None, None) => {}
            (Some(block), Some(term)) => {
                assert_eq!(block.energy.to_bits(), disp.to_bits());
                assert_eq!(block.parameters.s6.to_bits(), term.s6.to_bits());
                assert_eq!(block.parameters.a2.to_bits(), term.a2.to_bits());
                assert!(block.parameters_label.starts_with(term.vendored_key));
                assert!(!block.gradient_added);
            }
            other => panic!("{label}: dispersion block {other:?}"),
        }
        // The fitted route says so; the dense one has no fit.
        let fitted = result.fitting.as_ref().and_then(|f| f.correlation.as_ref());
        assert_eq!(fitted.is_some(), !engine.is_empty(), "{label}");
        // Conventional MP2's calibration is not applied.
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|o| o.contains("double-hybrid functional's own error")),
            "{label}: {:?}",
            result.unc.omitted
        );
        assert!(result.unc.terms.iter().all(|t| t.calibration.is_none()));
    }
}

/// **The Kohn–Sham energy, the spin components and their scaled sum agree
/// with PySCF.** Water (RKS) and the hydroxyl radical (UKS) in 6-31G, four
/// functionals, with and without a frozen core. The grids differ (PySCF
/// level 9; here 120 radial shells and degree 41, unpruned), which is what
/// the tolerances allow for; the Hartree–Fock control has no grid and
/// agrees far more closely.
#[test]
fn the_terms_agree_with_the_pyscf_fixture() {
    let reference = reference();
    assert_eq!(reference["pyscf"], "2.13.0");
    let mut worst = (0.0_f64, 0.0_f64, 0.0_f64);
    for (name, system) in reference["systems"].as_object().expect("systems") {
        let geom = geometry(system);
        let multiplicity = system["multiplicity"].as_u64().expect("multiplicity");
        let control = run(&job(
            &geom,
            multiplicity,
            &format!(
                r#""method":{{"method":"{}","basis":"6-31G"}},"engine":{{"convergence":1e-10}}"#,
                method(multiplicity)
            ),
        ));
        let hf = system["hartree_fock"].as_f64().expect("control");
        eprintln!(
            "{name}: Hartree-Fock control differs by {:+.3e}",
            control.energy.total - hf
        );
        assert!(
            (control.energy.total - hf).abs() < 1e-8,
            "{name}: Hartree-Fock {} against {hf}",
            control.energy.total
        );
        for record in system["records"].as_array().expect("records") {
            let functional = record["functional"].as_str().expect("name");
            let frozen = record["frozen_core"].as_u64().expect("frozen");
            let frozen_member = if frozen == 0 {
                String::new()
            } else {
                format!(r#","frozen_core":{frozen}"#)
            };
            let result = run(&job(
                &geom,
                multiplicity,
                &format!(
                    r#""method":{{"method":"{}","functional":"{functional}","basis":"6-31G"{frozen_member}}},"engine":{{"convergence":1e-10,{GRID}}}"#,
                    method(multiplicity)
                ),
            ));
            let label = format!("{name} {functional}");
            let correlation = result.correlation.as_ref().expect("block");
            let sum = correlation.double_hybrid.as_ref().expect("sum");
            let get = |key: &str| record[key].as_f64().expect("number");
            let d_scf = result.energy.scf - get("scf");
            let d_os = correlation.opposite_spin - get("opposite_spin");
            let d_ss = correlation.same_spin - get("same_spin");
            eprintln!(
                "{label}: d(scf) = {d_scf:+.3e}, d(E_OS) = {d_os:+.3e}, d(E_SS) = {d_ss:+.3e}"
            );
            assert!(
                d_scf.abs() < SCF_TOLERANCE,
                "{label}: scf differs by {d_scf:e}"
            );
            assert!(
                d_os.abs() < COMPONENT_TOLERANCE,
                "{label}: E_OS differs by {d_os:e}"
            );
            assert!(
                d_ss.abs() < COMPONENT_TOLERANCE,
                "{label}: E_SS differs by {d_ss:e}"
            );
            assert_eq!(
                sum.opposite_spin_coefficient.to_bits(),
                get("opposite_spin_coefficient").to_bits(),
                "{label}"
            );
            assert_eq!(
                sum.same_spin_coefficient.to_bits(),
                get("same_spin_coefficient").to_bits(),
                "{label}"
            );
            let without_dispersion = sum.total - sum.dispersion.unwrap_or(0.0);
            let d_total = without_dispersion - get("total_without_dispersion");
            assert!(
                d_total.abs() < SCF_TOLERANCE + COMPONENT_TOLERANCE,
                "{label}: the sum without dispersion differs by {d_total:e}"
            );
            worst = (
                worst.0.max(d_scf.abs()),
                worst.1.max(d_os.abs()),
                worst.2.max(d_ss.abs()),
            );
        }
    }
    eprintln!(
        "largest differences: scf {:.3e}, E_OS {:.3e}, E_SS {:.3e}",
        worst.0, worst.1, worst.2
    );
}

/// **Everything a double hybrid is not wired with is refused by name**, at
/// the run and at the plan, and a name written like a double hybrid's that
/// is not one is refused with the list of those defined.
#[test]
fn what_a_double_hybrid_is_not_wired_with_is_refused() {
    let geom = "H 0 0 0\nH 0 0 0.74";
    for (rest, needle) in [
        (
            r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"prop":"gradient"}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"prop":"optimize"}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"RHF","functional":"revDSD-PBEP86-D4"},"task":{"prop":"frequencies"}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"RHF","functional":"B2PLYP-D3BJ","dispersion":"d3bj"}"#,
            "method.dispersion",
        ),
        (
            r#""method":{"method":"RHF","functional":"B2PLYP","dielectric":78.4,"solvent":"cpcm"}"#,
            "method.",
        ),
        (
            r#""method":{"method":"MP2","functional":"B2PLYP"}"#,
            "method.method",
        ),
        (
            r#""method":{"method":"RHF","functional":"B2PLYP","basis":"cc-pV[DT]Z"}"#,
            "ladder",
        ),
        (
            r#""method":{"method":"RHF","functional":"B2PLYP"},"task":{"molden":true}"#,
            "task.molden",
        ),
    ] {
        let spec = job(geom, 1, rest);
        let error = refusal(&spec);
        assert!(
            matches!(&error, QError::Unsupported { what, .. } if what.contains(needle)),
            "{rest}: {error}"
        );
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses too");
        assert!(
            matches!(planned, QError::Unsupported { .. }),
            "{rest}: {planned}"
        );
    }
    let error = refusal(&job(
        geom,
        1,
        r#""method":{"method":"RHF","functional":"revDSD-PBEP86"}"#,
    ));
    assert!(
        matches!(&error, QError::Unsupported { hint: Some(hint), .. } if hint.contains("revDSD-PBEP86-D4")),
        "{error}"
    );
}

/// **The functional's spelling is not part of the identity, and a plain
/// Kohn–Sham job is untouched.** Two spellings of one definition share a run
/// id, and a B3LYP job carries neither new block.
#[test]
fn spellings_share_an_identity_and_other_jobs_carry_no_block() {
    let geom = "H 0 0 0\nH 0 0 0.74";
    let ids: Vec<String> = ["B2PLYP-D3BJ", "b2plyp-d3(bj)", "B2-PLYP-D3BJ"]
        .iter()
        .map(|name| {
            let spec = job(
                geom,
                1,
                &format!(r#""method":{{"method":"RHF","functional":"{name}"}}"#),
            );
            workflow::plan(&spec, u64::MAX).expect("plan").run_id
        })
        .collect();
    assert!(ids.windows(2).all(|pair| pair[0] == pair[1]), "{ids:?}");
    let plain = run(&job(
        geom,
        1,
        r#""method":{"method":"RHF","functional":"B3LYP"},"engine":{"grid":{"preset":"coarse"}}"#,
    ));
    assert!(plain.correlation.is_none());
    let json = plain.to_json().expect("json");
    assert!(!json.contains("double_hybrid") && !json.contains("variant"));
}

/// **A stored result is served and audited, and the canonical document runs
/// again.** A double-hybrid job and a named MP2 variant through the store:
/// the second request is a hit, the audit recomputes and matches every
/// field, and the resolved document the result's identity was taken from is
/// itself admitted by the positive lists and gives the same run id and
/// energy.
#[test]
fn stored_results_are_audited_and_canonical_documents_run_again() {
    use qemicore::workflow::store::{
        ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    let geom = "H 0 0 0\nH 0 0 0.74";
    let dir = std::env::temp_dir().join(format!(
        "qemicore-double-hybrid-cache-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("dir");
    let mut store = SqliteStore::open(&dir.join("store.qdb")).expect("store");
    for rest in [
        r#""method":{"method":"RHF","functional":"revDSD-BLYP-D4","basis":"6-31G"},"engine":{"grid":{"preset":"coarse"}}"#,
        r#""method":{"method":"kappa-MP2","basis":"6-31G"}"#,
    ] {
        let spec = job(geom, 1, rest);
        let ctx = Ctx::new();
        let first =
            execute_cached(&ctx, &spec, Some(&mut store as &mut dyn ResultStore)).expect("run");
        assert!(first.error.is_none(), "{:?}", first.error);
        assert!(!first.run.cached);
        let second =
            execute_cached(&ctx, &spec, Some(&mut store as &mut dyn ResultStore)).expect("hit");
        assert!(second.run.cached);
        assert_eq!(second.energy.total.to_bits(), first.energy.total.to_bits());
        assert_eq!(second.correlation, first.correlation);
        let audited = execute_cached_verified(
            &ctx,
            &spec,
            &mut store,
            Verification::every(1).expect("policy"),
        )
        .expect("audit");
        let audit = audited.cache_audit.as_ref().expect("the audit block");
        assert_eq!(
            audit.outcome,
            qemicore::common::schema::cache::AuditOutcome::Matched,
            "{rest}: {:?}",
            audit.differing_fields
        );
        // The resolved document, with every engine member written back, is
        // admitted and is the same job.
        let canonical = workflow::plan(&spec, u64::MAX).expect("plan").spec;
        let again = run(&canonical);
        assert_eq!(again.run.id, first.run.id, "{rest}");
        assert_eq!(again.energy.total.to_bits(), first.energy.total.to_bits());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
