//! `method.basis_correction`: the density-based basis-set correction added
//! to a closed-shell MP2, CCSD or CCSD(T) energy, through a job.
//!
//! The correction is validated where it lives (`qemicore_corr::dbbsc`). What
//! is held here is the wiring:
//!
//! - **The library, to the bit.** The correction of a job is `dbbsc::run` on
//!   the Hartree–Fock reference the job's own resolved settings converge,
//!   with the correlated method's frozen core, the `fine` quadrature and the
//!   auxiliary basis MP2-F12 would take.
//! - **Additive.** `energy.total` is the correlated job's total plus the
//!   correction; `energy.scf`, `energy.correlation` and the correlated
//!   blocks are that job's to the bit.
//! - **CABS singles where there is an auxiliary basis**, the density part
//!   alone — and said so — where there is none.
//! - **Identity and refusals**, from the run, the plan and the canonical
//!   document alike.
//!
//! The systems are LiH in cc-pVDZ and water in STO-3G.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::dbbsc::{self, BasisSetCorrection, DbbscSettings, OnTop};
use qemicore_corr::mp2_f12::Reference;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf;
use serde_json::{Value, json};

const LIH: &str = "Li 0 0 0\nH 0 0 1.5957";
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const RIFIT: &str = "cc-pVDZ-RIFIT";

fn document(geom: &str, basis: &str, method: &Value) -> Value {
    let mut method = method.clone();
    method["basis"] = json!(basis);
    json!({"mol": {"geom": geom}, "method": method})
}

fn lih(method: &str, extra: &Value) -> Value {
    let mut block = json!({"method": method});
    if let Value::Object(more) = extra {
        for (key, value) in more {
            block[key] = value.clone();
        }
    }
    document(LIH, "cc-pVDZ", &block)
}

fn corrected(method: &str, block: &Value) -> Value {
    lih(method, &json!({"basis_correction": block}))
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn run_id(document: &Value) -> String {
    workflow::plan(&spec(document), u64::MAX)
        .expect("plan")
        .run_id
}

fn canonical(document: &Value) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(&spec(document)).expect("canonical"))
        .expect("json")
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Li", Point::angstrom(0.0, 0.0, 0.0)).expect("atom"),
            Atom::new("H", Point::angstrom(0.0, 0.0, 1.5957)).expect("atom"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

/// `dbbsc::run` on LiH in cc-pVDZ as a job with `document` resolves it.
fn library(
    document: &Value,
    settings: DbbscSettings,
    grid: GridSettings,
    auxiliary: Option<&str>,
) -> BasisSetCorrection {
    let ctx = Ctx::new();
    let settled = workflow::settings::resolve(&spec(document)).expect("settings");
    assert_eq!(settled.frozen_core, settings.frozen_core);
    let mol = molecule();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, settled.scf).expect("RHF");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let grid = MolecularGrid::build(&ctx, &mol, grid).expect("grid");
    let auxiliary = auxiliary.map(|name| BasisSet::build(name, &mol).expect("auxiliary"));
    dbbsc::run(
        &ctx,
        Reference {
            molecule: &mol,
            basis: &basis,
            coefficients: &scf.coefficients,
            orbital_energies: &scf.orbital_energies,
            occupied: scf.n_occupied,
        },
        &eri,
        &grid,
        auxiliary.as_ref(),
        settings,
    )
    .expect("dbbsc")
}

/// **MP2, CCSD and CCSD(T) are each their own job plus the library's
/// correction.** LiH in cc-pVDZ with an empty block: the correction is
/// `dbbsc::run` on the fine grid with CABS singles over the matched RI set,
/// to the bit and the same for the three methods; the total is the
/// correlated total plus it; nothing else of the correlated job moves.
#[test]
fn each_method_is_its_own_job_plus_the_library_correction() {
    let direct = library(
        &lih("MP2", &json!({})),
        DbbscSettings::default(),
        GridSettings::fine(),
        Some(RIFIT),
    );
    let singles = direct.cabs_singles.as_ref().expect("CABS singles");
    println!(
        "LiH cc-pVDZ DBBSC: density {:.10}, CABS singles {:.10}, total {:.10} Eh; mean mu {:.4}",
        direct.density.energy, singles.energy, direct.total, direct.density.mean_mu
    );
    assert!(direct.density.energy < 0.0 && singles.energy < 0.0);
    for method in ["MP2", "CCSD", "CCSD(T)"] {
        let plain = run(&lih(method, &json!({})));
        let result = run(&corrected(method, &json!({})));
        let block = result
            .basis_correction
            .as_ref()
            .expect("the correction block");
        assert_eq!(block.kind, "dbbsc");
        assert_eq!(block.method, method);
        assert_eq!(block.on_top, "PBE-UEG");
        assert_eq!(
            block.density_correction.to_bits(),
            direct.density.energy.to_bits(),
            "{method}"
        );
        assert_eq!(
            block.cabs_singles.map(f64::to_bits),
            Some(singles.energy.to_bits()),
            "{method}"
        );
        assert_eq!(block.total.to_bits(), direct.total.to_bits(), "{method}");
        assert_eq!(block.mean_mu.to_bits(), direct.density.mean_mu.to_bits());
        assert_eq!(block.frozen_core, 0);
        assert_eq!(block.cabs.as_ref().expect("cabs").auxiliary, RIFIT);
        assert!(block.cabs_singles_omitted.is_none());
        let fine = GridSettings::fine();
        assert_eq!(
            (
                block.grid.radial,
                block.grid.angular_degree,
                block.grid.prune
            ),
            (fine.radial, fine.angular_degree, fine.prune)
        );
        assert_eq!(block.grid.points, Some(direct.density.points));
        assert!((block.grid_electrons - 4.0).abs() < 1e-4);
        // Additive on the total; the correlated job's members are its own.
        assert_eq!(
            block.uncorrected_total.to_bits(),
            plain.energy.total.to_bits(),
            "{method}"
        );
        assert_eq!(
            result.energy.total.to_bits(),
            (plain.energy.total + direct.total).to_bits(),
            "{method}"
        );
        assert_eq!(
            result.energy.total.to_bits(),
            block.corrected_total.to_bits()
        );
        assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
        assert_eq!(result.energy.correlation, plain.energy.correlation);
        assert_eq!(result.correlation, plain.correlation);
        assert_eq!(result.coupled_cluster, plain.coupled_cluster);
        assert!(plain.basis_correction.is_none());
        assert!(
            !serde_json::to_string(&plain)
                .expect("json")
                .contains("basis_correction")
        );
        assert_eq!(result.plan.level, format!("{}+DBBSC", plain.plan.level));
        // The correction's budget terms are beside the method's.
        assert!(result.unc.terms.len() >= plain.unc.terms.len() + 2);
        if method == "CCSD(T)" {
            let report = qemicore::common::report::markdown::render(&result).expect("report");
            assert!(
                report.contains("## Density-based basis-set correction"),
                "{report}"
            );
            assert!(report.contains("| CABS singles (orbital basis + `cc-pVDZ-RIFIT`"));
        }
    }
}

/// **The frozen core and the options are the library's.** With the
/// conventional frozen core the correction is the frozen-core one; the
/// extrapolated on-top pair density and a coarser quadrature are the
/// library's with those settings; the density part alone is the library
/// without an auxiliary basis.
#[test]
fn the_frozen_core_and_the_options_are_the_library_calls() {
    let frozen_document = lih("MP2", &json!({"frozen_core": "conventional"}));
    let frozen = run(&lih(
        "MP2",
        &json!({"frozen_core": "conventional", "basis_correction": {}}),
    ));
    let block = frozen.basis_correction.as_ref().expect("block");
    let direct = library(
        &frozen_document,
        DbbscSettings {
            frozen_core: 1,
            ..DbbscSettings::default()
        },
        GridSettings::fine(),
        Some(RIFIT),
    );
    assert_eq!(block.frozen_core, 1);
    assert_eq!(
        frozen.correlation.as_ref().expect("mp2").frozen_core,
        block.frozen_core
    );
    assert_eq!(
        block.density_correction.to_bits(),
        direct.density.energy.to_bits()
    );
    assert_eq!(block.total.to_bits(), direct.total.to_bits());
    assert!((block.grid_electrons - 2.0).abs() < 1e-4);

    let options = json!({
        "on_top": "extrapolated",
        "cabs_singles": false,
        "grid": {"preset": "medium"}
    });
    let result = run(&corrected("MP2", &options));
    let block = result.basis_correction.as_ref().expect("block");
    let direct = library(
        &lih("MP2", &json!({})),
        DbbscSettings {
            on_top: OnTop::Extrapolated,
            ..DbbscSettings::default()
        },
        GridSettings::medium(),
        None,
    );
    assert_eq!(block.on_top, "PBE-OT");
    assert_eq!(
        block.density_correction.to_bits(),
        direct.density.energy.to_bits()
    );
    assert!(block.cabs_singles.is_none() && block.cabs.is_none());
    assert!(
        block
            .cabs_singles_omitted
            .as_deref()
            .is_some_and(|reason| reason.contains("cabs_singles = false"))
    );
    assert_eq!(block.total.to_bits(), block.density_correction.to_bits());
    let fine = run(&corrected("MP2", &json!({"cabs_singles": false})));
    let shift = fine
        .basis_correction
        .as_ref()
        .expect("block")
        .density_correction
        - library(
            &lih("MP2", &json!({})),
            DbbscSettings::default(),
            GridSettings::medium(),
            None,
        )
        .density
        .energy;
    println!("LiH cc-pVDZ density correction, fine - medium grid: {shift:+.2e} Eh");
    assert!(shift.abs() < 1e-5);
}

/// **Without an auxiliary basis the correction is the density part, and the
/// result says so.** Water in STO-3G has no matched RI set: the block omits
/// the CABS singles with the reason; asking for them is refused by the
/// member's name; naming a set computes them.
#[test]
fn without_an_auxiliary_basis_the_density_part_alone_is_added() {
    let water = |block: Value| {
        document(
            WATER,
            "STO-3G",
            &json!({"method": "MP2", "basis_correction": block}),
        )
    };
    let result = run(&water(json!({})));
    let block = result.basis_correction.as_ref().expect("block");
    assert!(block.cabs_singles.is_none());
    assert!(block.density_correction < 0.0);
    assert_eq!(block.total.to_bits(), block.density_correction.to_bits());
    let reason = block.cabs_singles_omitted.as_deref().expect("a reason");
    assert!(reason.contains("no RI set matched to STO-3G"), "{reason}");
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("No CABS singles:"), "{report}");
    assert_eq!(
        canonical(&water(json!({})))["method"]["basis_correction"]["cabs_singles"],
        false
    );

    let asked = refused(&water(json!({"cabs_singles": true})));
    assert_eq!(asked.code(), "INVALID_INPUT", "{asked}");
    assert!(
        asked
            .to_string()
            .contains("method.basis_correction.ri_basis"),
        "{asked}"
    );
    let named = run(&water(json!({"ri_basis": RIFIT})));
    let block = named.basis_correction.as_ref().expect("block");
    assert!(block.cabs_singles.is_some_and(|e| e < 0.0));
    assert_eq!(block.cabs.as_ref().expect("cabs").auxiliary, RIFIT);
}

/// **Identity.** The block is written back resolved; an empty block and the
/// defaults spelled out are one job; the canonical document is itself the
/// job; and the ids of the correlated jobs, recorded before the block
/// existed, are unchanged.
#[test]
fn the_block_is_written_back_resolved() {
    let fine = GridSettings::fine();
    let bare = corrected("CCSD(T)", &json!({}));
    let written = canonical(&bare);
    assert_eq!(
        written["method"]["basis_correction"],
        json!({
            "kind": "dbbsc", "on_top": "ueg", "cabs_singles": true,
            "ri_basis": RIFIT, "cabs_threshold": 1e-8,
            "grid": {"radial": fine.radial, "angular_degree": fine.angular_degree, "prune": fine.prune}
        })
    );
    for same in [
        json!({"kind": "DBBSC"}),
        json!({"on_top": "UEG", "cabs_singles": true}),
        json!({"ri_basis": "cc-pvdz-rifit", "cabs_threshold": 1e-8}),
        json!({"grid": {"preset": "fine"}}),
    ] {
        assert_eq!(
            run_id(&corrected("CCSD(T)", &same)),
            run_id(&bare),
            "{same}"
        );
    }
    assert_eq!(run_id(&written), run_id(&bare));
    let mut seen = vec![run_id(&bare), run_id(&lih("CCSD(T)", &json!({})))];
    assert_ne!(seen[0], seen[1]);
    for change in [
        json!({"on_top": "extrapolated"}),
        json!({"cabs_singles": false}),
        json!({"grid": {"preset": "medium"}}),
        json!({"cabs_threshold": 1e-7}),
    ] {
        let id = run_id(&corrected("CCSD(T)", &change));
        assert!(!seen.contains(&id), "{change} repeats an id");
        seen.push(id);
    }

    // Recorded by the CLI built before the block existed.
    let water = |method: &str| {
        json!({
            "mol": {"geom": WATER},
            "method": {"method": method, "basis": "STO-3G"},
            "task": {"prop": "energy"}
        })
    };
    assert_eq!(run_id(&water("MP2")), "4e4297fb");
    assert_eq!(run_id(&water("CCSD(T)")), "e511c4bf");
    assert!(
        canonical(&water("MP2"))["method"]
            .get("basis_correction")
            .is_none()
    );
    let capabilities = workflow::capabilities_document().expect("capabilities");
    assert_eq!(
        capabilities["basis_correction"]["block"],
        "method.basis_correction"
    );
}

/// **What the correction is not wired with is refused by name.**
#[test]
fn refusals_are_by_name() {
    let with = |method: &Value, extra: &Value| {
        let mut method = method.clone();
        method["basis_correction"] = json!({});
        let mut document = document(LIH, "cc-pVDZ", &method);
        if let Value::Object(more) = extra {
            for (key, value) in more {
                document[key] = value.clone();
            }
        }
        document
    };
    let cases: Vec<(Value, &str, &[&str])> = vec![
        (
            with(&json!({"method": "RHF"}), &json!({})),
            "UNSUPPORTED",
            &["method.basis_correction", "method.method"],
        ),
        (
            with(
                &json!({"method": "CCSD"}),
                &json!({"task": {"prop": "gradient"}}),
            ),
            "UNSUPPORTED",
            &["method.basis_correction", "task.prop"],
        ),
        (
            with(
                &json!({"method": "MP2"}),
                &json!({"engine": {"fock": "df"}}),
            ),
            "UNSUPPORTED",
            &["method.basis_correction", "engine.fock"],
        ),
        (
            with(
                &json!({"method": "MP2"}),
                &json!({"engine": {"cholesky_threshold": 1e-6}}),
            ),
            "UNSUPPORTED",
            &["method.basis_correction", "engine.cholesky_threshold"],
        ),
        (
            with(
                &json!({"method": "CCSD", "fno_threshold": 1e-4}),
                &json!({}),
            ),
            "UNSUPPORTED",
            &["method.basis_correction", "method.fno_threshold"],
        ),
        // The local method is not on the list (on the dense route it is
        // refused as coupled cluster first, for the route); its block on
        // the canonical method is coupled cluster's own refusal.
        (
            with(
                &json!({"method": "PNO-CCSD(T)"}),
                &json!({"engine": {"cholesky_threshold": 1e-6}}),
            ),
            "UNSUPPORTED",
            &["method.basis_correction"],
        ),
        (
            with(&json!({"method": "PNO-CCSD(T)"}), &json!({})),
            "UNSUPPORTED",
            &["PNO-CCSD(T)", "on the dense-integral route"],
        ),
        (
            with(&json!({"method": "CCSD(T)", "pno": {}}), &json!({})),
            "INVALID_INPUT",
            &["method.pno"],
        ),
        (
            with(
                &json!({"method": "MP2", "solvent": "cpcm", "dielectric": 78.4}),
                &json!({}),
            ),
            "UNSUPPORTED",
            &["method.basis_correction", "method."],
        ),
        (
            corrected("MP2", &json!({"kind": "f12"})),
            "INVALID_INPUT",
            &["method.basis_correction.kind"],
        ),
        (
            corrected("MP2", &json!({"on_top": "lda"})),
            "INVALID_INPUT",
            &["method.basis_correction.on_top"],
        ),
        (
            corrected("MP2", &json!({"grid": {"preset": "huge"}})),
            "INVALID_INPUT",
            &["method.basis_correction.grid"],
        ),
        (
            corrected("MP2", &json!({"cabs_singles": false, "ri_basis": RIFIT})),
            "INVALID_INPUT",
            &["method.basis_correction.cabs_singles"],
        ),
    ];
    for (document, code, needles) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{document}: {error}");
        let text = error.to_string();
        for needle in needles {
            assert!(text.contains(needle), "{needle}: {text}");
        }
    }
    // A basis-set ladder.
    let ladder = document(
        LIH,
        "cc-pV[DT]Z",
        &json!({"method": "MP2", "basis_correction": {}}),
    );
    let error = refused(&ladder);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("ladder"), "{error}");
    // An open shell.
    let mut radical = corrected("CCSD", &json!({}));
    radical["mol"] = json!({"geom": "H 0 0 0\nHe 0 0 0.9", "mult": 2});
    let error = refused(&radical);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("open shell"), "{error}");
    // A named MP2 variant keeps its own door.
    let error = refused(&corrected("SCS-MP2", &json!({})));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error.to_string().contains("method.basis_correction"),
        "{error}"
    );
}
