//! `engine.grid_scheme = "lebedev"`: the opt-in molecular grid scheme,
//! through a job.
//!
//! The grids are validated where they live (`qemicore_dft::grid`,
//! `crates/qemicore-dft/tests/lebedev_scheme.rs`). What is held here is the
//! wiring:
//!
//! - **The library, to the bit.** A PBE and a B3LYP energy of water in
//!   cc-pVDZ on the default level is `XcContribution::new_under` through the
//!   ordinary restricted driver with the job's resolved controls; an
//!   unrestricted radical likewise.
//! - **Nearer the fine grid.** At the default level the Lebedev energy is
//!   nearer the fine-level energy — of either scheme — than the product
//!   grid's.
//! - **Floors.** r²SCAN runs at the scheme's own floor, `(90, 29)`, which is
//!   below its product floor, and is refused below it; B97M-D4 resolves to
//!   `(75, 35)`.
//! - **The record and the plan.** The result states the scheme and the rule
//!   sizes; the plan's memory counts the scheme's points.
//! - **Identity.** Run ids recorded before the member existed are unchanged;
//!   `"product"` is written as absent.
//! - **Refusals**, naming the member, from the run, the plan and the
//!   canonical document.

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
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::b97m_v;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::functional::r2scan::{self, R2scan};
use qemicore_dft::grid::{GridScheme, GridSettings};
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::{rhf, uhf};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const H2: &str = "H 0 0 0\nH 0 0 0.74";
const OH: &str = "O 0 0 0\nH 0 0 0.97";
const LEBEDEV: GridScheme = GridScheme::Lebedev;

/// A Kohn–Sham job with `engine` as its engine block.
fn document(geom: &str, functional: &str, basis: &str, engine: &Value) -> Value {
    json!({
        "mol": {"geom": geom},
        "method": {"method": "RHF", "functional": functional, "basis": basis},
        "engine": engine
    })
}

fn lebedev() -> Value {
    json!({"grid_scheme": "lebedev"})
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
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

fn molecule(spec: &JobSpec) -> Molecule {
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult).expect("mol")
}

/// The restricted library call a job on the scheme stands for: the
/// functional on the grid of `scheme` through the ordinary driver, with the
/// job's resolved controls.
fn direct(
    document: &Value,
    functional: Box<dyn Functional>,
    scheme: GridScheme,
) -> (rhf::RhfResult, usize, GridSettings) {
    let spec = spec(document);
    let ctx = Ctx::new();
    let resolved = workflow::resolve(&spec).expect("resolve");
    let grid = resolved.grid.expect("a functional has a grid");
    let mol = molecule(&spec);
    let basis = BasisSet::build(&spec.method.basis, &mol).expect("basis");
    let xc = XcContribution::new_under(&ctx, &mol, &basis, functional, grid, scheme)
        .expect("quadrature");
    let state = rhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        resolved.scf,
        Some(&xc as &dyn FockContribution),
    )
    .expect("scf");
    (state, xc.points(), grid)
}

/// **Water, PBE and B3LYP in cc-pVDZ on the default level.** The job on the
/// Lebedev scheme is the library call to the bit, records the scheme and the
/// rule sizes, and is nearer the fine level of either scheme than the
/// product grid at the same level; the plan counts the scheme's points.
#[test]
fn a_lebedev_job_is_the_library_call_and_nearer_the_fine_grid() {
    let functionals: [(&str, fn() -> Box<dyn Functional>); 2] =
        [("PBE", || Box::new(Pbe)), ("B3LYP", || Box::new(B3lyp))];
    for (name, functional) in functionals {
        let asked = document(WATER, name, "cc-pVDZ", &lebedev());
        let result = run(&asked);
        let (library, points, grid) = direct(&asked, functional(), LEBEDEV);
        assert_eq!(grid, GridSettings::medium());
        assert_eq!(
            result.energy.total.to_bits(),
            library.energy_total.to_bits(),
            "{name}: {} against {}",
            result.energy.total,
            library.energy_total
        );
        assert_eq!(result.diag.iterations, library.iterations);
        assert_eq!(result.plan.level, format!("{name}/cc-pVDZ"));

        // The record: the scheme, the grid that ran and the rule sizes.
        let record = result.diag.mean_field.as_ref().expect("the grid's record");
        let quadrature = record.xc_grid.as_ref().expect("the grid");
        assert_eq!(quadrature.scheme.as_deref(), Some("lebedev"));
        assert_eq!((quadrature.radial, quadrature.angular_degree), (60, 29));
        assert_eq!(quadrature.points, Some(points));
        assert_eq!(quadrature.lebedev_rule_points, Some(434));
        assert_eq!(quadrature.product_rule_points, Some(450));
        assert_eq!(quadrature.light_element_radial, Some(50));
        assert_eq!(quadrature.floor, None);
        assert!((result.diag.xc_electrons.expect("electrons") - 10.0).abs() < 1e-4);

        // The product grid at the same level: the job it always was, with
        // no record of a scheme.
        let product = run(&document(WATER, name, "cc-pVDZ", &json!({})));
        let (product_library, product_points, _) = direct(
            &document(WATER, name, "cc-pVDZ", &json!({})),
            functional(),
            GridScheme::Product,
        );
        assert_eq!(
            product.energy.total.to_bits(),
            product_library.energy_total.to_bits()
        );
        assert!(product.diag.mean_field.is_none());
        assert!(
            !serde_json::to_string(&product)
                .expect("json")
                .contains("scheme")
        );

        // The fine level of each scheme as the reference.
        let fine = |engine: Value| run(&document(WATER, name, "cc-pVDZ", &engine)).energy.total;
        let references = [
            (
                "Lebedev fine",
                fine(json!({"grid_scheme": "lebedev", "grid": {"preset": "fine"}})),
            ),
            ("product fine", fine(json!({"grid": {"preset": "fine"}}))),
        ];
        for (label, reference) in references {
            let (ours, theirs) = (
                (result.energy.total - reference).abs(),
                (product.energy.total - reference).abs(),
            );
            println!(
                "water {name}/cc-pVDZ, medium level against {label}: Lebedev {ours:.2e} Eh, \
                 product {theirs:.2e} Eh ({points} points against {product_points})"
            );
            assert!(
                ours < theirs,
                "{name} against {label}: {ours:e} >= {theirs:e}"
            );
        }
        // More points, not fewer: the scheme is not a cheaper grid.
        assert!(points > product_points);
        assert!(points < product_points + product_points * 27 / 100);

        // The plan counts the points the scheme's builder visits.
        let plan = |document: &Value| workflow::plan(&spec(document), u64::MAX).expect("plan");
        let (on_scheme, on_product) = (
            plan(&asked),
            plan(&document(WATER, name, "cc-pVDZ", &json!({}))),
        );
        let ctx = Ctx::new();
        let mol = molecule(&spec(&asked));
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let bytes = |scheme: GridScheme| {
            qemicore_dft::xc::reference_workspace_bytes(
                &ctx,
                &basis,
                grid.pruned_points_under(scheme, &mol).expect("points"),
                true,
            )
            .expect("bytes")
        };
        assert!(
            grid.pruned_points_under(LEBEDEV, &mol).expect("points")
                > grid.pruned_points(&mol).expect("points")
        );
        // The scheme's job is quoted a reference's table on its points, as
        // it was; the product grid's single point one evaluation's block
        // scratch, which is what its SCF holds (2026-12-03).
        let scratch = qemicore_dft::xc::scf_workspace_bytes(&basis, true, true).expect("bytes");
        assert!(scratch < bytes(GridScheme::Product), "{name}");
        assert_eq!(
            on_scheme.memory.required_bytes - on_product.memory.required_bytes,
            bytes(LEBEDEV) - scratch,
            "{name}"
        );
    }
    let report = qemicore::common::report::markdown::render(&run(&document(
        H2,
        "PBE",
        "STO-3G",
        &lebedev(),
    )))
    .expect("report");
    assert!(report.contains("grid scheme `lebedev`"), "{report}");
    assert!(report.contains("not cheaper"), "{report}");
}

/// **An unrestricted radical and a fitted Fock build** take the scheme
/// through the same contribution: the hydroxyl radical with PBE is the
/// unrestricted library call to the bit, and a density-fitted job runs on
/// the scheme and says so.
#[test]
fn unrestricted_and_fitted_jobs_take_the_scheme() {
    let mut radical = document(OH, "PBE", "STO-3G", &lebedev());
    radical["mol"]["mult"] = json!(2);
    radical["method"]["method"] = json!("UHF");
    let result = run(&radical);
    let job = spec(&radical);
    let ctx = Ctx::new();
    let resolved = workflow::resolve(&job).expect("resolve");
    let grid = resolved.grid.expect("grid");
    let mol = molecule(&job);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = XcContribution::new_under(&ctx, &mol, &basis, Box::new(Pbe), grid, LEBEDEV)
        .expect("quadrature");
    let library = uhf::run_with(
        &ctx,
        &mol,
        &basis,
        &MdEngine::new(),
        resolved.scf,
        Some(&xc as &dyn FockContribution),
    )
    .expect("scf");
    assert_eq!(
        result.energy.total.to_bits(),
        library.energy_total.to_bits()
    );
    let quadrature = result
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.xc_grid.as_ref())
        .expect("the grid");
    assert_eq!(quadrature.scheme.as_deref(), Some("lebedev"));
    assert_eq!(quadrature.points, Some(xc.points()));

    let fitted = document(
        WATER,
        "PBE",
        "STO-3G",
        &json!({"grid_scheme": "lebedev", "fock": "df"}),
    );
    let on_scheme = run(&fitted);
    let (library, points, _) = direct(&fitted, Box::new(Pbe), LEBEDEV);
    assert_eq!(
        on_scheme.energy.total.to_bits(),
        library.energy_total.to_bits()
    );
    let quadrature = on_scheme
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.xc_grid.as_ref())
        .expect("the grid");
    assert_eq!(quadrature.points, Some(points));
    assert!(on_scheme.fitting.is_some());
}

/// **Floors.** r²SCAN on the scheme resolves to the scheme's own floor,
/// `(90, 29)` — below its product floor of 150 shells — runs there as the
/// library call to the bit, and is refused below it; B97M-D4 resolves to
/// `(75, 35)`.
#[test]
fn r2scan_runs_at_the_scheme_floor_and_is_refused_below() {
    let floor = r2scan::LEBEDEV_GRID_FLOOR;
    assert_eq!((floor.radial, floor.angular_degree), (90, 29));
    let asked = document(H2, "r2SCAN", "STO-3G", &lebedev());
    let result = run(&asked);
    let (library, points, grid) = direct(&asked, Box::new(R2scan), LEBEDEV);
    assert_eq!((grid.radial, grid.angular_degree), (90, 29));
    assert_eq!(
        result.energy.total.to_bits(),
        library.energy_total.to_bits()
    );
    let quadrature = result
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.xc_grid.as_ref())
        .expect("the grid");
    assert_eq!(quadrature.scheme.as_deref(), Some("lebedev"));
    assert_eq!(quadrature.floor, Some((90, 29)));
    assert_eq!(quadrature.points, Some(points));
    assert_eq!(quadrature.light_element_radial, Some(75));
    // The floor is written back, and stating it is the same job.
    let written = canonical(&asked);
    assert_eq!(written["engine"]["grid"]["radial"], 90);
    assert_eq!(written["engine"]["grid"]["angular_degree"], 29);
    let stated = document(
        H2,
        "r2SCAN",
        "STO-3G",
        &json!({"grid_scheme": "lebedev", "grid": {"radial": 90, "angular_degree": 29}}),
    );
    assert_eq!(run_id(&stated), run_id(&asked));
    // The product grid keeps its own floor: the same job without the member
    // resolves to 150 shells, and (90, 29) named there is refused.
    assert_eq!(
        canonical(&document(H2, "r2SCAN", "STO-3G", &json!({})))["engine"]["grid"]["radial"],
        r2scan::MINIMUM_RADIAL
    );
    let error = refused(&document(
        H2,
        "r2SCAN",
        "STO-3G",
        &json!({"grid": {"radial": 90, "angular_degree": 29}}),
    ));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");

    // Below the scheme's floor, in either direction, and a named level.
    for grid in [
        json!({"radial": 89, "angular_degree": 29}),
        json!({"radial": 90, "angular_degree": 23}),
        json!({"preset": "medium"}),
    ] {
        let error = refused(&document(
            H2,
            "r2SCAN",
            "STO-3G",
            &json!({"grid_scheme": "lebedev", "grid": grid}),
        ));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], "engine.grid", "{error}");
        assert!(
            error.to_string().contains("on the Lebedev grid scheme"),
            "{error}"
        );
        assert!(error.to_string().contains("90 radial shells"), "{error}");
    }
    // The fine level reaches the scheme's floor, as the library says.
    let fine = document(
        H2,
        "r2SCAN",
        "STO-3G",
        &json!({"grid_scheme": "lebedev", "grid": {"preset": "fine"}}),
    );
    assert_eq!(canonical(&fine)["engine"]["grid"]["radial"], 90);
    assert_eq!(canonical(&fine)["engine"]["grid"]["angular_degree"], 41);

    // B97M-D4: 75 shells at the angular setting 35 on the scheme, where the
    // product grid's floor is degree 29.
    let b97m = b97m_v::LEBEDEV_GRID_FLOOR;
    assert_eq!((b97m.radial, b97m.angular_degree), (75, 35));
    let written = canonical(&document(H2, "B97M-D4", "STO-3G", &lebedev()));
    assert_eq!(written["engine"]["grid"]["radial"], 75);
    assert_eq!(written["engine"]["grid"]["angular_degree"], 35);
    assert_eq!(written["engine"]["grid_scheme"], "lebedev");
    let error = refused(&document(
        H2,
        "B97M-D4",
        "STO-3G",
        &json!({"grid_scheme": "lebedev", "grid": {"radial": 75, "angular_degree": 29}}),
    ));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    // A degree no Lebedev rule integrates, under the grid's own member.
    let error = refused(&document(
        H2,
        "PBE",
        "STO-3G",
        &json!({"grid_scheme": "lebedev", "grid": {"angular_degree": 133}}),
    ));
    let stated = serde_json::to_value(&error).expect("json");
    assert_eq!(stated["field"], "engine.grid", "{error}");
}

/// **Identity.** Run ids recorded by the CLI built before the member
/// existed are unchanged; `"product"` is written as absent; `"lebedev"` is
/// written and resolves to itself.
#[test]
fn the_member_is_in_the_identity_only_when_it_names_lebedev() {
    // Recorded before the member existed.
    let recorded = [
        (document(WATER, "PBE", "STO-3G", &json!({})), "cecfdf8e"),
        (document(WATER, "r2SCAN", "STO-3G", &json!({})), "cdec0618"),
        (document(WATER, "B97M-V", "STO-3G", &json!({})), "c261be1f"),
        (
            document(
                WATER,
                "B3LYP",
                "6-31G",
                &json!({"grid": {"preset": "medium"}}),
            ),
            "475cc02e",
        ),
    ];
    for (job, id) in &recorded {
        assert_eq!(run_id(job), *id);
        assert!(canonical(job)["engine"].get("grid_scheme").is_none());
    }
    let plain = &recorded[0].0;
    let product = document(WATER, "PBE", "STO-3G", &json!({"grid_scheme": "product"}));
    assert_eq!(run_id(&product), "cecfdf8e");
    assert_eq!(canonical(&product), canonical(plain));

    let asked = document(WATER, "PBE", "STO-3G", &lebedev());
    assert_ne!(run_id(&asked), "cecfdf8e");
    let written = canonical(&asked);
    assert_eq!(written["engine"]["grid_scheme"], "lebedev");
    assert_eq!(
        written["engine"]["grid"],
        canonical(plain)["engine"]["grid"]
    );
    assert_eq!(run_id(&written), run_id(&asked));
    assert_eq!(canonical(&written), written);
    // Spellings of one name are one job.
    let spelled = document(WATER, "PBE", "STO-3G", &json!({"grid_scheme": "Lebedev"}));
    assert_eq!(run_id(&spelled), run_id(&asked));
    // A dispersion correction is added after the cycle and runs beside it.
    let mut dispersed = document(WATER, "PBE", "STO-3G", &lebedev());
    dispersed["method"]["dispersion"] = json!("d3bj");
    assert_eq!(canonical(&dispersed)["engine"]["grid_scheme"], "lebedev");

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let entry = &capabilities["grid_scheme"];
    assert_eq!(entry["default"], "product");
    assert_eq!(entry["values"], json!(["product", "lebedev"]));
    assert_eq!(
        entry["validated"]["r2scan_family"]["floor"],
        json!([90, 29])
    );
    assert_eq!(entry["validated"]["b97m_d4"]["floor"], json!([75, 35]));
    assert!(
        entry["trade"]
            .as_str()
            .expect("text")
            .contains("not cheaper"),
        "{entry}"
    );
}

/// **Refusals**, from the run, the plan and the canonical document alike,
/// each naming the member.
#[test]
fn what_the_scheme_is_not_wired_with_is_refused_by_member() {
    let with = |change: &dyn Fn(&mut Value)| {
        let mut job = document(WATER, "PBE", "STO-3G", &lebedev());
        change(&mut job);
        job
    };
    let unsupported = |job: &Value, named: &str| {
        let error = refused(job);
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let stated = error.to_string();
        assert!(stated.contains("engine.grid_scheme"), "{stated}");
        assert!(stated.contains(named), "{named}: {stated}");
    };
    // Every property but the energy.
    for prop in [
        "gradient",
        "optimize",
        "frequencies",
        "polarizability",
        "excitations",
    ] {
        unsupported(
            &with(&|job| job["task"] = json!({"prop": prop})),
            &format!("task.prop = \"{prop}\""),
        );
    }
    // Functionals not validated on the scheme, and those with routes that
    // build product grids of their own.
    for functional in ["SCAN", "wB97M-V", "wB97X-V", "wB97X-D4", "B97M-V"] {
        unsupported(
            &with(&|job| job["method"]["functional"] = json!(functional)),
            functional,
        );
    }
    // Quadratures built on other routes.
    unsupported(
        &with(&|job| job["method"]["functional"] = json!("B2PLYP")),
        "B2PLYP",
    );
    unsupported(
        &with(&|job| job["method"]["density"] = json!("hf")),
        "method.density",
    );
    unsupported(&with(&|job| job["method"]["method"] = json!("RPA")), "RPA");
    // Other Hamiltonians and environments.
    unsupported(
        &with(&|job| job["method"]["method"] = json!("X2C-RHF")),
        "X2C-RHF",
    );
    unsupported(
        &with(&|job| job["method"]["method"] = json!("ECP-RHF")),
        "ECP-RHF",
    );
    unsupported(
        &with(&|job| job["method"]["solvent"] = json!("water")),
        "method.solvent",
    );
    // The supplied-interaction routes and what rebuilds or analyses the
    // state.
    unsupported(
        &with(&|job| {
            job["method"]["functional"] = json!("B3LYP");
            job["engine"]["exchange"] = json!("seminumerical");
        }),
        "engine.exchange",
    );
    unsupported(
        &with(&|job| {
            job["engine"]["fock"] = json!("df");
            job["engine"]["coulomb"] = json!("split");
        }),
        "engine.coulomb",
    );
    unsupported(
        &with(&|job| {
            job["engine"]["fock"] = json!("direct");
            job["engine"]["screening"] = json!("density");
        }),
        "engine.screening",
    );
    unsupported(
        &with(&|job| {
            job["mol"]["mult"] = json!(3);
            job["method"]["method"] = json!("UHF");
            job["engine"]["certify"] = json!({});
        }),
        "engine.certify",
    );
    unsupported(
        &with(&|job| job["task"] = json!({"prop": "energy", "charges": "hirshfeld"})),
        "task.charges",
    );
    unsupported(
        &with(&|job| job["task"] = json!({"prop": "energy", "target": "1 kcal/mol"})),
        "task.target",
    );
    unsupported(
        &with(&|job| job["method"]["basis"] = json!("cc-pV[DT]Z")),
        "basis-set ladder",
    );

    // Under the member's own name: a spelling, and a job with no functional
    // — Hartree–Fock, a correlated method — for either value.
    let field = |job: &Value| {
        let error = refused(job);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], "engine.grid_scheme", "{error}");
    };
    field(&with(&|job| {
        job["engine"]["grid_scheme"] = json!("lebedev-laikov");
    }));
    for scheme in ["lebedev", "product"] {
        field(&with(&|job| {
            job["method"]["functional"] = json!("");
            job["engine"]["grid_scheme"] = json!(scheme);
        }));
        field(&with(&|job| {
            job["method"]["functional"] = json!("");
            job["method"]["method"] = json!("MP2");
            job["engine"]["grid_scheme"] = json!(scheme);
        }));
    }
}
