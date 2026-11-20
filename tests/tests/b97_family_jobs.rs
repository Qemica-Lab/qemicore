//! ωB97X-V, ωB97X-D4, B97M-V and B97M-D4 through the job layer.
//!
//! The functionals are validated where they live (`qemicore-dft`: pointwise
//! against libxc, self-consistently against PySCF). What is held here is the
//! wiring:
//!
//! - **The library, to the bit.** ωB97X-V and ωB97X-D4 are the
//!   range-separated driver ωB97M-V runs on, with and without the nonlocal
//!   term; B97M-V is `NonlocalXcContribution` beside the native restricted
//!   and unrestricted drivers, on a dense and on a fitted Coulomb build;
//!   B97M-D4 is the ordinary Kohn–Sham contribution, as SCAN runs.
//! - **D4 by name.** The two `-D4` functionals add DFT-D4 on their own row
//!   without being asked; the model spelled out is the same job; another
//!   model is refused.
//! - **Finite differences.** B97M-D4's analytic gradient, D4 included,
//!   against the central difference of two energy jobs.
//! - **Refusals**, by name, from every entry point.
//! - **Identity.** Run ids recorded before these names existed are
//!   unchanged, and no document that names none of them gains a key.
//!
//! Small molecules, STO-3G and a coarse nonlocal grid keep the file
//! affordable in a debug build.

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
use qemicore_dft::dispersion::d3::Derivatives;
use qemicore_dft::dispersion::d4;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b97m_v::{self, B97mD4, B97mV};
use qemicore_dft::functional::wb97x_v::{self, Wb97xD4, Wb97xV};
use qemicore_dft::grid::GridSettings;
use qemicore_dft::nonlocal_xc::NonlocalXcContribution;
use qemicore_dft::range_separated;
use qemicore_ints::{MdEngine, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{finite_basis, rhf, uhf};

const H2: &str = "H 0 0 0\nH 0 0 0.74";
/// HeH: three electrons, the smallest radical with two centres.
const HEH: &str = "He 0 0 0\nH 0 0 1.0";
const BOHR: f64 = 0.529_177_210_903;
/// A nonlocal grid coarse enough for a debug build, as the job spells it.
const COARSE: &str = r#"{"radial":24,"angular_degree":11,"prune":true}"#;

fn coarse() -> GridSettings {
    GridSettings {
        radial: 24,
        angular_degree: 11,
        prune: true,
    }
}

fn job(geom: &str, mol: &str, method: &str, extra: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}{mol}}},"method":{{{method},"basis":"STO-3G"}}{extra}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A closed-shell job on `geom` with `functional` and further `method`
/// members.
fn closed(geom: &str, functional: &str, members: &str, extra: &str) -> JobSpec {
    job(
        geom,
        "",
        &format!(r#""method":"RHF","functional":"{functional}"{members}"#),
        extra,
    )
}

/// The HeH radical, unrestricted.
fn radical(functional: &str, members: &str, extra: &str) -> JobSpec {
    job(
        HEH,
        r#","mult":2"#,
        &format!(r#""method":"UHF","functional":"{functional}"{members}"#),
        extra,
    )
}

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

/// The finite-basis controls that say what resolved molecular ones say.
fn finite(settings: qemicore_scf::ScfSettings) -> finite_basis::Settings {
    finite_basis::Settings {
        convergence: settings.convergence,
        max_iterations: settings.max_iterations,
        linear_dependency_threshold: settings.linear_dependency_threshold,
        diis_space: settings.diis_space,
        level_shift: qemicore::common::units::Energy::hartree(settings.level_shift),
        second_order: settings.second_order,
        stability: settings.stability,
        ..finite_basis::Settings::default()
    }
}

/// The range-separated driver on the job's own resolved inputs.
fn driver(
    spec: &JobSpec,
    functional: Box<dyn Functional>,
    nonlocal_grid: GridSettings,
) -> range_separated::MolecularOutcome {
    let resolved = workflow::resolve(spec).expect("resolve");
    let mol = molecule(spec);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let occupation = mol.occupation().expect("occupation");
    range_separated::run_molecular(
        &Ctx::new(),
        functional,
        &range_separated::Job {
            mol: &mol,
            basis: &basis,
            grid: resolved.grid.expect("grid"),
            nonlocal_grid,
            integrals: range_separated::Integrals::Dense,
            screening: Screening::default(),
            reference: if occupation.alpha == occupation.beta {
                range_separated::Reference::Restricted
            } else {
                range_separated::Reference::Unrestricted
            },
            scf: finite(resolved.scf),
            guess: None,
        },
        resolved.scf.guess,
    )
    .expect("the method")
}

fn nonlocal_grid_member() -> String {
    format!(r#","range_separated":{{"nonlocal_grid":{COARSE}}}"#)
}

/// **An ωB97X-V job is the range-separated driver called directly, to the
/// bit**, closed shell and radical, with the functional's constants and both
/// grids in the canonical document.
#[test]
fn a_wb97x_v_job_is_the_method_called_directly_to_the_bit() {
    let spec = closed(H2, "wb97x-v", &nonlocal_grid_member(), "");
    let result = run(&spec);
    assert_eq!(result.plan.level, "wB97X-V/STO-3G");
    let direct = driver(&spec, Box::new(Wb97xV), coarse());
    assert_eq!(
        result.energy.total.to_bits(),
        direct.outcome.energy_total.to_bits(),
        "{} against {}",
        result.energy.total,
        direct.outcome.energy_total
    );
    assert_eq!(result.energy.scf.to_bits(), result.energy.total.to_bits());
    assert!(result.dispersion.is_none(), "VV10 carries the dispersion");
    let record = result.diag.mean_field.as_ref().expect("the route's record");
    let split = record.range_separation.as_ref().expect("the split");
    assert_eq!(split.omega, wb97x_v::OMEGA);
    assert_eq!(
        split.short_range_exchange,
        wb97x_v::SHORT_RANGE_EXACT_EXCHANGE
    );
    assert_eq!(
        split.long_range_exchange,
        wb97x_v::LONG_RANGE_EXACT_EXCHANGE
    );
    assert_eq!(
        (wb97x_v::OMEGA, wb97x_v::SHORT_RANGE_EXACT_EXCHANGE),
        (0.3, 0.167)
    );
    let nonlocal = record.nonlocal.as_ref().expect("the nonlocal correlation");
    assert_eq!((nonlocal.b, nonlocal.c), (wb97x_v::VV10_B, wb97x_v::VV10_C));
    assert_eq!(
        nonlocal.energy.to_bits(),
        direct.outcome.evaluation.nonlocal.to_bits()
    );
    assert_eq!(nonlocal.grid.points, Some(direct.outcome.nonlocal_points));
    assert_eq!(
        (nonlocal.grid.radial, nonlocal.grid.angular_degree),
        (24, 11)
    );
    // A GGA: no floor on the semilocal grid.
    let quadrature = record.xc_grid.as_ref().expect("the grid");
    assert_eq!(quadrature.floor, None);
    assert_eq!(quadrature.points, Some(direct.outcome.points));
    println!("wB97X-V: H2/STO-3G {:.10} Eh", result.energy.total);

    // The canonical document: the functional's constants and both grids.
    let document = canonical(&spec);
    assert_eq!(document["method"]["functional"], "wB97X-V");
    let block = &document["method"]["range_separated"];
    assert_eq!(block["omega"], wb97x_v::OMEGA);
    assert_eq!(block["short_range_exchange"], 0.167);
    assert_eq!(block["long_range_exchange"], 1.0);
    assert_eq!(block["vv10_b"], wb97x_v::VV10_B);
    assert_eq!(block["vv10_c"], wb97x_v::VV10_C);
    assert_eq!(block["nonlocal_grid"]["radial"], 24);
    assert!(document["method"].get("dispersion").is_none());
    assert!(document["method"].get("nonlocal_correlation").is_none());
    // Spellings are one job; the default nonlocal grid is another; ωB97M-V
    // is another functional.
    for spelling in ["wB97X-V", "WB97XV", "ωB97X-V"] {
        assert_eq!(
            id(&spec),
            id(&closed(H2, spelling, &nonlocal_grid_member(), "")),
            "{spelling}"
        );
    }
    let default_grid = closed(H2, "wB97X-V", "", "");
    assert_ne!(id(&spec), id(&default_grid));
    assert_eq!(
        canonical(&default_grid)["method"]["range_separated"]["nonlocal_grid"]["radial"],
        range_separated::NONLOCAL_GRID.radial
    );
    assert_ne!(
        id(&spec),
        id(&closed(H2, "wB97M-V", &nonlocal_grid_member(), ""))
    );

    // The radical, unrestricted: the same driver, to the bit. The job raises
    // the iteration limit, since a radical on this driver can need more than
    // the default.
    let open = radical(
        "wB97X-V",
        &nonlocal_grid_member(),
        r#","engine":{"max_iterations":200}"#,
    );
    let result = run(&open);
    let direct = driver(&open, Box::new(Wb97xV), coarse());
    assert_eq!(
        result.energy.total.to_bits(),
        direct.outcome.energy_total.to_bits()
    );
    let iterations = match &direct.outcome.state {
        range_separated::Converged::Restricted(r) => r.iterations,
        range_separated::Converged::Unrestricted(r) => r.iterations,
    };
    assert_eq!(result.diag.iterations, iterations);
    assert!(result.diag.s_squared.is_some());
    println!(
        "wB97X-V: HeH/STO-3G {:.10} Eh in {} iterations",
        result.energy.total, result.diag.iterations
    );
}

/// **An ωB97X-D4 job is the same driver with no nonlocal term, and D4 on
/// the functional's own row added after it** — without `method.dispersion`,
/// which the name carries.
#[test]
fn a_wb97x_d4_job_is_the_driver_without_vv10_plus_d4_on_its_own_row() {
    let spec = closed(H2, "wB97X-D4", "", "");
    let result = run(&spec);
    // The name carries the model: no "+D4" beside it.
    assert_eq!(result.plan.level, "wB97X-D4/STO-3G");
    let direct = driver(&spec, Box::new(Wb97xD4), range_separated::NONLOCAL_GRID);
    assert_eq!(
        result.energy.scf.to_bits(),
        direct.outcome.energy_total.to_bits(),
        "{} against {}",
        result.energy.scf,
        direct.outcome.energy_total
    );
    let mol = molecule(&spec);
    let row = d4::parameters_for_functional("wB97X-D4").expect("row");
    let found = d4::run(
        &Ctx::new(),
        &mol.atoms,
        0,
        &row,
        d4::default_cutoffs(),
        Derivatives::Energy,
    )
    .expect("d4");
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(direct.outcome.energy_total)
            .expect("sum")
            .to_bits()
    );
    assert!(found.energy < 0.0);
    let block = result.dispersion.as_ref().expect("the D4 block");
    assert_eq!(block.model, "d4");
    assert_eq!(block.parameters_label, row.label);
    assert_eq!(block.parameters.s8.to_bits(), row.s8.to_bits());
    assert_eq!(block.energy.to_bits(), found.energy.to_bits());
    // No nonlocal correlation ran, and none is recorded.
    let record = result.diag.mean_field.as_ref().expect("the route's record");
    assert!(record.nonlocal.is_none());
    let split = record.range_separation.as_ref().expect("the split");
    assert_eq!(split.short_range_exchange, 0.167);
    // The semilocal part is ωB97X-V's: the two differ by the VV10 term's
    // effect alone, which is not zero.
    let with_vv10 = run(&closed(H2, "wB97X-V", &nonlocal_grid_member(), ""));
    assert!((with_vv10.energy.total - result.energy.scf).abs() > 1e-4);
    println!(
        "wB97X-D4: H2/STO-3G scf {:.10}, D4 {:.3e}, total {:.10} Eh",
        result.energy.scf, found.energy, result.energy.total
    );

    // Written back: the model, the exchange split, and no VV10 member.
    let document = canonical(&spec);
    assert_eq!(document["method"]["functional"], "wB97X-D4");
    assert_eq!(document["method"]["dispersion"], "d4");
    let block = &document["method"]["range_separated"];
    assert_eq!(block["omega"], 0.3);
    for absent in ["vv10_b", "vv10_c", "nonlocal_grid"] {
        assert!(block.get(absent).is_none(), "{absent}");
    }
    // The model spelled out is the same job, as is another spelling.
    assert_eq!(
        id(&spec),
        id(&closed(H2, "wB97X-D4", r#","dispersion":"d4""#, ""))
    );
    assert_eq!(id(&spec), id(&closed(H2, "ωb97x-d4", "", "")));
    assert_ne!(id(&spec), id(&closed(H2, "wB97X-V", "", "")));

    // Another model, and a member of a term the functional does not have.
    for model in ["d3bj", "d3bj-atm"] {
        let other = closed(H2, "wB97X-D4", &format!(r#","dispersion":"{model}""#), "");
        for error in refusals(&other) {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{model}: {text}");
            assert!(text.contains("wB97X-D4") && text.contains(model), "{text}");
        }
    }
    for (member, field) in [
        (r#""vv10_b":6.0"#, "method.range_separated.vv10_b"),
        (r#""vv10_c":0.01"#, "method.range_separated.vv10_c"),
        (
            r#""nonlocal_grid":{"radial":24,"angular_degree":11}"#,
            "method.range_separated.nonlocal_grid",
        ),
        (r#""omega":0.25"#, "method.range_separated.omega"),
    ] {
        let other = closed(
            H2,
            "wB97X-D4",
            &format!(r#","range_separated":{{{member}}}"#),
            "",
        );
        for error in refusals(&other) {
            assert_eq!(error.code(), "INVALID_INPUT", "{member}: {error}");
            assert!(error.to_string().contains(field), "{member}: {error}");
        }
    }
}

fn b97m_v_members() -> String {
    format!(r#","nonlocal_correlation":{{"grid":{COARSE}}}"#)
}

/// **A B97M-V job is `NonlocalXcContribution` beside the native driver, to
/// the bit**: restricted and unrestricted, dense and fitted Coulomb.
#[test]
fn a_b97m_v_job_is_the_contribution_beside_the_native_driver_to_the_bit() {
    for (spelling, engine, restricted) in [
        ("b97m-v", "", true),
        ("B97M-V", r#","engine":{"fock":"df"}"#, true),
        ("B97M-V", "", false),
    ] {
        let spec = if restricted {
            closed(H2, spelling, &b97m_v_members(), engine)
        } else {
            radical(spelling, &b97m_v_members(), engine)
        };
        let result = run(&spec);
        assert_eq!(result.plan.level, "B97M-V/STO-3G");
        let ctx = Ctx::new();
        let resolved = workflow::resolve(&spec).expect("resolve");
        let grid = resolved.grid.expect("grid");
        assert_eq!(
            (grid.radial, grid.angular_degree),
            (b97m_v::MINIMUM_RADIAL, b97m_v::MINIMUM_ANGULAR_DEGREE)
        );
        assert_eq!(
            (b97m_v::MINIMUM_RADIAL, b97m_v::MINIMUM_ANGULAR_DEGREE),
            (75, 29)
        );
        let mol = molecule(&spec);
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let term = NonlocalXcContribution::new(&ctx, &mol, &basis, Box::new(B97mV), grid, coarse())
            .expect("the contribution");
        let contribution = Some(&term as &dyn FockContribution);
        let engine = MdEngine::new();
        let (energy, iterations, energies) = if restricted {
            let direct = rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, contribution)
                .expect("rks");
            let energies = term
                .energies(&ctx, &Density::Restricted(&direct.density))
                .expect("energies");
            (direct.energy_total, direct.iterations, energies)
        } else {
            let direct = uhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, contribution)
                .expect("uks");
            let energies = term
                .energies(
                    &ctx,
                    &Density::Unrestricted {
                        alpha: &direct.alpha.density,
                        beta: &direct.beta.density,
                    },
                )
                .expect("energies");
            (direct.energy_total, direct.iterations, energies)
        };
        assert_eq!(
            result.energy.total.to_bits(),
            energy.to_bits(),
            "{} against {energy}",
            result.energy.total
        );
        assert_eq!(result.diag.iterations, iterations);
        assert!(result.dispersion.is_none(), "VV10 carries the dispersion");
        let record = result.diag.mean_field.as_ref().expect("the route's record");
        let quadrature = record.xc_grid.as_ref().expect("the grid");
        assert_eq!(quadrature.floor, Some((75, 29)));
        assert_eq!(quadrature.points, Some(term.points()));
        let nonlocal = record.nonlocal.as_ref().expect("the nonlocal correlation");
        assert_eq!(nonlocal.model, "VV10");
        assert_eq!((nonlocal.b, nonlocal.c), (b97m_v::VV10_B, b97m_v::VV10_C));
        assert_eq!(nonlocal.energy.to_bits(), energies.nonlocal.to_bits());
        assert!(nonlocal.energy != 0.0);
        assert_eq!(nonlocal.grid.points, Some(term.nonlocal_points()));
        // Not a range-separated hybrid: no split, no supplied interaction.
        assert!(record.range_separation.is_none() && record.interaction.is_none());
        assert_eq!(
            result.diag.s_squared.is_some(),
            !restricted,
            "an unrestricted state reports its spin"
        );
        println!(
            "B97M-V: {} {:.10} Eh, VV10 {:.6e} Eh, {iterations} iterations",
            if restricted { "closed" } else { "HeH" },
            result.energy.total,
            nonlocal.energy
        );
    }

    // The canonical document: the VV10 constants and the grid, written back.
    let spec = closed(H2, "B97M-V", "", "");
    let document = canonical(&spec);
    assert_eq!(document["method"]["functional"], "B97M-V");
    let block = &document["method"]["nonlocal_correlation"];
    assert_eq!(block["vv10_b"], b97m_v::VV10_B);
    assert_eq!(block["vv10_c"], b97m_v::VV10_C);
    assert_eq!(
        block["grid"]["radial"],
        range_separated::NONLOCAL_GRID.radial
    );
    assert_eq!(
        block["grid"]["angular_degree"],
        range_separated::NONLOCAL_GRID.angular_degree
    );
    assert_eq!(document["engine"]["grid"]["radial"], 75);
    assert_eq!(document["engine"]["grid"]["angular_degree"], 29);
    assert!(document["method"].get("range_separated").is_none());
    assert!(document["method"].get("dispersion").is_none());
    // The constants spelled out are the same job; a coarse grid is another;
    // a constant that is not the functional's is refused by field.
    assert_eq!(
        id(&spec),
        id(&closed(
            H2,
            "B97MV",
            r#","nonlocal_correlation":{"vv10_b":6.0,"vv10_c":0.01}"#,
            ""
        ))
    );
    assert_ne!(id(&spec), id(&closed(H2, "B97M-V", &b97m_v_members(), "")));
    for (member, field) in [
        (r#""vv10_b":5.0"#, "method.nonlocal_correlation.vv10_b"),
        (r#""vv10_c":0.02"#, "method.nonlocal_correlation.vv10_c"),
        (
            r#""grid":{"preset":"nope"}"#,
            "method.nonlocal_correlation.grid",
        ),
    ] {
        let other = closed(
            H2,
            "B97M-V",
            &format!(r#","nonlocal_correlation":{{{member}}}"#),
            "",
        );
        for error in refusals(&other) {
            assert_eq!(error.code(), "INVALID_INPUT", "{member}: {error}");
            assert!(error.to_string().contains(field), "{member}: {error}");
        }
    }
    // A grid below the floor, named by the job.
    // The finest named level reaches this floor, and runs as given.
    let fine = closed(H2, "B97M-V", "", r#","engine":{"grid":{"preset":"fine"}}"#);
    assert_eq!(canonical(&fine)["engine"]["grid"]["radial"], 90);
    let low = closed(
        H2,
        "B97M-V",
        "",
        r#","engine":{"grid":{"preset":"medium"}}"#,
    );
    for error in refusals(&low) {
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let text = error.to_string();
        assert!(
            text.contains("engine.grid") && text.contains("B97M-V"),
            "{text}"
        );
        assert!(
            text.contains(r#"{"radial": 75, "angular_degree": 29}"#),
            "{text}"
        );
        assert!(
            text.contains(r#"the named level "fine" reaches the floor"#),
            "{text}"
        );
    }
}

/// **A B97M-D4 job is the meta-GGA through the ordinary Kohn–Sham driver,
/// to the bit, plus D4 on its own row**, restricted and unrestricted.
#[test]
fn a_b97m_d4_job_is_the_functional_through_the_ordinary_driver_plus_d4() {
    for restricted in [true, false] {
        let spec = if restricted {
            closed(H2, "b97m-d4", "", "")
        } else {
            radical("B97M-D4", "", "")
        };
        let result = run(&spec);
        assert_eq!(result.plan.level, "B97M-D4/STO-3G");
        let ctx = Ctx::new();
        let resolved = workflow::resolve(&spec).expect("resolve");
        assert_eq!(resolved.spec.method.functional, "B97M-D4");
        assert_eq!(resolved.spec.method.dispersion.as_deref(), Some("d4"));
        let grid = resolved.grid.expect("grid");
        assert_eq!((grid.radial, grid.angular_degree), (75, 29));
        let mol = molecule(&spec);
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(B97mD4), grid).expect("xc");
        let contribution = Some(&xc as &dyn FockContribution);
        let engine = MdEngine::new();
        let scf = if restricted {
            rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, contribution)
                .expect("rks")
                .energy_total
        } else {
            uhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, contribution)
                .expect("uks")
                .energy_total
        };
        assert_eq!(result.energy.scf.to_bits(), scf.to_bits());
        let row = d4::parameters_for_functional("B97M-D4").expect("row");
        let found = d4::run(
            &ctx,
            &mol.atoms,
            0,
            &row,
            d4::default_cutoffs(),
            Derivatives::Energy,
        )
        .expect("d4");
        assert_eq!(
            result.energy.total.to_bits(),
            found.add_to_energy(scf).expect("sum").to_bits()
        );
        let block = result.dispersion.as_ref().expect("the D4 block");
        assert_eq!(block.model, "d4");
        assert_eq!(block.parameters_label, row.label);
        let record = result.diag.mean_field.as_ref().expect("the grid's record");
        assert_eq!(record.xc_grid.as_ref().expect("grid").floor, Some((75, 29)));
        assert!(record.nonlocal.is_none());
        println!(
            "B97M-D4: {} scf {scf:.10}, D4 {:.3e} Eh",
            if restricted { "H2" } else { "HeH" },
            found.energy
        );
    }
    // The model spelled out is the same job; the document carries it.
    let bare = closed(H2, "B97M-D4", "", "");
    assert_eq!(canonical(&bare)["method"]["dispersion"], "d4");
    assert_eq!(
        id(&bare),
        id(&closed(H2, "B97M-D4", r#","dispersion":"d4""#, ""))
    );
    assert_ne!(id(&bare), id(&closed(H2, "B97M-V", "", "")));
}

/// **B97M-D4's analytic gradient, D4 included, is the derivative of its
/// energy**, and an optimisation follows it downhill.
#[test]
fn a_b97m_d4_gradient_job_agrees_with_finite_differences_of_energy_jobs() {
    let result = run(&closed(H2, "B97M-D4", "", r#","task":{"prop":"gradient"}"#));
    let gradient = result.gradient.as_ref().expect("gradient");
    assert_eq!(gradient.method, "analytic");
    assert!(result.dispersion.as_ref().expect("D4").gradient_added);
    let step = 0.004;
    let displaced = |shift: f64| {
        let geom = format!("H 0 0 0\nH 0 0 {:.6}", 0.74 + shift);
        run(&closed(&geom, "B97M-D4", "", "")).energy.total
    };
    let numeric = (displaced(step) - displaced(-step)) / (2.0 * step / BOHR);
    let analytic = gradient.components[1][2];
    println!("B97M-D4: analytic {analytic:.8}, finite difference {numeric:.8}");
    assert!(
        (analytic - numeric).abs() < 2e-5,
        "analytic {analytic} against finite difference {numeric}"
    );
    assert!((gradient.components[0][2] + analytic).abs() < 1e-6);
    assert!(analytic.abs() > 1e-4, "the bond is at its minimum");

    // An optimisation follows the corrected surface downhill.
    let start = run(&closed(H2, "B97M-D4", "", ""));
    let relaxed = run(&closed(H2, "B97M-D4", "", r#","task":{"prop":"optimize"}"#));
    assert!(relaxed.opt.as_ref().expect("optimisation").converged);
    assert!(relaxed.energy.total < start.energy.total);
    assert!(relaxed.dispersion.is_some());
}

/// **Everything the four cannot answer is refused by name, from every entry
/// point.**
#[test]
fn what_the_family_cannot_answer_is_refused_by_name_from_every_entry_point() {
    // The three energy-only functionals: what ωB97M-V is refused.
    for name in ["wB97X-V", "wB97X-D4", "B97M-V"] {
        for (extra, needle) in [
            (r#","task":{"prop":"gradient"}"#, "task.prop"),
            (r#","task":{"prop":"optimize"}"#, "task.prop"),
            (r#","task":{"prop":"frequencies"}"#, "task.prop"),
            (r#","task":{"prop":"polarizability"}"#, "task.prop"),
            (r#","task":{"prop":"excitations"}"#, name),
            (r#","engine":{"cholesky_threshold":1e-6}"#, name),
            (r#","task":{"localize":"boys"}"#, "task.localize"),
            (r#","task":{"target":"1 kcal/mol"}"#, "task.target"),
        ] {
            for error in refusals(&closed(H2, name, "", extra)) {
                let text = error.to_string();
                assert_eq!(error.code(), "UNSUPPORTED", "{name} {extra}: {text}");
                assert!(text.contains(name), "{name} {extra}: {text}");
                assert!(text.contains(needle), "{name} {extra}: {text}");
            }
        }
        for (method, needle) in [
            ("ROHF", "ROHF"),
            ("X2C-RKS", "X2C"),
            ("ECP-RKS", "effective core potential"),
            ("MP2", "method.method"),
        ] {
            let spec = job(
                H2,
                "",
                &format!(r#""method":"{method}","functional":"{name}""#),
                "",
            );
            for error in refusals(&spec) {
                let text = error.to_string();
                assert_eq!(error.code(), "UNSUPPORTED", "{name} {method}: {text}");
                assert!(text.contains(needle), "{name} {method}: {text}");
            }
        }
        let solvated = closed(H2, name, r#","solvent":"water""#, "");
        for error in refusals(&solvated) {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{text}");
            assert!(text.contains(name) && text.contains("solvent"), "{text}");
        }
    }
    // The range-separated pair: no fitted, seminumerical or screened build.
    for name in ["wB97X-V", "wB97X-D4"] {
        for (extra, needle) in [
            (r#","engine":{"fock":"df"}"#, "engine.fock"),
            (
                r#","engine":{"exchange":"seminumerical"}"#,
                "engine.exchange",
            ),
            (
                r#","engine":{"screening":"density","fock":"direct"}"#,
                "engine.screening",
            ),
        ] {
            for error in refusals(&closed(H2, name, "", extra)) {
                let text = error.to_string();
                assert_eq!(error.code(), "UNSUPPORTED", "{name} {extra}: {text}");
                assert!(text.contains(name) && text.contains(needle), "{text}");
            }
        }
    }
    // B97M-V: a meta-GGA beside a supplied exchange build.
    for extra in [
        r#","engine":{"exchange":"seminumerical"}"#,
        r#","engine":{"screening":"density","fock":"direct"}"#,
    ] {
        for error in refusals(&closed(H2, "B97M-V", "", extra)) {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{extra}: {text}");
            assert!(
                text.contains("B97M-V") && text.contains("meta-GGA"),
                "{text}"
            );
        }
    }
    // The two with VV10 take no dispersion correction, in the library's words.
    for name in ["wB97X-V", "B97M-V"] {
        for model in ["d3bj", "d4"] {
            let spec = closed(H2, name, &format!(r#","dispersion":"{model}""#), "");
            for error in refusals(&spec) {
                let text = error.to_string();
                assert_eq!(error.code(), "UNSUPPORTED", "{name} {model}: {text}");
                assert!(text.contains(name) && text.contains("VV10"), "{text}");
            }
        }
    }
    // B97M-D4: what SCAN is refused, the Hessian routes, and another model.
    for (method, extra, needle) in [
        ("RHF", r#","task":{"prop":"frequencies"}"#, "frequencies"),
        ("RHF", r#","task":{"prop":"saddle"}"#, "saddle"),
        ("RHF", r#","task":{"prop":"irc"}"#, "irc"),
        ("RHF", r#","task":{"prop":"anharmonic"}"#, "anharmonic"),
        (
            "RHF",
            r#","task":{"prop":"polarizability"}"#,
            "polarizability",
        ),
        ("RHF", r#","task":{"prop":"excitations"}"#, "excitations"),
        (
            "RHF",
            r#","engine":{"exchange":"seminumerical"}"#,
            "meta-GGA",
        ),
        ("RHF", r#","task":{"target":"1 kcal/mol"}"#, "task.target"),
        ("X2C-RKS", "", "X2C"),
        ("ECP-RKS", "", "effective core potential"),
        ("ROHF", "", "ROHF"),
    ] {
        let spec = job(
            H2,
            "",
            &format!(r#""method":"{method}","functional":"B97M-D4""#),
            extra,
        );
        for error in refusals(&spec) {
            let text = error.to_string();
            assert_eq!(error.code(), "UNSUPPORTED", "{method} {extra}: {text}");
            assert!(text.contains("B97M-D4"), "{method} {extra}: {text}");
            assert!(text.contains(needle), "{method} {extra}: {text}");
        }
    }
    for error in refusals(&closed(H2, "B97M-D4", r#","dispersion":"d3bj""#, "")) {
        let text = error.to_string();
        assert_eq!(error.code(), "UNSUPPORTED", "{text}");
        assert!(text.contains("B97M-D4") && text.contains("d3bj"), "{text}");
    }
    // The blocks on a functional that is not theirs.
    for (functional, members, field) in [
        (
            "PBE",
            r#","nonlocal_correlation":{}"#,
            "method.nonlocal_correlation",
        ),
        (
            "wB97X-V",
            r#","nonlocal_correlation":{"vv10_b":6.0}"#,
            "method.nonlocal_correlation",
        ),
        (
            "B97M-V",
            r#","range_separated":{"omega":0.3}"#,
            "method.range_separated",
        ),
        (
            "B97M-D4",
            r#","nonlocal_correlation":{"vv10_b":6.0}"#,
            "method.nonlocal_correlation",
        ),
    ] {
        for error in refusals(&closed(H2, functional, members, "")) {
            assert_eq!(error.code(), "INVALID_INPUT", "{functional}: {error}");
            assert!(error.to_string().contains(field), "{functional}: {error}");
        }
    }
}

/// **A radical that exhausts the iteration limit fails with the ordinary
/// `SCF_NO_CONV`**: the job layer does not raise the limit for a functional.
#[test]
fn a_run_that_exhausts_the_iteration_limit_is_the_ordinary_scf_failure() {
    let spec = radical("wB97X-D4", "", r#","engine":{"max_iterations":3}"#);
    let error = refusal(workflow::execute(&Ctx::new(), &spec));
    assert_eq!(error.code(), "SCF_NO_CONV", "{error}");
}

/// **No run id recorded before these names existed moves**, no document
/// that names none of them gains a key, and the capabilities document lists
/// the four with what they are.
#[test]
fn existing_run_ids_are_unchanged_and_the_family_is_listed() {
    const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
    let water = |extra: &str| {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":{geom}}},"method":{{"method":"RHF"{extra},"basis":"STO-3G"}}}}"#,
            geom = serde_json::to_string(WATER).expect("geometry"),
        ))
        .expect("job")
    };
    // Recorded by `mean_field_route_jobs` with a build that predates them.
    let bare = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"}}"#).expect("job");
    assert_eq!(id(&bare), "4763de7f");
    for (functional, recorded) in [
        ("PBE", "cecfdf8e"),
        ("B3LYP", "08d6ad4f"),
        ("PBE0", "9e6c0f8d"),
    ] {
        let spec = water(&format!(r#","functional":"{functional}""#));
        assert_eq!(id(&spec), recorded, "{}", spec.to_json().expect("json"));
        let document = canonical(&spec);
        for absent in ["nonlocal_correlation", "range_separated", "dispersion"] {
            assert!(document["method"].get(absent).is_none(), "{absent}");
        }
    }
    // ωB97M-V and SCAN are the jobs they were: their documents gain no key.
    let scan = canonical(&closed(H2, "SCAN", "", ""));
    assert!(scan["method"].get("dispersion").is_none());
    assert!(scan["method"].get("nonlocal_correlation").is_none());
    let wb97m_v = canonical(&closed(H2, "wB97M-V", "", ""));
    assert!(wb97m_v["method"].get("dispersion").is_none());
    assert!(wb97m_v["method"].get("nonlocal_correlation").is_none());
    assert_eq!(wb97m_v["method"]["range_separated"]["vv10_b"], 6.0);

    let document = workflow::capabilities_document().expect("capabilities");
    let functionals = &document["mean_field"]["functionals"];
    assert_eq!(
        functionals["wB97X-V"]["parameters"]["short_range_exchange"],
        0.167
    );
    assert_eq!(functionals["B97M-V"]["grid_floor"]["radial"], 75);
    assert_eq!(functionals["B97M-D4"]["grid_floor"]["angular_degree"], 29);
    let definition = functionals["wB97X-D4"]["definition"]
        .as_str()
        .expect("definition");
    assert!(definition.contains("Najibi") && definition.contains("PySCF"));
    assert!(
        functionals["wB97X-V"]["local_correlation"]
            .as_str()
            .expect("convention")
            .contains("unverified convention")
    );
    assert!(
        functionals["wB97X-V"]["open_shell"]
            .as_str()
            .expect("statement")
            .contains("SCF_NO_CONV")
    );
    assert_eq!(
        document["dispersion"]["d4_by_name"]["functionals"],
        serde_json::json!(["wB97X-D4", "B97M-D4"])
    );
}
