//! The r²SCAN family — `r2SCAN`, `r2SCANh`, `r2SCAN0`, `r2SCAN50` — through
//! the job layer, routed as SCAN is.
//!
//! - **The library, to the bit.** A job is the functional through the
//!   ordinary Kohn–Sham driver on the grid the job layer resolved: the
//!   family's floor, `(150, 29)`, since the job named none; restricted and
//!   unrestricted, the meta-GGA and its global hybrids.
//! - **Finite differences.** The analytic gradient a job reports against the
//!   central difference of two energy jobs, for r²SCAN and for a hybrid.
//! - **Derivative jobs.** An optimisation and the frequencies from a Hessian
//!   of central differences of analytic gradients run, as SCAN's do.
//! - **Dispersion.** D3(BJ) and D4 resolve each member's own vendored row.
//! - **Refusals.** Everything SCAN is refused, by name, with the member's
//!   own name in the message; a plane-wave cell job among them (only SCAN
//!   is wired there).
//! - **Identity.** Spellings of one name are one job; a job that names
//!   another functional gains no key.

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
use qemicore_dft::dispersion::d3::{self, Cutoffs, Derivatives, Parameters};
use qemicore_dft::dispersion::d4;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::r2scan::{
    MINIMUM_ANGULAR_DEGREE, MINIMUM_RADIAL, R2scan, R2scan0, R2scan50, R2scanh,
};
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::{rhf, uhf};

const H2: &str = "H 0 0 0\nH 0 0 0.74";
const OH: &str = "O 0 0 0\nH 0 0 0.97";
const BOHR: f64 = 0.529_177_210_903;

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A job on `geom` in STO-3G with a member of the family.
fn family(geom: &str, functional: &str, method: &str, extra: &str) -> JobSpec {
    job(
        geom,
        &format!(
            r#""method":{{"method":"{method}","functional":"{functional}","basis":"STO-3G"}}{extra}"#
        ),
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

fn member(name: &str) -> Box<dyn Functional> {
    match name {
        "r2SCAN" => Box::new(R2scan),
        "r2SCANh" => Box::new(R2scanh),
        "r2SCAN0" => Box::new(R2scan0),
        "r2SCAN50" => Box::new(R2scan50),
        other => panic!("no member {other}"),
    }
}

const FAMILY: [(&str, f64); 4] = [
    ("r2SCAN", 0.0),
    ("r2SCANh", 0.10),
    ("r2SCAN0", 0.25),
    ("r2SCAN50", 0.50),
];

/// **Every member is its functional through the restricted Kohn–Sham
/// driver, to the bit**, on the family's floor, which the result records.
#[test]
fn a_family_job_is_the_functional_called_directly_to_the_bit() {
    let mut energies = Vec::new();
    for (name, exact) in FAMILY {
        let spec = family(H2, &name.to_ascii_lowercase(), "RHF", "");
        let result = run(&spec);
        assert_eq!(result.plan.level, format!("{name}/STO-3G"));

        let ctx = Ctx::new();
        let resolved = workflow::resolve(&spec).expect("resolve");
        assert_eq!(resolved.spec.method.functional, name);
        let grid = resolved.grid.expect("a functional has a grid");
        assert_eq!(
            (grid.radial, grid.angular_degree),
            (MINIMUM_RADIAL, MINIMUM_ANGULAR_DEGREE)
        );
        assert_eq!((MINIMUM_RADIAL, MINIMUM_ANGULAR_DEGREE), (150, 29));
        let mol = molecule(&spec);
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let functional = member(name);
        assert_eq!(functional.name(), name);
        assert_eq!(functional.exact_exchange(), exact, "{name}");
        let xc = XcContribution::new(&ctx, &mol, &basis, functional, grid).expect("quadrature");
        let direct = rhf::run_with(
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
            direct.energy_total.to_bits(),
            "{name}: {} against {}",
            result.energy.total,
            direct.energy_total
        );
        assert_eq!(result.diag.iterations, direct.iterations);
        let record = result.diag.mean_field.as_ref().expect("the route's record");
        let quadrature = record.xc_grid.as_ref().expect("the grid");
        assert_eq!(quadrature.radial, MINIMUM_RADIAL);
        assert_eq!(quadrature.angular_degree, MINIMUM_ANGULAR_DEGREE);
        assert_eq!(quadrature.points, Some(xc.points()));
        assert_eq!(
            quadrature.floor,
            Some((MINIMUM_RADIAL, MINIMUM_ANGULAR_DEGREE))
        );
        assert!(record.density_corrected.is_none());
        assert!((result.diag.xc_electrons.expect("electrons") - 2.0).abs() < 1e-6);
        println!("{name}: H2/STO-3G {:.10} Eh", result.energy.total);
        energies.push(result.energy.total);
    }
    // Four functionals, four energies.
    for (i, a) in energies.iter().enumerate() {
        for b in &energies[i + 1..] {
            assert!((a - b).abs() > 1e-5, "{a} {b}");
        }
    }
}

/// **An open shell runs unrestricted, to the bit**: the hydroxyl radical
/// with r²SCAN and with the 25 per cent hybrid.
#[test]
fn an_unrestricted_job_is_the_functional_called_directly_to_the_bit() {
    for name in ["r2SCAN", "r2SCAN0"] {
        let spec = JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":{geom},"mult":2}},"method":{{"method":"UHF","functional":"{name}","basis":"STO-3G"}}}}"#,
            geom = serde_json::to_string(OH).expect("geometry"),
        ))
        .expect("job document");
        let result = run(&spec);
        assert_eq!(result.plan.level, format!("{name}/STO-3G"));
        let ctx = Ctx::new();
        let resolved = workflow::resolve(&spec).expect("resolve");
        let grid = resolved.grid.expect("grid");
        let mol = molecule(&spec);
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let xc = XcContribution::new(&ctx, &mol, &basis, member(name), grid).expect("quadrature");
        let direct = uhf::run_with(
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
            direct.energy_total.to_bits(),
            "{name}"
        );
        assert!((result.diag.xc_electrons.expect("electrons") - 9.0).abs() < 1e-5);
    }
}

/// **The grid is resolved, then hashed**: the floor when none is named, a
/// refusal naming the floor for a grid below it, the name's spellings one
/// job.
#[test]
fn a_family_job_resolves_its_grid_to_the_floor_and_refuses_a_named_level() {
    let bare = family(H2, "r2SCAN", "RHF", "");
    let document = canonical(&bare);
    assert_eq!(document["method"]["functional"], "r2SCAN");
    assert_eq!(document["engine"]["grid"]["radial"], 150);
    assert_eq!(document["engine"]["grid"]["angular_degree"], 29);
    for absent in ["density", "density_sensitivity"] {
        assert!(document["method"].get(absent).is_none(), "{absent}");
    }
    let spelled = family(
        H2,
        "r2SCAN",
        "RHF",
        r#","engine":{"grid":{"radial":150,"angular_degree":29}}"#,
    );
    assert_eq!(id(&bare), id(&spelled));
    for spelling in ["r2scan", "R2SCAN", "R2scan"] {
        assert_eq!(
            id(&bare),
            id(&family(H2, spelling, "RHF", "")),
            "{spelling}"
        );
    }
    // The four members are four jobs, and none is SCAN's.
    let mut seen = vec![id(&family(H2, "SCAN", "RHF", ""))];
    for (name, _) in FAMILY {
        let this = id(&family(H2, name, "RHF", ""));
        assert!(!seen.contains(&this), "{name}");
        seen.push(this);
    }
    for grid in [
        r#"{"preset":"coarse"}"#,
        r#"{"preset":"medium"}"#,
        r#"{"preset":"fine"}"#,
        r#"{"radial":149,"angular_degree":29}"#,
        r#"{"radial":150,"angular_degree":27}"#,
    ] {
        let spec = family(
            H2,
            "r2SCAN0",
            "RHF",
            &format!(r#","engine":{{"grid":{grid}}}"#),
        );
        for error in refusals(&spec) {
            assert_eq!(error.code(), "INVALID_INPUT", "{grid}: {error}");
            let text = error.to_string();
            assert!(text.contains("engine.grid"), "{grid}: {text}");
            assert!(text.contains("r2SCAN0"), "{grid}: {text}");
            assert!(
                text.contains(r#"{"radial": 150, "angular_degree": 29}"#),
                "{grid}: {text}"
            );
        }
    }
}

/// **The analytic gradient of a job is the derivative of its energy**, for
/// the meta-GGA and for a hybrid of it.
#[test]
fn a_gradient_job_agrees_with_finite_differences_of_energy_jobs() {
    for name in ["r2SCAN", "r2SCAN0"] {
        let result = run(&family(H2, name, "RHF", r#","task":{"prop":"gradient"}"#));
        let gradient = result.gradient.as_ref().expect("gradient");
        assert_eq!(gradient.method, "analytic");
        let step = 0.004;
        let displaced = |shift: f64| {
            let geom = format!("H 0 0 0\nH 0 0 {:.6}", 0.74 + shift);
            run(&family(&geom, name, "RHF", "")).energy.total
        };
        let numeric = (displaced(step) - displaced(-step)) / (2.0 * step / BOHR);
        let analytic = gradient.components[1][2];
        println!("{name}: analytic {analytic:.8}, finite difference {numeric:.8}");
        assert!(
            (analytic - numeric).abs() < 2e-5,
            "{name}: analytic {analytic} against finite difference {numeric}"
        );
        assert!((gradient.components[0][2] + analytic).abs() < 1e-6);
        assert!(analytic.abs() > 1e-4, "{name}: the bond is at its minimum");
    }
}

/// **An optimisation and the frequencies run as SCAN's do**: the bond
/// relaxes to a lower energy, and the Hessian is central differences of
/// analytic gradients, named so on the result.
#[test]
fn an_optimisation_and_the_frequencies_run_from_analytic_gradients() {
    let start = run(&family(H2, "r2SCAN", "RHF", ""));
    let relaxed = run(&family(
        H2,
        "r2SCAN",
        "RHF",
        r#","task":{"prop":"optimize"}"#,
    ));
    let opt = relaxed.opt.as_ref().expect("optimisation");
    assert!(opt.converged);
    assert!(relaxed.energy.total < start.energy.total);

    let result = run(&family(
        H2,
        "r2SCAN",
        "RHF",
        r#","task":{"prop":"frequencies"}"#,
    ));
    let freq = result.freq.as_ref().expect("frequencies");
    let stretch = freq
        .wavenumbers
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    println!("r2SCAN/STO-3G H2 stretch: {stretch:.1} cm-1");
    assert!((3000.0..7000.0).contains(&stretch), "{stretch}");
    let statement = result
        .warnings
        .iter()
        .find(|warning| warning.code == "SEMI_NUMERICAL_HESSIAN")
        .expect("the route's statement");
    assert!(
        statement.message.contains("r2SCAN"),
        "{}",
        statement.message
    );
}

/// **D3(BJ) and D4 resolve each member's own vendored row**, and the total
/// is the library's sum on the untouched Kohn–Sham energy.
#[test]
fn dispersion_resolves_each_members_own_row() {
    let ctx = Ctx::new();
    for (name, _) in FAMILY {
        let plain = run(&family(H2, name, "RHF", ""));
        let spec = job(
            H2,
            &format!(
                r#""method":{{"method":"RHF","functional":"{name}","basis":"STO-3G","dispersion":"d4"}}"#
            ),
        );
        let result = run(&spec);
        assert_eq!(result.plan.level, format!("{name}+D4/STO-3G"));
        assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
        let mol = molecule(&spec);
        let row = d4::parameters_for_functional(name).expect("row");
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
            found
                .add_to_energy(plain.energy.scf)
                .expect("sum")
                .to_bits(),
            "{name}"
        );
        let block = result.dispersion.as_ref().expect("block");
        assert_eq!(block.parameters_label, row.label, "{name}");
        assert_eq!(block.parameters.s8.to_bits(), row.s8.to_bits(), "{name}");
    }
    // D3(BJ), for the meta-GGA itself.
    let spec = job(
        H2,
        r#""method":{"method":"RHF","functional":"r2SCAN","basis":"STO-3G","dispersion":"d3bj"}"#,
    );
    let result = run(&spec);
    let plain = run(&family(H2, "r2SCAN", "RHF", ""));
    let row = Parameters::for_functional("r2SCAN").expect("row");
    let found = d3::run(
        &ctx,
        &molecule(&spec).atoms,
        &row,
        Cutoffs::default(),
        Derivatives::Energy,
    )
    .expect("d3");
    assert_eq!(result.plan.level, "r2SCAN+D3BJ/STO-3G");
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
}

/// **What the family has no kernel for is refused from the door, by name**,
/// exactly where SCAN is.
#[test]
fn what_the_family_cannot_answer_is_refused_by_name_from_every_entry_point() {
    for (name, method, extra, needle) in [
        (
            "r2SCAN",
            "RHF",
            r#","task":{"prop":"frequencies"},"engine":{"ir_response":"analytic"}"#,
            "analytic IR",
        ),
        (
            "r2SCAN",
            "RHF",
            r#","task":{"prop":"frequencies"},"engine":{"raman_step":0.01}"#,
            "Raman",
        ),
        (
            "r2SCAN0",
            "RHF",
            r#","task":{"prop":"saddle"},"engine":{"hessian_response":"analytic"}"#,
            "analytic Hessian",
        ),
        (
            "r2SCAN",
            "UHF",
            r#","task":{"prop":"frequencies"}"#,
            "unrestricted",
        ),
        (
            "r2SCANh",
            "RHF",
            r#","task":{"prop":"anharmonic"}"#,
            "anharmonic",
        ),
        (
            "r2SCAN",
            "RHF",
            r#","task":{"prop":"polarizability"}"#,
            "polarizability",
        ),
        (
            "r2SCAN50",
            "RHF",
            r#","task":{"prop":"hyperpolarizability"}"#,
            "hyperpolarizability",
        ),
        (
            "r2SCAN",
            "RHF",
            r#","task":{"prop":"excitations"}"#,
            "excitations",
        ),
        (
            "r2SCAN0",
            "RHF",
            r#","task":{"prop":"excitations"}"#,
            "excitations",
        ),
        (
            "r2SCAN0",
            "RHF",
            r#","engine":{"exchange":"seminumerical"}"#,
            "meta-GGA",
        ),
        (
            "r2SCAN",
            "RHF",
            r#","engine":{"screening":"density","fock":"direct"}"#,
            "meta-GGA",
        ),
        (
            "r2SCAN",
            "RHF",
            r#","task":{"target":"1 kcal/mol"}"#,
            "task.target",
        ),
        ("r2SCAN", "X2C-RKS", "", "X2C"),
        ("r2SCANh", "ROHF", "", "ROHF"),
    ] {
        for error in refusals(&family(H2, name, method, extra)) {
            let text = error.to_string();
            assert_eq!(
                error.code(),
                "UNSUPPORTED",
                "{name} {method} {extra}: {text}"
            );
            assert!(text.contains(name), "{name} {method} {extra}: {text}");
            assert!(text.contains(needle), "{name} {method} {extra}: {text}");
        }
    }
    // A solvent model, by name.
    let solvated = job(
        H2,
        r#""method":{"method":"RHF","functional":"r2SCAN","basis":"STO-3G","solvent":"water"}"#,
    );
    for error in refusals(&solvated) {
        let text = error.to_string();
        assert_eq!(error.code(), "UNSUPPORTED", "{text}");
        assert!(
            text.contains("r2SCAN") && text.contains("solvent"),
            "{text}"
        );
    }
    // A plane-wave cell job: only SCAN is wired there.
    let cell = JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": "H\n1.0\n3.7 0 0\n0 3.7 0\n0 0 3.7\nH\n1\nDirect\n0.5 0.5 0.5\n", "format": "poscar"},
            "method": {"method": "PW-DFT", "functional": "r2SCAN"},
            "cell": {"periodic": [true, true, true], "plane_wave": {
                "cutoff_ha": 4.0, "kmesh": {"divisions": [1, 1, 1]},
                "spin": {"polarised": true, "fixed_moment": 1.0},
                "allow_low_cutoff": true, "extra_bands": 1,
                "allow_functional_mismatch": true
            }}
        })
        .to_string(),
    )
    .expect("cell job");
    let error = refusal(workflow::execute(&Ctx::new(), &cell));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    let text = error.to_string();
    assert!(text.to_uppercase().contains("R2SCAN"), "{text}");
    assert!(text.contains("plane-wave engine"), "{text}");
    // The capabilities document lists the family with its floor.
    let document = workflow::capabilities_document().expect("capabilities");
    let text = document.to_string();
    assert!(text.contains("r2SCAN50"), "the family is listed");
    assert!(text.contains("3e-4"), "the floor's reason is stated");
}
