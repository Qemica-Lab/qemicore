//! Empirical dispersion through the job layer: `method.dispersion`.
//!
//! The models are validated where they live, in `qemicore-dft` (against the
//! upstream libraries' own tabulated energies and gradients). What is held
//! here is the wiring: that a Kohn–Sham job naming a correction reaches
//! `qemicore_dft::dispersion::{d3, d4}` with the row of its functional and
//! the molecule's charge; that `energy.total` is the library's
//! `add_to_energy` of the job's SCF energy and the gradient its
//! `add_to_gradient` of the job's SCF gradient; that the SCF itself is
//! untouched; and that everything the correction cannot be combined with is
//! refused by name.
//!
//! # The references
//!
//! - **Direct.** The correction is the library call on a molecule parsed
//!   from the same geometry, with the row the library gives for the
//!   functional, to the bit.
//! - **Identity.** The SCF energy and SCF gradient of a corrected job are
//!   those of the same job without the correction, to the bit: the
//!   correction has no Fock contribution. D4's EEQ charges sum to the
//!   molecule's charge, and every correction's gradient sums to zero
//!   (translational invariance).

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::report::markdown;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_dft::dispersion::d3::{self, Cutoffs, Derivatives, Parameters};
use qemicore_dft::dispersion::d4;
use qemicore_mol::Molecule;

const WATER: &str = "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467";

fn molecule(geom: &str, charge: i32, multiplicity: u32) -> Molecule {
    qemicore_mol::io::parse(
        geom,
        qemicore_mol::io::Format::classify(geom).expect("format"),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

fn job(geom: &str, charge: i32, multiplicity: u32, rest: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{},"charge":{charge},"mult":{multiplicity}}},{rest}}}"#,
        serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A Kohn–Sham job in STO-3G on the coarse grid, with `extra` method members.
fn ks(functional: &str, extra: &str, prop: &str) -> String {
    format!(
        r#""method":{{"method":"RHF","functional":"{functional}","basis":"STO-3G"{extra}}},"task":{{"prop":"{prop}"}},"engine":{{"grid":{{"preset":"coarse"}}}}"#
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

fn refusal(ctx: &Ctx, spec: &JobSpec) -> QError {
    match workflow::execute(ctx, spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was expected to be refused"),
    }
}

fn bits(values: &[[f64; 3]]) -> Vec<u64> {
    values.iter().flat_map(|v| v.map(f64::to_bits)).collect()
}

/// **A D3(BJ) energy is the library's sum.** PBE on water: `energy.scf` is
/// the uncorrected job's energy to the bit, `energy.total` is
/// `Dispersion::add_to_energy` of it, and the block is the library's result
/// with the vendored PBE row; the level names the correction.
#[test]
fn a_d3_energy_is_the_library_sum_on_the_untouched_scf() {
    let result = run(&job(
        WATER,
        0,
        1,
        &ks("PBE", r#","dispersion":"d3bj""#, "energy"),
    ));
    let plain = run(&job(WATER, 0, 1, &ks("PBE", "", "energy")));
    assert_eq!(result.plan.level, "PBE+D3BJ/STO-3G");
    assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
    let ctx = Ctx::new();
    let mol = molecule(WATER, 0, 1);
    let row = Parameters::for_functional("PBE").expect("row");
    let found = d3::run(
        &ctx,
        &mol.atoms,
        &row,
        Cutoffs::default(),
        Derivatives::Energy,
    )
    .expect("d3");
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    let block = result.dispersion.as_ref().expect("the dispersion block");
    assert_eq!(block.model, "d3bj");
    assert_eq!(block.parameters_label, row.label);
    assert_eq!(block.parameters.s8.to_bits(), row.s8.to_bits());
    assert_eq!(block.parameters.a1.to_bits(), row.a1.to_bits());
    assert_eq!(block.parameters.a2.to_bits(), row.a2.to_bits());
    assert_eq!(block.parameters.s9.to_bits(), 0.0_f64.to_bits());
    assert_eq!(block.energy.to_bits(), found.energy.to_bits());
    assert_eq!(block.two_body.to_bits(), found.two_body.to_bits());
    assert_eq!(block.three_body.to_bits(), 0.0_f64.to_bits());
    assert_eq!(block.coordination_numbers, found.coordination_numbers);
    assert!(block.charges.is_none() && block.total_charge.is_none());
    assert!(!block.gradient_added);
    assert_eq!(
        block
            .data
            .iter()
            .map(|f| f.file.as_str())
            .collect::<Vec<_>>(),
        ["d3-reference.txt", "d3bj-parameters.txt"]
    );
    // The manifest's hash is the hash of the file the library embeds.
    let parameters = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../data/dispersion/d3bj-parameters.txt"),
    )
    .expect("the vendored parameters");
    assert_eq!(
        blake3::hash(&parameters).to_hex().as_str(),
        block.data[1].blake3
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.contains("dispersion correction's own error"))
    );
    println!(
        "water PBE/STO-3G D3(BJ): E_disp {:.10} Ha, total {:.10}",
        block.energy, result.energy.total
    );
    assert!(block.energy < 0.0);
    let report = markdown::render(&result).expect("report");
    assert!(report.contains("E(dispersion, d3bj)"), "{report}");
}

/// **D4 takes the molecule's charge.** PBE0 on hydroxide: the block is
/// `d4::run` with the total charge −1, its EEQ charges sum to −1, and the
/// three-body term is on, as the D4 rows were fitted.
#[test]
fn d4_takes_the_total_charge_and_its_charges_sum_to_it() {
    let geom = "O 0 0 0\nH 0 0 0.97";
    let result = run(&job(
        geom,
        -1,
        1,
        &ks("PBE0", r#","dispersion":"D4""#, "energy"),
    ));
    let plain = run(&job(geom, -1, 1, &ks("PBE0", "", "energy")));
    let ctx = Ctx::new();
    let mol = molecule(geom, -1, 1);
    let row = d4::parameters_for_functional("PBE0").expect("row");
    let found = d4::run(
        &ctx,
        &mol.atoms,
        -1,
        &row,
        d4::default_cutoffs(),
        Derivatives::Energy,
    )
    .expect("d4");
    assert_eq!(result.plan.level, "PBE0+D4/STO-3G");
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    let block = result.dispersion.as_ref().expect("block");
    assert_eq!(block.model, "d4");
    assert_eq!(block.total_charge, Some(-1));
    assert_eq!(block.charges, found.charges);
    assert_eq!(block.parameters.s9.to_bits(), row.s9.to_bits());
    assert_eq!(block.three_body.to_bits(), found.three_body.to_bits());
    let charges = block.charges.as_ref().expect("EEQ charges");
    let sum: f64 = charges.iter().sum();
    assert!((sum + 1.0).abs() < 1e-10, "{sum}");
    // A neutral molecule's correction differs: the charge enters.
    let neutral = d4::run(
        &ctx,
        &mol.atoms,
        0,
        &row,
        d4::default_cutoffs(),
        Derivatives::Energy,
    )
    .expect("d4");
    assert_ne!(neutral.energy.to_bits(), block.energy.to_bits());
    assert_eq!(
        block
            .data
            .iter()
            .map(|f| f.file.as_str())
            .collect::<Vec<_>>(),
        ["d4-reference.txt", "eeq2019.txt", "d4bj-parameters.txt"]
    );
}

/// **The gradient carries the correction's gradient.** B3LYP on water with
/// the three-body term: the job's gradient is
/// `Dispersion::add_to_gradient` of the uncorrected job's analytic gradient,
/// to the bit, and the correction's own gradient sums to zero.
#[test]
fn a_gradient_is_the_scf_gradient_plus_the_library_gradient() {
    let result = run(&job(
        WATER,
        0,
        1,
        &ks("B3LYP", r#","dispersion":"d3bj-atm""#, "gradient"),
    ));
    let plain = run(&job(WATER, 0, 1, &ks("B3LYP", "", "gradient")));
    let ctx = Ctx::new();
    let mol = molecule(WATER, 0, 1);
    let row = Parameters::for_functional("B3LYP")
        .and_then(Parameters::with_three_body)
        .expect("row");
    let found = d3::run(
        &ctx,
        &mol.atoms,
        &row,
        Cutoffs::default(),
        Derivatives::Gradient,
    )
    .expect("d3");
    let scf_gradient = &plain.gradient.as_ref().expect("plain gradient").components;
    let gradient = result.gradient.as_ref().expect("gradient");
    assert_eq!(gradient.method, "analytic");
    assert_eq!(
        bits(&gradient.components),
        bits(&found.add_to_gradient(scf_gradient).expect("sum"))
    );
    assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
    let block = result.dispersion.as_ref().expect("block");
    assert!(block.gradient_added);
    assert!(block.three_body.abs() > 0.0);
    let own = found.gradient.as_ref().expect("dispersion gradient");
    for axis in 0..3 {
        let net: f64 = own.iter().map(|g| g[axis]).sum();
        assert!(net.abs() < 1e-14, "axis {axis}: {net}");
    }
}

/// **An optimisation minimises the corrected energy.** H₂ with PBE and D3(BJ)
/// converges, and its reported energy is the corrected one at the geometry
/// reached: `energy.total = energy.scf + dispersion.energy`, one addition.
#[test]
fn an_optimisation_minimises_the_corrected_energy() {
    let result = run(&job(
        "H 0 0 0\nH 0 0 0.75",
        0,
        1,
        &ks("PBE", r#","dispersion":"d3bj""#, "optimize"),
    ));
    let opt = result.opt.as_ref().expect("the optimisation block");
    assert!(opt.converged);
    let block = result.dispersion.as_ref().expect("block");
    assert!(block.gradient_added);
    assert_eq!(
        result.energy.total.to_bits(),
        (result.energy.scf + block.energy).to_bits()
    );
}

/// **Everything the correction cannot serve is refused by name**, by
/// `execute` and `plan` in the same words.
#[test]
fn every_unsupported_combination_is_refused_by_name() {
    let ctx = Ctx::new();
    let molecular = [
        (
            ks("wB97M-V", r#","dispersion":"d3bj""#, "energy"),
            "UNSUPPORTED",
            "wB97M-V",
        ),
        (
            ks("wB97M-V", r#","dispersion":"d4""#, "energy"),
            "UNSUPPORTED",
            "wB97M-V",
        ),
        (
            ks("SVWN", r#","dispersion":"d3bj""#, "energy"),
            "UNSUPPORTED",
            "PBE, PBE0, B3LYP, BLYP, SCAN and Hartree-Fock (HF)",
        ),
        (
            ks("SVWN", r#","dispersion":"d4""#, "energy"),
            "UNSUPPORTED",
            "SVWN",
        ),
        (
            r#""method":{"method":"MP2","basis":"STO-3G","dispersion":"d3bj"}"#.to_owned(),
            "UNSUPPORTED",
            "MP2",
        ),
        (
            ks("PBE", r#","dispersion":"d2""#, "energy"),
            "INVALID_INPUT",
            "method.dispersion",
        ),
        (
            ks("PBE", r#","dispersion":"d3bj""#, "polarizability"),
            "UNSUPPORTED",
            "No response",
        ),
        (
            ks("PBE", r#","dispersion":"d3bj""#, "dynamics"),
            "UNSUPPORTED",
            "dynamics",
        ),
        (
            r#""method":{"method":"RHF","functional":"PBE","basis":"STO-3G","dispersion":"d3bj"},"task":{"prop":"energy","target":"25 kcal/mol"}"#.to_owned(),
            "UNSUPPORTED",
            "accuracy contract",
        ),
        (
            r#""method":{"method":"RHF","basis":"STO-3G","dispersion":"d3bj","xc":{"exact":0.2,"terms":[[0.8,"slater"],[0.72,"b88-gradient"],[0.19,"vwn5"],[0.81,"lyp"]]}}"#.to_owned(),
            "UNSUPPORTED",
            "method.xc",
        ),
    ];
    for (rest, code, phrase) in molecular {
        let spec = job(WATER, 0, 1, &rest);
        let error = refusal(&ctx, &spec);
        assert_eq!(error.code(), code, "{rest}: {error}");
        assert!(error.to_string().contains(phrase), "{rest}: {error}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err(&rest)
                .to_string(),
            error.to_string(),
            "{rest}"
        );
        assert!(
            !workflow::remediation::for_error(&error, &spec).is_empty(),
            "{rest}: no remediation"
        );
    }
    // A periodic cell, by the engine's own door.
    let cell = JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": "H2\n1.0\n4 0 0\n0 4 0\n0 0 4\nH\n2\nDirect\n0 0 0\n0 0 0.19\n", "format": "poscar"},
            "method": {"method": "GTO-DFT", "functional": "PBE", "basis": "STO-3G", "dispersion": "d3bj"},
            "cell": {"periodic": [true, true, true], "gaussian": {"kmesh": [1, 1, 1]}}
        })
        .to_string(),
    )
    .expect("cell job");
    let error = refusal(&ctx, &cell);
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("dispersion"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// **The plan admits the correction's tables and names it**; a job without
/// one keeps its identity; the capability document describes the models from
/// the library's constants.
#[test]
fn the_plan_admits_the_correction_and_identities_hold() {
    let spec = job(
        WATER,
        0,
        1,
        &ks("PBE", r#","dispersion":"D3BJ""#, "gradient"),
    );
    let plain = job(WATER, 0, 1, &ks("PBE", "", "gradient"));
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let without = workflow::plan(&plain, u64::MAX).expect("plan");
    assert_eq!(plan.plan.level, "PBE+D3BJ/STO-3G");
    assert_eq!(plan.spec.method.dispersion.as_deref(), Some("d3bj"));
    assert_eq!(
        plan.memory.required_bytes - without.memory.required_bytes,
        d3::workspace_bytes(3, Derivatives::Gradient).expect("bytes")
    );
    assert_ne!(plan.run_id, without.run_id);
    let canonical = serde_json::to_string(&without.spec).expect("json");
    assert!(!canonical.contains("dispersion"), "{canonical}");

    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["dispersion"];
    assert_eq!(
        block["models"],
        serde_json::json!(["d3bj", "d3bj-atm", "d4"])
    );
    assert_eq!(
        block["functionals"],
        serde_json::json!(["PBE", "PBE0", "B3LYP", "B3LYP-G", "BLYP", "SCAN"])
    );
    assert!(
        block["hartree_fock"]
            .as_str()
            .expect("hf")
            .contains("Hartree-Fock")
    );
    assert_eq!(
        block["properties"],
        serde_json::json!([
            "energy",
            "gradient",
            "optimize",
            "frequencies",
            "saddle",
            "irc",
            "neb",
            "anharmonic"
        ])
    );
    assert!(
        block["environment"]
            .as_str()
            .expect("convention")
            .contains("Gaussian, ORCA")
    );
    assert_eq!(block["hessian"]["step_bohr"], 1e-4);
    assert_eq!(block["max_atoms"]["d3"], d3::MAX_ATOMS);
    assert_eq!(block["max_atoms"]["d4"], d4::MAX_ATOMS);
}

/// **Explicit damping parameters reach the energy and the gradient.** A
/// complete `method.dispersion_parameters` on PBE water: the correction is
/// the library's for `Parameters::resolve(None, override)`, the row is
/// labelled `custom`, the SCF is untouched, and the gradient job's gradient
/// is `add_to_gradient` of the uncorrected one with the same parameters.
#[test]
fn a_complete_override_is_the_library_call_for_energy_and_gradient() {
    use qemicore_dft::dispersion::d3::DampingOverride;
    let damping = DampingOverride::complete(0.9, 1.3, 0.35, 4.6, 0.0);
    let member = r#","dispersion":"d3bj","dispersion_parameters":{"s6":0.9,"s8":1.3,"a1":0.35,"a2":4.6,"s9":0.0}"#;
    let parameters = Parameters::resolve(None, &damping).expect("override");
    assert_eq!(parameters.label, "custom");
    let ctx = Ctx::new();
    let mol = molecule(WATER, 0, 1);

    let result = run(&job(WATER, 0, 1, &ks("PBE", member, "energy")));
    let plain = run(&job(WATER, 0, 1, &ks("PBE", "", "energy")));
    let row = run(&job(
        WATER,
        0,
        1,
        &ks("PBE", r#","dispersion":"d3bj""#, "energy"),
    ));
    let found = d3::run(
        &ctx,
        &mol.atoms,
        &parameters,
        Cutoffs::default(),
        Derivatives::Gradient,
    )
    .expect("d3");
    assert_eq!(result.energy.scf.to_bits(), plain.energy.scf.to_bits());
    assert_eq!(
        result.energy.total.to_bits(),
        found
            .add_to_energy(plain.energy.scf)
            .expect("sum")
            .to_bits()
    );
    let block = result.dispersion.as_ref().expect("block");
    assert_eq!(block.parameters_label, "custom");
    assert_eq!(block.parameters.s6.to_bits(), 0.9_f64.to_bits());
    assert_eq!(block.parameters.s8.to_bits(), 1.3_f64.to_bits());
    assert_eq!(block.parameters.a1.to_bits(), 0.35_f64.to_bits());
    assert_eq!(block.parameters.a2.to_bits(), 4.6_f64.to_bits());
    assert_eq!(block.energy.to_bits(), found.energy.to_bits());
    assert_ne!(
        block.energy.to_bits(),
        row.dispersion.as_ref().expect("row block").energy.to_bits(),
        "the override is not the vendored row"
    );

    let gradient = run(&job(WATER, 0, 1, &ks("PBE", member, "gradient")));
    let plain_gradient = run(&job(WATER, 0, 1, &ks("PBE", "", "gradient")));
    let scf_gradient = &plain_gradient
        .gradient
        .as_ref()
        .expect("plain gradient")
        .components;
    assert_eq!(
        bits(&gradient.gradient.as_ref().expect("gradient").components),
        bits(&found.add_to_gradient(scf_gradient).expect("sum"))
    );
    assert!(gradient.dispersion.as_ref().expect("block").gradient_added);
}

/// **A partial override is laid over the functional's row, and a complete
/// one serves a functional without a row.** D4 on B3LYP with `s8` alone:
/// the library's `resolve_parameters` for the row with that value replaced,
/// labelled `<row>+override`. SVWN has no row: a complete override corrects
/// it, a partial one is refused in the library's words. A composed
/// `method.xc` likewise takes a complete override.
#[test]
fn a_partial_override_keeps_the_row_and_a_complete_one_needs_none() {
    use qemicore_dft::dispersion::d3::DampingOverride;
    let ctx = Ctx::new();
    let mol = molecule(WATER, 0, 1);
    let damping = DampingOverride {
        s8: Some(2.5),
        ..DampingOverride::default()
    };
    let parameters = d4::resolve_parameters(Some("B3LYP"), &damping).expect("row + override");
    let row = d4::parameters_for_functional("B3LYP").expect("row");
    assert_eq!(parameters.label, format!("{}+override", row.label));
    let result = run(&job(
        WATER,
        0,
        1,
        &ks(
            "B3LYP",
            r#","dispersion":"d4","dispersion_parameters":{"s8":2.5}"#,
            "energy",
        ),
    ));
    let found = d4::run(
        &ctx,
        &mol.atoms,
        0,
        &parameters,
        d4::default_cutoffs(),
        Derivatives::Energy,
    )
    .expect("d4");
    let block = result.dispersion.as_ref().expect("block");
    assert_eq!(block.parameters_label, parameters.label);
    assert_eq!(block.parameters.s8.to_bits(), 2.5_f64.to_bits());
    assert_eq!(block.parameters.s6.to_bits(), row.s6.to_bits());
    assert_eq!(block.parameters.a1.to_bits(), row.a1.to_bits());
    assert_eq!(block.energy.to_bits(), found.energy.to_bits());

    let complete =
        r#","dispersion":"d3bj","dispersion_parameters":{"s6":1.0,"s8":0.5,"a1":0.4,"a2":4.5}"#;
    let local = run(&job(WATER, 0, 1, &ks("SVWN", complete, "energy")));
    let block = local.dispersion.as_ref().expect("block");
    assert_eq!(block.parameters_label, "custom");
    assert_eq!(block.parameters.s9.to_bits(), 0.0_f64.to_bits());
    assert!(block.energy < 0.0);
    let partial = refusal(
        &ctx,
        &job(
            WATER,
            0,
            1,
            &ks(
                "SVWN",
                r#","dispersion":"d3bj","dispersion_parameters":{"s8":0.5}"#,
                "energy",
            ),
        ),
    );
    assert!(matches!(partial, QError::Unsupported { .. }), "{partial}");

    let composed = format!(
        r#""method":{{"method":"RHF","basis":"STO-3G","xc":{{"exact":0.25,"terms":[[0.75,"pbe-x"],[1.0,"pbe-c"]]}}{complete}}},"engine":{{"grid":{{"preset":"coarse"}}}}"#
    );
    let custom = run(&job(WATER, 0, 1, &composed));
    assert_eq!(
        custom.dispersion.as_ref().expect("block").energy.to_bits(),
        block.energy.to_bits(),
        "the same complete override on the same geometry"
    );
    let unnamed = refusal(
        &ctx,
        &job(
            WATER,
            0,
            1,
            &composed.replace(
                r#""dispersion_parameters":{"s6":1.0,"s8":0.5,"a1":0.4,"a2":4.5}"#,
                r#""dispersion_parameters":{"s6":1.0}"#,
            ),
        ),
    );
    assert!(
        matches!(&unnamed, QError::Unsupported { what, .. } if what.contains("method.xc")),
        "{unnamed}"
    );
}

/// **The override enters the curvature, is part of the identity, and is
/// refused where it means nothing.** The frequency of H2 with a scaled
/// correction differs from the vendored row's; an empty block is the job
/// without it; parameters without a model, and a negative scale, are
/// refused by field.
#[test]
fn the_override_reaches_the_hessian_and_the_identity() {
    let ctx = Ctx::new();
    let h2 = "H 0 0 0\nH 0 0 0.75";
    let frequency = |extra: &str| {
        let result = run(&job(h2, 0, 1, &ks("PBE", extra, "frequencies")));
        assert!(result.dispersion.as_ref().expect("block").hessian.is_some());
        *result
            .freq
            .as_ref()
            .expect("frequencies")
            .wavenumbers
            .last()
            .expect("the stretch")
    };
    let row = frequency(r#","dispersion":"d3bj""#);
    let scaled = frequency(
        r#","dispersion":"d3bj","dispersion_parameters":{"s6":40.0,"s8":40.0,"a1":0.1,"a2":1.0}"#,
    );
    assert!(
        (row - scaled).abs() > 1e-3,
        "the stretch moved with the parameters: {row} against {scaled}"
    );

    let id = |extra: &str| {
        workflow::plan(&job(WATER, 0, 1, &ks("PBE", extra, "energy")), u64::MAX)
            .expect("plan")
            .run_id
    };
    let plain = id(r#","dispersion":"d3bj""#);
    assert_eq!(
        plain,
        id(r#","dispersion":"d3bj","dispersion_parameters":{}"#)
    );
    assert_ne!(
        plain,
        id(r#","dispersion":"d3bj","dispersion_parameters":{"s8":0.5}"#)
    );
    for (extra, field) in [
        (
            r#","dispersion_parameters":{"s8":0.5}"#,
            "method.dispersion_parameters",
        ),
        (
            r#","dispersion":"d3bj","dispersion_parameters":{"s6":-1.0}"#,
            "method.dispersion_parameters.s6",
        ),
    ] {
        let error = refusal(&ctx, &job(WATER, 0, 1, &ks("PBE", extra, "energy")));
        assert!(
            matches!(&error, QError::InvalidInput { field: f, .. } if f == field),
            "{extra}: {error}"
        );
    }
}
