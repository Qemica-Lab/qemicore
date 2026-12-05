//! SMD through the job layer: `method.solvent = "smd"`.
//!
//! The model is validated where it lives, in `qemicore-solv` (its tables
//! against the paper, the CDS areas against closed forms, the IEF-PCM
//! response against Born's ion). What is held here is the wiring: that a
//! `JobSpec` naming SMD reaches `qemicore_solv::smd::run` with the solvent,
//! solver and cavity it asked for; that the numbers the model returns — the
//! reaction field, the CDS term atom by atom, `Smd::free_energy` — are the
//! numbers the result carries; that the gas-phase energy `ΔG_EP` is taken
//! against is one this job converged; and that every request SMD cannot
//! answer is refused naming the model.
//!
//! # The references
//!
//! - **Direct.** Each job is held, to the bit, to the library called on a
//!   molecule parsed from the same geometry: `smd::run`, the SCF drivers with
//!   and without its contribution, `Smd::report` and `Smd::free_energy`.
//! - **Identity.** At a dielectric constant of 1 the reaction field
//!   vanishes, so the solvated job is the gas-phase job to the bit and
//!   `ΔG_S = G_CDS` exactly; and every job that names no SMD control keeps
//!   the run id it had.
//! - **Partition.** The per-atom CDS energies sum to `G_CDS` and the
//!   per-atom areas to the total area.

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::report::markdown;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Exclusion, ReportedEnergy, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::fock::Density;
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_solv::smd::{self, Electrostatics, Smd, SmdReport, Solvent, SolventDescriptors};

/// Water near its equilibrium geometry, in Bohr.
const WATER_BOHR: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.2217]),
    ("H", [0.0, 1.4309, -0.8867]),
    ("H", [0.0, -1.4309, -0.8867]),
];

/// A non-aqueous solvent by its descriptors: values of the order of an
/// aromatic solvent's, stated here as inputs (the job takes no name for
/// them).
const DESCRIPTORS: SolventDescriptors = SolventDescriptors {
    epsilon: 2.27,
    refractive_index: 1.50,
    acidity: 0.0,
    basicity: 0.14,
    surface_tension: 40.6,
    aromatic_carbon_fraction: 0.5,
    halogen_fraction: 0.0,
};

const DESCRIPTOR_BLOCK: &str = r#""smd":{"dielectric":2.27,"refractive_index":1.5,"acidity":0.0,"basicity":0.14,"surface_tension":40.6,"aromatic_carbon_fraction":0.5,"halogen_fraction":0.0}"#;

fn xyz(atoms: &[(&str, [f64; 3])]) -> String {
    atoms
        .iter()
        .map(|(symbol, [x, y, z])| {
            format!(
                "{symbol} {:.18} {:.18} {:.18}",
                Length::bohr(*x).as_angstrom(),
                Length::bohr(*y).as_angstrom(),
                Length::bohr(*z).as_angstrom()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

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
        r#"{{"mol":{{"geom":{},"charge":{charge},"mult":{multiplicity}}}{}{rest}}}"#,
        serde_json::to_string(geom).expect("geometry"),
        if rest.is_empty() { "" } else { "," },
    );
    JobSpec::from_json(&json).expect("job document")
}

fn water(rest: &str) -> JobSpec {
    job(&xyz(&WATER_BOHR), 0, 1, rest)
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

/// The SCF settings an environment job resolves to: the defaults with the
/// stability analysis off.
fn scf() -> ScfSettings {
    ScfSettings {
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    }
}

const WATER_SMD: &str = r#""method":{"method":"RHF","basis":"STO-3G","solvent":"smd","smd_solvent":"water","cavity":{"frequency":3}}"#;

fn water_smd() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water(WATER_SMD)))
}

/// What the library computes for a solvated and a gas-phase field.
struct Direct {
    model: Smd,
    solvated: f64,
    gas: f64,
    report: SmdReport,
}

fn direct_rhf(mol: &Molecule, settings: smd::Settings) -> Direct {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    let model = smd::run(&ctx, mol, &basis, &engine, settings).expect("smd");
    // The two fields as the job converges them: the gas phase first, the
    // continuum's from its orbitals, on one preparation.
    let (gas, solvated) = qemicore_scf::guess::guided::rhf_after_reference(
        &ctx,
        &ctx.child("gas-phase"),
        mol,
        &basis,
        &engine,
        scf(),
        None,
        Some(&model),
    )
    .expect("the two fields");
    let solvated = solvated.result;
    let report = model
        .report(&ctx, &Density::Restricted(&solvated.density))
        .expect("report");
    Direct {
        model,
        solvated: solvated.energy_total,
        gas: gas.energy_total,
        report,
    }
}

/// The block of a job against the library, bit for bit.
fn assert_block_is_direct(result: &CalcResult, direct: &Direct) {
    let free = direct
        .model
        .free_energy(direct.gas, direct.solvated)
        .expect("free energy");
    let block = result.solvation.as_ref().expect("a solvation block");
    let smd = block.smd.as_ref().expect("the smd block");
    let report = &direct.report;
    assert_eq!(result.energy.total.to_bits(), direct.solvated.to_bits());
    assert_eq!(result.energy.scf.to_bits(), direct.solvated.to_bits());
    assert_eq!(block.model, "smd");
    assert_eq!(block.energy_solvated.to_bits(), direct.solvated.to_bits());
    assert_eq!(block.energy_gas.to_bits(), direct.gas.to_bits());
    assert_eq!(
        block.free_energy_electrostatic.to_bits(),
        free.electrostatic.to_bits()
    );
    assert_eq!(
        smd.free_energy_electrostatic.to_bits(),
        free.electrostatic.to_bits()
    );
    assert_eq!(smd.cds.to_bits(), free.cds.to_bits());
    assert_eq!(smd.free_energy_solvation.to_bits(), free.total.to_bits());
    assert_eq!(
        block.reaction_field_energy.to_bits(),
        report.reaction_field_energy.to_bits()
    );
    assert_eq!(
        block.surface_charge.to_bits(),
        report.surface_charge.to_bits()
    );
    assert_eq!(
        block.ideal_surface_charge.to_bits(),
        (report.ideal_surface_charge + 0.0).to_bits()
    );
    assert_eq!(block.cavity_area.to_bits(), report.cavity_area.to_bits());
    assert_eq!(block.surface_elements, report.elements);
    assert_eq!(block.dielectric.to_bits(), report.epsilon.to_bits());
    assert_eq!(block.frequency, direct.model.settings().frequency);
    assert_eq!(block.energy_reported, ReportedEnergy::Solvated);
    assert_eq!(block.non_electrostatic, Exclusion::Separate);
    assert_eq!(smd.electrostatics, report.electrostatics.name());
    assert_eq!(smd.deviation, report.deviation);
    assert_eq!(
        smd.molecular_surface_tension.to_bits(),
        report.cds.molecular_surface_tension.to_bits()
    );
    assert_eq!(smd.total_area.to_bits(), report.cds.total_area.to_bits());
    assert_eq!(smd.atoms.len(), report.cds.atoms.len());
    for (job, library) in smd.atoms.iter().zip(&report.cds.atoms) {
        assert_eq!(job.z, library.z);
        assert_eq!(job.radius.to_bits(), library.radius.to_bits());
        assert_eq!(job.area.to_bits(), library.area.to_bits());
        assert_eq!(
            job.surface_tension.to_bits(),
            library.surface_tension.to_bits()
        );
        assert_eq!(job.energy.to_bits(), library.energy.to_bits());
    }
    // The partition: the atoms' shares are the whole.
    let energy: f64 = smd.atoms.iter().map(|a| a.energy).sum();
    let area: f64 = smd.atoms.iter().map(|a| a.area).sum();
    assert!((energy - smd.cds).abs() <= 1e-15 * smd.cds.abs().max(1.0));
    assert!((area - smd.total_area).abs() <= 1e-12 * smd.total_area);
    assert!(result.embedding.is_none());
}

/// **Water in SMD water, IEF-PCM.** The job is the library to the bit: both
/// totals, the reaction field, the CDS term per atom and `ΔG_S` from
/// `Smd::free_energy`; `energy.total` is the solvated SCF energy and `G_CDS`
/// is in no total.
#[test]
fn water_in_smd_water_is_the_library_call_to_the_bit() {
    let result = water_smd();
    assert_eq!(result.plan.level, "RHF+SMD/STO-3G");
    let mut settings = smd::Settings::new(Solvent::named("water").expect("water"));
    settings.frequency = 3;
    let direct = direct_rhf(&molecule(&xyz(&WATER_BOHR), 0, 1), settings);
    assert_block_is_direct(result, &direct);
    let smd = result
        .solvation
        .as_ref()
        .and_then(|s| s.smd.as_ref())
        .expect("smd");
    assert_eq!(smd.solvent, "water");
    assert_eq!(smd.electrostatics, "iefpcm");
    assert!(smd.descriptors.is_none());
    println!(
        "water RHF/STO-3G SMD(aq) nu=3: dG_EP {:.8}, G_CDS {:.8}, dG_S {:.8} Ha",
        smd.free_energy_electrostatic, smd.cds, smd.free_energy_solvation
    );
    // A polar solute in water is stabilised by the field.
    assert!(smd.free_energy_electrostatic < 0.0);
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.contains("cavity surface discretisation"))
    );
    // The canonical document names the solvent, the solver and the cavity,
    // and resolves to the same job.
    let canonical = workflow::settings::canonical_spec(&water(WATER_SMD)).expect("canonical");
    assert_eq!(canonical.method.solvent, "smd");
    assert_eq!(canonical.method.smd_solvent.as_deref(), Some("water"));
    assert_eq!(canonical.method.dielectric, Some(smd::WATER_DIELECTRIC));
    assert_eq!(
        canonical.method.smd_electrostatics.as_deref(),
        Some("iefpcm")
    );
    assert_eq!(
        workflow::plan(&canonical, u64::MAX).expect("plan").run_id,
        result.run.id
    );
}

/// **A unit dielectric constant is the gas phase.** The reaction field
/// vanishes, so the solvated field is the gas-phase field to the bit,
/// `ΔG_EP` is exactly zero and `ΔG_S` is `G_CDS` — which is the water job's
/// `G_CDS`, since the CDS term reads the geometry and the solvent's
/// surface tensions and not ε.
#[test]
fn a_unit_dielectric_constant_leaves_the_cds_term_alone() {
    let result = run(&water(
        r#""method":{"method":"RHF","basis":"STO-3G","solvent":"smd","smd_solvent":"water","dielectric":1.0,"cavity":{"frequency":3}}"#,
    ));
    let block = result.solvation.as_ref().expect("block");
    let smd = block.smd.as_ref().expect("smd");
    assert_eq!(block.energy_solvated.to_bits(), block.energy_gas.to_bits());
    assert_eq!(smd.free_energy_electrostatic.to_bits(), 0.0_f64.to_bits());
    assert_eq!(smd.free_energy_solvation.to_bits(), smd.cds.to_bits());
    let water = water_smd()
        .solvation
        .as_ref()
        .and_then(|s| s.smd.as_ref())
        .expect("smd");
    assert_eq!(smd.cds.to_bits(), water.cds.to_bits());
    let gas = run(&water_gas());
    assert_eq!(block.energy_gas.to_bits(), gas.energy.total.to_bits());
}

fn water_gas() -> JobSpec {
    water(r#""method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}}"#)
}

/// **An open-shell radical in a solvent given by its descriptors, C-PCM
/// electrostatics.** UHF on OH: the job is the library to the bit, the
/// non-aqueous molecular surface tension (eq 9) is in the block, and the
/// descriptors are echoed.
#[test]
fn a_radical_in_a_described_solvent_is_the_unrestricted_library_call() {
    let geom = xyz(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.8324])]);
    let result = run(&job(
        &geom,
        0,
        2,
        &format!(
            r#""method":{{"method":"UHF","basis":"STO-3G","solvent":"smd","smd_electrostatics":"cpcm","cavity":{{"frequency":2}},{DESCRIPTOR_BLOCK}}}"#
        ),
    ));
    assert_eq!(result.plan.level, "UHF+SMD(C-PCM)/STO-3G");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&geom, 0, 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let settings = smd::Settings {
        electrostatics: Electrostatics::Cpcm,
        frequency: 2,
        ..smd::Settings::new(Solvent::Descriptors(DESCRIPTORS))
    };
    let model = smd::run(&ctx, &mol, &basis, &engine, settings).expect("smd");
    let (gas, solvated) = qemicore_scf::guess::guided::uhf_after_reference(
        &ctx,
        &ctx.child("gas-phase"),
        &mol,
        &basis,
        &engine,
        scf(),
        None,
        Some(&model),
    )
    .expect("the two fields");
    let solvated = solvated.result;
    let report = model
        .report(
            &ctx,
            &Density::Unrestricted {
                alpha: &solvated.alpha.density,
                beta: &solvated.beta.density,
            },
        )
        .expect("report");
    let direct = Direct {
        model,
        solvated: solvated.energy_total,
        gas: gas.energy_total,
        report,
    };
    assert_block_is_direct(&result, &direct);
    let smd = result
        .solvation
        .as_ref()
        .and_then(|s| s.smd.as_ref())
        .expect("smd");
    assert_eq!(smd.solvent, "descriptors");
    assert_eq!(smd.electrostatics, "cpcm");
    let echoed = smd.descriptors.expect("descriptors");
    assert_eq!(echoed.dielectric.to_bits(), DESCRIPTORS.epsilon.to_bits());
    assert_eq!(
        smd.molecular_surface_tension.to_bits(),
        Solvent::Descriptors(DESCRIPTORS)
            .molecular_surface_tension()
            .to_bits()
    );
    assert!(smd.deviation.contains("C-PCM"), "{}", smd.deviation);
}

/// **What SMD cannot answer is refused naming the model**, by `execute` and
/// `plan` in the same words: a property with no SMD derivative or response,
/// SMD18 with an iterative surface solver (its explicit-radius entry point
/// takes the dense response only), a solvent the
/// table does not know, a scaled cavity, an element outside SMD's Table 3,
/// and SMD controls on another model.
#[test]
fn every_unsupported_smd_request_is_refused_naming_the_model() {
    let ctx = Ctx::new();
    for (rest, code, phrase) in [
        (
            r#""method":{"basis":"STO-3G","solvent":"smd","smd_solvent":"water","smd_radii":"smd18","continuum":{"solver":"krylov"}},"task":{"prop":"gradient"}"#,
            "UNSUPPORTED",
            "method.smd_radii = \"smd18\" with method.continuum.solver",
        ),
        (
            r#""method":{"basis":"STO-3G","solvent":"smd","smd_solvent":"water"},"task":{"prop":"polarizability"}"#,
            "UNSUPPORTED",
            "implicit solvent (SMD) with task.prop = \"polarizability\"",
        ),
        (
            r#""method":{"basis":"STO-3G","solvent":"smd","smd_solvent":"unobtainium"}"#,
            "UNSUPPORTED",
            "unobtainium",
        ),
        (
            r#""method":{"basis":"STO-3G","solvent":"smd","smd_solvent":"water","cavity":{"radius_scale":1.2}}"#,
            "UNSUPPORTED",
            "radius_scale",
        ),
        (
            r#""method":{"basis":"STO-3G","solvent":"smd"}"#,
            "INVALID_INPUT",
            "method.smd_solvent",
        ),
        (
            r#""method":{"basis":"STO-3G","solvent":"cosmo","dielectric":4.0,"smd_electrostatics":"iefpcm"}"#,
            "INVALID_INPUT",
            "method.smd_electrostatics",
        ),
        (
            // An MP2 energy runs in the continuum (the PTE scheme); its
            // derivatives do not.
            r#""method":{"method":"MP2","basis":"STO-3G","solvent":"smd","smd_solvent":"water"},"task":{"prop":"gradient"}"#,
            "UNSUPPORTED",
            "implicit solvent (SMD) with MP2 and task.prop",
        ),
    ] {
        let spec = water(rest);
        let error = refusal(&ctx, &spec);
        assert_eq!(error.code(), code, "{rest}: {error}");
        assert!(error.to_string().contains(phrase), "{rest}: {error}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX).expect_err(rest).to_string(),
            error.to_string(),
            "{rest}"
        );
    }
    // An element outside Table 3 (lithium),
    // at plan time and at run time, by name.
    let lithium = job(
        "Li 0 0 0\nH 0 0 1.6",
        0,
        1,
        r#""method":{"basis":"STO-3G","solvent":"smd","smd_solvent":"water"}"#,
    );
    let planned = workflow::plan(&lithium, u64::MAX).expect_err("Li");
    assert_eq!(planned.code(), "UNSUPPORTED");
    assert!(planned.to_string().contains("Li"), "{planned}");
    assert_eq!(refusal(&ctx, &lithium).to_string(), planned.to_string());
    // An answer job's continuum is not SMD.
    let answer = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0"},"task":{"prop":"pka"},"answer":{"computed":[{"label":"HA","role":"acid","geom":"H 0 0 0\nF 0 0 0.92","charge":0,"mult":1},{"label":"A","role":"base","geom":"F 0 0 0","charge":-1,"mult":1}],"solvation_model":{"solvent":"smd","dielectric":78.36}}}"#,
    );
    if let Ok(answer) = answer {
        let error = refusal(&ctx, &answer);
        assert!(error.to_string().contains("SMD"), "{error}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// **The plan prices SMD's tables and states no time.** The difference from
/// the gas-phase plan is `32 K² + 8 K n(n+1)/2` for IEF-PCM on the job's own
/// `K` surface elements; the cost is an explicit unknown naming the two
/// fields and the CDS areas; a budget below the requirement is refused at
/// run time, with nothing held.
#[test]
fn the_plan_prices_smd_and_predicts_no_time() {
    let result = water_smd();
    let spec = water(WATER_SMD);
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, "RHF+SMD/STO-3G");
    let gas = workflow::plan(&water_gas(), u64::MAX).expect("plan");
    let k = result.solvation.as_ref().expect("block").surface_elements as u64;
    let n = plan.basis.functions as u64;
    assert_eq!(
        plan.memory.required_bytes - gas.memory.required_bytes,
        32 * k * k + 8 * k * (n * (n + 1) / 2)
    );
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a time was predicted: {:?}", plan.cost);
    };
    for phrase in [
        "SMD",
        "two self-consistent fields",
        &format!("{k} elements"),
        "IEF-PCM",
        "solvent-accessible areas",
    ] {
        assert!(not_yet.contains(phrase), "{phrase}: {not_yet}");
    }
    let ctx = Ctx::new().with_memory_limit(64 * 1024);
    assert_eq!(refusal(&ctx, &spec).code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 0);
}

/// **No other job's identity moved**, the block round-trips through its
/// JSON, the report states the CDS term, and the capability document
/// describes the model from the constants it enforces.
#[test]
fn identities_round_trips_report_and_capabilities() {
    // Requests from before the SMD fields existed keep their documents.
    for rest in [
        r#""method":{"method":"RHF","basis":"STO-3G"}"#,
        r#""method":{"method":"RHF","basis":"6-31G","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":3}}"#,
    ] {
        let canonical = workflow::settings::canonical_spec(&water(rest)).expect("canonical");
        let text = serde_json::to_string(&canonical).expect("json");
        for member in ["smd_solvent", "smd_electrostatics", "\"smd\"", "dispersion"] {
            assert!(!text.contains(member), "{member} in {text}");
        }
    }
    let result = water_smd();
    let text = serde_json::to_string(result).expect("json");
    let back: CalcResult = serde_json::from_str(&text).expect("round trip");
    assert_eq!(back.solvation, result.solvation);
    let value: serde_json::Value = serde_json::from_str(&text).expect("value");
    assert_eq!(value["solvation"]["non_electrostatic"], "separate");
    assert_eq!(value["solvation"]["model"], "smd");
    let report = markdown::render(result).expect("report");
    assert!(report.contains("G(CDS)"), "{report}");
    assert!(report.contains("SMD in water"), "{report}");

    let document = workflow::capabilities_document().expect("capabilities");
    let smd_block = &document["environment"]["smd"];
    assert_eq!(
        smd_block["named_solvents"]["solvents"],
        qemicore_solv::solvents::SOLVENT_COUNT
    );
    assert_eq!(smd_block["water_dielectric"], smd::WATER_DIELECTRIC);
    assert_eq!(
        smd_block["electrostatics"],
        serde_json::json!(["iefpcm", "cpcm"])
    );
    assert_eq!(
        smd_block["properties"],
        serde_json::json!(["energy", "gradient", "optimize"])
    );
    assert_eq!(
        smd_block["cds"]["solvent_radius_angstrom"],
        smd::SOLVENT_RADIUS_ANGSTROM
    );
}
