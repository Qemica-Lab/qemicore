//! Implicit solvent through the job layer.
//!
//! The models are validated where they live, in `qemicore-solv`: the cavity
//! against closed-form areas and volumes, the continuum against Born's ion
//! and the image-charge solutions, the Fock term against finite differences
//! of its own energy. What is held here is the wiring: that a `JobSpec`
//! naming `cpcm` or `cosmo` reaches the model with the settings it asked for,
//! that the numbers the model returns are the numbers the result, its JSON
//! and its report carry, that the gas-phase energy the solvation free energy
//! is taken against is one this job computed, and that every request this
//! build cannot answer in a continuum is refused in words that name the
//! model.
//!
//! # The references
//!
//! - **Direct.** Each job is held, to the bit, to the model called directly
//!   on a molecule parsed from the same geometry, with settings written out
//!   here rather than read back from the resolver.
//! - **Closed form.** Born's ion: a charge `q` in a sphere of radius `a` has
//!   solvation energy `−f(ε) q²/(2a)`. Fluoride's cavity is one sphere.
//! - **Identity.** A dielectric constant of 1 is vacuum, so the job is the
//!   gas-phase job to the bit; and the run ids of two requests from before
//!   the solvent fields existed are the ones recorded then.
//! - **Variational.** The summed Kohn–Sham and reaction-field term is held
//!   to a finite difference of its own energy along a density direction.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::report::markdown;
use qemicore::common::schema::cache::AuditOutcome;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Exclusion, ReportedEnergy, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore::workflow::store::{
    CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
};
use qemicore_basis::BasisSet;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm::{self, Screening, Settings};
use qemicore_solv::sum::Sum;

/// The dielectric constant used throughout, as a number: the value the
/// `qemicore-solv` tests take for water.
const EPSILON: f64 = 78.39;

/// Water at a near-equilibrium geometry, in Bohr: the molecule of
/// `crates/qemicore-solv/tests/quantum.rs`.
const WATER_BOHR: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.2217]),
    ("H", [0.0, 1.4309, -0.8867]),
    ("H", [0.0, -1.4309, -0.8867]),
];

/// What `qemicore-solv`'s own test printed for water, RHF/6-31G, at
/// `1.2 ×` Bondi radii and frequency 3, in Hartree; held here to the six
/// decimals it was recorded to.
const RECORDED_CPCM: f64 = -0.013_256;
const RECORDED_COSMO: f64 = -0.013_165;

/// A job document's geometry is in Angstrom; eighteen decimals, so the
/// reader's conversion returns the Bohr coordinates to the last bit or the
/// one beside it. The direct calculations parse this same text, so both
/// sides see one molecule whichever it is.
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

/// A job: the `mol` block from its parts, and whatever members follow it.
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

/// The error a job ends in, whether it was refused at the door or failed
/// after its run id existed.
fn refusal(ctx: &Ctx, spec: &JobSpec) -> QError {
    match workflow::execute(ctx, spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was expected to be refused"),
    }
}

/// The settings an environment job's fields run with, written out: the
/// compiled defaults with the stability analysis off, which is what such a
/// job resolves to.
fn scf() -> ScfSettings {
    ScfSettings {
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    }
}

fn continuum(screening: Screening, frequency: u32) -> Settings {
    Settings {
        epsilon: EPSILON,
        screening,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency,
        },
    }
}

const WATER_CPCM: &str = r#""method":{"method":"RHF","basis":"6-31G","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":3}}"#;

fn water_cpcm() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water(WATER_CPCM)))
}

/// Solvated and gas-phase RHF by direct calls, and the reaction field's
/// report on the solvated density.
fn direct_rhf(
    mol: &Molecule,
    basis_name: &str,
    settings: Settings,
) -> (rhf::RhfResult, rhf::RhfResult, cpcm::Solvation) {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build(basis_name, mol).expect("basis");
    let term = cpcm::run(&ctx, mol, &basis, &engine, settings).expect("cpcm");
    let solvated = rhf::run_with(&ctx, mol, &basis, &engine, scf(), Some(&term)).expect("solvated");
    let gas = rhf::run_with(&ctx, mol, &basis, &engine, scf(), None).expect("gas");
    let report = term
        .report(&ctx, &Density::Restricted(&solvated.density))
        .expect("report");
    (solvated, gas, report)
}

/// The block of a job against a direct calculation, bit for bit.
fn assert_block_is_direct(
    result: &CalcResult,
    solvated: f64,
    gas: f64,
    report: &cpcm::Solvation,
    settings: Settings,
) {
    let block = result.solvation.as_ref().expect("a solvation block");
    assert_eq!(result.energy.total.to_bits(), solvated.to_bits());
    assert_eq!(result.energy.scf.to_bits(), solvated.to_bits());
    assert_eq!(block.energy_solvated.to_bits(), solvated.to_bits());
    assert_eq!(block.energy_gas.to_bits(), gas.to_bits());
    assert_eq!(
        block.free_energy_electrostatic.to_bits(),
        (solvated - gas).to_bits()
    );
    assert_eq!(
        block.reaction_field_energy.to_bits(),
        report.reaction_field_energy.to_bits()
    );
    assert_eq!(
        block.surface_charge.to_bits(),
        report.surface_charge.to_bits()
    );
    // The model's `−f × 0` for a neutral solute is a negative zero, which
    // the block writes as zero; every other value is the model's bits.
    assert_eq!(
        block.ideal_surface_charge.to_bits(),
        (report.ideal_surface_charge + 0.0).to_bits()
    );
    assert_eq!(
        block.gauss_defect.to_bits(),
        (report.surface_charge - report.ideal_surface_charge).to_bits()
    );
    assert_eq!(block.cavity_area.to_bits(), report.cavity_area.to_bits());
    assert_eq!(
        block.cavity_volume.to_bits(),
        report.cavity_volume.to_bits()
    );
    assert_eq!(block.surface_elements, report.elements);
    assert_eq!(block.model, settings.screening.name());
    assert_eq!(block.dielectric.to_bits(), settings.epsilon.to_bits());
    assert_eq!(
        block.screening_factor.to_bits(),
        settings
            .screening
            .factor(settings.epsilon)
            .expect("factor")
            .to_bits()
    );
    assert_eq!(
        block.radius_scale.to_bits(),
        settings.cavity.radius_scale.to_bits()
    );
    assert_eq!(block.frequency, settings.cavity.frequency);
    assert_eq!(block.energy_reported, ReportedEnergy::Solvated);
    assert_eq!(block.non_electrostatic, Exclusion::Excluded);
    assert!(result.embedding.is_none());
}

/// **Water in C-PCM.** The job is the direct calculation to the bit, both
/// totals are reported, the free energy is their difference and is the
/// number the model's own test recorded, and the result says which energy
/// `energy` is.
#[test]
fn water_in_cpcm_is_the_direct_calculation_to_the_bit() {
    let result = water_cpcm();
    let geom = xyz(&WATER_BOHR);
    let settings = continuum(Screening::Cpcm, 3);
    let (solvated, gas, report) = direct_rhf(&molecule(&geom, 0, 1), "6-31G", settings);
    assert_block_is_direct(
        result,
        solvated.energy_total,
        gas.energy_total,
        &report,
        settings,
    );
    let block = result.solvation.as_ref().expect("block");
    println!(
        "water RHF/6-31G C-PCM eps={EPSILON} nu=3: E_solv {:.10} E_gas {:.10} dG_el {:.8} Ha \
         ({:.3} kcal/mol), E_rf {:.8}, {} elements, area {:.4}, volume {:.4}, sum q {:.6}",
        block.energy_solvated,
        block.energy_gas,
        block.free_energy_electrostatic,
        block.free_energy_electrostatic * 627.509_474_063_1,
        block.reaction_field_energy,
        block.surface_elements,
        block.cavity_area,
        block.cavity_volume,
        block.surface_charge
    );
    assert!(
        (block.free_energy_electrostatic - RECORDED_CPCM).abs() < 1e-6,
        "{}",
        block.free_energy_electrostatic
    );
    // Stabilised, by less than the reaction-field energy: the difference is
    // the cost of distorting the solute, which is positive.
    assert!(block.free_energy_electrostatic < 0.0);
    assert!(block.reaction_field_energy < block.free_energy_electrostatic);
    assert_eq!(block.gas_iterations, gas.iterations);
    assert_eq!(block.gas_residual.to_bits(), gas.residual.to_bits());
    assert_eq!(result.diag.iterations, solvated.iterations);
    // A neutral solute: Gauss's law asks for no net surface charge, and the
    // defect is the whole of what the surface carries.
    assert_eq!(block.ideal_surface_charge.to_bits(), 0);
    assert_eq!(block.gauss_defect.to_bits(), block.surface_charge.to_bits());
    assert!(block.surface_charge.abs() < 0.05);

    // The level names the environment; the nuclear repulsion is the
    // molecule's own; the analysis the drivers decline is not reported.
    assert_eq!(result.plan.level, "RHF+C-PCM/6-31G");
    assert_eq!(
        result.energy.nuclear.to_bits(),
        gas.energy_nuclear.to_bits()
    );
    assert!(result.energy.correlation.is_none());
    assert!(result.diag.stability.is_none());
    // The budget is partial, and says what it leaves out.
    assert_eq!(result.unc.omitted.len(), 1);
    assert!(result.unc.omitted[0].contains("cavity surface discretisation"));
    assert!(result.unc.total().1.is_nan());
    // The dipole reported is the polarised solute's: larger than in vacuum.
    let gas_job = run(&water(
        r#""method":{"method":"RHF","basis":"6-31G"},"engine":{"stability":{"mode":"off"}}"#,
    ));
    assert_eq!(gas_job.energy.total.to_bits(), block.energy_gas.to_bits());
    assert_eq!(gas_job.plan.level, "RHF/6-31G");
    let dipole = |r: &CalcResult| {
        r.props
            .as_ref()
            .and_then(|p| p.dipole.as_ref())
            .expect("dipole")
            .magnitude_debye
    };
    assert!(dipole(result) > 1.05 * dipole(&gas_job));
}

/// **COSMO.** The same job with the other scale factor: the direct
/// calculation to the bit, the recorded number, and slightly less
/// stabilisation than C-PCM.
#[test]
fn cosmo_is_the_direct_calculation_and_stabilises_slightly_less() {
    let result = run(&water(
        r#""method":{"method":"HF","basis":"6-31G","solvent":"COSMO","dielectric":78.39,"cavity":{"frequency":3,"radius_scale":1.2}}"#,
    ));
    let settings = continuum(Screening::Cosmo, 3);
    let (solvated, gas, report) = direct_rhf(&molecule(&xyz(&WATER_BOHR), 0, 1), "6-31G", settings);
    assert_block_is_direct(
        &result,
        solvated.energy_total,
        gas.energy_total,
        &report,
        settings,
    );
    assert_eq!(result.plan.level, "RHF+COSMO/6-31G");
    let cosmo = result
        .solvation
        .as_ref()
        .expect("block")
        .free_energy_electrostatic;
    let cpcm = water_cpcm()
        .solvation
        .as_ref()
        .expect("block")
        .free_energy_electrostatic;
    println!("water RHF/6-31G COSMO eps={EPSILON} nu=3: dG_el {cosmo:.8} Ha");
    assert!((cosmo - RECORDED_COSMO).abs() < 1e-6, "{cosmo}");
    assert!(cosmo < 0.0 && cosmo > cpcm);
    assert!((cosmo / cpcm - 1.0).abs() < 0.02);
    assert_ne!(result.run.id, water_cpcm().run.id);
}

/// **Vacuum.** A dielectric constant of 1 is no continuum at all: the
/// energy is the gas-phase job's to the bit, the free energy is exactly zero
/// and so is the reaction field, for both models.
#[test]
fn a_unit_dielectric_constant_is_the_gas_phase_job_to_the_bit() {
    let gas = run(&water(r#""method":{"method":"RHF","basis":"STO-3G"}"#));
    for model in ["cpcm", "cosmo"] {
        let vacuum = run(&water(&format!(
            r#""method":{{"method":"RHF","basis":"STO-3G","solvent":"{model}","dielectric":1.0,"cavity":{{"frequency":1}}}}"#
        )));
        assert_eq!(vacuum.energy.total.to_bits(), gas.energy.total.to_bits());
        assert_eq!(vacuum.energy.scf.to_bits(), gas.energy.scf.to_bits());
        assert_eq!(vacuum.diag.iterations, gas.diag.iterations);
        let block = vacuum.solvation.as_ref().expect("block");
        assert_eq!(block.free_energy_electrostatic.to_bits(), 0.0_f64.to_bits());
        assert_eq!(block.energy_gas.to_bits(), gas.energy.total.to_bits());
        assert_eq!(block.reaction_field_energy.abs().to_bits(), 0);
        assert_eq!(block.surface_charge.abs().to_bits(), 0);
        assert_eq!(block.screening_factor.to_bits(), 0.0_f64.to_bits());
        assert_eq!(block.model, model);
        assert_ne!(vacuum.run.id, gas.run.id);
    }
}

/// **Born's ion.** Fluoride's cavity is one sphere of radius `1.2 × 1.47 Å`
/// (Bondi), so a point charge at its centre would have exactly `−f/(2a)`;
/// the anion's density has a tail outside the sphere that the surface charge
/// does not fully screen, so the magnitude falls somewhat short. The bracket
/// is the one the model's own test states.
#[test]
fn fluoride_is_solvated_within_the_born_bracket() {
    let result = run(&job(
        "F 0.15 -0.1 0.05",
        -1,
        1,
        r#""method":{"method":"RHF","basis":"6-31G","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":3}}"#,
    ));
    let block = result.solvation.as_ref().expect("block");
    let radius = Length::angstrom(1.2 * 1.47).as_bohr();
    let scale = (EPSILON - 1.0) / EPSILON;
    let born = -scale / (2.0 * radius);
    let free_energy = block.free_energy_electrostatic;
    println!(
        "F- RHF/6-31G C-PCM nu=3: dG_el {free_energy:.6} Ha, Born {born:.6}, ratio {:.4}, \
         sum q {:.5} (ideal {:.5}, defect {:.2e})",
        free_energy / born,
        block.surface_charge,
        block.ideal_surface_charge,
        block.gauss_defect
    );
    assert!(
        (0.85..1.05).contains(&(free_energy / born)),
        "{free_energy} {born}"
    );
    // Gauss's law for a charge of −1: the surface carries +f, less the tail.
    assert!((block.ideal_surface_charge - scale).abs() < 1e-15);
    assert!((block.surface_charge / block.ideal_surface_charge - 1.0).abs() < 0.05);
    assert!(block.gauss_defect.abs() < 0.05 && block.gauss_defect != 0.0);
    // One whole sphere: its area and volume in closed form.
    let four_pi = 4.0 * std::f64::consts::PI;
    assert!((block.cavity_area - four_pi * radius * radius).abs() < 1e-9);
    assert!((block.cavity_volume - four_pi / 3.0 * radius.powi(3)).abs() < 1e-9);
    assert_eq!(block.surface_elements, 92);
}

/// **Kohn–Sham in solvent.** The exchange-correlation term and the reaction
/// field reach the driver as one summed contribution. The job is the direct
/// calculation with that sum to the bit, and the free energy is negative and
/// within a stated bracket of the Hartree–Fock one in the same cavity.
#[test]
fn a_kohn_sham_job_in_solvent_sums_the_two_terms() {
    let spec = water(
        r#""method":{"method":"RHF","functional":"PBE","basis":"6-31G","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":3}},"engine":{"grid":{"preset":"coarse"}}"#,
    );
    let result = run(&spec);
    assert_eq!(result.plan.level, "PBE+C-PCM/6-31G");
    assert!(result.diag.converged && result.diag.residual < 1e-8);
    let electrons = result.diag.xc_electrons.expect("the grid's electron count");
    assert!((electrons - 10.0).abs() < 1e-3, "{electrons}");

    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let grid = workflow::resolve(&spec)
        .expect("resolve")
        .grid
        .expect("grid");
    let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe), grid).expect("xc");
    let settings = continuum(Screening::Cpcm, 3);
    let field = cpcm::run(&ctx, &mol, &basis, &engine, settings).expect("cpcm");
    let both = Sum::new(vec![&xc, &field]).expect("sum");
    let solvated =
        rhf::run_with(&ctx, &mol, &basis, &engine, scf(), Some(&both)).expect("solvated");
    let gas = rhf::run_with(&ctx, &mol, &basis, &engine, scf(), Some(&xc)).expect("gas");
    let report = field
        .report(&ctx, &Density::Restricted(&solvated.density))
        .expect("report");
    assert_block_is_direct(
        &result,
        solvated.energy_total,
        gas.energy_total,
        &report,
        settings,
    );

    let pbe = solvated.energy_total - gas.energy_total;
    let hf = water_cpcm()
        .solvation
        .as_ref()
        .expect("block")
        .free_energy_electrostatic;
    println!(
        "water PBE/6-31G (coarse grid) C-PCM nu=3: dG_el {pbe:.8} Ha against HF {hf:.8} \
         (ratio {:.4})",
        pbe / hf
    );
    // A semilocal density is less polar than the Hartree-Fock one, so it is
    // stabilised less, and by the same order. Measured ratio: see above.
    assert!(pbe < 0.0);
    assert!((0.5..1.1).contains(&(pbe / hf)), "{pbe} {hf}");
}

/// **The summed term is variational.** The Fock matrix the sum hands the
/// driver is the derivative of the energy it hands it: held to a central
/// difference along the line between two physical densities, for the
/// restricted form and with one spin displaced alone, on a cheap pair of
/// terms — SVWN and the reaction field in a minimal basis.
#[test]
fn the_summed_term_is_the_derivative_of_its_energy() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let grid = workflow::resolve(&water(
        r#""method":{"functional":"SVWN"},"engine":{"grid":{"preset":"coarse"}}"#,
    ))
    .expect("resolve")
    .grid
    .expect("grid");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(Svwn), grid).expect("xc");
    let field =
        cpcm::run(&ctx, &mol, &basis, &engine, continuum(Screening::Cpcm, 2)).expect("cpcm");
    let both = Sum::new(vec![&xc, &field]).expect("sum");
    assert_eq!(both.names().len(), 2);
    assert_eq!(both.names().last(), Some(&"cpcm"));
    // Two physical densities, and the line through them.
    let p = rhf::run_with(&ctx, &mol, &basis, &engine, scf(), Some(&xc))
        .expect("gas")
        .density;
    let q = rhf::run_with(&ctx, &mol, &basis, &engine, scf(), Some(&both))
        .expect("solvated")
        .density;
    let d = q.axpy(-1.0, &p).expect("direction");
    // The exchange-correlation energy is not quadratic in the density, so
    // the central difference carries an error of second order in the step.
    let step = 0.05;
    let energy = |density: &Density<'_>| both.evaluate(&ctx, density).expect("evaluate").energy;
    let (plus, minus) = (
        p.axpy(step, &d).expect("plus"),
        p.axpy(-step, &d).expect("minus"),
    );
    let slope =
        (energy(&Density::Restricted(&plus)) - energy(&Density::Restricted(&minus))) / (2.0 * step);
    let fock = both
        .evaluate(&ctx, &Density::Restricted(&p))
        .expect("evaluate")
        .fock
        .expect("a Fock term");
    let analytic = trace_product(fock.alpha(), &d);
    println!("restricted: finite difference {slope:.12e}, Tr(F D) {analytic:.12e}");
    assert!(analytic.abs() > 1e-6, "the direction must test something");
    assert!(
        (slope - analytic).abs() < 1e-6 * analytic.abs(),
        "{slope} {analytic}"
    );

    // Spin-resolved: the same total density as two halves, alpha displaced
    // alone, so the spin-resolved sum of an unrestricted exchange-correlation
    // matrix and a restricted reaction-field one is what is differentiated.
    let half = p.axpy(-0.5, &p).expect("half");
    let (up, down) = (
        half.axpy(step, &d).expect("up"),
        half.axpy(-step, &d).expect("down"),
    );
    let slope = (energy(&Density::Unrestricted {
        alpha: &up,
        beta: &half,
    }) - energy(&Density::Unrestricted {
        alpha: &down,
        beta: &half,
    })) / (2.0 * step);
    let fock = both
        .evaluate(
            &ctx,
            &Density::Unrestricted {
                alpha: &half,
                beta: &half,
            },
        )
        .expect("evaluate")
        .fock
        .expect("a Fock term");
    let analytic = trace_product(fock.alpha(), &d);
    println!("alpha only: finite difference {slope:.12e}, Tr(F_alpha D) {analytic:.12e}");
    assert!(
        (slope - analytic).abs() < 1e-6 * analytic.abs(),
        "{slope} {analytic}"
    );
}

/// **An open-shell radical.** Hydroxyl, unrestricted: the job is the direct
/// calculation to the bit, converges, is stabilised, and reports `<S²>`.
/// Open-shell `HF` resolves to UHF here as everywhere.
#[test]
fn an_open_shell_radical_is_solvated_unrestricted() {
    let geom = xyz(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.8324])]);
    let body = |method: &str| {
        format!(
            r#""method":{{"method":"{method}","basis":"STO-3G","solvent":"cpcm","dielectric":78.39,"cavity":{{"frequency":2}}}}"#
        )
    };
    let result = run(&job(&geom, 0, 2, &body("UHF")));
    assert_eq!(result.plan.level, "UHF+C-PCM/STO-3G");

    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&geom, 0, 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let settings = continuum(Screening::Cpcm, 2);
    let term = cpcm::run(&ctx, &mol, &basis, &engine, settings).expect("cpcm");
    let solvated =
        uhf::run_with(&ctx, &mol, &basis, &engine, scf(), Some(&term)).expect("solvated");
    let gas = uhf::run_with(&ctx, &mol, &basis, &engine, scf(), None).expect("gas");
    let report = term
        .report(
            &ctx,
            &Density::Unrestricted {
                alpha: &solvated.alpha.density,
                beta: &solvated.beta.density,
            },
        )
        .expect("report");
    assert_block_is_direct(
        &result,
        solvated.energy_total,
        gas.energy_total,
        &report,
        settings,
    );
    let free_energy = solvated.energy_total - gas.energy_total;
    println!("OH radical UHF/STO-3G C-PCM nu=2: dG_el {free_energy:.8} Ha");
    assert!(result.diag.residual < 1e-8);
    assert!(free_energy < 0.0 && free_energy > -0.02);
    let s_squared = result.diag.s_squared.expect("<S^2>");
    assert!((s_squared - 0.75).abs() < 0.02, "{s_squared}");

    let implied = run(&job(&geom, 0, 2, &body("HF")));
    assert_eq!(
        implied.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(implied.plan.rationale, "open-shell HF resolved to UHF");
}

/// **Other Fock builds, and the second-order solver.** The reaction field
/// is added to the Fock matrix whatever built the two-electron part, so an
/// integral-direct job agrees with the dense one to the convergence of the
/// field, and a density-fitted one to within the fitting error on a
/// difference of two fitted energies. A job forced onto Newton steps from
/// the second iteration — whose Hessian carries no reaction-field response —
/// converges to the same energy, which is the claim the module makes for
/// leaving that solver available.
#[test]
fn other_fock_builds_and_the_second_order_solver_agree_with_the_dense_job() {
    let body = |engine: &str| {
        format!(
            r#""method":{{"method":"RHF","basis":"6-31G","solvent":"cpcm","dielectric":78.39,"cavity":{{"frequency":3}}}},"engine":{{{engine}}}"#
        )
    };
    let dense = water_cpcm();
    let reference = dense.solvation.as_ref().expect("block");

    let direct = run(&water(&body(r#""fock":"direct""#)));
    let block = direct.solvation.as_ref().expect("block");
    assert!((direct.energy.total - dense.energy.total).abs() < 1e-8);
    assert!((block.free_energy_electrostatic - reference.free_energy_electrostatic).abs() < 1e-8);

    let fitted = run(&water(&body(r#""fock":"df""#)));
    let block = fitted.solvation.as_ref().expect("block");
    let fitting = fitted.fitting.as_ref().expect("the fit is reported");
    let shift = block.free_energy_electrostatic - reference.free_energy_electrostatic;
    println!(
        "fitted: dG_el {:.8} Ha, {shift:.2e} from the dense job; fitting error budgeted at \
         {:.1e} Ha",
        block.free_energy_electrostatic, fitting.error_estimate
    );
    assert!(shift.abs() < fitting.error_estimate, "{shift}");
    // The fit moves both totals; the difference is what it nearly cancels in.
    assert!((fitted.energy.total - dense.energy.total).abs() > shift.abs());
    assert_ne!(fitted.run.id, dense.run.id);

    let newton = run(&water(&body(r#""second_order":{"mode":"always"}"#)));
    let block = newton.solvation.as_ref().expect("block");
    println!(
        "second order from iteration two: {} iterations against {}, energy {:.2e} away",
        newton.diag.iterations,
        dense.diag.iterations,
        newton.energy.total - dense.energy.total
    );
    assert!((newton.energy.total - dense.energy.total).abs() < 1e-8);
    assert!((block.free_energy_electrostatic - reference.free_energy_electrostatic).abs() < 1e-8);
}

/// **Identity.** A job that names no solvent has the run id it had before
/// the fields existed and writes none of them; a solvated job's id covers
/// the model, the dielectric constant and the cavity, and nothing about how
/// they were spelt.
#[test]
fn run_ids_are_unchanged_without_a_solvent_and_canonical_with_one() {
    // Two requests whose ids were recorded by `ks_plan_admission.rs` before
    // this field existed, written out here as they are there.
    const OLD_WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
    for (functional, id) in [("SVWN", "14365414"), ("PBE", "ec064a83")] {
        let spec = job(
            OLD_WATER,
            0,
            1,
            &format!(
                r#""method":{{"method":"RHF","basis":"6-31G","functional":"{functional}"}},"task":{{"prop":"gradient"}},"engine":{{"fock":"direct","stability":{{"mode":"off"}}}}"#
            ),
        );
        assert_eq!(workflow::plan(&spec, u64::MAX).expect("plan").run_id, id);
    }
    // The canonical document and the result of a gas-phase job carry none
    // of the new keys.
    let gas = water(r#""method":{"method":"RHF","basis":"STO-3G"}"#);
    let canonical = workflow::settings::canonical_spec(&gas)
        .expect("canonical")
        .to_json()
        .expect("json");
    let result = run(&gas).to_json().expect("json");
    for key in ["solvent", "dielectric", "cavity", "embedding", "solvation"] {
        assert!(!canonical.contains(key), "{key} in a gas-phase document");
        assert!(!result.contains(key), "{key} in a gas-phase result");
    }

    let id = |method: &str, engine: &str| {
        let spec = water(&format!(
            r#""method":{{"method":"RHF","basis":"STO-3G",{method}}}{engine}"#
        ));
        workflow::settings::canonical_spec(&spec)
            .expect("canonical")
            .content_hash()
            .expect("hash")
            .short()
    };
    let base = id(r#""solvent":"cpcm","dielectric":78.39"#, "");
    // Spelling, the cavity's defaults and the mode the job resolves to are
    // all one job.
    for same in [
        r#""solvent":"C-PCM","dielectric":78.39"#,
        r#""solvent":" CPCM ","dielectric":78.39"#,
        r#""solvent":"cpcm","dielectric":78.39,"cavity":{}"#,
        r#""solvent":"cpcm","dielectric":78.39,"cavity":{"radius_scale":1.2,"frequency":4}"#,
    ] {
        assert_eq!(id(same, ""), base, "{same}");
    }
    assert_eq!(
        id(
            r#""solvent":"cpcm","dielectric":78.39"#,
            r#","engine":{"stability":{"mode":"off"}}"#
        ),
        base
    );
    // The model, the dielectric constant and either cavity member are each
    // a different job; so is the gas phase.
    let mut seen = vec![base, id(r#""functional":"""#, "")];
    for different in [
        r#""solvent":"cosmo","dielectric":78.39"#,
        r#""solvent":"cpcm","dielectric":78.4"#,
        r#""solvent":"cpcm","dielectric":1.0"#,
        r#""solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":3}"#,
        r#""solvent":"cpcm","dielectric":78.39,"cavity":{"radius_scale":1.1}"#,
    ] {
        let next = id(different, "");
        assert!(!seen.contains(&next), "{different} shares an id");
        seen.push(next);
    }

    // What is hashed is what the canonical document says ran.
    let canonical = workflow::settings::canonical_spec(&water(
        r#""method":{"method":"RHF","basis":"STO-3G","solvent":"C-PCM","dielectric":78.39}"#,
    ))
    .expect("canonical");
    assert_eq!(canonical.method.solvent, "cpcm");
    assert_eq!(canonical.method.dielectric, Some(78.39));
    let cavity = canonical.method.cavity.as_ref().expect("cavity");
    assert_eq!(
        (cavity.radius_scale, cavity.frequency),
        (
            Some(qemicore_solv::cavity::DEFAULT_RADIUS_SCALE),
            Some(qemicore_solv::cavity::DEFAULT_FREQUENCY)
        )
    );
    assert_eq!(
        canonical
            .engine
            .stability
            .as_ref()
            .and_then(|s| s.mode.as_deref()),
        Some("off")
    );
    // And the canonical document is a fixed point of the resolver.
    assert_eq!(
        workflow::settings::canonical_spec(&canonical).expect("again"),
        canonical
    );
}

const SOLVENT: &str = r#""solvent":"cpcm","dielectric":78.39"#;

/// A request body in C-PCM: `method` members beside the solvent, and whatever
/// blocks follow.
fn in_cpcm(method: &str, rest: &str) -> String {
    format!(r#""method":{{"basis":"STO-3G",{SOLVENT}{method}}}{rest}"#)
}

/// Every property but the energy, and every method the continuum is not
/// wired into, each with the phrase its refusal must carry.
fn refused_properties_and_methods() -> Vec<(String, String, &'static str)> {
    let mut cases = Vec::new();
    // The energy, an HF gradient and an HF optimisation are implemented,
    // and frequencies, saddle searches and reaction paths from a Hessian of
    // central differences of that gradient (`numerical_derivatives.rs`);
    // every other property is refused.
    for prop in [
        "neb",
        "polarizability",
        "hyperpolarizability",
        "resource",
        "dynamics",
    ] {
        cases.push((
            format!("task.prop = {prop}"),
            in_cpcm("", &format!(r#","task":{{"prop":"{prop}"}}"#)),
            "task.prop",
        ));
    }
    cases.push((
        "IR intensities on a semi-numerical Hessian".to_owned(),
        in_cpcm(
            "",
            r#","task":{"prop":"frequencies"},"engine":{"ir_response":"finite-difference","ir_step":0.01}"#,
        ),
        "IR intensities",
    ));
    for (method, phrase) in [
        ("MP2", "MP2"),
        ("CCSD", "CCSD"),
        ("CCSD(T)", "CCSD(T)"),
        ("ROHF", "ROHF"),
        ("X2C-RHF", "X2C"),
    ] {
        cases.push((
            method.to_owned(),
            in_cpcm(&format!(r#","method":"{method}""#), ""),
            phrase,
        ));
    }
    cases.push((
        "an ECP method".to_owned(),
        in_cpcm(r#","method":"ECP-RHF""#, "").replace("STO-3G", "LANL2DZ"),
        "effective core potential",
    ));
    cases
}

/// Every other route, task and engine option the continuum cannot be combined
/// with.
fn refused_routes_and_options() -> Vec<(String, String, &'static str)> {
    [
        (
            "an explicit nuclear model",
            in_cpcm(r#","nuclei":{"model":"point"}"#, ""),
            "nuclear model",
        ),
        (
            "a cell",
            in_cpcm("", r#","cell":{"periodic":[true,true,true],"charges_e":[1.0,-1.0]}"#),
            "periodic",
        ),
        (
            "counterpoise",
            in_cpcm(
                "",
                r#","task":{"counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":2},{"atoms":[1],"charge":0,"multiplicity":2}]}}"#,
            ),
            "task.counterpoise",
        ),
        (
            "a retained interaction",
            in_cpcm(
                "",
                r#","engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-8,"spectral_threshold":1e-6}}"#,
            ),
            "engine.interaction",
        ),
        (
            "an active space",
            in_cpcm("", r#","task":{"active_space":{"electrons":2,"orbitals":2}}"#),
            "task.active_space",
        ),
        (
            "an accuracy target",
            format!(r#""method":{{{SOLVENT}}},"task":{{"target":"25 kcal/mol"}}"#),
            "accuracy contract",
        ),
        (
            "a budget",
            format!(r#""method":{{{SOLVENT}}},"task":{{"target":"25 kcal/mol","budget":"60 s"}}"#),
            "accuracy contract",
        ),
        (
            "a basis-set ladder",
            in_cpcm("", "").replace("STO-3G", "cc-pV[DT]Z"),
            "ladder",
        ),
        (
            "a stability check",
            in_cpcm("", r#","engine":{"stability":{"mode":"check"}}"#),
            "stability analysis",
        ),
        (
            "a followed instability",
            in_cpcm("", r#","engine":{"stability":{"mode":"follow"}}"#),
            "stability analysis",
        ),
        (
            "stability settings with the mode left to its default",
            in_cpcm("", r#","engine":{"stability":{"threshold":-1e-4}}"#),
            "stability analysis",
        ),
        (
            "a Cholesky factorization",
            in_cpcm("", r#","engine":{"cholesky_threshold":1e-6}"#),
            "Cholesky",
        ),
        (
            "external charges as well",
            in_cpcm(
                "",
                r#","embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.5}]}"#,
            ),
            "point-charge embedding",
        ),
        (
            "a RESP conformer ensemble",
            in_cpcm(
                "",
                r#","task":{"resp_ensemble":{"conformers":[{"geom":"H 0 0 0\nH 0 0 0.8"}],"weights":[0.5,0.5]}}"#,
            ),
            "task.resp_ensemble",
        ),
        (
            "orbital irrep labels",
            in_cpcm("", r#","task":{"irreps":true}"#),
            "task.irreps",
        ),
    ]
    .into_iter()
    .map(|(name, body, phrase)| (name.to_owned(), body, phrase))
    .collect()
}

/// **Refusals.** Every part of a request the continuum cannot be combined
/// with is refused as unsupported, in words that name the model and the
/// part, by `execute`, by `plan` and by the resolver alike.
#[test]
fn every_unsupported_combination_is_refused_naming_the_model() {
    let ctx = Ctx::new();
    let mut cases = refused_properties_and_methods();
    cases.extend(refused_routes_and_options());
    // Gradient and optimize left the list when HF gradients in a continuum
    // were wired; saddle, frequencies and irc when the semi-numerical
    // Hessian of that gradient was, which brought in the intensities and
    // the Kohn-Sham Hessian it refused until Kohn-Sham gradients in a
    // continuum were wired.
    assert_eq!(cases.len(), 27);
    for (name, body, phrase) in &cases {
        let document = format!(r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{body}}}"#);
        let spec = match JobSpec::from_json(&document) {
            Ok(spec) => spec,
            Err(error) => panic!("{name}: the case does not parse: {error}"),
        };
        let error = refusal(&ctx, &spec);
        let said = error.to_string();
        assert_eq!(error.code(), "UNSUPPORTED", "{name}: {said}");
        assert!(
            said.contains("C-PCM") || said.contains("cpcm"),
            "{name}: the refusal does not name the model: {said}"
        );
        assert!(said.contains(phrase), "{name}: {said}");
        let planned = workflow::plan(&spec, u64::MAX).expect_err(name);
        assert_eq!(planned.code(), "UNSUPPORTED", "{name}: plan");
        assert_eq!(planned.to_string(), said, "{name}: plan and run disagree");
        let canonical = workflow::settings::canonical_spec(&spec).expect_err(name);
        assert_eq!(
            canonical.to_string(),
            said,
            "{name}: the resolver disagrees"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Malformed `method` members: the code each is refused with, and what the
/// refusal must say.
const MALFORMED: [(&str, &str, &[&str]); 13] = [
    (
        r#""solvent":"cpcm""#,
        "INVALID_INPUT",
        &["method.dielectric", "C-PCM"],
    ),
    (
        r#""solvent":"cosmo""#,
        "INVALID_INPUT",
        &["method.dielectric", "COSMO"],
    ),
    (
        r#""solvent":"water","dielectric":78.39"#,
        "INVALID_INPUT",
        &["method.solvent", "\"water\"", "cpcm or cosmo"],
    ),
    (
        r#""solvent":"pcm","dielectric":78.39"#,
        "INVALID_INPUT",
        &["method.solvent"],
    ),
    // SMD runs since its job wiring landed (tests/smd_jobs.rs), and names its
    // solvent: a dielectric constant alone is not one.
    (
        r#""solvent":"smd","dielectric":78.39"#,
        "INVALID_INPUT",
        &["method.smd_solvent"],
    ),
    (
        r#""solvent":"SMD""#,
        "INVALID_INPUT",
        &["method.smd_solvent"],
    ),
    (
        r#""dielectric":78.39"#,
        "INVALID_INPUT",
        &["method.dielectric", "method.solvent"],
    ),
    (
        r#""cavity":{"frequency":3}"#,
        "INVALID_INPUT",
        &["method.cavity"],
    ),
    (
        r#""solvent":"cpcm","dielectric":0.99"#,
        "INVALID_INPUT",
        &["method.dielectric", "at least 1"],
    ),
    (
        r#""solvent":"cpcm","dielectric":-78.39"#,
        "INVALID_INPUT",
        &["method.dielectric"],
    ),
    (
        r#""solvent":"cpcm","dielectric":78.39,"cavity":{"radius_scale":-1.2}"#,
        "INVALID_INPUT",
        &["method.cavity.radius_scale"],
    ),
    (
        r#""solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":0}"#,
        "INVALID_INPUT",
        &["method.cavity.frequency"],
    ),
    (
        r#""solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":17}"#,
        "INVALID_INPUT",
        &["method.cavity.frequency", "16"],
    ),
];

/// **Malformed solvent controls.** A model that is not one, SMD, a missing
/// or inadmissible dielectric constant and cavity controls out of range are
/// refused by field, by `execute` and by `plan` in the same words.
#[test]
fn malformed_solvent_controls_are_refused_by_field() {
    let ctx = Ctx::new();
    for (method, code, phrases) in MALFORMED {
        let spec = job(
            "H 0 0 0\nH 0 0 0.74",
            0,
            1,
            &format!(r#""method":{{{method}}}"#),
        );
        let error = refusal(&ctx, &spec);
        assert_eq!(error.code(), code, "{method}: {error}");
        for phrase in phrases {
            assert!(error.to_string().contains(phrase), "{method}: {error}");
        }
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err(method)
                .to_string(),
            error.to_string()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// **Cavities the model cannot build.** An element with no vendored van der
/// Waals radius and a surface above the element ceiling are refused in the
/// model's own words, at plan time and at run time alike.
#[test]
fn a_cavity_the_model_cannot_build_is_refused_at_plan_time() {
    let ctx = Ctx::new();
    // Radii are vendored through krypton, as the element table is, so iron
    // gets its cavity (Alvarez 2013) and the plan admits it; no element past
    // krypton can be named in a job. The cavity's refusal of an atom without
    // a radius is held by qemicore-solv's own tests.
    let iron = job(
        "Fe 0 0 0",
        0,
        1,
        &format!(r#""method":{{"basis":"STO-3G",{SOLVENT}}}"#),
    );
    assert!(workflow::plan(&iron, u64::MAX).is_ok());

    // Three separate spheres at the finest rule exceed the element ceiling.
    let fine = job(
        "He 0 0 0\nHe 0 0 6\nHe 0 0 12",
        0,
        1,
        &format!(r#""method":{{"basis":"STO-3G",{SOLVENT},"cavity":{{"frequency":16}}}}"#),
    );
    for error in [
        workflow::plan(&fine, u64::MAX).expect_err("plan"),
        refusal(&ctx, &fine),
    ] {
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(
            error
                .to_string()
                .contains(&qemicore_solv::cavity::MAX_SURFACE_ELEMENTS.to_string()),
            "{error}"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// **The document.** The block survives JSON, and the report says which
/// energy `E` is, gives the gas-phase energy and the free energy beside it,
/// and states what the model leaves out.
#[test]
fn the_solvation_block_round_trips_and_is_reported() {
    let result = water_cpcm();
    let json = result.to_json().expect("json");
    let read = CalcResult::from_json(&json).expect("read");
    assert_eq!(&read, result);
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse");
    let block = &value["solvation"];
    assert_eq!(block["model"], "cpcm");
    assert_eq!(block["dielectric"], 78.39);
    assert_eq!(block["frequency"], 3);
    assert_eq!(block["energy_reported"], "solvated");
    assert_eq!(block["non_electrostatic"], "excluded");
    assert_eq!(block["energy_solvated"], value["energy"]["total"]);
    assert!(value.get("embedding").is_none());

    let text = markdown::render(result).expect("report");
    let solvation = result.solvation.as_ref().expect("block");
    assert!(text.contains("# H2O — RHF+C-PCM/6-31G"), "{text}");
    for line in [
        format!("| E(gas phase) | `{:.10}` | Eh | |", solvation.energy_gas),
        format!(
            "| ΔG(solv, electrostatic) | `{:.10}` | Eh | |",
            solvation.free_energy_electrostatic
        ),
        format!(
            "| E(reaction field) | `{:.10}` | Eh | |",
            solvation.reaction_field_energy
        ),
        "Implicit solvent (C-PCM, ε = 78.39,".to_owned(),
        "**E and E(scf) are the energy in solvent**".to_owned(),
        "Cavity: van der Waals radii × 1.2, icosahedral frequency 3,".to_owned(),
        "no outlying-charge correction is applied".to_owned(),
        "Non-electrostatic solvation terms (cavitation, dispersion, repulsion) are excluded"
            .to_owned(),
    ] {
        assert!(text.contains(&line), "missing {line:?} in\n{text}");
    }
}

/// **Analyses and exports follow the solvated density.** Charges and the
/// molden orbitals of a solvated job are those of the field converged in the
/// continuum: the oxygen is more negative than in the gas phase, the HOMO is
/// the solvated one, and the molden text is not the gas-phase job's.
#[test]
fn density_analyses_and_exports_describe_the_polarised_solute() {
    const TASK: &str = r#","task":{"molden":true,"charges":"hirshfeld","bond_orders":true}"#;
    let ctx = Ctx::new();
    let export = |method: &str, engine: &str| {
        let spec = water(&format!(
            r#""method":{{"method":"RHF","basis":"STO-3G"{method}}}{TASK}{engine}"#
        ));
        let (result, exports) = workflow::execute_with_exports(&ctx, &spec).expect("the job runs");
        assert!(result.error.is_none(), "{:?}", result.error);
        (result, exports.molden.expect("a molden file"))
    };
    let (solvated, solvated_molden) = export(
        r#","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":2}"#,
        "",
    );
    let (gas, gas_molden) = export("", r#","engine":{"stability":{"mode":"off"}}"#);
    assert!(solvated.solvation.is_some() && gas.solvation.is_none());
    let oxygen = |r: &CalcResult| r.props.as_ref().expect("props").mulliken[0];
    assert!(oxygen(&solvated) < oxygen(&gas) && oxygen(&gas) < 0.0);
    let props = solvated.props.as_ref().expect("props");
    assert!(props.bond_orders.is_some());
    let shift = solvated.diag.homo.expect("HOMO") - gas.diag.homo.expect("HOMO");
    assert!(shift.abs() > 1e-4, "the HOMO did not move: {shift}");
    assert_ne!(solvated_molden, gas_molden);
    assert!(
        solvated
            .warnings
            .iter()
            .all(|w| !w.code.ends_with("_UNAVAILABLE"))
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// **The store.** A solvated result is stored under its own key, reused as
/// a hit with its block intact, and survives an audit that recomputes it:
/// the audit compares the two new blocks among its fields.
#[test]
fn the_store_reuses_and_audits_a_solvated_result() {
    let ctx = Ctx::new();
    let spec = water(
        r#""method":{"method":"RHF","basis":"STO-3G","solvent":"cosmo","dielectric":78.39,"cavity":{"frequency":2}}"#,
    );
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first");
    assert!(!first.run.cached);
    let block = first.solvation.clone().expect("block");

    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("hit");
    assert!(hit.run.cached);
    assert_eq!(hit.solvation.as_ref(), Some(&block));
    assert_eq!(hit.energy.total.to_bits(), first.energy.total.to_bits());
    // The same job spelt otherwise is the same key.
    let respelt = water(
        r#""method":{"method":"RHF","basis":"STO-3G","solvent":"COSMO","dielectric":78.39,"cavity":{"frequency":2,"radius_scale":1.2}},"engine":{"stability":{"mode":"off"}}"#,
    );
    assert_eq!(
        CacheKey::of(&respelt).expect("key"),
        CacheKey::of(&spec).expect("key")
    );
    assert!(
        execute_cached(&ctx, &respelt, Some(&mut store))
            .expect("hit")
            .run
            .cached
    );
    // And the gas-phase job is another.
    let gas = water(r#""method":{"method":"RHF","basis":"STO-3G"}"#);
    assert!(
        store
            .lookup(&CacheKey::of(&gas).expect("key"))
            .expect("lookup")
            .is_none()
    );

    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    // Thirty-two fields before the environment blocks, and the two of them.
    assert_eq!(audit.compared_fields, 51);
    assert_eq!(audit.cached_digest, audit.recomputed_digest);
    assert_eq!(audited.solvation.as_ref(), Some(&block));

    // A stored block that is not what the job computes is found by name.
    let key = CacheKey::of(&spec).expect("key");
    let mut tampered = first.clone();
    tampered
        .solvation
        .as_mut()
        .expect("block")
        .free_energy_electrostatic += 1e-9;
    store.record(&key, &tampered, None).expect("record");
    let mismatch =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    assert_eq!(mismatch.status, Status::Fail);
    assert!(
        mismatch
            .error
            .as_ref()
            .is_some_and(|e| e.to_string().contains("/solvation")),
        "{:?}",
        mismatch.error
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// **The plan.** A solvated job's plan names the run the job will have,
/// prices the continuum's two tables on top of the gas-phase plan from the
/// surface the job then builds, admits or refuses them against the ceiling,
/// and states that no time is predicted and why.
#[test]
fn the_plan_prices_the_continuum_and_predicts_no_time() {
    let result = water_cpcm();
    let spec = water(WATER_CPCM);
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, "RHF+C-PCM/6-31G");
    assert_eq!(plan.spec.method.solvent, "cpcm");
    assert_eq!(plan.basis.functions, 13);

    // The gas-phase job with the analysis off is the same plan without the
    // continuum: the difference is the documented tables for K elements.
    let gas = workflow::plan(
        &water(
            r#""method":{"method":"RHF","basis":"6-31G"},"engine":{"stability":{"mode":"off"}}"#,
        ),
        u64::MAX,
    )
    .expect("plan");
    let elements = result.solvation.as_ref().expect("block").surface_elements as u64;
    let functions = plan.basis.functions as u64;
    let tables = 8 * elements * elements + 8 * elements * (functions * (functions + 1) / 2);
    assert_eq!(
        plan.memory.required_bytes - gas.memory.required_bytes,
        tables
    );
    assert!(plan.memory.fits);
    let tight = workflow::plan(&spec, plan.memory.required_bytes - 1).expect("plan");
    assert!(!tight.memory.fits);
    assert_eq!(tight.memory.required_bytes, plan.memory.required_bytes);

    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a time was predicted: {:?}", plan.cost);
    };
    for phrase in [
        "implicit-solvent",
        "two self-consistent fields",
        "gas phase",
        &format!("{elements} elements over 13 basis functions"),
        "no seconds-per-matrix constant has been measured",
        "is not quoted",
    ] {
        assert!(not_yet.contains(phrase), "{phrase}: {not_yet}");
    }
    assert!(matches!(gas.cost, CostEstimate::Predicted { .. }));

    // The run refuses what the plan says does not fit, and returns what it
    // held; a cancelled context stops it.
    let ctx = Ctx::new().with_memory_limit(64 * 1024);
    assert_eq!(refusal(&ctx, &spec).code(), "MEM_EXCEEDED");
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(refusal(&ctx, &spec).code(), "CANCELLED");
}

/// **The capabilities document** carries the environment block, built from
/// the constants the models enforce.
#[test]
fn the_capabilities_document_describes_the_continuum() {
    let document = workflow::capabilities_document().expect("capabilities");
    let environment = &document["environment"];
    let solvent = &environment["implicit_solvent"];
    assert_eq!(solvent["models"], serde_json::json!(["cpcm", "cosmo"]));
    assert_eq!(solvent["dielectric"]["required"], false);
    assert_eq!(solvent["dielectric"]["named_solvents"], true);
    assert_eq!(
        solvent["named_solvents"]["solvents"],
        qemicore_solv::solvents::SOLVENT_COUNT
    );
    assert!(solvent["dielectric"]["default"].is_null());
    assert_eq!(
        solvent["cavity"]["default_radius_scale"],
        qemicore_solv::cavity::DEFAULT_RADIUS_SCALE
    );
    assert_eq!(
        solvent["cavity"]["default_frequency"],
        qemicore_solv::cavity::DEFAULT_FREQUENCY
    );
    assert_eq!(
        solvent["cavity"]["max_surface_elements"],
        qemicore_solv::cavity::MAX_SURFACE_ELEMENTS
    );
    assert_eq!(
        solvent["cavity"]["max_frequency"],
        qemicore_solv::sphere::MAX_FREQUENCY
    );
    // SMD is described in its own block (tests/smd_jobs.rs).
    assert_eq!(solvent["unsupported_models"], serde_json::json!([]));
    assert_eq!(solvent["result"]["non_electrostatic"], "excluded");
    assert_eq!(
        environment["properties"],
        serde_json::json!(["energy", "gradient", "optimize"])
    );
    assert_eq!(
        environment["hessian_properties"],
        serde_json::json!(["frequencies", "saddle", "irc"])
    );
    assert_eq!(environment["certified_error_bound"], false);
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **End to end through the command line.** `qemicore run` on a solvated
/// job document writes the result the library returns and a report with the
/// solvation lines; `qemicore plan` names the same run; and a refused
/// combination exits non-zero naming the model.
#[test]
fn the_cli_runs_plans_and_refuses_a_solvated_job() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-solvation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let request = dir.join("water.in.json");
    let output = dir.join("water.out.json");
    let report = dir.join("water.md");
    std::fs::write(&request, water(WATER_CPCM).to_json().expect("job json")).expect("write");

    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&request)
        .arg("-o")
        .arg(&output)
        .arg("--report")
        .arg(&report)
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written =
        CalcResult::from_json(&std::fs::read_to_string(&output).expect("result")).expect("parse");
    let library = water_cpcm();
    assert_eq!(written.run.id, library.run.id);
    assert_eq!(written.plan.level, "RHF+C-PCM/6-31G");
    assert_eq!(
        written.energy.total.to_bits(),
        library.energy.total.to_bits()
    );
    assert_eq!(written.solvation, library.solvation);
    let text = std::fs::read_to_string(&report).expect("report");
    assert!(text.contains("| ΔG(solv, electrostatic) |"), "{text}");
    assert!(text.contains("Implicit solvent (C-PCM"), "{text}");

    let planned = Command::new(&bin)
        .args(["plan", "-r"])
        .arg(&request)
        .output()
        .expect("spawn");
    assert!(
        planned.status.success(),
        "{}",
        String::from_utf8_lossy(&planned.stderr)
    );
    let plan: serde_json::Value = serde_json::from_slice(&planned.stdout).expect("plan JSON");
    assert_eq!(plan["run_id"], library.run.id.as_str());
    assert!(plan["cost"].get("seconds").is_none(), "{}", plan["cost"]);

    let refused = dir.join("gradient.in.json");
    let refused_out = dir.join("gradient.out.json");
    let mut gradient = water(WATER_CPCM);
    // A polarizability is refused in an environment; a gradient and
    // frequencies run.
    gradient.task.prop = "polarizability".into();
    std::fs::write(&refused, gradient.to_json().expect("job json")).expect("write");
    let out = Command::new(&bin)
        .args(["run", "-r"])
        .arg(&refused)
        .arg("-o")
        .arg(&refused_out)
        .output()
        .expect("spawn");
    assert!(!out.status.success());
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stderr),
        std::fs::read_to_string(&refused_out).unwrap_or_default()
    );
    assert!(said.contains("C-PCM"), "{said}");
    assert!(said.contains("UNSUPPORTED"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Water in C-PCM at RHF/STO-3G, frequency 2, converged tightly enough that
/// central differences of its energy resolve the gradient to `1e-6`.
const WATER_CPCM_STO: &str = r#""method":{"method":"RHF","basis":"STO-3G","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":2}},"engine":{"convergence":1e-11}"#;

/// The gradient of water in C-PCM by the library: the reaction field built
/// at this geometry, the field converged with it, and
/// `qemicore_solv::gradient::run` on the two.
fn direct_gradient(
    mol: &Molecule,
    settings: ScfSettings,
) -> (f64, qemicore_solv::gradient::EnvironmentGradient) {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    let term = cpcm::run(&ctx, mol, &basis, &engine, continuum(Screening::Cpcm, 2)).expect("cpcm");
    let reference =
        rhf::run_with(&ctx, mol, &basis, &engine, settings, Some(&term)).expect("solvated");
    let found = qemicore_solv::gradient::run(
        &ctx,
        mol,
        &basis,
        qemicore_solv::gradient::Environment::Continuum(&term),
        qemicore_solv::gradient::Reference::Restricted(&reference),
    )
    .expect("gradient");
    (reference.energy_total, found)
}

/// **A gradient in a continuum is the library's, and the derivative of the
/// job's own energy.** The job's gradient is `gradient::run` on the field
/// converged in the continuum, to the bit; and each of its nine components
/// is the central difference of two energy jobs at displaced geometries to
/// `1e-6` Hartree per bohr — the cavity moving and switching with the atoms.
#[test]
fn a_continuum_gradient_is_the_library_call_and_the_derivative_of_the_energy() {
    let spec = water(&format!(r#"{WATER_CPCM_STO},"task":{{"prop":"gradient"}}"#));
    let result = run(&spec);
    let resolved = workflow::resolve(&spec).expect("resolved");
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let (energy, direct) = direct_gradient(&mol, resolved.scf);
    let gradient = result.gradient.as_ref().expect("a gradient block");
    assert_eq!(gradient.method, "analytic");
    assert_eq!(gradient.charges, None);
    assert_eq!(result.plan.level, "RHF+C-PCM/STO-3G");
    assert_eq!(result.energy.total.to_bits(), energy.to_bits());
    for (row, library) in gradient.components.iter().zip(&direct.total) {
        for axis in 0..3 {
            assert_eq!(row[axis].to_bits(), library[axis].to_bits());
        }
    }

    let step = 1e-4;
    let energy_at = |atom: usize, axis: usize, sign: f64| {
        let mut atoms = WATER_BOHR;
        atoms[atom].1[axis] += sign * step;
        let displaced = job(&xyz(&atoms), 0, 1, WATER_CPCM_STO);
        run(&displaced).energy.total
    };
    let mut worst = 0.0_f64;
    for atom in 0..3 {
        for axis in 0..3 {
            let central = (energy_at(atom, axis, 1.0) - energy_at(atom, axis, -1.0)) / (2.0 * step);
            let difference = (central - gradient.components[atom][axis]).abs();
            worst = worst.max(difference);
        }
    }
    println!("water C-PCM gradient vs central differences: largest difference {worst:.2e}");
    assert!(worst <= 1e-6, "{worst:e}");
}

/// **An optimisation in a continuum converges**, the cavity rebuilt at every
/// geometry: hydrogen in C-PCM at RHF/STO-3G from a stretched start, to a
/// structure where the library's own gradient in the continuum is below the
/// optimiser's force threshold.
#[test]
fn an_optimisation_in_a_continuum_converges() {
    let start = [("H", [0.0, 0.0, -0.8]), ("H", [0.0, 0.0, 0.8])];
    let spec = job(
        &xyz(&start),
        0,
        1,
        r#""method":{"method":"RHF","basis":"STO-3G","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":2}},"task":{"prop":"optimize"}"#,
    );
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("{:?}", plan.cost);
    };
    assert!(not_yet.contains("optimisation repeats"), "{not_yet}");
    let result = run(&spec);
    let block = result.opt.as_ref().expect("an optimisation block");
    assert!(block.converged, "{block:?}");
    let resolved = workflow::resolve(&spec).expect("resolved");
    let threshold = resolved.opt.expect("optimiser settings").max_force;
    let reached: Vec<(&str, [f64; 3])> = block
        .symbols
        .iter()
        .map(String::as_str)
        .zip(block.geometry.iter().copied())
        .collect();
    let mol = molecule(&xyz(&reached), 0, 1);
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = cpcm::run(&ctx, &mol, &basis, &engine, continuum(Screening::Cpcm, 2)).expect("cpcm");
    let reference =
        rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, Some(&term)).expect("solvated");
    let found = qemicore_solv::gradient::run(
        &ctx,
        &mol,
        &basis,
        qemicore_solv::gradient::Environment::Continuum(&term),
        qemicore_solv::gradient::Reference::Restricted(&reference),
    )
    .expect("gradient");
    let largest = found
        .total
        .iter()
        .flatten()
        .fold(0.0_f64, |m, g| m.max(g.abs()));
    let bond = (block.geometry[1][2] - block.geometry[0][2]).abs();
    println!(
        "H2 in C-PCM: {} cycles, bond {bond:.6} bohr, largest gradient {largest:.2e}",
        block.cycles
    );
    assert!(largest <= threshold, "{largest:e} > {threshold:e}");
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
}

/// **What the environment gradient does not cover is refused by name**: a
/// numerical gradient and a density-fitted reference. (A Kohn–Sham gradient
/// in a continuum is wired: `solvation_gradient_jobs.rs`.)
#[test]
fn numerical_and_fitted_environment_gradients_are_refused() {
    for (rest, phrase) in [
        (
            r#""method":{"method":"RHF","basis":"STO-3G","solvent":"cpcm","dielectric":78.39},"task":{"prop":"gradient","step":0.001}"#,
            "numerical gradient",
        ),
        (
            r#""method":{"method":"RHF","basis":"STO-3G","solvent":"cpcm","dielectric":78.39},"task":{"prop":"optimize"},"engine":{"fock":"df"}"#,
            "density-fitted reference",
        ),
    ] {
        let spec = water(rest);
        let error = refusal(&Ctx::new(), &spec);
        assert_eq!(error.code(), "UNSUPPORTED", "{rest}: {error}");
        let text = error.to_string();
        assert!(text.contains(phrase), "{text}");
        assert!(text.contains("C-PCM"), "{text}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err(phrase)
                .to_string(),
            text
        );
    }
}
