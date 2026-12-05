//! Point-charge embedding through the job layer.
//!
//! The model is validated where it lives, in `qemicore-solv`: against the
//! closed form for a one-function hydrogen atom, the multipole series of a
//! molecule's potential, and finite differences of the energy. What is held
//! here is the wiring: that a `JobSpec` carrying an `embedding` block reaches
//! the model with the charges it gave, in the unit it stated; that the
//! interaction energy and the reply at the charges are the numbers the
//! result, its JSON and its report carry; and that every request this build
//! cannot answer in external charges is refused in words that say so.
//!
//! # The references
//!
//! - **Direct.** Each job is held, to the bit, to the model called directly
//!   on a molecule parsed from the same geometry.
//! - **Electrostatics.** Far from a neutral molecule its potential is that of
//!   its dipole, `μ·n/R²`, and its field `2μ·n/R³` along the axis. The dipole
//!   is the one the job itself reports; the even multipoles are cancelled by
//!   taking the charge on either side of the molecule.
//! - **Finite differences through the job.** The force a job reports on a
//!   charge is minus the derivative of the job's own energy with the charge
//!   displaced, and the potential the derivative with the charge's value.
//! - **Identity.** The run ids of two requests from before the block existed
//!   are the ones recorded then.

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::report::markdown;
use qemicore::common::schema::cache::AuditOutcome;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, EmbeddingInfo, Exclusion, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore::workflow::store::{
    CacheKey, ResultStore, SqliteStore, Verification, execute_cached, execute_cached_verified,
};
use qemicore_basis::BasisSet;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::lda::Svwn;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, rhf, uhf};
use qemicore_solv::embedding::{self, EmbeddingResponse, PointCharge};
use qemicore_solv::sum::Sum;

/// Water at a near-equilibrium geometry, in Bohr: the molecule of
/// `crates/qemicore-solv/tests/embedding.rs`.
const WATER_BOHR: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.2217]),
    ("H", [0.0, 1.4309, -0.8867]),
    ("H", [0.0, -1.4309, -0.8867]),
];

/// Two charges near the molecule, in Bohr: those of the model's own tests.
const NEAR: [([f64; 3], f64); 2] = [([3.6, 1.1, -2.3], 0.45), ([-2.9, -3.3, 2.6], -0.6)];

/// Eighteen decimals of Angstrom, so the reader's conversion returns the
/// Bohr coordinates to the last bit or the one beside it; the direct
/// calculations parse this same text.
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

/// An `embedding` block in Bohr. Seventeen significant digits, so every
/// position and charge reads back as the number written.
fn block(charges: &[([f64; 3], f64)]) -> String {
    let list = charges
        .iter()
        .map(|([x, y, z], q)| format!(r#"{{"position":[{x:e},{y:e},{z:e}],"charge":{q:e}}}"#))
        .collect::<Vec<_>>()
        .join(",");
    format!(r#""embedding":{{"unit":"bohr","charges":[{list}]}}"#)
}

fn water(method: &str, charges: &[([f64; 3], f64)], engine: &str) -> JobSpec {
    let embedding = if charges.is_empty() {
        String::new()
    } else {
        format!(",{}", block(charges))
    };
    job(
        &xyz(&WATER_BOHR),
        0,
        1,
        &format!(r#""method":{{{method}}}{embedding}{engine}"#),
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

/// **MP2 in external charges is MP2 of the embedded orbitals.** The charges
/// are a fixed one-electron potential, so the reference is the embedded
/// Hartree–Fock job's to the bit and the correlation energy is the closed-shell
/// MP2 sum over the orbitals and orbital energies of a field converged in the
/// charges by direct calls — written out here from the four-index integrals.
#[test]
fn mp2_in_external_charges_is_the_correlation_energy_of_the_embedded_orbitals() {
    use qemicore_ints::{Derivative, IntegralEngine};
    let result = run(&water(r#""method":"MP2","basis":"6-31G""#, &NEAR, ""));
    let reference = water_near();
    assert_eq!(
        result.energy.scf.to_bits(),
        reference.energy.total.to_bits()
    );

    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let term = embedding::run(&ctx, &mol, &basis, &engine, &charges(&NEAR)).expect("embedding");
    let embedded =
        rhf::run_with(&ctx, &mol, &basis, &engine, scf(1e-8), Some(&term)).expect("embedded");
    let gas = rhf::run_with(&ctx, &mol, &basis, &engine, scf(1e-8), None).expect("gas");
    let eri = engine
        .eri_dense(
            &ctx,
            &basis,
            qemicore_ints::Screening::default(),
            Derivative::Value,
        )
        .expect("two-electron integrals");
    let by_hand = closed_shell_mp2(&eri, &embedded);
    let stated = result.energy.correlation.expect("the correlation energy");
    assert!(
        (stated - by_hand).abs() < 1e-10,
        "the job's correlation energy {stated} against the sum {by_hand}"
    );
    assert!((result.energy.total - (result.energy.scf + by_hand)).abs() < 1e-10);
    let in_gas = closed_shell_mp2(&eri, &gas);
    assert!(
        (by_hand - in_gas).abs() > 1e-6,
        "{by_hand} against the gas {in_gas}"
    );
}

/// **Coupled cluster in external charges is solved in the charges'
/// potential.** The reference energy the method recomputes is the embedded
/// SCF's, and the MP2 energy it reports on its way is the sum on the embedded
/// orbitals.
#[test]
fn coupled_cluster_in_external_charges_is_solved_in_their_potential() {
    use qemicore_ints::{Derivative, IntegralEngine};
    let result = run(&water(r#""method":"CCSD","basis":"6-31G""#, &NEAR, ""));
    let reference = water_near();
    assert_eq!(
        result.energy.scf.to_bits(),
        reference.energy.total.to_bits()
    );
    let info = result.coupled_cluster.as_ref().expect("coupled cluster");
    assert!(
        info.reference_energy_deviation < 1e-9,
        "{:e}",
        info.reference_energy_deviation
    );

    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let term = embedding::run(&ctx, &mol, &basis, &engine, &charges(&NEAR)).expect("embedding");
    let embedded =
        rhf::run_with(&ctx, &mol, &basis, &engine, scf(1e-8), Some(&term)).expect("embedded");
    let eri = engine
        .eri_dense(
            &ctx,
            &basis,
            qemicore_ints::Screening::default(),
            Derivative::Value,
        )
        .expect("two-electron integrals");
    let by_hand = closed_shell_mp2(&eri, &embedded);
    let on_the_way = info.mp2_correlation.expect("MP2 on the way");
    assert!(
        (on_the_way - by_hand).abs() < 1e-9,
        "{on_the_way} against the sum on the embedded orbitals {by_hand}"
    );
    assert!(info.ccsd_correlation < on_the_way);
}

/// `Σ_ijab (ia|jb)[2(ia|jb) − (ib|ja)] / (ε_i + ε_j − ε_a − ε_b)` over every
/// occupied and virtual orbital of `scf`, from the atomic-orbital integrals.
fn closed_shell_mp2(eri: &[f64], scf: &rhf::RhfResult) -> f64 {
    let c = &scf.coefficients;
    let (n, o) = (c.rows(), scf.n_occupied);
    let v = c.cols() - o;
    let at = |p: usize, q: usize, r: usize, s: usize| eri[((p * n + q) * n + r) * n + s];
    let mut half = vec![0.0; o * v * n * n];
    for i in 0..o {
        for a in 0..v {
            for mu in 0..n {
                for nu in 0..n {
                    let weight = c.get(mu, i) * c.get(nu, o + a);
                    for lambda in 0..n {
                        for sigma in 0..n {
                            half[((i * v + a) * n + lambda) * n + sigma] +=
                                weight * at(mu, nu, lambda, sigma);
                        }
                    }
                }
            }
        }
    }
    let mut full = vec![0.0; o * v * o * v];
    for ia in 0..o * v {
        for j in 0..o {
            for b in 0..v {
                let mut sum = 0.0;
                for lambda in 0..n {
                    for sigma in 0..n {
                        sum += c.get(lambda, j)
                            * c.get(sigma, o + b)
                            * half[(ia * n + lambda) * n + sigma];
                    }
                }
                full[ia * o * v + j * v + b] = sum;
            }
        }
    }
    let e = &scf.orbital_energies;
    let mut energy = 0.0;
    for i in 0..o {
        for a in 0..v {
            for j in 0..o {
                for b in 0..v {
                    let iajb = full[(i * v + a) * o * v + j * v + b];
                    let ibja = full[(i * v + b) * o * v + j * v + a];
                    energy += iajb * (2.0 * iajb - ibja) / (e[i] + e[j] - e[o + a] - e[o + b]);
                }
            }
        }
    }
    energy
}

/// The settings an environment job's field runs with, written out: the
/// compiled defaults with the stability analysis off.
fn scf(convergence: f64) -> ScfSettings {
    ScfSettings {
        convergence,
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    }
}

fn charges(list: &[([f64; 3], f64)]) -> Vec<PointCharge> {
    list.iter()
        .map(|(position, charge)| PointCharge {
            position: *position,
            charge: *charge,
        })
        .collect()
}

const RHF_631G: &str = r#""method":"RHF","basis":"6-31G""#;

fn water_near() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water(RHF_631G, &NEAR, "")))
}

fn assert_block_is_reply(block: &EmbeddingInfo, reply: &EmbeddingResponse, total_charge: f64) {
    assert_eq!(block.schema, reply.schema);
    assert_eq!(block.schema, embedding::CONTRACT_SCHEMA);
    assert_eq!(block.charges, reply.potential.len());
    assert_eq!(block.total_charge.to_bits(), total_charge.to_bits());
    assert_eq!(
        block.electronic.to_bits(),
        reply.energy.electronic.to_bits()
    );
    assert_eq!(block.nuclear.to_bits(), reply.energy.nuclear.to_bits());
    assert_eq!(block.interaction.to_bits(), reply.energy.total.to_bits());
    assert_eq!(block.charge_self_energy, Exclusion::Excluded);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let bits3 = |v: &[[f64; 3]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&block.potential), bits(&reply.potential));
    assert_eq!(bits3(&block.field), bits3(&reply.field));
    assert_eq!(
        bits3(&block.forces_on_charges),
        bits3(&reply.forces_on_charges)
    );
}

/// **The job is the model.** Water in two nearby charges: the energy, the
/// interaction's two parts and the reply at the charges are the direct
/// calculation's to the bit; the total contains the interaction and the
/// nuclear repulsion does not; and the same charges stated in Angstrom are
/// the same calculation under another id.
#[test]
fn an_embedded_job_is_the_direct_calculation_to_the_bit() {
    let result = water_near();
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let sites = charges(&NEAR);
    let term = embedding::run(&ctx, &mol, &basis, &engine, &sites).expect("embedding");
    let embedded =
        rhf::run_with(&ctx, &mol, &basis, &engine, scf(1e-8), Some(&term)).expect("embedded");
    let gas = rhf::run_with(&ctx, &mol, &basis, &engine, scf(1e-8), None).expect("gas");
    let reply = term
        .sites(&ctx, &mol, &basis, &Density::Restricted(&embedded.density))
        .expect("sites");

    assert_eq!(
        result.energy.total.to_bits(),
        embedded.energy_total.to_bits()
    );
    assert_eq!(result.energy.scf.to_bits(), embedded.energy_total.to_bits());
    assert_eq!(
        result.energy.nuclear.to_bits(),
        gas.energy_nuclear.to_bits()
    );
    assert_eq!(result.plan.level, "RHF+point-charges/6-31G");
    assert!(result.solvation.is_none());
    assert!(result.diag.stability.is_none());
    assert!(result.unc.omitted.is_empty(), "{:?}", result.unc.omitted);
    let block = result.embedding.as_ref().expect("an embedding block");
    assert_block_is_reply(block, &reply, 0.45 + -0.6);
    println!(
        "water RHF/6-31G in two charges: E {:.10}, gas {:.10}, interaction {:.10} (electrons \
         {:.10}, nuclei {:.10}), potentials {:?}",
        result.energy.total,
        gas.energy_total,
        block.interaction,
        block.electronic,
        block.nuclear,
        block.potential
    );
    assert_eq!(
        block.interaction.to_bits(),
        (block.electronic + block.nuclear).to_bits()
    );
    // The force on a charge is the charge times the field there, exactly.
    for ((force, field), (_, q)) in block.forces_on_charges.iter().zip(&block.field).zip(&NEAR) {
        for axis in 0..3 {
            assert_eq!(force[axis].to_bits(), (q * field[axis]).to_bits());
        }
    }
    // A variational sandwich. The total less the interaction is the
    // molecule's own energy at the polarised density, which lies above the
    // gas-phase minimum by the cost of the distortion; and the gas-phase
    // density in the same charges is a trial state for the embedded field, so
    // the converged total lies below it.
    let distortion = result.energy.total - block.interaction - gas.energy_total;
    let frozen = term
        .energy(&Density::Restricted(&gas.density))
        .expect("energy")
        .total;
    println!("distortion {distortion:.10}, frozen-density interaction {frozen:.10}");
    assert!(distortion > 0.0, "{distortion}");
    assert!(result.energy.total < gas.energy_total + frozen);

    // The same charges in Angstrom: one calculation, to the conversion's
    // rounding, and another document.
    let list = NEAR
        .iter()
        .map(|([x, y, z], q)| {
            format!(
                r#"{{"position":[{:.18},{:.18},{:.18}],"charge":{q:e}}}"#,
                Length::bohr(*x).as_angstrom(),
                Length::bohr(*y).as_angstrom(),
                Length::bohr(*z).as_angstrom()
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let angstrom = run(&job(
        &xyz(&WATER_BOHR),
        0,
        1,
        &format!(r#""method":{{{RHF_631G}}},"embedding":{{"unit":"Angstrom","charges":[{list}]}}"#),
    ));
    assert!((angstrom.energy.total - result.energy.total).abs() < 1e-10);
    assert_ne!(angstrom.run.id, result.run.id);

    // The embedding is added to the Fock matrix whatever built its
    // two-electron part: a density-fitted job's interaction is the dense
    // one's to within the fitting error it budgets.
    let fitted = run(&water(RHF_631G, &NEAR, r#","engine":{"fock":"df"}"#));
    let shift = fitted.embedding.as_ref().expect("block").interaction - block.interaction;
    let budgeted = fitted.fitting.as_ref().expect("the fit").error_estimate;
    println!("fitted: interaction {shift:.2e} from the dense job; budgeted {budgeted:.1e}");
    assert!(shift.abs() < budgeted, "{shift}");
}

/// **A distant charge sees the job's own dipole.** With the charge at `±R`
/// along the dipole from the centre of nuclear charge, the antisymmetric
/// part of the interaction is `qμ/R²` and of the potential `μ/R²`, and the
/// symmetric part of the axial field is `2μ/R³`: the even multipoles cancel
/// between the two sides, leaving the octupole at relative order `1/R²`.
#[test]
fn a_distant_charge_feels_the_dipole_the_job_reports() {
    let (distance, q) = (100.0_f64, 0.5);
    let gas = run(&water(RHF_631G, &[], ""));
    let dipole = gas
        .props
        .as_ref()
        .and_then(|p| p.dipole.as_ref())
        .expect("dipole");
    let norm = dipole.au.iter().map(|c| c * c).sum::<f64>().sqrt();
    assert!(norm > 0.5, "water has a dipole: {norm}");
    let n = dipole.au.map(|c| c / norm);
    let at = |sign: f64| {
        let position = [0, 1, 2].map(|i| dipole.origin_bohr[i] + sign * distance * n[i]);
        run(&water(RHF_631G, &[(position, q)], ""))
    };
    let (far, near) = (at(1.0), at(-1.0));
    let read = |r: &CalcResult| {
        let block = r.embedding.as_ref().expect("block");
        let mu = r
            .props
            .as_ref()
            .and_then(|p| p.dipole.as_ref())
            .expect("dipole")
            .au;
        let axial = |v: [f64; 3]| (0..3).map(|i| v[i] * n[i]).sum::<f64>();
        (
            block.interaction,
            block.potential[0],
            axial(block.field[0]),
            axial(mu),
            r.energy.total,
        )
    };
    let (plus, minus) = (read(&far), read(&near));
    // The dipole each embedded job reports, averaged over the two sides: the
    // charge polarises the molecule by about α q/R², in opposite senses.
    let mu = 0.5 * (plus.3 + minus.3);
    let potential = mu / distance.powi(2);
    let interaction = 0.5 * (plus.0 - minus.0);
    let seen = 0.5 * (plus.1 - minus.1);
    let field = 0.5 * (plus.2 + minus.2);
    let total = 0.5 * (plus.4 - minus.4);
    println!(
        "mu {mu:.8} a.u.; q mu/R^2 {:.10e}: interaction {interaction:.10e}, total {total:.10e}; \
         mu/R^2 {potential:.10e}: potential {seen:.10e}; 2mu/R^3 {:.10e}: field {field:.10e}",
        q * potential,
        2.0 * mu / distance.powi(3)
    );
    assert!((interaction / (q * potential) - 1.0).abs() < 1e-3);
    assert!((seen / potential - 1.0).abs() < 1e-3);
    assert!((field / (2.0 * mu / distance.powi(3)) - 1.0).abs() < 1e-3);
    // The total energy moves by the interaction, to the same order.
    assert!((total / (q * potential) - 1.0).abs() < 1e-3);
    // A positive charge on the positive end of the dipole is repelled.
    assert!(plus.0 > 0.0 && minus.0 < 0.0);
}

/// **Forces and potentials are derivatives of the job's energy.** The force
/// on an external charge is Hellmann–Feynman, exact for a converged field:
/// held to central differences of the job's own total energy with the charge
/// displaced. The potential at a charge is the derivative with its value.
#[test]
fn the_reply_at_the_charges_is_the_derivative_of_the_job_energy() {
    const METHOD: &str = r#""method":"RHF","basis":"STO-3G""#;
    const TIGHT: &str = r#","engine":{"convergence":1e-10}"#;
    let energy = |sites: &[([f64; 3], f64)]| run(&water(METHOD, sites, TIGHT)).energy.total;
    let reference = run(&water(METHOD, &NEAR, TIGHT));
    let block = reference.embedding.as_ref().expect("block");
    let step = 1e-3;
    let mut worst: f64 = 0.0;
    for axis in 0..3 {
        let mut plus = NEAR;
        let mut minus = NEAR;
        plus[0].0[axis] += step;
        minus[0].0[axis] -= step;
        let force = -(energy(&plus) - energy(&minus)) / (2.0 * step);
        worst = worst.max((force - block.forces_on_charges[0][axis]).abs());
    }
    let dq = 1e-3;
    let mut plus = NEAR;
    let mut minus = NEAR;
    plus[1].1 += dq;
    minus[1].1 -= dq;
    let potential = (energy(&plus) - energy(&minus)) / (2.0 * dq);
    println!(
        "force on charge 0: worst component error {worst:.2e} Eh/Bohr; potential at charge 1: \
         {potential:.10} by difference, {:.10} reported",
        block.potential[1]
    );
    assert!(worst < 1e-6, "{worst}");
    assert!((potential - block.potential[1]).abs() < 1e-6);
}

/// **Open shells and functionals.** An unrestricted radical and a Kohn–Sham
/// molecule in external charges are the direct calculations to the bit —
/// the second with the exchange-correlation term and the embedding summed
/// into the one contribution the driver takes.
#[test]
fn unrestricted_and_kohn_sham_jobs_are_embedded_too() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());

    let geom = xyz(&[("O", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 1.8324])]);
    let sites = [([0.0, 2.5, 4.0], -0.4)];
    let result = run(&job(
        &geom,
        0,
        2,
        &format!(
            r#""method":{{"method":"UHF","basis":"STO-3G"}},{}"#,
            block(&sites)
        ),
    ));
    assert_eq!(result.plan.level, "UHF+point-charges/STO-3G");
    let mol = molecule(&geom, 0, 2);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let term = embedding::run(&ctx, &mol, &basis, &engine, &charges(&sites)).expect("embedding");
    let embedded =
        uhf::run_with(&ctx, &mol, &basis, &engine, scf(1e-8), Some(&term)).expect("embedded");
    assert_eq!(
        result.energy.total.to_bits(),
        embedded.energy_total.to_bits()
    );
    let reply = term
        .sites(
            &ctx,
            &mol,
            &basis,
            &Density::Unrestricted {
                alpha: &embedded.alpha.density,
                beta: &embedded.beta.density,
            },
        )
        .expect("sites");
    assert_block_is_reply(result.embedding.as_ref().expect("block"), &reply, -0.4);
    assert!(result.diag.s_squared.is_some());

    let spec = water(
        r#""method":"RHF","functional":"SVWN","basis":"STO-3G""#,
        &NEAR,
        r#","engine":{"grid":{"preset":"coarse"}}"#,
    );
    let result = run(&spec);
    assert_eq!(result.plan.level, "SVWN+point-charges/STO-3G");
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let grid = workflow::resolve(&spec)
        .expect("resolve")
        .grid
        .expect("grid");
    let xc = XcContribution::new(&ctx, &mol, &basis, Box::new(Svwn), grid).expect("xc");
    let term = embedding::run(&ctx, &mol, &basis, &engine, &charges(&NEAR)).expect("embedding");
    let both = Sum::new(vec![&xc, &term]).expect("sum");
    let embedded =
        rhf::run_with(&ctx, &mol, &basis, &engine, scf(1e-8), Some(&both)).expect("embedded");
    assert_eq!(
        result.energy.total.to_bits(),
        embedded.energy_total.to_bits()
    );
    let reply = term
        .sites(&ctx, &mol, &basis, &Density::Restricted(&embedded.density))
        .expect("sites");
    assert_block_is_reply(
        result.embedding.as_ref().expect("block"),
        &reply,
        0.45 + -0.6,
    );
    assert!(result.diag.xc_electrons.is_some());
}

/// One charge on the axis, in Bohr: the list the identity test varies.
const ONE: &str = r#"[{"position":[0.0,0.0,9.0],"charge":0.5}]"#;

/// **Identity.** A job without the block has the run id it had before the
/// block existed; with it, the id covers every charge and the unit, and
/// nothing about how the unit or the contract was spelt.
#[test]
fn run_ids_are_unchanged_without_charges_and_canonical_with_them() {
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
    let id = |embedding: &str, engine: &str| {
        let spec = job(
            OLD_WATER,
            0,
            1,
            &format!(r#""method":{{"basis":"STO-3G"}},"embedding":{embedding}{engine}"#),
        );
        workflow::settings::canonical_spec(&spec)
            .expect("canonical")
            .content_hash()
            .expect("hash")
            .short()
    };
    let base = id(&format!(r#"{{"unit":"bohr","charges":{ONE}}}"#), "");
    for same in [
        format!(r#"{{"unit":"Bohr","charges":{ONE}}}"#),
        format!(r#"{{"unit":" BOHR ","charges":{ONE}}}"#),
        format!(r#"{{"schema":"qemicore.embedding/1","unit":"bohr","charges":{ONE}}}"#),
    ] {
        assert_eq!(id(&same, ""), base, "{same}");
    }
    assert_eq!(
        id(
            &format!(r#"{{"unit":"bohr","charges":{ONE}}}"#),
            r#","engine":{"stability":{"mode":"off"}}"#
        ),
        base
    );
    let mut seen = vec![base];
    for different in [
        format!(r#"{{"unit":"angstrom","charges":{ONE}}}"#),
        r#"{"unit":"bohr","charges":[{"position":[0.0,0.0,9.0],"charge":0.6}]}"#.to_owned(),
        r#"{"unit":"bohr","charges":[{"position":[0.0,0.0,9.5],"charge":0.5}]}"#.to_owned(),
        r#"{"unit":"bohr","charges":[{"position":[0.0,0.0,9.0],"charge":0.5},{"position":[0.0,9.0,0.0],"charge":-0.5}]}"#.to_owned(),
    ] {
        let next = id(&different, "");
        assert!(!seen.contains(&next), "{different} shares an id");
        seen.push(next);
    }
    let canonical = workflow::settings::canonical_spec(&job(
        OLD_WATER,
        0,
        1,
        &format!(r#""embedding":{{"unit":"Bohr","charges":{ONE}}}"#),
    ))
    .expect("canonical");
    let written = canonical.embedding.as_ref().expect("block");
    assert_eq!(written.unit, "bohr");
    assert_eq!(written.schema.as_deref(), Some(embedding::CONTRACT_SCHEMA));
    assert_eq!(
        canonical
            .engine
            .stability
            .as_ref()
            .and_then(|s| s.mode.as_deref()),
        Some("off")
    );
    assert_eq!(
        workflow::settings::canonical_spec(&canonical).expect("again"),
        canonical
    );
    // With the unit removed, the canonical block in Bohr is the model's own
    // request, field for field.
    let mut value = serde_json::to_value(written).expect("json");
    value.as_object_mut().expect("object").remove("unit");
    let request: embedding::EmbeddingRequest = serde_json::from_value(value).expect("request");
    request.validate().expect("a valid request");
    assert_eq!(request.charges, charges(&[([0.0, 0.0, 9.0], 0.5)]));
}

/// The block every refused request carries.
const BLOCK: &str = r#""embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.5}]}"#;

/// Every method, route, task and engine option the embedding cannot be
/// combined with: the request members beside the block, and the phrase the
/// refusal must carry.
const REFUSED_WITH: [(&str, &str, &str); 17] = [
    (
        "orbital irrep labels",
        r#""task":{"irreps":true}"#,
        "task.irreps",
    ),
    // An MP2 energy runs in the charges (the PTE scheme, exact for a fixed
    // external potential); its derivatives do not.
    (
        "an MP2 gradient",
        r#""method":{"method":"MP2"},"task":{"prop":"gradient"}"#,
        "MP2 and task.prop",
    ),
    // Coupled cluster runs in the charges too, on every route; a derivative
    // and a truncation to frozen natural orbitals do not.
    (
        "a CCSD gradient",
        r#""method":{"method":"CCSD"},"task":{"prop":"gradient"}"#,
        "CCSD",
    ),
    (
        "CCSD(T) in frozen natural orbitals",
        r#""method":{"method":"CCSD(T)","fno_threshold":1e-4}"#,
        "method.fno_threshold",
    ),
    // A restricted open-shell reference converges its energy in the
    // charges; its gradient is the gas-phase operator's.
    (
        "an ROHF gradient",
        r#""method":{"method":"ROHF"},"task":{"prop":"gradient"}"#,
        "ROHF and task.prop",
    ),
    (
        "an ECP method",
        r#""method":{"method":"ECP-RHF","basis":"LANL2DZ"}"#,
        "effective core potential",
    ),
    ("an X2C method", r#""method":{"method":"X2C-RHF"}"#, "X2C"),
    (
        "an explicit nuclear model",
        r#""method":{"nuclei":{"model":"point"}}"#,
        "nuclear model",
    ),
    (
        "a cell",
        r#""cell":{"periodic":[true,true,true],"charges_e":[1.0,-1.0]}"#,
        "periodic",
    ),
    (
        "counterpoise",
        r#""task":{"counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":2},{"atoms":[1],"charge":0,"multiplicity":2}]}}"#,
        "task.counterpoise",
    ),
    (
        "a retained interaction",
        r#""engine":{"interaction":{"kind":"spectral","cholesky_threshold":1e-8,"spectral_threshold":1e-6}}"#,
        "engine.interaction",
    ),
    (
        "an active space",
        r#""task":{"active_space":{"electrons":2,"orbitals":2}}"#,
        "task.active_space",
    ),
    (
        "an accuracy target",
        r#""task":{"target":"25 kcal/mol"}"#,
        "accuracy contract",
    ),
    (
        "a basis-set ladder",
        r#""method":{"basis":"cc-pV[DT]Z"}"#,
        "ladder",
    ),
    (
        "a stability check",
        r#""engine":{"stability":{"mode":"check"}}"#,
        "stability analysis",
    ),
    (
        "a Cholesky factorization",
        r#""engine":{"cholesky_threshold":1e-6}"#,
        "Cholesky",
    ),
    (
        "a solvent as well",
        r#""method":{"solvent":"cosmo","dielectric":4.0}"#,
        "COSMO",
    ),
];

/// **Refusals.** Every part of a request the embedding cannot be combined
/// with is refused as unsupported, naming the embedding and the part, by
/// `execute`, by `plan` and by the resolver alike. The routes named here —
/// periodic, X2C, paired ECP, retained interaction — never read a top-level
/// block of their own accord, which is why the refusal is at the door.
#[test]
fn every_unsupported_combination_is_refused_naming_the_embedding() {
    let ctx = Ctx::new();
    let mut cases: Vec<(String, String, &str)> = Vec::new();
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
            format!(r#"{BLOCK},"task":{{"prop":"{prop}"}}"#),
            "task.prop",
        ));
    }
    for (name, body, phrase) in REFUSED_WITH {
        cases.push((name.to_owned(), format!("{BLOCK},{body}"), phrase));
    }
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
            said.contains("point-charge embedding"),
            "{name}: the refusal does not name the embedding: {said}"
        );
        assert!(said.contains(phrase), "{name}: {said}");
        let planned = workflow::plan(&spec, u64::MAX).expect_err(name);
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

/// **Malformed blocks.** A missing or unknown unit, a foreign contract, an
/// empty list, more charges than a job accepts and a charge on top of a
/// nucleus are each refused, naming the embedding.
#[test]
fn malformed_embeddings_are_refused() {
    const H2: &str = "H 0 0 0\nH 0 0 0.74";
    let ctx = Ctx::new();
    // No unit is not a document: the field is required.
    let missing = format!(
        r#"{{"mol":{{"geom":{}}},"embedding":{{"charges":[{{"position":[0,0,9],"charge":0.5}}]}}}}"#,
        serde_json::to_string(H2).expect("geometry")
    );
    let error = JobSpec::from_json(&missing).expect_err("a unit is required");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("unit"), "{error}");

    for (embedding, field) in [
        (
            r#"{"unit":"nm","charges":[{"position":[0,0,9],"charge":0.5}]}"#,
            "embedding.unit",
        ),
        (r#"{"unit":"bohr","charges":[]}"#, "embedding.charges"),
        (
            r#"{"schema":"qemicore.embedding/2","unit":"bohr","charges":[{"position":[0,0,9],"charge":0.5}]}"#,
            "embedding.schema",
        ),
    ] {
        let spec = job(H2, 0, 1, &format!(r#""embedding":{embedding}"#));
        let error = refusal(&ctx, &spec);
        assert_eq!(error.code(), "INVALID_INPUT", "{embedding}: {error}");
        let said = error.to_string();
        assert!(said.contains(field), "{embedding}: {said}");
        assert!(said.contains("point-charge embedding"), "{said}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX)
                .expect_err(embedding)
                .to_string(),
            said
        );
    }

    let mut many = job(
        H2,
        0,
        1,
        r#""embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.01}]}"#,
    );
    let list = &mut many.embedding.as_mut().expect("block").charges;
    let one = list[0];
    *list = vec![one; workflow::environment::MAX_EMBEDDING_CHARGES + 1];
    let error = refusal(&ctx, &many);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error
            .to_string()
            .contains("point-charge embedding in 4097 charges")
    );
    assert!(error.to_string().contains("at most 4096"));

    // A charge on top of a nucleus has no finite energy: the model refuses
    // it once the molecule is known, and the job fails under its own id.
    let on_nucleus = job(
        H2,
        0,
        1,
        r#""embedding":{"unit":"angstrom","charges":[{"position":[0,0,0.74],"charge":0.5}]}"#,
    );
    let result = workflow::execute(&ctx, &on_nucleus).expect("a failed result");
    assert_eq!(result.status, Status::Fail);
    assert_eq!(
        result.run.id,
        workflow::plan(&on_nucleus, u64::MAX).expect("plan").run_id
    );
    let error = result.error.expect("error");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("nucleus of atom 1"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}

/// **The document.** The block survives JSON, and the report states that
/// the energy includes the interaction, splits it, names the excluded
/// self-energy and tabulates the reply at the charges.
#[test]
fn the_embedding_block_round_trips_and_is_reported() {
    let result = water_near();
    let json = result.to_json().expect("json");
    assert_eq!(&CalcResult::from_json(&json).expect("read"), result);
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse");
    let block = &value["embedding"];
    assert_eq!(block["schema"], "qemicore.embedding/1");
    assert_eq!(block["charges"], 2);
    assert_eq!(block["charge_self_energy"], "excluded");
    assert_eq!(block["potential"].as_array().expect("array").len(), 2);
    assert_eq!(
        block["forces_on_charges"][1]
            .as_array()
            .expect("array")
            .len(),
        3
    );
    assert!(value.get("solvation").is_none());

    let text = markdown::render(result).expect("report");
    let embedding = result.embedding.as_ref().expect("block");
    assert!(text.contains("# H2O — RHF+point-charges/6-31G"), "{text}");
    for line in [
        format!(
            "| E(molecule–charges) | `{:.10}` | Eh | |",
            embedding.interaction
        ),
        "Point-charge embedding (2 external charges, total `-0.150000` e; contract \
         `qemicore.embedding/1`)"
            .to_owned(),
        "**E and E(scf) include the molecule–charge interaction**".to_owned(),
        "The Coulomb energy of the external charges with one another is excluded.".to_owned(),
        format!("| 2 | `{:+.8}` |", embedding.potential[1]),
    ] {
        assert!(text.contains(&line), "missing {line:?} in\n{text}");
    }
}

/// **The store and the plan.** An embedded result is reused and audited
/// with its block among the compared fields; its plan names the same run,
/// adds the one matrix the embedding holds, and predicts no time.
#[test]
fn the_store_and_the_plan_carry_an_embedded_job() {
    const METHOD: &str = r#""method":"RHF","basis":"STO-3G""#;
    let ctx = Ctx::new();
    let spec = water(METHOD, &NEAR, "");
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first");
    assert!(!first.run.cached);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("hit");
    assert!(hit.run.cached);
    assert_eq!(hit.embedding, first.embedding);
    let audited =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert_eq!(audit.compared_fields, 51);
    let key = CacheKey::of(&spec).expect("key");
    let mut tampered = first.clone();
    tampered.embedding.as_mut().expect("block").potential[0] += 1e-9;
    store.record(&key, &tampered, None).expect("record");
    let mismatch =
        execute_cached_verified(&ctx, &spec, &mut store, Verification::default()).expect("audit");
    assert_eq!(mismatch.status, Status::Fail);
    assert!(
        mismatch
            .error
            .as_ref()
            .is_some_and(|e| e.to_string().contains("/embedding")),
        "{:?}",
        mismatch.error
    );
    assert_eq!(ctx.memory().used(), 0);

    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, first.run.id);
    assert_eq!(plan.plan.level, "RHF+point-charges/STO-3G");
    let gas = workflow::plan(
        &water(METHOD, &[], r#","engine":{"stability":{"mode":"off"}}"#),
        u64::MAX,
    )
    .expect("plan");
    let functions = plan.basis.functions as u64;
    assert_eq!(
        plan.memory.required_bytes - gas.memory.required_bytes,
        8 * functions * functions
    );
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a time was predicted: {:?}", plan.cost);
    };
    for phrase in [
        "point-charge embedding",
        "one potential-integral matrix per external charge — 2 over 7 basis functions",
        "is not quoted",
    ] {
        assert!(not_yet.contains(phrase), "{phrase}: {not_yet}");
    }

    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["environment"]["embedding"];
    assert_eq!(block["contract"], embedding::CONTRACT_SCHEMA);
    assert_eq!(block["unit_required"], true);
    assert_eq!(block["units"], serde_json::json!(["angstrom", "bohr"]));
    assert_eq!(
        block["max_charges"],
        workflow::environment::MAX_EMBEDDING_CHARGES
    );
    assert_eq!(block["result"]["charge_self_energy"], "excluded");
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

/// **End to end through the command line.** `qemicore run` on an embedded
/// job writes the result the library returns and a report with the embedding
/// lines; `qemicore plan` names the same run; a refused combination exits
/// non-zero naming the embedding.
#[test]
fn the_cli_runs_plans_and_refuses_an_embedded_job() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join(format!("qemicore-embedding-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let request = dir.join("water.in.json");
    let output = dir.join("water.out.json");
    let report = dir.join("water.md");
    let spec = water(RHF_631G, &NEAR, "");
    std::fs::write(&request, spec.to_json().expect("job json")).expect("write");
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
    let library = water_near();
    assert_eq!(written.run.id, library.run.id);
    assert_eq!(
        written.energy.total.to_bits(),
        library.energy.total.to_bits()
    );
    assert_eq!(written.embedding, library.embedding);
    let text = std::fs::read_to_string(&report).expect("report");
    assert!(
        text.contains("Point-charge embedding (2 external charges"),
        "{text}"
    );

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

    let refused = dir.join("gradient.in.json");
    let refused_out = dir.join("gradient.out.json");
    let mut gradient = spec;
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
    assert!(said.contains("point-charge embedding"), "{said}");
    assert!(said.contains("UNSUPPORTED"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// An `embedding` block of Gaussian charges in Bohr, one exponent each.
fn gaussian_block(charges: &[([f64; 3], f64)], exponents: &[f64]) -> String {
    let list = charges
        .iter()
        .zip(exponents)
        .map(|(([x, y, z], q), zeta)| {
            format!(r#"{{"position":[{x:e},{y:e},{z:e}],"charge":{q:e},"exponent":{zeta:e}}}"#)
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(r#""embedding":{{"unit":"bohr","charges":[{list}]}}"#)
}

/// **A gradient in point charges is the library's.** Water RHF/6-31G in the
/// two charges: `gradient::run` on the field converged in the embedding, to
/// the bit — the gradient on the nuclei and, in `gradient.charges`, the
/// gradient on the charges' positions, which is minus the forces the
/// embedding block reports.
#[test]
fn an_embedded_gradient_is_the_library_call() {
    let spec = water(RHF_631G, &NEAR, r#","task":{"prop":"gradient"}"#);
    let result = run(&spec);
    let resolved = workflow::resolve(&spec).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let term = embedding::run(&ctx, &mol, &basis, &engine, &charges(&NEAR)).expect("embedding");
    let reference =
        rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, Some(&term)).expect("embedded");
    let direct = qemicore_solv::gradient::run(
        &ctx,
        &mol,
        &basis,
        qemicore_solv::gradient::Environment::Charges(&term),
        qemicore_solv::gradient::Reference::Restricted(&reference),
    )
    .expect("gradient");
    let gradient = result.gradient.as_ref().expect("a gradient block");
    let bits = |rows: &[[f64; 3]]| {
        rows.iter()
            .flat_map(|r| r.iter().map(|x| x.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(gradient.method, "analytic");
    assert_eq!(bits(&gradient.components), bits(&direct.total));
    let on_charges = gradient
        .charges
        .as_ref()
        .expect("the gradient on the charges");
    assert_eq!(
        bits(on_charges),
        bits(direct.charges.as_ref().expect("library charges"))
    );
    let block = result.embedding.as_ref().expect("the embedding block");
    for (gradient, force) in on_charges.iter().zip(&block.forces_on_charges) {
        for axis in 0..3 {
            assert_eq!(gradient[axis].to_bits(), (-force[axis]).to_bits());
        }
    }
}

/// **Gaussian charges are `run_gaussian`.** The same two charges smeared
/// with exponents: the energy job and the gradient job are the library's to
/// the bit; the level names the smeared model; a block that mixes point and
/// Gaussian charges, or a non-positive exponent, is refused by field.
#[test]
fn gaussian_charges_are_the_library_call() {
    let exponents = [0.8, 1.7];
    let body = format!(
        r#""method":{{{RHF_631G}}},{}"#,
        gaussian_block(&NEAR, &exponents)
    );
    let energy_spec = job(&xyz(&WATER_BOHR), 0, 1, &body);
    let gradient_spec = job(
        &xyz(&WATER_BOHR),
        0,
        1,
        &format!(r#"{body},"task":{{"prop":"gradient"}}"#),
    );
    let energy_job = run(&energy_spec);
    let gradient_job = run(&gradient_spec);
    let resolved = workflow::resolve(&gradient_spec).expect("resolved");
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = molecule(&xyz(&WATER_BOHR), 0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let term = embedding::run_gaussian(&ctx, &mol, &basis, &charges(&NEAR), &exponents)
        .expect("Gaussian embedding");
    let reference =
        rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, Some(&term)).expect("embedded");
    let direct = qemicore_solv::gradient::run(
        &ctx,
        &mol,
        &basis,
        qemicore_solv::gradient::Environment::Charges(&term),
        qemicore_solv::gradient::Reference::Restricted(&reference),
    )
    .expect("gradient");
    assert_eq!(energy_job.plan.level, "RHF+gaussian-charges/6-31G");
    assert_eq!(
        energy_job.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
    let point = water_near();
    println!(
        "water in two Gaussian charges: {:.10} (point charges {:.10})",
        energy_job.energy.total, point.energy.total
    );
    assert_ne!(
        energy_job.energy.total.to_bits(),
        point.energy.total.to_bits()
    );
    let gradient = gradient_job.gradient.as_ref().expect("a gradient block");
    for (row, library) in gradient.components.iter().zip(&direct.total) {
        for axis in 0..3 {
            assert_eq!(row[axis].to_bits(), library[axis].to_bits());
        }
    }

    let mixed = r#""method":{"method":"RHF","basis":"6-31G"},"embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.5,"exponent":1.0},{"position":[0,9,0],"charge":-0.5}]}"#;
    let negative = r#""method":{"method":"RHF","basis":"6-31G"},"embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.5,"exponent":-1.0}]}"#;
    for rest in [mixed, negative] {
        let spec = job(&xyz(&WATER_BOHR), 0, 1, rest);
        let error = refusal(&Ctx::new(), &spec);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains("embedding.charges"), "{error}");
    }
}
