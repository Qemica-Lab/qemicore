//! SMD18's radii (`method.smd_radii = "smd18"`) with derivatives and the
//! solvation certificate: the gradient job is `gradient::run` on the model
//! `smd::run_with_table` builds, whose CDS gradient reads the table's own
//! radii, and it is the central difference of that model's `E_SCF + G_CDS`
//! (validated on CH3Br, HF/STO-3G); the certificate is `sensitivity::run`
//! with `Model::SmdTable`, bromine's radius filed under the `smd18` table.
//! A frequency-2 cavity keeps every SCF cheap.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_scf::rhf;
use qemicore_solv::gradient::{self, Environment, Reference};
use qemicore_solv::radii::ElementPolicy;
use qemicore_solv::{sensitivity, smd};
use serde_json::{Value, json};

/// The field in the continuum as a job converges it: after the gas phase's,
/// from its orbitals, on one preparation of the integrals
/// (`guided::rhf_after_reference`). The gas phase's term is the functional's,
/// or none.
fn after_gas(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: qemicore_scf::ScfSettings,
    gas_term: Option<&dyn qemicore_scf::fock::FockContribution>,
    term: &dyn qemicore_scf::fock::FockContribution,
) -> rhf::RhfResult {
    qemicore_scf::guess::guided::rhf_after_reference(
        ctx,
        &ctx.child("gas-phase"),
        mol,
        basis,
        &MdEngine::new(),
        settings,
        gas_term,
        Some(term),
    )
    .expect("the two fields")
    .1
    .result
}

/// Bromomethane, Å: C–Br 1.94, C–H 1.09, H–C–Br 107.7°.
const CH3BR: &str = "C 0.000000 0.000000 0.000000\nBr 0.000000 0.000000 1.940000\n\
    H 1.038400 0.000000 -0.331400\nH -0.519200 0.899300 -0.331400\n\
    H -0.519200 -0.899300 -0.331400";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn job(prop: &str, radii: &str, continuum: Option<Value>) -> Value {
    let mut method = json!({"method": "HF", "basis": "STO-3G", "solvent": "smd",
        "smd_solvent": "water", "smd_radii": radii, "cavity": {"frequency": 2}});
    if let Some(c) = continuum {
        method["continuum"] = c;
    }
    json!({"mol": {"geom": CH3BR}, "method": method, "task": {"prop": prop}})
}

fn run(job: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    result
}

fn molecule(job: &JobSpec) -> Molecule {
    let resolved = workflow::resolve(job).expect("resolved");
    qemicore_mol::io::parse(
        &resolved.spec.mol.geom,
        qemicore_mol::io::Format::classify(&resolved.spec.mol.geom).expect("format"),
        0,
        1,
    )
    .expect("molecule")
}

fn settings(slices: usize) -> smd::Settings {
    let mut settings = smd::Settings::new(smd::Solvent::named("water").expect("water"));
    settings.frequency = 2;
    settings.areas.slices = slices;
    settings
}

/// `E_SCF + G_CDS` of SMD18 at `mol` on the gradient's slices.
fn energy(mol: &Molecule, scf: qemicore_scf::ScfSettings) -> f64 {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    let model = smd::run_with_table(
        &ctx,
        mol,
        &basis,
        &engine,
        settings(workflow::environment::SMD_GRADIENT_SLICES),
        smd::RadiusTable::Smd18,
    )
    .expect("smd18");
    let reference = rhf::run_with(&ctx, mol, &basis, &engine, scf, Some(&model)).expect("scf");
    reference.energy_total + model.cds().energy
}

/// **An SMD18 gradient job is the direct library call and the derivative of
/// its own surface**: bitwise `gradient::run` on `smd::run_with_table`, and
/// three components (bromine's, carbon's and a hydrogen's) against central
/// differences of `E_SCF + G_CDS`; it differs from the SMD (2009) gradient,
/// whose bromine sphere is larger.
#[test]
fn an_smd18_gradient_is_the_direct_call_and_matches_finite_differences() {
    let job = spec(&job("gradient", "smd18", None));
    let started = std::time::Instant::now();
    let result = run(&job);
    println!(
        "HF/SMD18 CH3Br gradient job: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let resolved = workflow::resolve(&job).expect("resolved");
    let mol = molecule(&job);
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let model = smd::run_with_table(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings(workflow::environment::SMD_GRADIENT_SLICES),
        smd::RadiusTable::Smd18,
    )
    .expect("smd18");
    let reference =
        rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, Some(&model)).expect("scf");
    let direct = gradient::run(
        &ctx,
        &mol,
        &basis,
        Environment::Smd(&model),
        Reference::Restricted(&reference),
    )
    .expect("gradient");
    let analytic = &result.gradient.as_ref().expect("gradient").components;
    assert_eq!(analytic.len(), direct.total.len());
    for (row, want) in analytic.iter().zip(&direct.total) {
        for axis in 0..3 {
            assert_eq!(
                row[axis].to_bits(),
                want[axis].to_bits(),
                "{row:?} {want:?}"
            );
        }
    }
    let step = 1e-3;
    for (atom, axis) in [(1_usize, 2_usize), (0, 2), (2, 0)] {
        let displaced = |sign: f64| {
            let mut m = mol.clone();
            match axis {
                0 => m.atoms[atom].position.x += sign * step,
                1 => m.atoms[atom].position.y += sign * step,
                _ => m.atoms[atom].position.z += sign * step,
            }
            energy(&m, resolved.scf)
        };
        let central = (displaced(1.0) - displaced(-1.0)) / (2.0 * step);
        let got = analytic[atom][axis];
        println!("SMD18 dE/dR[{atom}][{axis}]: analytic {got:.8e}, central {central:.8e}");
        assert!(
            (central - got).abs() < 2e-5,
            "{atom} {axis}: {central} {got}"
        );
    }
    let smd2009 = run(&spec(&self::job("gradient", "smd", None)));
    let bromine = smd2009.gradient.as_ref().expect("gradient").components[1][2];
    println!("dE/dz(Br): SMD18 {:.6e}, SMD {bromine:.6e}", analytic[1][2]);
    assert!((bromine - analytic[1][2]).abs() > 1e-5);
}

/// **An SMD18 certificate is `sensitivity::run` with `Model::SmdTable`**:
/// bromine's Coulomb radius is a parameter of the `smd18` table, every other
/// element's of `smd`, shared with SMD (2009) species by id.
#[test]
fn an_smd18_certificate_is_the_direct_call_with_the_table() {
    let job = spec(&job("energy", "smd18", Some(json!({"certificate": {}}))));
    let result = run(&job);
    let resolved = workflow::resolve(&job).expect("resolved");
    let mol = molecule(&job);
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let smd_settings = settings(qemicore_solv::sasa::DEFAULT_SLICES);
    let model = smd::run_with_table(
        &ctx,
        &mol,
        &basis,
        &engine,
        smd_settings,
        smd::RadiusTable::Smd18,
    )
    .expect("smd18");
    let reference = after_gas(&ctx, &mol, &basis, resolved.scf, None, &model);
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
    let direct = sensitivity::run(
        &ctx,
        &mol,
        &basis,
        &Density::Restricted(&reference.density),
        &sensitivity::Request {
            model: sensitivity::Model::SmdTable {
                settings: smd_settings,
                elements: ElementPolicy::Refuse,
                table: smd::RadiusTable::Smd18,
            },
            uncertainty: sensitivity::UncertaintyModel::default(),
            species: workflow::environment::CERTIFICATE_SPECIES.into(),
        },
    )
    .expect("certificate");
    let info = result
        .solvation
        .as_ref()
        .and_then(|s| s.certificate.as_ref())
        .expect("certificate block");
    assert_eq!(info.sigma.to_bits(), direct.sigma.to_bits());
    assert_eq!(info.parameters.len(), direct.parameters.len());
    for (got, want) in info.parameters.iter().zip(&direct.parameters) {
        assert_eq!(got.id, want.id);
        assert_eq!(got.effect.to_bits(), want.effect.to_bits());
    }
    assert!(
        info.parameters
            .iter()
            .any(|p| p.id.contains("/smd18/coulomb-radius/Br")),
        "{:?}",
        info.parameters.iter().map(|p| &p.id).collect::<Vec<_>>()
    );
    assert!(
        info.parameters
            .iter()
            .any(|p| p.id.contains("/smd/coulomb-radius/C"))
    );
    println!(
        "CH3Br SMD18 certificate: sigma {:.3} kcal/mol",
        info.sigma * 627.509_474
    );
}
