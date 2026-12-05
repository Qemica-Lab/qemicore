//! SMD's opt-in element fallback (`method.continuum.elements = "fallback"`)
//! under a derivative: the analytic gradient on fallback radii is checked
//! against central differences of `E_SCF + G_CDS` with the fallback radii
//! rebuilt at every displaced geometry (boron, outside SMD's table, in
//! BH3 at HF/STO-3G), and a gradient job with the fallback is the direct
//! `gradient::run` on `smd::run_with_radii` to the bit.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]
#![allow(
    clippy::needless_range_loop,
    reason = "atom and axis index the displaced geometry and the gradient alike"
)]

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::gradient::{self, Environment, Reference};
use qemicore_solv::radii::{self, ElementPolicy};
use qemicore_solv::sasa;
use qemicore_solv::smd::{self, Solvent};
use serde_json::json;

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

type Atoms = Vec<(&'static str, [f64; 3])>;

/// BH3 off its symmetric form (Bohr), so that no component vanishes by
/// symmetry.
fn borane() -> Atoms {
    vec![
        ("B", [0.01, -0.02, 0.03]),
        ("H", [2.25, 0.05, -0.04]),
        ("H", [-1.10, 1.98, 0.06]),
        ("H", [-1.15, -1.93, -0.05]),
    ]
}

fn molecule(atoms: &Atoms) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule")
}

fn water() -> Solvent {
    Solvent::named("water").expect("water")
}

/// SMD on the fallback radii of `mol`.
fn fallback_model(mol: &Molecule, basis: &BasisSet, settings: smd::Settings) -> smd::Smd {
    let radii = radii::smd_radii(mol, &settings.solvent, ElementPolicy::Fallback).expect("radii");
    assert!(
        radii
            .iter()
            .any(|r| r.source == radii::RadiusSource::Fallback)
    );
    let coulomb: Vec<f64> = radii.iter().map(|r| r.coulomb).collect();
    let cds: Vec<f64> = radii.iter().map(|r| r.cds).collect();
    smd::run_with_radii(
        &Ctx::new(),
        mol,
        basis,
        &MdEngine::new(),
        settings,
        &coulomb,
        &cds,
    )
    .expect("smd")
}

/// **The analytic gradient on fallback radii is the derivative of the SMD
/// free-energy surface**: every component of BH3's gradient against central
/// differences of `E_SCF + G_CDS` (step 1e-3 Bohr, the area quadrature fine
/// enough that its own error is not what is measured), to 1e-6 Hartree/Bohr
/// as the covered elements' are in `qemicore-solv`'s own tests.
#[test]
fn the_fallback_gradient_matches_finite_differences() {
    let mut settings = smd::Settings::new(water());
    settings.frequency = 2;
    settings.areas = sasa::Settings { slices: 100_000 };
    let tight = ScfSettings {
        convergence: 1e-10,
        ..ScfSettings::default()
    };
    let solve = |atoms: &Atoms| {
        let (ctx, engine) = (Ctx::new(), MdEngine::new());
        let mol = molecule(atoms);
        let basis = BasisSet::build("sto-3g", &mol).expect("basis");
        let model = fallback_model(&mol, &basis, settings);
        let result = rhf::run_with(&ctx, &mol, &basis, &engine, tight, Some(&model)).expect("scf");
        let found = gradient::run(
            &ctx,
            &mol,
            &basis,
            Environment::Smd(&model),
            Reference::Restricted(&result),
        )
        .expect("gradient");
        (result.energy_total + model.cds().energy, found)
    };
    let started = std::time::Instant::now();
    let atoms = borane();
    let (_, analytic) = solve(&atoms);
    let h = 1e-3;
    let mut largest: f64 = 0.0;
    let mut visible: f64 = 0.0;
    for atom in 0..atoms.len() {
        for axis in 0..3 {
            let at = |sign: f64| {
                let mut moved = atoms.clone();
                moved[atom].1[axis] += sign * h;
                solve(&moved).0
            };
            let numerical = (at(1.0) - at(-1.0)) / (2.0 * h);
            let got = analytic.total[atom][axis];
            visible = visible.max(got.abs());
            largest = largest.max((numerical - got).abs());
            assert!(
                (numerical - got).abs() < 1e-6,
                "atom {atom} axis {axis}: analytic {got:.10} against {numerical:.10}"
            );
        }
    }
    println!(
        "SMD fallback BH3 HF/STO-3G: largest |analytic - numerical| {largest:.2e} Hartree/Bohr \
         (largest component {visible:.2e}); {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

/// **A gradient job with the fallback is the direct library call**:
/// `gradient::run` on `smd::run_with_radii` with the fallback radii and the
/// gradient slices, its energy the solvated SCF energy, to the bit.
#[test]
fn a_fallback_gradient_job_is_the_direct_library_call() {
    let geom = "B 0.0053 -0.0106 0.0159\nH 1.1906 0.0265 -0.0212\n\
                H -0.5821 1.0478 0.0318\nH -0.6085 -1.0213 -0.0265";
    let document = json!({
        "mol": {"geom": geom, "charge": 0, "mult": 1},
        "method": {"method": "RHF", "basis": "STO-3G", "solvent": "smd",
            "smd_solvent": "water", "cavity": {"frequency": 2},
            "continuum": {"elements": "fallback"}},
        "task": {"prop": "gradient"}
    });
    let job = JobSpec::from_json(&document.to_string()).expect("job");
    let ctx = Ctx::new();
    let started = std::time::Instant::now();
    let result: CalcResult = workflow::execute(&ctx, &job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    println!(
        "fallback SMD gradient job: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let resolved = workflow::resolve(&job).expect("resolved");
    let mol = qemicore_mol::io::parse(
        &resolved.spec.mol.geom,
        qemicore_mol::io::Format::classify(&resolved.spec.mol.geom).expect("format"),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let mut settings = smd::Settings::new(water());
    settings.frequency = 2;
    settings.areas.slices = workflow::environment::SMD_GRADIENT_SLICES;
    let model = fallback_model(&mol, &basis, settings);
    // The reported energy is the field's that follows the gas phase; the
    // gradient is taken on a field the gradient converges for itself, from
    // the configured guess (as an optimization's is at every geometry), the
    // same state to the convergence threshold.
    let reported = after_gas(&Ctx::new(), &mol, &basis, resolved.scf, None, &model);
    let reference = rhf::run_with(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        resolved.scf,
        Some(&model),
    )
    .expect("scf");
    let direct = gradient::run(
        &Ctx::new(),
        &mol,
        &basis,
        Environment::Smd(&model),
        Reference::Restricted(&reference),
    )
    .expect("gradient");
    assert_eq!(
        result.energy.total.to_bits(),
        reported.energy_total.to_bits()
    );
    assert!((reported.energy_total - reference.energy_total).abs() < 1e-9);
    let rows = &result.gradient.as_ref().expect("gradient").components;
    assert_eq!(rows.len(), direct.total.len());
    for (row, want) in rows.iter().zip(&direct.total) {
        for axis in 0..3 {
            assert_eq!(
                row[axis].to_bits(),
                want[axis].to_bits(),
                "{row:?} {want:?}"
            );
        }
    }
}
