//! NMR, hyperfine, `g`-shift and spin–orbit coupling jobs through
//! `qemicore_workflow::execute`, `plan` and the canonical document.
//!
//! The properties are validated where they live, in `qemicore-props`. What
//! is held here is the wiring: that a `JobSpec` naming one reaches the
//! property with the reference, the gauge and the states the job describes;
//! that the numbers are those of the PySCF fixtures the library is held to
//! (read from the library's own committed files, not regenerated); that the
//! energy is the energy job's and the run id is not; and that every request
//! the property cannot answer is refused by name, the same from the run, the
//! plan and the identity-bearing document.
//!
//! The job's basis is the vendored STO-3G, whose contraction coefficients
//! carry more digits than PySCF's (`0.1543289673` against `0.15432897`), so
//! the fixtures are met to a tolerance that covers that difference and not
//! to the library tests' own.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "energies are compared to the bit; one scenario per function"
)]

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code, unreachable_pub)]
#[path = "../../qemicore-props/tests/fixtures/spectro_pyscf.rs"]
mod spectro;

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code, unreachable_pub)]
#[path = "../../qemicore-props/tests/fixtures/soc_states_pyscf.rs"]
mod soc_fixture;

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code, unreachable_pub)]
#[path = "../../qemicore-props/tests/fixtures/gtensor_pyscf.rs"]
mod gtensor_fixture;

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code, unreachable_pub)]
#[path = "../../qemicore-props/tests/fixtures/soc_x2c_states_pyscf.rs"]
mod x2c_states;

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code, unreachable_pub)]
#[path = "../../qemicore-props/tests/fixtures/giaoks_pyscf.rs"]
mod giaoks;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::schema::spectroscopy::SocResult;
use qemicore_workflow::{execute, plan, settings};
use serde_json::{Value, json};

const ANGSTROM_PER_BOHR: f64 = 0.529_177_210_903;
/// `α²` as PySCF's fixtures divide it out (CODATA 2014); the two editions
/// differ by parts in 10¹⁰.
fn alpha2() -> f64 {
    spectro::PYSCF_ALPHA * spectro::PYSCF_ALPHA
}

fn geometry(atoms: &[(&str, [f64; 3])]) -> String {
    atoms
        .iter()
        .map(|(symbol, p)| {
            format!(
                "{symbol} {:.17} {:.17} {:.17}",
                p[0] * ANGSTROM_PER_BOHR,
                p[1] * ANGSTROM_PER_BOHR,
                p[2] * ANGSTROM_PER_BOHR
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn job(atoms: &[(&str, [f64; 3])], mult: u32, method: &str, task: &Value) -> Value {
    json!({
        "mol": {"geom": geometry(atoms), "mult": mult},
        "method": {"method": method, "basis": "STO-3G"},
        "engine": {"convergence": 1e-11, "max_iterations": 200},
        "task": task
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn run(document: &Value) -> CalcResult {
    let result = execute(&Ctx::new(), &spec(document)).expect("a result");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    for warning in &result.warnings {
        eprintln!("{}: {}", warning.code, warning.message);
    }
    result
}

/// The same document as an energy job.
fn energy_of(document: &Value) -> CalcResult {
    let mut energy = document.clone();
    energy["task"] = json!({"prop": "energy"});
    run(&energy)
}

/// One refusal from the run, the plan and the canonical document.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn worst(ours: &[f64], theirs: &[f64]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn a_giao_shielding_job_is_the_energy_job_plus_the_library_shieldings() {
    let case = &spectro::WATER_STO3G;
    let document = job(case.atoms, 1, "RHF", &json!({"prop": "nmr"}));
    let result = run(&document);
    let energy = energy_of(&document);
    // The energy job's energy and budget, under the spectroscopy job's id.
    assert_eq!(result.energy.total.to_bits(), energy.energy.total.to_bits());
    assert_eq!(result.unc, energy.unc);
    assert_ne!(result.run.id, energy.run.id);
    assert!((result.energy.total - case.energy).abs() < 1e-6);
    let planned = plan(&spec(&document), u64::MAX).expect("plan");
    assert_eq!(planned.run_id, result.run.id);
    assert!(planned.plan.rationale.contains("NMR shieldings"));
    assert_eq!(planned.plan.rationale, result.plan.rationale);
    // Every resolved control is written back, and spelling it out is one id.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let nmr = canonical.task.nmr.as_ref().expect("written back");
    assert_eq!(nmr.gauge.as_deref(), Some("giao"));
    assert_eq!(nmr.origin, None);
    assert_eq!(nmr.coupled, Some(true));
    assert_eq!(nmr.atoms, Some(vec![0, 1, 2]));
    let mut verbose = document.clone();
    verbose["task"]["nmr"] = json!({"gauge": "london", "coupled": true, "atoms": [0, 1, 2]});
    assert_eq!(
        settings::canonical_spec(&spec(&verbose))
            .expect("canonical")
            .content_hash()
            .expect("hash")
            .short(),
        result.run.id
    );
    // PySCF's GIAO shieldings, σ/α² in atomic units.
    let block = result.spectroscopy.as_ref().expect("a spectroscopy block");
    assert_eq!(block.reference, "RHF");
    let shieldings = block.nmr.as_ref().expect("shieldings");
    assert_eq!(shieldings.gauge, "giao");
    assert_eq!(shieldings.unit, "ppm");
    let ours: Vec<f64> = shieldings
        .nuclei
        .iter()
        .flat_map(|n| n.tensor_ppm.iter().flatten().map(|v| v / (alpha2() * 1e6)))
        .collect::<Vec<_>>();
    let deviation = worst(&ours, case.london);
    eprintln!("GIAO shieldings: largest deviation from PySCF {deviation:.1e} a.u.");
    assert!(deviation < 1e-3, "{deviation}");
    assert_eq!(shieldings.nuclei[0].element, "O");
    let oxygen = &shieldings.nuclei[0].principal_ppm;
    assert!(
        oxygen.isotropic > 200.0 && oxygen.isotropic < 500.0,
        "{oxygen:?}"
    );
    // The property's own budget, in its own unit, with its omissions.
    assert_eq!(shieldings.errors.unit, "ppm");
    assert!(!shieldings.errors.budget.omitted.is_empty());
    // Absent, key and all, from the energy job.
    let text = serde_json::to_string(&energy).expect("json");
    assert!(!text.contains("spectroscopy"));
    // And rendered in the report.
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("NMR shieldings"), "{report}");
}

#[test]
fn common_origin_and_uncoupled_shieldings_follow_the_request() {
    let case = &spectro::WATER_STO3G;
    let origin = spectro::ORIGIN.map(|v| v * ANGSTROM_PER_BOHR);
    let document = job(
        case.atoms,
        1,
        "RHF",
        &json!({"prop": "nmr", "nmr": {"gauge": "common", "origin": origin}}),
    );
    let shieldings = run(&document).spectroscopy.unwrap().nmr.unwrap();
    assert_eq!(shieldings.gauge, "common");
    let ours: Vec<f64> = shieldings
        .nuclei
        .iter()
        .flat_map(|n| n.tensor_ppm.iter().flatten().map(|v| v / (alpha2() * 1e6)))
        .collect::<Vec<_>>();
    assert!(worst(&ours, case.common) < 1e-3);
    let document = job(
        case.atoms,
        1,
        "RHF",
        &json!({"prop": "nmr", "nmr": {"coupled": false, "atoms": [1]}}),
    );
    let shieldings = run(&document).spectroscopy.unwrap().nmr.unwrap();
    assert!(!shieldings.coupled);
    assert_eq!(shieldings.nuclei.len(), 1);
    let ours: Vec<f64> = shieldings.nuclei[0]
        .tensor_ppm
        .iter()
        .flatten()
        .map(|v| v / (alpha2() * 1e6))
        .collect();
    assert!(worst(&ours, &case.london_uncoupled[9..18]) < 1e-3);
}

#[test]
fn kohn_sham_shieldings_take_either_gauge() {
    let case = &spectro::WATER_STO3G;
    let mut document = job(
        case.atoms,
        1,
        "RHF",
        &json!({"prop": "nmr", "nmr": {"gauge": "common", "origin": [0.0, 0.0, 0.0]}}),
    );
    document["method"]["functional"] = json!("PBE0");
    let result = run(&document);
    let block = result.spectroscopy.unwrap();
    assert_eq!(block.reference, "RKS");
    assert_eq!(block.nmr.unwrap().nuclei.len(), 3);
}

/// **GIAO Kohn-Sham shieldings through the job layer**: water/STO-3G with
/// PBE on the coarse grid the fixture was written on
/// (`giaoks_pyscf.rs`, PySCF on qemicore's own grid), held to the same
/// tolerance as the Hartree-Fock shieldings above, which covers the job
/// basis's longer STO-3G coefficients.
#[test]
fn giao_kohn_sham_shieldings_of_water_match_pyscf() {
    let case = &spectro::WATER_STO3G;
    let reference = giaoks::CASES
        .iter()
        .find(|c| c.molecule == "WATER_STO3G" && c.xc == "PBE")
        .expect("the PBE water case");
    let mut document = job(case.atoms, 1, "RHF", &json!({"prop": "nmr"}));
    document["method"]["functional"] = json!("PBE");
    document["engine"]["grid"] = json!({"preset": "coarse"});
    let result = run(&document);
    assert!(
        (result.energy.total - reference.energy).abs() < 1e-5,
        "{} vs {}",
        result.energy.total,
        reference.energy
    );
    let block = result.spectroscopy.expect("a spectroscopy block");
    assert_eq!(block.reference, "RKS");
    let shieldings = block.nmr.expect("shieldings");
    assert_eq!(shieldings.gauge, "giao");
    let ours: Vec<f64> = shieldings
        .nuclei
        .iter()
        .flat_map(|n| n.tensor_ppm.iter().flatten().map(|v| v / (alpha2() * 1e6)))
        .collect::<Vec<_>>();
    let deviation = worst(&ours, reference.london);
    eprintln!("GIAO PBE shieldings: largest deviation from PySCF {deviation:.1e} a.u.");
    assert!(deviation < 1e-3, "{deviation}");
}

#[test]
fn hyperfine_and_g_shift_jobs_of_the_methyl_radical_match_pyscf() {
    let case = &spectro::METHYL_STO3G;
    let document = job(case.atoms, 2, "UHF", &json!({"prop": "hyperfine"}));
    let result = run(&document);
    assert!((result.energy.total - case.energy).abs() < 1e-6);
    let block = result.spectroscopy.as_ref().unwrap();
    assert_eq!(block.reference, "UHF");
    let hfc = block.hyperfine.as_ref().unwrap();
    assert_eq!(hfc.unit, "MHz");
    assert_eq!(hfc.nuclei.len(), 4);
    assert_eq!(
        (hfc.nuclei[0].element.as_str(), hfc.nuclei[0].isotope),
        ("C", 13)
    );
    let ours: Vec<f64> = hfc
        .nuclei
        .iter()
        .flat_map(|n| n.tensor_mhz.iter().flatten().copied())
        .collect();
    let deviation = worst(&ours, case.hyperfine_mhz);
    eprintln!("hyperfine: largest deviation from PySCF {deviation:.2e} MHz");
    assert!(deviation < 0.5, "{deviation}");
    // The isotopes are written back.
    let canonical = settings::canonical_spec(&spec(&document)).unwrap();
    let nuclei = canonical.task.hyperfine.unwrap().nuclei.unwrap();
    assert_eq!(nuclei[0].isotope, Some(13));
    assert_eq!(nuclei[1].isotope, Some(1));
    // A named isotope is honoured.
    let named = job(
        case.atoms,
        2,
        "UHF",
        &json!({"prop": "hyperfine", "hyperfine": {"nuclei": [{"atom": 1, "isotope": 2}]}}),
    );
    let deuteron = run(&named).spectroscopy.unwrap().hyperfine.unwrap();
    assert_eq!(deuteron.nuclei.len(), 1);
    assert_eq!(deuteron.nuclei[0].isotope, 2);
    let ratio = deuteron.nuclei[0].isotropic_mhz / hfc.nuclei[1].isotropic_mhz;
    assert!(ratio > 0.1 && ratio < 0.2, "{ratio}");
    // The partial g-shift: Δg_RMC + Δg_GC(1e), PySCF's numbers.
    let shift = run(&job(case.atoms, 2, "UHF", &json!({"prop": "gshift"})))
        .spectroscopy
        .unwrap()
        .gshift
        .unwrap();
    assert!(shift.london);
    let ours: Vec<f64> = shift
        .partial_shift_ppt
        .iter()
        .flatten()
        .map(|v| v / (alpha2() * 1e3))
        .collect();
    assert!(worst(&ours, case.g_london_au) < 1e-3);
    assert!(
        shift
            .errors
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("SO/OZ") || o.contains("spin-orbit")),
        "{:?}",
        shift.errors.budget.omitted
    );
}

#[test]
fn an_rohf_reference_gives_hyperfine_tensors_too() {
    // NH2 at the fixture's geometry, in STO-3G and ROHF: no spin
    // polarisation of the core, so a smaller nitrogen contact term than UHF.
    let case = &spectro::AMIDOGEN_631G;
    let rohf = run(&job(case.atoms, 2, "ROHF", &json!({"prop": "hyperfine"})));
    let uhf = run(&job(case.atoms, 2, "UHF", &json!({"prop": "hyperfine"})));
    let (r, u) = (rohf.spectroscopy.unwrap(), uhf.spectroscopy.unwrap());
    assert_eq!(r.reference, "ROHF");
    let (rn, un) = (
        &r.hyperfine.unwrap().nuclei[0],
        &u.hyperfine.unwrap().nuclei[0],
    );
    assert_eq!(rn.element, "N");
    assert!(
        rn.isotropic_mhz.abs() < un.isotropic_mhz.abs(),
        "{rn:?} {un:?}"
    );
}

fn rss(soc: &SocResult, a: &str, b: &str) -> f64 {
    soc.pairs
        .iter()
        .find(|p| (p.bra == a && p.ket == b) || (p.bra == b && p.ket == a))
        .unwrap_or_else(|| panic!("no pair {a}-{b}"))
        .root_sum_square_cm
}

#[test]
fn spin_orbit_couplings_of_formaldehyde_match_pyscf_for_tda_and_casci() {
    let atoms = soc_fixture::ATOMS;
    let (_, tda_reference, cas_reference) = soc_fixture::OPERATORS
        .iter()
        .find(|(name, _, _)| *name == "somf")
        .unwrap();
    let document = job(atoms, 1, "RHF", &json!({"prop": "soc"}));
    let result = run(&document);
    assert!((result.energy.total - soc_fixture::SCF_ENERGY).abs() < 1e-6);
    let soc = result.spectroscopy.unwrap().soc.unwrap();
    assert_eq!(
        (soc.states.as_str(), soc.operator.as_str()),
        ("tda", "somf")
    );
    assert_eq!(soc.levels.len(), 7, "S0, three singlets, three triplets");
    for &(a, b, value) in tda_reference.rss {
        let ours = rss(&soc, a, b);
        assert!(
            (ours - value).abs() < 1e-3 * value.max(1.0),
            "TDA {a}-{b}: {ours} vs PySCF {value}"
        );
    }
    let phos = soc.phosphorescence.as_ref().unwrap();
    assert_eq!(phos.triplet, "T1");
    assert!(
        (phos.thermal_rate_per_s - tda_reference.thermal_rate).abs()
            < 1e-2 * tda_reference.thermal_rate
    );
    assert!(phos.radiative_lifetime_s.is_some());
    assert_eq!(soc.errors.unit, "cm^-1");
    // CASCI(4e, 4o) over the canonical window, its four lowest roots.
    let casci = job(
        atoms,
        1,
        "RHF",
        &json!({
            "prop": "soc",
            "soc": {"states": "casci", "roots": 4},
            "active_space": {"electrons": 4, "orbitals": 4}
        }),
    );
    let soc = run(&casci).spectroscopy.unwrap().soc.unwrap();
    assert_eq!(soc.active_space, Some([4, 4]));
    let labels: Vec<&str> = soc.levels.iter().map(|l| l.label.as_str()).collect();
    assert_eq!(labels, ["S0", "T1", "S1", "T2"]);
    for &(a, b, value) in cas_reference.rss {
        let ours = rss(&soc, a, b);
        assert!(
            (ours - value).abs() < 1e-3 * value.max(1.0),
            "CASCI {a}-{b}: {ours} vs PySCF {value}"
        );
    }
    let canonical = settings::canonical_spec(&spec(&casci)).unwrap();
    assert_eq!(
        canonical.task.active_space.unwrap().selection.as_deref(),
        Some("window")
    );
}

#[test]
fn spin_orbit_couplings_run_on_a_kohn_sham_reference() {
    // TDA on a PBE reference of water, with the bare one-electron operator.
    let mut kohn_sham = job(
        spectro::WATER_STO3G.atoms,
        1,
        "RHF",
        &json!({"prop": "soc", "soc": {"singlets": 1, "triplets": 1, "operator": "one_electron"}}),
    );
    kohn_sham["method"]["functional"] = json!("PBE");
    let block = run(&kohn_sham).spectroscopy.unwrap();
    assert_eq!(block.reference, "RKS");
    let soc = block.soc.unwrap();
    assert_eq!(soc.levels.len(), 3);
    assert!(soc.phosphorescence.is_some());
    assert!(
        soc.errors
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("two-electron (screening)"))
    );
}

/// HCl at 1.2746 Å along z, as `qemicore-props/tests/soc_x2c.rs` builds it.
const HYDROGEN_CHLORIDE: [(&str, [f64; 3]); 2] =
    [("Cl", [0.0, 0.0, 0.0]), ("H", [0.0, 0.0, 2.4086])];

/// The X2C picture-changed SOMF operator through the job, against the
/// Breit–Pauli SOMF one at the same RHF/TDA states: the library test's
/// numbers (`soc_x2c.rs`, HCl STO-3G S0–T1 209.1067 → 207.6472 cm⁻¹, a
/// 1.4594 cm⁻¹ shift and an operator change between 0.4 % and 1 %).
#[test]
fn the_x2c_operator_lowers_the_hcl_coupling_as_the_library_does() {
    let couple = |operator: &str| {
        let document = job(
            &HYDROGEN_CHLORIDE,
            1,
            "RHF",
            &json!({"prop": "soc", "soc": {"operator": operator}}),
        );
        let result = run(&document);
        (
            result.energy.total,
            result.spectroscopy.unwrap().soc.unwrap(),
        )
    };
    let (e_bp, bp) = couple("somf");
    let (e_x2c, x2c) = couple("x2c_somf");
    assert_eq!(e_bp, e_x2c, "the states are the same nonrelativistic ones");
    assert_eq!(x2c.operator, "x2c_somf");
    assert_eq!(bp.picture_change, None);
    let change = x2c
        .picture_change
        .expect("an X2C operator records its change");
    assert!(change > 4e-3 && change < 1e-2, "{change:e}");
    let (va, vb) = (rss(&bp, "S0", "T1"), rss(&x2c, "S0", "T1"));
    assert!((va - 209.1067).abs() < 1e-3 * va, "Breit-Pauli {va}");
    assert!((vb - 207.6472).abs() < 1e-3 * vb, "X2C {vb}");
    assert!(((va - vb) - 1.4594).abs() < 5e-3, "shift {}", va - vb);
    let omitted = x2c.errors.budget.omitted.join("; ");
    assert!(omitted.contains("spin-free X2C-1e decoupling"), "{omitted}");
    assert!(omitted.contains("nonrelativistic states"), "{omitted}");
    assert!(
        bp.errors
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("untransformed"))
    );
    // The canonical document writes the operator back.
    let canonical = settings::canonical_spec(&spec(&job(
        &HYDROGEN_CHLORIDE,
        1,
        "RHF",
        &json!({"prop": "soc", "soc": {"operator": "x2c_amfi"}}),
    )))
    .unwrap();
    assert_eq!(
        canonical.task.soc.unwrap().operator.as_deref(),
        Some("x2c_amfi")
    );
}

/// `√(Σ rss²)` over every pair between the two groups of level labels.
fn group_rss(soc: &SocResult, a: &str, b: &str) -> f64 {
    let (a, b): (Vec<&str>, Vec<&str>) = (a.split('+').collect(), b.split('+').collect());
    let mut sum = 0.0;
    let mut found = 0;
    for p in &soc.pairs {
        let (bra, ket) = (p.bra.as_str(), p.ket.as_str());
        if (a.contains(&bra) && b.contains(&ket)) || (a.contains(&ket) && b.contains(&bra)) {
            sum += p.root_sum_square_cm * p.root_sum_square_cm;
            found += 1;
        }
    }
    assert!(found > 0, "no pair between {a:?} and {b:?}");
    sum.sqrt()
}

/// One `X2C-RHF` SOC job against the PySCF chain of
/// `qemicore-props/tests/soc_x2c_states.rs`: the SCF energy, every group
/// coupling and every mixed level, to that test's tolerances.
fn x2c_job_matches(system: &x2c_states::System, task: &Value, reference: &x2c_states::Interaction) {
    let document = job(system.atoms, 1, "X2C-RHF", task);
    let result = run(&document);
    assert!(
        (result.energy.total - system.scf_energy).abs() < 1e-9,
        "{} vs PySCF {}",
        result.energy.total,
        system.scf_energy
    );
    let block = result.spectroscopy.unwrap();
    assert_eq!(block.reference, "X2C-RHF");
    let soc = block.soc.unwrap();
    for &(a, b, value) in reference.group_rss {
        let ours = group_rss(&soc, a, b);
        assert!(
            (ours - value).abs() <= 1e-7 * value + 1e-6,
            "{a}-{b}: {ours} vs PySCF {value}"
        );
    }
    let mixed: Vec<f64> = soc.mixed.iter().map(|m| m.energy_hartree).collect();
    assert!(worst(&mixed, reference.mixed) < 2e-9, "{mixed:?}");
}

fn x2c_reference<'a>(
    table: &'a [(&'static str, x2c_states::Interaction)],
    operator: &str,
) -> &'a x2c_states::Interaction {
    &table.iter().find(|(name, _)| *name == operator).unwrap().1
}

/// SOC between spin-free X2C states through the job: water TDA (the default
/// `x2c_somf` operator) and CASCI(4e, 4o), HCl TDA with its degenerate Π
/// states, each against PySCF 2.13 (`soc_x2c_states_pyscf.rs`).
#[test]
fn spin_orbit_couplings_between_spin_free_x2c_states_match_pyscf() {
    let water = &x2c_states::WATER;
    x2c_job_matches(
        water,
        &json!({"prop": "soc"}),
        x2c_reference(water.tda, "x2c_somf"),
    );
    x2c_job_matches(
        water,
        &json!({
            "prop": "soc",
            "soc": {"states": "casci", "roots": 4, "operator": "x2c_amfi"},
            "active_space": {"electrons": 4, "orbitals": 4}
        }),
        x2c_reference(water.cas, "x2c_amfi"),
    );
    let hcl = &x2c_states::HCL;
    x2c_job_matches(
        hcl,
        &json!({"prop": "soc", "soc": {"operator": "x2c_one_electron"}}),
        x2c_reference(hcl.tda, "x2c_one_electron"),
    );
}

/// What the X2C states change in the identity, the rationale and the budget.
#[test]
fn spin_free_x2c_states_name_what_stays_untransformed() {
    let water = x2c_states::WATER.atoms;
    let document = job(
        water,
        1,
        "X2C-RHF",
        &json!({"prop": "soc", "soc": {"singlets": 1, "triplets": 1}}),
    );
    let canonical = settings::canonical_spec(&spec(&document)).unwrap();
    assert_eq!(canonical.method.method, "X2C-RHF");
    let block = canonical.task.soc.unwrap();
    assert_eq!(block.operator.as_deref(), Some("x2c_somf"), "the default");
    let planned = plan(&spec(&document), u64::MAX).unwrap();
    assert!(
        planned
            .plan
            .rationale
            .contains("over the spin-free X2C core"),
        "{}",
        planned.plan.rationale
    );
    let soc = run(&document).spectroscopy.unwrap().soc.unwrap();
    let omitted = soc.errors.budget.omitted.join("; ");
    assert!(omitted.contains("position operator"), "{omitted}");
    assert!(!omitted.contains("nonrelativistic states"), "{omitted}");
    assert!(!omitted.contains("picture consistency"), "{omitted}");
    // A Breit-Pauli operator between X2C states runs, named as a mixed
    // picture.
    let mut breit_pauli = document.clone();
    breit_pauli["task"]["soc"]["operator"] = json!("somf");
    let soc = run(&breit_pauli).spectroscopy.unwrap().soc.unwrap();
    assert_eq!(soc.picture_change, None);
    assert!(
        soc.errors
            .budget
            .omitted
            .iter()
            .any(|o| o.contains("picture consistency"))
    );
}

#[test]
fn what_these_properties_cannot_answer_is_refused_by_name() {
    let water = spectro::WATER_STO3G.atoms;
    let methyl = spectro::METHYL_STO3G.atoms;
    let cases: Vec<(&str, Value)> = vec![
        (
            "closed-shell molecule",
            job(water, 1, "RHF", &json!({"prop": "hyperfine"})),
        ),
        (
            "of an ROHF reference",
            job(
                methyl,
                2,
                "ROHF",
                &json!({"prop": "gshift", "gshift": {"spin_orbit": "mean_field"}}),
            ),
        ),
        (
            "London orbitals (GIAO) and a Kohn-Sham",
            json!({
                "mol": {"geom": geometry(methyl), "mult": 2},
                "method": {"method": "UHF", "functional": "PBE", "basis": "STO-3G"},
                "task": {"prop": "gshift", "gshift": {"spin_orbit": "mean_field"}}
            }),
        ),
        (
            "quadratic-response",
            job(
                water,
                1,
                "RHF",
                &json!({"prop": "soc", "soc": {"states": "tddft"}}),
            ),
        ),
        (
            "open-shell TDA/TDDFT reference",
            job(methyl, 2, "UHF", &json!({"prop": "soc"})),
        ),
        (
            "on a spin-free X2C reference other than the closed-shell X2C-RHF",
            job(water, 1, "X2C-UHF", &json!({"prop": "soc"})),
        ),
        (
            "between spin-free X2C states with a Gaussian nuclear model",
            {
                let mut finite = job(water, 1, "X2C-RHF", &json!({"prop": "soc"}));
                finite["method"]["nuclei"] =
                    json!({"model": "gaussian", "rms_radii_bohr": [5e-5, 2e-5, 2e-5]});
                finite
            },
        ),
        (
            "with an X2C Hamiltonian or a nuclear model",
            job(water, 1, "X2C-RHF", &json!({"prop": "nmr"})),
        ),
        (
            "open shell or an unrestricted reference",
            job(methyl, 2, "UHF", &json!({"prop": "nmr"})),
        ),
        (
            "with method.method = \"MP2\"",
            job(water, 1, "MP2", &json!({"prop": "nmr"})),
        ),
    ];
    for (needle, document) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{needle}: {error}");
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }
    let mut fitted = job(water, 1, "RHF", &json!({"prop": "nmr"}));
    fitted["engine"]["fock"] = json!("df");
    assert!(refused(&fitted).to_string().contains("density fitting"));
    for (field, document) in [
        (
            "task.nmr",
            job(water, 1, "RHF", &json!({"prop": "energy", "nmr": {}})),
        ),
        (
            "task.soc.operator",
            job(
                water,
                1,
                "RHF",
                &json!({"prop": "soc", "soc": {"operator": "x2c"}}),
            ),
        ),
        (
            "task.soc.roots",
            job(
                water,
                1,
                "RHF",
                &json!({"prop": "soc", "soc": {"roots": 2}}),
            ),
        ),
        (
            "task.active_space",
            job(
                water,
                1,
                "RHF",
                &json!({"prop": "soc", "soc": {"states": "casci"}}),
            ),
        ),
        (
            "task.nmr.atoms",
            job(
                water,
                1,
                "RHF",
                &json!({"prop": "nmr", "nmr": {"atoms": [7]}}),
            ),
        ),
        (
            "task.nmr.gauge",
            job(
                water,
                1,
                "RHF",
                &json!({"prop": "nmr", "nmr": {"gauge": "ipsocentric"}}),
            ),
        ),
        (
            "task.nmr.origin",
            job(
                water,
                1,
                "RHF",
                &json!({"prop": "nmr", "nmr": {"gauge": "common"}}),
            ),
        ),
        (
            "task.gshift.origin",
            job(
                methyl,
                2,
                "UHF",
                &json!({"prop": "gshift", "gshift": {"origin": [0.0, 0.0, 0.0]}}),
            ),
        ),
    ] {
        let error = refused(&document);
        assert!(
            matches!(&error, QError::InvalidInput { field: f, .. } if f == field),
            "{field}: {error}"
        );
    }
}

/// The full g-tensor through the job layer: CH3/STO-3G UHF with the SOMF
/// operator, London orbitals and coupled response, held to PySCF's
/// Delta g_SO/OZ and total shift (`gtensor_pyscf.rs`), and the
/// uncoupled one-electron tensor at the charge centre likewise.
#[test]
fn the_full_g_tensor_of_methyl_matches_pyscf() {
    let case = gtensor_fixture::METHYL_STO3G;
    let au = |t: &[[f64; 3]; 3]| -> Vec<f64> {
        t.iter()
            .flatten()
            .map(|v| v / (gtensor_fixture::PYSCF_ALPHA * gtensor_fixture::PYSCF_ALPHA * 1e3))
            .collect()
    };
    let document = job(
        case.atoms,
        2,
        "UHF",
        &json!({"prop": "gshift", "gshift": {"spin_orbit": "mean_field"}}),
    );
    let canonical = settings::canonical_spec(&spec(&document)).unwrap();
    let written = canonical.task.gshift.unwrap();
    assert_eq!(written.spin_orbit.as_deref(), Some("mean_field"));
    assert_eq!(written.coupled, Some(true));
    let result = run(&document);
    let shift = result.spectroscopy.unwrap().gshift.unwrap();
    assert!(shift.london);
    let tensor = shift.tensor.as_ref().expect("the full tensor");
    assert_eq!(tensor.spin_orbit, "mean_field");
    assert!(tensor.coupled);
    let total: Vec<f64> = case
        .london_somf
        .iter()
        .zip(case.london_dia_bare)
        .map(|(a, b)| a + b)
        .collect();
    assert!(worst(&au(&tensor.spin_orbit_ppt), case.london_somf) < 1e-3);
    assert!(worst(&au(&tensor.shift_ppt), &total) < 1e-3);
    assert!(
        shift.errors.budget.omitted.iter().any(|o| o.contains("GC")),
        "{:?}",
        shift.errors.budget.omitted
    );
    // A common gauge with no origin is the electronic charge centre.
    let centre = job(
        case.atoms,
        2,
        "UHF",
        &json!({"prop": "gshift", "gshift": {
            "gauge": "common", "spin_orbit": "one_electron", "coupled": false}}),
    );
    let shift = run(&centre).spectroscopy.unwrap().gshift.unwrap();
    assert!(!shift.london);
    let origin = shift.origin_bohr.expect("the origin used");
    assert!(worst(&origin, case.centre) < 1e-6, "{origin:?}");
    let tensor = shift.tensor.expect("the full tensor");
    assert!(!tensor.coupled);
    assert!(
        worst(
            &au(&tensor.spin_orbit_ppt),
            case.common_one_electron_uncoupled
        ) < 1e-3
    );
    assert!(
        tensor
            .spin_orbit_two_electron_ppt
            .iter()
            .flatten()
            .all(|v| *v == 0.0)
    );
}
