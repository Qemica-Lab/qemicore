//! Multireference energies on the ECP valence reference — `ECP-CASCI`,
//! `ECP-CASSCF`, `ECP-NEVPT2` and `ECP-CASPT2` on the def2-SVP and
//! LANL2DZ(+6-31G) pairs — through the public job surface, against PySCF.
//!
//! Every job is an ordinary [`JobSpec`] run by [`workflow::execute`], in a
//! `task.active_space` of at most four electrons in four orbitals. A closed
//! shell starts from ECP-RHF, an open shell from ECP-ROHF (Roothaan). The
//! CASSCF jobs are converged tightly (`method.multireference`: gradient 1e-9,
//! energy 1e-12) so that the NEVPT2 energy, which is first order in the
//! orbitals, is compared at the stationary point and not near it.
//!
//! References: `tests/fixtures/ecp-mr/pyscf-reference.json`, generated once
//! with PySCF 2.13.0 fed this repository's own basis and ECP numbers (the
//! fixture's README has the script, versions and date): CASCI, CASSCF
//! polished to an orbital gradient below 1e-10, and SC-NEVPT2 (PySCF's
//! `mrpt.NEVPT`), the frozen-core NEVPT2 in the frozen-core-folded
//! Hamiltonian. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::{FrozenCoreSpec, JobSpec};
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Total-energy agreement of CASCI, CASSCF and NEVPT2, Hartree.
const TOL: f64 = 1e-8;
/// Reference (ECP-HF) agreement on def2, Hartree.
const SCF_TOL: f64 = 5e-9;
/// Reference agreement on the LANL2DZ pairs, whose refined projector
/// integrals put the ECP-HF energy within about 1e-8 of PySCF's; their
/// multireference energies are compared above the reference.
const PAIRED_SCF_TOL: f64 = 2e-8;

/// The CASSCF controls every orbital-optimising job here runs with.
fn tight() -> Value {
    json!({"gradient_tolerance": 1e-9, "energy_tolerance": 1e-12})
}

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/ecp-mr/pyscf-reference.json")).expect("fixture")
}

fn system<'a>(fixture: &'a Value, label: &str) -> &'a Value {
    fixture["systems"]
        .as_array()
        .expect("systems")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture system {label}"))
}

/// The fixture case of `method` in `(electrons, orbitals)` with `frozen`
/// orbitals and `selection`.
fn case<'a>(
    system: &'a Value,
    method: &str,
    space: (u64, u64),
    frozen: u64,
    selection: &str,
) -> &'a Value {
    system["multireference"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| {
            c["method"] == method
                && c["electrons"] == space.0
                && c["orbitals"] == space.1
                && c["frozen_core"] == frozen
                && c["selection"] == selection
        })
        .unwrap_or_else(|| panic!("no {method} {space:?} frozen {frozen} {selection} case"))
}

/// The fixture's geometry as an XYZ body, in its own Å.
fn geometry(system: &Value) -> String {
    system["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().expect("position");
            format!(
                "{} {:.17} {:.17} {:.17}",
                atom[0].as_str().expect("symbol"),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A multireference job on the fixture system; `extra` is merged into
/// `method`.
fn spec(system: &Value, method: &str, space: (u64, u64), selection: &str, extra: Value) -> JobSpec {
    let mut block = json!({"method": method, "basis": system["family"]});
    if let Value::Object(more) = extra {
        block.as_object_mut().unwrap().extend(more);
    }
    serde_json::from_value(json!({
        "mol": {
            "geom": geometry(system),
            "mult": system["multiplicity"],
            "charge": system["charge"],
        },
        "method": block,
        "task": {
            "prop": "energy",
            "active_space": {"electrons": space.0, "orbitals": space.1, "selection": selection},
        },
    }))
    .expect("job")
}

fn run(spec: &JobSpec, label: &str) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);
    assert!(result.diag.converged, "{label} did not converge");
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:44} got {got:.12}  want {want:.12}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn paired(system: &Value) -> bool {
    system["family"].as_str().unwrap().starts_with("LANL2DZ")
}

/// A total against PySCF's: as the total on def2, and as the energy above
/// each code's own reference on the LANL2DZ pairs.
fn agree_total(label: &str, system: &Value, result: &CalcResult, got: f64, want: f64) {
    if paired(system) {
        agree(
            &format!("{label} (above the reference)"),
            got - result.energy.scf,
            want - system["scf_energy"].as_f64().unwrap(),
            TOL,
        );
    } else {
        agree(label, got, want, TOL);
    }
}

/// The plan block, the reference and what every multireference result
/// carries.
fn check_common(system: &Value, result: &CalcResult, method: &str, frozen: u64) {
    let label = system["label"].as_str().unwrap();
    let ecp = result.ecp.as_ref().expect("ecp block");
    let (convention, engine) = if paired(system) {
        (
            "native-paired-ecp-multireference/1",
            "native-md/paired-ecp-multireference",
        )
    } else {
        (
            "native-general-ecp-multireference/1",
            "native-md/general-ecp-multireference",
        )
    };
    assert_eq!(ecp.plan.identity.convention, convention, "{label}");
    assert_eq!(result.run.engine, engine, "{label}");
    assert_eq!(
        u64::from(ecp.plan.removed_core_electrons),
        system["ecp_core_electrons"].as_u64().unwrap()
    );
    let plan = ecp.plan.correlation.as_ref().expect("correlation plan");
    assert_eq!(plan.method, method, "{label}");
    assert_eq!(
        plan.reference,
        if system["reference"] == "rohf" {
            "ECP-ROHF"
        } else {
            "ECP-RHF"
        }
    );
    assert_eq!(plan.frozen_core as u64, frozen, "{label}");
    agree(
        &format!("{label} reference"),
        result.energy.scf,
        system["scf_energy"].as_f64().unwrap(),
        if paired(system) {
            PAIRED_SCF_TOL
        } else {
            SCF_TOL
        },
    );
    agree(
        &format!("{label} ion repulsion"),
        result.energy.nuclear,
        system["nuclear_repulsion"].as_f64().unwrap(),
        1e-10,
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.starts_with("ECP multireference energies"))
    );
    let block = result
        .multireference
        .as_ref()
        .expect("multireference block");
    assert_eq!(block.method, method, "{label}");
    assert_eq!(block.space.frozen_core as u64, frozen, "{label}");
    assert!(block.reference_energy_deviation < 1e-8, "{label}");
    assert_eq!(
        result.energy.correlation.expect("correlation").to_bits(),
        (result.energy.total - result.energy.scf).to_bits()
    );
    assert!(result.correlation.is_none() && result.coupled_cluster.is_none());
}

fn check_casci(label: &str, space: (u64, u64), selection: &str) {
    let fixture = reference();
    let system = system(&fixture, label);
    let want = case(system, "casci", space, 0, selection);
    let result = run(
        &spec(system, "ECP-CASCI", space, selection, json!({})),
        label,
    );
    check_common(system, &result, "CASCI", 0);
    let block = result.multireference.as_ref().unwrap();
    assert_eq!(block.reported, "CASCI");
    assert!(block.casscf.is_none() && block.baseline.is_empty());
    assert_eq!(
        (block.space.electrons as u64, block.space.orbitals as u64),
        space
    );
    agree_total(
        &format!("{label} CASCI{space:?} {selection}"),
        system,
        &result,
        result.energy.total,
        want["energy"].as_f64().unwrap(),
    );
}

fn check_casscf(label: &str, space: (u64, u64), selection: &str) -> CalcResult {
    let fixture = reference();
    let system = system(&fixture, label);
    let want = case(system, "casscf", space, 0, selection);
    let result = run(
        &spec(
            system,
            "ECP-CASSCF",
            space,
            selection,
            json!({"multireference": tight()}),
        ),
        label,
    );
    check_common(system, &result, "CASSCF", 0);
    let block = result.multireference.as_ref().unwrap();
    let casscf = block.casscf.as_ref().expect("CASSCF record");
    assert!(
        casscf.lowest_curvature.is_some_and(|c| c > 0.0),
        "{label}: not a minimum"
    );
    agree_total(
        &format!("{label} CASSCF{space:?} {selection}"),
        system,
        &result,
        result.energy.total,
        want["energy"].as_f64().unwrap(),
    );
    for (got, wanted) in casscf
        .natural_occupations
        .iter()
        .zip(want["natural_occupations"].as_array().unwrap())
    {
        assert!(
            (got - wanted.as_f64().unwrap()).abs() < 1e-6,
            "{label}: natural occupation {got} vs {wanted}"
        );
    }
    result
}

/// NEVPT2 with `frozen` named (`None`: the job's default) and `expected`
/// the count that runs.
fn check_nevpt2(label: &str, space: (u64, u64), frozen: Option<Value>, expected: u64) {
    let fixture = reference();
    let system = system(&fixture, label);
    let want = case(system, "nevpt2", space, expected, "window");
    let mut extra = json!({"multireference": tight()});
    if let Some(count) = frozen {
        extra["frozen_core"] = count;
    }
    let result = run(&spec(system, "ECP-NEVPT2", space, "window", extra), label);
    check_common(system, &result, "NEVPT2", expected);
    let block = result.multireference.as_ref().unwrap();
    assert_eq!(block.reported, "SC-NEVPT2");
    assert_eq!(block.baseline[0].method, "CASSCF");
    agree_total(
        &format!("{label} NEVPT2{space:?} frozen {expected}: CASSCF"),
        system,
        &result,
        block.baseline[0].total,
        want["casscf_energy"].as_f64().unwrap(),
    );
    agree_total(
        &format!("{label} NEVPT2{space:?} frozen {expected}"),
        system,
        &result,
        result.energy.total,
        want["energy"].as_f64().unwrap(),
    );
}

#[test]
fn casci_matches_pyscf() {
    check_casci("HI 3.0 def2-SVP", (2, 2), "window");
    // The window of HI at equilibrium holds both pi orbitals and two
    // non-degenerate virtuals; the natural rule's (2,2) is sigma/sigma*.
    check_casci("HI def2-SVP", (4, 4), "window");
    check_casci("HI def2-SVP", (2, 2), "natural");
    check_casci("H2Te 2.6 def2-SVP", (4, 4), "window");
    check_casci("AgH def2-SVP", (2, 2), "window");
    check_casci("SrH def2-SVP", (3, 4), "window");
    check_casci("NaH LANL2DZ+6-31G", (2, 2), "window");
}

#[test]
fn casscf_matches_pyscf() {
    check_casscf("HI 3.0 def2-SVP", (2, 2), "window");
    check_casscf("HI def2-SVP", (2, 2), "natural");
    check_casscf("H2Te 2.6 def2-SVP", (4, 4), "window");
    check_casscf("AgH def2-SVP", (2, 2), "window");
    let open = check_casscf("SrH def2-SVP", (3, 4), "window");
    let block = open.multireference.as_ref().unwrap();
    assert_eq!((block.space.alpha, block.space.beta), (2, 1));
    assert!((block.casscf.as_ref().unwrap().spin_squared - 0.75).abs() < 1e-8);
    check_casscf("NaH LANL2DZ+6-31G", (2, 2), "window");
}

#[test]
fn nevpt2_matches_pyscf() {
    // Iodine and tellurium freeze 4s4p by default (the conventional core less
    // the 28-electron ECP); "none" correlates them.
    check_nevpt2("HI 3.0 def2-SVP", (2, 2), None, 4);
    check_nevpt2("HI 3.0 def2-SVP", (2, 2), Some(json!("none")), 0);
    check_nevpt2("H2Te 2.6 def2-SVP", (4, 4), None, 4);
    check_nevpt2("H2Te 2.6 def2-SVP", (4, 4), Some(json!(0)), 0);
    // Silver's conventional core is the ECP's: nothing to freeze.
    check_nevpt2("AgH def2-SVP", (2, 2), None, 0);
    // Strontium's ECP replaces more than the conventional core: a count is
    // named. The open shell's NEVPT2 is PySCF's spin-free SC-NEVPT2.
    check_nevpt2("SrH def2-SVP", (3, 4), Some(json!("none")), 0);
    check_nevpt2("NaH LANL2DZ+6-31G", (2, 2), None, 0);
}

fn job(value: Value) -> JobSpec {
    serde_json::from_value(value).expect("job")
}

/// On an all-electron def2 molecule the ECP route's Hamiltonian is the
/// all-electron one (the model attraction is `-Z/r` alone), so ECP-CASSCF,
/// ECP-NEVPT2 and ECP-CASPT2 reproduce the all-electron CASSCF, NEVPT2 and
/// CASPT2 jobs in the same basis: the plumbing, CASPT2 included (PySCF has no
/// CASPT2), checked against the route the methods were validated on.
#[test]
fn all_electron_molecules_reproduce_the_all_electron_route() {
    for (method, ecp) in [
        ("CASSCF", "ECP-CASSCF"),
        ("NEVPT2", "ECP-NEVPT2"),
        ("CASPT2", "ECP-CASPT2"),
    ] {
        let body = |name: &str| {
            job(json!({
                "mol": {"geom": "Li 0 0 0\nH 0 0 1.6"},
                "method": {"method": name, "basis": "def2-SVP", "frozen_core": "none",
                           "multireference": tight()},
                "task": {"prop": "energy", "active_space": {"electrons": 2, "orbitals": 2}},
            }))
        };
        let all = run(&body(method), method);
        let model = run(&body(ecp), ecp);
        let (a, m) = (
            all.multireference.as_ref().unwrap(),
            model.multireference.as_ref().unwrap(),
        );
        assert_eq!(a.method, m.method);
        assert_eq!(a.reported, m.reported);
        agree(
            &format!("LiH def2-SVP {ecp} against {method}"),
            model.energy.total,
            all.energy.total,
            1e-9,
        );
        for (x, y) in a.baseline.iter().zip(&m.baseline) {
            assert_eq!(x.method, y.method);
            assert!((x.total - y.total).abs() < 1e-9, "{}", x.method);
        }
    }
}

/// AVAS over the pair's valence basis functions: AgH projected on the
/// hydrogen s functions selects sigma/sigma*, the space and minimum of the window.
#[test]
fn avas_selects_over_the_valence_basis() {
    let fixture = reference();
    let agh = system(&fixture, "AgH def2-SVP");
    let mut spec = spec(
        agh,
        "ECP-CASSCF",
        (0, 0),
        "avas",
        json!({"multireference": tight()}),
    );
    spec.task.active_space.as_mut().unwrap().atomic_orbitals = Some(vec!["H s".into()]);
    let result = run(&spec, "AgH avas");
    let block = result.multireference.as_ref().unwrap();
    println!("AgH AVAS space {:?}", block.space);
    assert_eq!(block.space.selection, "avas");
    assert_eq!((block.space.electrons, block.space.orbitals), (2, 2));
    agree(
        "AgH def2-SVP CASSCF(2, 2) avas against PySCF's window",
        result.energy.total,
        case(agh, "casscf", (2, 2), 0, "window")["energy"]
            .as_f64()
            .unwrap(),
        TOL,
    );
}

fn plan_block(spec: &JobSpec) -> (qemicore::common::schema::ecp::EcpCorrelationPlan, JobSpec) {
    let plan = workflow::plan(spec, 1 << 34).expect("plan");
    (
        plan.ecp
            .as_ref()
            .unwrap()
            .correlation
            .clone()
            .expect("block"),
        plan.spec,
    )
}

/// The frozen-core defaults: the correlated route's rule for NEVPT2/CASPT2
/// in a window, none for CASSCF and for the rotated selections; the
/// canonical job carries the count and the resolved controls.
#[test]
fn frozen_core_defaults_follow_the_method_and_the_selection() {
    let fixture = reference();
    let hi = system(&fixture, "HI 3.0 def2-SVP");
    for (method, selection, count, rule) in [
        ("ECP-NEVPT2", "window", 4, "conventional"),
        ("ECP-CASPT2", "window", 4, "conventional"),
        ("ECP-CASSCF", "window", 0, "explicit"),
        ("ECP-NEVPT2", "natural", 0, "explicit"),
        ("ECP-CASCI", "window", 0, "explicit"),
    ] {
        let (block, canonical) = plan_block(&spec(hi, method, (2, 2), selection, json!({})));
        assert_eq!(
            (block.frozen_core, block.frozen_core_rule.as_str()),
            (count, rule),
            "{method} {selection}"
        );
        assert_eq!(block.conventional_frozen_core, Some(4));
        assert_eq!(
            canonical.method.frozen_core,
            Some(FrozenCoreSpec::Count(u32::try_from(count).unwrap()))
        );
        assert_eq!(
            canonical.method.multireference.is_some(),
            method != "ECP-CASCI",
            "{method}"
        );
        assert_eq!(
            canonical
                .task
                .active_space
                .as_ref()
                .unwrap()
                .selection
                .as_deref(),
            Some(selection)
        );
    }
    // Spellings of one job are one job.
    let ids: Vec<_> = [
        json!({}),
        json!({"frozen_core": "conventional"}),
        json!({"frozen_core": 4, "multireference": {"contraction": "sc"}}),
    ]
    .into_iter()
    .map(|extra| {
        workflow::plan(&spec(hi, "ECP-NEVPT2", (2, 2), "window", extra), 1 << 34)
            .expect("plan")
            .run_id
    })
    .collect();
    assert!(ids.windows(2).all(|w| w[0] == w[1]), "{ids:?}");
    // LANL2DZ: sodium's conventional core is its ECP's.
    let nah = system(&fixture, "NaH LANL2DZ+6-31G");
    let (block, _) = plan_block(&spec(nah, "ECP-NEVPT2", (2, 2), "window", json!({})));
    assert_eq!(
        (block.frozen_core, block.conventional_frozen_core),
        (0, Some(0))
    );
    assert_eq!(block.frozen_core_rule, "conventional");
}

fn refusal(spec: &JobSpec) -> String {
    match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error.to_string(),
        Ok(result) => {
            assert_eq!(result.status, Status::Fail, "expected a refusal");
            result.error.expect("error").to_string()
        }
    }
}

#[test]
fn unimplemented_and_undefined_requests_are_refused_by_name() {
    let fixture = reference();
    let hi = system(&fixture, "HI 3.0 def2-SVP");
    let window = |method: &str, extra: Value| spec(hi, method, (2, 2), "window", extra);
    // Strontium's ECP replaces more than the conventional core.
    let srh = system(&fixture, "SrH def2-SVP");
    let text = refusal(&spec(srh, "ECP-NEVPT2", (3, 4), "window", json!({})));
    assert!(text.contains("\"none\" or an explicit count"), "{text}");
    // A frozen core on CASCI, and on a rotated selection.
    let text = refusal(&window("ECP-CASCI", json!({"frozen_core": 2})));
    assert!(text.contains("changes nothing"), "{text}");
    let text = refusal(&spec(
        hi,
        "ECP-NEVPT2",
        (2, 2),
        "natural",
        json!({"frozen_core": 4}),
    ));
    assert!(text.contains("window selection"), "{text}");
    // Controls CASCI does not read, and a member the method does not read.
    let text = refusal(&window(
        "ECP-CASCI",
        json!({"multireference": {"max_iterations": 5}}),
    ));
    assert!(
        text.contains("reads none of the multireference controls"),
        "{text}"
    );
    let text = refusal(&window(
        "ECP-CASSCF",
        json!({"multireference": {"contraction": "pc"}}),
    ));
    assert!(text.contains("method.multireference.contraction"), "{text}");
    // No active space.
    let mut bare = window("ECP-CASSCF", json!({}));
    bare.task.active_space = None;
    let text = refusal(&bare);
    assert!(text.contains("task.active_space"), "{text}");
    // Too large a space for the dense configuration solver is refused before
    // any integral (and the (4e,4o) limit on tests keeps them below it).
    // Higher moments, files and other integrals (the nuclear derivatives are
    // numerical and the dipole finite-field: mr_derivatives.rs,
    // ecp_field_properties.rs).
    for prop in ["quadrupole", "octupole"] {
        let mut job = window("ECP-CASSCF", json!({}));
        job.task.prop = prop.into();
        let text = refusal(&job);
        assert!(text.contains("finite-field properties"), "{prop}: {text}");
    }
    let mut df = window("ECP-NEVPT2", json!({}));
    df.engine.fock = Some("df".into());
    assert!(refusal(&df).contains("no def2 auxiliary set covering Rb-Rn"));
    let mut convention = spec(srh, "ECP-CASSCF", (3, 4), "window", json!({}));
    convention.engine.rohf_convention = Some("davidson".into());
    assert!(refusal(&convention).contains("Roothaan"));
    let mut dump = window("ECP-CASSCF", json!({}));
    dump.task.fcidump = true;
    assert!(refusal(&dump).contains("ECP"));
    // Selected CI is not wired; the multireference names are answered.
    let text = refusal(&window("ECP-SCI", json!({})));
    assert!(text.contains("selected CI is not wired"), "{text}");
}

/// Every block of a multireference job is bitwise identical at one and three
/// workers, on both families.
#[test]
fn multireference_jobs_are_bitwise_across_worker_counts() {
    let fixture = reference();
    for (label, method, space) in [
        ("HI 3.0 def2-SVP", "ECP-NEVPT2", (2, 2)),
        ("NaH LANL2DZ+6-31G", "ECP-CASPT2", (2, 2)),
    ] {
        let job = spec(system(&fixture, label), method, space, "window", json!({}));
        let at = |workers: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| run(&job, label))
        };
        let (one, three) = (at(1), at(3));
        assert_eq!(one.energy.total.to_bits(), three.energy.total.to_bits());
        assert_eq!(
            serde_json::to_string(&one.multireference).unwrap(),
            serde_json::to_string(&three.multireference).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&one.ecp).unwrap(),
            serde_json::to_string(&three.ecp).unwrap()
        );
        assert_eq!(one.unc, three.unc);
    }
}
