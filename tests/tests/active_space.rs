//! Active spaces: the estimate made for a chosen space, and the space itself
//! held to exact diagonalisation.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::io;
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";

fn run(prop: &str, extra_task: &str) -> CalcResult {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},"task":{{"prop":"{prop}"{extra_task}}},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job document");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

/// **The estimate is made for the space**: fewer qubits, a smaller one-norm,
/// the space and its core energy on the result, and the truncation term in
/// the budget instead of on the list of omissions.
#[test]
fn the_resource_estimate_is_made_for_the_space() {
    let full = run("resource", "");
    let window = run(
        "resource",
        r#","active_space":{"electrons":4,"orbitals":4}"#,
    );
    let natural = run(
        "resource",
        r#","active_space":{"electrons":4,"orbitals":4,"selection":"natural"}"#,
    );
    for (name, r) in [("window", &window), ("natural", &natural)] {
        assert_eq!(r.status, Status::Ok, "{name}: {:?}", r.error);
        let resource = r.resource.as_ref().expect("resource block");
        assert_eq!(resource.orbitals, 4, "{name}");
        assert_eq!(resource.system_qubits, 8, "{name}");
        assert!(
            resource.lambda < full.resource.as_ref().expect("full").lambda,
            "{name}: λ shrinks"
        );
        let space = resource.active_space.as_ref().expect("space");
        assert_eq!(
            (space.electrons, space.orbitals, space.core_orbitals),
            (4, 4, 3),
            "{name}"
        );
        assert_eq!(space.selection, name);
        assert!(
            space.core_energy < 0.0 && space.correlation_outside.unwrap() < 0.0,
            "{name}"
        );
        assert!(
            !resource
                .budget_omits
                .iter()
                .any(|m| m.contains("active-space")),
            "{name}: the truncation term is no longer an omission"
        );
        // The estimate keeps its own budget — it brackets the quantum answer,
        // not this job's energy — and reports the term's magnitude here.
        assert!(
            space.correlation_outside.unwrap().abs() > 1e-4,
            "{name}: the probe saw correlation"
        );
    }
    assert!(
        natural
            .resource
            .as_ref()
            .unwrap()
            .active_space
            .as_ref()
            .unwrap()
            .occupations
            .is_some()
    );
    assert!(
        window
            .resource
            .as_ref()
            .unwrap()
            .active_space
            .as_ref()
            .unwrap()
            .occupations
            .is_none()
    );
    assert!(full.resource.as_ref().unwrap().active_space.is_none());
    assert!(
        full.resource
            .as_ref()
            .unwrap()
            .budget_omits
            .iter()
            .any(|m| m.contains("active-space"))
    );

    // Identity: the space is part of it; its spelling is not.
    let spelled = run(
        "resource",
        r#","active_space":{"electrons":4,"orbitals":4,"selection":"Natural"}"#,
    );
    assert_eq!(spelled.run.id, natural.run.id);
    assert_ne!(window.run.id, natural.run.id);
    assert_ne!(window.run.id, full.run.id);

    // Dynamics on the space: the qubit count follows.
    let dynamics = run(
        "dynamics",
        r#","active_space":{"electrons":2,"orbitals":2},"dynamics":{"time":"1 fs","error":1e-3}"#,
    );
    assert_eq!(dynamics.status, Status::Ok, "{:?}", dynamics.error);
    assert_eq!(dynamics.dynamics.as_ref().expect("dynamics").qubits, 4);
}

/// **Growing the space lowers the exact energy monotonically**, and every
/// space's energy lies above the full one; the natural orbitals do at least
/// as well as the canonical window of the same size.
#[test]
fn larger_spaces_are_better_and_natural_orbitals_are_not_worse() {
    let ctx = Ctx::new();
    let mol = io::parse(WATER, io::Format::Xyz, 0, 1).expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let kinetic = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .expect("t");
    let nuclear = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::NuclearAttraction,
            Derivative::Value,
        )
        .expect("v");
    let h_core = kinetic.axpy(1.0, &nuclear).expect("h");
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
    let nuc = mol.nuclear_repulsion().expect("nuc");
    let nmo = basis.n_functions();

    let exact = |coefficients: &qemicore_tensor::dense::Matrix<f64>,
                 space: &active::ActiveSpace| {
        let projected = active::hamiltonian(&ctx, &h_core, &eri, coefficients, space).expect("h");
        let h = jordan_wigner::hamiltonian(&projected.one_body, &projected.two_body).expect("jw");
        let (e0, _) = ground_state_in_sector(&ctx, &h, space.electrons, 0).expect("ground state");
        e0 + projected.core_energy + nuc
    };
    let mut previous = f64::INFINITY;
    let mut energies = Vec::new();
    for (electrons, orbitals) in [(2, 2), (4, 4), (6, 5)] {
        let space = active::window(scf.n_occupied, nmo, electrons, orbitals).expect("window");
        let energy = exact(&scf.coefficients, &space);
        eprintln!("CAS({electrons},{orbitals}) window: {energy:.8}");
        assert!(
            energy <= previous + 1e-10,
            "CAS({electrons},{orbitals}) rose to {energy}"
        );
        assert!(energy <= scf.energy_total + 1e-10, "above Hartree–Fock");
        previous = energy;
        energies.push(energy);
    }
    assert!(
        energies[0] - energies[2] > 1e-4,
        "the spaces are not all alike"
    );

    let natural = active::natural_orbitals(
        &ctx,
        &eri,
        &scf.coefficients,
        &scf.orbital_energies,
        scf.n_occupied,
    )
    .expect("naturals");
    let space = active::by_occupation(&natural, 4, 4).expect("space");
    let natural_energy = exact(&natural.coefficients, &space);
    eprintln!(
        "CAS(4,4) natural: {natural_energy:.8}  window: {:.8}",
        energies[1]
    );
    assert!(
        natural_energy <= energies[1] + 1e-6,
        "natural orbitals did worse than the window"
    );
}

/// **Refusals by field**: a space on a job that makes no estimate, an odd
/// electron count, an unknown selection, and a window past the basis.
#[test]
fn the_space_is_refused_where_it_cannot_apply() {
    let json = |prop: &str, space: &str| {
        format!(
            r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},"task":{{"prop":"{prop}","active_space":{space}}},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#,
            geom = serde_json::to_string(WATER).expect("geometry"),
        )
    };
    for (prop, space, field) in [
        (
            "energy",
            r#"{"electrons":4,"orbitals":4}"#,
            "task.active_space",
        ),
        (
            "resource",
            r#"{"electrons":4,"orbitals":4,"selection":"magic"}"#,
            "task.active_space.selection",
        ),
        (
            "resource",
            r#"{"electrons":0,"orbitals":4}"#,
            "task.active_space",
        ),
    ] {
        let spec = JobSpec::from_json(&json(prop, space)).expect("spec");
        match workflow::execute(&Ctx::new(), &spec) {
            Err(qemicore::common::QError::InvalidInput { field: f, .. }) => {
                assert_eq!(f, field, "{prop} {space}");
            }
            other => panic!("{prop} {space}: expected InvalidInput on {field}, got {other:?}"),
        }
    }
    // Refused after the id exists: a failed result carrying the error.
    for space in [
        r#"{"electrons":3,"orbitals":4}"#,
        r#"{"electrons":4,"orbitals":40}"#,
    ] {
        let spec = JobSpec::from_json(&json("resource", space)).expect("spec");
        let result = workflow::execute(&Ctx::new(), &spec).expect("a result");
        assert_eq!(result.status, Status::Fail, "{space}");
        assert_eq!(
            result.error.as_ref().map(qemicore::common::QError::code),
            Some("INVALID_INPUT"),
            "{space}"
        );
    }
}
