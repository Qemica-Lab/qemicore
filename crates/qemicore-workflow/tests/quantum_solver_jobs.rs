//! Quantum solver steps inside classical workflows (research track), through
//! `qemicore_workflow::execute`, `plan`, the canonical document and the
//! quantum document:
//!
//! - **Finite-temperature DMFT.** `model.dmft.temperature` is
//!   `qemicore_embed::dmft::run_thermal` on the job's sampled band, to the
//!   bit; zero-temperature jobs are unchanged (held by `model_jobs`).
//! - **The quantum impurity solver.** `model.dmft.solver = "quantum"`
//!   selects the quantum Krylov solver and reproduces the exact
//!   diagonalisation self-energy; a finite temperature is refused by it and
//!   the registry falls back to exact diagonalisation, recorded.
//! - **The point-defect job.** `task.prop = "qdet"` on the library's own
//!   model — one hydrogen of a compressed H₂ crystal replaced by helium,
//!   charge +1 — is `qdet_pw::run` to the bit, and with the quantum solver
//!   chosen the same states within its residual.
//! - **A sharded statevector.** `simulate.workers` (two loopback workers, an
//!   eight-qubit circuit) gives the in-process data and run id to the bit.
//! - **A Trotter check.** `compile.verify_trotter` runs the formula at the
//!   bound's step count and meets its target.
//!
//! The methods are validated where they live (`qemicore-embed`,
//! `qemicore-estim`, `qemicore-dist`, `qemicore-resource`); what is held
//! here is the wiring.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "numbers compared to the bit; one scenario per function"
)]

use std::net::{SocketAddr, TcpListener};
use std::sync::OnceLock;
use std::thread::JoinHandle;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::lattice_model::ModelDmft;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dist::{SessionToken, WorkerOptions, serve};
use qemicore_embed::qdet_pw::{self, Defect, DefectKind, Settings as QdetSettings, Step};
use qemicore_pbc::poscar;
use qemicore_wannier::active_ed::ExactDiagonalisation;
use qemicore_wannier::interpolate::TightBinding;
use qemicore_workflow::quantum::{self, REQUEST_SCHEMA};
use qemicore_workflow::{execute, plan, settings};
use serde_json::{Value, json};

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn run(document: &Value) -> CalcResult {
    let result = execute(&Ctx::new(), &spec(document)).unwrap_or_else(|e| panic!("refused: {e}"));
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

// ───────────────────────────── DMFT ─────────────────────────────

fn chain_model(t: f64) -> TightBinding {
    TightBinding {
        schema: qemicore_wannier::interpolate::SCHEMA.into(),
        lattice: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        mesh: [8, 1, 1],
        wannier: 1,
        vectors: vec![[0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        degeneracy: vec![1, 1, 1],
        hoppings: vec![vec![[0.0, 0.0]], vec![[-t, 0.0]], vec![[-t, 0.0]]],
        centres: vec![[0.0; 3]],
        spreads: vec![0.0],
        decay: Vec::new(),
        hermiticity: 0.0,
    }
}

/// A small DMFT job on the half-filled chain band: two bath sites (three
/// orbitals, six qubits), a short grid.
fn dmft_job(extra: &Value) -> Value {
    let mut controls = json!({"frequencies": 32, "fit_frequencies": 16, "bath_sites": 2,
                              "max_iterations": 60, "tolerance": 1e-5});
    for (key, value) in extra.as_object().expect("an object") {
        controls[key] = value.clone();
    }
    json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"lattice": "chain", "t": 0.5, "u": 2.0, "mesh": [8, 1, 1], "dmft": controls}
    })
}

fn dmft_block(result: &CalcResult) -> &ModelDmft {
    result
        .model
        .as_ref()
        .and_then(|m| m.dmft.as_ref())
        .expect("a DMFT block")
}

fn thermal_classical() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&dmft_job(&json!({"temperature": {"beta": 10.0}}))))
}

/// **A finite-temperature job is `run_thermal`, to the bit**: the chain
/// band sampled as the zero-temperature job samples it, handed to
/// `qemicore_embed::dmft` as a level list at the physical β, the impurity
/// solved by the thermal Lehmann sum of exact diagonalisation.
#[test]
fn a_finite_temperature_dmft_job_is_run_thermal_on_the_sampled_band() {
    let result = thermal_classical();
    let block = dmft_block(result);
    let temperature = block.temperature.as_ref().expect("the temperature");
    assert_eq!(temperature.beta, 10.0);
    assert_eq!(temperature.temperature, 0.1);
    assert_eq!(temperature.library, "qemicore_embed::dmft::run_thermal");
    assert_eq!(block.beta, 10.0);

    let ctx = Ctx::new();
    let lattice =
        qemicore_wannier::dmft::Lattice::from_tight_binding(&ctx, &chain_model(0.5), [8, 1, 1])
            .expect("band");
    let (mean, _) = lattice.moments();
    let qemicore_wannier::dmft::Lattice::Discrete { energies, .. } = &lattice else {
        panic!("a sampled band");
    };
    let problem = qemicore_embed::dmft::Problem {
        lattice: qemicore_embed::dmft::LatticeGreen::Levels {
            energies: energies.clone(),
        },
        local_level: mean,
        interaction: 2.0,
        chemical_potential: mean + 1.0,
        inherited: Vec::new(),
    };
    let defaults = qemicore_wannier::dmft::Settings::new(2.0, 0.0);
    let settings = qemicore_embed::dmft::Settings {
        bath_orbitals: 2,
        grid: qemicore_wannier::solver::Matsubara {
            beta: 10.0,
            count: 32,
        },
        fit_frequencies: 16,
        mixing: defaults.mixing,
        convergence: 1e-5,
        max_iterations: 60,
        ..qemicore_embed::dmft::Settings::default()
    };
    let direct = qemicore_embed::dmft::run_thermal(
        &ctx,
        &problem,
        settings,
        &ExactDiagonalisation::default(),
    )
    .expect("the library loop");
    let pairs = |values: &[qemicore_ops::Complex]| -> Vec<[f64; 2]> {
        values.iter().map(|z| [z.re, z.im]).collect()
    };
    assert_eq!(block.self_energy, pairs(&direct.self_energy));
    assert_eq!(block.impurity_green, pairs(&direct.green_impurity));
    assert_eq!(block.local_green, pairs(&direct.green_local));
    assert_eq!(block.matsubara, direct.frequencies);
    assert_eq!(
        block.double_occupancy.to_bits(),
        direct.double_occupancy.to_bits()
    );
    assert_eq!(block.occupation.to_bits(), direct.filling.to_bits());
    assert_eq!(block.converged, direct.converged);
    assert!(block.converged, "the loop converges at β = 10");
    // Half filling of a particle-hole symmetric band, at any temperature.
    assert!(
        (block.occupation - 1.0).abs() < 1e-6,
        "{}",
        block.occupation
    );
    let names: Vec<&str> = block.errors.iter().map(|t| t.name.as_str()).collect();
    assert!(names.contains(&"matsubara.temperature"), "{names:?}");
    assert!(
        names.iter().any(|n| n.starts_with("thermal.")),
        "the thermal solver's terms: {names:?}"
    );
    let selection = block.solver.as_deref().expect("the registry's record");
    assert!(
        selection.starts_with("exact diagonalisation") && selection.contains("Undetermined"),
        "{selection}"
    );
    let report = qemicore_common::report::markdown::render(result).expect("report");
    assert!(
        report.contains("(physical)") && report.contains("matsubara.temperature"),
        "{report}"
    );
}

/// The temperature in kelvin, for a band in Hartree: `β = 1/(k_B T)`.
#[test]
fn a_temperature_in_kelvin_is_read_for_a_hartree_band() {
    let document = serde_json::to_value(chain_model(0.05)).expect("a document");
    let kelvin = 3000.0;
    let job = json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"tight_binding": document, "u": 0.2,
                  "dmft": {"frequencies": 16, "fit_frequencies": 8, "bath_sites": 1,
                           "max_iterations": 3, "temperature": {"kelvin": kelvin}}}
    });
    let result = run(&job);
    let block = dmft_block(&result);
    let temperature = block.temperature.as_ref().expect("the temperature");
    assert_eq!(
        temperature.beta.to_bits(),
        (1.0 / (BOLTZMANN_HARTREE_PER_KELVIN * kelvin)).to_bits()
    );
    assert_eq!(temperature.kelvin, Some(kelvin));
    assert_eq!(result.model.as_ref().expect("model").unit, "hartree");
}

/// **The quantum impurity solver, forced, is the exact-diagonalisation
/// loop.** Three iterations with the quantum Krylov solver on the
/// statevector (six qubits, the exact evolution oracle) against the same job
/// with the classical default: the same self-energy within `1e-6` — the
/// bound of the solver's own DMFT test — and the record says which ran and
/// why.
#[test]
fn the_quantum_impurity_solver_reproduces_the_exact_self_energy() {
    let cold = json!({"max_iterations": 3});
    let classical = run(&dmft_job(&cold));
    let mut forced = cold.clone();
    forced["solver"] = json!("quantum");
    let quantum = run(&dmft_job(&forced));
    let (c, q) = (dmft_block(&classical), dmft_block(&quantum));
    let selection = q.solver.as_deref().expect("the record");
    assert!(
        selection.starts_with("quantum Krylov (qemicore_estim::krylov_solver")
            && selection.contains("Quantum verdict")
            && !selection.contains("fell back"),
        "{selection}"
    );
    assert_eq!(c.self_energy.len(), q.self_energy.len());
    for (a, b) in c.self_energy.iter().zip(&q.self_energy) {
        assert!(
            (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6,
            "{a:?} vs {b:?}"
        );
    }
    assert!((c.double_occupancy - q.double_occupancy).abs() < 1e-6);
    // The solver is part of the identity; the default is not written.
    let canonical = settings::canonical_spec(&spec(&dmft_job(&forced))).expect("canonical");
    assert_eq!(
        canonical.model.and_then(|m| m.dmft).and_then(|d| d.solver),
        Some("quantum".into())
    );
    assert_ne!(classical.run.id, quantum.run.id);
    // `auto` is the default spelled out: the same job, bit for bit.
    let mut auto = cold;
    auto["solver"] = json!("auto");
    let spelled = run(&dmft_job(&auto));
    assert_eq!(dmft_block(&spelled).self_energy, c.self_energy);
    assert_eq!(dmft_block(&spelled).solver, c.solver);
}

/// **A refusal falls back, recorded.** At a finite temperature the quantum
/// Krylov solver refuses (no thermal-state preparation); the registry runs
/// exact diagonalisation instead, the numbers are the classical job's to the
/// bit, and the record names the refusal.
#[test]
fn a_finite_temperature_refusal_falls_back_to_exact_diagonalisation() {
    let forced = run(&dmft_job(
        &json!({"temperature": {"beta": 10.0}, "solver": "quantum"}),
    ));
    let (c, q) = (dmft_block(thermal_classical()), dmft_block(&forced));
    let selection = q.solver.as_deref().expect("the record");
    assert!(
        selection.starts_with("exact diagonalisation")
            && selection.contains("quantum Krylov declined")
            && selection.contains("finite temperature")
            && selection.ends_with("fell back to the classical default"),
        "{selection}"
    );
    assert_eq!(q.self_energy, c.self_energy);
    assert_eq!(q.double_occupancy.to_bits(), c.double_occupancy.to_bits());
}

/// What the temperature and the solver cannot mean is refused by name.
#[test]
fn malformed_temperatures_and_solvers_are_refused_by_name() {
    for (extra, field) in [
        (
            json!({"temperature": {"kelvin": 300.0}}),
            "model.dmft.temperature.kelvin",
        ),
        (
            json!({"temperature": {"beta": 10.0}, "beta": 20.0}),
            "model.dmft.beta",
        ),
        (
            json!({"temperature": {"beta": 10.0, "kelvin": 300.0}}),
            "model.dmft.temperature",
        ),
        (
            json!({"temperature": {"beta": -1.0}}),
            "model.dmft.temperature.beta",
        ),
        (json!({"solver": "annealer"}), "model.dmft.solver"),
    ] {
        let error = refused(&dmft_job(&extra));
        match &error {
            QError::InvalidInput { field: named, .. } => assert_eq!(named, field, "{error}"),
            other => panic!("{field}: {other}"),
        }
    }
    let crossover = json!({
        "mol": {"geom": ""},
        "task": {"prop": "crossover"},
        "model": {"lattice": "chain", "lx": 4, "t": 1.0, "u": 2.0,
                  "dmft": {"temperature": {"beta": 10.0}}}
    });
    let error = refused(&crossover);
    assert!(
        error.to_string().contains("model.dmft.temperature"),
        "{error}"
    );
}

// ───────────────────────────── QDET ─────────────────────────────

/// Bohr in Ångström: a POSCAR scale line that lets the vectors be in Bohr.
const SCALE: &str = "0.529177210903";

/// Lattice constant of the H₂ crystal, Bohr.
const A: f64 = 5.5;

/// One H₂ molecule, 1.4 Bohr along x, in a cubic cell: the library test's.
fn hydrogen_crystal() -> String {
    let h = 0.7 / A;
    format!(
        "H2\n{SCALE}\n{A} 0 0\n0 {A} 0\n0 0 {A}\nH\n2\nDirect\n{} 0.5 0.5\n{} 0.5 0.5\n",
        0.5 - h,
        0.5 + h
    )
}

fn qdet_job(solver: &str) -> Value {
    json!({
        "mol": {"geom": hydrogen_crystal(), "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "cell": {
            "periodic": [true, true, true],
            "plane_wave": {"cutoff_ha": 3.0, "kmesh": {"divisions": [1, 1, 1]},
                           "allow_low_cutoff": true, "extra_bands": 6,
                           "energy_tolerance_ha": 1e-7, "density_tolerance": 1e-5},
            "qdet": {"defect": {"kind": "substitution", "substituent": 2, "site": 0,
                                "supercell": [2, 2, 1], "charge": 1},
                     "radius_bohr": 2.5, "threshold": 0.4, "solver": solver}
        },
        "task": {"prop": "qdet"}
    })
}

fn qdet_classical() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&qdet_job("auto")))
}

/// **The defect job is `qdet_pw::run`, to the bit**, on the library's own
/// model: the supercell's Γ ground state, a (2e, 2o) active space of the σ
/// and σ* orbitals, a singlet ground state and a triplet above it, for the
/// bare and the constrained-RPA interaction; the registry chose exact
/// diagonalisation and said why.
#[test]
fn a_defect_job_is_the_library_pipeline() {
    let result = qdet_classical();
    let block = result.plane_wave.as_ref().expect("a plane-wave block");
    let qdet = block.qdet.as_deref().expect("the defect block");
    assert_eq!(qdet.track, "research");
    assert_eq!(
        (qdet.kind.as_str(), qdet.substituent),
        ("substitution", Some(2))
    );
    assert_eq!((qdet.atoms, qdet.host, qdet.charge), (8, 1, 1.0));
    assert_eq!(qdet.active.len(), 2);
    assert_eq!(qdet.active_electrons, 2);
    assert_eq!(qdet.choices.len(), 2);
    for choice in &qdet.choices {
        assert!(
            choice.starts_with("exact diagonalisation") && choice.contains("Undetermined"),
            "{choice}"
        );
    }
    let screened = qdet.screened.as_ref().expect("the screened states");
    assert_eq!(screened.screening, "crpa");
    for solved in [&qdet.bare, screened] {
        assert_eq!(solved.states[0].multiplicity, Some(1));
        assert_eq!(solved.states[1].multiplicity, Some(3));
    }
    assert_eq!(
        result.energy.total.to_bits(),
        qdet.total_energy_ha.to_bits()
    );

    let ctx = Ctx::new();
    let primitive = poscar::parse(&ctx, &hydrogen_crystal(), [true; 3]).expect("a crystal");
    let mut settings = QdetSettings::new(3.0);
    settings.scf.allow_low_cutoff = true;
    settings.scf.extra_bands = 6;
    settings.scf.energy_tolerance = 1e-7;
    settings.scf.density_tolerance = 1e-5;
    settings.radius = 2.5;
    settings.threshold = 0.4;
    let defect = Defect {
        kind: DefectKind::Substitution { z: 2 },
        site: 0,
        supercell: [2, 2, 1],
        charge: 1,
    };
    let direct =
        qdet_pw::run(&ctx, &primitive, &defect, &Pbe, &settings, Step::Exact).expect("library");
    assert_eq!(qdet.active, direct.active);
    assert_eq!(
        qdet.total_energy_ha.to_bits(),
        direct.total_energy.to_bits()
    );
    assert_eq!(qdet.levels_ha, direct.levels);
    assert_eq!(qdet.localisation, direct.localisation);
    for (job, library) in [
        (&qdet.bare, &direct.bare),
        (screened, direct.screened.as_ref().expect("screened")),
    ] {
        for (a, b) in job.states.iter().zip(&library.states) {
            assert_eq!(a.energy_ha.to_bits(), b.energy.to_bits());
            assert_eq!(a.excitation_ha.to_bits(), b.excitation.to_bits());
            assert_eq!(a.multiplicity, b.multiplicity);
        }
    }
    let report = qemicore_common::report::markdown::render(result).expect("report");
    assert!(
        report.contains("Quantum defect embedding (research track)"),
        "{report}"
    );
}

/// **With the quantum solver chosen** both effective Hamiltonians are solved
/// by the quantum Krylov solver (four qubits), and the states are the exact
/// ones within `1e-8` Eh, as the estimator's own pipeline test holds them.
#[test]
fn a_defect_job_with_the_quantum_solver_matches_exact_diagonalisation() {
    let quantum = run(&qdet_job("quantum"));
    let q = quantum
        .plane_wave
        .as_ref()
        .and_then(|b| b.qdet.as_deref())
        .expect("the defect block");
    let c = qdet_classical()
        .plane_wave
        .as_ref()
        .and_then(|b| b.qdet.as_deref())
        .expect("the defect block");
    for choice in &q.choices {
        assert!(
            choice.starts_with("quantum Krylov") && !choice.contains("fell back"),
            "{choice}"
        );
    }
    assert!(
        q.bare.solver.starts_with("quantum Krylov"),
        "{}",
        q.bare.solver
    );
    for (x, y) in [
        (&c.bare, &q.bare),
        (
            c.screened.as_ref().expect("screened"),
            q.screened.as_ref().expect("screened"),
        ),
    ] {
        assert_eq!(x.states.len(), y.states.len());
        for (p, r) in x.states.iter().zip(&y.states) {
            assert!((p.energy_ha - r.energy_ha).abs() < 1e-8, "{p:?} vs {r:?}");
            assert_eq!(p.multiplicity, r.multiplicity);
        }
    }
}

/// What the defect pipeline cannot start from is refused by name, before a
/// ground state.
#[test]
fn a_defect_job_refuses_what_it_cannot_start_from() {
    let mut mesh = qdet_job("auto");
    mesh["cell"]["plane_wave"]["kmesh"]["divisions"] = json!([2, 2, 2]);
    let error = refused(&mesh);
    assert!(
        matches!(error, QError::Unsupported { .. }) && error.to_string().contains("k mesh"),
        "{error}"
    );
    let mut missing = qdet_job("auto");
    missing["cell"]
        .as_object_mut()
        .expect("cell")
        .remove("qdet");
    let error = refused(&missing);
    assert!(error.to_string().contains("cell.qdet"), "{error}");
    let mut elsewhere = qdet_job("auto");
    elsewhere["task"]["prop"] = json!("energy");
    let error = refused(&elsewhere);
    assert!(error.to_string().contains("cell.qdet"), "{error}");
    let mut charged = qdet_job("auto");
    charged["cell"]["plane_wave"]["charge"] = json!(2.0);
    let error = refused(&charged);
    assert!(
        error.to_string().contains("cell.plane_wave.charge"),
        "{error}"
    );
    let mut solver = qdet_job("annealer");
    solver["task"]["prop"] = json!("qdet");
    let error = refused(&solver);
    assert!(error.to_string().contains("cell.qdet.solver"), "{error}");
    // Resolved and written back.
    let canonical = settings::canonical_spec(&spec(&qdet_job("auto"))).expect("canonical");
    let block = canonical
        .cell
        .and_then(|c| c.qdet)
        .expect("the written block");
    assert_eq!(block.screening.as_deref(), Some("crpa"));
    assert_eq!(block.states, Some(4));
    assert_eq!(block.solver.as_deref(), Some("auto"));
}

// ──────────────────────── a sharded statevector ────────────────────────

/// The token of every worker in this binary, set once for the coordinator.
fn token() -> &'static SessionToken {
    static TOKEN: OnceLock<SessionToken> = OnceLock::new();
    TOKEN.get_or_init(|| {
        let token = SessionToken::generate().expect("token");
        qemicore_workflow::distributed::set_session_token(Some(token.clone()));
        token
    })
}

/// Workers serving on threads, cancelled and joined on drop.
struct Workers {
    addresses: Vec<SocketAddr>,
    ctx: Ctx,
    handles: Vec<JoinHandle<()>>,
}

impl Workers {
    fn start(count: usize) -> Self {
        let ctx = Ctx::new();
        let mut addresses = Vec::new();
        let mut handles = Vec::new();
        for _ in 0..count {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            addresses.push(listener.local_addr().expect("address"));
            let options = WorkerOptions {
                token: token().clone(),
                fault: None,
            };
            let ctx = ctx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = serve(&listener, &options, &ctx);
            }));
        }
        Self {
            addresses,
            ctx,
            handles,
        }
    }

    fn names(&self) -> Vec<String> {
        self.addresses.iter().map(ToString::to_string).collect()
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.ctx.cancel_token().cancel();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Eight qubits: rotations, two entangling ladders, a mid-circuit
/// measurement on a sharded qubit and a reset.
fn eight_qubits() -> String {
    use std::fmt::Write as _;
    let mut text =
        String::from("OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[8] q;\nbit[2] c;\n");
    for j in 0..8 {
        let angle = 0.23 + 0.17 * f64::from(j);
        let _ = writeln!(
            text,
            "h q[{j}];\nrz({angle}) q[{j}];\nry({}) q[{j}];",
            0.6 * angle
        );
    }
    for j in 0..7 {
        let _ = writeln!(text, "cx q[{j}], q[{}];", j + 1);
    }
    for j in (0..7).rev() {
        let angle = 0.31 + 0.09 * f64::from(j);
        let _ = writeln!(text, "rx({angle}) q[{j}];\ncx q[{}], q[{j}];", j + 1);
    }
    text.push_str("c[0] = measure q[7];\nreset q[2];\nt q[3];\nh q[7];\nc[1] = measure q[1];\n");
    text
}

fn simulate(workers: &[String]) -> (Value, i32) {
    simulate_with(workers, None)
}

fn simulate_with(workers: &[String], sharding: Option<Value>) -> (Value, i32) {
    let observables = json!([{"name": "o", "operator": {"format": "qiskit_labels", "qubits": 8,
        "text": "0.5 * ZZIIIIII\n0.25 * XIIIIIIX\n-0.75 * IIIYYIII\n0.1 * ZIZIZIZI\n"}}]);
    let mut task = json!({"verb": "simulate", "circuit": {"format": "qasm3", "text": eight_qubits()},
        "backend": "statevector", "seed": 11, "observables": observables});
    if !workers.is_empty() {
        task["workers"] = json!(workers);
    }
    if let Some(sharding) = sharding {
        task["sharding"] = sharding;
    }
    let text = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
    let execution = quantum::execute_json(&Ctx::new(), &text).expect("an identity");
    (
        serde_json::from_str(&execution.document).expect("JSON"),
        execution.exit_code,
    )
}

/// **Two loopback workers give the in-process simulation, to the bit**: the
/// classical bits, the expectation value of an observable whose strings
/// reach the sharded qubit, the identity and the run id; the record says the
/// register was held in two shards.
#[test]
fn a_sharded_simulation_is_the_in_process_one() {
    let _ = token();
    let workers = Workers::start(2);
    let (alone, code) = simulate(&[]);
    assert_eq!(code, 0, "{alone}");
    let (sharded, code) = simulate(&workers.names());
    assert_eq!(code, 0, "{sharded}");
    assert_eq!(sharded["data"], alone["data"]);
    assert_eq!(sharded["identity"], alone["identity"]);
    assert_eq!(sharded["content_hash"], alone["content_hash"]);
    assert!(alone.get("distributed").is_none());
    let record = &sharded["distributed"];
    assert_eq!(record["shards"], json!(2));
    assert_eq!(record["on_workers"], json!(true));
    assert_eq!(record["restarts"], json!(0));
    assert!(
        record["exchanges"].as_u64().expect("a count") > 0,
        "{record}"
    );

    // Refused before anything runs: shots, another backend.
    for (field, value) in [("shots", json!(16)), ("backend", json!("auto"))] {
        let mut task = json!({"verb": "simulate",
            "circuit": {"format": "qasm3", "text": eight_qubits()},
            "backend": "statevector", "workers": workers.names()});
        task[field] = value;
        let text = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
        let error = quantum::execute_json(&Ctx::new(), &text).expect_err("refused");
        assert!(
            error.to_string().contains("simulate.workers"),
            "{field}: {error}"
        );
    }
}

/// **The sharding options change what moves, never a bit**: peer exchange
/// with remapping and checkpoints gives the relayed run's data, identity and
/// run id; peer exchange moves amplitudes worker to worker and costs the
/// coordinator fewer bytes; the options are refused without workers and at
/// zero.
#[test]
fn sharding_options_change_the_traffic_and_not_the_result() {
    let _ = token();
    let workers = Workers::start(2);
    let (relay, code) = simulate(&workers.names());
    assert_eq!(code, 0, "{relay}");
    let (peer, code) = simulate_with(
        &workers.names(),
        Some(json!({"exchange": "peer", "remap": 4, "checkpoint_every": 8})),
    );
    assert_eq!(code, 0, "{peer}");
    assert_eq!(peer["data"], relay["data"]);
    assert_eq!(peer["identity"], relay["identity"]);
    assert_eq!(peer["content_hash"], relay["content_hash"]);
    let (relayed, peered) = (&relay["distributed"], &peer["distributed"]);
    assert_eq!(relayed["exchange"], json!("relay"));
    assert_eq!(peered["exchange"], json!("peer"));
    assert_eq!(peered["resumed"], json!(0));
    assert_eq!(relayed["amplitudes_peer"], json!(0));
    let bytes = |record: &Value| record["coordinator_bytes"].as_u64().expect("bytes");
    assert!(bytes(relayed) > 0);
    assert!(
        bytes(peered) < bytes(relayed),
        "{} vs {}",
        bytes(peered),
        bytes(relayed)
    );
    assert!(
        peered["checkpoints"].as_u64().expect("a count") > 0,
        "{peered}"
    );

    for (sharding, field) in [
        (json!({"remap": 0}), "simulate.sharding.remap"),
        (
            json!({"checkpoint_every": 0}),
            "simulate.sharding.checkpoint_every",
        ),
    ] {
        let mut task = json!({"verb": "simulate",
            "circuit": {"format": "qasm3", "text": eight_qubits()},
            "backend": "statevector", "workers": workers.names()});
        task["sharding"] = sharding;
        let text = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
        let error = quantum::execute_json(&Ctx::new(), &text).expect_err("refused");
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
    let task = json!({"verb": "simulate",
        "circuit": {"format": "qasm3", "text": eight_qubits()},
        "backend": "statevector", "sharding": {"exchange": "peer"}});
    let text = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
    let error = quantum::execute_json(&Ctx::new(), &text).expect_err("refused");
    assert!(error.to_string().contains("simulate.sharding"), "{error}");
}

/// A worker count that is not a power of two is refused by name.
#[test]
fn a_worker_count_that_is_not_a_power_of_two_is_refused() {
    let task = json!({"verb": "simulate",
        "circuit": {"format": "qasm3", "text": eight_qubits()}, "backend": "statevector",
        "workers": ["127.0.0.1:7001", "127.0.0.1:7002", "127.0.0.1:7003"]});
    let text = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
    let error = quantum::execute_json(&Ctx::new(), &text).expect_err("refused");
    let message = error.to_string();
    assert!(
        message.contains("simulate.workers") && message.contains("power of two"),
        "{message}"
    );
}

// ───────────────────────────── Trotter check ─────────────────────────────

const H2: &str = include_str!("../../qemicore-interop/tests/fixtures/h2_sto3g.fcidump");

fn compile(extra: &Value) -> (Value, i32) {
    let mut task = json!({"verb": "compile", "hamiltonian": {"format": "fcidump", "text": H2},
        "construction": {"kind": "trotter", "time": 1.0, "order": 2, "steps": 4}});
    for (key, value) in extra.as_object().expect("an object") {
        task[key] = value.clone();
    }
    let text = json!({"schema": REQUEST_SCHEMA, "task": task}).to_string();
    let execution = quantum::execute_json(&Ctx::new(), &text).expect("an identity");
    (
        serde_json::from_str(&execution.document).expect("JSON"),
        execution.exit_code,
    )
}

/// **The Trotter check runs the bound's circuit and meets its target**: the
/// H₂ evolution at the error the emitted steps imply, from `|0…0⟩` and from
/// the Hartree–Fock basis state; the bound's step count and the achieved
/// error are reported, and a request that does not ask is unchanged.
#[test]
fn a_trotter_check_meets_the_bound_it_runs() {
    let (plain, code) = compile(&json!({}));
    assert_eq!(code, 0, "{plain}");
    assert!(plain["data"].get("trotter_check").is_none());
    assert!(plain["identity"]["task"].get("verify_trotter").is_none());
    for (state, kind) in [
        (json!({}), "zero"),
        (
            json!({"initial_state": {"system": {"basis": "1100"}}}),
            "basis",
        ),
    ] {
        let mut extra = state;
        extra["verify_trotter"] = json!(true);
        let (checked, code) = compile(&extra);
        assert_eq!(code, 0, "{checked}");
        let check = &checked["data"]["trotter_check"];
        assert_eq!(check["initial_state"], json!(kind));
        assert_eq!(check["target_from"], json!("implied"));
        assert_eq!(
            check["target_error"],
            checked["data"]["trotter_bound"]["implied_error"]
        );
        assert_eq!(check["within_target"], json!(true), "{check}");
        assert!(check["bound_steps"].as_u64().expect("steps") >= 1);
        assert!(
            check["looseness"].as_f64().expect("a ratio") >= 1.0,
            "{check}"
        );
        assert!(check["operator_error"].as_f64().is_some(), "four qubits");
        assert_ne!(checked["content_hash"], plain["content_hash"]);
    }
    // Only a product formula is checked.
    let text = json!({"schema": REQUEST_SCHEMA, "task": {"verb": "compile",
        "hamiltonian": {"format": "fcidump", "text": H2},
        "construction": {"kind": "walk"}, "verify_trotter": true}})
    .to_string();
    let error = quantum::execute_json(&Ctx::new(), &text).expect_err("refused");
    assert!(
        error.to_string().contains("compile.verify_trotter"),
        "{error}"
    );
}
