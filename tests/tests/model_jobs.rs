//! Model-Hamiltonian jobs through the job layer: `task.prop = "crossover"`
//! and `"dmft"` on the `model` block.
//!
//! The solvers are validated where they live (`qemicore-wannier`,
//! `qemicore-stateprep`). What is held here is the wiring: that a job reaches
//! them with the cluster, band and controls it describes, and that what it
//! reports is what they return.
//!
//! # The references
//!
//! - **Direct.** `crossover::run` on the cluster the job describes, the DMRG
//!   on the active-space system this file builds from the cluster itself, and
//!   `Lattice::from_tight_binding` with `dmft::run` on a model written out
//!   here, each to the bit.
//! - **Exact diagonalisation.** The DMRG row of the six-site chain against the
//!   ED row of the same job: at a bond dimension that holds the half-chain
//!   space exactly, the two agree, and the DMRG energy is not below ED's by
//!   more than the Lanczos residual (it is variational).
//! - **Closed form.** DMFT at `U = 0` on the chain: the self-energy vanishes
//!   and `G_loc(iω_n) = (1/N) Σ_k 1/(iω_n + μ − ε_k)` with `ε_k = −2t cos 2πk`.
//!
//! Every case is small: a six-site chain, a sixteen-point band, short AFQMC
//! and DMFT runs.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare engine output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_stateprep::{System, dmrg, entropy};
use qemicore_tensor::dense::Matrix;
use qemicore_wannier::{
    afqmc, crossover, dmft, ed,
    hubbard::{Boundary, Cluster, Filling},
    interpolate::TightBinding,
};
use serde_json::{Value, json};

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    workflow::execute(&Ctx::new(), &spec(document)).expect("a result")
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn with(document: &Value, pointer: &str, value: Value) -> Value {
    let mut out = document.clone();
    let mut at = &mut out;
    let parts: Vec<&str> = pointer.trim_start_matches('/').split('/').collect();
    for part in &parts[..parts.len() - 1] {
        if at.get(*part).is_none() {
            at[*part] = json!({});
        }
        at = at.get_mut(*part).expect("an object");
    }
    at[parts[parts.len() - 1]] = value;
    out
}

const AFQMC: [(&str, u32); 3] = [
    ("walkers", 16),
    ("equilibration_steps", 40),
    ("measurement_steps", 160),
];

/// The half-filled six-site open chain at `U = 4t`, with short runs.
fn crossover_job() -> Value {
    let afqmc: serde_json::Map<String, Value> = AFQMC
        .iter()
        .map(|(k, v)| ((*k).to_string(), json!(v)))
        .collect();
    json!({
        "mol": {"geom": ""},
        "task": {"prop": "crossover"},
        "model": {
            "lattice": "chain", "lx": 6, "t": 1.0, "u": 4.0, "boundary": "open",
            "afqmc": afqmc,
            "dmft": {"frequencies": 64, "fit_frequencies": 32, "max_iterations": 40}
        },
        "rng_seed": 7
    })
}

/// The controls `crossover_job` stands for.
fn crossover_settings() -> crossover::Settings {
    crossover::Settings {
        afqmc: afqmc::Settings {
            walkers: 16,
            equilibration_steps: 40,
            measurement_steps: 160,
            seed: 7,
            ..afqmc::Settings::default()
        },
        dmft: dmft::Settings {
            frequencies: 64,
            fit_frequencies: 32,
            max_iterations: 40,
            ..dmft::Settings::new(0.0, 0.0)
        },
    }
}

/// The cluster as this file writes the Hubbard Hamiltonian in the
/// active-space convention: `h_ij = −t` on each bond, `(ii|ii) = U`.
fn system(cluster: &Cluster) -> System {
    let n = cluster.sites;
    let mut h = vec![0.0; n * n];
    for bond in &cluster.bonds {
        h[bond.i * n + bond.j] = -bond.t;
        h[bond.j * n + bond.i] = -bond.t;
    }
    let mut eri = vec![0.0; n.pow(4)];
    for i in 0..n {
        eri[((i * n + i) * n + i) * n + i] = cluster.u;
    }
    System {
        one_body: Matrix::from_col_major(n, n, h).expect("h"),
        two_body: eri,
        core_energy: 0.0,
        alpha: n / 2,
        beta: n / 2,
    }
}

/// **A crossover job is `crossover::run` plus the DMRG, to the bit**, and the
/// DMRG row agrees with exact diagonalisation on the six-site chain.
#[test]
fn a_crossover_job_is_the_library_comparison_with_a_dmrg_row_that_meets_ed() {
    let document = crossover_job();
    let job = spec(&document);
    let planned = workflow::plan(&job, u64::MAX).expect("a plan");
    let result = run(&document);
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.run.id, planned.run_id);
    assert_eq!(result.run.engine, workflow::lattice_model::ENGINE);
    assert!(planned.memory.required_bytes > 0 && planned.memory.fits);
    assert!(result.energy.total.is_nan());
    assert_eq!(
        result.unc.omitted,
        [workflow::lattice_model::ENERGY_OMISSION]
    );
    let model = result.model.as_ref().expect("the model block");
    assert_eq!(model.property, "crossover");
    assert_eq!(model.unit, "t");
    let block = model.crossover.as_ref().expect("the comparison");
    assert_eq!(
        (block.sites, block.bonds, block.up, block.down),
        (6, 5, 3, 3)
    );
    let methods: Vec<&str> = block.rows.iter().map(|r| r.method.as_str()).collect();
    assert_eq!(methods, ["exact_diagonalisation", "afqmc", "dmft", "dmrg"]);
    assert!(block.omitted.is_empty(), "{:?}", block.omitted);
    assert!(block.table.contains("dmrg") && block.table.contains("variational_upper_bound"));

    // The library comparison on the same cluster.
    let ctx = Ctx::new();
    let chain = Cluster::chain(6, 1.0, 4.0, Boundary::Open).expect("chain");
    let direct = crossover::run(&ctx, &chain, &crossover_settings()).expect("the comparison");
    for (reported, computed) in block.rows.iter().zip(&direct.rows) {
        assert_eq!(
            reported.energy_per_site.to_bits(),
            computed.energy_per_site.to_bits(),
            "{}",
            reported.method
        );
        assert_eq!(reported.energy_error, computed.energy_error);
        assert_eq!(
            reported.double_occupancy.to_bits(),
            computed.double_occupancy.to_bits()
        );
        assert_eq!(
            reported.double_occupancy_error,
            computed.double_occupancy_error
        );
        assert_eq!(reported.notes, computed.notes);
        let counts: Vec<(&str, u64)> = computed
            .cost
            .iter()
            .map(|c| (c.name.as_str(), c.value))
            .collect();
        let reported_counts: Vec<(&str, u64)> = reported
            .cost
            .iter()
            .map(|c| (c.name.as_str(), c.value))
            .collect();
        assert_eq!(reported_counts, counts);
    }
    let kinds: Vec<&str> = block
        .rows
        .iter()
        .map(|r| r.energy_error_kind.as_str())
        .collect();
    assert_eq!(
        kinds,
        ["residual", "statistical", "none", "variational_upper_bound"]
    );

    // The DMRG on the system written out here, seeded by rng_seed.
    let options = dmrg::Options {
        seed: Some(7),
        ..dmrg::Options::default()
    };
    let outcome = dmrg::run(&ctx, &system(&chain), &options).expect("dmrg");
    let row = &block.rows[3];
    assert_eq!(
        row.energy_per_site.to_bits(),
        (outcome.energy / 6.0).to_bits()
    );
    assert!(row.energy_error.is_none());
    let occupations = entropy::run(&ctx, &outcome.mps)
        .expect("entropies")
        .occupations;
    let double = occupations.iter().fold(0.0, |s, w| s + w[3]) / 6.0;
    assert_eq!(row.double_occupancy.to_bits(), double.to_bits());
    assert_eq!(row.double_occupancy_kind, "variational_state");

    // Against ED: a bond of 64 holds the half-chain space (4³ states)
    // exactly, so the variational energy meets the exact one.
    let exact = ed::run(&ctx, &chain, Filling::half(6).expect("half")).expect("ed");
    assert_eq!(
        block.rows[0].energy_per_site.to_bits(),
        (exact.energy / 6.0).to_bits()
    );
    assert!(outcome.energy >= exact.energy - exact.residual - 1e-10);
    assert!(
        (outcome.energy - exact.energy).abs() < 1e-8,
        "DMRG {} against ED {}",
        outcome.energy,
        exact.energy
    );
    assert!((row.double_occupancy - exact.double_occupancy).abs() < 1e-6);

    // The report shows the rows in the model's unit, DMRG included.
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("## Model: crossover (energies in the unit of t)"));
    assert!(report.contains("variational_upper_bound"));

    // The seed is the job's: another seed is another job.
    let reseeded = with(&document, "/rng_seed", json!(8));
    assert_ne!(
        workflow::plan(&spec(&reseeded), u64::MAX)
            .expect("plan")
            .run_id,
        planned.run_id
    );
    // Provenance does not fork the identity.
    let annotated = with(&document, "/task/intent", json!("a baseline"));
    assert_eq!(
        workflow::plan(&spec(&annotated), u64::MAX)
            .expect("plan")
            .run_id,
        planned.run_id
    );
}

/// A cluster above the DMRG ceiling keeps its other rows and names the DMRG
/// as omitted; refused here before anything runs is everything the
/// comparison does not read.
#[test]
fn a_crossover_job_refuses_by_name_what_it_does_not_read() {
    let document = crossover_job();
    for (changed, field_or_what) in [
        (with(&document, "/model/lx", json!(5)), "model.lx"),
        (
            with(&document, "/model/filling", json!("quarter")),
            "filling",
        ),
        (with(&document, "/model/u", json!(-1.0)), "model.u"),
        (
            with(&document, "/model/lattice", json!("triangle")),
            "model.lattice",
        ),
        (with(&document, "/model/ly", json!(2)), "model.ly"),
        (
            with(&document, "/model/mesh", json!([4, 1, 1])),
            "model.mesh",
        ),
        (
            with(&document, "/model/tight_binding", json!({})),
            "model.tight_binding",
        ),
        (
            with(&document, "/model/dmft/mu", json!(1.0)),
            "model.dmft.mu",
        ),
        (
            with(&document, "/model/dmft/bath_sites", json!(6)),
            "bath sites",
        ),
        (
            with(&document, "/model/afqmc/measurement_steps", json!(4)),
            "model.afqmc.measurement_steps",
        ),
        (
            with(&document, "/model/afqmc/trial", json!("rhf")),
            "model.afqmc.trial",
        ),
        (
            with(&document, "/model/dmrg/max_bond", json!(0)),
            "model.dmrg.max_bond",
        ),
        (
            with(&document, "/model/boundary", json!(["open", "open"])),
            "model.boundary",
        ),
        (with(&document, "/mol/geom", json!("H 0 0 0")), "mol.geom"),
        (
            with(&document, "/method", json!({"method": "UHF"})),
            "method",
        ),
        (
            with(&document, "/task/target", json!("1 kcal/mol")),
            "task member",
        ),
    ] {
        let error = refused(&changed);
        assert!(
            error.to_string().contains(field_or_what),
            "{field_or_what}: {error}"
        );
    }
    // An odd periodic ring is frustrated.
    let ring = with(
        &with(&document, "/model/boundary", json!(["periodic", "open"])),
        "/model/lattice",
        json!("rectangle"),
    );
    let ring = with(&with(&ring, "/model/lx", json!(3)), "/model/ly", json!(2));
    assert!(matches!(refused(&ring), QError::Unsupported { .. }));
    // The block on another property, and the property without the block.
    let energy = with(&document, "/task/prop", json!("energy"));
    assert!(refused(&energy).to_string().contains("model"));
    let mut bare = document.clone();
    bare.as_object_mut().expect("object").remove("model");
    assert!(refused(&bare).to_string().contains("model"));
}

/// The nearest-neighbour chain as a tight-binding document, written out.
fn chain_model(t: f64) -> TightBinding {
    TightBinding {
        schema: qemicore_wannier::interpolate::SCHEMA.into(),
        lattice: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        mesh: [16, 1, 1],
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

fn dmft_controls() -> Value {
    json!({"frequencies": 64, "fit_frequencies": 32, "max_iterations": 30, "tolerance": 1e-5})
}

fn dmft_settings(u: f64, mu: f64) -> dmft::Settings {
    dmft::Settings {
        frequencies: 64,
        fit_frequencies: 32,
        max_iterations: 30,
        tolerance: 1e-5,
        ..dmft::Settings::new(u, mu)
    }
}

/// **A DMFT job is `from_tight_binding` and `dmft::run`, to the bit**, from a
/// lattice and from a tight-binding document alike, and a document named by
/// file is the same job as the document inline.
#[test]
fn a_dmft_job_is_the_library_loop_on_the_sampled_band() {
    let lattice_job = json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"lattice": "chain", "t": 0.5, "u": 2.0, "mesh": [16, 1, 1], "dmft": dmft_controls()}
    });
    let result = run(&lattice_job);
    assert!(result.error.is_none(), "{:?}", result.error);
    // Admitted for the exact-diagonalisation solver that runs: its own
    // workspace over the impurity and its bath, beside the band and grids.
    let planned = workflow::plan(&spec(&lattice_job), u64::MAX).expect("a plan");
    let bath = dmft::Settings::new(0.0, 0.0).bath_sites;
    assert_eq!(
        planned.memory.required_bytes,
        16 * 16
            + 64 * 16 * 6
            + qemicore_wannier::active_ed::workspace_bytes(bath + 1, None).expect("admitted")
    );
    let model = result.model.as_ref().expect("the block");
    assert_eq!(
        (model.property.as_str(), model.unit.as_str()),
        ("dmft", "t")
    );
    let block = model.dmft.as_ref().expect("the solution");
    assert_eq!(block.lattice, "chain");
    assert_eq!(block.levels, 16);

    let ctx = Ctx::new();
    let tight = chain_model(0.5);
    let lattice = dmft::Lattice::from_tight_binding(&ctx, &tight, [16, 1, 1]).expect("band");
    let (mean, variance) = lattice.moments();
    let direct = dmft::run(&ctx, &lattice, &dmft_settings(2.0, mean + 1.0)).expect("dmft");
    assert_eq!(block.mean_level.to_bits(), mean.to_bits());
    assert_eq!(block.variance.to_bits(), variance.to_bits());
    assert_eq!(block.mu.to_bits(), (mean + 1.0).to_bits());
    assert_eq!(block.converged, direct.converged);
    assert_eq!(block.changes, direct.history[1..]);
    assert_eq!(block.matsubara, direct.frequencies);
    assert_eq!(block.impurity_green, direct.impurity_green);
    assert_eq!(block.local_green, direct.local_green);
    assert_eq!(block.self_energy, direct.self_energy);
    assert_eq!(
        block.quasiparticle_weight.to_bits(),
        direct.quasiparticle_weight.to_bits()
    );
    assert_eq!(
        block.double_occupancy.to_bits(),
        direct.double_occupancy.to_bits()
    );
    assert_eq!(
        block.energy_per_site.to_bits(),
        direct.energy_per_site.to_bits()
    );
    assert_eq!(block.bath_energies, direct.bath.energies);
    assert_eq!(block.bath_couplings, direct.bath.couplings);
    // The loop's other two convergence measures and its energy uncertainty.
    assert_eq!(block.bath_changes, direct.bath_history[1..]);
    assert_eq!(block.energy_changes, direct.energy_history[1..]);
    assert_eq!(
        block.lattice_kinetic_energy.map(f64::to_bits),
        Some(direct.lattice_kinetic_energy.to_bits())
    );
    assert_eq!(
        block.energy_uncertainty.map(f64::to_bits),
        Some(direct.energy_uncertainty.to_bits())
    );
    assert_eq!(block.matsubara.len(), 64);
    // The impurity solver came from the registry, selected once and recorded;
    // the loop above is `dmft::run`'s to the bit.
    let selection = block.solver.as_deref().expect("the registry's record");
    assert!(
        selection.starts_with(
            "exact diagonalisation (qemicore_wannier::active_ed, classical_exact) chosen \
             (Undetermined verdict: "
        ),
        "{selection}"
    );
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("## Model: dmft") && report.contains("double occupancy"));
    if direct.converged {
        assert_eq!(result.status, Status::Ok);
    } else {
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == workflow::lattice_model::DMFT_WARNING)
        );
    }

    // The same band as a tight-binding document: the same loop, in Hartree.
    let document = serde_json::to_value(&tight).expect("json");
    let inline = json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"tight_binding": document, "u": 2.0, "dmft": dmft_controls()}
    });
    let from_document = run(&inline);
    let reported = from_document.model.as_ref().expect("block");
    assert_eq!(reported.unit, "hartree");
    let solution = reported.dmft.as_ref().expect("solution");
    assert_eq!(solution.lattice, "tight_binding");
    assert_eq!(solution.mesh, [16, 1, 1]);
    assert_eq!(solution.local_green, block.local_green);
    assert_eq!(solution.self_energy, block.self_energy);

    // By file, beside the job: one job with the inline one.
    let dir = std::env::temp_dir().join(format!("qemicore-model-jobs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    std::fs::write(dir.join("chain.json"), tight.to_json().expect("json")).expect("model");
    let by_file = json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"tight_binding_file": "chain.json", "u": 2.0, "dmft": dmft_controls()}
    });
    let read = JobSpec::from_container(&dir.join("job.json"), &by_file.to_string()).expect("read");
    assert!(
        read.model
            .as_ref()
            .expect("block")
            .tight_binding_file
            .is_none()
    );
    assert_eq!(
        workflow::plan(&read, u64::MAX).expect("plan").run_id,
        from_document.run.id
    );
    let unresolved = refused(&by_file);
    assert!(unresolved.to_string().contains("model.tight_binding_file"));
    std::fs::remove_dir_all(&dir).ok();
}

/// **At `U = 0` the loop is the band's own Green's function**: Σ vanishes and
/// `G_loc` is the closed-form sum over the sixteen levels.
#[test]
fn without_interaction_the_dmft_job_returns_the_free_green_function() {
    let job = json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"lattice": "chain", "t": 1.0, "u": 0.0, "mesh": [16, 1, 1], "dmft": dmft_controls()}
    });
    let result = run(&job);
    assert!(result.error.is_none(), "{:?}", result.error);
    let block = result
        .model
        .as_ref()
        .and_then(|m| m.dmft.as_ref())
        .expect("solution");
    assert!(block.converged);
    assert!(block.mu.abs() < 1e-14);
    assert!(block.self_energy.iter().flatten().all(|x| x.abs() < 1e-10));
    // The energy no longer stops on the first bath: it equals the filled
    // levels' closed form, 2 Σ_{ε_k < 0} ε_k / 16, to its stated uncertainty
    // (the levels at ε = 0 contribute nothing whichever way they fill).
    let closed = (0..16)
        .map(|k| -2.0 * (std::f64::consts::TAU * f64::from(k) / 16.0).cos())
        .filter(|e| *e < -1e-12)
        .fold(0.0, |s, e| s + 2.0 * e / 16.0);
    let uncertainty = block.energy_uncertainty.expect("the uncertainty");
    assert!(
        (block.energy_per_site - closed).abs() <= uncertainty,
        "{} against {closed} ± {uncertainty}",
        block.energy_per_site
    );
    assert!((block.quasiparticle_weight - 1.0).abs() < 1e-10);
    // Σ vanishes to rounding (the impurity solve leaves ~1e-12), and at the
    // lowest frequency |G|² ≈ 16 amplifies it: 1e-9 is the comparison.
    for (n, g) in block.local_green.iter().enumerate() {
        let w = block.matsubara[n];
        let (mut re, mut im) = (0.0, 0.0);
        for k in 0..16 {
            let e = -2.0 * (std::f64::consts::TAU * f64::from(k) / 16.0).cos();
            // 1/(iω − ε) = (−ε − iω)/(ε² + ω²)
            let d = e * e + w * w;
            re += -e / d / 16.0;
            im += -w / d / 16.0;
        }
        assert!(
            (g[0] - re).abs() < 1e-9 && (g[1] - im).abs() < 1e-9,
            "n = {n}: {g:?} against [{re}, {im}], μ = {}",
            block.mu
        );
    }
}

/// Refused by name: what a DMFT job does not read, two bands at once, a
/// multi-orbital model, a seed nothing reads, and more frequencies than are
/// reported.
#[test]
fn a_dmft_job_refuses_by_name_what_it_cannot_honour() {
    let document = json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"lattice": "chain", "t": 1.0, "u": 2.0, "mesh": [8, 1, 1]}
    });
    let mut two = serde_json::to_value(chain_model(1.0)).expect("json");
    two["wannier"] = json!(2);
    two["hoppings"] = json!(vec![vec![[0.0, 0.0]; 4]; 3]);
    two["centres"] = json!([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
    two["spreads"] = json!([0.0, 0.0]);
    let mut tb_only = document.clone();
    tb_only["model"] = json!({"tight_binding": two, "u": 2.0});
    for (changed, needle) in [
        (with(&document, "/model/lx", json!(4)), "model.lx"),
        (
            with(&document, "/model/boundary", json!("open")),
            "model.boundary",
        ),
        (with(&document, "/model/afqmc", json!({})), "model.afqmc"),
        (
            with(&document, "/model/mesh", json!([8, 2, 1])),
            "model.mesh",
        ),
        (
            with(
                &document,
                "/model/tight_binding",
                serde_json::to_value(chain_model(1.0)).expect("json"),
            ),
            "model.lattice",
        ),
        (
            with(&document, "/model/dmft/frequencies", json!(2048)),
            "model.dmft.frequencies",
        ),
        (with(&document, "/rng_seed", json!(3)), "rng_seed"),
        (tb_only, "2-orbital"),
    ] {
        let error = refused(&changed);
        assert!(error.to_string().contains(needle), "{needle}: {error}");
    }
}

/// **A stored model result is served and audited with its block**, and the
/// capability document states the model jobs from their constants.
#[test]
fn a_stored_model_result_is_served_and_the_capabilities_state_the_jobs() {
    use qemicore::common::schema::cache::AuditOutcome;
    use qemicore_workflow::store::{
        SqliteStore, Verification, execute_cached, execute_cached_verified,
    };
    let ctx = Ctx::new();
    let job = spec(&json!({
        "mol": {"geom": ""},
        "task": {"prop": "dmft"},
        "model": {"lattice": "chain", "t": 1.0, "u": 1.0, "mesh": [8, 1, 1], "dmft": dmft_controls()}
    }));
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &job, Some(&mut store)).expect("first run");
    assert!(!first.run.cached);
    let hit = execute_cached(&ctx, &job, Some(&mut store)).expect("second run");
    assert!(hit.run.cached);
    assert_eq!(hit.model, first.model);
    let audited =
        execute_cached_verified(&ctx, &job, &mut store, Verification::default()).expect("audit");
    let audit = audited.cache_audit.as_ref().expect("audit record");
    assert_eq!(audit.outcome, AuditOutcome::Matched);
    assert_eq!(audit.compared_fields, 51);

    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["lattice_model"];
    assert_eq!(block["properties"], json!(["crossover", "dmft"]));
    assert_eq!(block["crossover"]["dmrg_max_sites"], dmrg::MAX_ORBITALS);
    assert_eq!(block["crossover"]["ed_max_dimension"], ed::MAX_DIMENSION);
    assert_eq!(
        block["dmft"]["max_reported_frequencies"],
        workflow::lattice_model::MAX_REPORTED_FREQUENCIES
    );
    for property in ["crossover", "dmft"] {
        assert!(workflow::PROPERTIES.contains(&property));
    }
}
