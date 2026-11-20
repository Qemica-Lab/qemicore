//! The energy readout of the estimate verb (`estimate.energy`): coefficient
//! splitting, a purified two-particle matrix and the seeded bootstrap,
//! through a request.
//!
//! The methods are validated where they live
//! (`qemicore_estim::{coefficient_splitting, purification, bootstrap}`). What is held here is the wiring:
//!
//! - **The library, to the bit.** Each scheme is the library entry points
//!   it names, called here on the Hamiltonian the request's FCIDUMP holds
//!   and the state the request prepares, with the request's seed.
//! - **The bootstrap** is `bootstrap::run` over the scheme's own counted
//!   outcomes; the percentile and the basic interval are both reported and
//!   the headline of a purified energy is the basic one.
//! - **Identity.** A request without the block is the request it was; the
//!   defaults spelled out are the block without them.
//! - **Refusals** carry the member's name under the `quantum.` prefix, and
//!   a coefficient splitting without its proxy is not a request.
//! - **Threads.** A purified, bootstrapped readout is the same document on
//!   one thread and on four.
//!
//! The system is minimal-basis H2 on its Hartree–Fock determinant (4
//! qubits), where every state and operator can be rebuilt here to the bit.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

mod quantum_support;

use qemicore::common::ctx::Ctx;
use qemicore::workflow::quantum;
use qemicore_corr::casci::Sector;
use qemicore_estim::observable::Observable;
use qemicore_estim::pauli_estimation::{self as pe, Allocation};
use qemicore_estim::rdm::{self, ObservableSet};
use qemicore_estim::{bootstrap, coefficient_splitting, grouping, measure, purification};
use qemicore_sim::statevector::Statevector;
use quantum_support::{H2, data, failure, fermion, number, numbers, request, total_hamiltonian};
use serde_json::{Value, json};

/// The Hartree–Fock determinant of minimal-basis H2 as the simulator's
/// basis index: qubit `2p` is the α spin orbital of orbital `p`.
const HF_INDEX: usize = 0b0011;
const SEED: u64 = 23;
const SHOTS: usize = 4000;
/// The stream the readout's bootstrap is seeded from
/// (`quantum::energy_readout`).
const BOOTSTRAP_STREAM: u64 = 0x656e_6572_6779_5f62;

fn system() -> qemicore::stateprep::System {
    let dump = qemicore_interop::fcidump::run(&Ctx::new(), H2).expect("dump");
    qemicore::stateprep::System {
        alpha: dump.alpha(),
        beta: dump.beta(),
        one_body: dump.one_body,
        two_body: dump.two_body,
        core_energy: dump.core_energy,
    }
}

fn hamiltonian() -> Observable {
    Observable::from_pauli_sum(&total_hamiltonian(&system())).expect("observable")
}

fn hartree_fock(ctx: &Ctx) -> Statevector {
    Statevector::basis(ctx, 4, HF_INDEX).expect("state")
}

fn task(energy: &Value) -> Value {
    json!({"verb": "estimate", "hamiltonian": fermion(H2), "state": {"kind": "hf"},
           "estimator": {"kind": "exact"}, "seed": SEED, "energy": energy})
}

fn readout(energy: &Value) -> Value {
    data(&task(energy))["energy_readout"].take()
}

fn content_hash(task: &Value) -> String {
    let execution = quantum::execute_json(&Ctx::new(), &request(task)).expect("an identity");
    let parsed: Value = serde_json::from_str(&execution.document).expect("JSON");
    parsed["content_hash"].as_str().expect("hash").to_owned()
}

/// The refusal of a request, before or after it has an identity, as text.
fn refused(task: &Value) -> String {
    match quantum::execute_json(&Ctx::new(), &request(task)) {
        Err(error) => error.to_string(),
        Ok(_) => failure(task)["error"].to_string(),
    }
}

fn resampling(replicas: usize, level: f64) -> bootstrap::Options {
    bootstrap::Options {
        replicas,
        seed: Some(measure::derive_seed(SEED, BOOTSTRAP_STREAM, 0)),
        level,
    }
}

fn same_interval(doc: &Value, found: &bootstrap::Interval, headline: &str) {
    assert_eq!(number(&doc["value"]).to_bits(), found.value.to_bits());
    assert_eq!(number(&doc["mean"]).to_bits(), found.mean.to_bits());
    assert_eq!(
        number(&doc["standard_error"]).to_bits(),
        found.standard_error.to_bits()
    );
    assert_eq!(number(&doc["bias"]).to_bits(), found.bias.to_bits());
    let percentile = numbers(&doc["percentile"]);
    let basic = numbers(&doc["basic"]);
    assert_eq!(percentile[0].to_bits(), found.lower.to_bits());
    assert_eq!(percentile[1].to_bits(), found.upper.to_bits());
    assert_eq!(basic[0].to_bits(), found.basic_lower.to_bits());
    assert_eq!(basic[1].to_bits(), found.basic_upper.to_bits());
    assert_eq!(doc["headline"], headline);
    let headline_interval = if headline == "basic" {
        &basic
    } else {
        &percentile
    };
    assert_eq!(&numbers(&doc["interval"]), headline_interval);
}

/// **The grouped scheme and its bootstrap are the library calls.** The
/// Hamiltonian as one grouped observable with weight-proportional shots:
/// `sample_histograms` and `read_histograms` to the bit, and the bootstrap
/// is `bootstrap::run` over the same histograms.
#[test]
fn the_grouped_readout_and_its_bootstrap_are_the_library() {
    let ctx = Ctx::new();
    let observable = hamiltonian();
    let state = hartree_fock(&ctx);
    let grouping = grouping::Options::default();
    let plan = pe::plan(&ctx, std::slice::from_ref(&observable), &grouping).expect("plan");
    let options = pe::Options {
        shots: SHOTS,
        allocation: Allocation::WeightProportional,
        seed: Some(SEED),
        grouping,
    };
    let histograms = pe::sample_histograms(&ctx, &state, &plan, &options).expect("shots");
    let direct = pe::read_histograms(&plan, &histograms)
        .expect("estimate")
        .estimates[0];
    let resampled = bootstrap::run(&ctx, &histograms, &resampling(40, 0.9), |strata| {
        Ok(vec![pe::read_histograms(&plan, strata)?.estimates[0].value])
    })
    .expect("bootstrap");

    let out = readout(&json!({
        "scheme": {"kind": "grouped"}, "shots": SHOTS,
        "bootstrap": {"replicas": 40, "level": 0.9}
    }));
    assert_eq!(out["scheme"], "grouped");
    assert_eq!(number(&out["value"]).to_bits(), direct.value.to_bits());
    assert_eq!(
        number(&out["standard_error"]).to_bits(),
        direct.standard_error.to_bits()
    );
    assert_eq!(out["settings"], plan.groups());
    assert_eq!(out["shots"], SHOTS);
    assert_eq!(out["seed"], SEED);
    assert_eq!(out["bootstrap"]["replicas"], 40);
    assert_eq!(out["bootstrap"]["basis"], "estimate");
    let intervals = out["bootstrap"]["intervals"].as_array().expect("intervals");
    assert_eq!(intervals.len(), 1);
    assert_eq!(intervals[0]["statistic"], "energy");
    same_interval(&intervals[0], &resampled.intervals[0], "percentile");
    // The matrices and scalars of the verb are untouched by the readout.
    let with = data(&task(
        &json!({"scheme": {"kind": "grouped"}, "shots": SHOTS}),
    ));
    let mut bare = task(&Value::Null);
    bare.as_object_mut().expect("task").remove("energy");
    let without = data(&bare);
    assert!(without.get("energy_readout").is_none());
    for member in ["one_rdm", "particles", "sz", "s_squared", "energy"] {
        assert_eq!(with[member], without[member], "{member}");
    }
}

/// **Coefficient splitting is the library with the request's proxy.** The
/// shares and fractions are `coefficient_splitting::run` on the proxy the
/// request names; the shots are the split plan's with those fractions; the
/// record states the variance factors on the proxy and on the measured
/// state.
#[test]
fn coefficient_splitting_is_the_library_with_the_named_proxy() {
    let ctx = Ctx::new();
    let observable = hamiltonian();
    let state = hartree_fock(&ctx);
    let options = coefficient_splitting::Options {
        grouping: grouping::Options {
            commutation: grouping::Commutation::General,
        },
        ..coefficient_splitting::Options::default()
    };
    let split = coefficient_splitting::run(&ctx, &observable, &state, &options).expect("split");
    let measured = pe::estimate(
        &ctx,
        &state,
        &split.plan,
        &pe::Options {
            shots: SHOTS,
            allocation: Allocation::Fractions(split.fractions.clone()),
            seed: Some(SEED),
            grouping: options.grouping,
        },
    )
    .expect("estimate")
    .estimates[0];

    let scheme = json!({"kind": "coefficient_splitting", "commutation": "commuting",
                        "proxy": {"kind": "hf"}});
    let out = readout(&json!({"scheme": scheme, "shots": SHOTS}));
    assert_eq!(out["scheme"], "coefficient_splitting");
    assert_eq!(number(&out["value"]).to_bits(), measured.value.to_bits());
    assert_eq!(
        number(&out["standard_error"]).to_bits(),
        measured.standard_error.to_bits()
    );
    let record = &out["splitting"];
    assert_eq!(record["overlap"], "earlier");
    assert_eq!(number(&record["regularisation"]), options.regularisation);
    assert_eq!(record["strings"], split.strings);
    assert_eq!(record["memberships"], split.memberships);
    assert_eq!(record["shared"], split.shared);
    assert_eq!(record["sweeps"], split.sweeps);
    assert_eq!(record["converged"], split.converged);
    assert_eq!(
        number(&record["proxy_partition_factor"]).to_bits(),
        split.partition_factor.to_bits()
    );
    assert_eq!(
        number(&record["proxy_split_factor"]).to_bits(),
        split.split_factor.to_bits()
    );
    let on_state =
        coefficient_splitting::variance_factor(&ctx, &state, &split.plan, Some(&split.fractions))
            .expect("factor");
    assert_eq!(
        number(&record["state_split_factor"]).to_bits(),
        on_state.to_bits()
    );
    println!(
        "H2, commuting groups, HF proxy: N Var on the proxy {:.4} -> {:.4}; on the measured \
         state {:.4} -> {:.4}",
        split.partition_factor,
        split.split_factor,
        number(&record["state_partition_factor"]),
        on_state
    );
    assert!(split.split_factor <= split.partition_factor * (1.0 + 1e-9));
    assert_eq!(record["proxy"]["kind"], out["splitting"]["proxy"]["kind"]);

    // The defaults spelled out are the scheme without them.
    let bare = task(&json!({"scheme": scheme, "shots": SHOTS}));
    let spelled = task(&json!({"scheme": {
        "kind": "coefficient_splitting", "commutation": "commuting", "overlap": "Earlier",
        "regularisation": options.regularisation, "max_sweeps": options.max_sweeps,
        "tolerance": options.tolerance, "proxy": {"kind": "hf"}}, "shots": SHOTS}));
    assert_eq!(content_hash(&bare), content_hash(&spelled));
    let partition = task(&json!({"scheme": {
        "kind": "coefficient_splitting", "commutation": "commuting", "overlap": "none",
        "proxy": {"kind": "hf"}}, "shots": SHOTS}));
    assert_ne!(content_hash(&bare), content_hash(&partition));
    assert_eq!(data(&partition)["energy_readout"]["splitting"]["shared"], 0);

    // No proxy is assumed: without one the block is not a request.
    let failed = refused(&task(&json!({
        "scheme": {"kind": "coefficient_splitting"}, "shots": SHOTS
    })));
    assert!(failed.contains("proxy"), "{failed}");
}

/// **The purified energy is the library's projection of the measured
/// matrix, and its headline interval is the basic one.** The spin-orbital
/// two-particle matrix is measured by grouped strings, purified and
/// contracted; the raw contraction is reported beside it; the bootstrap
/// resamples both, and the document is the same on one thread and on four.
#[test]
fn the_purified_energy_is_the_library_and_its_headline_interval_is_basic() {
    let ctx = Ctx::new();
    let system = system();
    let state = hartree_fock(&ctx);
    let space = Sector { alpha: 1, beta: 1 };
    let set = ObservableSet::new(
        4,
        &rdm::Request {
            two_body: true,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .expect("set");
    let grouping = grouping::Options::default();
    let plan = pe::plan(&ctx, set.observables(), &grouping).expect("plan");
    let histograms = pe::sample_histograms(
        &ctx,
        &state,
        &plan,
        &pe::Options {
            shots: SHOTS,
            allocation: Allocation::WeightProportional,
            seed: Some(SEED),
            grouping,
        },
    )
    .expect("shots");
    let statistic = |strata: &[Vec<(usize, u64)>]| -> qemicore::common::Result<Vec<f64>> {
        let sample = pe::read_histograms(&plan, strata)?;
        let estimated = set.assemble(&sample.estimates)?;
        let two = estimated.two.as_ref().expect("requested");
        let raw = rdm::energy(&estimated.one, two, &system.one_body, &system.two_body)?
            + system.core_energy;
        let purified = purification::run(&ctx, two, &purification::Options::new(space))?;
        let energy = rdm::energy(
            &purified.one,
            &purified.two,
            &system.one_body,
            &system.two_body,
        )? + system.core_energy;
        Ok(vec![energy, raw])
    };
    let direct = statistic(&histograms).expect("statistic");
    let resampled =
        bootstrap::run(&ctx, &histograms, &resampling(30, 0.9), statistic).expect("bootstrap");

    let block = json!({
        "scheme": {"kind": "purified_rdm"}, "shots": SHOTS,
        "bootstrap": {"replicas": 30, "level": 0.9}
    });
    let out = readout(&block);
    assert_eq!(out["scheme"], "purified_rdm");
    assert_eq!(number(&out["value"]).to_bits(), direct[0].to_bits());
    assert!(out.get("standard_error").is_none(), "{out}");
    let record = &out["purification"];
    assert_eq!(number(&record["raw_energy"]).to_bits(), direct[1].to_bits());
    assert!(
        record["note"]
            .as_str()
            .expect("note")
            .contains("3.3 times further on H4")
    );
    println!(
        "H2 HF, {SHOTS} shots: raw {:.8}, purified {:.8}; {} projection steps, converged {}",
        direct[1], direct[0], record["iterations"], record["converged"]
    );
    let after = numbers(&record["smallest_eigenvalues_after"]);
    let before = numbers(&record["smallest_eigenvalues_before"]);
    for (a, b) in after.iter().zip(&before) {
        assert!(a >= &(b - 1e-9), "{a} against {b}");
    }
    let intervals = out["bootstrap"]["intervals"].as_array().expect("intervals");
    assert_eq!(intervals.len(), 2);
    assert_eq!(intervals[0]["statistic"], "purified energy");
    assert_eq!(intervals[1]["statistic"], "raw energy");
    same_interval(&intervals[0], &resampled.intervals[0], "basic");
    same_interval(&intervals[1], &resampled.intervals[1], "percentile");

    // Independent of the thread count, to the bit.
    let threaded = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| readout(&block))
    };
    assert_eq!(threaded(1), threaded(4));
    assert_eq!(threaded(1), out);
}

/// **Identity and refusals.** A request without the block gains nothing;
/// `null` is the block left out; the bootstrap's defaults spelled out are
/// the empty bootstrap; a solve request's hash recorded before the block
/// existed is unchanged; and what is out of range is refused under the
/// member's name.
#[test]
fn the_block_is_in_the_identity_only_when_given_and_refusals_are_by_name() {
    let mut bare = task(&Value::Null);
    let without = {
        let mut copy = bare.clone();
        copy.as_object_mut().expect("task").remove("energy");
        copy
    };
    assert_eq!(content_hash(&bare), content_hash(&without));
    bare["energy"] = json!({"scheme": {"kind": "grouped"}, "shots": SHOTS});
    assert_ne!(content_hash(&bare), content_hash(&without));
    let mut spelled = bare.clone();
    spelled["energy"] = json!({"scheme": {"kind": "grouped", "commutation": "qwc"},
                               "shots": SHOTS, "bootstrap": null});
    assert_eq!(content_hash(&bare), content_hash(&spelled));
    let mut resampled = bare.clone();
    resampled["energy"]["bootstrap"] = json!({});
    let mut resampled_spelled = bare.clone();
    resampled_spelled["energy"]["bootstrap"] = json!({"replicas": 200, "level": 0.95});
    assert_eq!(content_hash(&resampled), content_hash(&resampled_spelled));
    assert_ne!(content_hash(&resampled), content_hash(&bare));

    // Recorded by `sqd_option_jobs` with a build that predates this block:
    // the identity of the quantum verbs' requests is what it was.
    let counts = json!({"verb": "solve", "hamiltonian": fermion(H2),
        "initial_state": {"basis": "1100"},
        "method": {"kind": "sqd", "counts": [
            {"bits": "1100", "count": 90}, {"bits": "0011", "count": 10},
            {"bits": "1000", "count": 5}]}});
    assert_eq!(
        content_hash(&counts),
        "c5b8df4c06a11c3d822cae840b8e1c3c9e6815b954b49285dbc4155b5e592707"
    );

    for (energy, needle) in [
        (
            json!({"scheme": {"kind": "grouped"}, "shots": 0}),
            "quantum.estimate.energy.shots",
        ),
        (
            json!({"scheme": {"kind": "coefficient_splitting", "regularisation": 2.0,
                              "proxy": {"kind": "hf"}}, "shots": SHOTS}),
            "quantum.estimate.energy.scheme.regularisation",
        ),
        (
            json!({"scheme": {"kind": "coefficient_splitting", "overlap": "later",
                              "proxy": {"kind": "hf"}}, "shots": SHOTS}),
            "quantum.estimate.energy.scheme.overlap",
        ),
        (
            json!({"scheme": {"kind": "purified_rdm", "tolerance": 0.0}, "shots": SHOTS}),
            "quantum.estimate.energy.scheme.tolerance",
        ),
        (
            json!({"scheme": {"kind": "grouped"}, "shots": SHOTS, "bootstrap": {"replicas": 5}}),
            "quantum.estimate.energy.bootstrap.replicas",
        ),
        (
            json!({"scheme": {"kind": "grouped"}, "shots": SHOTS, "bootstrap": {"level": 1.0}}),
            "quantum.estimate.energy.bootstrap.level",
        ),
    ] {
        let text = refused(&task(&energy));
        assert!(text.contains(needle), "{needle}: {text}");
    }
    let document = qemicore::workflow::capabilities_document()
        .expect("capabilities")
        .to_string();
    for needle in [
        "estimate.energy",
        "a poor proxy can lose to the plain grouping",
        "3.3 times further on H4",
    ] {
        assert!(document.contains(needle), "{needle}");
    }
    // The basis-rotation scheme was removed on 2026-11-18: it is no scheme
    // of the capabilities document and no kind a request can name.
    assert!(!document.contains("basis_rotation"));
    let failed = refused(&task(
        &json!({"scheme": {"kind": "basis_rotation"}, "shots": SHOTS}),
    ));
    assert!(failed.contains("basis_rotation"), "{failed}");
}
