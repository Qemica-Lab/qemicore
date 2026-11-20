//! Hamiltonian engineering from the public job schema: one
//! small molecule, and each of five techniques —
//! density fitting, Cholesky decomposition, double factorization, tensor
//! hypercontraction and sparsity analysis — reached through
//! `workflow::execute`.
//!
//! A reachability and thread-identity pin, and deliberately thin. The
//! numerical oracles live elsewhere and are not repeated here:
//! `density_fitting.rs` (fitted against dense energies), `cholesky_direct.rs`
//! and `resource_direct.rs` (the factorization without the array),
//! `resource_estimate.rs` (the double factorization against brute force),
//! `thc.rs` (the fit against the four-index residual) and the sparsity
//! oracles under `interaction_jobs/`. What this file holds is that every
//! block arrives on a public result, with the invariants that can be
//! recomputed from that result alone, and that the serialized result, wall
//! time apart, is the same bytes whatever the worker count.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, EncodingInfo, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";
/// Water in STO-3G: seven functions, so 49 ordered pairs and 28 unique ones.
const FUNCTIONS: usize = 7;
const PAIRS: usize = FUNCTIONS * FUNCTIONS;
const FULL_PAIR_RANK: usize = FUNCTIONS * (FUNCTIONS + 1) / 2;
const THRESHOLD: f64 = 1e-8;

fn job(prop: &str, task: &str, engine: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"RHF","basis":"STO-3G"}},
            "task":{{"prop":"{prop}"{task}}},"engine":{{{engine}}}}}"#
    ))
    .expect("spec")
}

/// The one job that asks for all five: a fitted Fock build, a factorization
/// (hence the SF and DF rows), a THC row at the full pair rank and the
/// coefficient profiles.
fn all_five() -> JobSpec {
    job(
        "resource",
        &format!(
            r#","sparsity":{{}},"encoding":{{"thc":{{"rank":{FULL_PAIR_RANK},"max_iterations":0}}}}"#
        ),
        &format!(r#""fock":"df","cholesky_threshold":{THRESHOLD:e}"#),
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("a result");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn row<'a>(result: &'a CalcResult, name: &str) -> &'a EncodingInfo {
    let resource = result.resource.as_ref().expect("resource block");
    resource
        .encodings
        .iter()
        .find(|e| e.encoding == name)
        .unwrap_or_else(|| panic!("no {name} row"))
}

fn close(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0)
}

/// **All five techniques arrive on one public result**, each with the
/// invariant its block lets a reader recompute.
#[test]
fn every_promised_technique_reaches_one_public_result() {
    let result = run(&all_five());
    let resource = result.resource.as_ref().expect("resource block");
    assert_eq!(resource.orbitals, FUNCTIONS);

    // Density fitting: the fit is reported, with what the metric kept, and its
    // budget term is the per-atom heuristic and says it is one.
    let fit = result.fitting.as_ref().expect("fitting block");
    assert_eq!(fit.auxiliary, "def2-universal-JKFIT");
    assert!(fit.retained > 0 && fit.retained <= fit.offered);
    assert!(close(fit.compression, PAIRS as f64 / fit.retained as f64));
    assert!(close(fit.error_estimate, 3.0 * 1e-4), "three atoms");
    let term = result
        .unc
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Factorization)
        .expect("the fit's budget term");
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!(close(term.plus, fit.error_estimate));

    // Cholesky: the reported residual is at or below the threshold asked for.
    let cd = result.factorization.as_ref().expect("factorization block");
    assert_eq!(cd.pairs, PAIRS);
    // (μν| and (νμ| are one row, so the rank cannot pass the unique pair count.
    assert!(cd.rank > 0 && cd.rank <= FULL_PAIR_RANK, "{}", cd.rank);
    assert!(cd.residual >= 0.0 && cd.residual <= THRESHOLD);
    assert!(close(cd.compression, cd.pairs as f64 / cd.rank as f64));

    // Single and double factorization rows over those vectors, and the THC row
    // at the rank requested. Each normalization is the sum of its two parts
    // and each count is the product of the counts beside it.
    let sf = row(&result, "single-factorization");
    let df = row(&result, "double-factorization");
    let thc = row(&result, "tensor-hypercontraction");
    assert_eq!(resource.encodings.len(), 3);
    assert_eq!(sf.rank, cd.rank);
    assert!(sf.eigenvectors.is_none());
    assert!(df.rank > 0 && df.rank <= cd.rank);
    let eigenvectors = df.eigenvectors.expect("the second factorization");
    assert!(eigenvectors >= df.rank && eigenvectors <= df.rank * FUNCTIONS);
    assert_eq!(thc.rank, FULL_PAIR_RANK);
    assert!(thc.eigenvectors.is_none());
    for e in [sf, df, thc] {
        assert!(e.lambda.is_finite() && e.lambda > 0.0, "{}", e.encoding);
        assert!(
            close(e.lambda, e.lambda_one_body + e.lambda_two_body),
            "{}",
            e.encoding
        );
        assert!(e.toffolis_per_step > 0 && e.steps > 0, "{}", e.encoding);
        assert_eq!(e.toffolis, e.toffolis_per_step * e.steps, "{}", e.encoding);
        assert!(e.logical_qubits > resource.system_qubits, "{}", e.encoding);
    }
    let fitted = thc.thc_fit.as_ref().expect("the THC fit");
    assert_eq!(fitted.settings.rank, FULL_PAIR_RANK);
    assert_eq!(fitted.accepted_steps, 0);
    // One leaf per unique pair spans every orbital product.
    assert!(
        fitted.relative_residual.is_finite() && fitted.relative_residual <= 1e-9,
        "{}",
        fitted.relative_residual
    );
    assert!(sf.thc_fit.is_none() && df.thc_fit.is_none());

    // Sparsity: every ordered coefficient is counted exactly once at every
    // threshold, and the profiles describe the Hamiltonian the estimate used.
    let profile = resource.sparsity.as_ref().expect("sparsity block");
    assert_eq!(profile.orbitals, FUNCTIONS);
    let channels = [
        (&profile.one_body, PAIRS as u64),
        (&profile.two_body, (PAIRS * PAIRS) as u64),
    ];
    for (channel, entries) in channels {
        assert_eq!(channel.entries, entries);
        assert!(channel.nonzero > 0 && channel.nonzero <= entries);
        assert_eq!(channel.cuts.len(), profile.discarded_monomial_l1_ha.len());
        for cut in &channel.cuts {
            assert_eq!(cut.kept + cut.discarded, channel.nonzero);
            assert!(close(cut.kept_l1_ha + cut.discarded_l1_ha, channel.l1_ha));
        }
        let cuts = &channel.cuts;
        assert!(
            cuts.windows(2)
                .all(|w| w[0].threshold_ha < w[1].threshold_ha)
        );
        assert!(cuts.windows(2).all(|w| w[0].kept >= w[1].kept));
    }
    for (index, discarded) in profile.discarded_monomial_l1_ha.iter().enumerate() {
        let spatial = profile.one_body.cuts[index].discarded_l1_ha
            + profile.two_body.cuts[index].discarded_l1_ha;
        assert!(close(*discarded, 2.0 * spatial), "threshold {index}");
    }
    let (one, two) = (profile.one_body.l1_ha, profile.two_body.l1_ha);
    assert!(close(resource.lambda_one_body, 2.0 * one));
    assert!(close(resource.lambda_two_body, 2.0 * two));
}

/// **The factorization is reached whatever built the Fock matrix**: from the
/// array when there is one, from shell quartets when there is not, and it is
/// the same factorization of the same exact integrals either way.
#[test]
fn the_factorization_is_reached_under_every_fock_build() {
    let mut ranks = Vec::new();
    for fock in ["dense", "direct", "df"] {
        let engine = format!(r#""fock":"{fock}","cholesky_threshold":{THRESHOLD:e}"#);
        let result = run(&job("resource", "", &engine));
        let cd = result.factorization.as_ref().expect("factorization block");
        assert!(cd.residual <= THRESHOLD, "{fock}: {}", cd.residual);
        assert_eq!(cd.pairs, PAIRS, "{fock}");
        assert_eq!(result.fitting.is_some(), fock == "df", "{fock}");
        assert_eq!(row(&result, "single-factorization").rank, cd.rank, "{fock}");
        assert!(
            row(&result, "double-factorization").eigenvectors.is_some(),
            "{fock}"
        );
        // No THC row and no profile unless they were asked for.
        let resource = result.resource.as_ref().expect("resource block");
        assert_eq!(resource.encodings.len(), 2, "{fock}");
        assert!(resource.sparsity.is_none(), "{fock}");
        ranks.push(cd.rank);
    }
    assert!(ranks.iter().all(|r| *r == ranks[0]), "{ranks:?}");
}

/// **The result document is the same bytes at one, two and eight workers**:
/// the whole serialized result, every block above among it, with the one
/// field that describes the invocation — the wall-clock time — taken out.
#[test]
fn the_report_does_not_depend_on_the_worker_count() {
    let spec = all_five();
    let bytes = |result: &CalcResult| {
        let mut document = serde_json::to_value(result).expect("serializable");
        let run = document["run"].as_object_mut().expect("run block");
        assert!(run.remove("wall_seconds").is_some());
        for block in ["resource", "factorization", "fitting", "energy", "unc"] {
            assert!(document[block].is_object(), "{block} is compared");
        }
        serde_json::to_vec(&document).expect("bytes")
    };
    let reference = bytes(&run(&spec));
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        let repeated = pool.install(|| run(&spec));
        assert_eq!(bytes(&repeated), reference, "{threads} workers");
    }
}

/// **What cannot be honoured is refused by field**, not run as something else.
#[test]
fn unsupported_combinations_are_refused_by_field() {
    let refused = |spec: JobSpec, field: &str, text: &str| {
        let error = match workflow::execute(&Ctx::new(), &spec) {
            Err(error) => error,
            Ok(result) => result.error.expect("the job was accepted"),
        };
        match error {
            QError::InvalidInput { field: f, message } => {
                assert_eq!(f, field, "{message}");
                assert!(message.contains(text), "{field}: {message}");
            }
            other => panic!("expected InvalidInput on {field}, got {other:?}"),
        }
    };
    let thc = |rank: usize| format!(r#","encoding":{{"thc":{{"rank":{rank}}}}}"#);
    let factored = format!(r#""cholesky_threshold":{THRESHOLD:e}"#);
    let (encoding, rank) = ("task.encoding", "task.encoding.thc.rank");
    // A THC row is a circuit over factors, and there are none to cost.
    let unfactored = job("resource", &thc(FULL_PAIR_RANK), "");
    refused(unfactored, encoding, "engine.cholesky_threshold");
    // Fewer leaves than orbitals, or more than there are unique pairs.
    let few = job("resource", &thc(FUNCTIONS - 1), &factored);
    let many = job("resource", &thc(FULL_PAIR_RANK + 1), &factored);
    refused(few, rank, "between 7");
    refused(many, rank, "between 7");
    // Profiles are of the resource Hamiltonian, which an energy job lacks.
    let profiled = job("energy", r#","sparsity":{}"#, "");
    refused(profiled, "task.sparsity", "resource");
    // A threshold of zero is not a stopping rule.
    let exact = job("resource", "", r#""cholesky_threshold":0.0"#);
    refused(exact, "engine.cholesky_threshold", "positive");
}
