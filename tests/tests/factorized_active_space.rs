//! A factorized Hamiltonian inside an active space:
//! the factorization is of the projected tensor, and the term and the
//! encodings share it.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";

fn run(space: &str, threshold: f64) -> CalcResult {
    let json = format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"RHF","basis":"6-31G"}},
            "task":{{"prop":"resource","active_space":{space}}},
            "engine":{{"cholesky_threshold":{threshold:e}}}}}"#
    );
    let spec = JobSpec::from_json(&json).expect("spec");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

/// **The factorization is of the space, and the encodings are over it.**
///
/// A four-orbital window has ten independent orbital pairs, so no
/// factorization of its tensor can have more than ten vectors; the AO
/// factorization of the same job has fifty-odd. The system register is the
/// space's, the factorization term is present and measured, and a tighter
/// threshold shrinks it.
#[test]
fn the_factorization_is_of_the_space() {
    let coarse = run(r#"{"electrons":4,"orbitals":4}"#, 1e-4);
    let resource = coarse.resource.as_ref().expect("resource");
    assert_eq!(resource.orbitals, 4);
    assert_eq!(resource.system_qubits, 8);
    assert!(
        !resource
            .budget_omits
            .iter()
            .any(|m| m.contains("factorization")),
        "the factorization term was computed: {:?}",
        resource.budget_omits
    );
    let names: Vec<&str> = resource
        .encodings
        .iter()
        .map(|e| e.encoding.as_str())
        .collect();
    assert_eq!(names, ["single-factorization", "double-factorization"]);
    for e in &resource.encodings {
        assert!(
            e.rank <= 4 * 5 / 2,
            "{}: rank {} for four orbitals",
            e.encoding,
            e.rank
        );
        assert!(e.logical_qubits > 8, "{}: {}", e.encoding, e.logical_qubits);
        assert_eq!(e.toffolis, e.toffolis_per_step * e.steps);
    }
    let ao_rank = coarse
        .factorization
        .as_ref()
        .map(|f| f.rank)
        .expect("the job's own factorization block");
    assert!(ao_rank > 10, "the AO factorization has {ao_rank} vectors");

    let tight = run(r#"{"electrons":4,"orbitals":4}"#, 1e-10);
    assert_ne!(tight.run.id, coarse.run.id, "the threshold is identity");
    let tight_resource = tight.resource.as_ref().expect("resource");
    assert!(tight_resource.encodings[0].rank >= resource.encodings[0].rank);
    // With every pair kept the reconstruction is exact and the precision
    // takes over as the dominant term, if anything else lets it.
    assert!(
        tight_resource.encodings[0].lambda >= resource.encodings[0].lambda - 1e-6,
        "λ_SF {} vs {}",
        tight_resource.encodings[0].lambda,
        resource.encodings[0].lambda
    );
}

/// The same holds for a space the run chose itself.
#[test]
fn an_entropy_space_is_factorized_too() {
    let result = run(r#"{"selection":"entropy"}"#, 1e-4);
    let resource = result.resource.as_ref().expect("resource");
    let m = resource.orbitals;
    assert!(m >= 2);
    for e in &resource.encodings {
        assert!(
            e.rank <= m * (m + 1) / 2,
            "{}: rank {} for {m} orbitals",
            e.encoding,
            e.rank
        );
    }
}

fn vector_job(space: &str, basis: &str, fock: &str, threshold: f64) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"RHF","basis":"{basis}"}},
        "task":{{"prop":"resource","active_space":{space}}},
        "engine":{{"fock":"{fock}","convergence":1e-11,"cholesky_threshold":{threshold:e}}}}}"#
    ))
    .expect("job")
}

/// The independent dense projection remains the numerical reference. DF
/// changes the SCF orbitals slightly; it is checked at that fitting scale,
/// while direct and dense reference the same exact Fock operator.
#[test]
fn all_selection_rules_reach_native_factorized_resource_estimates() {
    use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
    for space in [
        r#"{"electrons":4,"orbitals":4}"#,
        r#"{"selection":"natural","electrons":4,"orbitals":4}"#,
        r#"{"selection":"avas","atomic_orbitals":["O p"]}"#,
        r#"{"selection":"entropy"}"#,
    ] {
        let dense = workflow::execute(&Ctx::new(), &vector_job(space, "6-31G", "dense", 1e-10))
            .expect("dense");
        let a = dense.resource.as_ref().expect("dense resource");
        let sa = a.active_space.as_ref().expect("dense space");
        for fock in ["direct", "df"] {
            let result = workflow::execute(&Ctx::new(), &vector_job(space, "6-31G", fock, 1e-10))
                .expect("vector job");
            assert!(result.error.is_none(), "{fock} {space}: {:?}", result.error);
            let b = result.resource.as_ref().expect("vector resource");
            let sb = b.active_space.as_ref().expect("vector space");
            let tolerance = if fock == "direct" { 1e-7 } else { 5e-4 };
            assert_eq!(
                (sa.electrons, sa.orbitals, sa.core_orbitals),
                (sb.electrons, sb.orbitals, sb.core_orbitals)
            );
            assert_eq!(sa.selection, sb.selection);
            assert!(
                (a.lambda - b.lambda).abs() < tolerance * a.lambda.max(1.0),
                "{fock} {space}: lambda {} vs {}",
                a.lambda,
                b.lambda
            );
            assert!(
                (sa.core_energy - sb.core_energy).abs() < tolerance * sa.core_energy.abs().max(1.0),
                "core: {} vs {}",
                sa.core_energy,
                sb.core_energy
            );
            assert!(
                (sa.correlation_outside.unwrap() - sb.correlation_outside.unwrap()).abs()
                    < tolerance,
                "outside: {} vs {}",
                sa.correlation_outside.unwrap(),
                sb.correlation_outside.unwrap()
            );
            assert_eq!(sa.occupations.is_some(), sb.occupations.is_some());
            assert_eq!(sa.projections.is_some(), sb.projections.is_some());
            assert_eq!(sa.entropies.is_some(), sb.entropies.is_some());
            assert!(b.model.contains("never held"));
            assert!(b.model.contains("frozen-core constant"));
            assert_eq!(b.encodings.len(), 2);
            assert!(
                b.encodings
                    .iter()
                    .all(|e| e.rank <= b.orbitals * (b.orbitals + 1) / 2)
            );
            let budget = b.budget.as_ref().expect("structured quantum budget");
            let factor = budget
                .terms
                .iter()
                .find(|t| t.kind == TermKind::Factorization)
                .expect("factorization term");
            assert_eq!(factor.basis, ConfidenceBasis::Bound);
            assert!(
                factor
                    .source
                    .as_ref()
                    .expect("source")
                    .contains("active recompression")
            );
            let active = budget
                .terms
                .iter()
                .find(|t| t.kind == TermKind::ActiveSpace)
                .expect("active term");
            assert_eq!(active.basis, ConfidenceBasis::Heuristic);
            assert!((active.magnitude() - sb.correlation_outside.unwrap().abs()).abs() < 1e-14);
            let report = qemicore::common::report::markdown::render(&result).expect("report");
            assert!(report.contains("Prospective quantum-energy budget"));
            // Older resource documents remain readable without a budget field.
            let mut legacy = serde_json::to_value(b).expect("json");
            legacy.as_object_mut().expect("object").remove("budget");
            let restored: qemicore::common::schema::result::ResourceInfo =
                serde_json::from_value(legacy).expect("legacy resource");
            assert!(restored.budget.is_none());
        }
    }
}

#[test]
fn active_spaces_fit_below_the_ao_array_ceiling_and_tightening_shrinks_the_bound() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .expect("pool")
        .install(|| {
            use qemicore::common::schema::error_term::TermKind;
            let space = r#"{"electrons":4,"orbitals":4}"#;
            // Measured as the least ceiling each job runs under, in a pinned pool of
            // 16 workers so the quote does not depend on the machine or on
            // `RAYON_NUM_THREADS`. The packed AO array (0.36 MB) is smaller than the
            // factors, so what the dense job cannot fit is the evaluation that fills
            // it, the array plus one quartet kernel per worker: 2.37 MB. The direct
            // job never evaluates the array and needs 1.43 MB at either threshold
            // below, at any worker count. 1.75 MiB leaves about a fifth of the
            // ceiling on each side. (At 1e-8 the simultaneous AO/MO factors alone
            // need 2.18 MB, so the tighter threshold is 1e-6.)
            let ctx = Ctx::new().with_memory_limit(1792 << 10);
            let dense = workflow::execute(&ctx, &vector_job(space, "cc-pVDZ", "dense", 1e-6));
            let code = match dense {
                Err(error) => error.code().to_string(),
                Ok(result) => result.error.expect("dense must fail").code().to_string(),
            };
            assert_eq!(code, "MEM_EXCEEDED");
            let mut bounds = Vec::new();
            for threshold in [1e-4, 1e-6] {
                let result =
                    workflow::execute(&ctx, &vector_job(space, "cc-pVDZ", "direct", threshold))
                        .expect("direct below AO ceiling");
                assert!(result.error.is_none(), "{:?}", result.error);
                let resource = result.resource.expect("resource");
                assert_eq!(resource.orbitals, 4);
                bounds.push(
                    resource
                        .budget
                        .expect("budget")
                        .terms
                        .iter()
                        .find(|t| t.kind == TermKind::Factorization)
                        .expect("bound")
                        .magnitude(),
                );
                assert_eq!(
                    ctx.memory().used(),
                    0,
                    "factor reservations are released between jobs"
                );
            }
            assert!(bounds[1] < bounds[0], "{bounds:?}");
        });
}

/// Exact native diagonalization checks the combined bound, including a
/// deliberately discarded core integral and a rotated active recompression.
#[test]
fn the_combined_bound_covers_the_core_and_active_ground_state() {
    use qemicore_corr::{active, ao2mo};
    use qemicore_ints::cholesky;
    use qemicore_ops::{fock::ground_state_in_sector, jordan_wigner};
    use qemicore_resource::budget::factorization_bound;
    use qemicore_tensor::dense::Matrix;

    let ctx = Ctx::new();
    let mut eri = vec![0.0; 256];
    for (p, value) in [0.02, 0.3, 0.04, 0.2].into_iter().enumerate() {
        eri[((p * 4 + p) * 4 + p) * 4 + p] = value;
    }
    let mut h = Matrix::identity(4);
    for (p, value) in [-2.0, -0.8, 0.3, 0.9].into_iter().enumerate() {
        h.set(p, p, value);
    }
    let mut c = Matrix::identity(4);
    let (sin, cos) = 0.4_f64.sin_cos();
    c.set(2, 2, cos);
    c.set(3, 2, sin);
    c.set(2, 3, -sin);
    c.set(3, 3, cos);
    let space = active::window(2, 4, 2, 2).expect("space");
    let exact = active::hamiltonian(&ctx, &h, &eri, &c, &space).expect("exact projection");
    let energy = |one: &Matrix<f64>, two: &[f64], core: f64| {
        let op = jordan_wigner::hamiltonian(one, two).expect("operator");
        ground_state_in_sector(&ctx, &op, 2, 0)
            .expect("native exact diagonalization")
            .0
            + core
    };
    let exact_energy = energy(&exact.one_body, &exact.two_body, exact.core_energy);
    for threshold in [0.05, 1e-12] {
        let ao = cholesky::decompose(&ctx, &eri, 4, threshold).expect("AO factors");
        let vectors: Vec<_> = ao
            .vectors
            .chunks_exact(16)
            .map(|v| {
                let w = Matrix::from_col_major(4, 4, v.to_vec()).expect("matrix");
                c.transpose()
                    .matmul(&w)
                    .expect("left")
                    .matmul(&c)
                    .expect("right")
            })
            .collect();
        let projected = active::factorized::hamiltonian(
            &ctx,
            &ao2mo::one_electron(&h, &c).expect("one body"),
            &vectors,
            &space,
        )
        .expect("factor projection");
        let compressed = cholesky::decompose_vectors(&ctx, &projected.vectors, 2, threshold)
            .expect("active recompression");
        let active_bound =
            factorization_bound(&compressed.remaining_diagonal, &Matrix::identity(2));
        let bound =
            factorization_bound(&ao.remaining_diagonal, &c).magnitude() + active_bound.magnitude();
        let two: Vec<_> = (0..16)
            .map(|i| compressed.integral(i / 8, i / 4 % 2, i / 2 % 2, i % 2))
            .collect();
        let approx = energy(&projected.one_body, &two, projected.core_energy);
        assert!((approx - exact_energy).abs() <= bound + 1e-12);
        if threshold > 0.01 {
            assert!((projected.core_energy - exact.core_energy).abs() > 0.01);
            assert!((approx - exact_energy).abs() > 0.01);
            assert!(active_bound.magnitude() > 1e-4);
        } else {
            assert!((approx - exact_energy).abs() < 1e-12);
        }
    }
}

#[test]
fn factorized_active_results_are_thread_deterministic() {
    let spec = vector_job(r#"{"electrons":4,"orbitals":4}"#, "6-31G", "direct", 1e-8);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
                assert!(result.error.is_none(), "{:?}", result.error);
                serde_json::to_string(&result.resource.expect("resource")).expect("json")
            })
    };
    assert_eq!(run(1), run(3));
}
