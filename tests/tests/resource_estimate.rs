//! The resource-estimate wedge, end to end.
//!
//! "A user gives a molecule and target accuracy; Qemicore returns an optimized
//! second-quantized Hamiltonian and a full logical resource report." This is
//! that sentence as a test: `task.prop = "resource"` in, a `resource` block out,
//! through the library entry point.
//!
//! The chain is molecule → SCF → full MO integral transform → `λ` → query count
//! → surface-code distance → physical qubits and wall time, and — when the job
//! carried a factorization — the Toffoli count and logical qubits of each block
//! encoding built over it. Each link is exact, transcribed with its source, or
//! refuses; nothing in it is fitted.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

fn run(json: &str) -> CalcResult {
    let spec: JobSpec = JobSpec::from_json(json).expect("spec");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

const H2: &str = r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
                     "method":{"method":"RHF","basis":"STO-3G"},
                     "task":{"prop":"resource"}}"#;

/// The retained rotations are a usable operator, not merely a source of cost
/// counts: native water integrals and their RHF density survive two levels of
/// factorization and a direct spectral J/K contraction.
#[test]
fn reusable_double_factorization_contracts_native_water_deterministically() {
    use qemicore_basis::BasisSet;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening, cholesky, two_electron};
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_resource::encoding::{DoubleFactorized, double_factorize};
    use qemicore_scf::rhf::{self, ScfSettings};
    use qemicore_tensor::dense::Matrix;

    let ctx = Ctx::new();
    let mol = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).unwrap(),
            Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let engine = MdEngine::new();
    let n = basis.n_functions();
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .unwrap();
    let cd = cholesky::decompose(&ctx, &eri, n, 1e-12).unwrap();
    let vectors: Vec<_> = (0..cd.rank)
        .map(|l| {
            let mut w = Matrix::zeros(n, n);
            for p in 0..n {
                for q in 0..n {
                    w.set(p, q, cd.vectors[l * n * n + p * n + q]);
                }
            }
            w
        })
        .collect();
    let (dense_j, dense_k) = two_electron::build_jk(&ctx, &scf.density, &eri).unwrap();
    let mut previous: Option<Vec<u64>> = None;
    for threads in [1, 2, 4] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let spectral = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
                let (j, k) = spectral.coulomb_exchange(&ctx, &scf.density).unwrap();
                assert_spectral_values(j.as_slice(), dense_j.as_slice(), 1e-10);
                assert_spectral_values(k.as_slice(), dense_k.as_slice(), 1e-10);
                let mut bits: Vec<_> = j
                    .as_slice()
                    .iter()
                    .chain(k.as_slice())
                    .map(|x| x.to_bits())
                    .collect();
                for u in spectral.rotations() {
                    bits.extend(u.as_slice().iter().map(|x| x.to_bits()));
                }
                for f in &spectral.summary().eigenvalues {
                    bits.extend(f.iter().map(|x| x.to_bits()));
                }
                bits
            });
        if let Some(ref previous) = previous {
            assert_eq!(&bits, previous);
        }
        previous = Some(bits);
    }
    // Test a genuinely truncated operator against an independent dense builder
    // on its reconstruction, not against the untruncated molecular Hamiltonian.
    let spectral = DoubleFactorized::from_vectors(&ctx, &vectors, 0.01).unwrap();
    assert_eq!(
        spectral.summary(),
        &double_factorize(&ctx, &vectors, 0.01).unwrap()
    );
    assert!(
        spectral.summary().eigenvectors
            < double_factorize(&ctx, &vectors, 0.0).unwrap().eigenvectors
    );
    let rebuilt: Vec<_> = (0..cd.rank)
        .map(|l| spectral.reconstruct_factor(&ctx, l).unwrap())
        .collect();
    let mut truncated = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    truncated[((p * n + q) * n + r) * n + s] =
                        rebuilt.iter().map(|w| w.get(p, q) * w.get(r, s)).sum();
                }
            }
        }
    }
    let (expected_j, expected_k) = two_electron::build_jk(&ctx, &scf.density, &truncated).unwrap();
    let (j, k) = spectral.coulomb_exchange(&ctx, &scf.density).unwrap();
    assert_spectral_values(j.as_slice(), expected_j.as_slice(), 1e-11);
    assert_spectral_values(k.as_slice(), expected_k.as_slice(), 1e-11);
}

fn assert_spectral_values(got: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(got.len(), expected.len());
    for (got, expected) in got.iter().zip(expected) {
        assert!((got - expected).abs() < tolerance);
    }
}

fn encoding_job(bits: Option<(u32, u32)>, fock: &str, active: bool) -> JobSpec {
    let mut doc: serde_json::Value = serde_json::from_str(WATER_FACTORIZED).unwrap();
    doc["method"]["basis"] = serde_json::json!("STO-3G");
    doc["engine"]["fock"] = serde_json::json!(fock);
    if let Some((coefficient_bits, rotation_bits)) = bits {
        doc["task"]["encoding"] = serde_json::json!({"coefficient_bits": coefficient_bits, "rotation_bits": rotation_bits});
    }
    if active {
        doc["task"]["active_space"] =
            serde_json::json!({"electrons":4,"orbitals":4,"selection":"window"});
    }
    JobSpec::from_json(&doc.to_string()).unwrap()
}

fn assert_encoding_costs(result: &CalcResult, coefficient_bits: u32, rotation_bits: u32) {
    use qemicore_resource::encoding::{
        BlockEncoding, DoubleFactorization, FINITE_PRECISION_OMISSION, Inputs, SingleFactorization,
    };
    let r = result.resource.as_ref().expect("resource");
    assert_eq!(r.encodings.len(), 2, "{:?}", result.error);
    for e in &r.encodings {
        let inputs = Inputs {
            spin_orbitals: 2 * r.orbitals,
            lambda: e.lambda,
            precision: r.precision,
            coefficient_bits,
        };
        let cost = if let Some(eigenvectors) = e.eigenvectors {
            assert_eq!(e.rotation_bits, Some(rotation_bits));
            DoubleFactorization {
                rank: e.rank,
                eigenvectors,
                rotation_bits,
            }
            .cost(&inputs)
            .unwrap()
        } else {
            assert!(e.rotation_bits.is_none());
            SingleFactorization { rank: e.rank }.cost(&inputs).unwrap()
        };
        assert_eq!(e.coefficient_bits, Some(coefficient_bits));
        assert_eq!(e.preparation_rotation_bits, Some(cost.rotation_bits));
        assert_eq!(e.toffolis_per_step, cost.toffolis_per_step);
        assert_eq!(e.toffolis, cost.toffolis);
        assert_eq!(e.logical_qubits, cost.logical_qubits);
        assert_eq!(e.steps, cost.steps);
        let omission = if e.encoding == "single-factorization" {
            qemicore_resource::encoding::sf_precision::OMISSION
        } else {
            qemicore_resource::encoding::df_precision::OMISSION
        };
        assert!(e.model.contains(omission));
    }
    assert!(
        r.budget_omits
            .iter()
            .any(|s| s == FINITE_PRECISION_OMISSION)
    );
}

#[test]
fn encoding_job_controls_change_costs_not_the_hamiltonian_or_qpe_target() {
    let ctx = Ctx::new();
    let default = workflow::execute(&ctx, &encoding_job(None, "dense", false)).unwrap();
    assert_encoding_costs(&default, 10, 16);
    for (coefficient_bits, rotation_bits) in [(14, 16), (10, 24), (14, 24)] {
        let spec = encoding_job(Some((coefficient_bits, rotation_bits)), "dense", false);
        let result = workflow::execute(&ctx, &spec).unwrap();
        assert_encoding_costs(&result, coefficient_bits, rotation_bits);
        let a = default.resource.as_ref().unwrap();
        let b = result.resource.as_ref().unwrap();
        assert_eq!(a.lambda.to_bits(), b.lambda.to_bits());
        assert_eq!(a.precision.to_bits(), b.precision.to_bits());
        assert_eq!(a.queries.to_bits(), b.queries.to_bits());
        assert_eq!(a.budget, b.budget);
        assert_eq!(default.energy, result.energy);
        assert_ne!(default.run.id, result.run.id);
        for (old, new) in a.encodings.iter().zip(&b.encodings) {
            assert_eq!(old.lambda.to_bits(), new.lambda.to_bits());
            assert_eq!(old.rank, new.rank);
            assert_eq!(old.eigenvectors, new.eigenvectors);
            assert_eq!(old.steps, new.steps);
        }
        if coefficient_bits == 10 {
            assert_eq!(
                a.encodings[0], b.encodings[0],
                "DF angle bits must not change SF"
            );
        }
        assert_ne!(
            a.encodings[1].toffolis_per_step,
            b.encodings[1].toffolis_per_step
        );
        let planned = workflow::plan(&spec, 1 << 30).unwrap();
        assert_eq!(planned.run_id, result.run.id);
        let bits = planned.spec.task.encoding.unwrap();
        assert_eq!(bits.coefficient_bits, Some(coefficient_bits));
        assert_eq!(bits.rotation_bits, Some(rotation_bits));
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn encoding_widths_reach_dense_direct_fitted_and_active_space_paths() {
    let ctx = Ctx::new();
    for fock in ["dense", "direct", "df"] {
        for active in [false, true] {
            let spec = encoding_job(Some((12, 20)), fock, active);
            let result = workflow::execute(&ctx, &spec).unwrap();
            assert_encoding_costs(&result, 12, 20);
            let r = result.resource.as_ref().unwrap();
            assert_eq!(r.active_space.is_some(), active);
            if active {
                assert_eq!(r.orbitals, 4);
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn encoding_precision_cache_keys_reuse_defaults_and_separate_changes() {
    use workflow::store::{CacheKey, SqliteStore, execute_cached};
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().unwrap();
    let sparse = encoding_job(None, "dense", false);
    let explicit = encoding_job(Some((10, 16)), "dense", false);
    assert_eq!(
        CacheKey::of(&sparse).unwrap(),
        CacheKey::of(&explicit).unwrap()
    );
    let first = execute_cached(&ctx, &sparse, Some(&mut store)).unwrap();
    assert!(!first.run.cached);
    let hit = execute_cached(&ctx, &explicit, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.resource, first.resource);
    let changed = encoding_job(Some((12, 20)), "dense", false);
    assert_ne!(
        CacheKey::of(&sparse).unwrap(),
        CacheKey::of(&changed).unwrap()
    );
    let miss = execute_cached(&ctx, &changed, Some(&mut store)).unwrap();
    assert!(!miss.run.cached);
    assert_encoding_costs(&miss, 12, 20);
    assert_eq!(store.len().unwrap(), 2);
}

#[test]
fn encoding_precision_metadata_round_trips_and_old_results_remain_readable() {
    use qemicore::common::schema::result::EncodingInfo;
    let spec = encoding_job(Some((12, 20)), "dense", false);
    let toml = spec.to_toml().unwrap();
    assert_eq!(JobSpec::from_toml(&toml).unwrap(), spec);
    let result = workflow::execute(&Ctx::new(), &spec).unwrap();
    let wire = serde_json::to_string(&result).unwrap();
    let back: CalcResult = serde_json::from_str(&wire).unwrap();
    assert_eq!(back.resource, result.resource);
    let report = qemicore::common::report::markdown::render(&result).unwrap();
    assert!(report.contains("aleph = 12"));
    assert!(report.contains("beta = 20"));
    assert!(report.contains("encoding/synthesis energy errors are not bounded"));
    for e in &result.resource.as_ref().unwrap().encodings {
        let mut legacy = serde_json::to_value(e).unwrap();
        for field in [
            "coefficient_bits",
            "rotation_bits",
            "preparation_rotation_bits",
        ] {
            legacy.as_object_mut().unwrap().remove(field);
        }
        legacy["future_metadata"] = serde_json::json!("ignored");
        let decoded: EncodingInfo = serde_json::from_value(legacy).unwrap();
        assert!(decoded.coefficient_bits.is_none());
        assert!(decoded.rotation_bits.is_none());
        assert!(decoded.preparation_rotation_bits.is_none());
        assert_eq!(decoded.toffolis, e.toffolis);
    }
}

/// **The wedge produces a report.**
#[test]
fn a_resource_job_returns_an_estimate() {
    let result = run(H2);
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let resource = result.resource.as_ref().expect("a resource block");

    assert_eq!(resource.orbitals, 2, "H2/STO-3G has two spatial orbitals");
    assert_eq!(
        resource.system_qubits, 4,
        "one qubit per spin orbital, two per spatial one"
    );
    assert!(resource.queries > 0.0);
    assert!(resource.code_distance >= 3 && resource.code_distance % 2 == 1);
    assert!(resource.physical_qubits >= resource.system_qubits);
    assert!(resource.seconds > 0.0);
}

/// **λ agrees with the textbook H₂/STO-3G integrals.**
///
/// The one place in this chain where an external number is available without a
/// reference implementation. H₂/STO-3G at 0.74 Å has `h₁₁ ≈ −1.25` and
/// `h₂₂ ≈ −0.48` in the MO basis, so the one-body one-norm is
/// `2 × (1.25 + 0.48) ≈ 3.46`. The two-body integrals are near `0.67`, `0.70`,
/// `0.66` and `0.18`, summing over all sixteen to about `3.4`, so the two-body
/// contribution is about `6.8`.
///
/// Loose tolerances on purpose: these are quoted to two or three figures in
/// every textbook treatment of H₂, and a test tight enough to need more would be
/// pinning this implementation rather than checking it against the literature.
/// It catches what matters — a factor of two in the spin convention, or a
/// one-body/two-body swap, both of which are the mistakes this module can make.
#[test]
fn lambda_matches_the_textbook_h2_integrals() {
    let resource = run(H2).resource.expect("resource");
    assert!(
        (resource.lambda_one_body - 3.46).abs() < 0.05,
        "one-body one-norm {} is not 2 x (|h11| + |h22|) ~ 3.46",
        resource.lambda_one_body
    );
    assert!(
        (resource.lambda_two_body - 6.85).abs() < 0.10,
        "two-body one-norm {} is not ~6.85",
        resource.lambda_two_body
    );
    assert!(
        (resource.lambda - (resource.lambda_one_body + resource.lambda_two_body)).abs() < 1e-12,
        "the total must be the sum of its parts"
    );
}

/// Queries scale as `π·λ/(2ε)`: halving the precision doubles them.
#[test]
fn queries_scale_inversely_with_the_requested_precision() {
    let coarse = run(H2).resource.expect("resource");
    let fine = run(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"resource","precision":0.0008}}"#)
    .resource
    .expect("resource");

    assert!((coarse.precision / fine.precision - 2.0).abs() < 1e-9);
    assert!(
        (fine.queries / coarse.queries - 2.0).abs() < 1e-9,
        "halving epsilon must double the queries: {} vs {}",
        fine.queries,
        coarse.queries
    );
    // λ is a property of the Hamiltonian and must not move with the precision.
    assert!((coarse.lambda - fine.lambda).abs() < 1e-12);
}

/// **Every estimate names the terms its budget omits.**
///
/// The error-budget point. An estimate whose interval silently excludes the
/// active-space term reads as complete and is not, and the active-space term is
/// usually the largest one in a real calculation.
#[test]
fn the_estimate_states_what_its_budget_omits() {
    let resource = run(H2).resource.expect("resource");
    assert!(
        resource
            .budget_omits
            .iter()
            .any(|m| m.contains("active-space")),
        "{:?}",
        resource.budget_omits
    );
    assert!(
        resource
            .budget_omits
            .iter()
            .any(|m| m.contains("usually the dominant term")),
        "the omission must say how much it matters, not merely that it exists"
    );
    // The model string carries the exclusions that are not error terms at all.
    assert!(
        resource
            .model
            .contains("Magic-state factories are NOT included"),
        "{}",
        resource.model
    );
}

/// **The dominance flag is the decision the estimate exists to support.**
///
/// With no factorization and a millihartree target, precision dominates: the
/// money is well spent. With a coarse Cholesky threshold and a microhartree
/// target, it does not — and that flag says buying more precision is wasted
/// until the factorization rank improves.
#[test]
fn a_coarse_factorization_takes_dominance_from_the_precision() {
    let plain = run(H2).resource.expect("resource");
    assert!(
        plain.precision_is_dominant,
        "with no other term, the precision must dominate"
    );

    let factorized = run(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"resource","precision":1e-6},
            "engine":{"cholesky_threshold":0.01}}"#)
    .resource
    .expect("resource");

    assert!(
        !factorized.precision_is_dominant,
        "a coarse factorization against a microhartree target must outweigh it"
    );
    assert!(
        !factorized
            .budget_omits
            .iter()
            .any(|m| m.contains("factorization rank")),
        "the factorization term was computed, so it must not be listed as missing"
    );
}

/// A precision on a job that is not a resource estimate is refused.
///
/// The resolve-then-hash rule: a setting is materialized only for the jobs it
/// applies to, so one supplied where it means nothing is a mistake worth naming
/// rather than a value to ignore.
#[test]
fn a_precision_on_a_non_resource_job_is_refused() {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"energy","precision":0.001}}"#,
    )
    .expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("resource"), "{error}");
}

/// **The precision does not reach a job that has no resource estimate.**
///
/// The other half of the same rule, and the one that would fork every recorded
/// run id if it were wrong: an energy job's canonical document must not acquire
/// a precision field, because a number that changes nothing must not change the
/// identity of the calculation.
#[test]
fn an_energy_job_keeps_its_run_id_when_the_precision_default_changes() {
    let energy = run(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
                         "method":{"method":"RHF","basis":"STO-3G"}}"#);
    let resource = run(H2);
    assert_ne!(
        energy.run.id, resource.run.id,
        "an energy job and a resource job are different calculations"
    );

    // Two resource jobs at different precisions are also different calculations,
    // because the precision sets the answer.
    let finer = run(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"resource","precision":0.0008}}"#);
    assert_ne!(resource.run.id, finer.run.id);

    // ...and asking for the default explicitly is the same calculation as
    // leaving it out, which is what resolution is for.
    let explicit = run(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"resource","precision":0.0016}}"#);
    assert_eq!(
        resource.run.id, explicit.run.id,
        "the compiled default spelled out is the same job"
    );
}

/// An open-shell reference is refused rather than given the closed-shell answer.
///
/// λ is assembled here over spatial orbitals carrying two spin orbitals each,
/// which is the restricted case. A UHF reference has two coefficient matrices;
/// running it through this path would produce a number under a label it does not
/// belong to, which is the failure mode this codebase exists to avoid.
#[test]
fn an_open_shell_resource_estimate_is_refused() {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\n","mult":2},
            "method":{"method":"UHF","basis":"STO-3G"},
            "task":{"prop":"resource"}}"#,
    )
    .expect("spec");
    // Returned as a *result* with `status: fail`, not as an `Err`. The two
    // refusals in this file take different routes and that is the contract, not
    // an inconsistency: a precision on an energy job is caught during
    // resolution, before a run id exists, so there is nothing to write a result
    // file about. This one is caught after, so the engine contract requires a result document
    // carrying the structured error — a GUI must get a file either way.
    let result = workflow::execute(&Ctx::new(), &spec).expect("a refusal after the id is a result");
    assert_eq!(result.status, Status::Fail);
    let error = result.error.as_ref().expect("the structured error");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("spin-orbital"),
        "the refusal must name what closes it: {error}"
    );
    assert!(
        result.resource.is_none(),
        "a refused estimate emits nothing"
    );
}

const WATER_FACTORIZED: &str = r#"{"mol":{"geom":"O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"},
     "method":{"method":"RHF","basis":"STO-3G"},
     "task":{"prop":"resource"},
     "engine":{"cholesky_threshold":1e-8}}"#;

/// **A factorized estimate carries both encodings, each with its own λ.**
///
/// The published tables report Toffolis for a named circuit over a named
/// factorization, and that is what the `encodings` block is. Held here: both
/// circuits appear; each one-norm is the corrected operator's and not the
/// plain `λ`; the double factorization's `λ` is below the single's, which is
/// the whole reason the second factorization exists; each Toffoli count is its
/// step cost times its steps, and its steps are `⌈π·λ/(2ε)⌉` at its own `λ`;
/// the logical register set is larger than the system register; and the
/// physical numbers follow from the Toffoli count under the same code.
#[test]
fn a_factorized_estimate_carries_both_encodings() {
    let result = run(WATER_FACTORIZED);
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let resource = result.resource.as_ref().expect("resource");
    let names: Vec<&str> = resource
        .encodings
        .iter()
        .map(|e| e.encoding.as_str())
        .collect();
    assert_eq!(names, ["single-factorization", "double-factorization"]);

    let single = &resource.encodings[0];
    let double = &resource.encodings[1];
    assert_eq!(
        single.rank,
        7 * 8 / 2,
        "STO-3G water: every product pair at 1e-8"
    );
    assert!(single.eigenvectors.is_none());
    assert!(double.eigenvectors.is_some_and(|xi| xi > 0));
    assert!(double.rank <= single.rank);

    for e in &resource.encodings {
        assert!(
            e.lambda > 0.0 && e.lambda < resource.lambda,
            "{}: {}",
            e.encoding,
            e.lambda
        );
        assert!((e.lambda - (e.lambda_one_body + e.lambda_two_body)).abs() < 1e-9);
        assert_eq!(e.toffolis, e.toffolis_per_step * e.steps, "{}", e.encoding);
        let expected_steps = (std::f64::consts::PI * e.lambda / (2.0 * resource.precision)).ceil();
        assert!(
            (e.steps as f64 - expected_steps).abs() < 0.5,
            "{}",
            e.encoding
        );
        assert!(e.logical_qubits > resource.system_qubits, "{}", e.encoding);
        assert!(e.code_distance >= 3 && e.code_distance % 2 == 1);
        assert!(e.physical_qubits >= e.logical_qubits);
        assert!(e.seconds > 0.0);
        assert!(e.model.contains("Lee et al. 2021"), "{}", e.model);
        assert!(e.model.contains("surface code"), "{}", e.model);
    }
    assert!(
        double.lambda < single.lambda,
        "λ_DF {} must be below λ_SF {}",
        double.lambda,
        single.lambda
    );
}

/// Without a factorization there is nothing to build a circuit over, and the
/// block says so by being empty rather than by carrying a cost over a
/// factorization nobody computed.
#[test]
fn an_unfactorized_estimate_has_no_encodings() {
    let resource = run(H2).resource.expect("resource");
    assert!(resource.encodings.is_empty());
}

/// The encodings survive the wire: a result written and read back is the
/// result, and the report renders the table.
#[test]
fn the_encodings_round_trip_and_render() {
    let result = run(WATER_FACTORIZED);
    let json = serde_json::to_string(&result).expect("serialize");
    let back: CalcResult = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back.resource, result.resource);

    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("## Resource estimate"), "{report}");
    assert!(report.contains("| single-factorization |"), "{report}");
    assert!(report.contains("| double-factorization |"), "{report}");
    assert!(report.contains("Toffolis/step"), "{report}");
}

/// A precision tightened by ten multiplies every Toffoli count by ten, to the
/// ceiling, and leaves every step cost alone: the circuit does not know `ε`.
#[test]
fn toffolis_scale_with_the_precision_and_step_costs_do_not() {
    let loose = run(WATER_FACTORIZED).resource.expect("resource");
    let tight = run(
        r#"{"mol":{"geom":"O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"},
     "method":{"method":"RHF","basis":"STO-3G"},
     "task":{"prop":"resource","precision":1.6e-4},
     "engine":{"cholesky_threshold":1e-8}}"#,
    )
    .resource
    .expect("resource");
    for (a, b) in loose.encodings.iter().zip(&tight.encodings) {
        assert_eq!(a.encoding, b.encoding);
        assert_eq!(a.toffolis_per_step, b.toffolis_per_step, "{}", a.encoding);
        assert!((a.lambda - b.lambda).abs() < 1e-12);
        assert!(
            b.steps.abs_diff(10 * a.steps) <= 10,
            "{}: {} vs {}",
            a.encoding,
            b.steps,
            a.steps
        );
    }
}
