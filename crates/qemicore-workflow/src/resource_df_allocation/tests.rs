//! Component fixtures exercise a DF-free reference independently of SCF thresholds.
use super::*;
use qemicore_common::schema::{error_term::Budget, job::JobSpec};

fn matrices() -> (Matrix<f64>, Matrix<f64>, Vec<Matrix<f64>>) {
    (
        Matrix::from_col_major(2, 2, vec![-1.0, 0.0, 0.0, -1.0]).unwrap(),
        Matrix::from_col_major(2, 2, vec![0.5, 0.0, 0.0, 0.5]).unwrap(),
        vec![Matrix::identity(2)],
    )
}

fn projected() -> Projected {
    Projected {
        budget: Budget {
            terms: vec![qemicore_resource::budget::qpe_precision(0.001)],
            ..Budget::default()
        },
        missing: Vec::new(),
    }
}

fn request(thresholds: Vec<Energy>) -> DfAllocationSpec {
    DfAllocationSpec {
        algorithm_target_ha: Energy::hartree(100.0),
        thresholds_ha: thresholds,
        min_bits: Some(1),
        max_bits: Some(4),
        min_rotation_bits: None,
        max_rotation_bits: None,
        uniform_preparation: None,
    }
}

#[test]
fn preparation_search_creates_absent_df_and_cache_history_admits_memory() {
    use qemicore_common::schema::uniform_preparation::Window;
    let ctx = Ctx::new();
    let (h, t, vectors) = matrices();
    let projected = projected();
    let bits = encoding::PrecisionSettings::default();
    let mut rows = crate::execute::sf_df_encoding_costs(
        &ctx,
        &vectors,
        (&h, &t, 0.7, -0.2),
        10.0,
        0.001,
        bits,
        &projected,
    )
    .unwrap();
    assert_eq!(rows.len(), 1);
    crate::resource_precision::attach(&ctx, &mut rows[0], &t, &vectors, bits.coefficient_bits)
        .unwrap();
    let sf = rows[0].clone();
    let mut search = request(vec![
        Energy::hartree(0.0),
        Energy::hartree(0.01),
        Energy::hartree(10.0),
    ]);
    search.max_bits = Some(64);
    search.min_rotation_bits = Some(3);
    search.max_rotation_bits = Some(6);
    search.uniform_preparation = Some(Window {
        min_root_bits: 3,
        max_root_bits: 4,
        min_conditional_bits: 3,
        max_conditional_bits: 4,
    });
    let a = apply(
        &ctx,
        &mut rows,
        &Request {
            vectors: &vectors,
            operators: (&h, &t, 0.7, -0.2),
            bits,
            projected: &projected,
            search: &search,
        },
    )
    .unwrap();
    crate::resource_rotation::apply(&ctx, &mut rows, &t, &vectors, 10.0, Some(&a)).unwrap();
    apply_preparation(&ctx, &mut rows, 2, Some(&a)).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], sf);
    assert!(a.selected.is_some());
    assert_eq!(a.candidates.len(), 3072);
    // Only metadata/cache arithmetic is tested with this synthetic Hamiltonian.
    // Full replay has separate molecular tests and must not equate this with H2.
    let mut spec = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{}}}"#).unwrap();
    let mut result = crate::execute(&ctx, &spec).unwrap();
    let resource = result.resource.as_mut().unwrap();
    resource.encodings = rows;
    resource.budget = Some(projected.budget);
    resource.budget_omits = projected.missing.iter().map(|s| (*s).to_string()).collect();
    resource.df_allocation = Some(a);
    spec.task.encoding.as_mut().unwrap().df_allocation = Some(search);
    assert!(current(&ctx, &result, &spec));
    assert_eq!(ctx.memory().used(), 0);
    let limited = Ctx::new().with_memory_limit(3072 * 1024 - 1);
    assert!(!current(&limited, &result, &spec));
    assert_eq!(limited.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(!current(&ctx, &result, &spec));
}

#[test]
fn selected_df_can_be_created_without_a_reference_df_row_and_restores_its_own_offset() {
    let ctx = Ctx::new();
    let (h, t, vectors) = matrices();
    let projected = projected();
    let bits = encoding::PrecisionSettings::default();
    let operators = (&h, &t, 0.7, -0.2);
    let mut rows = crate::execute::sf_df_encoding_costs(
        &ctx, &vectors, operators, 10.0, 0.001, bits, &projected,
    )
    .unwrap();
    assert_eq!(rows.len(), 1);
    let sf = rows[0].clone();
    let info = apply(
        &ctx,
        &mut rows,
        &Request {
            vectors: &vectors,
            operators,
            bits,
            projected: &projected,
            search: &request(vec![Energy::hartree(0.0)]),
        },
    )
    .unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], sf);
    let chosen = &info.candidates[info.selected.unwrap()];
    let errors =
        qemicore_resource::budget::encoding_errors(&ctx, &h, &t, &vectors, chosen.threshold)
            .unwrap();
    let expected = encoding::energy_offsets(
        &ctx,
        &t,
        &vectors,
        &errors.double,
        Energy::hartree(0.7),
        Energy::hartree(-0.2),
    )
    .unwrap();
    assert_eq!(rows[1].energy_offset, Some(expected[1].clone()));
    let empty = qemicore_resource::budget::encoding_errors(&ctx, &h, &t, &vectors, 10.0).unwrap();
    let old = encoding::energy_offsets(
        &ctx,
        &t,
        &vectors,
        &empty.double,
        Energy::hartree(0.7),
        Energy::hartree(-0.2),
    )
    .unwrap();
    assert_ne!(rows[1].energy_offset, Some(old[1].clone()));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_failed_search_keeps_the_absent_df_reference_and_all_candidate_records() {
    use qemicore_common::schema::uniform_preparation::Window;
    let ctx = Ctx::new();
    let (h, t, vectors) = matrices();
    let projected = projected();
    let bits = encoding::PrecisionSettings::default();
    let operators = (&h, &t, 0.0, 0.0);
    let baseline = crate::execute::sf_df_encoding_costs(
        &ctx, &vectors, operators, 10.0, 0.001, bits, &projected,
    )
    .unwrap();
    assert_eq!(baseline.len(), 1);
    for preparation in [false, true] {
        let mut rows = baseline.clone();
        let mut search = request(vec![Energy::hartree(10.0)]);
        if preparation {
            search.min_rotation_bits = Some(3);
            search.max_rotation_bits = Some(4);
            search.uniform_preparation = Some(Window {
                min_root_bits: 3,
                max_root_bits: 4,
                min_conditional_bits: 3,
                max_conditional_bits: 4,
            });
        }
        let info = apply(
            &ctx,
            &mut rows,
            &Request {
                vectors: &vectors,
                operators,
                bits,
                projected: &projected,
                search: &search,
            },
        )
        .unwrap();
        if preparation {
            crate::resource_rotation::apply(&ctx, &mut rows, &t, &vectors, 10.0, Some(&info))
                .unwrap();
            apply_preparation(&ctx, &mut rows, 2, Some(&info)).unwrap();
        }
        assert_eq!(rows, baseline);
        assert!(info.selected.is_none());
        assert_eq!(info.candidates.len(), if preparation { 32 } else { 4 });
        for c in &info.candidates {
            assert_eq!(c.outcome, "no_retained_factors");
            assert!(c.non_qpe_bound.is_none() && c.qpe_precision.is_none() && c.counts.is_none());
            assert!(c.rotation_bound.is_none());
            assert_eq!(c.uniform_preparation.is_some(), preparation);
            assert!(c.uniform_preparation.is_none_or(|p| p.bound.is_none()));
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn large_history_cache_checks_account_for_memory_and_cancellation() {
    let mut spec=JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{}}}"#).unwrap();
    let ctx = Ctx::new();
    let mut result = crate::execute(&ctx, &spec).unwrap();
    let (h, t, vectors) = matrices();
    let projected = projected();
    let bits = encoding::PrecisionSettings::default();
    let operators = (&h, &t, 0.0, 0.0);
    let mut controls = request(
        (0..65)
            .map(|i| Energy::hartree(10.0 + f64::from(i)))
            .collect(),
    );
    controls.max_bits = Some(64);
    let r = result.resource.as_mut().unwrap();
    // Synthetic component metadata, not a claim about H2's physical factors.
    r.budget = Some(projected.budget.clone());
    r.encodings = crate::execute::sf_df_encoding_costs(
        &ctx, &vectors, operators, 10.0, 0.001, bits, &projected,
    )
    .unwrap();
    r.df_allocation = Some(
        apply(
            &ctx,
            &mut r.encodings,
            &Request {
                vectors: &vectors,
                operators,
                bits,
                projected: &projected,
                search: &controls,
            },
        )
        .unwrap(),
    );
    spec.task.encoding.as_mut().unwrap().df_allocation = Some(controls);
    assert!(current(&ctx, &result, &spec));
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(65 * 64 * 512 - 1);
    assert!(!current(&short, &result, &spec));
    assert_eq!(short.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(!current(&ctx, &result, &spec));
}
