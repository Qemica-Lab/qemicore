use super::*;
use qemicore_common::schema::{error_term::Budget, thc_precision::Label};
use qemicore_resource::{encoding::PrecisionSettings, thc};
use qemicore_tensor::dense::Matrix;

fn fixture(ctx: &Ctx, width: u32) -> EncodingInfo {
    let h = Matrix::from_col_major(2, 2, vec![-0.8, 0.1, 0.1, -0.2]).unwrap();
    let w = Matrix::from_col_major(2, 2, vec![0.2, 0.1, 0.1, -0.1]).unwrap();
    let fit = thc::fit_thc(
        ctx,
        &[w],
        &Matrix::from_col_major(2, 2, vec![1.0, 0.0, 0.6, 0.8]).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let bits = PrecisionSettings {
        coefficient_bits: width,
        rotation_bits: width,
    };
    let a = native::analyze(ctx, &h, &fit, 0.001, bits, width).unwrap();
    let c = &a.reference.coefficients;
    let mut row =
        crate::execute::encoding_cost_info(&a.cost, c.lambda, 2, None, Budget::new(), bits);
    row.rotation_bits = Some(width);
    super::super::precision::attach(ctx, &mut row, c).unwrap();
    super::super::rotation::attach(ctx, &mut row, &a.reference).unwrap();
    attach(ctx, &mut row, &a).unwrap();
    row
}
fn spec(width: u32) -> JobSpec {
    JobSpec::from_json(&format!(r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},"method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"prop":"resource","encoding":{{"thc_preparation_bits":{width},"coefficient_bits":{width},"rotation_bits":{width}}}}}}}"#)).unwrap()
}

#[test]
fn complete_preparation_wire_replays_three_models_including_full_width() {
    let ctx = Ctx::new();
    for width in [3, 7, 64] {
        let row = fixture(&ctx, width);
        assert!(super::super::precision::current(&ctx, &row, 2));
        assert!(super::super::rotation::current(&ctx, &row, 2, &spec(width)));
        assert!(current(&ctx, &row, 2, 0.001, &spec(width)));
        let wire = serde_json::to_string(&row).unwrap();
        let restored: EncodingInfo = serde_json::from_str(&wire).unwrap();
        assert!(current(&ctx, &restored, 2, 0.001, &spec(width)));
        assert_eq!(row, restored);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rehashed_preparation_mutations_fail_native_bitwise_replay() {
    let ctx = Ctx::new();
    let original = fixture(&ctx, 7);
    for variant in 0..23 {
        let mut row = original.clone();
        let p = row.thc_preparation.as_mut().unwrap();
        match variant {
            0 => p.register.numerator = "09".into(),
            1 => p.register.ideal_angle += 0.1,
            2 => p.register.encoded_angle += 0.1,
            3 => p.register.good_amplitudes[0] += 0.1,
            4 => p.register.bad_amplitudes[0] += 0.1,
            5 => p.register.bad_amplitudes[1] = -0.0,
            6 => p.register.failure_probability += 0.1,
            7 => p.register.raw_success_probability += 0.1,
            8 => p.register.normalization_residual += 0.1,
            9 => p.register.exact_target_reachable = false,
            10 => p.register.register_bits += 1,
            11 => p.register.entries += 1,
            12 => p.register.rank += 1,
            13 => p.register.orbitals += 1,
            14 => p.success_probability += 0.1,
            15 => p.failure_identity += 0.1,
            16 => p.coefficient_bound += 0.1,
            17 => p.rotation_bound += 0.1,
            18 => p.preparation_bound += 0.1,
            19 => p.combined_bound += 0.1,
            20 => p.branches[0].label = Label::OneBody { orbital: 999 },
            21 => p.branches[0].finite_weight += 0.1,
            _ => p.branches[0].success_weight += 0.1,
        }
        p.witness_hash = binding(
            p,
            &row.thc_coefficient_precision.as_ref().unwrap().witness_hash,
            &row.thc_rotation_precision.as_ref().unwrap().witness_hash,
        )
        .unwrap();
        assert!(
            !current(&ctx, &row, 2, 0.001, &spec(7)),
            "mutation {variant}"
        );
    }
}

#[test]
fn preparation_cache_checks_costs_budgets_widths_and_retained_memory() {
    let ctx = Ctx::new();
    let original = fixture(&ctx, 7);
    let bytes = native::workspace_bytes(2, 2).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(current(&exact, &original, 2, 0.001, &spec(7)));
    assert_eq!(exact.memory().used(), 0);
    assert!(!current(
        &Ctx::new().with_memory_limit(bytes - 1),
        &original,
        2,
        0.001,
        &spec(7)
    ));
    let held = exact.reserve_memory(1).unwrap();
    assert!(!current(&exact, &original, 2, 0.001, &spec(7)));
    drop(held);
    for variant in 0..8 {
        let mut row = original.clone();
        match variant {
            0 => row.toffolis += 1,
            1 => row.logical_qubits += 1,
            2 => row.preparation_rotation_bits = Some(8),
            3 => row.steps += 1,
            4 => row.toffolis_per_step += 1,
            5 => row.budget.as_mut().unwrap().terms.push(term(
                row.thc_preparation.as_ref().unwrap().preparation_bound,
            )),
            6 => row.thc_preparation = None,
            _ => row.budget.as_mut().unwrap().omitted.push(OMISSION.into()),
        }
        assert!(
            !current(&ctx, &row, 2, 0.001, &spec(7)),
            "variant {variant}"
        );
    }
    assert!(!current(&ctx, &original, 2, 0.001, &spec(8)));
    let mut disabled = spec(7);
    disabled
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_preparation_bits = None;
    assert!(!current(&ctx, &original, 2, 0.001, &disabled));
    ctx.cancel_token().cancel();
    assert!(!current(&ctx, &original, 2, 0.001, &spec(7)));
    assert_eq!(exact.memory().used(), 0);
}
