use super::*;
use qemicore_common::schema::error_term::Budget;
use qemicore_resource::{encoding::PrecisionSettings, thc};
use qemicore_tensor::dense::Matrix;

fn fixture(ctx: &Ctx, bits: u32) -> EncodingInfo {
    let h = Matrix::from_col_major(2, 2, vec![-0.8, 0.1, 0.1, -0.2]).unwrap();
    let w = Matrix::from_col_major(2, 2, vec![0.7, 0.3, 0.3, -0.4]).unwrap();
    let fit = thc::fit_thc(
        ctx,
        &[w],
        // Exact axis leaves also exercise signed-zero witness corruption.
        &Matrix::from_col_major(2, 3, vec![1.0, 0.0, 0.0, 1.0, 0.6, 0.8]).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let bits = PrecisionSettings {
        coefficient_bits: bits,
        rotation_bits: bits.max(3),
    };
    let a = native::analyze(ctx, &h, &fit, 0.001, bits).unwrap();
    let c = &a.coefficients;
    let mut row =
        crate::execute::encoding_cost_info(&c.cost, c.lambda, 3, None, Budget::new(), bits);
    row.rotation_bits = Some(bits.rotation_bits);
    super::super::precision::attach(ctx, &mut row, c).unwrap();
    attach(ctx, &mut row, &a).unwrap();
    assert_eq!(
        row.thc_rotation_precision
            .as_ref()
            .unwrap()
            .combined_bound
            .to_bits(),
        a.bound.as_hartree().to_bits()
    );
    row
}

fn spec(bits: u32) -> JobSpec {
    JobSpec::from_json(&format!(r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},"method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"prop":"resource","encoding":{{"thc_rotation_precision":true,"rotation_bits":{}}}}}}}"#, bits.max(3))).unwrap()
}

#[test]
fn complete_rotation_wire_replays_and_round_trips_at_full_width() {
    let ctx = Ctx::new();
    for bits in [1, 4, 64] {
        let row = fixture(&ctx, bits);
        assert!(super::super::precision::current(&ctx, &row, 2));
        assert!(current(&ctx, &row, 2, &spec(bits)));
        let restored: EncodingInfo =
            serde_json::from_value(serde_json::to_value(&row).unwrap()).unwrap();
        assert_eq!(row, restored);
        assert!(current(&ctx, &restored, 2, &spec(bits)));
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rehashed_rotation_mutations_fail_native_replay() {
    let ctx = Ctx::new();
    let original = fixture(&ctx, 4);
    for variant in 0..15 {
        let mut row = original.clone();
        let p = row.thc_rotation_precision.as_mut().unwrap();
        match variant {
            0 => p.one_body[0].angles[0].numerator = "01".into(),
            1 => p.one_body[0].angles[0].ideal += 0.1,
            2 => p.one_body[0].angles[0].encoded += 0.1,
            3 => p.one_body[0].ideal[0] += 0.1,
            4 => p.leaves[0].encoded[0] += 0.1,
            5 => p.leaves[0].projector_bound += 0.1,
            6 => p.leaves[0].occupation_bound += 0.1,
            7 => p.one_body[0].reconstruction_residual += 0.1,
            8 => p.branches[0].encoded_weight += 0.1,
            9 => p.branches[0].operator_bound += 0.1,
            10 => p.branches[0].bound += 0.1,
            11 => p.rotation_bound += 0.1,
            12 => p.combined_bound += 0.1,
            13 => p.branches[0].label = Label::OneBody { orbital: 999 },
            _ => {
                let zero = p.leaves[0]
                    .ideal
                    .iter_mut()
                    .find(|v| v.to_bits() == 0.0_f64.to_bits())
                    .unwrap();
                *zero = -0.0;
            }
        }
        p.witness_hash = binding(
            p,
            &row.thc_coefficient_precision.as_ref().unwrap().witness_hash,
        )
        .unwrap();
        assert!(!current(&ctx, &row, 2, &spec(4)), "variant {variant}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rotation_cache_admission_width_budget_and_cancellation_are_checked() {
    let ctx = Ctx::new();
    let original = fixture(&ctx, 4);
    let bytes = native::workspace_bytes(2, 3).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(current(&exact, &original, 2, &spec(4)));
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(!current(&short, &original, 2, &spec(4)));
    assert_eq!(short.memory().used(), 0);
    let owner = exact.reserve_memory(1).unwrap();
    assert!(!current(&exact, &original, 2, &spec(4)));
    drop(owner);
    assert!(!current(&ctx, &original, 2, &spec(5)));
    let mut disabled = spec(4);
    disabled
        .task
        .encoding
        .as_mut()
        .unwrap()
        .thc_rotation_precision = None;
    assert!(!current(&ctx, &original, 2, &disabled));
    let mut row = original.clone();
    row.budget.as_mut().unwrap().terms.push(term(
        row.thc_rotation_precision.as_ref().unwrap().rotation_bound,
    ));
    assert!(!current(&ctx, &row, 2, &spec(4)));
    ctx.cancel_token().cancel();
    assert!(!current(&ctx, &original, 2, &spec(4)));
    assert_eq!(ctx.memory().used(), 0);
}
