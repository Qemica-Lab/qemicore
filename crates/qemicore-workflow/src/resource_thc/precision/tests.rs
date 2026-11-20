use super::*;
use qemicore_common::schema::{error_term::Budget, result::EncodingEnergyOffset};
use qemicore_resource::{encoding::PrecisionSettings, thc};
use qemicore_tensor::dense::Matrix;

fn fixture(ctx: &Ctx, bits: u32) -> EncodingInfo {
    let h = Matrix::from_col_major(2, 2, vec![-0.8, 0.1, 0.1, -0.2]).unwrap();
    let w = Matrix::from_col_major(2, 2, vec![0.7, 0.3, 0.3, -0.4]).unwrap();
    let fit = thc::fit_thc(
        ctx,
        &[w],
        &thc::pair_leaves(ctx, 2, 3).unwrap(),
        thc::Settings {
            max_iterations: 0,
            ..thc::Settings::default()
        },
    )
    .unwrap();
    let bits = PrecisionSettings {
        coefficient_bits: bits,
        ..PrecisionSettings::default()
    };
    let a = native::analyze(ctx, &h, &fit, 0.001, bits).unwrap();
    let mut row =
        crate::execute::encoding_cost_info(&a.cost, a.lambda, 3, None, Budget::new(), bits);
    row.rotation_bits = Some(bits.rotation_bits);
    row.energy_offset = Some(EncodingEnergyOffset {
        one_body_trace: a.one_body_trace.as_hartree(),
        factor_centering: a.factor_centering.as_hartree(),
        amplification: 0.0,
        nuclear_repulsion: 1.0,
        core_energy: -0.2,
        total: a.electronic_offset.as_hartree() + 1.0 - 0.2,
        convention: "native-test-offset".into(),
    });
    attach(ctx, &mut row, &a).unwrap();
    let p = row.thc_coefficient_precision.as_ref().unwrap();
    assert_eq!(p.bound.to_bits(), a.bound.as_hartree().to_bits());
    assert_eq!(p.one_body_orbitals, a.one_body_orbitals.as_slice());
    assert_eq!(p.leaf_orbitals, a.leaf_orbitals.as_slice());
    for ((wire, b), r) in p.branches.iter().zip(&a.branches).zip(&a.rows) {
        assert_eq!(wire.ideal.to_bits(), b.ideal.to_bits());
        assert_eq!(wire.encoded.to_bits(), b.encoded.to_bits());
        assert_eq!(wire.error.to_bits(), b.error.to_bits());
        assert_eq!(wire.keep, r.keep.to_string());
        assert_eq!(wire.alternate, r.alternate);
    }
    assert_eq!(p.denominator, a.denominator.to_string());
    assert_eq!(
        p.branches
            .iter()
            .map(|b| b.outcomes.clone())
            .collect::<Vec<_>>(),
        a.counts.iter().map(ToString::to_string).collect::<Vec<_>>()
    );
    row
}

fn rebind(row: &mut EncodingInfo) {
    let hash = binding(row.thc_coefficient_precision.as_ref().unwrap(), row).unwrap();
    row.thc_coefficient_precision.as_mut().unwrap().witness_hash = hash;
}

#[test]
fn native_thc_precision_wire_and_large_integer_round_trip_are_exact() {
    let ctx = Ctx::new();
    for bits in [1, 4, 64] {
        let row = fixture(&ctx, bits);
        assert!(current(&ctx, &row, 2));
        let value = serde_json::to_value(&row).unwrap();
        let restored: EncodingInfo = serde_json::from_value(value).unwrap();
        assert_eq!(restored, row);
        assert!(current(&ctx, &restored, 2));
        if bits == 64 {
            assert!(
                restored
                    .thc_coefficient_precision
                    .as_ref()
                    .unwrap()
                    .denominator
                    .parse::<u128>()
                    .unwrap()
                    > u128::from(u64::MAX)
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rehashed_sampler_mutations_still_fail_native_alias_replay() {
    let ctx = Ctx::new();
    let original = fixture(&ctx, 4);
    for variant in 0..7 {
        let mut row = original.clone();
        let p = row.thc_coefficient_precision.as_mut().unwrap();
        match variant {
            0 => p.branches[0].keep = "01".into(),
            1 => p.branches[0].outcomes = "0".into(),
            2 => p.branches[0].encoded += 1.0,
            3 => p.branches[0].error += 1.0,
            4 => p.denominator = "1".into(),
            5 => p.probability_l1 += 1.0,
            _ => p.branches[0].label = Label::Pair { mu: 0, nu: 0 },
        }
        rebind(&mut row);
        assert!(!current(&ctx, &row, 2), "variant {variant}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn duplicate_budget_terms_and_cache_memory_cancellation_are_rejected() {
    let ctx = Ctx::new();
    let mut row = fixture(&ctx, 4);
    let bytes = native::workspace_bytes(2, 3).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(current(&exact, &row, 2));
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(!current(&short, &row, 2));
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(!current(&cancelled, &row, 2));
    let budget = row.budget.as_mut().unwrap();
    budget.terms.push(budget.terms[0].clone());
    assert!(!current(&ctx, &row, 2));
}

#[test]
fn requested_thc_width_is_checked_even_for_a_self_consistent_different_row() {
    let ctx = Ctx::new();
    let row = fixture(&ctx, 4);
    let mut spec=JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"resource","encoding":{"coefficient_bits":4}}}"#).unwrap();
    assert!(current(&ctx, &row, 2));
    assert!(widths_match(&row, &spec));
    spec.task.encoding.as_mut().unwrap().coefficient_bits = Some(8);
    assert!(!widths_match(&row, &spec));
    spec.task.encoding.as_mut().unwrap().coefficient_bits = None;
    assert!(!widths_match(&row, &spec));
}
