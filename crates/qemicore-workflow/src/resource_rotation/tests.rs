//! Rotation accounting when DF allocation creates or leaves out the DF row.
use super::*;
use qemicore_common::{
    schema::{df_allocation::DfAllocationSpec, error_term::Budget},
    units::Energy,
};

#[test]
fn an_absent_df_row_stays_absent_and_still_honors_cancellation() {
    let ctx = Ctx::new().with_memory_limit(0);
    let mut rows = Vec::new();
    let t = Matrix::identity(2);
    apply(&ctx, &mut rows, &t, &[], 0.0, None).unwrap();
    assert!(rows.is_empty());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(
        apply(&ctx, &mut rows, &t, &[], 0.0, None),
        Err(QError::Cancelled { .. })
    ));
    assert!(rows.is_empty());
}

#[test]
fn rotation_accounting_follows_created_df_rows_not_the_empty_reference() {
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(2, 2, vec![-1.0, 0.0, 0.0, -1.0]).unwrap();
    let t = Matrix::from_col_major(2, 2, vec![0.5, 0.0, 0.0, 0.5]).unwrap();
    let vectors = vec![Matrix::identity(2)];
    let projected = qemicore_resource::budget::Projected {
        budget: Budget {
            terms: vec![qemicore_resource::budget::qpe_precision(0.001)],
            ..Budget::default()
        },
        missing: Vec::new(),
    };
    let bits = encoding::PrecisionSettings {
        rotation_bits: 3,
        ..encoding::PrecisionSettings::default()
    };
    for (threshold, joint) in [(0.0, false), (10.0, false), (0.0, true), (10.0, true)] {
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
        let sf = rows[0].clone();
        let search = DfAllocationSpec {
            algorithm_target_ha: Energy::hartree(100.0),
            thresholds_ha: vec![Energy::hartree(threshold)],
            min_bits: Some(1),
            max_bits: Some(4),
            min_rotation_bits: joint.then_some(3),
            max_rotation_bits: joint.then_some(4),
            uniform_preparation: None,
        };
        let allocation = crate::resource_df_allocation::apply(
            &ctx,
            &mut rows,
            &crate::resource_df_allocation::Request {
                vectors: &vectors,
                operators: (&h, &t, 0.7, -0.2),
                bits,
                projected: &projected,
                search: &search,
            },
        )
        .unwrap();
        let before = rows.clone();
        apply(&ctx, &mut rows, &t, &vectors, 10.0, Some(&allocation)).unwrap();
        assert_eq!(rows[0], sf);
        if let Some(index) = allocation.selected {
            let c = &allocation.candidates[index];
            assert_eq!(rows.len(), 2);
            let row = &rows[1];
            let info = row.df_rotation_precision.as_ref().unwrap();
            assert_eq!(info.coefficient_bits, c.coefficient_bits);
            assert_eq!(
                info.rotation_bits,
                c.rotation_bits.unwrap_or(bits.rotation_bits)
            );
            if joint {
                assert_eq!(Some(info.rotation_bound), c.rotation_bound);
            }
            assert_eq!(Some(info.coefficient_bound), c.coefficient_bound);
            assert_eq!(row.energy_offset, before[1].energy_offset);
            assert_eq!(row.toffolis, before[1].toffolis);
            assert_eq!(
                row.budget.as_ref().unwrap().terms.len(),
                before[1].budget.as_ref().unwrap().terms.len() + 1
            );
            let summary = encoding::double_factorize(&ctx, &vectors, c.threshold).unwrap();
            let native = df_rotation::analyze_vectors(
                &ctx,
                &t,
                &vectors,
                &summary,
                c.coefficient_bits,
                info.rotation_bits,
            )
            .unwrap();
            assert_eq!(
                info.rotation_bound.to_bits(),
                native.rotation_bound.as_hartree().to_bits()
            );
        } else {
            assert_eq!(rows, before);
            assert_eq!(rows.len(), 1);
            assert!(
                allocation
                    .candidates
                    .iter()
                    .all(|c| c.outcome == "no_retained_factors")
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}
