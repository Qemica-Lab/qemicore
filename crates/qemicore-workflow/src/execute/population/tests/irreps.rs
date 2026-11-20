use super::*;
use serde_json::json;

#[test]
fn orbital_labels_keep_independent_funding_through_four_combined_property_replacements() {
    let (_, mol, basis) = fixture();
    let spec: JobSpec = serde_json::from_value(json!({"mol":{"geom":"He 0 0 0"},
        "method":{"method":"RHF","basis":"STO-3G"},"engine":{"stability":{"mode":"off"}},
        "task":{"irreps":true,"localize":"boys","bond_orders":true,"multipoles":{"ranks":[1,3,12]}}})).unwrap();
    let resolved = crate::settings::resolve(&spec).unwrap();
    let ctx = Ctx::new().with_memory_limit(
        crate::plan::plan(&spec, u64::MAX)
            .unwrap()
            .memory
            .required_bytes,
    );
    let output = output_bytes(1).unwrap()
        + crate::bond_orders::output_bytes(1).unwrap()
        + crate::multipoles::OUTPUT_BYTES
        + crate::localization::output_bytes(1, 1).unwrap()
        + crate::irreps::ordinary::output_bytes(1).unwrap();
    let mut memory = Memory::default();
    let mut previous = None;
    for rung in 0..4 {
        memory.begin();
        assert_eq!(ctx.memory().used(), if rung == 0 { 0 } else { output });
        let c = Matrix::identity(1);
        let mut p = memory
            .accept(analyze(&ctx, &resolved, &mol, &basis, &c))
            .unwrap()
            .unwrap();
        let (local, owner) = crate::localization::analyze(
            &ctx,
            &mol,
            &basis,
            &c,
            1,
            qemicore_props::localize::Scheme::Boys,
        )
        .unwrap();
        p.localized = local;
        memory.retain_localized(owner);
        let (labels, owner) = crate::irreps::ordinary::analyze(
            &ctx,
            &mol,
            &basis,
            &c,
            None,
            qemicore_dft::grid::GridSettings::default(),
        )
        .unwrap();
        p.irreps = labels;
        memory.retain_irreps(owner);
        assert!(
            p.irreps.is_some()
                && p.localized.is_some()
                && p.bond_orders.is_some()
                && p.multipoles.is_some()
        );
        assert_eq!(
            ctx.memory().used(),
            if rung == 0 { output } else { 2 * output }
        );
        previous = Some(p);
    }
    drop(previous);
    drop(memory);
    assert_eq!(ctx.memory().used(), 0);
}
