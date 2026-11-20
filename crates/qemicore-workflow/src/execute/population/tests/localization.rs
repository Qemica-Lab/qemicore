use super::*;
use qemicore_props::localize::Scheme;
use serde_json::json;

#[test]
fn localized_descriptors_coexist_with_other_diagnostics_through_four_replacements() {
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        let (_, mol, basis) = fixture();
        let spec: JobSpec = serde_json::from_value(json!({"mol":{"geom":"He 0 0 0"},
            "method":{"method":"RHF","basis":"STO-3G"}, "engine":{"stability":{"mode":"off"}},
            "task":{"localize":scheme.name(),"charges":"resp-two-stage","resp":{"stage_two_free":[0]},
                "bond_orders":true,"multipoles":{"ranks":[1,3,12]}}})).unwrap();
        let resolved = crate::settings::resolve(&spec).unwrap();
        let bytes = crate::plan::plan(&spec, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let other = output_bytes(1).unwrap()
            + crate::resp::owned::OUTPUT_BYTES
            + crate::multipoles::OUTPUT_BYTES
            + crate::bond_orders::output_bytes(1).unwrap();
        let output = other + crate::localization::output_bytes(1, 1).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let mut memory = Memory::default();
        let mut previous = None;
        for rung in 0..4 {
            memory.begin();
            assert_eq!(ctx.memory().used(), if rung == 0 { 0 } else { output });
            let mut properties = memory
                .accept(analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)))
                .unwrap()
                .unwrap();
            let (local, owner) =
                crate::localization::analyze(&ctx, &mol, &basis, &Matrix::identity(1), 1, scheme)
                    .unwrap();
            assert!(local.is_some() && owner.is_some());
            properties.localized = local;
            memory.retain_localized(owner);
            assert!(
                properties.resp.is_some()
                    && properties.bond_orders.is_some()
                    && properties.multipoles.is_some()
            );
            assert_eq!(
                ctx.memory().used(),
                if rung == 0 { output } else { 2 * output }
            );
            previous = Some(properties);
        }
        drop(previous);
        drop(memory);
        assert_eq!(ctx.memory().used(), 0);
    }
}
