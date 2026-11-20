use super::*;
use qemicore_common::schema::result::RespResult;
use serde_json::json;

#[test]
fn every_resp_variant_retains_output_with_other_diagnostics_and_four_replacements() {
    for kind in 0..5 {
        let (_, mol, basis) = fixture();
        let mut value = json!({"mol":{"geom":"He 0 0 0"},"method":{"method":"RHF","basis":"STO-3G"},
            "engine":{"stability":{"mode":"off"}},
            "task":{"charges":"resp-two-stage","resp":{"stage_two_free":[0]},
                "bond_orders":true,"multipoles":{"ranks":[1,3,12]}}});
        if kind == 1 || kind == 3 {
            value["task"].as_object_mut().unwrap().remove("resp");
            value["task"]["resp_topology"] = json!({"bonds":[]});
        }
        if kind >= 2 {
            value["task"]["resp_ensemble"] =
                json!({"conformers":[{"geom":"He 0.2 0 0"}],"weights":[1.0,3.0]});
        }
        if kind == 4 {
            value["task"].as_object_mut().unwrap().remove("resp");
            value["task"]["resp_ensemble"]["variables"] = json!({"stage_one_equivalences":[],"stage_two_equivalences":[],"stage_two_free":[
                {"conformer":0,"atom":0},{"conformer":1,"atom":0}]});
        }
        let spec: JobSpec = serde_json::from_value(value).unwrap();
        let resolved = crate::settings::resolve(&spec).unwrap();
        let bytes = crate::plan::plan(&spec, u64::MAX)
            .unwrap()
            .memory
            .required_bytes;
        let output = output_bytes(1).unwrap()
            + crate::resp::owned::OUTPUT_BYTES
            + crate::multipoles::OUTPUT_BYTES
            + crate::bond_orders::output_bytes(1).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes);
        let mut memory = Memory::default();
        let mut previous = None;
        for rung in 0..4 {
            memory.begin();
            assert_eq!(ctx.memory().used(), if rung == 0 { 0 } else { output });
            let properties = memory
                .accept(analyze(&ctx, &resolved, &mol, &basis, &Matrix::identity(1)))
                .unwrap()
                .unwrap();
            assert!(
                matches!(
                    properties.resp,
                    Some(RespResult::Computed { .. } | RespResult::ComputedMapped { .. })
                ),
                "{properties:?}"
            );
            assert!(properties.bond_orders.is_some() && properties.multipoles.is_some());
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
