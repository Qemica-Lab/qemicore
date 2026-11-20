use super::*;
use qemicore_common::schema::rotor::scan::matching::RotorModelPathSource;

fn model_job() -> JobSpec {
    let mut s = job();
    s.engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_matching
        .as_mut()
        .unwrap()
        .tangent_source = RotorTangentSource::ModelPath;
    s
}

#[test]
fn source_evidence_keeps_candidate_order_when_adopted_models_change_order() {
    let mut s = two_candidate_job();
    s.engine
        .thermo
        .as_mut()
        .unwrap()
        .rotor_matching
        .as_mut()
        .unwrap()
        .tangent_source = RotorTangentSource::ModelPath;
    let s = crate::settings::canonical_spec(&s).unwrap();
    let (mol, waves, normal) = modes(&s);
    let mut models = super::super::super::resolve(&s).unwrap().unwrap();
    let original = models.clone();
    let result = adopt(&Ctx::new(), &s, &mol, &waves, Some(&normal), &mut models)
        .unwrap()
        .unwrap();
    assert_ne!(
        models.iter().map(|m| m.axis).collect::<Vec<_>>(),
        original.iter().map(|m| m.axis).collect::<Vec<_>>()
    );
    for ((source, candidate), request) in result
        .model_paths
        .as_ref()
        .unwrap()
        .sources
        .iter()
        .zip(&result.candidates)
        .zip(&original)
    {
        let RotorModelPathSource::Rigid { axis, .. } = source else {
            panic!("rigid")
        };
        assert_eq!(*axis, request.axis);
        assert_eq!(*axis, candidate.axis);
        assert!(
            models
                .iter()
                .any(|m| m.axis == *axis && m.mode == Some(candidate.mode))
        );
    }
    assert!(bounded(&result));
}

#[test]
fn model_path_policy_is_explicit_and_legacy_identity_and_evidence_stay_unchanged() {
    let legacy = crate::settings::canonical_spec(&job()).unwrap();
    let mut explicit = serde_json::to_value(&legacy).unwrap();
    assert!(
        explicit["engine"]["thermo"]["rotor_matching"]
            .get("tangent_source")
            .is_none()
    );
    explicit["engine"]["thermo"]["rotor_matching"]["tangent_source"] =
        serde_json::json!("rigid-fragment");
    let old: JobSpec = serde_json::from_value(explicit.clone()).unwrap();
    assert_eq!(crate::settings::canonical_spec(&old).unwrap(), legacy);
    explicit["engine"]["thermo"]["rotor_matching"]["tangent_source"] = serde_json::json!("guess");
    assert!(serde_json::from_value::<JobSpec>(explicit).is_err());
    let model = crate::settings::canonical_spec(&model_job()).unwrap();
    assert_ne!(model, legacy);
    assert_eq!(
        crate::settings::canonical_spec(&JobSpec::from_toml(&model.to_toml().unwrap()).unwrap())
            .unwrap(),
        model
    );
    let (mol, waves, normal) = modes(&legacy);
    let old = adopt(
        &Ctx::new(),
        &legacy,
        &mol,
        &waves,
        Some(&normal),
        &mut super::super::super::resolve(&legacy).unwrap().unwrap(),
    )
    .unwrap()
    .unwrap();
    let mut models = super::super::super::resolve(&model).unwrap().unwrap();
    let ctx = Ctx::new().with_memory_limit(correspondence::paths::WORKSPACE_BYTES);
    let new = adopt(&ctx, &model, &mol, &waves, Some(&normal), &mut models)
        .unwrap()
        .unwrap();
    assert_eq!(new.candidates, old.candidates);
    assert_eq!(new.groups, old.groups);
    assert_eq!(new.couplings, old.couplings);
    assert!(
        serde_json::to_value(&old)
            .unwrap()
            .get("model_paths")
            .is_none()
    );
    let sources = new.model_paths.as_ref().unwrap();
    assert!(sources.reference.is_none());
    assert!(matches!(
        &sources.sources[0],
        RotorModelPathSource::Rigid { .. }
    ));
    assert!(bounded(&new));
    let wire = serde_json::to_string(&new).unwrap();
    assert_eq!(
        serde_json::from_str::<RotorMatchingBlock>(&wire).unwrap(),
        new
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(convention(&model), (PATH_METHOD, PATH_NOTE));
}

#[test]
fn relaxed_policy_requires_explicit_opt_in_and_does_not_enable_joint_counting() {
    let mut s = JobSpec::from_toml(include_str!(
        "../../../../../../../doc/examples/relaxed-rotor-scan.toml"
    ))
    .unwrap();
    s.engine.thermo.as_mut().unwrap().rotor_matching = job().engine.thermo.unwrap().rotor_matching;
    assert_eq!(
        crate::settings::canonical_spec(&s).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let t = s.engine.thermo.as_mut().unwrap();
    t.rotor_matching.as_mut().unwrap().tangent_source = RotorTangentSource::ModelPath;
    t.rotor_scans.as_mut().unwrap()[0].mode = None;
    let accepted = crate::settings::canonical_spec(&s).unwrap();
    assert_eq!(
        super::super::super::counting::convention(&accepted),
        (PATH_METHOD, PATH_NOTE)
    );
    assert_eq!(peak(&accepted), correspondence::paths::WORKSPACE_BYTES);
    let counted = JobSpec::from_toml(include_str!(
        "../../../../../../../doc/examples/joint-counted-rotor-scan.toml"
    ))
    .unwrap();
    s.engine.thermo.as_mut().unwrap().rotor_counting =
        counted.engine.thermo.unwrap().rotor_counting;
    assert_eq!(
        crate::settings::canonical_spec(&s).unwrap_err().code(),
        "UNSUPPORTED"
    );
}

#[test]
fn source_bounds_reject_policy_shape_and_source_axis_tampering() {
    let s = model_job();
    let (mol, waves, normal) = modes(&s);
    let mut models = super::super::super::resolve(&s).unwrap().unwrap();
    let good = adopt(&Ctx::new(), &s, &mol, &waves, Some(&normal), &mut models)
        .unwrap()
        .unwrap();
    for case in 0..5 {
        let mut b = good.clone();
        match case {
            0 => b.model_paths = None,
            1 => b.settings.tangent_source = RotorTangentSource::RigidFragment,
            2 => b.model_paths.as_mut().unwrap().sources.clear(),
            3 | 4 => {
                let RotorModelPathSource::Rigid { axis, tangent, .. } =
                    &mut b.model_paths.as_mut().unwrap().sources[0]
                else {
                    panic!("rigid")
                };
                if case == 3 {
                    axis.reverse();
                } else {
                    tangent.resize(129, [0.; 3]);
                }
            }
            _ => unreachable!(),
        }
        assert!(!bounded(&b), "case {case}");
    }
    models[0].mode = Some(5);
    assert_eq!(
        adopt(&Ctx::new(), &s, &mol, &waves, Some(&normal), &mut models)
            .unwrap_err()
            .code(),
        "TARGET_UNREACHABLE"
    );
    let short = Ctx::new().with_memory_limit(correspondence::paths::WORKSPACE_BYTES - 1);
    assert_eq!(
        adopt(&short, &s, &mol, &waves, Some(&normal), &mut models)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
}
