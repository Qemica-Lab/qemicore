use super::*;

/// One synthetic substrate: name, multiplicity, formula, residual.
type Row = (&'static str, u32, &'static str, f64);

fn provenance() -> Provenance {
    Provenance {
        population: "synthetic".into(),
        population_file: "synthetic.json".into(),
        population_blake3: "0".repeat(64),
        command: "none".into(),
        note: "Synthetic, not chemical validation".into(),
    }
}

/// A one-model calibration over `rows` and the member of each, the same-sample
/// summary taken at `summary`.
fn fixture(rows: &[Row], quantity: &str, summary: f64) -> (Calibration, Vec<Member>) {
    let names: Vec<String> = rows.iter().map(|row| format!("obs {}", row.0)).collect();
    let model = ErrorModel::fit(
        "MP2",
        "test",
        "exact fixture",
        quantity,
        rows.iter().map(|row| row.3).collect(),
        summary,
    )
    .unwrap();
    let source = Calibration {
        schema: super::super::SCHEMA.into(),
        engine: "native-test".into(),
        reference: "exact fixture".into(),
        reference_note: "Synthetic, not chemical validation".into(),
        reactions: names.clone(),
        models: BTreeMap::from([(Calibration::key("MP2", "test"), model)]),
    };
    let members = rows
        .iter()
        .zip(&names)
        .map(|(row, name)| Member::new(name, row.0, row.1, row.2).unwrap())
        .collect();
    (source, members)
}

fn build(
    ctx: &Ctx,
    source: &Calibration,
    members: &[Member],
    coverage: f64,
) -> Result<ClassBundle> {
    ClassBundle::build(
        ctx,
        &Request {
            coverage,
            provenance: &provenance(),
            inputs: &[Input {
                source,
                source_file: "synthetic-calibration.json",
                units: ResidualUnits::Hartree,
                members,
            }],
        },
    )
}

fn replay(ctx: &Ctx, json: &str, source: &Calibration) -> Result<ClassBundle> {
    ClassBundle::from_json(ctx, json, &[("synthetic-calibration.json", source)])
}

fn plan_of(bundle: &ClassBundle, quantity: &str, class: Class) -> Plan {
    match &bundle.quantities()[quantity].classes[&class] {
        ClassRecord::Supported { plan, .. } => plan.clone(),
        ClassRecord::Unsupported { reason, .. } => {
            panic!("{} unsupported: {reason}", class.label())
        }
    }
}

fn names(substrates: &[&str]) -> Vec<String> {
    substrates
        .iter()
        .map(|name| format!("obs {name}"))
        .collect()
}

/// Six closed-shell and five open-shell formula groups with an isomer pair in
/// each class, formulas chosen so that bytewise order is not reading order.
const MIXED: &[Row] = &[
    ("c-a", 1, "C2H6", 1.0),
    ("c-b", 1, "C10H8", -2.0),
    ("o-a", 2, "N1O1", 30.0),
    ("c-c", 1, "c1", 3.0),
    ("c-d", 1, "C2H6O1", 4.0),
    ("c-e", 1, "C2H6O1", -9.0),
    ("o-b", 3, "O2", -40.0),
    ("c-f", 1, "B1H3", 6.0),
    ("o-c", 2, "C1H3", 50.0),
    ("c-g", 1, "H2O1", 0.5),
    ("o-d", 2, "H1O1", 10.0),
    ("o-e", 4, "N1", 20.0),
    ("o-f", 2, "H1O1", -60.0),
];

#[test]
fn the_label_is_the_multiplicity_and_nothing_else() {
    assert_eq!(Class::of_multiplicity(0), None);
    assert_eq!(Class::of_multiplicity(1), Some(Class::ClosedShell));
    for multiplicity in [2, 3, 4, 7, u32::MAX] {
        assert_eq!(Class::of_multiplicity(multiplicity), Some(Class::OpenShell));
    }
    for multiplicity in 0..6 {
        let admitted: Vec<Class> = Class::ALL
            .into_iter()
            .filter(|class| class.admits(multiplicity))
            .collect();
        let expected: &[Class] = match multiplicity {
            0 => &[],
            1 => &[Class::ClosedShell, Class::Pooled],
            _ => &[Class::OpenShell, Class::Pooled],
        };
        assert_eq!(admitted, expected, "multiplicity {multiplicity}");
    }
    assert!(Member::new("obs x", "x", 0, "X1").is_err());
    assert_eq!(
        Member::new("obs x", "x", 3, "X1").unwrap().class,
        Class::OpenShell
    );
}

#[test]
fn the_partition_is_the_round_robin_over_bytewise_sorted_formulas() {
    let ctx = Ctx::new();
    let (source, members) = fixture(MIXED, "energy", 0.5);
    let bundle = build(&ctx, &source, &members, 0.5).unwrap();
    // Closed formulas bytewise: B1H3, C10H8, C2H6, C2H6O1, H2O1, c1 (digits and
    // capitals sort before lower case; "C10" before "C2"). Dealt T C C C V T.
    let closed = plan_of(&bundle, "energy", Class::ClosedShell);
    assert_eq!(closed.training, names(&["c-c", "c-f"]));
    assert_eq!(closed.calibration, names(&["c-a", "c-b", "c-d", "c-e"]));
    assert_eq!(closed.validation, names(&["c-g"]));
    // Open formulas: C1H3, H1O1, N1, N1O1, O2. Dealt T C C C V.
    let open = plan_of(&bundle, "energy", Class::OpenShell);
    assert_eq!(open.training, names(&["o-c"]));
    assert_eq!(open.calibration, names(&["o-a", "o-d", "o-e", "o-f"]));
    assert_eq!(open.validation, names(&["o-b"]));
    // Pooled: B1H3, C10H8, C1H3, C2H6, C2H6O1, H1O1, H2O1, N1, N1O1, O2, c1.
    let pooled = plan_of(&bundle, "energy", Class::Pooled);
    assert_eq!(pooled.training, names(&["c-c", "c-f", "o-d", "o-f"]));
    assert_eq!(
        pooled.calibration,
        names(&["c-a", "c-b", "o-a", "o-c", "c-g", "o-e"])
    );
    assert_eq!(pooled.validation, names(&["c-d", "c-e", "o-b"]));
    for plan in [&closed, &open, &pooled] {
        assert_eq!(plan.unit, Unit::Group);
        assert_eq!(plan.dataset, "synthetic-calibration.json");
        assert_eq!(plan.coverage.to_bits(), 0.5_f64.to_bits());
        for (observation, formula) in &plan.groups {
            let member = members.iter().find(|m| m.observation == *observation);
            assert_eq!(&member.unwrap().formula, formula);
        }
    }
    // The partition is a function of the formulas alone: other residuals,
    // same parts.
    let moved: Vec<Row> = MIXED
        .iter()
        .enumerate()
        .map(|(index, row)| (row.0, row.1, row.2, 100.0 - 7.0 * index as f64))
        .collect();
    let (other, other_members) = fixture(&moved, "energy", 0.5);
    let rebuilt = build(&ctx, &other, &other_members, 0.5).unwrap();
    for class in Class::ALL {
        let (a, b) = (
            plan_of(&bundle, "energy", class),
            plan_of(&rebuilt, "energy", class),
        );
        assert_eq!(
            (a.training, a.calibration, a.validation, a.groups),
            (b.training, b.calibration, b.validation, b.groups)
        );
    }
}

#[test]
fn each_class_is_fitted_on_its_own_members_with_training_only_bias() {
    let ctx = Ctx::new();
    let (source, members) = fixture(MIXED, "energy", 0.5);
    let bundle = build(&ctx, &source, &members, 0.5).unwrap();
    // Closed: training {3, 6} gives the median 4.5. Calibration groups C10H8
    // {-2}, C2H6 {1}, C2H6O1 {4, -9}: largest scores 6.5, 3.5, 13.5. Three
    // groups at one half: rank ceil(4/2) = 2 of [3.5, 6.5, 13.5].
    let closed = bundle.adopt("energy", Class::ClosedShell).unwrap();
    assert_eq!(
        (closed.requested, closed.used),
        (Class::ClosedShell, Class::ClosedShell)
    );
    assert!(closed.fallback.is_none());
    let fitted = closed.estimate.prediction();
    assert_eq!(fitted.median.to_bits(), 4.5_f64.to_bits());
    assert_eq!(fitted.half_width.to_bits(), 6.5_f64.to_bits());
    assert_eq!(fitted.sample_count, 3);
    assert_eq!(
        fitted.request.system_class,
        Class::ClosedShell.system_class()
    );
    assert_eq!(fitted.dataset, "synthetic-calibration.json");
    assert_eq!(
        closed.estimate.record().implementation,
        estimator::group::IMPLEMENTATION
    );
    // Validation {0.5}: score 4, inside 6.5.
    assert_eq!(
        closed.evidence,
        Evidence {
            source_plan_hash: closed.evidence.source_plan_hash.clone(),
            members: 7,
            training: 2,
            calibration: 4,
            calibration_groups: 3,
            validation: 1,
            covered: 1,
            validation_groups: 1,
            covered_groups: 1,
        }
    );
    // Open: training {50}. Calibration groups H1O1 {10, -60}, N1 {20}, N1O1
    // {30}: largest scores 110, 30, 20; rank 2 of [20, 30, 110]. Validation
    // {-40}: score 90, outside 30, and reported as such.
    let open = bundle.adopt("energy", Class::OpenShell).unwrap();
    assert_eq!(
        open.estimate.prediction().median.to_bits(),
        50.0_f64.to_bits()
    );
    assert_eq!(
        open.estimate.prediction().half_width.to_bits(),
        30.0_f64.to_bits()
    );
    assert_eq!((open.evidence.validation, open.evidence.covered), (1, 0));
    assert_eq!(open.evidence.covered_groups, 0);
    // Pooled: training {3, 6, 10, -60} gives 4.5. Calibration groups C10H8
    // {-2}, C1H3 {50}, C2H6 {1}, H2O1 {0.5}, N1 {20}, N1O1 {30}: scores 6.5,
    // 45.5, 3.5, 4, 15.5, 25.5; rank ceil(7/2) = 4 of the sorted six.
    let pooled = bundle.adopt("energy", Class::Pooled).unwrap();
    assert_eq!(
        pooled.estimate.prediction().median.to_bits(),
        4.5_f64.to_bits()
    );
    assert_eq!(
        pooled.estimate.prediction().half_width.to_bits(),
        15.5_f64.to_bits()
    );
    assert_eq!(pooled.estimate.prediction().sample_count, 6);

    // No open-shell residual reaches the closed-shell model, and the reverse.
    let mut shifted: Vec<Row> = MIXED.to_vec();
    for row in shifted.iter_mut().filter(|row| row.1 != 1) {
        row.3 = 1000.0 - row.3;
    }
    let (other, other_members) = fixture(&shifted, "energy", 0.5);
    let rebuilt = build(&ctx, &other, &other_members, 0.5).unwrap();
    let again = rebuilt.adopt("energy", Class::ClosedShell).unwrap();
    assert_eq!(again.estimate, closed.estimate);
    assert_eq!(again.evidence, closed.evidence);
    assert_ne!(
        rebuilt.adopt("energy", Class::OpenShell).unwrap().estimate,
        open.estimate
    );
    assert_ne!(
        rebuilt.adopt("energy", Class::Pooled).unwrap().estimate,
        pooled.estimate
    );
    assert!(bundle.adopt("another quantity", Class::Pooled).is_err());
}

/// Five formula groups per class, in the order the partition deals them:
/// training, three calibration, validation.
fn dealt(closed: [f64; 5], open: [f64; 5]) -> Vec<Row> {
    const CLOSED: [(&str, &str); 5] = [
        ("c0", "A0"),
        ("c1", "B1"),
        ("c2", "B2"),
        ("c3", "B3"),
        ("c4", "C4"),
    ];
    const OPEN: [(&str, &str); 5] = [
        ("o0", "A0"),
        ("o1", "B1"),
        ("o2", "B2"),
        ("o3", "B3"),
        ("o4", "C4"),
    ];
    let mut rows = Vec::new();
    for (index, (substrate, formula)) in CLOSED.into_iter().enumerate() {
        rows.push((substrate, 1, formula, closed[index]));
    }
    for (index, (substrate, formula)) in OPEN.into_iter().enumerate() {
        rows.push((substrate, 2, formula, open[index]));
    }
    rows
}

#[test]
fn exhaustive_leave_one_out_inside_each_class_covers_at_least_the_finite_rank() {
    // Each class has a pool of four values over three levels, every tie
    // pattern included: 81 pools per class, taken together with the other
    // class's pool reversed so the two never agree. One member of the pool is
    // held out and the other three calibrate; conditional on the fixed
    // training value, the held-out member is exchangeable with them. Three
    // calibration groups at one half give rank 2, so at least 2 of the 4
    // choices must be covered, in each class separately and by that class's
    // own model. No RNG.
    let ctx = Ctx::new();
    let levels = [[-5.0, 1.0, 8.0], [-400.0, 30.0, 900.0]];
    let pool = |class: usize, mut code: usize| -> [f64; 4] {
        std::array::from_fn(|_| {
            let value = levels[class][code % 3];
            code /= 3;
            value
        })
    };
    let bias = [2.0, -100.0];
    for code in 0..81 {
        let pools = [pool(0, code), pool(1, 80 - code)];
        let mut covered = [0_usize; 2];
        for held in 0..4 {
            let part = |class: usize| -> [f64; 5] {
                let rest: Vec<f64> = (0..4)
                    .filter(|&index| index != held)
                    .map(|index| pools[class][index])
                    .collect();
                // The validation value is never fitted on; any finite number.
                [bias[class], rest[0], rest[1], rest[2], 0.0]
            };
            let (source, members) = fixture(&dealt(part(0), part(1)), "energy", 0.5);
            let bundle = build(&ctx, &source, &members, 0.5).unwrap();
            for (class, label) in [Class::ClosedShell, Class::OpenShell]
                .into_iter()
                .enumerate()
            {
                let adopted = bundle.adopt("energy", label).unwrap();
                let fitted = adopted.estimate.prediction();
                assert_eq!(fitted.median.to_bits(), bias[class].to_bits());
                assert_eq!(fitted.sample_count, 3);
                if (pools[class][held] - fitted.median).abs() <= fitted.half_width {
                    covered[class] += 1;
                }
            }
        }
        assert!(covered[0] >= 2, "closed pool {code}: {covered:?}");
        assert!(covered[1] >= 2, "open pool {code}: {covered:?}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Twenty closed-shell formula groups and `open` open-shell ones.
fn crowd(open: usize) -> Vec<Row> {
    const FORMULAS: [&str; 20] = [
        "F00", "F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
        "F13", "F14", "F15", "F16", "F17", "F18", "F19",
    ];
    const CLOSED: [&str; 20] = [
        "c00", "c01", "c02", "c03", "c04", "c05", "c06", "c07", "c08", "c09", "c10", "c11", "c12",
        "c13", "c14", "c15", "c16", "c17", "c18", "c19",
    ];
    const OPEN: [&str; 20] = [
        "o00", "o01", "o02", "o03", "o04", "o05", "o06", "o07", "o08", "o09", "o10", "o11", "o12",
        "o13", "o14", "o15", "o16", "o17", "o18", "o19",
    ];
    let mut rows: Vec<Row> = (0..20)
        .map(|index| (CLOSED[index], 1, FORMULAS[index], index as f64))
        .collect();
    rows.extend((0..open).map(|index| (OPEN[index], 2, FORMULAS[index], -3.0 * index as f64)));
    rows
}

#[test]
fn a_class_too_small_for_the_coverage_has_no_model_and_falls_back_by_name() {
    let ctx = Ctx::new();
    // Binary 0.9 lies just above 9/10, so the rank over G groups is
    // floor(9 (G + 1) / 10) + 1: nine groups ask for the tenth score.
    let rank = |groups: usize| 9 * (groups + 1) / 10 + 1;
    assert!(rank(9) > 9 && rank(10) <= 10);
    // Fifteen and sixteen formula groups deal nine to calibration; seventeen
    // deal ten.
    for (open, calibration_groups, supported) in [(15, 9, false), (16, 9, false), (17, 10, true)] {
        let (source, members) = fixture(&crowd(open), "energy", 0.9);
        let bundle = build(&ctx, &source, &members, 0.9).unwrap();
        let record = &bundle.quantities()["energy"].classes[&Class::OpenShell];
        let adopted = bundle.adopt("energy", Class::OpenShell).unwrap();
        let pooled = bundle.adopt("energy", Class::Pooled).unwrap();
        assert_eq!(adopted.requested, Class::OpenShell);
        match record {
            ClassRecord::Supported { members, plan, .. } => {
                assert!(supported);
                assert_eq!(*members, open);
                let groups: BTreeSet<&String> = plan
                    .calibration
                    .iter()
                    .map(|name| &plan.groups[name])
                    .collect();
                assert_eq!(groups.len(), calibration_groups);
                assert_eq!(adopted.used, Class::OpenShell);
                assert!(adopted.fallback.is_none());
                assert_eq!(adopted.estimate.prediction().sample_count, 10);
            }
            ClassRecord::Unsupported {
                members,
                formula_groups,
                calibration_groups: recorded,
                reason,
            } => {
                assert!(!supported);
                assert_eq!((*members, *formula_groups), (open, open));
                assert_eq!(*recorded, calibration_groups);
                assert!(reason.contains("9 calibration formula groups"), "{reason}");
                assert!(reason.contains("cannot support"), "{reason}");
                assert!(bundle.artifact("energy", Class::OpenShell).is_none());
                // The pooled model answers, and the answer says whose it is.
                assert_eq!(adopted.used, Class::Pooled);
                assert_eq!(adopted.estimate, pooled.estimate);
                assert_eq!(adopted.evidence, pooled.evidence);
                let why = adopted.fallback.as_deref().unwrap();
                assert!(
                    why.contains("open-shell class has no held-out model"),
                    "{why}"
                );
                assert!(why.contains("pooled model"), "{why}");
                assert!(why.contains(reason.as_str()), "{why}");
            }
        }
        // The closed-shell model is its own in every case.
        let closed = bundle.adopt("energy", Class::ClosedShell).unwrap();
        assert_eq!(closed.used, Class::ClosedShell);
        assert_eq!(closed.estimate.prediction().sample_count, 12);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_population_that_fills_no_partition_or_no_rank_is_refused_for_every_class() {
    let ctx = Ctx::new();
    // Four formula groups cannot fill the three parts.
    let (source, members) = fixture(&crowd(4), "energy", 0.9);
    let bundle = build(&ctx, &source, &members, 0.9).unwrap();
    match &bundle.quantities()["energy"].classes[&Class::OpenShell] {
        ClassRecord::Unsupported { reason, .. } => {
            assert!(reason.contains("4 formula groups leave a part"), "{reason}");
        }
        ClassRecord::Supported { .. } => panic!("four groups cannot be supported"),
    }
    // Twelve closed-shell groups deal seven to calibration, in the class and
    // in the pool. When the pooled population cannot support the coverage
    // either, nothing is reported for any class.
    let (source, members) = fixture(&crowd(0)[..12], "energy", 0.9);
    let bundle = build(&ctx, &source, &members, 0.9).unwrap();
    for class in Class::ALL {
        let refusal = bundle.adopt("energy", class).unwrap_err();
        assert_eq!(refusal.code(), "INVALID_INPUT");
        assert!(
            refusal.to_string().contains("no width is reported"),
            "{refusal}"
        );
    }
    // And the same twelve at a coverage they do support are fitted.
    let (source, members) = fixture(&crowd(0)[..12], "energy", 0.5);
    let bundle = build(&ctx, &source, &members, 0.5).unwrap();
    assert!(
        bundle
            .adopt("energy", Class::ClosedShell)
            .unwrap()
            .fallback
            .is_none()
    );
    let refused = bundle.adopt("energy", Class::OpenShell).unwrap();
    assert_eq!(refused.used, Class::Pooled);
    assert!(refused.fallback.unwrap().contains("0 formula groups"));
}

/// Apply `change` to the bundle's JSON document and return the new text.
fn edited(json: &str, change: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut document: serde_json::Value = serde_json::from_str(json).unwrap();
    change(&mut document);
    serde_json::to_string(&document).unwrap()
}

fn refusal(ctx: &Ctx, json: &str, source: &Calibration) -> String {
    let error = replay(ctx, json, source).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    error.to_string()
}

/// The mixed fixture's source and its bundle as text.
fn mixed_bundle(ctx: &Ctx) -> (Calibration, String) {
    let (source, members) = fixture(MIXED, "energy", 0.5);
    let json = build(ctx, &source, &members, 0.5)
        .unwrap()
        .to_json()
        .unwrap();
    (source, json)
}

#[test]
fn replay_reproduces_the_bundle_from_its_source() {
    let ctx = Ctx::new();
    let (source, members) = fixture(MIXED, "energy", 0.5);
    let bundle = build(&ctx, &source, &members, 0.5).unwrap();
    let json = bundle.to_json().unwrap();
    let replayed = replay(&ctx, &json, &source).unwrap();
    assert_eq!(replayed.to_json().unwrap(), json);
    assert_eq!(replayed.coverage().to_bits(), 0.5_f64.to_bits());
    assert_eq!(replayed.engine(), "native-test");
    assert_eq!(replayed.provenance(), &provenance());
    for class in Class::ALL {
        assert_eq!(
            replayed.adopt("energy", class).unwrap(),
            bundle.adopt("energy", class).unwrap()
        );
    }
    let document: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(document["schema"], SCHEMA);
    assert_eq!(document["coverage_verified"], false);
    assert_eq!(document["rule"], RULE);
    assert_eq!(document["partition"], PARTITION);
    // No residual is copied into a bundle: they stay in the source file.
    assert!(!json.contains("\"residuals\""));
    let classes = &document["quantities"]["energy"]["classes"];
    assert_eq!(
        classes.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["closed_shell", "open_shell", "pooled"]
    );
    drop((bundle, replayed));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn replay_refuses_a_changed_label_partition_or_cover() {
    let ctx = Ctx::new();
    let (source, json) = mixed_bundle(&ctx);
    // A flipped label.
    let flipped = edited(&json, |d| {
        d["quantities"]["energy"]["members"][0]["class"] = "open_shell".into();
    });
    assert!(refusal(&ctx, &flipped, &source).contains("the label is not"));
    // A flipped multiplicity with its label flipped to match: the labels are
    // self-consistent and the partitions are no longer the rule's.
    let relabelled = edited(&json, |d| {
        let member = &mut d["quantities"]["energy"]["members"][0];
        member["multiplicity"] = 2.into();
        member["class"] = "open_shell".into();
    });
    assert!(refusal(&ctx, &relabelled, &source).contains("partition is not the predeclared"));
    // An observation moved from calibration to training.
    let moved = edited(&json, |d| {
        let plan = &mut d["quantities"]["energy"]["classes"]["closed_shell"]["plan"];
        let name = plan["calibration"].as_array_mut().unwrap().remove(0);
        plan["training"].as_array_mut().unwrap().push(name);
    });
    assert!(refusal(&ctx, &moved, &source).contains("partition is not the predeclared"));
    // A missing class.
    let missing = edited(&json, |d| {
        let classes = d["quantities"]["energy"]["classes"]
            .as_object_mut()
            .unwrap();
        classes.remove("open_shell");
    });
    assert!(refusal(&ctx, &missing, &source).contains("open-shell class is missing"));
    // A member dropped: the cover is no longer exhaustive.
    let dropped = edited(&json, |d| {
        let members = d["quantities"]["energy"]["members"].as_array_mut().unwrap();
        members.pop();
    });
    assert!(refusal(&ctx, &dropped, &source).contains("cover must be exhaustive"));
    // Two members exchanged: the cover is out of the source's order.
    let exchanged = edited(&json, |d| {
        let members = d["quantities"]["energy"]["members"].as_array_mut().unwrap();
        members.swap(0, 1);
    });
    assert!(refusal(&ctx, &exchanged, &source).contains("in the source's order"));
    // A substrate the observation does not name.
    let renamed = edited(&json, |d| {
        d["quantities"]["energy"]["members"][0]["substrate"] = "c-b".into();
    });
    assert!(refusal(&ctx, &renamed, &source).contains("does not name its substrate"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn replay_refuses_altered_evidence_and_another_source() {
    let ctx = Ctx::new();
    let (source, json) = mixed_bundle(&ctx);
    // A tightened half-width, a rewritten validation verdict, a forged
    // identity, another engine and a miscounted population.
    let changes: [(&str, fn(&mut serde_json::Value)); 5] = [
        ("half-width", |d| {
            let models = &mut d["quantities"]["energy"]["classes"]["open_shell"]["models"];
            models["MP2/test"]["half_width"] = 1.0.into();
        }),
        ("validation", |d| {
            let models = &mut d["quantities"]["energy"]["classes"]["open_shell"]["models"];
            models["MP2/test"]["covered_count"] = 1.into();
        }),
        ("hash", |d| {
            let class = &mut d["quantities"]["energy"]["classes"]["pooled"];
            class["source_plan_hash"] = "0".repeat(64).into();
        }),
        ("engine", |d| d["engine"] = "another".into()),
        ("member count", |d| {
            d["quantities"]["energy"]["classes"]["pooled"]["members"] = 12.into();
        }),
    ];
    for (label, change) in changes {
        let message = refusal(&ctx, &edited(&json, change), &source);
        assert!(
            message.contains("disagrees with native replay"),
            "{label}: {message}"
        );
    }
    let certified = edited(&json, |d| d["coverage_verified"] = true.into());
    assert!(refusal(&ctx, &certified, &source).contains("never certifies coverage"));
    for field in ["schema", "rule", "partition"] {
        let other = edited(&json, |d| d[field] = "another/9".into());
        assert!(refusal(&ctx, &other, &source).contains("expected class-calibration/1"));
    }
    let unknown = edited(&json, |d| d["extra"] = 1.into());
    assert!(refusal(&ctx, &unknown, &source).contains("not a class bundle"));
    // Another coverage is another bundle: replayed at the coverage it states,
    // its recorded models are the old coverage's.
    let other = edited(&json, |d| d["coverage"] = 0.25.into());
    assert!(refusal(&ctx, &other, &source).contains("disagrees with native replay"));

    // A residual changed in the source file, in either class.
    for index in [0, 2] {
        let mut changed = source.clone();
        let model = changed.models.get_mut("MP2/test").unwrap();
        model.residuals[index] = f64::from_bits(model.residuals[index].to_bits() + 1);
        *model = ErrorModel::fit(
            "MP2",
            "test",
            "exact fixture",
            "energy",
            model.residuals.clone(),
            0.5,
        )
        .unwrap();
        assert!(refusal(&ctx, &json, &changed).contains("are not the ones this bundle was built"));
    }
    // No source at all for the file the bundle names.
    let error = ClassBundle::from_json(&ctx, &json, &[("another.json", &source)]).unwrap_err();
    assert!(error.to_string().contains("no calibration was supplied"));
    assert!(ClassBundle::from_json(&ctx, "{", &[]).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_inputs_are_refused_and_nothing_is_dropped() {
    let ctx = Ctx::new();
    let (source, members) = fixture(MIXED, "energy", 0.5);
    for coverage in [0.0, 1.0, -0.5, f64::NAN, f64::INFINITY] {
        assert!(build(&ctx, &source, &members, coverage).is_err());
    }
    // One member short, one repeated, one mislabelled, one substrate declared
    // two ways, a formula with stray whitespace.
    assert!(build(&ctx, &source, &members[1..], 0.5).is_err());
    let mut repeated = members.clone();
    repeated[1] = repeated[0].clone();
    assert!(build(&ctx, &source, &repeated, 0.5).is_err());
    let mut mislabelled = members.clone();
    mislabelled[0].class = Class::Pooled;
    assert!(build(&ctx, &source, &mislabelled, 0.5).is_err());
    let mut padded = members.clone();
    padded[0].formula = " C2H6".into();
    assert!(build(&ctx, &source, &padded, 0.5).is_err());
    let twice: Vec<Row> = vec![
        ("s", 1, "A1", 0.0),
        ("s", 2, "A1", 1.0),
        ("t", 1, "B1", 2.0),
    ];
    let (twice_source, mut twice_members) = fixture(&twice, "energy", 0.5);
    // Two observations of one substrate need distinct names to be a source.
    let mut renamed = twice_source.clone();
    renamed.reactions[1] = "obs s again".into();
    twice_members[1].observation = "obs s again".into();
    let error = build(&ctx, &renamed, &twice_members, 0.5).unwrap_err();
    assert!(
        error.to_string().contains("two multiplicities or formulas"),
        "{error}"
    );
    // A source with two models, or with a non-canonical key.
    let mut two = source.clone();
    let second = two.models["MP2/test"].clone();
    two.models.insert("MP2/other".into(), second);
    assert!(build(&ctx, &two, &members, 0.5).is_err());
    // Two inputs for one quantity, and inputs from two engines.
    let input = Input {
        source: &source,
        source_file: "a.json",
        units: ResidualUnits::Hartree,
        members: &members,
    };
    let request = |inputs: &[Input<'_>]| {
        ClassBundle::build(
            &ctx,
            &Request {
                coverage: 0.5,
                provenance: &provenance(),
                inputs,
            },
        )
        .map(|_| ())
    };
    assert!(request(&[input, input]).is_err());
    assert!(request(&[]).is_err());
    let (mut foreign, foreign_members) = fixture(MIXED, "another energy", 0.5);
    let both = |foreign: &Calibration| {
        request(&[
            input,
            Input {
                source: foreign,
                source_file: "b.json",
                units: ResidualUnits::Hartree,
                members: &foreign_members,
            },
        ])
    };
    both(&foreign).unwrap();
    foreign.engine = "another-engine".into();
    assert!(both(&foreign).unwrap_err().to_string().contains("engine"));
    let mut blank = provenance();
    blank.note = "  ".into();
    assert!(
        ClassBundle::build(
            &ctx,
            &Request {
                coverage: 0.5,
                provenance: &blank,
                inputs: &[input],
            },
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_bundle_is_funded_by_its_context_and_stops_when_cancelled() {
    let (source, members) = fixture(MIXED, "energy", 0.5);
    let ctx = Ctx::new();
    let bundle = build(&ctx, &source, &members, 0.5).unwrap();
    // Three artifacts and the bundle's own record stay charged while it lives.
    let held = ctx.memory().used();
    let artifacts: u64 = Class::ALL
        .into_iter()
        .map(|class| bundle.artifact("energy", class).unwrap().retained_bytes())
        .sum();
    assert!(held > artifacts, "{held} {artifacts}");
    let json = bundle.to_json().unwrap();
    drop(bundle);
    assert_eq!(ctx.memory().used(), 0);
    // A quota below what three artifacts need is refused, with nothing left
    // charged.
    let small = Ctx::new().with_memory_limit(artifacts);
    assert_eq!(
        build(&small, &source, &members, 0.5).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    assert_eq!(
        replay(&small, &json, &source).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(build(&cancelled, &source, &members, 0.5).is_err());
    assert!(replay(&cancelled, &json, &source).is_err());
    let oversized = " ".repeat(MAX_JSON_BYTES + 1);
    assert!(replay(&ctx, &oversized, &source).is_err());
}

/// The W4-11 set itself. It is fetched, not redistributed with the repository
/// (`tools/calibrate/fetch-w4-11.py`), so a test that needs it returns early,
/// with a note, where it is absent.
fn w4_11_set() -> Option<String> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/benchmarks/w4-11.json"
    );
    let text = std::fs::read_to_string(path).ok();
    if text.is_none() {
        eprintln!("skipped: {path} is absent; python3 tools/calibrate/fetch-w4-11.py fetches it");
    }
    text
}
const W4_11_ATOMIZATION: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/benchmarks/w4-11-calibration.json"
));
const W4_11_HYDROGENATION: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../data/benchmarks/w4-11-hydrogenation-calibration.json"
));

/// Multiplicity and formula of every W4-11 species, read from the set here
/// and by nothing under test.
fn w4_species() -> BTreeMap<String, Species> {
    use std::fmt::Write;
    let set: serde_json::Value = serde_json::from_str(&w4_11_set().expect("W4-11")).unwrap();
    set["species"]
        .as_array()
        .unwrap()
        .iter()
        .map(|species| {
            let mut counts = BTreeMap::new();
            for line in species["xyz"].as_str().unwrap().lines().skip(2) {
                if let Some(element) = line.split_whitespace().next() {
                    *counts
                        .entry(element.to_ascii_uppercase())
                        .or_insert(0_usize) += 1;
                }
            }
            let formula = counts
                .into_iter()
                .fold(String::new(), |mut label, (element, count)| {
                    write!(label, "{element}{count}").unwrap();
                    label
                });
            (
                species["name"].as_str().unwrap().to_owned(),
                Species {
                    multiplicity: u32::try_from(species["multiplicity"].as_u64().unwrap()).unwrap(),
                    formula,
                },
            )
        })
        .collect()
}

/// The members of a vendored W4-11 calibration, the substrate read from each
/// name: "W4-11 #40 acetaldehyde c o h" or
/// "W4-11 hydrogenation: acetaldehyde + 3 h2 -> 2 ch4 + 1 h2o".
fn w4_members(calibration: &Calibration, species: &BTreeMap<String, Species>) -> Vec<Member> {
    calibration
        .reactions
        .iter()
        .map(|name| {
            let substrate = match name.split_once(": ") {
                Some((_, reaction)) => reaction.split(" + ").next().unwrap(),
                None => name.split_whitespace().nth(2).unwrap(),
            };
            let declared = &species[substrate];
            Member::new(name, substrate, declared.multiplicity, &declared.formula).unwrap()
        })
        .collect()
}

/// The two vendored W4-11 calibrations with their file names, the members of
/// each as this file labels them, and the class sizes: closed, open, pooled.
struct Vendored {
    species: BTreeMap<String, Species>,
    sources: [(&'static str, Calibration, [usize; 3]); 2],
    members: Vec<Vec<Member>>,
}

fn vendored() -> Vendored {
    let species = w4_species();
    let sources = [
        (
            "data/benchmarks/w4-11-hydrogenation-calibration.json",
            Calibration::from_json(W4_11_HYDROGENATION).unwrap(),
            [91_usize, 35, 126],
        ),
        (
            "data/benchmarks/w4-11-calibration.json",
            Calibration::from_json(W4_11_ATOMIZATION).unwrap(),
            [105, 35, 140],
        ),
    ];
    let members = sources
        .iter()
        .map(|(_, source, _)| w4_members(source, &species))
        .collect();
    Vendored {
        species,
        sources,
        members,
    }
}

fn vendored_bundle(ctx: &Ctx, vendored: &Vendored) -> ClassBundle {
    let inputs: Vec<Input<'_>> = vendored
        .sources
        .iter()
        .zip(&vendored.members)
        .map(|((file, source, _), members)| Input {
            source,
            source_file: file,
            units: ResidualUnits::Hartree,
            members,
        })
        .collect();
    ClassBundle::build(
        ctx,
        &Request {
            coverage: 0.9,
            provenance: &provenance(),
            inputs: &inputs,
        },
    )
    .unwrap()
}

/// Hold one population's replayed model to arithmetic done here on the
/// vendored residuals: `own` are the class's members as this file selected
/// them from the set's multiplicities.
fn held_to_independent_arithmetic(
    bundle: &ClassBundle,
    source: &Calibration,
    own: &[&Member],
    class: Class,
) {
    let legacy = source.models.values().next().unwrap();
    let quantity = legacy.quantity.as_str();
    let residual: BTreeMap<&str, f64> = source
        .reactions
        .iter()
        .map(String::as_str)
        .zip(legacy.residuals.iter().copied())
        .collect();
    // Its artifact holds exactly the class's observations, each residual bit
    // for bit.
    let artifact = bundle.artifact(quantity, class).unwrap();
    let held = artifact.source();
    assert_eq!(
        held.reactions,
        own.iter()
            .map(|m| m.observation.clone())
            .collect::<Vec<_>>()
    );
    let held_model = held.models.values().next().unwrap();
    for (name, value) in held.reactions.iter().zip(&held_model.residuals) {
        assert_eq!(value.to_bits(), residual[name.as_str()].to_bits(), "{name}");
    }
    // The partition, recomputed: sorted distinct formulas dealt T C C C V.
    let mut formulas: Vec<&str> = own.iter().map(|m| m.formula.as_str()).collect();
    formulas.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    formulas.dedup();
    let part = |formula: &str| formulas.iter().position(|f| *f == formula).unwrap() % 5;
    let named = |wanted: &dyn Fn(usize) -> bool| -> Vec<String> {
        own.iter()
            .filter(|m| wanted(part(&m.formula)))
            .map(|m| m.observation.clone())
            .collect()
    };
    let plan = artifact.plan();
    assert_eq!(plan.training, named(&|slot| slot == 0));
    assert_eq!(plan.calibration, named(&|slot| (1..=3).contains(&slot)));
    assert_eq!(plan.validation, named(&|slot| slot == 4));
    // Training-only median, one largest score per calibration formula, and
    // the rank for the binary 0.9, which lies just above 9/10:
    // floor(9 (G + 1) / 10) + 1.
    let mut sorted: Vec<f64> = plan
        .training
        .iter()
        .map(|name| residual[name.as_str()])
        .collect();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        sorted[middle - 1].midpoint(sorted[middle])
    };
    let mut largest: BTreeMap<&str, f64> = BTreeMap::new();
    for member in own.iter().filter(|m| (1..=3).contains(&part(&m.formula))) {
        let score = (residual[member.observation.as_str()] - median).abs();
        let entry = largest.entry(member.formula.as_str()).or_insert(0.0);
        *entry = entry.max(score);
    }
    let mut scores: Vec<f64> = largest.values().copied().collect();
    scores.sort_by(f64::total_cmp);
    let rank = 9 * (scores.len() + 1) / 10 + 1;
    assert!(rank <= scores.len());
    let adopted = bundle.adopt(quantity, class).unwrap();
    assert_eq!(adopted.used, class);
    assert!(adopted.fallback.is_none());
    let fitted = adopted.estimate.prediction();
    assert_eq!(fitted.median.to_bits(), median.to_bits());
    assert_eq!(fitted.half_width.to_bits(), scores[rank - 1].to_bits());
    assert_eq!(fitted.sample_count, scores.len());
    assert_eq!(fitted.request.coverage.to_bits(), 0.9_f64.to_bits());
    // The untouched validation part, assessed here.
    let covered = plan
        .validation
        .iter()
        .filter(|name| (residual[name.as_str()] - median).abs() <= scores[rank - 1])
        .count();
    assert_eq!(adopted.evidence.covered, covered);
    assert_eq!(adopted.evidence.validation, plan.validation.len());
    assert_eq!(adopted.evidence.members, own.len());
    assert_eq!(adopted.evidence.calibration_groups, scores.len());
}

#[test]
fn the_vendored_w4_11_residuals_split_by_class_reproduce_independent_arithmetic() {
    if w4_11_set().is_none() {
        return;
    }
    let ctx = Ctx::new();
    let vendored = vendored();
    let species = &vendored.species;
    assert_eq!(species["ch2-trip"].multiplicity, 3);
    assert_eq!(species["ch2-sing"].multiplicity, 1);
    assert_eq!(species["ch2-trip"].formula, species["ch2-sing"].formula);
    let bundle = vendored_bundle(&ctx, &vendored);
    for ((_, source, counts), members) in vendored.sources.iter().zip(&vendored.members) {
        let mut union = BTreeSet::new();
        for (class, expected_members) in Class::ALL.into_iter().zip(counts) {
            // The class's observations, selected here from the set's own
            // multiplicities.
            let own: Vec<&Member> = members
                .iter()
                .filter(|member| match class {
                    Class::ClosedShell => species[&member.substrate].multiplicity == 1,
                    Class::OpenShell => species[&member.substrate].multiplicity != 1,
                    Class::Pooled => true,
                })
                .collect();
            assert_eq!(own.len(), *expected_members, "{}", class.label());
            held_to_independent_arithmetic(&bundle, source, &own, class);
            if class != Class::Pooled {
                for member in own {
                    assert!(
                        union.insert(member.observation.clone()),
                        "{} is in two classes",
                        member.observation
                    );
                }
            }
        }
        // Closed and open together are the vendored observations, each once.
        assert_eq!(union.len(), source.reactions.len());
        assert!(source.reactions.iter().all(|name| union.contains(name)));
    }
    drop(bundle);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_w4_11_bundle_replays_and_is_held_to_the_set() {
    if w4_11_set().is_none() {
        return;
    }
    let ctx = Ctx::new();
    let vendored = vendored();
    let bundle = vendored_bundle(&ctx, &vendored);
    bundle.hold_to_population(&vendored.species).unwrap();
    // Replay from the vendored residuals.
    let json = bundle.to_json().unwrap();
    let pairs: Vec<(&str, &Calibration)> = vendored
        .sources
        .iter()
        .map(|(file, source, _)| (*file, source))
        .collect();
    let replayed = ClassBundle::from_json(&ctx, &json, &pairs).unwrap();
    assert_eq!(replayed.to_json().unwrap(), json);
    // A species whose multiplicity the set declares otherwise, and one the
    // set does not have.
    let mut other = vendored.species.clone();
    other.get_mut("o2").unwrap().multiplicity = 1;
    let error = bundle.hold_to_population(&other).unwrap_err();
    assert!(error.to_string().contains("\"o2\""), "{error}");
    other = vendored.species.clone();
    other.remove("acetaldehyde");
    assert!(bundle.hold_to_population(&other).is_err());
    // The vendored same-sample summaries are untouched by any of this.
    for (_, source, _) in &vendored.sources {
        let legacy = source.models.values().next().unwrap();
        let refit = crate::interval(&legacy.residuals, legacy.coverage).unwrap();
        assert_eq!(refit.median.to_bits(), legacy.median.to_bits());
        assert_eq!(refit.half_width.to_bits(), legacy.half_width.to_bits());
    }
    drop((bundle, replayed));
    assert_eq!(ctx.memory().used(), 0);
}
