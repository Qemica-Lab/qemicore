//! Graph mechanics that need no calculation: names, references, kinds,
//! cycles, order and identity.

use super::*;

const WATER: &str = "O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469";

fn graph(steps: &str) -> GraphSpec {
    GraphSpec::from_json(&format!(
        r#"{{"defaults":{{"method":{{"method":"HF","basis":"STO-3G"}}}},"step":[{steps}]}}"#
    ))
    .expect("graph")
}

fn chain() -> &'static str {
    r#"{"name":"opt","mol":{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"},"task":{"prop":"optimize"}},
       {"name":"freq","geometry_from":"opt","task":{"prop":"frequencies"}},
       {"name":"sp","geometry_from":"opt","task":{"prop":"energy"}}"#
}

fn refusal(steps: &str) -> String {
    let error = check(&graph(steps)).expect_err("refused");
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    error.to_string()
}

#[test]
fn the_order_follows_the_dependencies_and_then_the_alphabet() {
    let checked = check(&graph(chain())).expect("checks");
    assert_eq!(checked.order(), ["opt", "freq", "sp"]);
    assert_eq!(checked.edges().len(), 2);
    assert!(
        checked
            .edges()
            .iter()
            .all(|e| e.from == "opt" && e.kind == "geometry")
    );
}

#[test]
fn identity_ignores_step_order_and_spelled_out_defaults_and_follows_resolved_fields() {
    let forward = check(&graph(chain())).expect("checks");
    let reversed = check(&graph(
        r#"{"name":"sp","geometry_from":"opt","task":{"prop":"energy"}},
           {"name":"freq","geometry_from":"opt","task":{"prop":"frequencies"}},
           {"name":"opt","mol":{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"},"task":{"prop":"optimize"}}"#,
    ))
    .expect("checks");
    assert_eq!(forward.hash(), reversed.hash());
    assert_eq!(forward.id().len(), 8);

    // A setting spelled out at its resolved default is the same graph.
    let resolved =
        crate::settings::canonical_spec(&forward.stand_in("sp").expect("stand-in").expect("a job"))
            .expect("resolves");
    let convergence = resolved.engine.convergence.expect("a resolved convergence");
    let spelled = check(&graph(&format!(
        r#"{{"name":"opt","mol":{{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"}},"task":{{"prop":"optimize"}}}},
           {{"name":"freq","geometry_from":"opt","task":{{"prop":"frequencies"}}}},
           {{"name":"sp","geometry_from":"opt","task":{{"prop":"energy"}},
             "method":{{"method":"HF","basis":"STO-3G"}},"engine":{{"convergence":{convergence:e}}}}}"#
    )))
    .expect("checks");
    assert_eq!(forward.hash(), spelled.hash());

    // Any resolved field changes it: a setting, a dependency, a structure.
    for changed in [
        chain().replace(
            r#""name":"sp","geometry_from":"opt","task":{"prop":"energy"}"#,
            r#""name":"sp","geometry_from":"opt","task":{"prop":"energy"},"engine":{"convergence":1e-5}"#,
        ),
        chain().replace("0.117", "0.118"),
        chain().replace(r#""name":"sp","geometry_from":"opt""#, r#""name":"sp","mol":{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"}"#),
        chain().replace(r#""name":"sp""#, r#""name":"single""#),
    ] {
        let other = check(&graph(&changed)).expect("checks");
        assert_ne!(forward.hash(), other.hash(), "{changed}");
    }
}

#[test]
fn unknown_references_wrong_kinds_and_cycles_are_refused_by_name() {
    let unknown =
        refusal(r#"{"name":"freq","geometry_from":"nowhere","task":{"prop":"frequencies"}}"#);
    assert!(
        unknown.contains("\"freq\"") && unknown.contains("\"nowhere\""),
        "{unknown}"
    );

    let wrong = refusal(&format!(
        r#"{{"name":"e","mol":{{"geom":{WATER:?}}},"task":{{"prop":"energy"}}}},
           {{"name":"freq","geometry_from":"e","task":{{"prop":"frequencies"}}}}"#
    ));
    assert!(
        wrong.contains("\"freq\"") && wrong.contains("\"e\"") && wrong.contains("\"energy\""),
        "{wrong}"
    );

    let cycle = refusal(
        r#"{"name":"a","geometry_from":"b","task":{"prop":"optimize"}},
           {"name":"b","geometry_from":"a","task":{"prop":"optimize"}}"#,
    );
    assert!(cycle.contains("a, b") && cycle.contains("cycle"), "{cycle}");

    let species = refusal(&format!(
        r#"{{"name":"opt","mol":{{"geom":{WATER:?}}},"task":{{"prop":"optimize"}}}},
           {{"name":"k","task":{{"prop":"equilibrium"}},
             "species":[{{"label":"A","from":"opt","coefficient":-1}}]}}"#
    ));
    assert!(
        species.contains("frequencies") && species.contains("\"optimize\""),
        "{species}"
    );

    let end = refusal(&format!(
        r#"{{"name":"opt","mol":{{"geom":{WATER:?}}},"task":{{"prop":"optimize"}}}},
           {{"name":"freq","geometry_from":"opt:forward","task":{{"prop":"frequencies"}}}}"#
    ));
    assert!(end.contains("one structure"), "{end}");

    let space = refusal(&format!(
        r#"{{"name":"e","mol":{{"geom":{WATER:?}}},"task":{{"prop":"energy"}}}},
           {{"name":"q","mol":{{"geom":{WATER:?}}},"active_space_from":"e","task":{{"prop":"resource"}}}}"#
    ));
    assert!(
        space.contains("active space") && space.contains("\"e\""),
        "{space}"
    );
}

#[test]
fn malformed_steps_are_refused_by_name() {
    let twice = refusal(&format!(
        r#"{{"name":"a","mol":{{"geom":{WATER:?}}}}},{{"name":"a","mol":{{"geom":{WATER:?}}}}}"#
    ));
    assert!(twice.contains("used twice"), "{twice}");
    let name = refusal(&format!(r#"{{"name":"a b","mol":{{"geom":{WATER:?}}}}}"#));
    assert!(name.contains("not a step name"), "{name}");
    let bare = refusal(r#"{"name":"a","task":{"prop":"energy"}}"#);
    assert!(bare.contains("no structure"), "{bare}");
    let both = refusal(&format!(
        r#"{{"name":"opt","mol":{{"geom":{WATER:?}}},"task":{{"prop":"optimize"}}}},
           {{"name":"e","mol":{{"geom":{WATER:?}}},"geometry_from":"opt"}}"#
    ));
    assert!(both.contains("one or the other"), "{both}");
    let engine = refusal(&format!(
        r#"{{"name":"a","mol":{{"geom":{WATER:?}}},
             "task":{{"prop":"energy","force_cost":{{"tolerance":1e-4}}}}}}"#
    ));
    assert!(
        engine.contains("\"a\"") && engine.contains("refused before it runs"),
        "{engine}"
    );
    let empty = check(&GraphSpec::from_json("{}").expect("parses")).expect_err("no steps");
    assert!(empty.to_string().contains("no step"));
    // An unknown key inside a step is a parse failure, not an ignored request.
    assert!(GraphSpec::from_json(r#"{"step":[{"name":"a","geometry":"x"}]}"#).is_err());
}

#[test]
fn the_structure_text_is_the_documented_one() {
    let text = geometry_text(
        &["O".to_owned(), "H".to_owned()],
        &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.889_726_124_626_2]],
    );
    let angstrom = Length::bohr(1.889_726_124_626_2).as_angstrom();
    assert_eq!(text, format!("2\n\nO 0 0 0\nH 0 0 {angstrom}\n"));
}

#[test]
fn toml_and_json_are_one_document() {
    let toml = r#"
[defaults.method]
method = "HF"
basis = "STO-3G"

[[step]]
name = "opt"
[step.mol]
geom = "O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"
[step.task]
prop = "optimize"

[[step]]
name = "freq"
geometry_from = "opt"
[step.task]
prop = "frequencies"

[[step]]
name = "sp"
geometry_from = "opt"
[step.task]
prop = "energy"
"#;
    let parsed = GraphSpec::from_toml(toml).expect("toml");
    assert_eq!(parsed, graph(chain()));
    assert_eq!(
        check(&parsed).expect("checks").hash(),
        check(&graph(chain())).expect("checks").hash()
    );
}
