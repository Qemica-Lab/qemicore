use super::*;
use qemicore_uq::calibration::split::{Artifact, PLAN_SCHEMA, Plan, Unit};
use qemicore_uq::estimator::ResidualUnits;
use std::sync::atomic::{AtomicU64, Ordering};

const MINIMAL: &str = include_str!("../../../../tests/fixtures/benchmark-set-minimal.json");

/// Hartree per kcal/mol, written out here so the tests do not take the
/// conversion from the code they are checking.
const KCAL_PER_HARTREE: f64 = 627.509_474_063_1;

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

fn minimal() -> serde_json::Value {
    serde_json::from_str(MINIMAL).unwrap()
}

/// Validate a document at the default coverage; the error text on refusal.
fn check(document: &serde_json::Value, coverage: f64) -> std::result::Result<(), String> {
    parse(document.to_string().as_bytes())
        .and_then(|set| validate(&set, reference_rung(), coverage))
        .map_err(|e| e.to_string())
}

fn refused(document: &serde_json::Value, expected: &str) {
    let error = check(document, 0.9).expect_err(expected);
    assert!(error.contains(expected), "{expected:?} not in {error:?}");
}

static NEXT: AtomicU64 = AtomicU64::new(0);

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "qemicore-ingest-unit-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&dir).unwrap();
    dir
}

#[test]
fn the_synthetic_fixture_is_accepted_at_the_default_coverage() {
    check(&minimal(), super::super::COVERAGE).unwrap();
    // Nine reactions are exactly enough for 90% (rank 9 of 9) and one short of
    // 95% (rank 10 of 9): known before any species runs.
    let error = check(&minimal(), 0.95).unwrap_err();
    assert!(error.contains("9 residuals cannot support 95%"), "{error}");
}

/// The vendored set passes the parser, and its balance is established here by
/// counting element symbols in the raw JSON, not by the code under test.
#[test]
fn the_vendored_w4_11_parses_and_every_reaction_balances() {
    let Some(w4) = w4_11_set() else { return };
    let set = parse(w4.as_bytes()).unwrap();
    assert_eq!(set.name, "W4-11");
    assert_eq!(set.quantity, "total atomization energy");
    assert_eq!(set.species.len(), 152);
    assert_eq!(set.reactions.len(), 140);
    validate(&set, reference_rung(), 0.9).unwrap();

    let raw: serde_json::Value = serde_json::from_str(&w4).unwrap();
    let mut atoms: BTreeMap<&str, (BTreeMap<String, i64>, i64)> = BTreeMap::new();
    for species in raw["species"].as_array().unwrap() {
        let mut counts = BTreeMap::new();
        for line in species["xyz"].as_str().unwrap().lines().skip(2) {
            let symbol = line.split_whitespace().next().unwrap().to_ascii_lowercase();
            *counts.entry(symbol).or_insert(0) += 1;
        }
        assert_eq!(
            counts.values().sum::<i64>(),
            species["atoms"].as_i64().unwrap()
        );
        atoms.insert(
            species["name"].as_str().unwrap(),
            (counts, species["charge"].as_i64().unwrap()),
        );
    }
    for reaction in raw["reactions"].as_array().unwrap() {
        let mut net: BTreeMap<String, i64> = BTreeMap::new();
        let mut charge = 0;
        let systems = reaction["systems"].as_array().unwrap();
        let coefficients = reaction["stoichiometry"].as_array().unwrap();
        assert_eq!(systems.len(), coefficients.len());
        for (name, coefficient) in systems.iter().zip(coefficients) {
            let (counts, species_charge) = &atoms[name.as_str().unwrap()];
            let coefficient = coefficient.as_i64().unwrap();
            for (symbol, count) in counts {
                *net.entry(symbol.clone()).or_insert(0) += coefficient * count;
            }
            charge += coefficient * species_charge;
        }
        assert!(net.values().all(|n| *n == 0), "{reaction}: {net:?}");
        assert_eq!(charge, 0, "{reaction}");
    }

    // One hydrogen short on AlH3 -> Al + 3 H, and the same check refuses it.
    let mut broken = raw.clone();
    assert_eq!(broken["reactions"][1]["systems"][0], "alh3");
    broken["reactions"][1]["stoichiometry"][2] = 2.into();
    let error = check(&broken, 0.9).unwrap_err();
    assert!(error.contains("benchmark.reactions[#2]"), "{error}");
    assert!(error.contains("not balanced"), "{error}");
    assert!(error.contains("H:-1"), "{error}");
}

/// The request text the vendored W4-11 calibration was measured with, as
/// `w4.rs` wrote it before the job was shared: the geometry under Rust's
/// `{:?}`, the level here as literals.
fn request_as_w4_11_was_measured(xyz: &str, charge: i32, multiplicity: u32) -> String {
    format!(
        r#"{{"mol":{{"geom":{xyz:?},"charge":{charge},"mult":{multiplicity}}},"method":{{"method":"MP2","basis":"cc-pV[DT]Z"}},"engine":{{"fock":"df"}}}}"#
    )
}

/// The shared job now builds its request as a JSON value. For every species of
/// the vendored set it is the job the old text gave, to the content hash, so
/// the W4-11 path measures what it measured.
#[test]
fn the_shared_job_is_the_request_w4_11_was_measured_with() {
    let Some(w4) = w4_11_set() else { return };
    let set = parse(w4.as_bytes()).unwrap();
    assert_eq!(reference_rung().method, "MP2");
    assert_eq!(reference_rung().basis, "cc-pV[DT]Z");
    for species in &set.species {
        let shared = super::super::w4::job(
            &species.xyz,
            species.charge,
            species.multiplicity,
            reference_rung(),
        )
        .unwrap();
        let independent = JobSpec::from_json(&request_as_w4_11_was_measured(
            &species.xyz,
            species.charge,
            species.multiplicity,
        ))
        .unwrap();
        assert_eq!(shared, independent, "{}", species.name);
        assert_eq!(
            shared.content_hash().unwrap(),
            independent.content_hash().unwrap()
        );
        assert_eq!(shared.mol.geom, species.xyz);
        assert_eq!(shared.mol.format, None);
    }
}

/// A counted XYZ block may say anything on its comment line. Rust writes a
/// combining accent as `\u{301}`, which is not a JSON escape, so the old text
/// was no request at all for such a species; the shared job carries it.
#[test]
fn a_comment_line_json_must_escape_reaches_the_job_unchanged() {
    for comment in ["cafe\u{301}", "tab\there", "quote \" and \\", "nul \0 byte"] {
        let xyz = format!("2\n{comment}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.75\n");
        let shared = super::super::w4::job(&xyz, 0, 1, reference_rung()).unwrap();
        assert_eq!(shared.mol.geom, xyz, "{comment:?}");
        let mut set = minimal();
        assert_eq!(set["species"][2]["name"], "h2");
        set["species"][2]["xyz"] = xyz.clone().into();
        check(&set, 0.9).unwrap();
        // The same molecule as the fixture's own h2, whose comment is plain.
        let parsed = parse(set.to_string().as_bytes()).unwrap();
        let plain = parse(MINIMAL.as_bytes()).unwrap();
        let (with, without) = (species(&parsed).unwrap(), species(&plain).unwrap());
        assert_eq!(with["h2"].molecule.atoms, without["h2"].molecule.atoms);
    }
    // What the old text made of the accent and of the NUL.
    for comment in ["cafe\u{301}", "nul \0 byte"] {
        let xyz = format!("2\n{comment}\nH 0.0 0.0 0.0\nH 0.0 0.0 0.75\n");
        assert!(JobSpec::from_json(&request_as_w4_11_was_measured(&xyz, 0, 1)).is_err());
    }
}

#[test]
fn an_unbalanced_reaction_is_refused_for_atoms_and_for_charge() {
    let mut atoms = minimal();
    atoms["reactions"][0]["stoichiometry"][1] = 3.into();
    refused(&atoms, "benchmark.reactions[#1]");
    refused(
        &atoms,
        "h2 h is not balanced; products minus reactants leave H:+1",
    );

    // He -> He+ conserves the atom and not the charge.
    let mut charge = minimal();
    charge["species"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "name": "he+", "charge": 1, "multiplicity": 2, "xyz": "He 0.0 0.0 0.0\n"
        }));
    charge["reactions"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "index": 10, "systems": ["he", "he+"], "stoichiometry": [-1, 1],
            "reference_kcal_mol": 1.0
        }));
    refused(
        &charge,
        "he he+ is not balanced; products minus reactants leave charge:+1",
    );
}

#[test]
fn species_that_are_unknown_duplicated_or_unused_are_refused() {
    let mut unknown = minimal();
    unknown["reactions"][0]["systems"][1] = "d".into();
    refused(&unknown, "benchmark.reactions[#1]: unknown species \"d\"");

    let mut duplicate = minimal();
    let again = duplicate["species"][2].clone();
    duplicate["species"].as_array_mut().unwrap().push(again);
    refused(&duplicate, "duplicate species \"h2\"");

    let mut unused = minimal();
    unused["species"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({
            "name": "he-spare", "charge": 0, "multiplicity": 1, "xyz": "He 0.0 0.0 0.0\n"
        }));
    refused(&unused, "\"he-spare\" is in no reaction");
}

/// The molecule reader knows H-Rn; which of K-Rn the rung's cc-pVDZ and
/// cc-pVTZ cover is the basis library's business, so the element is found
/// rather than named. An element the rung has no basis for is refused with
/// every species/basis pair it is missing from; one the reader itself does not
/// know (francium, past radon) is refused one step earlier, with its species.
#[test]
fn an_element_the_rung_has_no_basis_for_is_refused_with_its_species() {
    let with = |symbol: &str| {
        let mut set = minimal();
        for (name, bond) in [("x2", "2.0"), ("x2-long", "2.4")] {
            set["species"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "name": name, "charge": 0, "multiplicity": 1,
                    "xyz": format!("{symbol} 0.0 0.0 0.0\n{symbol} 0.0 0.0 {bond}\n")
                }));
        }
        set["reactions"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "index": 10, "systems": ["x2", "x2-long"], "stoichiometry": [-1, 1],
                "reference_kcal_mol": 1.0
            }));
        set
    };
    let bases = ["cc-pVDZ", "cc-pVTZ"];
    let coverage: Vec<Vec<u32>> = bases
        .iter()
        .map(|b| qemicore_basis::library::covered_elements(b).unwrap())
        .collect();
    let missing = |z: u32| -> Vec<&str> {
        bases
            .iter()
            .zip(&coverage)
            .filter(|(_, covered)| !covered.contains(&z))
            .map(|(b, _)| *b)
            .collect()
    };
    for z in 19..=qemicore_mol::element::MAX_Z {
        let symbol = qemicore_mol::element::symbol(z).unwrap();
        let gaps = missing(z);
        if gaps.is_empty() {
            check(&with(symbol), 0.9).unwrap_or_else(|e| panic!("{symbol}: {e}"));
            continue;
        }
        let error = check(&with(symbol), 0.9).unwrap_err();
        assert!(
            error.starts_with(&format!(
                "unsupported: {} species/basis pairs",
                2 * gaps.len()
            )),
            "{error}"
        );
        for basis in &gaps {
            for name in ["x2", "x2-long"] {
                let pair = format!("{name}/{basis}");
                assert!(error.contains(&pair), "{pair} not in {error}");
            }
        }
        assert!(!error.contains("h2/"), "{error}");
    }
    // The same set with an element the bases cover is accepted.
    check(&with("Ne"), 0.9).unwrap();
    refused(&with("Fr"), "benchmark.species[x2]");
}

#[test]
fn malformed_sets_are_refused_field_by_field() {
    let edit = |path: &[&str], value: serde_json::Value| {
        let mut set = minimal();
        let mut target = &mut set;
        for key in path {
            target = match key.parse::<usize>() {
                Ok(index) => &mut target[index],
                Err(_) => &mut target[*key],
            };
        }
        *target = value;
        set
    };
    for (path, value, expected) in [
        (vec!["schema"], "benchmark/0.2".into(), "benchmark.schema"),
        (vec!["units"], "kJ/mol".into(), "nothing is converted"),
        (vec!["name"], " padded".into(), "benchmark.name"),
        (vec!["quantity"], "".into(), "benchmark.quantity"),
        (vec!["species"], serde_json::json!([]), "0 species"),
        (vec!["reactions"], serde_json::json!([]), "0 reactions"),
        (
            vec!["species", "2", "name"],
            "h 2".into(),
            "inner whitespace",
        ),
        (
            vec!["species", "2", "atoms"],
            3.into(),
            "declares 3 atoms and its geometry has 2",
        ),
        // Two electrons cannot be a doublet.
        (
            vec!["species", "2", "multiplicity"],
            2.into(),
            "benchmark.species[h2]",
        ),
        (
            vec!["species", "2", "xyz"],
            "H 0 0 0\nH 0 0\n".into(),
            "benchmark.species[h2]",
        ),
        (
            vec!["species", "2", "frozen_core"],
            true.into(),
            "unknown field `frozen_core`",
        ),
        (
            vec!["reactions", "0", "reference_hartree"],
            0.1.into(),
            "unknown field",
        ),
        (
            vec!["reactions", "1", "index"],
            1.into(),
            "duplicate reaction index 1",
        ),
        (
            vec!["reactions", "0", "stoichiometry"],
            serde_json::json!([-1]),
            "pair one to one",
        ),
        (
            vec!["reactions", "0", "stoichiometry", "1"],
            0.into(),
            "coefficient 0 of \"h\"",
        ),
        (
            vec!["reactions", "0", "stoichiometry", "1"],
            4096.into(),
            "at most 1024",
        ),
        (
            vec!["reactions", "0", "systems", "1"],
            "h2".into(),
            "names \"h2\" twice",
        ),
    ] {
        refused(&edit(&path, value), expected);
    }
    assert!(
        parse(b"\xff")
            .unwrap_err()
            .to_string()
            .contains("not UTF-8")
    );
    assert!(
        parse(b"[]")
            .unwrap_err()
            .to_string()
            .contains("not a benchmark/0.1")
    );
}

/// What the file's text can show about a geometry is refused with the species
/// before any job exists: the rows below never reach a calculation.
#[test]
fn geometries_that_are_not_one_xyz_molecule_are_refused_by_species() {
    for (xyz, expected) in [
        // Two atoms in one place: the executor's refusal, made before any run.
        (
            "H 0 0 0\nH 0 0 0\n",
            "benchmark.species[h2]: invalid input: mol.geom: atoms 0 and 1 are coincident",
        ),
        ("2\nh2\nH 0 0 0\nH 0 0 0.0\n", "are coincident"),
        // A comment line the engine's format detection reads as PDB: the job,
        // which carries no format, would be refused as ambiguous.
        (
            "2\nHEADER line\nH 0 0 0\nH 0 0 0.75\n",
            "benchmark.species[h2]: the geometry is not recognised as XYZ and nothing else \
             (it matches no structure format, or more than one). Its job is sent without a \
             format and benchmark/0.1 has no field for one",
        ),
        // A Z-matrix is a geometry, and not one this schema carries.
        ("H\nH 1 0.75\n", "(it reads as ZMatrix)"),
    ] {
        let mut set = minimal();
        assert_eq!(set["species"][2]["name"], "h2");
        set["species"][2]["xyz"] = xyz.into();
        refused(&set, expected);
    }
    // Why the comment line matters: the job for that text is one the engine
    // refuses as ambiguous, and a species cannot name its format to settle it.
    let header = "2\nHEADER line\nH 0 0 0\nH 0 0 0.75\n";
    let spec = super::super::w4::job(header, 0, 1, reference_rung()).unwrap();
    let error = qemicore_workflow::plan_with_ctx(&Ctx::new(), &spec)
        .expect_err("ambiguous to the engine")
        .to_string();
    assert!(error.contains("structure formats at once"), "{error}");
    // A millionth of an Angstrom is not one place by the reader's rule, so
    // this one is accepted as a file. What it does when it runs is the
    // subject of a test of the command, which has to run it to find out.
    let mut near = minimal();
    near["species"][2]["xyz"] = "H 0 0 0\nH 0 0 0.000001\n".into();
    check(&near, 0.9).unwrap();
}

/// The compile-time claim that a set inside the input limits cannot outgrow
/// the output limit rests on a per-reaction and per-species allowance. Here a
/// set of the longest names and the most reactions is written out, and the
/// document is inside that allowance.
#[test]
fn the_largest_names_and_reaction_count_stay_inside_the_output_allowance() {
    // Quotes double under escaping, which is the worst a validated name does.
    let long = |tail: &str| format!("{}{tail}", "\"".repeat(MAX_NAME_BYTES - 2));
    let mut set = minimal();
    set["name"] = long("-s").into();
    set["species"] = serde_json::json!([
        {"name": long("-a"), "charge": 0, "multiplicity": 1, "xyz": "H 0 0 0\nH 0 0 0.75\n"},
        {"name": long("-b"), "charge": 0, "multiplicity": 1, "xyz": "H 0 0 0\nH 0 0 0.95\n"}
    ]);
    set["reactions"] = (1..=MAX_REACTIONS)
        .map(|index| {
            serde_json::json!({
                "index": index, "systems": [long("-a"), long("-b")], "stoichiometry": [-1, 1],
                "reference_kcal_mol": 10.0
            })
        })
        .collect();
    let bytes = set.to_string();
    let parsed = parse(bytes.as_bytes()).unwrap();
    validate(&parsed, reference_rung(), 0.9).unwrap();
    let measured: BTreeMap<String, Measured> = [(long("-a"), -1.17), (long("-b"), -1.15)]
        .into_iter()
        .map(|(name, total)| {
            let measured = Measured {
                run_id: "0123abcd".into(),
                total,
                warnings: vec!["SOME_WARNING_CODE".into(); 8],
            };
            (name, measured)
        })
        .collect();
    let hash = "f".repeat(64);
    let text = document(&parsed, &hash, &hash, reference_rung(), 0.9, &measured).unwrap();
    let allowance = bytes.len()
        + parsed.reactions.len() * (2 * MAX_NAME_BYTES + 96)
        + parsed.species.len() * (2 * MAX_NAME_BYTES + 512)
        + (64 << 10);
    assert!(text.len() <= allowance, "{} over {allowance}", text.len());
    assert!(text.len() <= MAX_OUTPUT_BYTES);
    // And the allowance is not slack by an order of magnitude.
    assert!(text.len() > allowance / 2, "{} of {allowance}", text.len());
}

/// Every reaction placed, each in a group of its own under a short label: the
/// smallest plan `calibrate split` accepts for a calibration, in names.
fn smallest_plan(calibration: &Calibration) -> Plan {
    let names = &calibration.reactions;
    Plan {
        schema: PLAN_SCHEMA.into(),
        dataset: calibration.reference.clone(),
        system_class: "synthetic-not-a-population".into(),
        units: ResidualUnits::Hartree,
        coverage: 0.5,
        training: names[..2].to_vec(),
        calibration: names[2..names.len() - 2].to_vec(),
        validation: names[names.len() - 2..].to_vec(),
        groups: names
            .iter()
            .enumerate()
            .map(|(k, name)| (name.clone(), k.to_string()))
            .collect(),
        unit: Unit::Observation,
    }
}

/// `ingest-set` writes sets that `calibrate split` will not read: split allows
/// one MiB for the names of a source and its plan, and a plan names every
/// reaction twice more. The count printed at ingest time is the bytes of the
/// names as written, and three times it over the budget is a set split refuses.
#[test]
fn reaction_names_past_a_third_of_splits_budget_are_refused_by_split() {
    let with = |reactions: usize| {
        let long = |tail: &str| format!("{}{tail}", "n".repeat(198));
        let mut set = minimal();
        set["species"] = serde_json::json!([
            {"name": long("-a"), "charge": 0, "multiplicity": 1, "xyz": "H 0 0 0\nH 0 0 0.75\n"},
            {"name": long("-b"), "charge": 0, "multiplicity": 1, "xyz": "H 0 0 0\nH 0 0 0.95\n"}
        ]);
        set["reactions"] = (1..=reactions)
            .map(|index| {
                serde_json::json!({
                    "index": index, "systems": [long("-a"), long("-b")],
                    "stoichiometry": [-1, 1], "reference_kcal_mol": 10.0
                })
            })
            .collect();
        let parsed = parse(set.to_string().as_bytes()).unwrap();
        validate(&parsed, reference_rung(), 0.9).unwrap();
        let measured: BTreeMap<String, Measured> = [(long("-a"), -1.17), (long("-b"), -1.15)]
            .into_iter()
            .map(|(name, total)| {
                let measured = Measured {
                    run_id: "0123abcd".into(),
                    total,
                    warnings: Vec::new(),
                };
                (name, measured)
            })
            .collect();
        let text = document(&parsed, "s", "e", reference_rung(), 0.9, &measured).unwrap();
        let calibration = Calibration::from_json(&text).unwrap();
        // The count against the names in the document, added up here.
        let written: usize = calibration.reactions.iter().map(String::len).sum();
        assert_eq!(reaction_name_bytes(&parsed), written);
        let built = Artifact::build(&Ctx::new(), &calibration, &smallest_plan(&calibration));
        (written, built.map(|_| ()).map_err(|e| e.to_string()))
    };
    // 424 bytes a name. 700 of them are under a third of a MiB and split reads
    // the output; 900 are over a third, under a half, and split refuses.
    let (small, accepted) = with(700);
    assert!(3 * small < SPLIT_NAME_BUDGET, "{small}");
    accepted.unwrap();
    let (large, refused) = with(900);
    assert!(
        3 * large > SPLIT_NAME_BUDGET && 2 * large < SPLIT_NAME_BUDGET,
        "{large}"
    );
    let error = refused.unwrap_err();
    assert!(error.contains("split metadata exceeds one MiB"), "{error}");

    // The synthetic fixture is three orders of magnitude inside it.
    let fixture = parse(MINIMAL.as_bytes()).unwrap();
    let by_hand: usize = minimal()["reactions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|reaction| {
            let systems: Vec<&str> = reaction["systems"]
                .as_array()
                .unwrap()
                .iter()
                .map(|name| name.as_str().unwrap())
                .collect();
            format!(
                "synthetic-minimal #{} {}",
                reaction["index"],
                systems.join(" ")
            )
            .len()
        })
        .sum();
    assert_eq!(reaction_name_bytes(&fixture), by_hand);
    assert!(3_000 * by_hand < SPLIT_NAME_BUDGET);
}

/// Every job is admitted against the memory ceiling before the first one runs.
#[test]
fn a_species_that_does_not_fit_the_memory_ceiling_is_refused_by_name() {
    let set = parse(MINIMAL.as_bytes()).unwrap();
    let planned = plan(
        &Ctx::new().with_memory_limit(MEMORY_LIMIT),
        &set,
        reference_rung(),
    )
    .unwrap();
    assert_eq!(planned.len(), 7);
    let ids: BTreeSet<&str> = planned.iter().map(|job| job.run_id.as_str()).collect();
    assert_eq!(ids.len(), 7, "seven different jobs");
    let error = plan(
        &Ctx::new().with_memory_limit(1 << 10),
        &set,
        reference_rung(),
    )
    .err()
    .expect("a kilobyte holds no job")
    .to_string();
    assert!(error.contains("benchmark.species[h]"), "{error}");
    assert!(error.contains("nothing was run"), "{error}");
}

#[test]
fn the_command_line_is_checked_before_anything_is_read() {
    let parse = |args: &[&str]| {
        arguments(&args.iter().map(|a| (*a).to_string()).collect::<Vec<_>>())
            .map_err(|e| e.to_string())
    };
    let plain = parse(&["ingest-set", "set.json", "out.json"]).unwrap();
    assert_eq!(
        plain.checkpoint,
        PathBuf::from("set.json.ingest-checkpoint.json")
    );
    assert!((plain.coverage - 0.9).abs() < f64::EPSILON);
    let full = parse(&[
        "ingest-set",
        "set.json",
        "out.json",
        "--checkpoint",
        "c.json",
        "--coverage",
        "0.5",
    ])
    .unwrap();
    assert_eq!(full.checkpoint, PathBuf::from("c.json"));
    assert!((full.coverage - 0.5).abs() < f64::EPSILON);
    for args in [
        vec!["ingest-set"],
        vec!["ingest-set", "set.json"],
        vec!["ingest-set", "--coverage", "0.5"],
        vec!["ingest-set", "set.json", "out.json", "extra.json"],
        vec!["ingest-set", "set.json", "out.json", "--coverage"],
        vec!["ingest-set", "set.json", "out.json", "--coverage", "1"],
        vec!["ingest-set", "set.json", "out.json", "--coverage", "NaN"],
        vec!["ingest-set", "set.json", "out.json", "--limit", "2"],
        vec![
            "ingest-set",
            "set.json",
            "out.json",
            "--coverage",
            "0.5",
            "--coverage",
            "0.6",
        ],
        vec![
            "ingest-set",
            "set.json",
            "out.json",
            "--checkpoint",
            "--coverage",
        ],
        vec!["ingest-set", "set.json", "set.json"],
        vec![
            "ingest-set",
            "set.json",
            "out.json",
            "--checkpoint",
            "out.json",
        ],
        vec![
            "ingest-set",
            "set.json",
            "out.json",
            "--checkpoint",
            "set.json",
        ],
    ] {
        assert!(parse(&args).is_err(), "{args:?}");
    }

    // One file under two spellings is one path: a checkpoint at `./out.json`
    // would be written where the output goes. `src` is this crate's own
    // directory, so `src/..` is the working directory by another route.
    let here = std::env::current_dir().unwrap();
    assert!(here.join("src").is_dir());
    let absolute = here.join("out.json").display().to_string();
    for (output, checkpoint) in [
        ("out.json", "./out.json"),
        ("./out.json", "out.json"),
        ("out.json", "src/../out.json"),
        ("out.json", absolute.as_str()),
        ("out.json", "./set.json"),
        ("src/../set.json", "c.json"),
    ] {
        let error = parse(&["ingest-set", "set.json", output, "--checkpoint", checkpoint])
            .err()
            .unwrap_or_else(|| panic!("{output} {checkpoint} accepted"));
        assert!(error.contains("three different paths"), "{error}");
    }
    // The same name in another directory is another file.
    parse(&[
        "ingest-set",
        "set.json",
        "out.json",
        "--checkpoint",
        "src/out.json",
    ])
    .unwrap();
}

/// Residuals, names and the fit from totals written down here, against
/// arithmetic done here: no calculation runs.
#[test]
fn residuals_are_products_minus_reactants_minus_the_reference() {
    let set = parse(MINIMAL.as_bytes()).unwrap();
    let invented = [
        ("h", -0.5),
        ("he", -2.9),
        ("h2", -1.17),
        ("h2-long", -1.15),
        ("heh+", -2.97),
        ("heh+-long", -2.96),
        ("h3+", -1.34),
    ];
    let measured: BTreeMap<String, Measured> = invented
        .iter()
        .map(|(name, total)| {
            let total = Measured {
                run_id: format!("run-{name}"),
                total: *total,
                warnings: Vec::new(),
            };
            ((*name).to_owned(), total)
        })
        .collect();
    let text = document(
        &set,
        "set-hash",
        "exe-hash",
        reference_rung(),
        0.9,
        &measured,
    )
    .unwrap();
    assert!(text.ends_with("}\n"));
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    let calibration = Calibration::from_json(&text).unwrap();
    let model = &calibration.models["MP2/cc-pV[DT]Z"];
    assert_eq!(calibration.reference, "synthetic-minimal");
    assert_eq!(model.quantity, "synthetic reaction energy");
    assert_eq!(calibration.reactions[0], "synthetic-minimal #1 h2 h");
    assert_eq!(
        calibration.reactions[8],
        "synthetic-minimal #9 h heh+ he h3+"
    );
    assert!(calibration.reference_note.contains("BLAKE3 set-hash"));

    let total = |name: &str| invented.iter().find(|(n, _)| *n == name).unwrap().1;
    let raw = minimal();
    let mut expected = Vec::new();
    for reaction in raw["reactions"].as_array().unwrap() {
        let mut energy = 0.0;
        for (name, coefficient) in reaction["systems"]
            .as_array()
            .unwrap()
            .iter()
            .zip(reaction["stoichiometry"].as_array().unwrap())
        {
            energy += coefficient.as_f64().unwrap() * total(name.as_str().unwrap());
        }
        expected.push(energy - reaction["reference_kcal_mol"].as_f64().unwrap() / KCAL_PER_HARTREE);
    }
    assert_eq!(model.residuals.len(), 9);
    for (got, want) in model.residuals.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-13, "{got} {want}");
    }
    // h2 -> 2 h with these totals: 2(-0.5) + 1.17 less 100 kcal/mol.
    assert!((model.residuals[0] - (0.17 - 100.0 / KCAL_PER_HARTREE)).abs() < 1e-13);

    // The fit, by sorting here: the middle of nine, and at 90% the ninth of
    // nine scores, which is the largest.
    let mut sorted = expected.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[4];
    let widest = expected
        .iter()
        .map(|r| (r - median).abs())
        .fold(0.0, f64::max);
    assert!((model.median - median).abs() < 1e-13);
    assert!((model.half_width - widest).abs() < 1e-13);

    let record = &value["ingest"];
    assert_eq!(record["schema"], "benchmark-ingest/1");
    assert_eq!(record["coverage_verified"], false);
    assert_eq!(record["set_blake3"], "set-hash");
    assert_eq!(record["executable_blake3"], "exe-hash");
    assert_eq!(record["level"], "MP2/cc-pV[DT]Z");
    assert_eq!(record["species"].as_object().unwrap().len(), 7);
    assert_eq!(record["species"]["heh+"]["charge"], 1);
    assert_eq!(record["species"]["h"]["multiplicity"], 2);
    assert_eq!(record["species"]["h3+"]["run_id"], "run-h3+");
    assert_eq!(
        record["species"]["h3+"]["total"]
            .as_f64()
            .unwrap()
            .to_bits(),
        (-1.34_f64).to_bits()
    );
    // The holder's terms travel with the residuals; what the file omits is omitted.
    assert!(
        record["set_license_note"]
            .as_str()
            .unwrap()
            .starts_with("SYNTHETIC")
    );
    assert!(record.get("set_citation").is_none());

    // A species without a total is an error, never a shorter fit.
    let mut short = measured.clone();
    short.remove("he");
    assert!(document(&set, "s", "e", reference_rung(), 0.9, &short).is_err());
}

#[test]
fn a_checkpoint_is_reused_only_for_the_same_build_set_and_level() {
    let dir = scratch();
    let path = dir.join("checkpoint.json");
    let mut checkpoint = load(&path, "exe", "set", "level").unwrap();
    assert!(checkpoint.totals.is_empty());
    checkpoint.totals.insert(
        "h2".into(),
        Measured {
            run_id: "abc".into(),
            total: -1.17,
            warnings: vec!["SOME_CODE".into()],
        },
    );
    save(&path, &mut checkpoint).unwrap();
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        1,
        "no temporary left"
    );
    let again = load(&path, "exe", "set", "level").unwrap();
    assert_eq!(again.totals, checkpoint.totals);
    assert_eq!(again.totals["h2"].total.to_bits(), (-1.17_f64).to_bits());

    // Another build, another set, another level: each starts empty.
    for (executable, set, level) in [
        ("other", "set", "level"),
        ("exe", "other", "level"),
        ("exe", "set", "other"),
    ] {
        assert!(
            load(&path, executable, set, level)
                .unwrap()
                .totals
                .is_empty()
        );
    }

    // A total edited without its digest is refused, and the file is left as found.
    let text = std::fs::read_to_string(&path).unwrap();
    let edited = text.replace("-1.17", "-1.18");
    assert_ne!(edited, text);
    std::fs::write(&path, &edited).unwrap();
    let error = load(&path, "exe", "set", "level").unwrap_err().to_string();
    assert!(error.contains("do not match its digest"), "{error}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), edited);

    // Neither is a file that was never a checkpoint.
    std::fs::write(&path, MINIMAL).unwrap();
    let error = load(&path, "exe", "set", "level").unwrap_err().to_string();
    assert!(error.contains("is not a usable"), "{error}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), MINIMAL);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What a run writes to is tried before its first species: no calculation runs
/// in this test, and each refusal below is one `ingest` meets before its loop.
#[test]
fn the_output_directory_and_the_checkpoint_are_tried_before_any_species() {
    let dir = scratch();
    let set = parse(MINIMAL.as_bytes()).unwrap();
    let ctx = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    let planned = plan(&ctx, &set, reference_rung()).unwrap();
    let fresh = |path: &Path| load(path, "exe", "set", "level").unwrap();
    let listing = || {
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        names
    };
    let (checkpoint_path, output) = (dir.join("checkpoint.json"), dir.join("out.json"));

    // Both writable: an empty checkpoint is on disk, the probe beside the
    // output is gone, and the output itself was not created.
    let mut checkpoint = fresh(&checkpoint_path);
    prepare(&set, &planned, &mut checkpoint, &checkpoint_path, &output).unwrap();
    assert_eq!(listing(), ["checkpoint.json"]);
    assert!(fresh(&checkpoint_path).totals.is_empty());

    // The output's directory: missing, or a file.
    for (path, why) in [
        (dir.join("nodir/out.json"), "does not exist"),
        (checkpoint_path.join("out.json"), "is not a directory"),
    ] {
        let error = refuse_missing_directory(&path).unwrap_err().to_string();
        assert!(error.contains(why), "{error}");
        assert!(
            error.contains("directory is not made by this tool"),
            "{error}"
        );
    }
    refuse_missing_directory(&output).unwrap();
    refuse_missing_directory(Path::new("out.json")).unwrap();
    let error = refuse_unwritable_directory(&dir.join("nodir/out.json"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("no species was run"), "{error}");

    // A checkpoint that cannot be written is found now, not after one species.
    let nowhere = dir.join("nodir/checkpoint.json");
    let error = prepare(&set, &planned, &mut fresh(&nowhere), &nowhere, &output)
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot be written"), "{error}");
    assert!(error.contains("no species was run"), "{error}");

    // One file under two names the argument check could not see as one (it
    // compares resolved paths, and these are handed in equal): the output
    // appears when the checkpoint is written, and that is refused here.
    let same = dir.join("same.json");
    let error = prepare(&set, &planned, &mut fresh(&same), &same, &same)
        .unwrap_err()
        .to_string();
    assert!(error.contains("the two name one file"), "{error}");
    assert!(error.contains("No species was run"), "{error}");
    std::fs::remove_file(&same).unwrap();

    // A finished checkpoint is not written again, so a refit needs no
    // writable checkpoint directory; a total from another job, or for a
    // species the set does not have, is refused before anything is written.
    let mut complete = fresh(&nowhere);
    for (species, planned) in set.species.iter().zip(&planned) {
        complete.totals.insert(
            species.name.clone(),
            Measured {
                run_id: planned.run_id.clone(),
                total: -1.0,
                warnings: Vec::new(),
            },
        );
    }
    prepare(&set, &planned, &mut complete, &nowhere, &output).unwrap();
    let h = complete.totals["h"].run_id.clone();
    complete.totals.get_mut("h2").unwrap().run_id = h;
    let error = prepare(&set, &planned, &mut complete, &checkpoint_path, &output)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("holds a total for \"h2\" from another job"),
        "{error}"
    );
    let mut extra = fresh(&checkpoint_path);
    extra.totals.insert(
        "not-in-the-set".into(),
        Measured {
            run_id: planned[0].run_id.clone(),
            total: -1.0,
            warnings: Vec::new(),
        },
    );
    let error = prepare(&set, &planned, &mut extra, &checkpoint_path, &output)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("\"not-in-the-set\" from another job"),
        "{error}"
    );
    let mut infinite = fresh(&checkpoint_path);
    infinite.totals.insert(
        "h".into(),
        Measured {
            run_id: planned[0].run_id.clone(),
            total: f64::INFINITY,
            warnings: Vec::new(),
        },
    );
    assert!(prepare(&set, &planned, &mut infinite, &checkpoint_path, &output).is_err());

    // Nothing but the first checkpoint was ever left behind.
    assert_eq!(listing(), ["checkpoint.json"]);
    assert!(fresh(&checkpoint_path).totals.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}
