use super::*;

fn source() -> String {
    let header = "<PP_HEADER generated='test' element='H' pseudo_type='NC' relativistic='nonrelativistic' is_ultrasoft='F' is_paw='F' is_coulomb='F' has_so='F' has_wfc='F' has_gipaw='F' core_correction='T' functional='PBE' z_valence='1' l_max='0' l_local='-1' mesh_size='3' number_of_proj='1' number_of_wfc='1'/>";
    let array =
        |name, attrs, samples| format!("<{name} type='real' size='3' {attrs}>{samples}</{name}>");
    format!(
        "<UPF version='2.0.1'><PP_INFO>test & input <PP_INPUTFILE>r &lt; 2</PP_INPUTFILE></PP_INFO>{header}<PP_MESH>{}{}</PP_MESH>{}<PP_NONLOCAL>{}<PP_DIJ type='real' size='1'>-4D0</PP_DIJ></PP_NONLOCAL><PP_PSWFC>{}</PP_PSWFC>{}{}</UPF>",
        array("PP_R", "", "0 1 2"),
        array("PP_RAB", "", "1 1 1"),
        array("PP_LOCAL", "", "-4 -2 -1"),
        array("PP_BETA.1", "index='1' angular_momentum='0'", "1D-9 2 3"),
        array("PP_CHI.1", "index='1' l='0' occupation='1'", "0 1 0"),
        array("PP_NLCC", "", "2 1 0"),
        array("PP_RHOATOM", "", "0 1 0")
    )
}

fn provenance(text: &str) -> Provenance {
    Provenance {
        collection: "test-only".into(),
        source_hash: source_hash(&Ctx::new(), text).unwrap(),
        source_url: "https://example.invalid/H.upf".into(),
        retrieved: "2026-09-15".into(),
        license: "CC0-1.0".into(),
        license_url: "https://creativecommons.org/publicdomain/zero/1.0/".into(),
        license_evidence_url: "https://example.invalid/license".into(),
        attribution: "synthetic test".into(),
        citations: vec!["synthetic fixture, no physical accuracy claim".into()],
        validation: None,
    }
}

fn imported<'a>(ctx: &'a Ctx, text: &str) -> Result<Loaded<'a>> {
    upf::import(ctx, text, provenance(text))
}

#[test]
fn units_gauge_density_and_generation_are_preserved() {
    let ctx = Ctx::new();
    let p = imported(&ctx, &source()).unwrap();
    let d = &p.document().payload;
    assert_eq!(d.arrays["PP_LOCAL"].values, [-2.0, -1.0, -0.5]);
    assert_eq!(d.arrays["PP_DIJ"].values, [-2.0]);
    assert_eq!(d.arrays["PP_BETA.1"].values, [1e-9, 2.0, 3.0]);
    assert_eq!(d.arrays["PP_NLCC"].values, [2.0, 1.0, 0.0]);
    assert_eq!(d.arrays["PP_RHOATOM"].values, [0.0, 1.0, 0.0]);
    assert!(d.info.contains("<PP_INPUTFILE>r &lt; 2</PP_INPUTFILE>"));
    let text = p.to_json(&ctx).unwrap();
    assert_eq!(
        Loaded::parse(&ctx, &text).unwrap().document().recorded_hash,
        p.document().recorded_hash
    );
}

#[test]
fn native_identity_ignores_whitespace_but_refuses_corruption() {
    let ctx = Ctx::new();
    let loaded = imported(&ctx, &source()).unwrap();
    let pretty = serde_json::to_string_pretty(loaded.document()).unwrap();
    assert!(Loaded::parse(&ctx, &pretty).is_ok());
    let mut d = loaded.document().clone();
    d.payload.arrays.get_mut("PP_LOCAL").unwrap().values[0] += 0.1;
    assert!(Loaded::parse(&ctx, &serde_json::to_string(&d).unwrap()).is_err());
    d.recorded_hash.clear();
    assert!(Loaded::parse(&ctx, &serde_json::to_string(&d).unwrap()).is_err());
}

#[test]
fn refuses_unsupported_physics_and_unknown_sections() {
    for (from, to) in [
        ("pseudo_type='NC'", "pseudo_type='US'"),
        ("has_so='F'", "has_so='T'"),
        ("is_paw='F'", "is_paw='T'"),
        ("relativistic='nonrelativistic'", "relativistic='full'"),
        ("</UPF>", "<PP_AUGMENTATION/></UPF>"),
        ("</PP_NONLOCAL>", "<PP_SEMILOCAL/></PP_NONLOCAL>"),
        ("version='2.0.1'", "version='1.0'"),
    ] {
        assert!(
            imported(&Ctx::new(), &source().replace(from, to)).is_err(),
            "{to}"
        );
    }
}

#[test]
fn refuses_bad_shapes_numbers_indices_and_meshes() {
    for (from, to) in [
        ("0 1 2", "0 0 2"),
        ("0 1 2", "-1 1 2"),
        ("1D-9 2 3", "NaN 2 3"),
        ("1D-9 2 3", "1 2"),
        ("size='3'", "size='999999999'"),
        ("index='1'", "index='2'"),
        ("angular_momentum='0'", "angular_momentum='1'"),
        ("z_valence='1'", "z_valence='2'"),
        ("1 1 1", "1 0 1"),
    ] {
        assert!(
            imported(&Ctx::new(), &source().replace(from, to)).is_err(),
            "{to}"
        );
    }
}

#[test]
fn rejects_hostile_xml_without_external_resolution() {
    let s = source();
    for text in [
        format!("<!DOCTYPE UPF SYSTEM 'file:///etc/passwd'>{s}"),
        format!("{s}<extra/>"),
        s.replace("generated='test'", "generated='&external;'"),
        s.replace("element='H'", "element='H' element='He'"),
        s.replace("</PP_LOCAL>", "</PP_R>"),
        s.replace("<PP_MESH>", "<PP_MESH><nested>"),
        s.replace(
            "</UPF>",
            "<PP_LOCAL type='real' size='3'>1 2 3</PP_LOCAL></UPF>",
        ),
    ] {
        assert!(imported(&Ctx::new(), &text).is_err());
    }
}

#[test]
fn source_hash_mismatch_is_refused() {
    let s = source();
    let mut p = provenance(&s);
    p.source_hash = "0".repeat(64);
    assert!(upf::import(&Ctx::new(), &s, p).is_err());
}

#[test]
fn unknown_native_fields_and_conventions_are_refused() {
    let ctx = Ctx::new();
    let loaded = imported(&ctx, &source()).unwrap();
    let mut value = serde_json::to_value(loaded.document()).unwrap();
    value["payload"]["surprise"] = true.into();
    assert!(Loaded::parse(&ctx, &value.to_string()).is_err());
    let mut d = loaded.document().clone();
    d.payload.schema = "qemicore-pseudo/future".into();
    d.recorded_hash = qemicore_common::hash::content_hash(&d.payload, SCHEMA)
        .unwrap()
        .to_hex();
    assert!(Loaded::parse(&ctx, &serde_json::to_string(&d).unwrap()).is_err());
}

#[test]
fn memory_and_cancellation_are_enforced() {
    let limited = Ctx::new().with_memory_limit(1);
    assert!(matches!(
        imported(&limited, &source()),
        Err(QError::MemoryExceeded { .. })
    ));
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert!(imported(&ctx, &source()).is_err());
}

#[test]
fn retained_memory_is_released_on_drop_and_error() {
    let ctx = Ctx::new();
    {
        let loaded = imported(&ctx, &source()).unwrap();
        assert!(ctx.memory().used() >= 1_048_576);
        let text = loaded.to_json(&ctx).unwrap();
        let tiny = Ctx::new().with_memory_limit(1);
        assert!(Loaded::parse(&tiny, &text).is_err());
        assert_eq!(tiny.memory().used(), 0);
    }
    assert_eq!(ctx.memory().used(), 0);
    assert!(imported(&ctx, &source().replace("0 1 2", "0 0 2")).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_duplicate_map_keys_are_rejected() {
    let ctx = Ctx::new();
    let loaded = imported(&ctx, &source()).unwrap();
    let text = loaded.to_json(&ctx).unwrap();
    let duplicate = text.replace("\"element\":\"H\"", "\"element\":\"He\",\"element\":\"H\"");
    assert_ne!(text, duplicate);
    assert!(Loaded::parse(&ctx, &duplicate).is_err());
}

#[test]
fn coupling_preserves_signed_off_diagonals_and_refuses_asymmetry() {
    let ctx = Ctx::new();
    let loaded = imported(&ctx, &source()).unwrap();
    let mut p = loaded.document().payload.clone();
    p.header.insert("number_of_proj".into(), "2".into());
    let mut beta = p.arrays["PP_BETA.1"].clone();
    beta.attributes.insert("index".into(), "2".into());
    p.arrays.insert("PP_BETA.2".into(), beta);
    let dij = p.arrays.get_mut("PP_DIJ").unwrap();
    dij.attributes.insert("size".into(), "4".into());
    dij.values = vec![-2.0, 0.5, 0.5, 1.0];
    assert!(upf::validate(&ctx, &p).is_ok());
    p.arrays.get_mut("PP_DIJ").unwrap().values[1] = 0.6;
    assert!(upf::validate(&ctx, &p).is_err());
    p.arrays.get_mut("PP_DIJ").unwrap().values[1] = 0.5;
    p.header.insert("l_max".into(), "1".into());
    p.arrays
        .get_mut("PP_BETA.2")
        .unwrap()
        .attributes
        .insert("angular_momentum".into(), "1".into());
    assert!(upf::validate(&ctx, &p).is_err());
}

#[test]
fn bundled_identity_is_thread_count_independent() {
    use rayon::prelude::*;
    let hashes = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                library::SYMBOLS
                    .par_iter()
                    .map(|s| {
                        library::load(&Ctx::new(), library::COLLECTION, s)
                            .unwrap()
                            .document()
                            .recorded_hash
                            .clone()
                    })
                    .collect::<Vec<_>>()
            })
    };
    assert_eq!(hashes(1), hashes(2));
    assert_eq!(hashes(1), hashes(8));
}

#[test]
fn all_bundled_elements_verify_and_preserve_exact_source_endpoints() {
    let ctx = Ctx::new();
    let endpoints: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../data/pseudo/upstream/endpoint-audit.json"
    ))
    .unwrap();
    for symbol in library::SYMBOLS {
        let loaded = library::load(&ctx, library::COLLECTION, symbol).unwrap();
        let p = &loaded.document().payload;
        assert_eq!(p.provenance.license, "CC-BY-4.0");
        assert!(p.provenance.validation.is_some());
        assert!(p.info.contains("ONCVPSP"));
        let r = *p.arrays["PP_R"].values.last().unwrap();
        let v = *p.arrays["PP_LOCAL"].values.last().unwrap();
        // Finite tabulations are not exact asymptotic Coulomb tails. These
        // independent endpoints come from the original UPF, not -Z/r or a
        // fitted tolerance; retain their small residuals without modification.
        assert_eq!(
            p.provenance.source_hash,
            endpoints[symbol]["source_hash"].as_str().unwrap()
        );
        assert_eq!(
            r.to_bits(),
            endpoints[symbol]["radius_bohr"].as_f64().unwrap().to_bits()
        );
        assert_eq!(
            v.to_bits(),
            (0.5 * endpoints[symbol]["local_rydberg"].as_f64().unwrap()).to_bits()
        );
        let text = loaded.to_json(&ctx).unwrap();
        assert_eq!(
            Loaded::parse(&ctx, &text).unwrap().document().recorded_hash,
            loaded.document().recorded_hash
        );
    }
    assert_eq!(ctx.memory().used(), 0);
    assert!(library::load(&ctx, library::COLLECTION, "K").is_err());
    assert!(library::load(&ctx, "unknown", "H").is_err());
}

#[test]
fn bundled_catalog_identity_and_rounded_values_agree() {
    let ctx = Ctx::new();
    let raw = include_str!("../../../../data/pseudo/upstream/nc-sr-04_pbe_standard.json");
    let catalog: serde_json::Value = serde_json::from_str(raw).unwrap();
    let hash = source_hash(&ctx, raw).unwrap();
    for symbol in library::SYMBOLS {
        let loaded = library::load(&ctx, library::COLLECTION, symbol).unwrap();
        let v = loaded
            .document()
            .payload
            .provenance
            .validation
            .as_ref()
            .unwrap();
        assert_eq!(v.source_hash, hash);
        assert_eq!(v.delta_mev, catalog[symbol]["d"].as_str().unwrap());
        assert_eq!(v.delta1_mev, catalog[symbol]["dp"].as_str().unwrap());
        for (i, key) in ["hl", "hn", "hh"].iter().enumerate() {
            assert!(
                (v.cutoff_hints_ha[i] - catalog[symbol][key].as_f64().unwrap()).abs()
                    < f64::EPSILON
            );
        }
    }
}

#[test]
fn deterministic_identity() {
    let ctx = Ctx::new();
    let hashes: Vec<_> = (0..4)
        .map(|_| {
            imported(&ctx, &source())
                .unwrap()
                .document()
                .recorded_hash
                .clone()
        })
        .collect();
    assert!(hashes.windows(2).all(|w| w[0] == w[1]));
}

/// The synthetic source as a fully relativistic file: one s projector with
/// `j = 1/2` and its orbital labelled the same way.
fn relativistic_source() -> String {
    source()
        .replace("relativistic='nonrelativistic'", "relativistic='full'")
        .replace("has_so='F'", "has_so='T'")
        .replace(
            "</UPF>",
            "<PP_SPIN_ORB><PP_RELBETA.1 index='1' lll='0' jjj='0.5'/><PP_RELWFC.1 index='1' lchi='0' jchi='0.5' nn='1'/></PP_SPIN_ORB></UPF>",
        )
}

#[test]
fn fully_relativistic_labels_are_kept_and_checked() {
    let ctx = Ctx::new();
    let loaded = imported(&ctx, &relativistic_source()).unwrap();
    let arrays = &loaded.document().payload.arrays;
    assert_eq!(arrays["PP_RELBETA.1"].attributes["jjj"], "0.5");
    assert!(arrays["PP_RELBETA.1"].values.is_empty());
    assert_eq!(arrays["PP_RELWFC.1"].attributes["nn"], "1");
    let text = loaded.to_json(&ctx).unwrap();
    assert_eq!(
        Loaded::parse(&ctx, &text).unwrap().document().recorded_hash,
        loaded.document().recorded_hash
    );
    for (from, to) in [
        // j must be l ± 1/2 and positive, with the projector's l.
        ("jjj='0.5'", "jjj='1.5'"),
        ("jjj='0.5'", "jjj='-0.5'"),
        ("lll='0'", "lll='1'"),
        ("jchi='0.5'", "jchi='1'"),
        ("nn='1'", "nn='0'"),
        // Labels are required, attribute-only and indexed.
        ("<PP_RELBETA.1 index='1' lll='0' jjj='0.5'/>", ""),
        ("<PP_RELWFC.1 index='1' lchi='0' jchi='0.5' nn='1'/>", ""),
        (
            "<PP_RELBETA.1 index='1' lll='0' jjj='0.5'/>",
            "<PP_RELBETA.1 index='1' lll='0' jjj='0.5'>1</PP_RELBETA.1>",
        ),
        ("<PP_RELWFC.1 index='1'", "<PP_RELWFC.1 index='2'"),
        ("<PP_SPIN_ORB>", "<PP_SPIN_ORB><PP_GIPAW/>"),
        // has_so and relativistic must agree.
        ("relativistic='full'", "relativistic='scalar'"),
        ("has_so='T'", "has_so='F'"),
    ] {
        let text = relativistic_source().replace(from, to);
        assert_ne!(text, relativistic_source(), "{from}");
        assert!(imported(&Ctx::new(), &text).is_err(), "{from} -> {to}");
    }
}

#[test]
fn fully_relativistic_coupling_is_block_diagonal_in_j() {
    let ctx = Ctx::new();
    let loaded = imported(&ctx, &relativistic_source()).unwrap();
    let mut p = loaded.document().payload.clone();
    p.header.insert("number_of_proj".into(), "2".into());
    p.header.insert("l_max".into(), "1".into());
    // A p projector with j = 3/2.
    let mut beta = p.arrays["PP_BETA.1"].clone();
    beta.attributes.insert("index".into(), "2".into());
    beta.attributes
        .insert("angular_momentum".into(), "1".into());
    p.arrays.insert("PP_BETA.2".into(), beta);
    let mut label = p.arrays["PP_RELBETA.1"].clone();
    label.attributes.insert("index".into(), "2".into());
    label.attributes.insert("lll".into(), "1".into());
    label.attributes.insert("jjj".into(), "1.5".into());
    p.arrays.insert("PP_RELBETA.2".into(), label);
    let dij = p.arrays.get_mut("PP_DIJ").unwrap();
    dij.attributes.insert("size".into(), "4".into());
    dij.values = vec![-2.0, 0.0, 0.0, 1.0];
    assert!(upf::validate(&ctx, &p).is_ok());
    // Two p projectors of different j may not couple.
    let mut beta = p.arrays["PP_BETA.2"].clone();
    beta.attributes.insert("index".into(), "3".into());
    p.arrays.insert("PP_BETA.3".into(), beta);
    let mut label = p.arrays["PP_RELBETA.2"].clone();
    label.attributes.insert("index".into(), "3".into());
    label.attributes.insert("jjj".into(), "0.5".into());
    p.arrays.insert("PP_RELBETA.3".into(), label);
    p.header.insert("number_of_proj".into(), "3".into());
    let dij = p.arrays.get_mut("PP_DIJ").unwrap();
    dij.attributes.insert("size".into(), "9".into());
    dij.values = vec![-2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.5];
    assert!(upf::validate(&ctx, &p).is_ok());
    let dij = p.arrays.get_mut("PP_DIJ").unwrap();
    dij.values[5] = 0.25;
    dij.values[7] = 0.25;
    assert!(upf::validate(&ctx, &p).is_err());
}

#[test]
fn upstream_not_available_marker_is_accepted_only_for_delta() {
    let s = source();
    let mut p = provenance(&s);
    p.validation = Some(Validation {
        source_url: "https://example.invalid/catalog.json".into(),
        source_hash: "0".repeat(64),
        delta_mev: "na".into(),
        delta1_mev: "na".into(),
        gbrv_percent: None,
        cutoff_hints_ha: [1.0, 2.0, 3.0],
    });
    assert!(upf::import(&Ctx::new(), &s, p.clone()).is_ok());
    p.validation.as_mut().unwrap().gbrv_percent = Some("na".into());
    assert!(upf::import(&Ctx::new(), &s, p.clone()).is_err());
    p.validation.as_mut().unwrap().gbrv_percent = None;
    p.validation.as_mut().unwrap().delta_mev = "n/a".into();
    assert!(upf::import(&Ctx::new(), &s, p).is_err());
}

#[test]
fn all_fully_relativistic_elements_verify_with_their_catalog_and_endpoints() {
    let ctx = Ctx::new();
    let endpoints: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../data/pseudo/upstream/endpoint-audit-fr.json"
    ))
    .unwrap();
    let raw = include_str!("../../../../data/pseudo/upstream/nc-fr-04_pbe_standard.json");
    let catalog: serde_json::Value = serde_json::from_str(raw).unwrap();
    let catalog_hash = source_hash(&ctx, raw).unwrap();
    let mut scalar_hashes = Vec::new();
    for symbol in library::SYMBOLS {
        let loaded = library::load(&ctx, library::FR_COLLECTION, symbol).unwrap();
        let p = &loaded.document().payload;
        assert_eq!(p.provenance.collection, library::FR_COLLECTION);
        assert_eq!(p.provenance.license, "CC-BY-4.0");
        assert!(p.info.contains("fully-relativistic version"), "{symbol}");
        assert_eq!(p.header["relativistic"], "full");
        assert_eq!(p.header["has_so"], "T");
        let projectors: usize = p.header["number_of_proj"].trim().parse().unwrap();
        for index in 1..=projectors {
            let label = &p.arrays[&format!("PP_RELBETA.{index}")].attributes;
            let beta = &p.arrays[&format!("PP_BETA.{index}")].attributes;
            assert_eq!(label["lll"], beta["angular_momentum"]);
        }
        // Exact unit-conversion endpoints, extracted independently from the
        // original text.
        assert_eq!(
            p.provenance.source_hash,
            endpoints[symbol]["source_hash"].as_str().unwrap()
        );
        let r = *p.arrays["PP_R"].values.last().unwrap();
        let v = *p.arrays["PP_LOCAL"].values.last().unwrap();
        assert_eq!(
            r.to_bits(),
            endpoints[symbol]["radius_bohr"].as_f64().unwrap().to_bits()
        );
        assert_eq!(
            v.to_bits(),
            (0.5 * endpoints[symbol]["local_rydberg"].as_f64().unwrap()).to_bits()
        );
        // The published catalog: no Delta for this table, cutoff hints in Ha.
        let validation = p.provenance.validation.as_ref().unwrap();
        assert_eq!(validation.source_hash, catalog_hash);
        assert_eq!(validation.delta_mev, catalog[symbol]["d"].as_str().unwrap());
        assert_eq!(validation.delta1_mev, "na");
        assert!(validation.gbrv_percent.is_none());
        for (i, key) in ["hl", "hn", "hh"].iter().enumerate() {
            assert!(
                (validation.cutoff_hints_ha[i] - catalog[symbol][key].as_f64().unwrap()).abs()
                    < f64::EPSILON
            );
        }
        let scalar = library::load(&ctx, library::COLLECTION, symbol).unwrap();
        assert_ne!(
            scalar.document().recorded_hash,
            loaded.document().recorded_hash
        );
        scalar_hashes.push(scalar.document().recorded_hash.clone());
    }
    assert_eq!(ctx.memory().used(), 0);
    assert!(library::load(&ctx, library::FR_COLLECTION, "K").is_err());
    assert_eq!(scalar_hashes.len(), library::SYMBOLS.len());
}

/// The semicore set: every element loads against its manifest, carries the
/// `n = 2` shell (eight more valence electrons than the standard potential,
/// no model core), cites the PseudoDojo input it was generated from and the
/// generator's cutoff hints, and differs from the standard document; an
/// element outside the set is refused by name.
#[test]
fn bundled_semicore_documents_match_their_manifest_and_add_the_n2_shell() {
    let ctx = Ctx::new();
    for symbol in library::SEMICORE_SYMBOLS {
        let loaded = library::load(&ctx, library::SEMICORE_COLLECTION, symbol).unwrap();
        let p = &loaded.document().payload;
        assert_eq!(p.provenance.collection, library::SEMICORE_COLLECTION);
        assert_eq!(p.header["element"].trim(), symbol);
        assert_eq!(p.header["core_correction"], "F");
        assert!(
            p.provenance
                .source_url
                .ends_with(&format!("{symbol}-sp.in"))
        );
        assert!(p.info.contains("ONCVPSP"));
        let standard = library::load(&ctx, library::COLLECTION, symbol).unwrap();
        let s = &standard.document().payload;
        let valence = |h: &std::collections::BTreeMap<String, String>| {
            h["z_valence"].trim().parse::<f64>().unwrap()
        };
        assert!((valence(&p.header) - valence(&s.header) - 8.0).abs() < 1e-12);
        let hints = p.provenance.validation.as_ref().unwrap().cutoff_hints_ha;
        let standard_hints = s.provenance.validation.as_ref().unwrap().cutoff_hints_ha;
        assert!(hints[1] > standard_hints[1]);
        assert_ne!(
            loaded.document().recorded_hash,
            standard.document().recorded_hash
        );
    }
    assert_eq!(ctx.memory().used(), 0);
    for symbol in ["Mg", "Na", "K"] {
        assert!(matches!(
            library::load(&ctx, library::SEMICORE_COLLECTION, symbol),
            Err(QError::Unsupported { .. })
        ));
    }
}

/// The refitted-model-core set: the same document as the standard potential
/// except for the model core and the local potential it unscreens; same
/// valence and cutoff hints; an element outside the set is refused by name.
#[test]
fn bundled_refit_documents_change_only_the_model_core_and_local_potential() {
    let ctx = Ctx::new();
    for symbol in library::REFIT_SYMBOLS {
        let loaded = library::load(&ctx, library::REFIT_COLLECTION, symbol).unwrap();
        let standard = library::load(&ctx, library::COLLECTION, symbol).unwrap();
        let (p, s) = (&loaded.document().payload, &standard.document().payload);
        assert_eq!(p.provenance.collection, library::REFIT_COLLECTION);
        assert_eq!(p.header["z_valence"], s.header["z_valence"]);
        assert_eq!(p.header["core_correction"], "T");
        let hints = |d: &Payload| d.provenance.validation.as_ref().unwrap().cutoff_hints_ha;
        assert!(
            hints(p)
                .iter()
                .zip(hints(s))
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
        for (name, array) in &p.arrays {
            let other = &s.arrays[name].values;
            let largest = other.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let change = array
                .values
                .iter()
                .zip(other)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            if name == "PP_NLCC" || name == "PP_LOCAL" {
                assert!(change > 1e-3 * largest, "{name} unchanged");
            } else {
                assert!(
                    change <= 1e-8 * largest.max(1.0),
                    "{name} changed by {change}"
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
    assert!(matches!(
        library::load(&ctx, library::REFIT_COLLECTION, "Si"),
        Err(QError::Unsupported { .. })
    ));
}
