//! Unit tests of the excitation door, controls and plan arithmetic.

use super::*;

fn spec(body: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{body}}}"#
    ))
    .expect("spec")
}

/// An excitation job with `method` and `task` members spliced in.
fn excited(method: &str, task: &str) -> JobSpec {
    spec(&format!(
        r#""method":{{{method}}},"task":{{"prop":"excitations"{task}}}"#
    ))
}

#[test]
fn a_job_that_asks_for_no_excited_states_passes_the_door_untouched() {
    // Each of these is something the door refuses beside excited states.
    for body in [
        r#""method":{"method":"MP2","fno_threshold":1e-4}"#,
        r#""method":{"method":"UHF"},"task":{"charges":"hirshfeld"}"#,
        r#""method":{"method":"RHF","functional":"PBE"},"engine":{"fock":"df"}"#,
        r#""method":{"method":"CCSD(T)"}"#,
        r#""method":{"method":"RHF","solvent":"cpcm","dielectric":78.4}"#,
    ] {
        validate_request(&spec(body)).expect("not an excitation job");
        assert!(!requested(&spec(body)));
    }
}

#[test]
fn the_block_and_the_alias_are_refused_on_a_job_that_asks_for_no_excited_states() {
    for prop in ["energy", "gradient", "polarizability"] {
        let error = validate_request(&spec(&format!(
            r#""task":{{"prop":"{prop}","excitations":{{"roots":2}}}}"#
        )))
        .expect_err("a misplaced block");
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let text = error.to_string();
        assert!(text.contains("task.excitations"), "{text}");
        assert!(text.contains(&format!("{prop:?}")), "{text}");
    }
    for name in ["EOM-CCSD", "eom-ccsd"] {
        let error = validate_request(&spec(&format!(r#""method":{{"method":"{name}"}}"#)))
            .expect_err("the alias on an energy job");
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let text = error.to_string();
        assert!(
            text.contains(&format!("method.method = {name:?}")),
            "{text}"
        );
        assert!(text.contains("task.prop = \"energy\""), "{text}");
        assert!(
            text.contains("name CCSD for the ground-state energy"),
            "{text}"
        );
    }
}

#[test]
fn the_level_of_theory_is_the_method_and_the_alias_is_ccsd() {
    for (method, expected) in [
        (r#""method":"HF""#, Family::Response),
        (r#""method":"rhf""#, Family::Response),
        (r#""method":"RHF","functional":"PBE""#, Family::Response),
        (r#""method":"CCSD""#, Family::Eom),
        (r#""method":"eom-ccsd""#, Family::Eom),
    ] {
        let job = excited(method, "");
        validate_request(&job).expect(method);
        assert_eq!(family(&job).expect("family"), expected, "{method}");
        assert_eq!(is_response(&job), expected == Family::Response, "{method}");
    }
    let mut alias = excited(r#""method":"Eom-Ccsd""#, "");
    canonicalize_method(&mut alias);
    assert_eq!(alias.method.method, "CCSD");
    // Only on an excitation job: elsewhere the name is left for the door to
    // refuse.
    let mut energy = spec(r#""method":{"method":"EOM-CCSD"}"#);
    canonicalize_method(&mut energy);
    assert_eq!(energy.method.method, "EOM-CCSD");
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of every combination the door refuses"
)]
fn every_refusal_at_the_door_is_unsupported_and_names_the_excited_states() {
    let cases = [
        (r#""method":"UHF""#, "", "", "method.method = \"UHF\""),
        (r#""method":"ROHF""#, "", "", "method.method = \"ROHF\""),
        (r#""method":"MP2""#, "", "", "method.method = \"MP2\""),
        (
            r#""method":"CCSD(T)""#,
            "",
            "",
            "method.method = \"CCSD(T)\"",
        ),
        (r#""method":"CASSCF""#, "", "", "method.method = \"CASSCF\""),
        (r#""method":"SCI""#, "", "", "method.method = \"SCI\""),
        (
            r#""method":"PNO-CCSD""#,
            "",
            "",
            "method.method = \"PNO-CCSD\"",
        ),
        (
            r#""method":"DLPNO-CCSD(T)""#,
            "",
            "",
            "method.method = \"DLPNO-CCSD(T)\"",
        ),
        (r#""method":"B3LYP""#, "", "", "method.method = \"B3LYP\""),
        (r#""method":"X2C-RHF""#, "", "", "X2C"),
        (r#""method":"ECP-RHF""#, "", "", "effective core potential"),
        (r#""method":"CCSD","functional":"PBE""#, "", "", "Kohn-Sham"),
        (
            r#""method":"RHF","functional":"CAM-B3LYP""#,
            "",
            "",
            "a range-separated exchange kernel in TDA/TDDFT",
        ),
        (
            r#""method":"RHF","functional":"wB97X-D""#,
            "",
            "",
            "method.functional = \"wB97X-D\"",
        ),
        (
            r#""method":"RHF","functional":"scan""#,
            "",
            "",
            "a meta-GGA exchange-correlation kernel in TDA/TDDFT",
        ),
        (r#""method":"RHF","frozen_core":1"#, "", "", "frozen core"),
        (
            r#""method":"RHF","fno_threshold":1e-4"#,
            "",
            "",
            "frozen natural orbitals",
        ),
        (
            r#""method":"RHF","basis":"cc-pV[DT]Z""#,
            "",
            "",
            "extrapolation",
        ),
        (
            r#""method":"RHF","solvent":"smd","smd_solvent":"water""#,
            "",
            "",
            "SMD",
        ),
        (
            r#""method":"RHF""#,
            "",
            r#","engine":{"fock":"df"}"#,
            "engine.fock = \"df\"",
        ),
        (
            r#""method":"CCSD""#,
            "",
            r#","engine":{"fock":"direct"}"#,
            "engine.fock = \"direct\"",
        ),
        (
            r#""method":"RHF""#,
            "",
            r#","engine":{"auxiliary":"def2-universal-JKFIT"}"#,
            "engine.auxiliary",
        ),
        (
            r#""method":"RHF""#,
            "",
            r#","engine":{"cholesky_threshold":1e-6}"#,
            "Cholesky",
        ),
        (
            r#""method":"RHF""#,
            "",
            r#","embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":1.0}]}"#,
            "embedding",
        ),
        (
            r#""method":"RHF""#,
            r#","target":"5 kcal/mol""#,
            "",
            "task.target",
        ),
        (r#""method":"RHF""#, r#","molden":true"#, "", "task.molden"),
        (
            r#""method":"RHF""#,
            r#","cubes":["density"]"#,
            "",
            "task.cubes",
        ),
        (
            r#""method":"RHF""#,
            r#","charges":"hirshfeld""#,
            "",
            "task.charges",
        ),
        (
            r#""method":"CCSD""#,
            r#","fcidump":true"#,
            "",
            "task.fcidump",
        ),
        (
            r#""method":"RHF""#,
            r#","active_space":{"electrons":2,"orbitals":2}"#,
            "",
            "task.active_space",
        ),
    ];
    for (method, task, rest, names) in cases {
        let job = spec(&format!(
            r#""method":{{{method}}},"task":{{"prop":"excitations"{task}}}{rest}"#
        ));
        let error = validate_request(&job).expect_err(method);
        assert_eq!(error.code(), "UNSUPPORTED", "{method}{task}{rest}: {error}");
        let text = error.to_string();
        assert!(text.contains(SUBJECT), "{text}");
        assert!(text.contains(names), "{method}{task}{rest}: {text}");
    }
    let open = JobSpec::from_json(
        r#"{"mol":{"geom":"O 0 0 0\nH 0 0 0.97","mult":2},"task":{"prop":"excitations"}}"#,
    )
    .expect("spec");
    let text = validate_request(&open).expect_err("open shell").to_string();
    assert!(
        text.contains(SUBJECT) && text.contains("multiplicity 2"),
        "{text}"
    );
}

#[test]
fn an_integral_direct_response_is_admitted_and_only_eom_refuses_it() {
    validate_request(&spec(
        r#""task":{"prop":"excitations"},"engine":{"fock":"direct"}"#,
    ))
    .expect("direct linear response");
    validate_request(&spec(
        r#""task":{"prop":"excitations"},"engine":{"fock":"dense"}"#,
    ))
    .expect("dense linear response");
    validate_request(&spec(
        r#""method":{"method":"CCSD","frozen_core":"none"},"task":{"prop":"excitations"},"engine":{"fock":"dense"}"#,
    ))
    .expect("dense EOM-CCSD");
}

#[test]
fn controls_resolve_against_the_methods_own_defaults() {
    let response = controls(Family::Response, &excited(r#""method":"RHF""#, "")).expect("default");
    let library = tddft::Settings::default();
    assert_eq!(response.roots, library.roots);
    assert_eq!(response.tolerance.to_bits(), library.tolerance.to_bits());
    assert_eq!(response.max_iterations, library.max_iterations);
    assert_eq!(response.spins, Spins::Singlet);
    assert_eq!(response.approximation, Approximation::Tda);
    assert_eq!(response.spectrum, None);
    // The linear-response settings are the library's with those written in.
    assert_eq!(response.response_settings(tddft::Spin::Singlet), library);

    let eom = controls(Family::Eom, &excited(r#""method":"CCSD""#, "")).expect("default");
    assert_eq!(eom.eom_settings(), EomSettings::default());

    let set = controls(
        Family::Eom,
        &excited(
            r#""method":"CCSD""#,
            r#","excitations":{"roots":2,"spin":"Both","tolerance":1e-5,"max_iterations":40}"#,
        ),
    )
    .expect("set");
    let settings = set.eom_settings();
    assert_eq!((settings.singlets, settings.triplets), (2, 2));
    assert_eq!(settings.residual_tolerance.to_bits(), 1e-5_f64.to_bits());
    assert_eq!(settings.max_iterations, 40);
    assert_eq!(
        settings.energy_tolerance.to_bits(),
        EomSettings::default().energy_tolerance.to_bits()
    );
    let triplets = controls(
        Family::Eom,
        &excited(r#""method":"CCSD""#, r#","excitations":{"spin":"triplet"}"#),
    )
    .expect("triplets")
    .eom_settings();
    assert_eq!(
        (triplets.singlets, triplets.triplets),
        (0, EomSettings::default().singlets)
    );
    let full = controls(
        Family::Response,
        &excited(
            r#""method":"RHF""#,
            r#","excitations":{"approximation":"FULL","spin":"triplet"}"#,
        ),
    )
    .expect("full");
    assert_eq!(full.approximation, Approximation::Full);
    assert_eq!(full.response_spins(), [tddft::Spin::Triplet]);
}

#[test]
fn a_control_out_of_range_or_not_read_is_refused_by_field() {
    for (method, block, field) in [
        ("RHF", r#"{"roots":0}"#, "task.excitations.roots"),
        ("RHF", r#"{"spin":"quintet"}"#, "task.excitations.spin"),
        (
            "RHF",
            r#"{"approximation":"rpa"}"#,
            "task.excitations.approximation",
        ),
        (
            "CCSD",
            r#"{"approximation":"tda"}"#,
            "task.excitations.approximation",
        ),
        (
            "EOM-CCSD",
            r#"{"approximation":"full"}"#,
            "task.excitations.approximation",
        ),
        ("RHF", r#"{"tolerance":0}"#, "task.excitations.tolerance"),
        (
            "RHF",
            r#"{"tolerance":-1e-6}"#,
            "task.excitations.tolerance",
        ),
        (
            "CCSD",
            r#"{"max_iterations":0}"#,
            "task.excitations.max_iterations",
        ),
        (
            "RHF",
            r#"{"spectrum":{"shape":"voigt","fwhm_ev":0.4,"start_ev":1,"end_ev":9,"points":50}}"#,
            "task.excitations.spectrum.shape",
        ),
        (
            "RHF",
            r#"{"spectrum":{"shape":"gaussian","fwhm_ev":0,"start_ev":1,"end_ev":9,"points":50}}"#,
            "task.excitations.spectrum.fwhm_ev",
        ),
        (
            "RHF",
            r#"{"spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":9,"end_ev":1,"points":50}}"#,
            "task.excitations.spectrum.end_ev",
        ),
        (
            "RHF",
            r#"{"spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":1,"end_ev":9,"points":1}}"#,
            "task.excitations.spectrum.points",
        ),
        (
            "RHF",
            r#"{"spin":"triplet","spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":1,"end_ev":9,"points":50}}"#,
            "task.excitations.spectrum",
        ),
    ] {
        let job = excited(
            &format!(r#""method":"{method}""#),
            &format!(r#","excitations":{block}"#),
        );
        let error = validate_request(&job).expect_err(block);
        assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
        assert!(error.to_string().contains(field), "{block}: {error}");
    }
}

#[test]
fn the_canonical_block_carries_every_member_the_family_reads_and_no_other() {
    let mut response = excited(r#""method":"RHF""#, "");
    let resolved = canonicalize(&mut response)
        .expect("resolve")
        .expect("controls");
    let block = response.task.excitations.clone().expect("written back");
    assert_eq!(block, canonical_block(&resolved));
    assert_eq!(block.roots, Some(3));
    assert_eq!(block.spin.as_deref(), Some("singlet"));
    assert_eq!(block.approximation.as_deref(), Some("tda"));
    assert_eq!(block.tolerance, Some(tddft::Settings::default().tolerance));
    assert_eq!(block.max_iterations, Some(100));
    assert_eq!(block.spectrum, None);
    // Spelling the defaults out is the same block.
    let mut spelled_out = excited(
        r#""method":"RHF""#,
        r#","excitations":{"roots":3,"spin":"Singlet","approximation":"TDA","tolerance":1e-6,"max_iterations":100}"#,
    );
    canonicalize(&mut spelled_out).expect("resolve");
    assert_eq!(spelled_out.task.excitations, response.task.excitations);

    let mut eom = excited(
        r#""method":"CCSD""#,
        r#","excitations":{"spin":"both","spectrum":{"shape":"Lorentzian","fwhm_ev":0.3,"start_ev":5,"end_ev":15,"points":101}}"#,
    );
    canonicalize(&mut eom).expect("resolve");
    let block = eom.task.excitations.expect("written back");
    assert_eq!(block.approximation, None);
    assert_eq!(block.spin.as_deref(), Some("both"));
    let spectrum = block.spectrum.expect("spectrum");
    assert_eq!(spectrum.shape, "lorentzian");
    assert_eq!(spectrum.points, 101);

    // Nothing is written on a job that asks for no excited states.
    let mut energy = spec(r#""method":{"method":"CCSD"}"#);
    assert_eq!(canonicalize(&mut energy).expect("resolve"), None);
    assert_eq!(energy.task.excitations, None);
}

#[test]
fn the_size_refusals_are_the_methods_own_ceilings() {
    let eom = controls(Family::Eom, &excited(r#""method":"CCSD""#, "")).expect("controls");
    let ceiling = eom::MAX_CORRELATED_ORBITALS;
    admit_size(&eom, ceiling, 5, 0).expect("at the ceiling");
    admit_size(&eom, ceiling + 2, 5, 2).expect("at the ceiling, two frozen");
    let error = admit_size(&eom, ceiling + 1, 5, 0).expect_err("one over");
    assert_eq!(error.code(), "UNSUPPORTED");
    let text = error.to_string();
    assert!(
        text.contains(SUBJECT) && text.contains("EOM-CCSD"),
        "{text}"
    );
    assert!(
        text.contains(&format!("{} correlated orbitals", ceiling + 1)),
        "{text}"
    );
    assert!(text.contains(&format!("at most {ceiling}")), "{text}");

    let response = controls(Family::Response, &excited(r#""method":"RHF""#, "")).expect("controls");
    // Water in STO-3G: 7 functions, 5 occupied, 10 pairs.
    admit_size(&response, 7, 5, 0).expect("three of ten");
    // Hydrogen in STO-3G: one pair, three roots.
    let error = admit_size(&response, 2, 1, 0).expect_err("three of one");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error.to_string().contains("task.excitations.roots"),
        "{error}"
    );
    assert!(
        error.to_string().contains("holds 1 occupied-virtual pairs"),
        "{error}"
    );
    let error = admit_size(&response, 1, 1, 0).expect_err("no virtual");
    assert!(
        error.to_string().contains("no occupied-virtual pair"),
        "{error}"
    );
}

#[test]
fn the_planned_workspace_is_the_methods_own_reservation() {
    let response = controls(Family::Response, &excited(r#""method":"RHF""#, "")).expect("controls");
    // Water in cc-pVDZ: 24 functions, 5 occupied, 95 pairs.
    let settings = tddft::Settings::default();
    let capacity = settings.capacity(95).expect("capacity");
    assert_eq!(
        workspace_bytes(&response, 24, 5, 0, 0, None).expect("bytes"),
        tddft::workspace_bytes(95, 24, capacity, settings.roots + settings.guard_roots)
            .expect("bytes")
    );
    // The ground state's reservation is not the response's to subtract.
    assert_eq!(
        workspace_bytes(&response, 24, 5, 0, u64::MAX, None).expect("bytes"),
        workspace_bytes(&response, 24, 5, 0, 0, None).expect("bytes")
    );

    let eom = controls(Family::Eom, &excited(r#""method":"CCSD""#, "")).expect("controls");
    let own = eom::workspace_bytes(4, 19, &EomSettings::default()).expect("bytes");
    assert_eq!(
        workspace_bytes(&eom, 24, 5, 1, 0, None).expect("bytes"),
        own
    );
    // Beyond what the plan already carries for the ground state, and never
    // below zero.
    assert_eq!(
        workspace_bytes(&eom, 24, 5, 1, 1024, None).expect("bytes"),
        own - 1024
    );
    assert_eq!(
        workspace_bytes(&eom, 24, 5, 1, u64::MAX, None).expect("bytes"),
        0
    );
    // A job over a ceiling is not priced.
    assert!(workspace_bytes(&eom, eom::MAX_CORRELATED_ORBITALS + 1, 5, 0, 0, None).is_err());
}

#[test]
fn factorised_eom_ccsd_is_held_to_its_own_storage_and_refused_what_it_does_not_compute() {
    let fitted =
        spec(r#""method":{"method":"CCSD"},"task":{"prop":"excitations"},"engine":{"fock":"df"}"#);
    validate_request(&fitted).expect("singlets from a fit");
    let resolved = controls(Family::Eom, &fitted).expect("controls");
    assert_eq!(resolved.route, Route::Fitted);
    // Above the dense equations' orbital ceiling, admitted by storage.
    let wide = eom::MAX_CORRELATED_ORBITALS + 40;
    admit_size(&resolved, wide, 5, 0).expect("the factorised route has no orbital ceiling");
    let own = eom::factorized::workspace_bytes(
        dimensions(wide, 5, 0, 1),
        &resolved.eom_settings(),
        rayon::current_num_threads(),
    )
    .expect("bytes");
    assert!(own <= cc_factorized::MAX_WORKSPACE_BYTES);
    // Priced at the plan's vector count, with the factors held beside it.
    let vectors = 8 * wide;
    let priced = workspace_bytes(&resolved, wide, 5, 0, 0, Some(vectors)).expect("bytes");
    let stage = eom::factorized::workspace_bytes(
        dimensions(wide, 5, 0, vectors),
        &resolved.eom_settings(),
        rayon::current_num_threads(),
    )
    .expect("bytes");
    assert_eq!(priced, stage + (vectors * wide * wide * 8) as u64);
    assert!(workspace_bytes(&resolved, wide, 5, 0, 0, None).is_err());
    // Above the factorised ceiling: the (ia|bc) block of 20 by 380 orbitals
    // alone is 8.8 GB.
    let error = admit_size(&resolved, 400, 20, 0).expect_err("over the factorised ceiling");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("factorised EOM-CCSD"), "{error}");
    let text = cost_unknown(&resolved, 24, 5, 1);
    assert!(text.contains("factorised EOM-CCSD"), "{text}");
    assert!(text.contains("engine.fock = \"df\""), "{text}");

    for (task, engine, names) in [
        (
            r#","excitations":{"spin":"both"}"#,
            r#""fock":"df""#,
            "triplet states",
        ),
        (
            r#","excitations":{"spin":"triplet"}"#,
            r#""cholesky_threshold":1e-6"#,
            "engine.cholesky_threshold = 1e-6",
        ),
        (
            r#","excitations":{"spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":5,"end_ev":15,"points":11}}"#,
            r#""fock":"direct","cholesky_threshold":1e-6"#,
            "a spectrum",
        ),
        ("", r#""fock":"direct""#, "engine.fock = \"direct\""),
    ] {
        let job = spec(&format!(
            r#""method":{{"method":"CCSD"}},"task":{{"prop":"excitations"{task}}},"engine":{{{engine}}}"#
        ));
        let error = validate_request(&job).expect_err(engine);
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let text = error.to_string();
        assert!(text.contains(SUBJECT) && text.contains(names), "{text}");
    }
    // The dense route is unchanged: triplets and a spectrum run on it.
    validate_request(&excited(
        r#""method":"CCSD""#,
        r#","excitations":{"spin":"both"}"#,
    ))
    .expect("dense triplets");
}

#[test]
fn the_cost_statement_names_the_counts_and_quotes_no_number_of_seconds() {
    let eom = controls(Family::Eom, &excited(r#""method":"CCSD""#, "")).expect("controls");
    let text = cost_unknown(&eom, 24, 5, 1);
    assert!(
        text.contains("no timing model covers excited states"),
        "{text}"
    );
    assert!(text.contains("o = 4") && text.contains("v = 19"), "{text}");
    assert!(text.contains("(2o)²(2v)⁴"), "{text}");
    let response = controls(Family::Response, &excited(r#""method":"RHF""#, "")).expect("controls");
    let text = cost_unknown(&response, 24, 5, 0);
    assert!(text.contains("95 occupied-virtual pairs"), "{text}");
    assert!(text.contains("3 roots per spin"), "{text}");
    assert!(text.contains("is not quoted"), "{text}");
}

#[test]
fn a_methods_sentence_gets_its_code_and_an_unknown_one_is_still_surfaced() {
    assert_eq!(
        response_warning_code(
            "the lowest singlet Tamm-Dancoff root is -1.0e-2 Eh, not positive: the reference is \
             unstable in this spin symmetry and is not the ground state of its method"
        ),
        TDA_ROOT_WARNING
    );
    assert_eq!(
        response_warning_code(
            "the reference is not Aufbau: an occupied orbital lies at or above a virtual one"
        ),
        NOT_AUFBAU_WARNING
    );
    assert_eq!(response_warning_code("something new"), METHOD_WARNING);
}

#[test]
fn a_wavelength_is_carried_only_where_it_is_a_number() {
    // 0.25 Eh = 6.802846561497 eV.
    let nanometres = wavelength(6.802_846_561_497).expect("positive energy");
    assert!((nanometres - 182.253_410_116).abs() < 1e-6);
    assert_eq!(wavelength(0.0), None);
    assert_eq!(wavelength(-1.0), None);
}
