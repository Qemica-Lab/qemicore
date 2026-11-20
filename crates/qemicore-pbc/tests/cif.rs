//! Self-contained CIF fixtures; no external engine, database or file lookup.
use qemicore_common::{
    ctx::Ctx,
    units::{Angle, BOHR_PER_ANGSTROM, Length},
};
use qemicore_pbc::{
    Crystal, Lattice, cif,
    kpoints::{self, Centering, MeshSpec},
    poscar,
};
use std::fmt::Write as _;

const CELL: &str = "_cell_length_a 4\n_cell_length_b 4\n_cell_length_c 4\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n";
const SITE: &str =
    "loop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n";
const P1: &str = "_space_group_IT_number 1\n";
fn doc(sym: &str, sites: &str) -> String {
    format!("data_test\n{CELL}{sym}{SITE}{sites}\n")
}
fn read(text: &str) -> cif::Import {
    cif::parse(&Ctx::new(), text, [true; 3], Length::bohr(1e-7)).unwrap()
}
fn refuse(text: &str) {
    assert!(
        cif::parse(&Ctx::new(), text, [true; 3], Length::bohr(1e-7)).is_err(),
        "accepted {text}"
    );
}
fn ops(values: &str) -> String {
    format!("loop_\n_space_group_symop_operation_xyz\n{values}\n")
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-11, "{a} != {b}");
}

#[test]
fn p1_conventional_cell_matches_poscar_and_roundtrips_native_json() {
    let ctx = Ctx::new();
    let import = read(&doc(P1, "Si .125 .25 .375\nO .5 .75 .625"));
    let p = poscar::parse(
        &ctx,
        "cell\n1\n4 0 0\n0 4 0\n0 0 4\nSi O\n1 1\nDirect\n.125 .25 .375\n.5 .75 .625\n",
        [true; 3],
    )
    .unwrap();
    assert_eq!(import.crystal(), &p);
    let c = Crystal::from_json(&ctx, &p.to_json(&ctx).unwrap()).unwrap();
    assert_eq!(
        c.content_hash(&ctx).unwrap(),
        import.crystal().content_hash(&ctx).unwrap()
    );
    assert_eq!(import.source_rows(), [0, 1]);
    assert_eq!(import.block(), "test");
    assert!(import.omitted_tags().is_empty());
}

#[test]
fn triclinic_parameters_recover_lengths_angles_and_right_handed_setting() {
    let lengths = [3., 4., 5.];
    let angles = [75., 80., 110.];
    let l = Lattice::from_parameters(lengths.map(Length::angstrom), angles.map(Angle::degrees))
        .unwrap();
    let v = l.vectors_bohr();
    let norm = |a: [f64; 3]| a[0].hypot(a[1]).hypot(a[2]);
    for i in 0..3 {
        close(norm(v[i]), lengths[i] * BOHR_PER_ANGSTROM);
    }
    for ((i, j), expected) in [(1, 2), (0, 2), (0, 1)].into_iter().zip(angles) {
        let cosine =
            (v[i][0] * v[j][0] + v[i][1] * v[j][1] + v[i][2] * v[j][2]) / (norm(v[i]) * norm(v[j]));
        close(cosine.acos().to_degrees(), expected);
    }
    assert!(l.is_right_handed());
    assert_eq!(v[0][1].to_bits(), 0_f64.to_bits());
    assert_eq!(v[0][2].to_bits(), 0_f64.to_bits());
    assert_eq!(v[1][2].to_bits(), 0_f64.to_bits());
}

#[test]
fn cell_parameter_domains_refuse_nonpositive_lengths_and_impossible_metrics() {
    for lengths in [
        [-1., 4., 4.],
        [0., 4., 4.],
        [f64::NAN, 4., 4.],
        [1e7, 4., 4.],
    ] {
        assert!(
            Lattice::from_parameters(lengths.map(Length::bohr), [Angle::degrees(90.); 3]).is_err()
        );
    }
    for angles in [
        [0., 90., 90.],
        [180., 90., 90.],
        [f64::NAN, 90., 90.],
        [10., 10., 150.],
        [120., 120., 120.],
    ] {
        assert!(
            Lattice::from_parameters([Length::bohr(4.); 3], angles.map(Angle::degrees)).is_err()
        );
    }
}

#[test]
fn uncertainties_keep_source_units_and_exponent_before_parentheses() {
    let text = doc(P1, "Si 1.25e-1(2) .25(3) 0")
        .replace("_cell_length_a 4", "_cell_length_a 4.000(12)")
        .replace("_cell_angle_alpha 90", "_cell_angle_alpha 9.0e1(2)");
    let import = read(&text);
    let u = import.uncertainties();
    assert_eq!(u.len(), 4);
    assert_eq!(u[0].row, None);
    close(u[0].standard_uncertainty, 0.012);
    close(u[1].standard_uncertainty, 2.);
    close(u[2].standard_uncertainty, 0.002);
    close(u[3].standard_uncertainty, 0.03);
    assert_eq!(u[2].row, Some(0));
    close(u[2].value, 0.125);
}

#[test]
fn strict_numeric_grammar_refuses_character_unknown_nonfinite_and_bad_uncertainties() {
    for token in [
        "'4'",
        "\"4\"",
        "?",
        ".",
        "NaN",
        "inf",
        "4D0",
        "4(2)e0",
        "4()",
        "4(2.0)",
        "4(2)(3)",
        "4e",
        "4e999",
        "1e-999",
        "1.2.3",
        "4(1e2)",
        "4e-999(1)",
    ] {
        refuse(
            &doc(P1, "Si 0 0 0").replace("_cell_length_a 4", &format!("_cell_length_a {token}")),
        );
    }
    for token in ["4", "+4", "4.", ".4e1", "40e-1", "4.0(0)", "4E+0(2)"] {
        read(&doc(P1, "Si 0 0 0").replace("_cell_length_a 4", &format!("_cell_length_a {token}")));
    }
}

#[test]
fn quotes_comments_multiline_text_case_and_crlf_are_supported() {
    let text=doc("_SYMMETRY_SPACE_GROUP_NAME_H-M 'P 1'\n_chemical_name_common 'a dog's life'\n_note foo#bar\n_description\n;first line\nloop_ not a control here\n;\n", "Si 0 0 0 # comment")
        .replace("loop_","LoOp_").replace("data_test","DaTa_Test").replace("_cell_length_a","_CELL_LENGTH_A");
    let import = read(&text.replace('\n', "\r\n"));
    assert_eq!(import.block(), "Test");
    assert_eq!(
        import.omitted_tags(),
        ["_chemical_name_common", "_description", "_note"]
    );
}

#[test]
fn syntax_errors_are_refused_without_partial_structure() {
    for prefix in [
        "_note 'unterminated\n",
        "_note\n;unterminated\n",
        "_note [reserved]\n",
        "_note 'across\nline'\n",
        "save_frame\n",
        "global_\n",
        "stop_\n",
        "_note\n",
        "_note x\n_NOTE y\n",
        "loop_\n_note\n",
        "loop_\n_note\n_other\none\n",
        "orphan\n",
    ] {
        refuse(&doc(&format!("{P1}{prefix}"), "Si 0 0 0"));
    }
    refuse(&format!("#\\#CIF_2.0\n{}", doc(P1, "Si 0 0 0")));
    refuse(&doc(P1, "Si 0 0 0").replace("data_test", "data_"));
    refuse(&format!("{}\n_note café", doc(P1, "Si 0 0 0")));
    refuse(&doc(P1, "Si 0 0"));
}

#[test]
fn multiple_blocks_require_explicit_case_insensitive_selection() {
    let first = doc(P1, "Si 0 0 0");
    let text = format!("{first}\ndata_second\n_note 'not a structure'\n");
    refuse(&text);
    let ctx = Ctx::new();
    let import = cif::parse_block(&ctx, &text, "TEST", [true; 3], Length::bohr(1e-7)).unwrap();
    assert_eq!(import.crystal(), read(&first).crystal());
    assert_ne!(import.source_hash(), read(&first).source_hash());
    assert!(cif::parse_block(&ctx, &text, "missing", [true; 3], Length::bohr(1e-7)).is_err());
    refuse(&format!(
        "{first}{}",
        first.replace("data_test", "data_TEST")
    ));
}

#[test]
fn no_external_symmetry_lookup_and_no_unstated_p1_assumption() {
    for sym in [
        "",
        "_space_group_IT_number 2\n",
        "_space_group_name_H-M_alt 'P -1'\n",
        "_space_group_IT_number 1\n_symmetry_Int_Tables_number 2\n",
        "_space_group_IT_number '1'\n",
    ] {
        refuse(&doc(sym, "Si 0 0 0"));
    }
    for sym in [
        P1,
        "_symmetry_Int_Tables_number 1\n",
        "_space_group_name_Hall 'P 1'\n",
        "_space_group_name_H-M_alt 'P 1'\n",
    ] {
        read(&doc(sym, "Si 0 0 0"));
    }
}

#[test]
fn inversion_expands_general_sites_and_deduplicates_special_positions() {
    let import = read(&doc(
        &ops("'x,y,z'\n'-x,-y,-z'"),
        "Si .125 .25 .375\nO 0 0 0",
    ));
    assert_eq!(import.crystal().sites().len(), 3);
    assert_eq!(
        import.crystal().sites()[1].fractional.map(f64::to_bits),
        [0.875, 0.75, 0.625].map(f64::to_bits)
    );
    assert_eq!(import.source_rows(), [0, 0, 1]);
    assert_eq!(import.operations().len(), 2);
}

#[test]
fn screw_glide_rational_translation_and_legacy_alias_are_native() {
    let values = "'x,y,z'\n'-x,y+1/2,-z'";
    let text = doc(&ops(values), "Si .125 .25 .375");
    let import = read(&text);
    assert_eq!(
        import.crystal().sites()[1].fractional.map(f64::to_bits),
        [0.875, 0.75, 0.625].map(f64::to_bits)
    );
    let alias = text.replace(
        "_space_group_symop_operation_xyz",
        "_symmetry_equiv_pos_as_xyz",
    );
    assert_eq!(import.crystal(), read(&alias).crystal());
    let both = doc(
        &format!(
            "{}loop_\n_symmetry_equiv_pos_as_xyz\n'-x,y+.5,-z'\n'x+1,y,z'\n",
            ops(values)
        ),
        "Si .125 .25 .375",
    );
    assert_eq!(import.crystal(), read(&both).crystal());
    refuse(&both.replace("'-x,y+.5,-z'", "'-x,y,-z'"));
}

#[test]
fn hexagonal_rotation_accepts_signed_variable_sums() {
    let text = doc(&ops("'x,y,z'\n'-y,x-y,z'\n'-x+y,-x,z'"), "Si .125 .25 .375")
        .replace("_cell_angle_gamma 90", "_cell_angle_gamma 120");
    let import = read(&text);
    assert_eq!(import.crystal().sites().len(), 3);
    assert_eq!(import.operations().len(), 3);
}

#[test]
fn incomplete_nonmetric_and_non_affine_operations_are_refused() {
    for values in [
        "'-x,-y,-z'",
        "'x,y,z'\n'x+1/3,y,z'",
        "'x,y,z'\n'x+y,y,z'",
        "'x,y,z'\n'2*x,y,z'",
        "'x,y,z'\n'x/2,y,z'",
        "'x,y,z'\n'x+1/0,y,z'",
        "'x,y,z'\n'x+1/2/3,y,z'",
        "'x,y,z'\n'x+,y,z'",
        "'x,y,z'\n'sin(x),y,z'",
        "'x,y'",
        "'x,y,z'\n'x+1e-2,y,z'",
    ] {
        refuse(&doc(&ops(values), "Si .125 .25 .375"));
    }
}

#[test]
fn source_orbit_overlap_is_not_silently_merged_even_for_same_elements() {
    refuse(&doc(P1, "Si 0 0 0\nSi 1 0 0"));
    refuse(&doc(P1, "Si 0 0 0\nO 0 0 0"));
    refuse(&doc(
        &ops("'x,y,z'\n'-x,-y,-z'"),
        "Si .125 .25 .375\nSi .875 .75 .625",
    ));
}

#[test]
fn occupancy_disorder_cartesian_and_unsupported_species_are_explicit_refusals() {
    for occupancy in ["0.5", "?", ".", "1(2)", "'1'"] {
        refuse(&doc(
            P1,
            &format!("_atom_site_occupancy\nSi 0 0 0 {occupancy}"),
        ));
    }
    read(&doc(P1, "_atom_site_occupancy\nSi 0 0 0 1"));
    for tag in [
        "_atom_site_disorder_group",
        "_atom_site_calc_flag",
        "_atom_site_Cartn_x",
        "_atom_site_moment_crystalaxis_x",
        "_cell_wave_vector_x",
    ] {
        refuse(&doc(&format!("{P1}{tag} 0\n"), "Si 0 0 0"));
    }
    // Francium: the element table reached radon on 2026-10-25, so every
    // element before it is a species; the first one past it is not.
    for symbol in ["Fr", "X", "Na+", "Cl1-", "Si1", "?"] {
        refuse(&doc(P1, &format!("{symbol} 0 0 0")));
    }
    refuse(&doc(P1, "Si1 0 0 0").replace("_atom_site_type_symbol", "_atom_site_label"));
}

#[test]
fn unrelated_loops_are_not_zipped_together_by_row_count() {
    let text = format!(
        "data_test\n{CELL}{P1}loop_\n_atom_site_type_symbol\nSi\nloop_\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n0 0 0\n"
    );
    refuse(&text);
    let scalar = format!(
        "data_test\n{CELL}{P1}_atom_site_type_symbol Si\n_atom_site_fract_x 0\n_atom_site_fract_y 0\n_atom_site_fract_z 0\n"
    );
    assert_eq!(read(&scalar).crystal().sites().len(), 1);
}

#[test]
fn caller_periodicity_controls_wrapping_and_invalid_tolerances_are_rejected() {
    let text = doc(P1, "Si -0.125 1.25 2.5");
    for mask in 0..8 {
        let flags = std::array::from_fn(|i| mask & (1 << i) != 0);
        let import = cif::parse(&Ctx::new(), &text, flags, Length::bohr(1e-7)).unwrap();
        let expected = std::array::from_fn(|i| {
            if flags[i] {
                [0.875, 0.25, 0.5][i]
            } else {
                [-0.125, 1.25, 2.5][i]
            }
        });
        assert_eq!(
            import.crystal().sites()[0].fractional.map(f64::to_bits),
            expected.map(f64::to_bits)
        );
    }
    for tol in [0., -1., f64::NAN, 10.] {
        assert!(cif::parse(&Ctx::new(), &text, [true; 3], Length::bohr(tol)).is_err());
    }
    let screw = doc(&ops("'x,y,z'\n'-x,y+1/2,-z'"), "Si .125 .25 .375");
    assert!(cif::parse(&Ctx::new(), &screw, [true, false, true], Length::bohr(1e-7)).is_err());
}

#[test]
fn source_and_expansion_work_limits_are_refusals() {
    let capped = |text: &str, detail: &str| {
        let error = cif::parse(&Ctx::new(), text, [true; 3], Length::bohr(1e-7)).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains(detail), "{error}");
    };
    capped(
        &format!("#{}\n{}", "x".repeat(1_048_576), doc(P1, "Si 0 0 0")),
        "1 MiB",
    );
    capped(&doc(P1, &"Si 0 0 0\n".repeat(513)), "512 source");
    capped(
        &doc(&ops(&"'x,y,z'\n".repeat(385)), "Si 0 0 0"),
        "384 listed",
    );
    capped(
        &doc(&ops("'x,y,z'\n'-x,-y,-z'"), &"Si 0 0 0\n".repeat(257)),
        "512 candidates",
    );
    let mut translations = String::new();
    for n in 0..32 {
        writeln!(&mut translations, "'x+{n}/32,y,z'").unwrap();
    }
    // Exactly 512 candidates, but 32*512^2 exceeds the pair-work ceiling.
    capped(
        &doc(&ops(&translations), &"Si 0 0 0\n".repeat(16)),
        "8 million",
    );
}

#[test]
fn cancellation_and_large_input_memory_admission_release_reservations() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        cif::parse(&ctx, &doc(P1, "Si 0 0 0"), [true; 3], Length::bohr(1e-7))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let tiny = Ctx::new().with_memory_limit(1_048_576);
    let text = format!(
        "{}{}",
        format!("#{}\n", "x".repeat(1024)).repeat(8),
        doc(P1, "Si 0 0 0")
    );
    assert_eq!(
        cif::parse(&tiny, &text, [true; 3], Length::bohr(1e-7))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let ctx = Ctx::new();
    cif::parse(&ctx, &text, [true; 3], Length::bohr(1e-7)).unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert!(
        cif::parse(
            &ctx,
            &format!("{text}\n_bad"),
            [true; 3],
            Length::bohr(1e-7)
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn source_hash_is_text_sensitive_but_crystal_identity_is_not() {
    let text = doc(P1, "Si .125 .25 .375");
    let a = read(&text);
    let b = read(&text);
    let c = read(&format!("# different comment\n{text}"));
    assert_eq!(a.source_hash(), b.source_hash());
    assert_ne!(a.source_hash(), c.source_hash());
    assert_eq!(a.crystal(), c.crystal());
}

#[test]
fn cif_line_and_identifier_limits_include_comments_and_text_fields() {
    let base = doc(P1, "Si 0 0 0");
    read(&format!("#{}\n{base}", "x".repeat(2047)));
    refuse(&format!("#{}\n{base}", "x".repeat(2048)));
    read(&base.replace("data_test", &format!("data_{}", "x".repeat(75))));
    refuse(&base.replace("data_test", &format!("data_{}", "x".repeat(76))));
    read(&format!("{base}\n_{} value\n", "x".repeat(74)));
    refuse(&format!("{base}\n_{} value\n", "x".repeat(75)));
    refuse(&format!("{base}\n_note\n;{}\n;\n", "x".repeat(2048)));
    // A semicolon may start an unquoted value away from the first column.
    read(&format!("{base}\n_note ;literal\n"));
}

#[test]
fn expanded_crystal_and_group_feed_native_irreducible_kmesh() {
    let import = read(&doc(&ops("'x,y,z'\n'-x,-y,-z'"), "Si .125 .25 .375"));
    let mesh = kpoints::build(
        &Ctx::new(),
        import.crystal(),
        MeshSpec {
            divisions: [4, 1, 1],
            centering: Centering::Gamma,
            half_shift: [false; 3],
        },
        import.operations(),
        false,
        Length::bohr(1e-7),
    )
    .unwrap();
    assert_eq!(mesh.points().len(), 3);
    assert_eq!(mesh.full_to_irreducible(), [0, 1, 2, 1]);
}
