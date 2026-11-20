use super::*;
use std::fmt::Write as _;

fn water(properties: &str) -> String {
    let mut text = "water\nqemicore\nfixture\n  3  2  0  0  0  0  0  0  0  0999 V2000\n".to_owned();
    for (s, x, y, z) in [
        ("O", 0.0, 0.0, 0.0),
        ("H", 0.76, 0.0, 0.50),
        ("H", -0.76, 0.0, 0.50),
    ] {
        writeln!(
            text,
            "{x:10.4}{y:10.4}{z:10.4} {s:<3} 0  0  0  0  0  0  0  0  0  0  0  0"
        )
        .unwrap();
    }
    text += "  1  2  1  0  0  0  0\n  1  3  1  0  0  0  0\n";
    text += properties;
    text += "M  END\n";
    text
}
const MOL2: &str = "@<TRIPOS>MOLECULE\nwater\n3 2 1 0 0\nSMALL\nUSER_CHARGES\n@<TRIPOS>ATOM\n10 O1 0 0 0 O.3 1 RES -0.834\n40 H1 0.76 0 0.5 H 1 RES 0.417\n20 H2 -0.76 0 0.5 H 1 RES 0.417\n@<TRIPOS>BOND\n90 40 10 1\n70 10 20 1\n@<TRIPOS>SUBSTRUCTURE\n1 RES 10\n";

#[test]
fn sdf_preserves_bonds_charge_isotope_labels_and_first_record_geometry() {
    let mut text = water("M  CHG  2   1  -1   2   1\nM  ISO  1   2   2\n");
    // M CHG overrides a conflicting but valid deprecated atom-block code.
    text = text.replace("O   0  0", "O   0  3");
    text += "> <note>\nUnicode data: 물\n\n$$$$\nnot a second structure\n";
    let structure = parse(&text, Format::Sdf, 0, 1, &[], &[]).unwrap();
    assert_eq!(structure.topology.formal_charges(), [-1, 1, 0]);
    assert_eq!(structure.topology.isotopes(), [0, 2, 0]);
    assert_eq!(
        structure
            .topology
            .bonds()
            .iter()
            .map(|b| b.atoms)
            .collect::<Vec<_>>(),
        [[0, 1], [0, 2]]
    );
    assert_eq!(
        structure.molecule.atoms,
        crate::io::sdf::parse(&text, 0, 1).unwrap().atoms
    );
    assert!(parse(&text, Format::Sdf, 0, 1, &[0, 0, 0], &[]).is_err());
    assert!(parse(&text, Format::Sdf, 0, 1, &[], &[0, 0, 0]).is_err());
}

#[test]
fn isotope_records_override_legacy_mass_differences() {
    let text = water("").replacen("H   0", "H   1", 1);
    assert_eq!(
        parse(&text, Format::Sdf, 0, 1, &[], &[])
            .unwrap()
            .topology
            .isotopes(),
        [0, 2, 0]
    );
    let text = text.replace("M  END", "M  ISO  1   1  18\nM  END");
    assert_eq!(
        parse(&text, Format::Sdf, 0, 1, &[], &[])
            .unwrap()
            .topology
            .isotopes(),
        [18, 0, 0]
    );
}

#[test]
fn sdf_refuses_bad_labels_stereo_queries_truncation_and_unknown_properties() {
    let overflow = water("M  CHG  2   1 2147483647   2 1\n");
    assert_eq!(
        crate::io::sdf::parse(&overflow, 0, 1).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let overflow = water(&format!("M  CHG {}\n", usize::MAX));
    assert_eq!(
        crate::io::sdf::parse(&overflow, 0, 1).unwrap_err().code(),
        "INVALID_INPUT"
    );
    for prop in [
        "M  CHG  1   4   0\n",
        "M  CHG  2   1   0   1   0\n",
        "M  ISO  1   1   1\n",
        "M  ISO  1   0  18\n",
        "M  CHG  9\n",
        "M  CHG  1   1  127\n",
        "M  ISO  1   1   0\n",
        "M  ISO  1   1  100\n",
        "M  RAD  1   1   2\n",
        "M  ALS  1\n",
        "M  ISO  1   1  18\nM  ISO  1   1  18\n",
    ] {
        assert!(
            parse(&water(prop), Format::Sdf, 0, 1, &[], &[]).is_err(),
            "{prop}"
        );
    }
    // A lone nonzero charge is refused by the charge sum as well, so the range
    // is probed with net-neutral pairs that only the -15..=15 check separates.
    let pair = |q: i32| water(&format!("M  CHG  2   1 {q}   2 {}\n", -q));
    assert_eq!(
        parse(&pair(15), Format::Sdf, 0, 1, &[], &[])
            .unwrap()
            .topology
            .formal_charges(),
        [15, -15, 0]
    );
    let error = parse(&pair(16), Format::Sdf, 0, 1, &[], &[])
        .unwrap_err()
        .to_string();
    assert!(error.contains("-15..=15"), "{error}");
    for text in [
        water("").replace("M  END\n", ""),
        water("").replace("  1  2  1  0", "  1  2  5  0"),
        water("").replace("  1  2  1  0", "  1  2  1  1"),
        water("").replace("O   0  0  0", "O   0  0  1"),
        water("").replace("V2000", "V3000"),
    ] {
        assert!(parse(&text, Format::Sdf, 0, 1, &[], &[]).is_err(), "{text}");
    }
}

#[test]
fn mol2_ids_are_references_not_row_numbers_and_partial_charges_are_not_formal() {
    let text = format!("{MOL2}@<TRIPOS>MOLECULE\nignored\n1 0\n");
    let structure = parse(&text, Format::Mol2, 0, 1, &[], &[]).unwrap();
    assert_eq!(structure.topology.formal_charges(), [0, 0, 0]);
    assert_eq!(
        structure
            .topology
            .bonds()
            .iter()
            .map(|b| b.atoms)
            .collect::<Vec<_>>(),
        [[0, 1], [0, 2]]
    );
    assert_eq!(
        structure.molecule.atoms[1].position.x.to_bits(),
        crate::io::mol2::parse(MOL2, 0, 1).unwrap().atoms[1]
            .position
            .x
            .to_bits()
    );
    let structure = parse(MOL2, Format::Mol2, 1, 2, &[1, 0, 0], &[18, 2, 0]).unwrap();
    assert_eq!(structure.topology.formal_charges(), [1, 0, 0]);
    assert_eq!(structure.topology.isotopes(), [18, 2, 0]);
    assert!(parse(MOL2, Format::Mol2, 1, 2, &[], &[]).is_err());
}

#[test]
fn mol2_aromatic_and_amide_labels_have_explicit_discrete_mappings() {
    let text = MOL2
        .replace("90 40 10 1", "90 40 10 ar")
        .replace("70 10 20 1", "70 10 20 am");
    let structure = parse(&text, Format::Mol2, 0, 1, &[], &[]).unwrap();
    assert_eq!(
        structure
            .topology
            .bonds()
            .iter()
            .map(|b| b.order)
            .collect::<Vec<_>>(),
        [4, 1]
    );
}

#[test]
fn mol2_refuses_duplicate_missing_ids_bad_counts_and_unrepresented_chemistry() {
    for text in [
        MOL2.replace("40 H1", "10 H1"),
        MOL2.replace("40 H1", "0 H1"),
        MOL2.replace("90 40 10", "90 99 10"),
        MOL2.replace("90 40 10", "90 10 10"),
        MOL2.replace("70 10 20", "90 10 20"),
        MOL2.replace("70 10 20", "70 10 40"),
        MOL2.replace("3 2 1 0 0", "3 3 1 0 0"),
        MOL2.replace("3 2 1 0 0", "3 1 1 0 0"),
        MOL2.replace("90 40 10 1", "90 40 10 un"),
        MOL2.replace("SUBSTRUCTURE", "UNITY_ATOM_ATTR"),
    ] {
        assert!(
            parse(&text, Format::Mol2, 0, 1, &[], &[]).is_err(),
            "{text}"
        );
    }
}

#[test]
fn import_bounds_and_nonbonded_formats_are_refused() {
    // Each probe is a readable first record padded past one limit, so only the
    // bound can refuse it: MOL2 skips `#` lines and the SDF reader stops at
    // `$$$$`. The short forms of the same padding are read, which is the control.
    let refusal =
        |text: &str, kind: Format| parse(text, kind, 0, 1, &[], &[]).unwrap_err().to_string();
    assert!(parse(&format!("{MOL2}# note\n"), Format::Mol2, 0, 1, &[], &[]).is_ok());
    let long_line = format!("{MOL2}#{}\n", "x".repeat(MAX_LINE_BYTES));
    let error = refusal(&long_line, Format::Mol2);
    assert!(error.contains("line exceeds 4096 bytes"), "{error}");
    let record = format!("{}$$$$\n", water(""));
    assert!(parse(&format!("{record}x\n\n"), Format::Sdf, 0, 1, &[], &[]).is_ok());
    let filler = format!("{}\n", "x".repeat(MAX_LINE_BYTES));
    let repeats = MAX_INPUT_BYTES / filler.len() + 1;
    let too_large = format!("{record}{}", filler.repeat(repeats));
    assert!(too_large.len() > MAX_INPUT_BYTES);
    assert!(too_large.lines().count() <= MAX_INPUT_LINES);
    let error = refusal(&too_large, Format::Sdf);
    assert!(error.contains("exceeds one MiB"), "{error}");
    let too_long = format!("{record}{}", "\n".repeat(MAX_INPUT_LINES + 1));
    assert!(too_long.len() <= MAX_INPUT_BYTES);
    let error = refusal(&too_long, Format::Sdf);
    assert!(error.contains("or 40000 lines"), "{error}");
    assert_eq!(
        parse("H 0 0 0", Format::Xyz, 0, 2, &[], &[])
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let text = water("").replace("  3  2", "257  2");
    let error = refusal(&text, Format::Sdf);
    assert!(error.contains("256-atom simple graph"), "{error}");
}
