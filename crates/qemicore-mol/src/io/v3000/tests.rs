use super::*;
use crate::io::{self, Format, topology::MAX_INPUT_BYTES};
use std::fmt::Write as _;

// Original synthetic geometry and identifiers; not a format-manual example.
const WATER: &str = "water\nqemicore\nsynthetic reader test\n  0  0  0  0  0  0  0  0  0  0999 V3000\n\
M  V30 BEGIN CTAB\nM  V30 COUNTS 3 2 0 0 0\nM  V30 BEGIN ATOM\n\
M  V30 90 O 0 0 0 0\nM  V30 7 H 0.7586 0 0.5043 0 MASS=2\n\
M  V30 31 H -0.7586 0 0.5043 0\nM  V30 END ATOM\n\
M  V30 BEGIN BOND\nM  V30 82 1 90 31\nM  V30 4 1 7 90\n\
M  V30 END BOND\nM  V30 END CTAB\nM  END\n";

fn water(text: &str) -> Result<Structure> {
    parse(text, 0, 1, &[], &[])
}

fn single(attributes: &str) -> String {
    format!(
        "one\n\n\n  0  0  0  0  0  0  0  0  0  0999 V3000\n\
M  V30 BEGIN CTAB\nM  V30 COUNTS 1 0 0 0 0\nM  V30 BEGIN ATOM\n\
M  V30 912 O 0 0 0 0 {attributes}\nM  V30 END ATOM\n\
M  V30 END CTAB\nM  END\n"
    )
}

#[test]
fn preserves_input_atom_order_and_remaps_explicit_identifiers() {
    let parsed = water(WATER).unwrap();
    let geometry = io::parse(
        "O 0 0 0\nH 0.7586 0 0.5043\nH -0.7586 0 0.5043",
        Format::Xyz,
        0,
        1,
    )
    .unwrap();
    assert_eq!(parsed.molecule, geometry);
    assert_eq!(parsed.topology.elements(), [8, 1, 1]);
    assert_eq!(parsed.topology.formal_charges(), [0, 0, 0]);
    assert_eq!(parsed.topology.isotopes(), [0, 2, 0]);
    assert_eq!(
        parsed.topology.bonds(),
        [
            Bond {
                atoms: [0, 1],
                order: 1
            },
            Bond {
                atoms: [0, 2],
                order: 1
            }
        ]
    );
    for order in 1..=4 {
        let text = WATER.replace("82 1 90 31", &format!("82 {order} 90 31"));
        assert_eq!(water(&text).unwrap().topology.bonds()[1].order, order);
    }
    let permuted_bonds =
        WATER.replace("82 1 90 31\nM  V30 4 1 7 90", "4 1 90 7\nM  V30 82 1 31 90");
    assert_eq!(water(&permuted_bonds).unwrap().topology, parsed.topology);
}

#[test]
fn labels_are_assertions_and_charge_multiplicity_are_not_overwritten() {
    let parsed = parse(WATER, 0, 1, &[0, 0, 0], &[0, 2, 0]).unwrap();
    assert_eq!(parsed.topology.isotopes(), [0, 2, 0]);
    for (q, masses) in [
        (&[0, 0][..], &[][..]),
        (&[1, 0, 0][..], &[][..]),
        (&[][..], &[0, 0, 0][..]),
    ] {
        assert!(parse(WATER, 0, 1, q, masses).is_err());
    }
    let ion = single("CHG=-1 MASS=18");
    let parsed = parse(&ion, -1, 2, &[-1], &[18]).unwrap();
    assert_eq!(parsed.molecule.charge, -1);
    assert_eq!(parsed.molecule.multiplicity, 2);
    assert_eq!(parsed.topology.formal_charges(), [-1]);
    assert!(parse(&ion, 0, 1, &[], &[]).is_err());
    assert!(parse(&ion, -1, 1, &[], &[]).is_err());
    for attributes in [
        "CHG=16",
        "CHG=-16",
        "CHG=128",
        "MASS=0",
        "MASS=7",
        "MASS=18.5",
        "MASS=65536",
        "CHG=0 chg=0",
        "MASS=18 MASS=18",
    ] {
        assert!(water(&single(attributes)).is_err(), "{attributes}");
    }
    // A lone nonzero charge is refused by the charge sum as well, so the range
    // is probed with net-neutral pairs that only the -15..=15 check separates.
    let pair = |q: i32| {
        let hydrogen = format!("31 H -0.7586 0 0.5043 0 CHG={}", -q);
        WATER
            .replace("90 O 0 0 0 0", &format!("90 O 0 0 0 0 CHG={q}"))
            .replace("31 H -0.7586 0 0.5043 0", &hydrogen)
    };
    assert_eq!(
        water(&pair(15)).unwrap().topology.formal_charges(),
        [15, 0, -15]
    );
    assert_eq!(
        water(&pair(-15)).unwrap().topology.formal_charges(),
        [-15, 0, 15]
    );
    for q in [16, -16] {
        let error = water(&pair(q)).unwrap_err().to_string();
        assert!(error.contains("-15..=15"), "{error}");
    }
}

#[test]
fn continuation_joins_without_inserting_spaces_and_quotes_remain_bounded() {
    let continued = WATER
        .replace("90 O 0 0 0 0", "90 \"O\" 0 0 0 0")
        .replace("0.7586", "0.75-\nM  V30 86");
    let actual = water(&continued).unwrap();
    let original = water(WATER).unwrap();
    assert_eq!(actual.molecule, original.molecule);
    assert_eq!(actual.topology, original.topology);
    let lowercase = continued
        .replace("M  V30", "m  v30")
        .replace("BEGIN", "begin")
        .replace("END", "end")
        .replace("COUNTS", "counts")
        .replace("MASS", "mass");
    assert_eq!(water(&lowercase).unwrap().topology, original.topology);
    for symbol in ["\"O", "\"O\"suffix", "O\"", "\"O\"\"x\"", "\"O H\""] {
        assert!(water(&WATER.replace("90 O", &format!("90 {symbol}"))).is_err());
    }
    assert!(water(&WATER.replace("MASS=2", "MASS=-\nM  V30 2")).is_ok());
}

#[test]
fn validates_graph_counts_identifiers_and_endpoints_without_perception() {
    for (from, to) in [
        ("COUNTS 3 2", "COUNTS 0 0"),
        ("COUNTS 3 2", "COUNTS 257 2"),
        ("COUNTS 3 2", "COUNTS 3 4"),
        ("COUNTS 3 2", "COUNTS 3 1"),
        ("COUNTS 3 2", "COUNTS 2 1"),
        ("COUNTS 3 2", "COUNTS 999999999999999999999 2"),
        ("90 O", "0 O"),
        ("31 H", "7 H"),
        ("82 1 90 31", "0 1 90 31"),
        ("4 1 7 90", "82 1 7 90"),
        ("82 1 90 31", "82 1 90 900"),
        ("82 1 90 31", "82 1 90 0"),
        ("82 1 90 31", "82 1 90 90"),
        ("82 1 90 31", "82 2 90 7"),
        ("90 O", "-1 O"),
    ] {
        assert!(water(&WATER.replace(from, to)).is_err(), "{from} -> {to}");
    }
    let disconnected = single("");
    assert!(water(&disconnected).is_ok());
    // In WATER a repeated atom identifier also orphans a bond endpoint, so the
    // identifier check is probed on a bondless pair that nothing else refuses.
    let pair = disconnected
        .replace("COUNTS 1 0", "COUNTS 2 0")
        .replace("912 O 0 0 0 0 \n", "5 H 0 0 0 0\nM  V30 6 H 1 0 0 0\n");
    assert!(water(&pair).is_ok());
    let repeated = pair.replace("6 H", "5 H");
    let error = water(&repeated).unwrap_err().to_string();
    assert!(error.contains("repeated atom identifier"), "{error}");
    let empty_block = disconnected.replace(
        "M  V30 END CTAB",
        "M  V30 BEGIN BOND\nM  V30 END BOND\nM  V30 END CTAB",
    );
    assert!(water(&empty_block).is_ok());
}

#[test]
fn rejects_unrepresented_atom_bond_and_block_semantics() {
    for attributes in [
        "RAD=2",
        "CFG=1",
        "VAL=2",
        "HCOUNT=-1",
        "STBOX=1",
        "INVRET=1",
        "EXACHG=1",
        "SUBST=1",
        "UNSAT=1",
        "RBCNT=1",
        "ATTCHPT=1",
        "FOO=0",
        "RGROUPS=(1 1)",
    ] {
        assert!(water(&single(attributes)).is_err(), "{attributes}");
    }
    for symbol in ["*", "A", "Q", "R#", "[C,N]", "NOT [C,N]"] {
        assert_eq!(
            water(&WATER.replace("90 O", &format!("90 {symbol}")))
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    for property in [
        "CFG=1",
        "TOPO=1",
        "RXCTR=-1",
        "STBOX=1",
        "ATTACH=ALL",
        "ENDPTS=(2 7 31)",
        "DISP=DATIVE",
        "FOO=0",
        "CFG=0 cfg=0",
    ] {
        assert!(
            water(&WATER.replace("82 1 90 31", &format!("82 1 90 31 {property}"))).is_err(),
            "{property}"
        );
    }
    for order in [0, 5, 6, 7, 8, 9, 10, 255] {
        assert_eq!(
            water(&WATER.replace("82 1", &format!("82 {order}")))
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
    }
    for block in ["SGROUP", "COLLECTION", "RGROUP", "TEMPLATE", "OBJ3D"] {
        let text = WATER.replace(
            "M  V30 END CTAB",
            &format!("M  V30 BEGIN {block}\nM  V30 END {block}\nM  V30 END CTAB"),
        );
        assert_eq!(water(&text).unwrap_err().code(), "UNSUPPORTED");
    }
    for counts in [
        "3 2 1 0 0",
        "3 2 0 1 0",
        "3 2 0 0 1",
        "3 2 0 0 0 REGNO=1234567",
    ] {
        assert!(water(&WATER.replace("3 2 0 0 0", counts)).is_err());
    }
    assert!(water(&WATER.replace("90 O 0 0 0 0", "90 O 0 0 0 1")).is_err());
}

#[test]
fn only_known_default_annotations_are_accepted() {
    let defaults = single(
        "CHG=0 RAD=0 CFG=0 VAL=0 HCOUNT=0 STBOX=0 INVRET=0 EXACHG=0 SUBST=0 UNSAT=0 RBCNT=0",
    );
    assert_eq!(
        water(&defaults).unwrap().topology,
        water(&single("")).unwrap().topology
    );
    let bonds = WATER.replace("82 1 90 31", "82 1 90 31 CFG=0 TOPO=0 RXCTR=0 STBOX=0");
    assert_eq!(
        water(&bonds).unwrap().topology,
        water(WATER).unwrap().topology
    );
}

#[test]
fn truncated_malformed_and_nonfinite_inputs_never_yield_partial_geometry() {
    let end = WATER.find("M  END").unwrap() + "M  END".len();
    for i in 0..end {
        assert!(water(&WATER[..i]).is_err(), "prefix length {i}");
    }
    for (from, to) in [
        ("M  V30 90", "M V30 90"),
        ("V3000", "V2000"),
        ("90 O", "90 Ω"),
        ("0.7586", "NaN"),
        ("0.7586", "inf"),
        ("0.7586", "1e309"),
        ("0.7586", "1.7e308"),
        ("M  V30 END ATOM", "$$$$"),
        ("M  END", "M  V30 BEGIN COLLECTION"),
    ] {
        assert!(water(&WATER.replace(from, to)).is_err(), "{from} -> {to}");
    }
    assert!(water(&WATER.replace("MASS=2", "MASS=2 CHG=")).is_err());
    assert!(water(&WATER.replace("MASS=2", "MASS=2 CHG=0 =0")).is_err());
}

#[test]
fn bounds_physical_and_assembled_records_and_complete_input() {
    for text in [
        "x".repeat(MAX_INPUT_BYTES + 1),
        "\n".repeat(40_001),
        format!("{}\n{WATER}", "x".repeat(4097)),
    ] {
        assert!(water(&text).is_err());
    }
    let fragment = " ".repeat(2100);
    let continued = WATER.replace(
        "M  V30 COUNTS",
        &format!("M  V30 {fragment}-\nM  V30 {fragment}COUNTS"),
    );
    let error = water(&continued).unwrap_err();
    assert!(error.to_string().contains("assembled continuation record"));
    let exact = WATER.replace(
        "M  V30 COUNTS",
        &format!(
            "M  V30 {}-\nM  V30 {}COUNTS",
            " ".repeat(2048),
            " ".repeat(4096 - 2048 - "COUNTS 3 2 0 0 0".len())
        ),
    );
    assert!(water(&exact).is_ok());
    assert!(water(&exact.replace("COUNTS", " COUNTS")).is_err());
    let mut atoms = String::new();
    for i in 1..=256 {
        writeln!(atoms, "M  V30 {i} H {i} 0 0 0").unwrap();
    }
    let graph = single("")
        .replace("COUNTS 1 0", "COUNTS 256 0")
        .replace("M  V30 912 O 0 0 0 0 \n", &atoms);
    assert_eq!(water(&graph).unwrap().molecule.len(), 256);
}

#[test]
fn only_first_connection_table_is_used_and_sd_text_is_not_chemical_input() {
    let appended =
        format!("{WATER}> <comment>\nUnicode Ω is data\n\n$$$$\nmalformed second record\n");
    assert_eq!(
        water(&appended).unwrap().molecule,
        water(WATER).unwrap().molecule
    );
    assert_eq!(
        water(&appended).unwrap().topology,
        water(WATER).unwrap().topology
    );
    assert!(water(&WATER.replace("M  V30 END CTAB", "M  V30 END CTAB\nM  CHG  1  1  1")).is_err());
}

#[test]
fn public_geometry_and_topology_dispatch_share_the_complete_reader() {
    let expected = water(WATER).unwrap();
    for text in [
        WATER.to_owned(),
        WATER
            .replace("V3000", "v3000")
            .replace("M  V30", "m  v30")
            .replace("M  END", "m  end"),
    ] {
        assert_eq!(Format::classify(&text).unwrap(), Format::Sdf);
        for name in ["sdf", "mol", "SD"] {
            let format = Format::from_name(name).unwrap();
            assert_eq!(io::parse(&text, format, 0, 1).unwrap(), expected.molecule);
            let imported = io::topology::parse(&text, format, 0, 1, &[], &[0, 2, 0]).unwrap();
            assert_eq!(imported.molecule, expected.molecule);
            assert_eq!(imported.topology, expected.topology);
        }
    }
    let ion = single("CHG=-1 MASS=18");
    let imported = io::topology::parse(&ion, Format::Sdf, -1, 2, &[-1], &[18]).unwrap();
    assert_eq!(io::sdf::parse(&ion, -1, 2).unwrap(), imported.molecule);
    assert!(io::sdf::parse(&ion, 0, 1).is_err());
    assert!(io::topology::parse(WATER, Format::Sdf, 0, 1, &[], &[0, 0, 0]).is_err());
}

#[test]
fn public_geometry_does_not_bypass_graph_chemistry_or_input_limits() {
    for text in [
        WATER.replace("82 1 90 31", "82 1 90 900"),
        WATER.replace("82 1 90 31", "82 1 90 90"),
        WATER.replace("MASS=2", "MASS=0"),
        WATER.replace("90 O 0 0 0 0", "90 O 0 0 0 0 CFG=1"),
        WATER.replace("M  V30 END CTAB", "M  V30 BEGIN COLLECTION"),
        WATER.replace("water", "wáter"),
        WATER.replace("0.7586", "NaN"),
        format!("{WATER}{}", "x".repeat(MAX_INPUT_BYTES)),
        format!("{WATER}{}", "\n".repeat(40_001)),
        WATER.replace(
            "M  V30 COUNTS",
            &format!("M  V30 {}COUNTS", " ".repeat(4096)),
        ),
        WATER.replace(
            "M  V30 COUNTS",
            &format!(
                "M  V30 {}-\nM  V30 {}COUNTS",
                " ".repeat(2100),
                " ".repeat(2100)
            ),
        ),
    ] {
        assert!(io::sdf::parse(&text, 0, 1).is_err());
        assert!(io::topology::parse(&text, Format::Sdf, 0, 1, &[], &[]).is_err());
    }
}
