use super::*;

#[test]
fn every_selected_identity_round_trips_with_source_metadata() {
    let expected: [&[u16]; 18] = [
        &[1, 2, 3],
        &[3, 4],
        &[6, 7],
        &[9],
        &[10, 11],
        &[12, 13, 14],
        &[14, 15],
        &[16, 17, 18],
        &[19],
        &[20, 21, 22],
        &[23],
        &[24, 25, 26],
        &[27],
        &[28, 29, 30],
        &[31],
        &[32, 33, 34, 36],
        &[35, 37],
        &[36, 38, 40],
    ];
    let actual = entries().unwrap();
    let mut index = 0;
    let mut table_a = 0;
    for (z, numbers) in (1_u32..).zip(expected) {
        for &a in numbers {
            let entry = actual[index];
            index += 1;
            assert_eq!((entry.atomic_number, entry.mass_number), (z, a));
            assert_eq!(entry.symbol, crate::element::symbol(z).unwrap());
            assert_eq!(
                lookup(z, a).unwrap().mass_u.to_bits(),
                entry.mass_u.to_bits()
            );
            let label = format!("{}-{a}", entry.symbol);
            assert_eq!(
                named(&label).unwrap().mass_u.to_bits(),
                entry.mass_u.to_bits()
            );
            assert!(entry.mass_u.is_finite() && entry.mass_u > 0.0);
            assert!(entry.uncertainty_u >= 0.0 && entry.uncertainty_u.is_finite());
            assert_eq!(entry.uncertainty_u == 0.0, (z, a) == (6, 12));
            match entry.source_table {
                SourceTable::A => {
                    table_a += 1;
                    assert_eq!(entry.source_page, 2);
                }
                SourceTable::I => assert!((6..=12).contains(&entry.source_page)),
            }
        }
    }
    assert_eq!(index, ENTRY_COUNT);
    assert_eq!(table_a, 15);
}

#[test]
fn known_values_keep_printed_precision_and_neutral_atom_convention() {
    // Independently spelled reference values at both table/element boundaries.
    for (name, mass, uncertainty, table, page) in [
        ("H-1", 1.007_825_031_898_f64, 1.4e-11_f64, SourceTable::A, 2),
        ("H-2", 2.014_101_777_844, 1.5e-11, SourceTable::A, 2),
        ("H-3", 3.016_049_281_320, 8.1e-11, SourceTable::A, 2),
        ("He-3", 3.016_029_321_967, 6.0e-11, SourceTable::A, 2),
        ("C-12", 12.0, 0.0, SourceTable::I, 6),
        ("C-13", 13.003_354_835_336, 2.52e-10, SourceTable::A, 2),
        ("C-14", 14.003_241_989, 4.0e-9, SourceTable::I, 7),
        ("Cl-37", 36.965_902_57, 6.0e-8, SourceTable::I, 11),
        ("Ar-40", 39.962_383_122_0, 2.3e-9, SourceTable::I, 12),
    ] {
        let entry = named(name).unwrap();
        assert_eq!(entry.mass_u.to_bits(), mass.to_bits(), "{name}");
        assert_eq!(
            entry.uncertainty_u.to_bits(),
            uncertainty.to_bits(),
            "{name}"
        );
        assert_eq!((entry.source_table, entry.source_page), (table, page));
    }
    // Same mass number does not erase the element or binding-mass difference.
    assert_ne!(
        named("H-3").unwrap().mass_u.to_bits(),
        named("He-3").unwrap().mass_u.to_bits()
    );
}

#[test]
fn ambiguous_malformed_and_unlisted_requests_never_fall_back() {
    for name in [
        "",
        "C",
        "13",
        "13C",
        "13-C",
        "C13",
        "c-13",
        "CL-37",
        " C-13",
        "C-13 ",
        "C-013",
        "C-+13",
        "C--13",
        "C-13.0",
        "C-1e1",
        "C-１３",
        "C-13+",
        "D",
        "T",
        "X-1",
        "K-39",
        "H-0",
        "H-4",
        "C-11",
        "Ar-39",
        "H-65536",
        "H-999999999999999999999999999999999999",
    ] {
        assert_eq!(named(name).unwrap_err().code(), "INVALID_INPUT", "{name}");
    }
    for (z, a) in [
        (0, 1),
        (19, 39),
        (u32::MAX, 1),
        (1, 0),
        (6, 11),
        (18, u16::MAX),
    ] {
        assert_eq!(lookup(z, a).unwrap_err().code(), "INVALID_INPUT");
    }
}

/// Element identity reaches radon; isotope data do not. A K-Rn nuclide is
/// refused by name — by label and by number — and never reported as merely
/// unlisted, which would suggest a lookup that could have succeeded.
#[test]
fn isotopes_past_argon_are_refused_by_name() {
    for (label, z, a) in [
        ("K-39", 19, 39),
        ("Fe-56", 26, 56),
        ("Br-79", 35, 79),
        ("Kr-84", 36, 84),
        ("Rb-85", 37, 85),
        ("I-127", 53, 127),
        ("Rn-222", 86, 222),
    ] {
        for error in [named(label).unwrap_err(), lookup(z, a).unwrap_err()] {
            assert_eq!(error.code(), "INVALID_INPUT", "{label}");
            let text = format!("{error}");
            assert!(
                text.contains("isotope data beyond Ar not vendored"),
                "{text}"
            );
            assert!(text.contains(label.split('-').next().unwrap()), "{text}");
        }
    }
    // Past radon the element itself is unknown: a malformed label, as before.
    assert!(!format!("{}", named("Fr-223").unwrap_err()).contains("beyond Ar"));
    assert!(lookup(18, 40).is_ok());
}

#[test]
fn corrupted_data_is_refused_before_any_partial_table_is_returned() {
    let mut variants = vec![
        DATA.replacen("atomic_number", "z", 1),
        DATA.replacen("1,H,1,", "1,He,1,", 1),
        DATA.replacen("1,H,1,", "0,H,1,", 1),
        DATA.replacen("1,H,1,", "1,H,4,", 1),
        DATA.replacen("1,H,2,", "1,H,1,", 1),
        DATA.replacen("1.007825031898", "1.007825031899", 1),
        DATA.replacen("0.000000000014", "0.000000000015", 1),
        DATA.replacen("1007825.031898", "1007825.031898#", 1),
        DATA.replacen("1007825.031898", "1.007825031898e6", 1),
        DATA.replacen("1.007825031898", "-1.007825031898", 1),
        DATA.replacen("1.007825031898", "NaN", 1),
        DATA.replacen(
            "1007825.031898",
            "340282366920938463463374607431768211455.0",
            1,
        ),
        DATA.replacen("0.000014", "0.0000000000000000001", 1),
        DATA.replacen(",A,030003-2,", ",A,030003-6,", 1),
        DATA.replacen(",A,030003-2,", ",X,030003-2,", 1),
        DATA.replacen("12.0000000,0.0000000", "12.0000000,0.0000001", 1)
            .replacen("12000000.0,0.0", "12000000.0,0.1", 1),
        DATA.replacen("1.007825031898", "0.007825031898", 1)
            .replacen("1007825.031898", "7825.031898", 1),
        DATA.lines().take(40).collect::<Vec<_>>().join("\n"),
        format!("{DATA}\n"),
        format!("{DATA}{}\n", DATA.lines().nth(1).unwrap()),
    ];
    variants.push(DATA.replacen("1,H,1,", "1,H,1,extra,", 1));
    for data in variants {
        assert_ne!(data, DATA);
        assert_eq!(parse::entries(&data).unwrap_err().code(), "INTERNAL");
    }
}

#[test]
fn exact_unit_check_catches_changes_below_float_resolution() {
    // Both strings round to exactly the same f64, but only the original has
    // the exact decimal micro-u conversion recorded in the paired source cell.
    let original = "1.007825031898";
    let altered = "1.007825031898000001";
    assert_eq!(
        original.parse::<f64>().unwrap().to_bits(),
        altered.parse::<f64>().unwrap().to_bits()
    );
    let data = DATA.replacen(original, altered, 1);
    assert_eq!(parse::entries(&data).unwrap_err().code(), "INTERNAL");
}

#[test]
fn legacy_default_mass_bits_are_unchanged_after_lookup() {
    let legacy: [f64; 18] = [
        1.007_825_032,
        4.002_603_254,
        7.016_003_44,
        9.012_183_1,
        11.009_305_4,
        12.0,
        14.003_074_004,
        15.994_914_62,
        18.998_403_16,
        19.992_440_18,
        22.989_769_28,
        23.985_041_7,
        26.981_538_53,
        27.976_926_53,
        30.973_762_0,
        31.972_071_17,
        34.968_852_68,
        39.962_383_12,
    ];
    entries().unwrap();
    for (z, mass) in (1_u32..).zip(legacy) {
        assert_eq!(crate::element::mass(z).unwrap().to_bits(), mass.to_bits());
    }
    assert_ne!(named("H-1").unwrap().mass_u.to_bits(), legacy[0].to_bits());
}

#[test]
fn one_two_and_eight_threads_return_identical_bits() {
    let bits = || {
        entries().unwrap().map(|e| {
            (
                e.atomic_number,
                e.mass_number,
                e.mass_u.to_bits(),
                e.uncertainty_u.to_bits(),
            )
        })
    };
    let expected = bits();
    for threads in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads).map(|_| scope.spawn(bits)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}

#[test]
fn embedded_source_and_rights_notices_have_not_drifted() {
    // Non-cryptographic FNV-1a regression fingerprints pin ALL embedded bytes,
    // not a source-authentication claim. The manifest separately records the
    // SHA-256 CSV/license digests checked during source preparation.
    for (text, expected) in [
        (DATA, 802_233_901_321_435_389_u64),
        (LICENSE, 6_850_803_805_246_676_643),
        // The notice describes ordinary/retained-interaction job adoption;
        // its source, license and mass bytes are unchanged.
        (NOTICE, 3_635_067_600_324_755_988),
        (MANIFEST, 16_785_639_748_374_902_971),
    ] {
        let fingerprint = text.bytes().fold(14_695_981_039_346_656_037_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(1_099_511_628_211)
        });
        assert_eq!(fingerprint, expected);
    }
    assert!(MANIFEST.contains(DATASET));
    assert!(MANIFEST.contains("CC-BY-3.0"));
    assert!(MANIFEST.contains("10.1088/1674-1137/abddaf"));
    assert!(NOTICE.contains("Meng Wang"));
    assert!(NOTICE.contains("Chinese Physics C"));
    assert!(NOTICE.contains("including copies embedded in binaries"));
    assert!(LICENSE.contains("Attribution 3.0 Unported"));
}
