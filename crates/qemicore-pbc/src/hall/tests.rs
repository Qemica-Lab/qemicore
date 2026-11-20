use super::*;

#[test]
fn embedded_hashes_and_provenance_are_pinned_and_corruption_is_refused() {
    let ctx = Ctx::new();
    for (text, hash) in [
        (DATA, DATA_BLAKE3),
        (LICENSE, LICENSE_BLAKE3),
        (MANIFEST, MANIFEST_BLAKE3),
    ] {
        verify_hash(&ctx, text, hash).unwrap();
        let changed = format!("{text} ");
        assert!(verify_hash(&ctx, &changed, hash).is_err());
    }
    let manifest: serde_json::Value = serde_json::from_str(MANIFEST).unwrap();
    assert_eq!(manifest["dataset_blake3"], DATA_BLAKE3);
    assert_eq!(manifest["source"]["commit"], SOURCE_COMMIT);
    assert_eq!(manifest["license"]["blake3"], LICENSE_BLAKE3);
    assert_eq!(manifest["license"]["spdx"], "BSD-3-Clause");
    assert_eq!(manifest["runtime_dependency"], false);
    assert_eq!(manifest["contains_wyckoff_positions"], false);
    assert!(LICENSE.contains("Copyright (c) 2024, Spglib team"));
    assert!(DATA.contains("Copyright (C) 2010 Atsushi Togo"));
}

#[test]
fn packed_integer_decoding_checks_boundaries_and_known_actions() {
    assert_eq!(
        parse::decode(16_484).unwrap().fractional(),
        Operation::IDENTITY
    );
    let inversion = parse::decode(3_198).unwrap();
    assert_eq!(inversion.rotation, [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]);
    assert_eq!(inversion.translation_twelfths, [0; 3]);
    let screw = parse::decode(1_420_536).unwrap();
    assert_eq!(screw.rotation, [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]);
    assert_eq!(screw.translation_twelfths, [0, 6, 0]);
    for code in [0, 19_683, 34_012_223, 34_012_224, u32::MAX] {
        assert!(parse::decode(code).is_err(), "{code}");
    }
}

#[test]
fn malformed_tables_and_inconsistent_groups_are_rejected() {
    let ctx = Ctx::new();
    for text in [
        DATA.replacen(
            "# qemicore.hall-reference/1",
            "# qemicore.hall-reference/2",
            1,
        ),
        DATA.replacen("hall_index\t", "wrong\t", 1),
        DATA.replacen("1\t1\tP 1\t", "2\t1\tP 1\t", 1),
        DATA.replacen("1\t1\tP 1\t", "1\t0\tP 1\t", 1),
        DATA.replacen("\t16484\n", "\t16484,16484\n", 1),
        DATA.replacen("\t16484\n", "\t3198\n", 1),
        DATA.replacen("\t16484\n", "\t0\n", 1),
        DATA.replacen("\t16484\n", "\t34012224\n", 1),
        DATA.replacen("\tPRIMITIVE\t", "\tFACE\t", 1),
        DATA.replacen("1\t1\tP 1\t", "1\t1\tB 1\t", 1),
        DATA.lines().take(10).collect::<Vec<_>>().join("\n"),
        "x".repeat(100_001),
    ] {
        assert!(parse::entries(&ctx, &text).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
}
