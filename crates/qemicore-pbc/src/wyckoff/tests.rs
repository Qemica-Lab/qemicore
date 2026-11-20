use super::*;

#[test]
fn hashes_and_licensing_provenance_are_pinned() {
    let ctx = Ctx::new();
    for (text, hash) in [
        (DATA, DATA_BLAKE3),
        (LICENSE, LICENSE_BLAKE3),
        (MANIFEST, MANIFEST_BLAKE3),
    ] {
        verify_hash(&ctx, text, hash).unwrap();
        assert!(verify_hash(&ctx, &format!("{text} "), hash).is_err());
    }
    let m: serde_json::Value = serde_json::from_str(MANIFEST).unwrap();
    assert_eq!(m["dataset_blake3"], DATA_BLAKE3);
    assert_eq!(m["source"]["commit"], SOURCE_COMMIT);
    assert_eq!(m["license"]["spdx"], "BSD-3-Clause");
    assert_eq!(m["license"]["blake3"], LICENSE_BLAKE3);
    assert_eq!(m["runtime_dependency"], false);
    assert_eq!(m["audit"]["positions"], POSITION_COUNT);
    assert!(DATA.contains("Copyright (C) 2011 Atsushi Togo"));
    assert!(LICENSE.contains("Copyright (c) 2024, Spglib team"));
}

fn encode(a: [[i32; 3]; 3], n: [i32; 3]) -> u32 {
    let mut r = 0;
    for row in a {
        r = r * 45 + (row[0] + 2) * 9 + (row[1] + 1) * 3 + row[2] + 1;
    }
    u32::try_from(r + 91_125 * ((n[0] * 24 + n[1]) * 24 + n[2])).unwrap()
}

#[test]
fn decoder_accepts_singular_projectors_not_symmetry_rotations() {
    for (a, n, rank) in [
        ([[0; 3]; 3], [3, 6, 9], 0),
        ([[1, 0, 0], [2, 0, 0], [0, 0, 0]], [0; 3], 1),
        ([[1, 0, 0], [0, 1, 0], [0; 3]], [0, 0, 12], 2),
        ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0; 3], 3),
    ] {
        assert_eq!(parse::decode(encode(a, n)).unwrap(), (a, n, rank));
    }
    for (a, n) in [
        ([[-1, 0, 0], [0, -1, 0], [0, 0, -1]], [0; 3]),
        ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 1]),
    ] {
        assert!(parse::decode(encode(a, n)).is_err());
    }
    for code in [0, 1_259_712_000, u32::MAX] {
        assert!(parse::decode(code).is_err());
    }
}

#[test]
fn malformed_tables_and_inconsistent_multiplicities_are_refused() {
    let ctx = Ctx::new();
    let hall = hall::run(&ctx).unwrap();
    for text in [
        DATA.replacen("reference/1", "reference/2", 1),
        DATA.replacen("hall_index\t", "wrong\t", 1),
        DATA.replacen("1\ta\t1\t", "2\ta\t1\t", 1),
        DATA.replacen("1\ta\t1\t", "1\tA\t1\t", 1),
        DATA.replacen("1\ta\t1\t", "1\ta\t2\t", 1),
        DATA.replacen("2\th\t1\t", "2\th\t2\t", 1),
        DATA.replacen("1\ta\t1\t1\t", "1\ta\t1\t \t", 1),
        DATA.replacen("2\ti\t2\t1\t", "2\ti\t2\t1\tbad\t", 1),
        DATA.lines().take(10).collect::<Vec<_>>().join("\n"),
        format!("{DATA}530\ta\t1\t1\t0\n"),
        "x".repeat(150_001),
    ] {
        assert!(parse::positions(&ctx, &hall, &text).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}
