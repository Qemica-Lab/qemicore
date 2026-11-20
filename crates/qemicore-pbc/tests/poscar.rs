//! Native POSCAR conventions, refusal boundaries and resource contracts.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_pbc::{Crystal, poscar};

const CELL: &str = "2 0 0\n1 3 0\n-1 0.5 4";

fn document(
    scale: &str,
    cell: &str,
    species: &str,
    counts: &str,
    mode: &str,
    sites: &str,
) -> String {
    format!("synthetic cell\n{scale}\n{cell}\n{species}\n{counts}\n{mode}\n{sites}\n")
}

fn single(scale: &str, mode: &str, position: &str) -> String {
    document(scale, CELL, "Si", "1", mode, position)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-11, "{a} != {b}");
}

fn fractional(c: &Crystal, expected: [f64; 3]) {
    for (a, b) in c.sites()[0].fractional.into_iter().zip(expected) {
        close(a, b);
    }
}

#[test]
fn direct_import_preserves_declared_elements_site_order_and_unwrapped_positions() {
    let text = document(
        "2",
        CELL,
        "Si O Si",
        "1 1 1",
        "Direct",
        "-0.25 1.5 2.75\n0 0.25 0.5\n1.25 0 -0.5",
    );
    let ctx = Ctx::new();
    for mask in 0..8 {
        let flags = std::array::from_fn(|i| mask & (1 << i) != 0);
        let c = poscar::parse(&ctx, &text, flags).unwrap();
        assert_eq!(c.periodic(), flags);
        assert_eq!(
            c.sites().iter().map(|s| s.z).collect::<Vec<_>>(),
            [14, 8, 14]
        );
        fractional(&c, [-0.25, 1.5, 2.75]);
        close(c.sites()[2].fractional[2], -0.5);
        close(c.lattice().vectors_bohr()[2][1], BOHR_PER_ANGSTROM);
        close(
            c.lattice().volume_bohr3(),
            192.0 * BOHR_PER_ANGSTROM.powi(3),
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn scalar_cartesian_scaling_matches_direct_coordinates_in_a_skew_cell() {
    let ctx = Ctx::new();
    for mode in ["Cartesian", "C", "c", "Kartesian", "K", "k"] {
        let c = poscar::parse(&ctx, &single("2", mode, "0.25 1.875 3"), [true; 3]).unwrap();
        fractional(&c, [0.25, 0.5, 0.75]);
        let atom = &c.cartesian_atoms(&ctx).unwrap()[0];
        close(atom.position.x, 0.5 * BOHR_PER_ANGSTROM);
        close(atom.position.y, 3.75 * BOHR_PER_ANGSTROM);
        close(atom.position.z, 6.0 * BOHR_PER_ANGSTROM);
    }
    for mode in ["Direct", "DIRECT", "D", "d"] {
        let c = poscar::parse(&ctx, &single("2", mode, "0.25 0.5 0.75"), [true; 3]).unwrap();
        fractional(&c, [0.25, 0.5, 0.75]);
    }
}

#[test]
fn three_scales_apply_to_cartesian_components_not_lattice_vector_rows() {
    let ctx = Ctx::new();
    let c = poscar::parse(
        &ctx,
        &single("2 3 4", "Cartesian", "0.25 1.875 3"),
        [true; 3],
    )
    .unwrap();
    fractional(&c, [0.25, 0.5, 0.75]);
    let expected = [[4.0, 0.0, 0.0], [2.0, 9.0, 0.0], [-2.0, 1.5, 16.0]];
    for (actual, expected) in c
        .lattice()
        .vectors_bohr()
        .into_iter()
        .flatten()
        .zip(expected.into_iter().flatten())
    {
        close(actual, expected * BOHR_PER_ANGSTROM);
    }
    let atom = &c.cartesian_atoms(&ctx).unwrap()[0];
    close(atom.position.y, 5.625 * BOHR_PER_ANGSTROM);
    close(atom.position.z, 12.0 * BOHR_PER_ANGSTROM);
    let direct = poscar::parse(&ctx, &single("2 3 4", "D", "0.25 0.5 0.75"), [true; 3]).unwrap();
    fractional(&direct, [0.25, 0.5, 0.75]);
}

#[test]
fn negative_scale_sets_volume_and_preserves_handedness() {
    let ctx = Ctx::new();
    for (cell, right) in [(CELL, true), ("1 3 0\n2 0 0\n-1 0.5 4", false)] {
        for mode in ["Direct", "Cartesian"] {
            let text = document("-192", cell, "Si", "1", mode, "0.25 1.875 3");
            let c = poscar::parse(&ctx, &text, [true; 3]).unwrap();
            close(
                c.lattice().volume_bohr3(),
                192.0 * BOHR_PER_ANGSTROM.powi(3),
            );
            assert_eq!(c.lattice().is_right_handed(), right);
            if mode == "Cartesian" {
                let atom = &c.cartesian_atoms(&ctx).unwrap()[0];
                close(atom.position.x, 0.5 * BOHR_PER_ANGSTROM);
                close(atom.position.z, 6.0 * BOHR_PER_ANGSTROM);
            }
        }
    }
}

#[test]
fn target_volume_normalizes_raw_cells_without_raw_determinant_overflow() {
    for magnitude in [1e-200, 1e200] {
        let cell = format!("{magnitude} 0 0\n0 {magnitude} 0\n0 0 {magnitude}");
        let c = poscar::parse(
            &Ctx::new(),
            &document("-8", &cell, "H", "1", "D", "0 0 0"),
            [true; 3],
        )
        .unwrap();
        for axis in 0..3 {
            close(
                c.lattice().vectors_bohr()[axis][axis],
                2.0 * BOHR_PER_ANGSTROM,
            );
        }
    }
}

#[test]
fn fortran_exponents_crlf_empty_comment_and_zero_species_groups_are_supported() {
    let text = document("2D0", CELL, "O Si", "0 1", "D", "2.5d-1 5E-1 7.5D-1");
    let text = text.replacen("synthetic cell", "", 1).replace('\n', "\r\n") + "\r\n \r\n";
    let c = poscar::parse(&Ctx::new(), &text, [true; 3]).unwrap();
    assert_eq!(c.sites().len(), 1);
    assert_eq!(c.sites()[0].z, 14);
    fractional(&c, [0.25, 0.5, 0.75]);
}

#[test]
fn import_roundtrips_through_native_json_and_ignores_only_the_free_comment() {
    let ctx = Ctx::new();
    let text = single("1", "D", "0.12345678901234568 -0.0 -1.2345678901234567");
    let c = poscar::parse(&ctx, &text, [true; 3]).unwrap();
    let restored = Crystal::from_json(&ctx, &c.to_json(&ctx).unwrap()).unwrap();
    assert_eq!(
        c.content_hash(&ctx).unwrap(),
        restored.content_hash(&ctx).unwrap()
    );
    assert_eq!(
        c.sites()[0].fractional.map(f64::to_bits),
        restored.sites()[0].fractional.map(f64::to_bits)
    );
    let renamed = poscar::parse(
        &ctx,
        &text.replacen("synthetic cell", "a different comment", 1),
        [true; 3],
    )
    .unwrap();
    assert_eq!(
        c.content_hash(&ctx).unwrap(),
        renamed.content_hash(&ctx).unwrap()
    );
    let flags = poscar::parse(&ctx, &text, [true, true, false]).unwrap();
    assert_ne!(
        c.content_hash(&ctx).unwrap(),
        flags.content_hash(&ctx).unwrap()
    );
}

#[test]
fn missing_species_and_unpreservable_constraints_are_refused() {
    let ctx = Ctx::new();
    let legacy = format!("legacy\n1\n{CELL}\n1\nDirect\n0 0 0\n");
    let err = poscar::parse(&ctx, &legacy, [true; 3]).unwrap_err();
    assert_eq!(err.code(), "UNSUPPORTED");
    assert!(err.to_string().contains("line 6"));
    for mode in ["Selective dynamics\nDirect", "s\nCartesian"] {
        let err = poscar::parse(&ctx, &single("1", mode, "0 0 0 T T T"), [true; 3]).unwrap_err();
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("line 8"));
    }
    // Francium: the element table reached radon on 2026-10-25, so every
    // element before it is a species; the first one past it is not.
    for species in ["Si_pv", "Si1", "Fr", "Xx", ""] {
        assert!(
            poscar::parse(
                &ctx,
                &document("1", CELL, species, "1", "D", "0 0 0"),
                [true; 3]
            )
            .is_err()
        );
    }
}

#[test]
fn malformed_counts_modes_coordinates_and_extra_records_report_source_lines() {
    let ctx = Ctx::new();
    for (text, line) in [
        (document("1", CELL, "Si O", "1", "D", "0 0 0"), 7),
        (document("1", CELL, "Si", "0", "D", "0 0 0"), 7),
        (document("1", CELL, "Si", "-1", "D", "0 0 0"), 7),
        (document("1", CELL, "Si", "1.5", "D", "0 0 0"), 7),
        (single("1", "unknown", "0 0 0"), 8),
        (single("1", "", "0 0 0"), 8),
        (single("1", "D", "0 0"), 9),
        (single("1", "D", "NaN 0 0"), 9),
        (single("1", "C", "0 inf 0"), 9),
        (single("1", "D", "0 0 0 F F F"), 9),
        (single("1", "D", "0 0 0 Si"), 9),
        (single("1", "D", "0 0 0\n1 1 1"), 10),
        (single("1", "D", "0 0 0\n\n0 0 0"), 11),
        (
            single("1", "D", "0 0 0\nLattice velocities and vectors"),
            10,
        ),
    ] {
        let err = poscar::parse(&ctx, &text, [true; 3]).unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT", "{text}");
        assert!(err.to_string().contains(&format!("line {line}")), "{err}");
    }
}

#[test]
fn invalid_scales_lattices_and_overflowing_positions_are_refused() {
    let ctx = Ctx::new();
    for scale in [
        "0", "-0", "1 2", "1 2 3 4", "1 -2 3", "0 1 1", "NaN", "inf", "1e308", "1e-308",
    ] {
        assert!(
            poscar::parse(&ctx, &single(scale, "D", "0 0 0"), [true; 3]).is_err(),
            "{scale}"
        );
    }
    for cell in [
        "0 0 0\n0 0 0\n0 0 0",
        "1 0 0\n2 0 0\n0 0 1",
        "NaN 0 0\n0 1 0\n0 0 1",
        "1 0\n0 1 0\n0 0 1",
    ] {
        for scale in ["1", "-8"] {
            assert!(
                poscar::parse(
                    &ctx,
                    &document(scale, cell, "H", "1", "D", "0 0 0"),
                    [true; 3]
                )
                .is_err()
            );
        }
    }
    for mode in ["D", "C"] {
        let err =
            poscar::parse(&ctx, &single("2", mode, "1e308 1e308 1e308"), [true; 3]).unwrap_err();
        assert!(err.to_string().contains("line 9"));
    }
}

#[test]
fn every_truncated_record_is_refused_without_a_partial_structure() {
    let text = single("1", "D", "0 0 0");
    let lines = text.lines().collect::<Vec<_>>();
    for end in 0..lines.len() {
        assert!(
            poscar::parse(&Ctx::new(), &lines[..end].join("\n"), [true; 3]).is_err(),
            "{end}"
        );
    }
}

#[test]
fn admission_precedes_allocation_and_errors_release_memory() {
    let tiny = Ctx::new().with_memory_limit(1_048_576);
    let large = "x".repeat(20_000) + "\ninvalid\n";
    assert_eq!(
        poscar::parse(&tiny, &large, [true; 3]).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new();
    assert_eq!(
        poscar::parse(&ctx, &large, [true; 3]).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
    let declared = document("1", CELL, "Si", "10000", "D", "0 0 0");
    assert_eq!(
        poscar::parse(&tiny, &declared, [true; 3])
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let overflow = document(
        "1",
        CELL,
        "Si O",
        &format!("{} 1", usize::MAX),
        "D",
        "0 0 0",
    );
    let error = poscar::parse(&ctx, &overflow, [true; 3]).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("line 7"));
    ctx.cancel_token().cancel();
    assert_eq!(
        poscar::parse(&ctx, "", [true; 3]).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn parsed_results_are_bitwise_repeatable_across_thread_pools() {
    let text = single("-192", "Cartesian", "0.123456789 0.75 -0.25");
    let mut baseline = None;
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| {
            let ctx = Ctx::new();
            let c = poscar::parse(&ctx, &text, [true; 3]).unwrap();
            (c.to_json(&ctx).unwrap(), c.content_hash(&ctx).unwrap())
        });
        if let Some(expected) = &baseline {
            assert_eq!(expected, &result);
        }
        baseline = Some(result);
    }
}
