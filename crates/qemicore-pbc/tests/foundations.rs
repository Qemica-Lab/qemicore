//! Native lattice/crystal invariants, identity and resource-contract checks.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOHR_PER_ANGSTROM, Length};
use qemicore_mol::Point;
use qemicore_pbc::{Crystal, Lattice, Site};

fn lattice(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|r| r.map(Length::bohr))).unwrap()
}
fn skew() -> Lattice {
    lattice([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 0.5, 4.0]])
}
fn crystal() -> Crystal {
    Crystal::new(
        &Ctx::new(),
        skew(),
        [true, false, true],
        vec![
            Site {
                z: 14,
                fractional: [-0.25, 1.5, 2.75],
            },
            Site {
                z: 8,
                fractional: [0.0, 0.25, 0.5],
            },
        ],
    )
    .unwrap()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}

#[test]
fn skew_vectors_follow_the_documented_fractional_convention() {
    let cell = skew();
    let point = cell.cartesian([0.25, -0.5, 1.5]).unwrap();
    close(point.x, -1.5);
    close(point.y, -0.75);
    close(point.z, 6.0);
    for (a, b) in cell
        .fractional(point)
        .unwrap()
        .into_iter()
        .zip([0.25, -0.5, 1.5])
    {
        close(a, b);
    }
    close(cell.volume_bohr3(), 24.0);
    assert!(cell.is_right_handed());
}

#[test]
fn reciprocal_vectors_include_two_pi_and_are_dual_for_skew_cells() {
    for cell in [
        skew(),
        lattice([[1.0, 3.0, 0.0], [2.0, 0.0, 0.0], [-1.0, 0.5, 4.0]]),
    ] {
        for (i, a) in cell.vectors_bohr().iter().enumerate() {
            for (j, b) in cell.reciprocal_vectors().iter().enumerate() {
                let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                close(dot, if i == j { std::f64::consts::TAU } else { 0.0 });
            }
        }
    }
}

#[test]
fn handedness_is_preserved_without_permuting_sites_or_basis() {
    let mut vectors = skew().vectors_bohr();
    vectors.swap(0, 1);
    let left = lattice(vectors);
    assert!(!left.is_right_handed());
    close(left.volume_bohr3(), 24.0);
    assert_eq!(left.vectors_bohr(), vectors);
    let point = left.cartesian([0.3, 0.2, 0.1]).unwrap();
    for (a, b) in left
        .fractional(point)
        .unwrap()
        .into_iter()
        .zip([0.3, 0.2, 0.1])
    {
        close(a, b);
    }
}

#[test]
fn typed_angstrom_inputs_convert_once_and_volume_scales_cubically() {
    let cell = Lattice::new(
        [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]].map(|v| v.map(Length::angstrom)),
    )
    .unwrap();
    close(cell.vectors_bohr()[0][0], 2.0 * BOHR_PER_ANGSTROM);
    close(cell.volume_bohr3(), 24.0 * BOHR_PER_ANGSTROM.powi(3));
    close(
        cell.cartesian([0.5, 0.5, 0.5]).unwrap().x,
        BOHR_PER_ANGSTROM,
    );
}

#[test]
fn invalid_singular_and_out_of_domain_lattices_are_refused() {
    for vectors in [
        [[0.0; 3]; 3],
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1e-14]],
        [[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[f64::INFINITY, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1e-7, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[1e7, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ] {
        assert_eq!(
            Lattice::new(vectors.map(|v| v.map(Length::bohr)))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    close(
        lattice([[1e-6, 0.0, 0.0], [0.0, 1e6, 0.0], [0.0, 0.0, 2.0]]).volume_bohr3(),
        2.0,
    );
}

#[test]
fn conversion_refuses_nonfinite_inputs_and_unrepresentable_results() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(skew().cartesian([value, 0.0, 0.0]).is_err());
        assert!(skew().fractional(Point::bohr(value, 0.0, 0.0)).is_err());
    }
    assert!(skew().cartesian([f64::MAX; 3]).is_err());
    let small = lattice([[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]]);
    assert!(small.fractional(Point::bohr(f64::MAX, 0.0, 0.0)).is_err());
}

#[test]
fn every_periodicity_pattern_wraps_only_its_lattice_axes() {
    let fractional = [-1.25, 2.75, -0.0];
    for mask in 0..8 {
        let flags = std::array::from_fn(|i| mask & (1 << i) != 0);
        let wrapped = Lattice::wrap(fractional, flags).unwrap();
        for i in 0..3 {
            let expected = if flags[i] {
                [0.75, 0.75, 0.0][i]
            } else {
                fractional[i]
            };
            assert_eq!(wrapped[i].to_bits(), expected.to_bits());
        }
        assert_eq!(
            Lattice::wrap(wrapped, flags).unwrap().map(f64::to_bits),
            wrapped.map(f64::to_bits)
        );
    }
    let tiny = Lattice::wrap([-f64::MIN_POSITIVE, 1.0, -1.0], [true; 3]).unwrap();
    assert!(tiny.iter().all(|v| (0.0..1.0).contains(v)));
}

#[test]
fn wrapping_refuses_lost_subcell_precision_and_is_not_minimum_image() {
    let huge = 4_503_599_627_370_496.0;
    assert!(Lattice::wrap([huge, 0.0, 0.0], [true; 3]).is_err());
    assert!(Lattice::wrap([f64::NAN, 0.0, 0.0], [false; 3]).is_err());
    assert_eq!(
        Lattice::wrap([huge, 0.0, 0.0], [false; 3]).unwrap()[0].to_bits(),
        huge.to_bits()
    );
    let cell = lattice([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]]);
    let origin = Point::bohr(0.0, 0.0, 0.0);
    let wrapped = Lattice::wrap([0.49, 0.49, 0.0], [true; 3]).unwrap();
    assert!(
        cell.cartesian([-0.51, 0.49, 0.0])
            .unwrap()
            .distance(&origin)
            < cell.cartesian(wrapped).unwrap().distance(&origin)
    );
}

#[test]
fn crystal_wrapping_preserves_sites_and_nonperiodic_positions() {
    let c = crystal();
    let ctx = Ctx::new();
    let wrapped = c.wrapped(&ctx).unwrap();
    assert_eq!(
        wrapped.sites()[0],
        Site {
            z: 14,
            fractional: [0.75, 1.5, 0.75]
        }
    );
    assert_eq!(
        c.sites()[0].fractional.map(f64::to_bits),
        [-0.25_f64, 1.5, 2.75].map(f64::to_bits)
    );
    assert_eq!(wrapped.lattice(), c.lattice());
    assert_eq!(wrapped.periodic(), [true, false, true]);
    for (site, atom) in c.sites().iter().zip(c.cartesian_atoms(&ctx).unwrap()) {
        assert_eq!(atom.z, site.z);
        assert_eq!(
            atom.position,
            c.lattice().cartesian(site.fractional).unwrap()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn crystal_rejects_empty_unsupported_and_invalid_sites() {
    for sites in [
        vec![],
        vec![Site {
            z: 0,
            fractional: [0.0; 3],
        }],
        vec![Site {
            z: 87,
            fractional: [0.0; 3],
        }],
        vec![Site {
            z: 14,
            fractional: [f64::NAN; 3],
        }],
        vec![Site {
            z: 14,
            fractional: [f64::MAX; 3],
        }],
    ] {
        assert!(Crystal::new(&Ctx::new(), skew(), [true; 3], sites).is_err());
    }
}

#[test]
fn native_document_roundtrips_with_explicit_schema_units_and_identity() {
    let ctx = Ctx::new();
    let c = crystal();
    let mut value: serde_json::Value = serde_json::from_str(&c.to_json(&ctx).unwrap()).unwrap();
    assert_eq!(value["schema"], "crystal/0.1");
    assert!(value.get("vectors_bohr").is_some());
    assert!(value.get("dual").is_none());
    value["future_field"] = serde_json::json!({"ignored":true});
    let restored = Crystal::from_json(&ctx, &value.to_string()).unwrap();
    assert_eq!(restored, c);
    assert_eq!(
        restored.content_hash(&ctx).unwrap(),
        c.content_hash(&ctx).unwrap()
    );
    for field in ["schema", "vectors_bohr", "periodic", "sites"] {
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(Crystal::from_json(&ctx, &missing.to_string()).is_err());
    }
    for (field, v) in [
        ("schema", serde_json::json!("crystal/2")),
        ("sites", serde_json::json!([])),
        (
            "vectors_bohr",
            serde_json::json!([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        ),
    ] {
        let mut invalid = value.clone();
        invalid[field] = v;
        assert!(Crystal::from_json(&ctx, &invalid.to_string()).is_err());
    }
}

#[test]
fn identity_tracks_representation_but_normalizes_signed_zero() {
    let ctx = Ctx::new();
    let c = crystal();
    let hash = c.content_hash(&ctx).unwrap();
    let mut sites = c.sites().to_vec();
    sites[1].fractional[0] = -0.0;
    assert_eq!(
        Crystal::new(&ctx, skew(), c.periodic(), sites.clone())
            .unwrap()
            .content_hash(&ctx)
            .unwrap(),
        hash
    );
    sites.reverse();
    assert_ne!(
        Crystal::new(&ctx, skew(), c.periodic(), sites)
            .unwrap()
            .content_hash(&ctx)
            .unwrap(),
        hash
    );
    assert_ne!(
        Crystal::new(&ctx, skew(), [true; 3], c.sites().to_vec())
            .unwrap()
            .content_hash(&ctx)
            .unwrap(),
        hash
    );
    assert_ne!(c.wrapped(&ctx).unwrap().content_hash(&ctx).unwrap(), hash);
    let mut vectors = skew().vectors_bohr();
    vectors[0][0] += 0.1;
    assert_ne!(
        Crystal::new(&ctx, lattice(vectors), c.periodic(), c.sites().to_vec())
            .unwrap()
            .content_hash(&ctx)
            .unwrap(),
        hash
    );
}

#[test]
fn structure_operations_honor_cancellation_and_memory_admission() {
    let c = Crystal::new(
        &Ctx::new(),
        skew(),
        [true; 3],
        vec![
            Site {
                z: 14,
                fractional: [0.0; 3]
            };
            10_000
        ],
    )
    .unwrap();
    let tiny = Ctx::new().with_memory_limit(1_048_576);
    assert_eq!(c.cartesian_atoms(&tiny).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(c.wrapped(&tiny).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(c.to_json(&tiny).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(c.content_hash(&tiny).unwrap_err().code(), "MEM_EXCEEDED");
    let invalid = " ".repeat(20_000) + "{";
    assert_eq!(
        Crystal::from_json(&tiny, &invalid).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let ctx = Ctx::new();
    assert_eq!(
        Crystal::from_json(&ctx, &invalid).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(c.cartesian_atoms(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(c.wrapped(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(c.to_json(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(c.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(
        Crystal::from_json(&ctx, "{}").unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        Crystal::new(&ctx, skew(), [true; 3], vec![])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn structure_results_and_hashes_are_bitwise_repeatable_across_threads() {
    let mut baseline = None;
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| {
            let ctx = Ctx::new();
            let c = crystal().wrapped(&ctx).unwrap();
            (
                c.to_json(&ctx).unwrap(),
                c.content_hash(&ctx).unwrap(),
                c.cartesian_atoms(&ctx).unwrap(),
            )
        });
        if let Some(expected) = &baseline {
            assert_eq!(&result, expected);
        }
        baseline = Some(result);
    }
}
