//! Native finite-sum Ewald references and physical/resource invariants.
use qemicore_common::{
    ctx::Ctx,
    hash::content_hash,
    units::{Charge, Energy, Length},
};
use qemicore_mol::Point;
use qemicore_pbc::{
    Crystal, Lattice, Site,
    ewald::{self, Boundary, Calculation, ChargePolicy, Settings},
};

fn cell(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|r| r.map(Length::bohr))).unwrap()
}
fn cube() -> Lattice {
    cell([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]])
}
fn crystal(lattice: Lattice, p: &[[f64; 3]], periodic: [bool; 3]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        lattice,
        periodic,
        p.iter()
            .map(|&fractional| Site { z: 1, fractional })
            .collect(),
    )
    .unwrap()
}
fn settings() -> Settings {
    Settings {
        screening_length: Length::bohr(1.),
        real_cutoff: Length::bohr(9.),
        reciprocal_cutoff: Energy::hartree(200.),
        charge_policy: ChargePolicy::RequireNeutral,
        max_real_trials: 10_000_000,
        max_reciprocal_trials: 10_000_000,
    }
}
fn run(c: &Crystal, q: &[f64], s: Settings) -> Calculation {
    ewald::compute(
        &Ctx::new(),
        c,
        &q.iter()
            .copied()
            .map(Charge::elementary)
            .collect::<Vec<_>>(),
        s,
    )
    .unwrap()
}
fn energy(r: &Calculation) -> f64 {
    r.components().total.as_hartree()
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} (tol {tol})");
}
fn irregular() -> (Lattice, Vec<[f64; 3]>, Vec<f64>) {
    (
        cell([[4., 0., 0.], [1.1, 3.7, 0.], [0.4, 0.7, 4.3]]),
        vec![[0.125, 0.25, 0.375], [0.63, 0.42, 0.31], [0.29, 0.83, 0.71]],
        vec![1., -0.5, -0.5],
    )
}

// Every object key of a compact JSON text, at all depths, in emission order.
// No string of an Ewald document contains a quote or an escape.
fn serialized_keys(json: &str) -> Vec<&str> {
    let mut keys = Vec::new();
    let mut rest = json;
    while let Some(open) = rest.find('"') {
        let tail = &rest[open + 1..];
        let close = tail.find('"').expect("closed string");
        if tail[close + 1..].starts_with(':') {
            keys.push(&tail[..close]);
        }
        rest = &tail[close + 1..];
    }
    keys
}

fn stress(r: &Calculation) -> [[f64; 3]; 3] {
    r.stress()
        .expect("bulk sums report a stress")
        .tensor_hartree_per_bohr3
}

#[test]
fn analytic_stress_matches_all_nine_fixed_fractional_strain_derivatives() {
    // Predeclared finite-strain gate: 2e-9 absolute + 1e-6 relative Eh/Bohr^3,
    // at independent strain steps 1e-5 and 5e-6. This validates the finite sum,
    // not its physical cutoff error. Also exercise intentionally coarse cutoffs.
    let (l, p, neutral) = irregular();
    for q in [neutral, vec![1., -0.5, 0.25]] {
        for (width, rc, gc) in [(0.8, 9., 200.), (1.3, 9., 200.), (1.1, 3.21, 1.37)] {
            let s = Settings {
                screening_length: Length::bohr(width),
                real_cutoff: Length::bohr(rc),
                reciprocal_cutoff: Energy::hartree(gc),
                charge_policy: ChargePolicy::UniformBackground,
                ..settings()
            };
            let a = run(&crystal(l, &p, [true; 3]), &q, s);
            let tensor = stress(&a);
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(tensor[i][j].to_bits(), tensor[j][i].to_bits());
                    for h in [1e-5, 5e-6] {
                        let strained = |h: f64| {
                            let mut v = l.vectors_bohr();
                            for row in &mut v {
                                row[i] += h * row[j];
                            }
                            run(&crystal(cell(v), &p, [true; 3]), &q, s)
                        };
                        let plus = strained(h);
                        let minus = strained(-h);
                        for side in [&plus, &minus] {
                            assert_eq!(
                                side.work().real_terms,
                                a.work().real_terms,
                                "cutoff crossing"
                            );
                            assert_eq!(
                                side.work().reciprocal_vectors,
                                a.work().reciprocal_vectors,
                                "cutoff crossing"
                            );
                        }
                        let fd = (energy(&plus) - energy(&minus)) / (2. * h * l.volume_bohr3());
                        close(tensor[i][j], fd, 2e-9 + 1e-6 * fd.abs());
                    }
                }
            }
        }
    }
}

#[test]
fn stress_includes_self_images_background_and_coulomb_pressure() {
    // Cubic cells have zero site forces but nonzero stress. This detects a
    // site-force-only virial, omitted periodic self images, or background sign.
    let l = cube();
    for (p, q) in [
        (vec![[0.37, 0.21, 0.13]], vec![1.]),
        (vec![[0.; 3], [0.5; 3]], vec![1., -1.]),
    ] {
        for width in [0.6, 1., 1.2] {
            let s = Settings {
                screening_length: Length::bohr(width),
                charge_policy: ChargePolicy::UniformBackground,
                ..settings()
            };
            let a = run(&crystal(l, &p, [true; 3]), &q, s);
            let expected = energy(&a) / (3. * l.volume_bohr3());
            let pressure = a.stress().unwrap().pressure_hartree_per_bohr3;
            close(pressure, expected, 2e-10);
            for (i, row) in stress(&a).iter().enumerate() {
                for (j, x) in row.iter().enumerate() {
                    close(*x, if i == j { -expected } else { 0. }, 2e-10);
                }
            }
        }
    }
}

#[test]
fn stress_rotates_as_a_cartesian_tensor_and_scales_as_charge_squared_over_length_four() {
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, [true; 3]), &q, settings());
    let rotation = [[0.8, -0.6, 0.], [0.6, 0.8, 0.], [0., 0., 1.]];
    let rotated = cell(
        l.vectors_bohr()
            .map(|v| rotation.map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())),
    );
    let b = run(&crystal(rotated, &p, [true; 3]), &q, settings());
    for i in 0..3 {
        for j in 0..3 {
            let mut expected = 0.;
            for k in 0..3 {
                for m in 0..3 {
                    expected += rotation[i][k] * stress(&a)[k][m] * rotation[j][m];
                }
            }
            close(stress(&b)[i][j], expected, 2e-11);
        }
    }
    let big = cell(l.vectors_bohr().map(|v| v.map(|x| 2. * x)));
    let s = Settings {
        screening_length: Length::bohr(2.),
        real_cutoff: Length::bohr(18.),
        reciprocal_cutoff: Energy::hartree(50.),
        ..settings()
    };
    let b = run(&crystal(big, &p, [true; 3]), &q, s);
    let c = run(
        &crystal(l, &p, [true; 3]),
        &q.iter().map(|x| -2. * x).collect::<Vec<_>>(),
        settings(),
    );
    for i in 0..3 {
        for j in 0..3 {
            close(stress(&a)[i][j], 16. * stress(&b)[i][j], 2e-11);
            close(4. * stress(&a)[i][j], stress(&c)[i][j], 2e-11);
        }
    }
    let zero = run(&crystal(l, &p, [true; 3]), &[0.; 3], settings());
    assert!(stress(&zero).iter().flatten().all(|&x| x == 0.));
}

#[test]
fn nacl_and_cscl_madelung_values_fix_pair_factors_and_signs() {
    // PTP 113 (2005) 327, doi:10.1143/PTP.113.327, Madelung values.
    // NaCl: 4 pairs/cell, nearest neighbour 1 Bohr. CsCl: 1 pair, sqrt(3) Bohr.
    let mut p = Vec::new();
    let mut q = Vec::new();
    for x in 0..2 {
        for y in 0..2 {
            for z in 0..2 {
                p.push([x, y, z].map(|n| f64::from(n) / 2.));
                q.push(if (x + y + z) % 2 == 0 { 1. } else { -1. });
            }
        }
    }
    let salt = crystal(cube(), &p, [true; 3]);
    let cesium = crystal(cube(), &[[0.; 3], [0.5; 3]], [true; 3]);
    for width in [0.6, 1., 1.2] {
        let s = Settings {
            screening_length: Length::bohr(width),
            ..settings()
        };
        let a = run(&salt, &q, s);
        let b = run(&cesium, &[1., -1.], s);
        close(energy(&a), -4. * 1.747_564_594_633_182_2, 2e-10);
        close(energy(&b), -1.762_674_773_070_988_4 / 3.0_f64.sqrt(), 2e-10);
        assert!(a.forces().iter().flatten().all(|f| f.abs() < 2e-10));
        assert!(b.forces().iter().flatten().all(|f| f.abs() < 2e-10));
    }
}

#[test]
fn explicit_background_matches_cubic_one_component_plasma() {
    // Phys. Rev. C 85, 015807, Fig. 7 and appendix: -2.837297479/(2 L).
    let c = crystal(cube(), &[[0.37, 0.21, 0.13]], [true; 3]);
    for width in [0.6, 1., 1.2] {
        let s = Settings {
            screening_length: Length::bohr(width),
            charge_policy: ChargePolicy::UniformBackground,
            ..settings()
        };
        let r = run(&c, &[1.], s);
        close(energy(&r), -2.837_297_479 / 4., 3e-10);
        close(
            r.components().background.as_hartree(),
            -std::f64::consts::PI * width * width / 16.,
            1e-15,
        );
        assert!(r.forces()[0].iter().all(|f| f.abs() < 1e-12));
    }
}

#[test]
fn forces_match_cartesian_finite_differences_and_sum_to_zero() {
    let (l, p, q) = irregular();
    let r = run(&crystal(l, &p, [true; 3]), &q, settings());
    let h = 1e-5;
    for atom in 0..p.len() {
        for axis in 0..3 {
            let mut d = [0.; 3];
            d[axis] = h;
            let df = l.fractional(Point::bohr(d[0], d[1], d[2])).unwrap();
            let mut plus = p.clone();
            let mut minus = p.clone();
            for i in 0..3 {
                plus[atom][i] += df[i];
                minus[atom][i] -= df[i];
            }
            let ep = energy(&run(&crystal(l, &plus, [true; 3]), &q, settings()));
            let em = energy(&run(&crystal(l, &minus, [true; 3]), &q, settings()));
            close(r.forces()[atom][axis], -(ep - em) / (2. * h), 2e-8);
        }
    }
    for axis in 0..3 {
        close(r.forces().iter().map(|f| f[axis]).sum(), 0., 2e-12);
    }
}

#[test]
fn screening_and_cutoff_refinement_do_not_change_converged_results() {
    let (l, p, q) = irregular();
    let c = crystal(l, &p, [true; 3]);
    let a = run(&c, &q, settings());
    let b = run(
        &c,
        &q,
        Settings {
            screening_length: Length::bohr(1.2),
            real_cutoff: Length::bohr(11.),
            reciprocal_cutoff: Energy::hartree(250.),
            ..settings()
        },
    );
    close(energy(&a), energy(&b), 2e-11);
    for (a, b) in stress(&a).iter().flatten().zip(stress(&b).iter().flatten()) {
        close(*a, *b, 2e-11);
    }
    for (a, b) in a.forces().iter().flatten().zip(b.forces().iter().flatten()) {
        close(*a, *b, 2e-11);
    }
    let rough = run(
        &c,
        &q,
        Settings {
            real_cutoff: Length::bohr(1.),
            reciprocal_cutoff: Energy::hartree(1.),
            ..settings()
        },
    );
    assert!((energy(&a) - energy(&rough)).abs() > 1e-4);
}

#[test]
fn integer_wrapping_origin_translation_and_site_permutation_preserve_physics() {
    let (l, mut p, mut q) = irregular();
    let a = run(&crystal(l, &p, [true; 3]), &q, settings());
    for f in &mut p {
        for x in f {
            *x += 2.125;
        }
    }
    p.reverse();
    q.reverse();
    let b = run(&crystal(l, &p, [true; 3]), &q, settings());
    close(energy(&a), energy(&b), 2e-11);
    for (a, b) in a
        .forces()
        .iter()
        .rev()
        .flatten()
        .zip(b.forces().iter().flatten())
    {
        close(*a, *b, 2e-11);
    }
}

#[test]
fn equivalent_sheared_and_left_handed_cells_preserve_energy() {
    let p = [[0.; 3], [0.5; 3]];
    let a = run(&crystal(cube(), &p, [true; 3]), &[1., -1.], settings());
    let skew = cell([[2., 0., 0.], [2., 2., 0.], [0., 0., 2.]]);
    let b = run(
        &crystal(skew, &[[0.; 3], [0., 0.5, 0.5]], [true; 3]),
        &[1., -1.],
        settings(),
    );
    close(energy(&a), energy(&b), 2e-11);
    let left = cell([[0., 2., 0.], [2., 0., 0.], [0., 0., 2.]]);
    close(
        energy(&a),
        energy(&run(&crystal(left, &p, [true; 3]), &[1., -1.], settings())),
        2e-11,
    );
}

#[test]
fn length_scaling_changes_energy_and_force_with_correct_dimensions() {
    let (l, p, q) = irregular();
    let a = run(&crystal(l, &p, [true; 3]), &q, settings());
    let big = cell(l.vectors_bohr().map(|v| v.map(|x| 2. * x)));
    let s = Settings {
        screening_length: Length::bohr(2.),
        real_cutoff: Length::bohr(18.),
        reciprocal_cutoff: Energy::hartree(50.),
        ..settings()
    };
    let b = run(&crystal(big, &p, [true; 3]), &q, s);
    close(energy(&a), 2. * energy(&b), 2e-11);
    for (a, b) in a.forces().iter().flatten().zip(b.forces().iter().flatten()) {
        close(*a, 4. * b, 2e-11);
    }
}

#[test]
fn zero_and_rescaled_charges_are_not_inferred_from_atomic_numbers() {
    let (l, p, q) = irregular();
    let c = crystal(l, &p, [true; 3]);
    let a = run(&c, &q, settings());
    let b = run(
        &c,
        &q.iter().map(|x| -2. * x).collect::<Vec<_>>(),
        settings(),
    );
    close(energy(&b), 4. * energy(&a), 2e-11);
    for (a, b) in a.forces().iter().flatten().zip(b.forces().iter().flatten()) {
        close(4. * a, *b, 2e-11);
    }
    let zero = run(&c, &[0.; 3], settings());
    close(energy(&zero), 0., 0.);
    assert!(zero.forces().iter().flatten().all(|f| f.abs() == 0.));
}

#[test]
fn trial_ceilings_refuse_partial_sums_and_exact_limits_reproduce() {
    let ctx = Ctx::new();
    let c = crystal(cube(), &[[0.; 3], [0.5; 3]], [true; 3]);
    let q = [Charge::elementary(1.), Charge::elementary(-1.)];
    let a = ewald::compute(&ctx, &c, &q, settings()).unwrap();
    let s = Settings {
        max_real_trials: a.work().real_trials,
        max_reciprocal_trials: a.work().reciprocal_trials,
        ..settings()
    };
    let b = ewald::compute(&ctx, &c, &q, s).unwrap();
    assert_eq!(a.components(), b.components());
    assert_eq!(a.forces(), b.forces());
    for s in [
        Settings {
            max_real_trials: s.max_real_trials - 1,
            ..s
        },
        Settings {
            max_reciprocal_trials: s.max_reciprocal_trials - 1,
            ..s
        },
    ] {
        assert_eq!(
            ewald::compute(&ctx, &c, &q, s).unwrap_err().code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn isolated_cells_and_implicit_net_charge_are_refused() {
    let ctx = Ctx::new();
    let q = [Charge::elementary(1.)];
    // A cell without a periodic axis is refused before any charge is examined,
    // and the refusal names the three supported boundaries.
    let flags = [false; 3];
    let error =
        ewald::compute(&ctx, &crystal(cube(), &[[0.; 3]], flags), &q, settings()).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    let text = error.to_string();
    assert!(text.contains("3D tin-foil") && text.contains("2D vacuum"));
    assert!(text.contains("1D vacuum (wire)") && text.contains("isolated"));
    assert_eq!(
        ewald::work_plan(&ctx, &crystal(cube(), &[[0.; 3]], flags), &q, settings())
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    assert!(ewald::boundary(flags).is_err());
    assert_eq!(ewald::boundary([true; 3]).unwrap(), Boundary::Bulk);
    assert_eq!(
        ewald::boundary([true, true, false]).unwrap(),
        Boundary::Slab
    );
    // Exactly one periodic axis, whichever it is, selects the wire sum.
    for flags in [
        [true, false, false],
        [false, true, false],
        [false, false, true],
    ] {
        assert_eq!(ewald::boundary(flags).unwrap(), Boundary::Wire);
    }
    // A net charge is never compensated implicitly, under any boundary.
    for flags in [[true; 3], [true, true, false], [true, false, false]] {
        assert_eq!(
            ewald::compute(&ctx, &crystal(cube(), &[[0.; 3]], flags), &q, settings())
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
}

#[test]
fn invalid_charges_controls_and_colliding_periodic_sites_are_refused() {
    let ctx = Ctx::new();
    let c = crystal(cube(), &[[0.; 3], [0.5; 3]], [true; 3]);
    let valid = [Charge::elementary(1.), Charge::elementary(-1.)];
    assert!(ewald::compute(&ctx, &c, &[], settings()).is_err());
    for value in [f64::NAN, f64::INFINITY, 1e7] {
        assert!(
            ewald::compute(&ctx, &c, &[Charge::elementary(value), valid[1]], settings()).is_err()
        );
    }
    for s in [
        Settings {
            screening_length: Length::bohr(0.),
            ..settings()
        },
        Settings {
            real_cutoff: Length::bohr(f64::NAN),
            ..settings()
        },
        Settings {
            reciprocal_cutoff: Energy::hartree(f64::INFINITY),
            ..settings()
        },
        Settings {
            reciprocal_cutoff: Energy::hartree(0.),
            ..settings()
        },
        Settings {
            max_real_trials: 0,
            ..settings()
        },
    ] {
        assert!(ewald::compute(&ctx, &c, &valid, s).is_err());
    }
    let same = crystal(cube(), &[[0.; 3], [1., 0., 0.]], [true; 3]);
    assert!(
        ewald::compute(&ctx, &same, &valid, settings())
            .unwrap_err()
            .to_string()
            .contains("coincident")
    );
    let lost = crystal(
        cube(),
        &[[0.; 3], [4_503_599_627_370_496., 0., 0.]],
        [true; 3],
    );
    assert!(ewald::compute(&ctx, &lost, &valid, settings()).is_err());
}

#[test]
fn admission_and_cancellation_precede_expensive_sums() {
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let c = crystal(cube(), &vec![[0.; 3]; 3000], [true; 3]);
    let q = vec![Charge::elementary(0.); 3000];
    let s = Settings {
        max_real_trials: u64::MAX,
        max_reciprocal_trials: u64::MAX,
        ..settings()
    };
    assert_eq!(
        ewald::compute(&ctx, &c, &q, s).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        ewald::compute(&ctx, &c, &q, s).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn provenance_and_repeatability_are_explicit_and_context_aware() {
    let ctx = Ctx::new();
    let (l, p, q) = irregular();
    let c = crystal(l, &p, [true; 3]);
    let a = run(&c, &q, settings());
    let json = a.to_json(&ctx).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["schema"], "ewald/0.1");
    assert_eq!(v["boundary"], "3d_tin_foil");
    assert_eq!(a.boundary(), Boundary::Bulk);
    assert_eq!(a.boundary().as_str(), "3d_tin_foil");
    assert_eq!(v["stress"]["algorithm"], ewald::STRESS_ALGORITHM);
    assert_eq!(v["settings"]["charge_policy"], "require_neutral");
    assert_eq!(v["crystal_hash"], c.content_hash(&ctx).unwrap().to_string());
    let expected = a.content_hash(&ctx).unwrap();
    // Identity pins, not physics references. A bulk `ewald/0.1` document keeps
    // exactly these fields in this order at every depth, so another boundary
    // cannot add, rename or reorder one unnoticed.
    assert_eq!(
        serialized_keys(&json),
        [
            "schema",
            "boundary",
            "crystal_hash",
            "charges_e",
            "settings",
            "screening_length_bohr",
            "real_cutoff_bohr",
            "reciprocal_cutoff_hartree",
            "charge_policy",
            "max_real_trials",
            "max_reciprocal_trials",
            "components_hartree",
            "real",
            "reciprocal",
            "self_correction",
            "background",
            "total",
            "forces_hartree_per_bohr",
            "stress",
            "algorithm",
            "convention",
            "tensor_hartree_per_bohr3",
            "pressure_hartree_per_bohr3",
            "work",
            "real_trials",
            "reciprocal_trials",
            "real_terms",
            "reciprocal_vectors",
        ]
    );
    // Its identity is the canonical hash of that emitted document under the
    // domain `ewald/0.1`, recomputed here from the JSON text alone.
    assert_eq!(content_hash(&v, "ewald/0.1").unwrap(), expected);
    assert_ne!(content_hash(&v, "ewald/0.2").unwrap(), expected);
    assert_ne!(content_hash(&v, "ewald/0.3").unwrap(), expected);
    // Regression value for everything in the document that does not pass
    // through exp, sin or cos: names, strings, crystal hash, charges, controls
    // and work counts, with the computed energies, forces and stress masked.
    // Those depend on the platform's math library in their last bits, so their
    // hash is not pinned. Recorded from this code after the slab boundary was
    // added; no earlier value existed to compare it with.
    let mut masked = v.clone();
    masked["components_hartree"] = serde_json::Value::Null;
    masked["forces_hartree_per_bohr"] = serde_json::Value::Null;
    masked["stress"]["tensor_hartree_per_bohr3"] = serde_json::Value::Null;
    masked["stress"]["pressure_hartree_per_bohr3"] = serde_json::Value::Null;
    assert_eq!(
        content_hash(&masked, "ewald/0.1").unwrap().to_string(),
        "b4d526dbd340be3e22397de9e1f32fc431b6c04fa63904f07ce0a4f971ec1519"
    );
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| run(&c, &q, settings()).content_hash(&ctx).unwrap()),
            expected
        );
    }
    ctx.cancel_token().cancel();
    assert_eq!(a.to_json(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(a.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
}
