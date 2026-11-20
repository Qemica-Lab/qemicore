//! Exact count checks for the native explicit-uniform cost variant.
//! No chemistry runtime or reference package is loaded. Integer enumeration
//! provides independent QROM minima, pair counts and register widths.
use qemicore_common::{ctx::Ctx, units::Energy};
use qemicore_resource::encoding::{
    DoubleFactorization, DoubleFactors, Inputs, SingleFactorization, uniform_cost,
    uniform_encoding::{self, AngleBits},
};
use qemicore_tensor::dense::Matrix;

fn bits(n: u64) -> u64 {
    u64::from(u64::BITS - n.saturating_sub(1).leading_zeros())
}

// Minimize the unrounded rational cost, not its rounded integer count.
fn qrom(n: u64, width: u64) -> (u64, u64) {
    let mut best = (1, n);
    for power in 1..=16 {
        let k = 1_u64 << power;
        let numerator = n + width * k * (k - 1);
        if numerator * best.0 < best.1 * k {
            best = (k, numerator);
        }
    }
    (best.0, best.1.div_ceil(best.0))
}

fn inverse(n: u64) -> u64 {
    let mut best = (1, n + 1);
    for power in 1..=16 {
        let k = 1_u64 << power;
        let numerator = n + k * k;
        if numerator * best.0 < best.1 * k {
            best = (k, numerator);
        }
    }
    best.1.div_ceil(best.0)
}

fn two(first: u64, second: u64, width: u64) -> (u64, u64, u64) {
    let mut best = (0, 0, u64::MAX);
    for p in 1..=16 {
        for q in 1..=16 {
            let (a, b) = (1_u64 << p, 1_u64 << q);
            let count = first.div_ceil(a) * second.div_ceil(b) + width * (a * b - 1);
            if count < best.2 {
                best = (a, b, count);
            }
        }
    }
    best
}

fn root_cost(rank: u64, width: u64) -> u64 {
    if (rank + 1).is_power_of_two() {
        0
    } else {
        2 * (3 * bits(rank + 1) - 3 * u64::from((rank + 1).trailing_zeros()) + 2 * width - 9)
    }
}

fn sf_expected(n: u64, rank: u64, chi: u64, angles: AngleBits, steps: u64) -> (u64, u64) {
    // Enumerate the actual pair predicate rather than copying its closed form.
    let pairs = (0..n).flat_map(|q| (0..n).filter(move |&p| p <= q)).count() as u64;
    let (nl, nn) = (bits(rank + 1), bits(n));
    let root = u64::from(angles.root);
    let conditional = u64::from(angles.conditional);
    let bp = 2 * nn + chi + 2;
    let (k1, k2, q2) = two(rank + 1, pairs, bp);
    let cost = root_cost(rank, root)
        + qrom(rank + 1, nl + chi + 2).1
        + inverse(rank + 1)
        + 2 * (chi + nl + 1)
        + 4 * (6 * nn + 2 * conditional - 7)
        + 4 * (nn * nn + nn - 1)
        + q2
        + inverse((rank + 1) * pairs)
        + two(rank, pairs, bp).2
        + inverse(rank * pairs)
        + 4 * (chi + 2 * nn)
        + 4 * nn
        + 8 * n
        - 8
        + 2 * nn
        + chi
        + 3
        + 1
        + nl
        + 2 * nn
        + 2 * chi
        + 2
        + 2;
    let phase = if (rank + 1).is_power_of_two() {
        conditional
    } else {
        root.max(conditional)
    };
    let qubits = (2 * bits(steps)).saturating_sub(1)
        + 2 * n
        + nl
        + 2
        + nl
        + 2 * chi
        + 3
        + 2 * nn
        + 2
        + bits(pairs)
        + chi
        + phase
        + k1 * k2 * bp
        + bits((rank + 1).div_ceil(k1))
        + bits(pairs.div_ceil(k2));
    (cost, qubits)
}

fn df_expected(
    n: u64,
    rank: u64,
    xi: u64,
    chi: u64,
    beta: u64,
    angles: AngleBits,
    steps: u64,
) -> (u64, u64) {
    let (nl, nx, nlx) = (bits(rank + 1), bits(n), bits(xi + n));
    let root = u64::from(angles.root);
    let conditional = u64::from(angles.conditional);
    let bo = nx + nlx + conditional + 1;
    let bp = nx + chi + 2;
    let (k, rotation_qrom) = qrom(xi + n, n * beta);
    let cost = root_cost(rank, root)
        + qrom(rank + 1, nl + chi).1
        + inverse(rank + 1)
        + 2 * (chi + nl)
        + qrom(rank + 1, bo).1
        + inverse(rank + 1)
        + 4 * (7 * nx + 2 * conditional - 6)
        + 4 * (nlx - 1)
        + qrom(xi + n, bp).1
        + inverse(xi + n)
        + qrom(xi, bp).1
        + inverse(xi)
        + 4 * (nx + chi)
        + 4 * (nlx - 1)
        + rotation_qrom
        + inverse(xi + n)
        + qrom(xi, n * beta).1
        + inverse(xi)
        + 4 * n
        + 8 * n * (beta - 2)
        + 3
        + nx
        + chi
        + 2
        + nl
        + nx
        + chi
        + 1
        + 2;
    let phase = beta.max(conditional).max(if (rank + 1).is_power_of_two() {
        0
    } else {
        root
    });
    let qubits = 2 * bits(steps + 1) - 1
        + 2 * n
        + nl
        + 2
        + nl
        + 2 * chi
        + 1
        + bo
        + nx
        + 2
        + bp
        + chi
        + 1
        + k * n * beta
        + phase
        + 2;
    (cost, qubits)
}

fn inputs(n: usize) -> Inputs {
    Inputs {
        spin_orbitals: 2 * n,
        lambda: 4.125,
        precision: 0.001,
        coefficient_bits: 5,
    }
}

#[test]
fn sf_counts_match_integer_oracle_for_even_odd_and_padded_domains() {
    for n in 2..=12 {
        for rank in [1, 2, 3, 5, 8] {
            for angles in [
                AngleBits {
                    root: 3,
                    conditional: 3,
                },
                AngleBits {
                    root: 16,
                    conditional: 7,
                },
                AngleBits {
                    root: 8,
                    conditional: 32,
                },
            ] {
                let cost =
                    uniform_cost::single(SingleFactorization { rank }, &inputs(n), angles).unwrap();
                let expected = sf_expected(n as u64, rank as u64, 5, angles, cost.steps);
                assert_eq!(
                    (cost.toffolis_per_step, cost.logical_qubits),
                    expected,
                    "n={n},rank={rank},angles={angles:?}"
                );
                assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
                assert_eq!(cost.rotation_bits, angles.root);
                assert!(cost.model.contains(uniform_cost::METHOD));
                if n == 5 {
                    assert!(cost.model.contains("15 triangular pairs"));
                }
            }
        }
    }
}

#[test]
fn df_counts_match_integer_oracle_with_qrom_width_and_shared_phase_register() {
    for n in [2, 3, 5, 8] {
        for rank in [1, 2, 3, 5, 8] {
            for xi in [rank, n * rank] {
                for angles in [
                    AngleBits {
                        root: 3,
                        conditional: 3,
                    },
                    AngleBits {
                        root: 32,
                        conditional: 7,
                    },
                    AngleBits {
                        root: 8,
                        conditional: 24,
                    },
                ] {
                    let cost = uniform_cost::double(
                        DoubleFactorization {
                            rank,
                            eigenvectors: xi,
                            rotation_bits: 12,
                        },
                        &inputs(n),
                        angles,
                    )
                    .unwrap();
                    let expected =
                        df_expected(n as u64, rank as u64, xi as u64, 5, 12, angles, cost.steps);
                    assert_eq!(
                        (cost.toffolis_per_step, cost.logical_qubits),
                        expected,
                        "n={n},rank={rank},xi={xi},angles={angles:?}"
                    );
                    assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
                }
            }
        }
    }
}

#[test]
fn active_widths_change_counts_but_exact_root_widths_do_not() {
    for rank in [1, 2, 3, 5, 7] {
        let a = AngleBits {
            root: 7,
            conditional: 8,
        };
        let b = AngleBits { root: 64, ..a };
        let sf = SingleFactorization { rank };
        let df = DoubleFactorization {
            rank,
            eigenvectors: 2 * rank,
            rotation_bits: 12,
        };
        for (left, right) in [
            (
                uniform_cost::single(sf, &inputs(5), a).unwrap(),
                uniform_cost::single(sf, &inputs(5), b).unwrap(),
            ),
            (
                uniform_cost::double(df, &inputs(5), a).unwrap(),
                uniform_cost::double(df, &inputs(5), b).unwrap(),
            ),
        ] {
            if (rank + 1).is_power_of_two() {
                assert_eq!(left.toffolis, right.toffolis);
                assert_eq!(left.logical_qubits, right.logical_qubits);
            } else {
                assert_eq!(right.toffolis_per_step - left.toffolis_per_step, 4 * 57);
                assert!(right.logical_qubits > left.logical_qubits);
            }
            assert_eq!(left.steps, right.steps);
        }
    }
}

#[test]
fn costed_adapters_bind_actual_normalization_dimensions_compact_rank_and_widths() {
    let ctx = Ctx::new();
    let t = Matrix::identity(5);
    let vectors = vec![Matrix::identity(5), Matrix::zeros(5, 5)];
    let factors = DoubleFactors {
        rank: 1,
        eigenvectors: 2,
        eigenvalues: vec![vec![], vec![0.2, -0.7]],
        threshold: 0.0,
    };
    let angles = AngleBits {
        root: 9,
        conditional: 11,
    };
    let precision = Energy::hartree(0.0003);
    let (sf, sc) =
        uniform_encoding::single_costed(&ctx, &t, &vectors, 4, angles, precision).unwrap();
    let (df, dc) =
        uniform_encoding::double_costed(&ctx, &t, &factors, 4, 16, angles, precision).unwrap();
    for (lambda, root, prep, cost) in [
        (
            sf.coefficients.lambda,
            sf.preparation.root,
            &sf.preparation.branches,
            sc,
        ),
        (
            df.coefficients.lambda,
            df.preparation.root,
            &df.preparation.branches,
            dc,
        ),
    ] {
        let expected_steps =
            (std::f64::consts::PI * lambda.as_hartree() / (2.0 * precision.as_hartree())).ceil();
        assert!((cost.steps as f64 - expected_steps).abs() < f64::EPSILON);
        assert_eq!(root.angle_bits(), angles.root);
        assert!(
            prep.iter()
                .all(|b| b.preparation.angle_bits() == angles.conditional)
        );
        assert!(cost.model.contains("5 spatial orbitals"));
        assert!(cost.model.contains("excludes catalyst preparation"));
    }
    assert_eq!(df.coefficients.root_labels, [0, 2]);
    assert!(
        !sf.preparation.branches[0]
            .preparation
            .exact_target_reachable()
    );
}

#[test]
fn invalid_cost_domain_and_overflow_are_refused_without_changing_legacy_costs() {
    let sf = SingleFactorization { rank: 2 };
    let angles = AngleBits {
        root: 8,
        conditional: 8,
    };
    for widths in [
        AngleBits { root: 2, ..angles },
        AngleBits {
            conditional: 65,
            ..angles
        },
    ] {
        assert!(uniform_cost::single(sf, &inputs(5), widths).is_err());
    }
    for input in [
        Inputs {
            precision: 0.0,
            ..inputs(5)
        },
        Inputs {
            lambda: f64::MAX,
            precision: f64::MIN_POSITIVE,
            ..inputs(5)
        },
        Inputs {
            spin_orbitals: usize::MAX - 1,
            ..inputs(5)
        },
        Inputs {
            coefficient_bits: 65,
            ..inputs(5)
        },
    ] {
        assert!(uniform_cost::single(sf, &input, angles).is_err());
    }
    assert!(
        uniform_cost::single(SingleFactorization { rank: usize::MAX }, &inputs(5), angles).is_err()
    );
    for (xi, beta) in [(0, 16), (1, 16), (11, 16), (3, 2), (3, 65)] {
        assert!(
            uniform_cost::double(
                DoubleFactorization {
                    rank: 2,
                    eigenvectors: xi,
                    rotation_bits: beta
                },
                &inputs(5),
                angles
            )
            .is_err()
        );
    }
    let one = uniform_cost::single(
        sf,
        &Inputs {
            precision: 100.0,
            ..inputs(5)
        },
        angles,
    )
    .unwrap();
    assert_eq!(one.steps, 1);
    assert_eq!(one.logical_qubits, sf_expected(5, 2, 5, angles, 1).1);
    let large = uniform_cost::single(
        sf,
        &Inputs {
            lambda: 1_000_000.123,
            precision: 1e-9,
            ..inputs(5)
        },
        angles,
    )
    .unwrap();
    assert!(large.toffolis > (1 << 53));
    assert_eq!(large.toffolis, large.steps * large.toffolis_per_step);
}
