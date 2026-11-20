use std::collections::BTreeMap;

use super::*;

/// The point counts of Lebedev and Laikov's table, by degree.
const TABLE: [(u32, usize); 32] = [
    (3, 6),
    (5, 14),
    (7, 26),
    (9, 38),
    (11, 50),
    (13, 74),
    (15, 86),
    (17, 110),
    (19, 146),
    (21, 170),
    (23, 194),
    (25, 230),
    (27, 266),
    (29, 302),
    (31, 350),
    (35, 434),
    (41, 590),
    (47, 770),
    (53, 974),
    (59, 1202),
    (65, 1454),
    (71, 1730),
    (77, 2030),
    (83, 2354),
    (89, 2702),
    (95, 3074),
    (101, 3470),
    (107, 3890),
    (113, 4334),
    (119, 4802),
    (125, 5294),
    (131, 5810),
];

/// `Σ w Y_lm` over the rule for every real spherical harmonic with
/// `l ≤ top`, indexed `[l][m]` with the cosine harmonics in `.0` and the sine
/// harmonics in `.1`.
///
/// Orthonormal harmonics, from the fully normalised associated Legendre
/// recurrence with the `sin^m θ` factor moved into `(x + iy)^m`, so every
/// harmonic is evaluated as the polynomial in `x`, `y`, `z` that it is and no
/// angle is ever formed.
fn harmonic_sums(grid: &AngularGrid, top: usize) -> Vec<Vec<(f64, f64)>> {
    let mut sums = vec![vec![(0.0, 0.0); top + 1]; top + 1];
    let mut q = vec![vec![0.0_f64; top + 1]; top + 1];
    for (d, w) in grid.directions.iter().zip(&grid.weights) {
        let (x, y, z) = (d.x, d.y, d.z);
        q[0][0] = (1.0 / (4.0 * std::f64::consts::PI)).sqrt();
        for m in 1..=top {
            let k = m as f64;
            q[m][m] = -((2.0 * k + 1.0) / (2.0 * k)).sqrt() * q[m - 1][m - 1];
        }
        for m in 0..=top {
            let k = m as f64;
            if m < top {
                q[m + 1][m] = (2.0 * k + 3.0).sqrt() * z * q[m][m];
            }
            for l in (m + 2)..=top {
                let n = l as f64;
                let a = ((4.0 * n * n - 1.0) / (n * n - k * k)).sqrt();
                let b =
                    (((n - 1.0) * (n - 1.0) - k * k) / (4.0 * (n - 1.0) * (n - 1.0) - 1.0)).sqrt();
                q[l][m] = a * (z * q[l - 1][m] - b * q[l - 2][m]);
            }
        }
        // (x + iy)^m, m ascending.
        let (mut real, mut imaginary) = (1.0_f64, 0.0_f64);
        for m in 0..=top {
            let scale = if m == 0 {
                1.0
            } else {
                std::f64::consts::SQRT_2
            };
            for l in m..=top {
                sums[l][m].0 += w * scale * q[l][m] * real;
                sums[l][m].1 += w * scale * q[l][m] * imaginary;
            }
            (real, imaginary) = (real * x - imaginary * y, real * y + imaginary * x);
        }
    }
    sums
}

#[test]
fn the_table_parses_into_the_thirty_two_published_rules() {
    let rules = rules();
    assert_eq!(rules.len(), TABLE.len());
    for (rule, (degree, points)) in rules.iter().zip(TABLE) {
        assert_eq!((rule.degree, rule.points), (degree, points));
        assert_eq!(rule.build().len(), points, "degree {degree}");
    }
    assert_eq!(rules.last().expect("rules").degree, MAX_DEGREE);
}

/// The claim every molecular grid rests on, for every tabulated rule: each
/// real spherical harmonic up to the rule's degree integrates to its exact
/// value, `√(4π)` for `Y₀₀` and zero for every other.
///
/// A wrong digit in any generator or weight breaks an invariant harmonic of
/// some degree the rule claims, so this is the transcription check.
#[test]
fn every_rule_integrates_every_harmonic_up_to_its_degree() {
    for rule in rules() {
        let grid = rule.build();
        let top = rule.degree as usize;
        let sums = harmonic_sums(&grid, top);
        let mut worst = 0.0_f64;
        for (l, row) in sums.iter().enumerate() {
            for (m, &(cosine, sine)) in row.iter().enumerate().take(l + 1) {
                let exact = if l == 0 {
                    (4.0 * std::f64::consts::PI).sqrt()
                } else {
                    0.0
                };
                worst = worst.max((cosine - exact).abs()).max(sine.abs());
                assert!(
                    (cosine - exact).abs() < 2e-13 && sine.abs() < 2e-13,
                    "degree {} ({} points): Y({l},{m}) integrates to {cosine:e} / {sine:e}",
                    rule.degree,
                    rule.points
                );
            }
        }
        assert!(worst < 2e-13, "degree {}: {worst:e}", rule.degree);
    }
}

/// And not beyond it, so the stated degree is the rule's degree and not a
/// lower bound on it. The next degree is even, and an octahedrally invariant
/// harmonic of that degree is what the rule gets wrong.
#[test]
fn no_rule_integrates_the_degree_above_its_own() {
    for rule in rules() {
        let grid = rule.build();
        let above = rule.degree as usize + 1;
        let sums = harmonic_sums(&grid, above);
        let miss = sums[above]
            .iter()
            .fold(0.0_f64, |worst, &(c, s)| worst.max(c.abs()).max(s.abs()));
        assert!(
            miss > 1e-9,
            "degree {} integrates degree {above} to {miss:e}: the claim is understated",
            rule.degree
        );
    }
}

/// Weights sum to the sphere's area, every direction is a unit vector, and
/// every weight is positive except in the three rules [`at_least`] skips.
#[test]
fn weights_sum_to_the_area_and_are_positive_where_selected() {
    for rule in rules() {
        let grid = rule.build();
        let mut total = 0.0;
        for w in &grid.weights {
            total += w;
        }
        assert!(
            (total - 4.0 * std::f64::consts::PI).abs() < 1e-12,
            "degree {}: weights sum to {total}",
            rule.degree
        );
        for d in &grid.directions {
            let norm = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
            assert!((norm - 1.0).abs() < 4e-16, "degree {}: {norm}", rule.degree);
        }
        let positive = grid.weights.iter().all(|w| *w > 0.0);
        assert_eq!(positive, rule.positive, "degree {}", rule.degree);
        assert_eq!(
            positive,
            ![13, 25, 27].contains(&rule.degree),
            "degree {}",
            rule.degree
        );
    }
}

/// The full octahedral group with inversion maps every rule onto itself,
/// weight for weight and bit for bit: its generators are a cyclic
/// permutation of the axes, a transposition, and a reflection.
#[test]
fn every_rule_is_octahedrally_symmetric() {
    let key = |p: [f64; 3]| p.map(|v| (v + 0.0).to_bits());
    for rule in rules() {
        let grid = rule.build();
        let mut seen: BTreeMap<[u64; 3], u64> = BTreeMap::new();
        for (d, w) in grid.directions.iter().zip(&grid.weights) {
            let previous = seen.insert(key([d.x, d.y, d.z]), w.to_bits());
            assert!(previous.is_none(), "degree {}: repeated point", rule.degree);
        }
        for (d, w) in grid.directions.iter().zip(&grid.weights) {
            for image in [[d.y, d.z, d.x], [d.y, d.x, d.z], [-d.x, d.y, d.z]] {
                assert_eq!(
                    seen.get(&key(image)),
                    Some(&w.to_bits()),
                    "degree {}: {image:?} is not in the rule with the same weight",
                    rule.degree
                );
            }
        }
    }
}

/// The smallest positive rule reaching a degree: the three rules with a
/// negative weight passed over, nothing beyond degree 131.
#[test]
fn the_smallest_positive_rule_reaching_a_degree() {
    for (degree, points) in [
        (0_u32, 6_usize),
        (3, 6),
        (4, 14),
        (5, 14),
        (9, 38),
        (11, 50),
        (12, 86),
        (13, 86),
        (14, 86),
        (17, 110),
        (20, 170),
        (23, 194),
        (24, 302),
        (25, 302),
        (27, 302),
        (29, 302),
        (33, 434),
        (41, 590),
        (59, 1202),
        (65, 1454),
        (131, 5810),
    ] {
        let rule = at_least(degree).expect("a rule");
        assert_eq!(rule.points, points, "degree {degree}");
        assert!(rule.positive && rule.degree >= degree);
    }
    assert!(at_least(132).is_none());
}

/// The rule a grid takes: the positive rule, exact at least to the setting,
/// nearest the product rule of [`super::super::sphere`] in size, the larger
/// of two equally near. The rows are the table of [`matched`]; the named
/// levels' pruning bands are among them.
#[test]
fn a_setting_takes_the_rule_nearest_the_product_rule_in_size() {
    for (degree, product, points, exact_to) in [
        (3_u32, 8_usize, 6_usize, 3_u32),
        (5, 18, 14, 5),
        (8, 45, 50, 11),
        (9, 50, 50, 11),
        // 86 and 110 are equally near 98: the larger.
        (13, 98, 110, 17),
        (14, 120, 110, 17),
        (17, 162, 170, 21),
        // 230 and 266 would be nearer and carry a negative weight.
        (20, 231, 194, 23),
        (23, 288, 302, 29),
        (29, 450, 434, 35),
        (35, 648, 590, 41),
        (41, 882, 974, 53),
        (53, 1458, 1454, 65),
        (59, 1800, 1730, 71),
        (77, 3042, 3074, 95),
        (105, 5618, 5810, 131),
        // Beyond the largest rule's size the largest rule serves.
        (131, 8712, 5810, 131),
    ] {
        assert_eq!(
            super::super::sphere::rule_len(degree),
            product,
            "degree {degree}"
        );
        let rule = matched(degree).expect("a rule");
        assert_eq!(rule.points, points, "degree {degree}");
        assert_eq!(rule.degree, exact_to, "degree {degree}");
        assert!(rule.positive && rule.degree >= degree);
        assert_eq!(rule_len(degree), Some(points));
        let grid = AngularGrid::lebedev(degree).expect("rule");
        assert_eq!(grid.len(), points);
        assert_eq!(grid.degree, exact_to);
    }
    // Never a rule of lower degree than the setting, whatever its size, and
    // never one with a negative weight.
    for degree in 0..=MAX_DEGREE {
        let rule = matched(degree).expect("a rule");
        assert!(rule.positive && rule.degree >= degree, "degree {degree}");
    }
    assert!(matched(132).is_none());
    assert!(AngularGrid::lebedev(200).is_none());
}
