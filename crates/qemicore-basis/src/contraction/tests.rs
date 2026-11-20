use super::*;
use crate::ordering;
use qemicore_mol::Point;

fn shell(l: u32, pure: bool, exponents: Vec<f64>, coefficients: &[f64]) -> Shell {
    let mut s = Shell::new(l, exponents, coefficients, Point::bohr(0.1, -0.2, 0.3), 0).unwrap();
    s.pure = pure;
    s
}

fn basis(shells: Vec<Shell>) -> BasisSet {
    BasisSet {
        shells,
        name: "contraction test".into(),
    }
}

#[test]
fn shares_exact_primitives_and_preserves_original_columns() {
    let ctx = Ctx::new();
    let b = basis(vec![
        shell(0, false, vec![0.7, 1.9], &[0.8, -0.1]),
        shell(0, false, vec![1.9, 0.7], &[0.3, 0.9]),
    ]);
    let d = decontract(&ctx, &b, 8).unwrap();
    assert_eq!(d.basis().shells.len(), 2);
    assert_eq!(d.transformation().rows(), 2);
    assert_eq!(d.transformation().cols(), 2);
    for (j, source) in b.shells.iter().enumerate() {
        for (&a, &coefficient) in source.exponents.iter().zip(&source.coefficients) {
            let i = d
                .basis()
                .shells
                .iter()
                .position(|s| s.exponents[0].to_bits() == a.to_bits())
                .unwrap();
            assert!(
                (d.transformation().get(i, j) * d.basis().shells[i].coefficients[0] - coefficient)
                    .abs()
                    < 1e-15
            );
        }
    }
}

#[test]
fn shared_cartesian_and_pure_shells_use_one_cartesian_primitive_space() {
    let ctx = Ctx::new();
    for l in 2..=6 {
        let p = shell(l, true, vec![0.7], &[1.0]);
        let c = shell(l, false, vec![0.7], &[1.0]);
        let b = basis(vec![p.clone(), c.clone()]);
        let d = decontract(&ctx, &b, 128).unwrap();
        assert_eq!(d.basis().shells.len(), 1);
        assert!(!d.basis().shells[0].pure);
        assert_eq!(d.transformation().rows(), c.size());
        let transform = p.transform();
        for i in 0..c.size() {
            for j in 0..p.size() {
                assert!((d.transformation().get(i, j) - transform[i * p.size() + j]).abs() < 1e-14);
            }
        }
        for i in 0..c.size() {
            for j in 0..c.size() {
                assert!(
                    (d.transformation().get(i, p.size() + j) - f64::from(i == j)).abs() < 1e-14
                );
            }
        }
    }
}

#[test]
fn zero_weights_are_omitted_but_close_exponents_are_not_rounded() {
    let ctx = Ctx::new();
    let close = f64::from_bits(0.7_f64.to_bits() + 1);
    let mut s = shell(0, false, vec![0.7, close, 3.0], &[0.4, 0.3, 0.1]);
    s.coefficients[2] = 0.0;
    let d = decontract(&ctx, &basis(vec![s]), 8).unwrap();
    assert_eq!(d.basis().shells.len(), 2);
    assert_ne!(
        d.basis().shells[0].exponents[0].to_bits(),
        d.basis().shells[1].exponents[0].to_bits()
    );
}

#[test]
fn duplicates_sum_before_mapping_and_exact_zero_contractions_are_refused() {
    let ctx = Ctx::new();
    let mut s = shell(0, false, vec![0.7, 0.7], &[0.6, 0.4]);
    let d = decontract(&ctx, &basis(vec![s.clone()]), 8).unwrap();
    assert_eq!(d.basis().shells.len(), 1);
    assert!((d.transformation().get(0, 0) - 1.0).abs() < 1e-14);
    s.coefficients[1] = -s.coefficients[0];
    assert!(decontract(&ctx, &basis(vec![s]), 8).is_err());
}

#[test]
fn center_atom_and_angular_momentum_identity_are_not_merged() {
    let ctx = Ctx::new();
    let original = shell(0, false, vec![0.7], &[1.0]);
    let mut moved = original.clone();
    moved.center.x += 0.1;
    let mut atom = original.clone();
    atom.atom = 1;
    let p = shell(1, false, vec![0.7], &[1.0]);
    let d = decontract(&ctx, &basis(vec![original, moved, atom, p]), 16).unwrap();
    assert_eq!(d.basis().shells.len(), 4);
}

fn values(s: &Shell, point: Point) -> Vec<f64> {
    let x = [
        point.x - s.center.x,
        point.y - s.center.y,
        point.z - s.center.z,
    ];
    let radius = x.iter().map(|v| v * v).sum::<f64>();
    let radial = s
        .exponents
        .iter()
        .zip(&s.coefficients)
        .map(|(a, c)| c * (-a * radius).exp())
        .sum::<f64>();
    let mut cartesian = Vec::new();
    for i in (0..=s.l).rev() {
        for j in (0..=s.l - i).rev() {
            let k = s.l - i - j;
            cartesian.push(
                radial
                    * x[0].powf(f64::from(i))
                    * x[1].powf(f64::from(j))
                    * x[2].powf(f64::from(k))
                    * s.component_norm(i, j, k),
            );
        }
    }
    let transform = s.transform();
    (0..s.size())
        .map(|j| {
            (0..ordering::cartesian_size(s.l))
                .map(|i| cartesian[i] * transform[i * s.size() + j])
                .sum()
        })
        .collect()
}

#[test]
fn expanded_functions_reconstruct_contracted_values_through_i_shells() {
    let ctx = Ctx::new();
    for pure in [false, true] {
        for l in 0..=6 {
            let b = basis(vec![shell(l, pure, vec![0.7, 1.9], &[0.8, -0.15])]);
            let d = decontract(&ctx, &b, 128).unwrap();
            for point in [Point::bohr(0.6, 0.2, -0.1), Point::bohr(-0.4, 0.7, 0.9)] {
                let original = values(&b.shells[0], point);
                let expanded: Vec<_> = d
                    .basis()
                    .shells
                    .iter()
                    .flat_map(|s| values(s, point))
                    .collect();
                for (j, expected) in original.iter().enumerate() {
                    let actual =
                        qemicore_tensor::reduce::dot(&expanded, d.transformation().column(j));
                    assert!(
                        (actual - expected).abs() < 1e-12,
                        "l={l}, pure={pure}: {actual} != {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn invalid_shells_limits_and_resource_failures_release_reservations() {
    let b = basis(vec![shell(0, false, vec![0.7, 1.9], &[0.8, -0.15])]);
    let ctx = Ctx::new();
    for limit in [0, 1, 4097] {
        assert!(decontract(&ctx, &b, limit).is_err());
    }
    for case in 0..5 {
        let mut bad = b.clone();
        match case {
            0 => bad.shells[0].l = u32::MAX,
            1 => bad.shells[0].exponents[0] = f64::NAN,
            2 => bad.shells[0].coefficients.clear(),
            3 => bad.shells[0].center.x = f64::INFINITY,
            _ => bad.shells[0].coefficients.fill(0.0),
        }
        assert!(decontract(&ctx, &bad, 8).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for budget in [1, 1 << 20] {
        let limited = Ctx::new().with_memory_limit(budget);
        assert_eq!(
            decontract(&limited, &b, 8).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(limited.memory().used(), 0);
    }
    let d = decontract(&ctx, &b, 8).unwrap();
    assert!(ctx.memory().used() >= 2 << 20);
    drop(d);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(decontract(&ctx, &b, 8).unwrap_err().code(), "CANCELLED");
}
