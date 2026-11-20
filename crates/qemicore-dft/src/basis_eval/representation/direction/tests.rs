use super::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_tensor::basis;

fn mixed() -> BasisSet {
    BasisSet {
        name: "direction fixture".into(),
        shells: (0..=6)
            .flat_map(|l| {
                [false, true].map(move |pure| {
                    let center = Point::bohr(0.05 * f64::from(l), -0.2, 0.1);
                    if pure {
                        Shell::new_pure(l, vec![1.3, 0.4], &[0.7, -0.2], center, 0).unwrap()
                    } else {
                        Shell::new(l, vec![1.3, 0.4], &[0.7, -0.2], center, 0).unwrap()
                    }
                })
            })
            .collect(),
    }
}

#[test]
fn all_cartesian_and_pure_shell_directions_match_displaced_native_samples() {
    let ctx = Ctx::new();
    let shells = mixed();
    let g = Gaussian::new(&ctx, &shells).unwrap();
    let centers: Vec<_> = (0..shells.shells.len())
        .map(|i| [0.2, -0.03 * i as f64, 0.4].map(Length::bohr))
        .collect();
    let d = GaussianDirection::new(&ctx, &g, &centers).unwrap();
    let points = [[0.31, -0.17, 0.49], [-0.63, 0.21, -0.37]].map(|p| p.map(Length::bohr));
    let u = [[0.11, -0.3, 0.2], [-0.13, 0.4, -0.2]].map(|p| p.map(Length::bohr));
    let actual = basis::evaluate_direction(&ctx, &d, &points, &u, true).unwrap();
    assert_eq!(g.content_hash(&ctx).unwrap(), d.content_hash(&ctx).unwrap());
    assert_eq!(
        basis::evaluate(&ctx, &g, &points, true).unwrap().values,
        basis::evaluate(&ctx, &d, &points, true).unwrap().values
    );
    for h in [1e-4, 5e-5] {
        let displaced = |t: f64| {
            let mut moved = shells.clone();
            for (s, c) in moved.shells.iter_mut().zip(&centers) {
                s.center.x += t * c[0].as_bohr();
                s.center.y += t * c[1].as_bohr();
                s.center.z += t * c[2].as_bohr();
            }
            let points: Vec<_> = points
                .iter()
                .zip(u)
                .map(|(p, u)| {
                    std::array::from_fn(|a| Length::bohr(p[a].as_bohr() + t * u[a].as_bohr()))
                })
                .collect();
            basis::evaluate(&ctx, &Gaussian::new(&ctx, &moved).unwrap(), &points, true).unwrap()
        };
        let plus = displaced(h);
        let minus = displaced(-h);
        let half_plus = displaced(h / 2.);
        let half_minus = displaced(-h / 2.);
        let mut coarse_error = 0_f64;
        let mut fine_error = 0_f64;
        // The high-angular-momentum gradient's central difference has visible
        // O(h^2) truncation at 1e-4. Check its refinement rate and remove that
        // term by Richardson extrapolation, without widening the error gate.
        for ((((&a, p), m), hp), hm) in actual
            .values
            .iter()
            .chain(actual.gradients.as_ref().unwrap())
            .zip(plus.values.iter().chain(plus.gradients.as_ref().unwrap()))
            .zip(minus.values.iter().chain(minus.gradients.as_ref().unwrap()))
            .zip(
                half_plus
                    .values
                    .iter()
                    .chain(half_plus.gradients.as_ref().unwrap()),
            )
            .zip(
                half_minus
                    .values
                    .iter()
                    .chain(half_minus.gradients.as_ref().unwrap()),
            )
        {
            let coarse = (p - m) / (2. * h);
            let fine = (hp - hm) / h;
            coarse_error = coarse_error.max((a - coarse).abs());
            fine_error = fine_error.max((a - fine).abs());
            assert!(
                (a - (4. * fine - coarse) / 3.).abs() < 2e-10,
                "analytic {a}, coarse {coarse}, fine {fine}"
            );
        }
        assert!(
            coarse_error > 1e-9 && fine_error < 0.3 * coarse_error,
            "coarse error {coarse_error}, fine error {fine_error}"
        );
    }
}

#[test]
fn common_translation_is_zero_and_directions_are_bitwise_repeatable() {
    let ctx = Ctx::new();
    let shells = mixed();
    let g = Gaussian::new(&ctx, &shells).unwrap();
    let u = [0.2, -0.3, 0.4].map(Length::bohr);
    let centers = vec![u; shells.shells.len()];
    let d = GaussianDirection::new(&ctx, &g, &centers).unwrap();
    let points = vec![[0.31, -0.27, 0.53].map(Length::bohr); 513];
    let zero = basis::evaluate_direction(&ctx, &d, &points, &[u; 513], true).unwrap();
    assert!(
        zero.values
            .iter()
            .chain(zero.gradients.as_ref().unwrap())
            .all(|x| *x == 0.)
    );
    let velocity = vec![[Length::bohr(0.); 3]; 513];
    let bits = |b: basis::BasisValues| {
        b.values
            .into_iter()
            .chain(b.gradients.unwrap())
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let reference = bits(basis::evaluate_direction(&ctx, &d, &points, &velocity, true).unwrap());
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                bits(basis::evaluate_direction(&ctx, &d, &points, &velocity, true).unwrap())
            });
        assert_eq!(reference, got);
    }
}

#[test]
fn invalid_gaussian_directions_and_direct_buffers_are_refused() {
    let ctx = Ctx::new();
    let shells = mixed();
    let g = Gaussian::new(&ctx, &shells).unwrap();
    let mut centers = vec![[Length::bohr(0.); 3]; shells.shells.len()];
    assert_eq!(
        GaussianDirection::new(&ctx, &g, &[]).unwrap_err().code(),
        "INVALID_INPUT"
    );
    centers[0][0] = Length::bohr(f64::NAN);
    assert_eq!(
        GaussianDirection::new(&ctx, &g, &centers)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    centers[0][0] = Length::bohr(0.);
    let d = GaussianDirection::new(&ctx, &g, &centers).unwrap();
    let p = [Length::bohr(0.); 3];
    let mut v = vec![0.; g.dimension()];
    assert_eq!(
        d.evaluate_direction(&ctx, p, p, &mut [], None)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        d.evaluate_direction(&ctx, p, p, &mut v, Some(&mut []))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        d.evaluate_direction(&ctx, p, [Length::bohr(f64::INFINITY); 3], &mut v, None)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        d.evaluate_direction(&ctx, p, p, &mut v, None)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        GaussianDirection::new(&ctx, &g, &centers)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
