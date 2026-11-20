use super::*;
use qemicore_pbc::plane_wave::PlaneWaveDirection;
use qemicore_tensor::basis::DirectionalBasis;

const CELL_RATE: [[f64; 3]; 3] = [[0.2, -0.13, 0.07], [0.04, -0.1, 0.16], [-0.12, 0.08, 0.3]];

#[test]
fn skew_and_left_handed_cell_directions_match_displaced_native_bases() {
    let ctx = Ctx::new();
    for sign in [1., -1.] {
        let a = [[4., 0.2, -0.1], [1., 5., 0.3], [0.2, 0.7, sign * 6.]];
        let pw = PlaneWaves::from_cutoff(&ctx, lattice(a), Energy::hartree(1.3)).unwrap();
        let d = PlaneWaveDirection::new(&ctx, &pw, CELL_RATE.map(|v| v.map(Length::bohr))).unwrap();
        let points = [[0.31, -0.17, 0.49], [-0.63, 0.21, -0.37]].map(|v| v.map(Length::bohr));
        let u = [[0.2, -0.4, 0.1], [-0.1, 0.3, -0.2]].map(|v| v.map(Length::bohr));
        let actual = basis::evaluate_direction(&ctx, &d, &points, &u, true).unwrap();
        assert_eq!(
            d.content_hash(&ctx).unwrap(),
            pw.content_hash(&ctx).unwrap()
        );
        for h in [1e-4, 5e-5] {
            let shifted = |t: f64| {
                let cell =
                    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + t * CELL_RATE[i][j]));
                let shifted =
                    PlaneWaves::from_cutoff(&ctx, lattice(cell), Energy::hartree(1.3)).unwrap();
                // Cutoff reselection must not silently change the comparison's space.
                assert_eq!(shifted.modes(), pw.modes());
                let points: Vec<[Length; 3]> = points
                    .iter()
                    .zip(u)
                    .map(|(p, u)| {
                        std::array::from_fn(|i| Length::bohr(p[i].as_bohr() + t * u[i].as_bohr()))
                    })
                    .collect();
                basis::evaluate(&ctx, &shifted, &points, true).unwrap()
            };
            let plus = shifted(h);
            let minus = shifted(-h);
            for ((&a, &p), &m) in actual
                .values
                .iter()
                .chain(actual.gradients.as_ref().unwrap())
                .zip(plus.values.iter().chain(plus.gradients.as_ref().unwrap()))
                .zip(minus.values.iter().chain(minus.gradients.as_ref().unwrap()))
            {
                assert!((a - (p - m).scale(0.5 / h)).abs() < 2e-9);
            }
        }
    }
}

#[test]
fn affine_dilation_has_constant_fractional_phase_and_correct_gradient_scaling() {
    let ctx = Ctx::new();
    let cell = lattice([[4., 0., 0.], [1., 5., 0.], [0.2, 0.7, -6.]]);
    let pw = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(1.3)).unwrap();
    let rate = 0.2;
    let d = PlaneWaveDirection::new(
        &ctx,
        &pw,
        cell.vectors_bohr()
            .map(|v| v.map(|x| Length::bohr(rate * x))),
    )
    .unwrap();
    let points: Vec<_> = (0..513)
        .map(|i| [f64::from(i) / 701., -0.21, 0.37].map(Length::bohr))
        .collect();
    let velocities: Vec<_> = points
        .iter()
        .map(|p| p.map(|x| Length::bohr(rate * x.as_bohr())))
        .collect();
    let base = basis::evaluate(&ctx, &pw, &points, true).unwrap();
    let actual = basis::evaluate_direction(&ctx, &d, &points, &velocities, true).unwrap();
    for (&v, &dv) in base.values.iter().zip(&actual.values) {
        assert!((dv - v.scale(-1.5 * rate)).abs() < 2e-16);
    }
    for (&v, &dv) in base
        .gradients
        .as_ref()
        .unwrap()
        .iter()
        .zip(actual.gradients.as_ref().unwrap())
    {
        assert!((dv - v.scale(-2.5 * rate)).abs() < 4e-16);
    }
    let bits = |b: basis::BasisValues<Complex>| {
        b.values
            .into_iter()
            .chain(b.gradients.unwrap())
            .flat_map(|v| [v.re.to_bits(), v.im.to_bits()])
            .collect::<Vec<_>>()
    };
    let reference = bits(actual);
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                bits(basis::evaluate_direction(&ctx, &d, &points, &velocities, true).unwrap())
            });
        assert_eq!(reference, got);
    }
}

#[test]
fn plane_wave_direction_guards_and_complex_table_quotas_are_typed() {
    let owner = Ctx::new();
    let pw = PlaneWaves::from_cutoff(&owner, cube(), Energy::hartree(0.8)).unwrap();
    let zero = [[Length::bohr(0.); 3]; 3];
    assert_eq!(
        PlaneWaveDirection::new(&owner, &pw, [[Length::bohr(f64::NAN); 3]; 3])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let d = PlaneWaveDirection::new(&owner, &pw, zero).unwrap();
    let p = [Length::bohr(0.); 3];
    let mut v = vec![Complex::ZERO; pw.dimension()];
    assert_eq!(
        d.evaluate_direction(&owner, p, p, &mut [], None)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        d.evaluate_direction(&owner, p, p, &mut v, Some(&mut []))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        d.evaluate_direction(&owner, p, [Length::bohr(f64::INFINITY); 3], &mut v, None)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        d.evaluate_direction(&owner, [Length::bohr(1e10); 3], p, &mut v, None)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let bytes = (pw.dimension() * 4 * 16) as u64;
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(basis::evaluate_direction(&exact, &d, &[p], &[p], true).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        basis::evaluate_direction(&short, &d, &[p], &[p], true)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    exact.cancel_token().cancel();
    assert_eq!(
        d.evaluate_direction(&exact, p, p, &mut v, None)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        PlaneWaveDirection::new(&exact, &pw, zero)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
