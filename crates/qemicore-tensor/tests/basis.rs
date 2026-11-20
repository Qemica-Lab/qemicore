//! Shared table layout and refusal contracts for independent representations.
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::Length,
};
use qemicore_tensor::{
    basis::{self, Basis},
    complex::Complex,
    dense::Matrix,
};

struct Affine;
impl Basis for Affine {
    type Value = f64;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, _ctx: &Ctx) -> Result<ContentHash> {
        content_hash(&"1,x+2y-3z", "affine-fixture/1")
    }
    fn evaluate_point(
        &self,
        _ctx: &Ctx,
        p: [Length; 3],
        v: &mut [f64],
        g: Option<&mut [f64]>,
    ) -> Result<()> {
        v.copy_from_slice(&[
            1.,
            p[0].as_bohr() + 2. * p[1].as_bohr() - 3. * p[2].as_bohr(),
        ]);
        if let Some(g) = g {
            g.copy_from_slice(&[0., 0., 0., 1., 2., -3.]);
        }
        Ok(())
    }
}

struct Broken(usize);
impl basis::DirectionalBasis for Affine {
    fn evaluate_direction(
        &self,
        _: &Ctx,
        _: [Length; 3],
        u: [Length; 3],
        v: &mut [f64],
        g: Option<&mut [f64]>,
    ) -> Result<()> {
        v.copy_from_slice(&[
            0.,
            u[0].as_bohr() + 2. * u[1].as_bohr() - 3. * u[2].as_bohr(),
        ]);
        if let Some(g) = g {
            g.fill(0.);
        }
        Ok(())
    }
}
impl basis::DirectionalBasis for Broken {
    fn evaluate_direction(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        _: [Length; 3],
        v: &mut [f64],
        g: Option<&mut [f64]>,
    ) -> Result<()> {
        self.evaluate_point(ctx, p, v, g)
    }
}

#[test]
fn directional_sampling_preserves_layout_admission_and_worker_bits() {
    let points = vec![[Length::bohr(0.); 3]; 517];
    let velocities: Vec<_> = (0..517)
        .map(|i| [f64::from(i) / 32., -0.25, 0.125].map(Length::bohr))
        .collect();
    let basis: &dyn basis::DirectionalBasis<Value = f64> = &Affine;
    let bytes = 517 * 2 * 4 * 8;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(bytes);
                let table =
                    basis::evaluate_direction(&ctx, basis, &points, &velocities, true).unwrap();
                for i in 0..517 {
                    assert_eq!(table.row(i), &[0., i as f64 / 32. - 0.875]);
                    assert_eq!(table.gradients_at(i).unwrap(), &[0.; 6]);
                }
                assert_eq!(ctx.memory().used(), 0);
                let short = Ctx::new().with_memory_limit(bytes - 1);
                assert_eq!(
                    basis::evaluate_direction(&short, basis, &points, &velocities, true)
                        .unwrap_err()
                        .code(),
                    "MEM_EXCEEDED"
                );
                assert!(
                    basis::evaluate_direction(&short, basis, &points, &velocities, false)
                        .unwrap()
                        .gradients
                        .is_none()
                );
                let held = ctx.reserve_memory(1).unwrap();
                assert_eq!(
                    basis::evaluate_direction(&ctx, basis, &points, &velocities, true)
                        .unwrap_err()
                        .code(),
                    "MEM_EXCEEDED"
                );
                drop(held);
            });
    }
    let empty = basis::evaluate_direction(
        &Ctx::new().with_memory_limit(0),
        basis,
        &[] as &[[Length; 3]],
        &[],
        true,
    )
    .unwrap();
    assert!(empty.values.is_empty() && empty.gradients.unwrap().is_empty());
}

#[test]
fn directional_bad_inputs_precede_parallel_output_failures() {
    let ctx = Ctx::new();
    let points = vec![[Length::bohr(0.); 3]; 257];
    let mut u = points.clone();
    assert_eq!(
        basis::evaluate_direction(&ctx, &Affine, &points, &[], false)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    u[256][0] = Length::bohr(f64::NAN);
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                assert_eq!(
                    basis::evaluate_direction(&ctx, &Broken(1), &points, &u, false)
                        .unwrap_err()
                        .code(),
                    "INVALID_INPUT"
                );
            });
    }
    assert_eq!(
        basis::evaluate_direction(&ctx, &Broken(1), &points, &points, true)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        basis::evaluate_direction(&ctx, &Broken(usize::MAX), &points, &points, true)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        basis::evaluate_direction(&ctx, &Affine, &points, &points, true)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
impl Basis for Broken {
    type Value = f64;
    fn dimension(&self) -> usize {
        self.0
    }
    fn content_hash(&self, _ctx: &Ctx) -> Result<ContentHash> {
        content_hash(&self.0, "broken-fixture/1")
    }
    fn evaluate_point(
        &self,
        _ctx: &Ctx,
        _: [Length; 3],
        v: &mut [f64],
        _: Option<&mut [f64]>,
    ) -> Result<()> {
        v.fill(f64::NAN);
        Ok(())
    }
}

#[test]
fn point_major_tables_and_function_major_gradients_cross_chunk_boundaries() {
    let ctx = Ctx::new();
    let points: Vec<_> = (0..517)
        .map(|i| {
            [
                Length::bohr(f64::from(i)),
                Length::angstrom(0.1),
                Length::bohr(-0.2),
            ]
        })
        .collect();
    let b: &dyn Basis<Value = f64> = &Affine;
    let out = basis::evaluate(&ctx, b, &points, true).unwrap();
    assert_eq!((out.nbf, out.points), (2, 517));
    for (i, p) in points.iter().enumerate() {
        assert_eq!(
            out.row(i),
            &[
                1.,
                p[0].as_bohr() + 2. * p[1].as_bohr() - 3. * p[2].as_bohr()
            ]
        );
        assert_eq!(
            out.gradient(i, 1).map(f64::to_bits),
            [1.0_f64, 2., -3.].map(f64::to_bits)
        );
        assert_eq!(out.gradients_at(i).unwrap(), &[0., 0., 0., 1., 2., -3.]);
    }
    let no_gradients = basis::evaluate(&ctx, b, &points, false).unwrap();
    assert_eq!(no_gradients.values, out.values);
    assert!(no_gradients.gradients_at(0).is_none());
    assert_eq!(no_gradients.gradient(0, 0).map(f64::to_bits), [0; 3]);
    let empty = basis::evaluate(&ctx, b, &[] as &[[Length; 3]], true).unwrap();
    assert_eq!((empty.nbf, empty.points), (2, 0));
    assert!(empty.values.is_empty() && empty.gradients.unwrap().is_empty());
}

#[test]
fn malformed_dimensions_points_and_nonfinite_provider_output_are_errors() {
    let ctx = Ctx::new();
    let points = [[Length::bohr(0.); 3]];
    assert_eq!(
        basis::evaluate(&ctx, &Broken(0), &points, false)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        basis::evaluate(&ctx, &Broken(usize::MAX), &points, true)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        basis::evaluate(&ctx, &Broken(usize::MAX), &[] as &[[Length; 3]], false)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        basis::evaluate(&ctx, &Broken(1), &points, false)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        basis::evaluate(&ctx, &Affine, &[[Length::bohr(f64::INFINITY); 3]], true)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn table_byte_admission_includes_gradients_and_cancellation_is_early() {
    let points = [[Length::bohr(0.); 3]; 11];
    let bytes = 11 * 2 * 8 * 4;
    let ctx = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        basis::evaluate(&ctx, &Affine, &points, true)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert!(basis::evaluate(&ctx, &Affine, &points, true).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        basis::evaluate(&ctx, &Affine, &points, true)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn nonfinite_positions_are_refused_before_parallel_provider_failures() {
    let ctx = Ctx::new();
    let mut points = [[Length::bohr(0.); 3]; 257];
    points[256][0] = Length::bohr(f64::NAN);
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            // Broken emits NaN at every finite point. Input validation must
            // refuse the later invalid coordinate before invoking it anywhere.
            assert_eq!(
                basis::evaluate(&ctx, &Broken(1), &points, false)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        });
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn shared_complex_scalar_has_native_tensor_storage_and_preserved_arithmetic() {
    let m = Matrix::<Complex>::zeros(2, 3);
    assert_eq!(m.get(1, 2), Complex::ZERO);
    let a = Complex::new(2., -3.);
    let b = Complex::new(-4., 5.);
    assert_eq!(a * b, Complex::new(7., 22.));
    assert_eq!(a.conj(), Complex::new(2., 3.));
    assert_eq!(Complex::I * Complex::I, -Complex::ONE);
}

#[test]
fn dual_tables_preserve_both_channels_and_refuse_nonfinite_derivatives() {
    use qemicore_tensor::dual::Dual;
    struct DualBasis(Dual);
    impl Basis for DualBasis {
        type Value = Dual;
        fn dimension(&self) -> usize {
            1
        }
        fn content_hash(&self, _ctx: &Ctx) -> Result<ContentHash> {
            content_hash(&(self.0.value, self.0.derivative), "dual-basis-fixture/1")
        }
        fn evaluate_point(
            &self,
            _ctx: &Ctx,
            _: [Length; 3],
            v: &mut [Dual],
            _: Option<&mut [Dual]>,
        ) -> Result<()> {
            v[0] = self.0;
            Ok(())
        }
    }
    let ctx = Ctx::new();
    let value = Dual {
        value: 2.,
        derivative: -3.,
    };
    let positions = [[Length::bohr(0.); 3]; 3];
    let table = basis::evaluate(&ctx, &DualBasis(value), &positions, false).unwrap();
    assert_eq!(table.values, vec![value; 3]);
    let bad = DualBasis(Dual {
        value: 2.,
        derivative: f64::NAN,
    });
    assert_eq!(
        basis::evaluate(&ctx, &bad, &positions, false)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}
