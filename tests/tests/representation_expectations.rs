//! Independent one-body expectation identities and native consumer contracts.
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Energy, Length},
};
use qemicore_ints::{
    Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, operator::MolecularOperator,
};
use qemicore_mol::io::xyz;
use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
use qemicore_props::expectation;
use qemicore_tensor::{
    basis::{Basis, SampleScalar},
    complex::Complex,
    dense::Matrix,
    dual::Dual,
    operator::{self, OneBody},
};
use std::{
    ops::{Add, Mul},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Dense<S: SampleScalar>(Matrix<S>);
impl<S> OneBody for Dense<S>
where
    S: SampleScalar + Add<Output = S> + Mul<Output = S>,
{
    type Value = S;
    fn dimension(&self) -> usize {
        self.0.rows()
    }
    fn basis_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"expectation fixture", "test/1")
    }
    fn apply(&self, ctx: &Ctx, input: &[S], output: &mut [S]) -> Result<()> {
        operator::dense_apply(ctx, &self.0, input, output)
    }
    fn matrix(&self, _: &Ctx) -> Result<Matrix<S>> {
        panic!("action-based expectations must not request a matrix")
    }
}

fn outer(c: &[Complex]) -> Matrix<Complex> {
    let mut p = Matrix::square(c.len());
    for i in 0..c.len() {
        for j in 0..c.len() {
            p.set(i, j, c[i] * c[j].conj());
        }
    }
    p
}

fn complex_bits(z: Complex) -> [u64; 2] {
    [z.re.to_bits(), z.im.to_bits()]
}

#[test]
fn complex_expectations_use_bra_conjugation_and_transposed_density_indices() {
    let ctx = Ctx::new();
    let op = Dense(
        Matrix::from_col_major(
            2,
            2,
            vec![
                Complex::real(2.),
                -Complex::I,
                Complex::I,
                Complex::real(3.),
            ],
        )
        .unwrap(),
    );
    let c = [Complex::ONE, Complex::I];
    let p = outer(&c);
    let mut baseline = None;
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let erased: &dyn OneBody<Value = Complex> = &op;
                let orbital = expectation::orbital(&ctx, erased, &c).unwrap();
                let density = expectation::density(&ctx, erased, &p).unwrap();
                let dense = expectation::density_matrix(&ctx, &p, &op.0).unwrap();
                // c is intentionally unnormalized. Reversing the trace indices
                // produces 7, not 3; conjugating the ket changes the orbital too.
                assert_eq!(orbital, Complex::real(3.));
                assert_eq!(density, Complex::real(3.));
                assert_eq!(dense, Complex::real(3.));
                let bits = [orbital, density, dense].map(complex_bits);
                if let Some(previous) = baseline {
                    assert_eq!(bits, previous);
                }
                baseline = Some(bits);
            });
    }
    let rotated = c.map(|z| Complex::I * z);
    assert_eq!(
        expectation::orbital(&ctx, &op, &rotated).unwrap(),
        Complex::real(3.)
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn transition_and_nonhermitian_results_retain_their_imaginary_component() {
    let ctx = Ctx::new();
    let op = Dense(
        Matrix::from_col_major(
            2,
            2,
            vec![
                Complex::real(2.),
                -Complex::I,
                Complex::I,
                Complex::real(3.),
            ],
        )
        .unwrap(),
    );
    let bra = [Complex::ONE, Complex::ZERO];
    let ket = [Complex::ZERO, Complex::ONE];
    let p = Matrix::from_col_major(
        2,
        2,
        vec![Complex::ZERO, Complex::ONE, Complex::ZERO, Complex::ZERO],
    )
    .unwrap();
    assert_eq!(
        expectation::matrix_element(&ctx, &op, &bra, &ket).unwrap(),
        Complex::I
    );
    assert_eq!(expectation::density(&ctx, &op, &p).unwrap(), Complex::I);
    assert_eq!(
        expectation::density_matrix(&ctx, &p, &op.0).unwrap(),
        Complex::I
    );
    let nonhermitian = Dense(
        Matrix::from_col_major(
            2,
            2,
            vec![Complex::ZERO, Complex::ZERO, Complex::I, Complex::ZERO],
        )
        .unwrap(),
    );
    let c = [Complex::ONE; 2];
    assert_eq!(
        expectation::orbital(&ctx, &nonhermitian, &c).unwrap(),
        Complex::I
    );
    assert_eq!(
        expectation::density(&ctx, &nonhermitian, &outer(&c)).unwrap(),
        Complex::I
    );
}

#[test]
fn dual_matrix_and_coefficient_derivatives_match_analytic_and_finite_differences() {
    let ctx = Ctx::new();
    let op = Dense(
        Matrix::from_col_major(
            2,
            2,
            vec![
                Dual::variable(2.),
                Dual::constant(1.),
                Dual::constant(1.),
                Dual::constant(3.),
            ],
        )
        .unwrap(),
    );
    let c = [Dual::variable(0.7), Dual::constant(-0.2)];
    let p = Matrix::from_col_major(
        2,
        2,
        vec![c[0] * c[0], c[1] * c[0], c[0] * c[1], c[1] * c[1]],
    )
    .unwrap();
    let results = [
        expectation::orbital(&ctx, &op, &c).unwrap(),
        expectation::density(&ctx, &op, &p).unwrap(),
        expectation::density_matrix(&ctx, &p, &op.0).unwrap(),
    ];
    let real = |t: f64| {
        let op = Dense(Matrix::from_col_major(2, 2, vec![2. + t, 1., 1., 3.]).unwrap());
        let c = [0.7 + t, -0.2];
        let p = Matrix::from_col_major(
            2,
            2,
            vec![c[0] * c[0], c[1] * c[0], c[0] * c[1], c[1] * c[1]],
        )
        .unwrap();
        [
            expectation::orbital(&ctx, &op, &c).unwrap(),
            expectation::density(&ctx, &op, &p).unwrap(),
            expectation::density_matrix(&ctx, &p, &op.0).unwrap(),
        ]
    };
    let h = 1e-5;
    for (((result, base), plus), minus) in
        results.into_iter().zip(real(0.)).zip(real(h)).zip(real(-h))
    {
        assert_eq!(result.value.to_bits(), base.to_bits());
        assert!((result.derivative - 2.89).abs() < 1e-14);
        assert!((result.derivative - (plus - minus) / (2. * h)).abs() < 1e-9);
    }
}

#[test]
fn plane_wave_norm_and_kinetic_expectations_need_no_dense_operator() {
    let ctx = Ctx::new().with_memory_limit(2 << 20);
    let s = std::f64::consts::TAU;
    let lattice =
        Lattice::new([[s, 0., 0.], [0., s, 0.], [0., 0., s]].map(|v| v.map(Length::bohr))).unwrap();
    let waves = PlaneWaves::from_cutoff(&ctx, lattice, Energy::hartree(0.6)).unwrap();
    let mut c = vec![Complex::ZERO; waves.dimension()];
    c[0] = Complex::ONE;
    let moving = waves.modes().iter().position(|m| *m == [1, 0, 0]).unwrap();
    c[moving] = Complex::new(0., 2.);
    let p = outer(&c);
    for (op, expected) in [
        (waves.overlap_operator(), 5.),
        (waves.kinetic_operator(), 2.),
    ] {
        let a = expectation::orbital(&ctx, &op, &c).unwrap();
        let b = expectation::density(&ctx, &op, &p).unwrap();
        assert!((a.re - expected).abs() < 1e-14 && a.im.abs() < 1e-14);
        assert!((b.re - expected).abs() < 1e-14 && b.im.abs() < 1e-14);
        assert_eq!(op.matrix(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(ctx.memory().used(), 1 << 20);
    }
    drop(waves);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn gaussian_trace_keeps_legacy_contraction_bits_past_the_reduction_tile() {
    let ctx = Ctx::new();
    let mol = xyz::parse("3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("cc-pVTZ", &mol).unwrap();
    let view = GaussianBasis::new(&ctx, &basis).unwrap();
    let n = view.dimension();
    assert!(n * n > qemicore_tensor::reduce::TILE);
    let c: Vec<_> = (0..n).map(|i| (i as f64 * 0.71).cos()).collect();
    let mut p = Matrix::square(n);
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, c[i] * c[j]);
        }
    }
    let engine = MdEngine::new();
    for kind in [
        OneElectronOperator::Overlap,
        OneElectronOperator::Dipole(Axis::Y),
        OneElectronOperator::SecondMoment(Axis::X, Axis::Y),
        OneElectronOperator::ThirdMoment(Axis::X, Axis::Y, Axis::Z),
        OneElectronOperator::FourthMoment(Axis::X, Axis::X, Axis::Y, Axis::Z),
        OneElectronOperator::CartesianMoment([5, 0, 0]),
    ] {
        let old = engine
            .one_electron(&ctx, &mol, &basis, kind, Derivative::Value)
            .unwrap();
        let current = MolecularOperator::new(view, &mol, &engine, kind)
            .matrix(&ctx)
            .unwrap();
        let mut expected = 0.;
        for mu in 0..n {
            for nu in 0..n {
                expected += p.get(mu, nu) * old.get(mu, nu);
            }
        }
        for threads in [1, 2, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    assert_eq!(
                        expectation::density_matrix(&ctx, &p, &current)
                            .unwrap()
                            .to_bits(),
                        expected.to_bits()
                    );
                });
        }
    }
}

#[test]
fn nonorthogonal_gaussian_norm_is_not_the_euclidean_coefficient_norm() {
    let ctx = Ctx::new();
    let mol = xyz::parse("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let view = GaussianBasis::new(&ctx, &basis).unwrap();
    let engine = MdEngine::new();
    let op = MolecularOperator::new(view, &mol, &engine, OneElectronOperator::Overlap);
    let matrix = op.matrix(&ctx).unwrap();
    let expected = matrix.get(0, 0) + matrix.get(0, 1) + matrix.get(1, 0) + matrix.get(1, 1);
    let actual = expectation::orbital(&ctx, &op, &[1.; 2]).unwrap();
    assert!((actual - expected).abs() < 1e-14);
    assert!((actual - 2.).abs() > 0.1);
}

#[derive(Clone, Copy)]
enum Fault {
    None,
    Nonfinite,
    Cancel,
    Refuse,
}
struct Observed {
    n: usize,
    calls: AtomicUsize,
    fault: Fault,
    units: bool,
}
impl Observed {
    fn new(n: usize, fault: Fault, units: bool) -> Self {
        Self {
            n,
            calls: AtomicUsize::new(0),
            fault,
            units,
        }
    }
}
impl OneBody for Observed {
    type Value = f64;
    fn dimension(&self) -> usize {
        self.n
    }
    fn basis_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"observed expectation", "test/1")
    }
    fn apply(&self, ctx: &Ctx, input: &[f64], output: &mut [f64]) -> Result<()> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        let workspace = if self.units {
            expectation::density_workspace_bytes::<f64>(self.n)?
        } else {
            expectation::orbital_workspace_bytes::<f64>(self.n)?
        };
        assert_eq!(ctx.memory().used(), workspace);
        if self.units {
            assert!(
                input
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v.to_bits() == f64::from(u8::from(i == call)).to_bits())
            );
        }
        output.copy_from_slice(input);
        match self.fault {
            Fault::None => {}
            Fault::Nonfinite => output[0] = f64::NAN,
            Fault::Cancel => ctx.cancel_token().cancel(),
            Fault::Refuse => {
                return Err(QError::Numeric {
                    operation: "test provider".into(),
                    message: "deliberate refusal".into(),
                });
            }
        }
        Ok(())
    }
    fn matrix(&self, _: &Ctx) -> Result<Matrix<f64>> {
        panic!("must use actions")
    }
}

#[test]
fn scratch_admission_is_exact_prevalidation_precedes_provider_work_and_releases() {
    let p = Matrix::from_col_major(2, 2, vec![1., 0., 0., 1.]).unwrap();
    for density in [false, true] {
        let op = Observed::new(2, Fault::None, density);
        let bytes = if density {
            expectation::density_workspace_bytes::<f64>(2)
        } else {
            expectation::orbital_workspace_bytes::<f64>(2)
        }
        .unwrap();
        let run = |ctx: &Ctx| {
            if density {
                expectation::density(ctx, &op, &p)
            } else {
                expectation::orbital(ctx, &op, &[1.; 2])
            }
        };
        let short = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(run(&short).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(op.calls.load(Ordering::Relaxed), 0);
        assert_eq!(short.memory().used(), 0);
        let exact = Ctx::new().with_memory_limit(bytes);
        assert_eq!(run(&exact).unwrap().to_bits(), 2_f64.to_bits());
        assert_eq!(
            op.calls.load(Ordering::Relaxed),
            if density { 2 } else { 1 }
        );
        assert_eq!(exact.memory().used(), 0);
    }
    let op = Observed::new(2, Fault::None, false);
    let empty = Ctx::new().with_memory_limit(0);
    assert_eq!(
        expectation::orbital(&empty, &op, &[f64::NAN; 2])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(op.calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        expectation::density_matrix(&empty, &p, &p)
            .unwrap()
            .to_bits(),
        2_f64.to_bits()
    );
    assert!(expectation::orbital_workspace_bytes::<Complex>(0).is_err());
    assert!(expectation::density_workspace_bytes::<Dual>(usize::MAX).is_err());
    assert!(expectation::orbital_workspace_bytes::<f64>(1_usize << (usize::BITS - 4)).is_err());
}

#[test]
fn provider_refusals_nonfinite_output_and_cancellation_release_scratch() {
    let p = Matrix::from_col_major(2, 2, vec![1., 0., 0., 1.]).unwrap();
    for fault in [Fault::Nonfinite, Fault::Cancel, Fault::Refuse] {
        for density in [false, true] {
            let ctx = Ctx::new();
            let op = Observed::new(2, fault, density);
            let result = if density {
                expectation::density(&ctx, &op, &p)
            } else {
                expectation::orbital(&ctx, &op, &[1.; 2])
            };
            assert!(result.is_err());
            assert_eq!(op.calls.load(Ordering::Relaxed), 1);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let op = Observed::new(2, Fault::None, false);
    assert!(expectation::orbital(&ctx, &op, &[1.; 2]).is_err());
    assert!(expectation::density(&ctx, &op, &p).is_err());
    assert!(expectation::density_matrix(&ctx, &p, &p).is_err());
    assert_eq!(op.calls.load(Ordering::Relaxed), 0);
}

#[test]
fn malformed_inputs_and_overflow_are_not_converted_to_finite_expectations() {
    let ctx = Ctx::new();
    let op = Dense(Matrix::from_col_major(1, 1, vec![Complex::ONE]).unwrap());
    assert!(
        expectation::matrix_element(&ctx, &op, &[Complex::new(1., f64::NAN)], &[Complex::ONE])
            .is_err()
    );
    assert!(expectation::orbital(&ctx, &op, &[]).is_err());
    let bad = Matrix::from_col_major(1, 1, vec![Complex::new(1., f64::INFINITY)]).unwrap();
    assert!(expectation::density(&ctx, &op, &bad).is_err());
    assert!(expectation::density_matrix(&ctx, &bad, &op.0).is_err());
    let dual = Dense(Matrix::from_col_major(1, 1, vec![Dual::constant(1.)]).unwrap());
    assert!(
        expectation::orbital(
            &ctx,
            &dual,
            &[Dual {
                value: 1.,
                derivative: f64::NAN
            }]
        )
        .is_err()
    );
    let large = Dense(Matrix::from_col_major(1, 1, vec![2.]).unwrap());
    assert!(expectation::matrix_element(&ctx, &large, &[f64::MAX], &[1.]).is_err());
    let p = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
    assert!(expectation::density(&ctx, &large, &p).is_err());
    assert!(expectation::density_matrix(&ctx, &p, &large.0).is_err());
    let rectangle = Matrix::from_col_major(1, 2, vec![1.; 2]).unwrap();
    assert!(expectation::density_matrix(&ctx, &p, &rectangle).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn streamed_trace_keeps_serial_order_above_a_reduction_tile() {
    let n = 1025;
    let caller = Ctx::new();
    let mut p = Matrix::zeros_budgeted(&caller, n, n).unwrap();
    for i in 0..n {
        p.set(
            i,
            i,
            match i {
                0 => 1e16,
                2 => -1e16,
                _ => 1.,
            },
        );
    }
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let op = Observed::new(n, Fault::None, true);
    assert_eq!(
        expectation::density(&ctx, &op, &p).unwrap().to_bits(),
        1022_f64.to_bits()
    );
    assert_eq!(op.calls.load(Ordering::Relaxed), n);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn multi_mebibyte_orbital_scratch_is_reserved_exactly_and_released() {
    let n = 140_000;
    let bytes = expectation::orbital_workspace_bytes::<f64>(n).unwrap();
    assert_eq!(bytes, 2 << 20);
    assert_eq!(
        expectation::density_workspace_bytes::<f64>(n).unwrap(),
        3 << 20
    );
    let caller = Ctx::new();
    caller
        .memory()
        .check((n * size_of::<f64>()) as u64)
        .unwrap();
    let mut c = vec![0.; n];
    c[0] = 2.;
    c[n - 1] = 3.;
    let op = Observed::new(n, Fault::None, false);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        expectation::orbital(&short, &op, &c).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(op.calls.load(Ordering::Relaxed), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    assert_eq!(
        expectation::orbital(&exact, &op, &c).unwrap().to_bits(),
        13_f64.to_bits()
    );
    assert_eq!(op.calls.load(Ordering::Relaxed), 1);
    assert_eq!(exact.memory().used(), 0);
}
