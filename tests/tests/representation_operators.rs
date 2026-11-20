//! Native one-body contracts: covariant actions, scalar channels and resources.
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Energy, Length},
};
use qemicore_dft::basis_eval::Gaussian;
use qemicore_ints::{
    Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, operator::MolecularOperator,
};
use qemicore_mol::io::xyz;
use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
use qemicore_scf::driver::{self, ScfSettings};
use qemicore_tensor::{
    basis::Basis,
    complex::Complex,
    dense::Matrix,
    dual::Dual,
    operator::{self, OneBody},
};
use std::sync::Mutex;

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn lattice() -> Lattice {
    let s = std::f64::consts::TAU;
    Lattice::new([[s, 0., 0.], [0., s, 0.], [0., 0., s]].map(|v| v.map(Length::bohr))).unwrap()
}

#[test]
fn gaussian_matrix_and_identity_preserve_native_bits() {
    let ctx = Ctx::new();
    let mol = xyz::parse("3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("cc-pVDZ", &mol).unwrap();
    let view = GaussianBasis::new(&ctx, &basis).unwrap();
    let sampler = Gaussian::new(&ctx, &basis).unwrap();
    let expected_hash = content_hash(&basis.shells, "gaussian-basis/0.1").unwrap();
    assert_eq!(view.content_hash(&ctx).unwrap(), expected_hash);
    assert_eq!(sampler.content_hash(&ctx).unwrap(), expected_hash);
    let engine = MdEngine::new();
    for kind in [
        OneElectronOperator::Overlap,
        OneElectronOperator::Kinetic,
        OneElectronOperator::NuclearAttraction,
        OneElectronOperator::Dipole(Axis::Y),
        OneElectronOperator::CartesianMoment([2, 1, 1]),
    ] {
        let op = MolecularOperator::new(view, &mol, &engine, kind);
        let erased: &dyn OneBody<Value = f64> = &op;
        assert_eq!(erased.basis_hash(&ctx).unwrap(), expected_hash);
        let expected = engine
            .one_electron(&ctx, &mol, &basis, kind, Derivative::Value)
            .unwrap();
        assert_eq!(
            bits(erased.matrix(&ctx).unwrap().as_slice()),
            bits(expected.as_slice())
        );
        let c: Vec<_> = (0..view.dimension())
            .map(|i| (i as f64 * 0.7).cos())
            .collect();
        let reference: Vec<_> = (0..c.len())
            .map(|i| {
                c.iter()
                    .enumerate()
                    .fold(0., |sum, (j, &x)| sum + expected.get(i, j) * x)
            })
            .collect();
        for threads in [1, 2, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut y = vec![0.; c.len()];
                    erased.apply(&ctx, &c, &mut y).unwrap();
                    assert_eq!(bits(&y), bits(&reference));
                });
        }
        if kind == OneElectronOperator::Overlap {
            assert_ne!(
                bits(&reference),
                bits(&c),
                "nonorthogonal metric is not the identity"
            );
        }
    }
    let invalid = MolecularOperator::new(
        view,
        &mol,
        &engine,
        OneElectronOperator::CartesianMoment([13, 0, 0]),
    );
    assert!(invalid.matrix(&ctx).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn shared_scf_preparation_preserves_core_and_field_matrix_bits() {
    let ctx = Ctx::new();
    let mol = xyz::parse("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let engine = MdEngine::new();
    let integral = |kind| {
        engine
            .one_electron(&ctx, &mol, &basis, kind, Derivative::Value)
            .unwrap()
    };
    for field in [[0.; 3], [0.001, 0., -0.002]] {
        let mut expected = integral(OneElectronOperator::Kinetic)
            .axpy(1., &integral(OneElectronOperator::NuclearAttraction))
            .unwrap();
        for (axis, strength) in Axis::ALL.into_iter().zip(field) {
            if strength != 0. {
                expected = expected
                    .axpy(strength, &integral(OneElectronOperator::Dipole(axis)))
                    .unwrap();
            }
        }
        let prepared = driver::prepare(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings {
                electric_field: field,
                ..ScfSettings::default()
            },
            1,
        )
        .unwrap();
        assert_eq!(
            bits(prepared.overlap.as_slice()),
            bits(integral(OneElectronOperator::Overlap).as_slice())
        );
        assert_eq!(bits(prepared.h_core.as_slice()), bits(expected.as_slice()));
    }
}

#[test]
fn plane_wave_actions_are_matrix_free_and_materialization_is_explicit() {
    let ctx = Ctx::new().with_memory_limit(1 << 20);
    let waves = PlaneWaves::from_cutoff(&ctx, lattice(), Energy::hartree(0.6)).unwrap();
    assert_eq!(waves.dimension(), 7);
    let c: Vec<_> = (0..7)
        .map(|i| Complex::new(f64::from(i) * 0.2, -0.3))
        .collect();
    let mut y = vec![Complex::ZERO; 7];
    let overlap = waves.overlap_operator();
    let kinetic = waves.kinetic_operator();
    overlap.apply(&ctx, &c, &mut y).unwrap();
    assert_eq!(y, c);
    let zeros = vec![Complex::new(-0., 0.); 7];
    overlap.apply(&ctx, &zeros, &mut y).unwrap();
    assert!(y.iter().all(|z| z.re.to_bits() == (-0_f64).to_bits()));
    kinetic.apply(&ctx, &c, &mut y).unwrap();
    let mut expectation = Complex::ZERO;
    for (i, (&coefficient, &value)) in c.iter().zip(&y).enumerate() {
        let g2: i64 = waves.modes()[i].iter().map(|g| g * g).sum();
        let energy = g2 as f64 / 2.;
        assert!((value.re - coefficient.re * energy).abs() < 1e-15);
        assert!((value.im - coefficient.im * energy).abs() < 1e-15);
        expectation += coefficient.conj() * value;
    }
    assert!(expectation.re > 0. && expectation.im.abs() < 1e-15);
    for op in [&overlap as &dyn OneBody<Value = Complex>, &kinetic] {
        assert_eq!(op.matrix(&ctx).unwrap_err().code(), "MEM_EXCEEDED");
    }
    assert_eq!(ctx.memory().used(), 1 << 20);
    // Basis data belongs to ctx; the separate context budgets the new matrix.
    let plan = operator::materialization::<Complex>(7).unwrap();
    let exact = Ctx::new().with_memory_limit(plan.peak_bytes);
    for (op, is_kinetic) in [
        (&overlap as &dyn OneBody<Value = Complex>, false),
        (&kinetic, true),
    ] {
        let matrix = op.matrix(&exact).unwrap();
        for i in 0..7 {
            for j in 0..7 {
                let energy = if is_kinetic {
                    waves.kinetic_energy(i).unwrap().as_hartree()
                } else {
                    1.
                };
                assert_eq!(
                    matrix.get(i, j),
                    Complex::real(if i == j { energy } else { 0. })
                );
            }
        }
        let mut actual = vec![Complex::ZERO; 7];
        let mut expected = actual.clone();
        op.apply(&exact, &c, &mut actual).unwrap();
        operator::dense_apply(&exact, &matrix, &c, &mut expected).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(exact.memory().used(), 0);
    }
    let hash_ctx = Ctx::new();
    assert_eq!(
        overlap.basis_hash(&hash_ctx).unwrap(),
        waves.content_hash(&hash_ctx).unwrap()
    );
    assert_eq!(
        kinetic.basis_hash(&hash_ctx).unwrap(),
        waves.content_hash(&hash_ctx).unwrap()
    );
}

#[test]
fn complex_and_dual_actions_keep_all_scalar_channels() {
    let ctx = Ctx::new().with_memory_limit(0);
    let matrix = Matrix::from_col_major(
        2,
        2,
        vec![
            Complex::real(2.),
            Complex::new(1., -1.),
            Complex::new(1., 1.),
            Complex::real(3.),
        ],
    )
    .unwrap();
    let mut y = [Complex::ZERO; 2];
    operator::dense_apply(
        &ctx,
        &matrix,
        &[Complex::new(1., 2.), Complex::new(-0.3, 0.7)],
        &mut y,
    )
    .unwrap();
    for (actual, expected) in y
        .into_iter()
        .zip([Complex::new(1., 4.4), Complex::new(2.1, 3.1)])
    {
        assert!((actual.re - expected.re).abs() < 1e-14);
        assert!((actual.im - expected.im).abs() < 1e-14);
    }
    let matrix = Matrix::from_col_major(
        2,
        2,
        vec![
            Dual::variable(2.),
            Dual::constant(1.),
            Dual::constant(1.),
            Dual::constant(3.),
        ],
    )
    .unwrap();
    let c = [Dual::variable(0.7), Dual::constant(-0.2)];
    let mut y = [Dual::constant(0.); 2];
    operator::dense_apply(&ctx, &matrix, &c, &mut y).unwrap();
    assert!((y[0].derivative - 2.7).abs() < 1e-15);
    assert_eq!(y[1].derivative.to_bits(), 1_f64.to_bits());
    let real = |t: f64| {
        let m = Matrix::from_col_major(2, 2, vec![2. + t, 1., 1., 3.]).unwrap();
        let mut out = [0.; 2];
        operator::dense_apply(&ctx, &m, &[0.7 + t, -0.2], &mut out).unwrap();
        out
    };
    assert_eq!(bits(&y.map(|d| d.value)), bits(&real(0.)));
    let h = 1e-5;
    for ((d, plus), minus) in y.into_iter().zip(real(h)).zip(real(-h)) {
        assert!((d.derivative - (plus - minus) / (2. * h)).abs() < 1e-10);
    }
    operator::diagonal_apply(&ctx, &c, &mut y, |_| Ok(Dual::variable(2.))).unwrap();
    assert!((y[0].derivative - 2.7).abs() < 1e-15);
    assert_eq!(y[1].derivative.to_bits(), (-0.2_f64).to_bits());
}

struct Observed {
    inputs: Mutex<Vec<Vec<f64>>>,
    cancel: bool,
    nonfinite: bool,
}
impl OneBody for Observed {
    type Value = f64;
    fn dimension(&self) -> usize {
        3
    }
    fn basis_hash(&self, _: &Ctx) -> Result<ContentHash> {
        content_hash(&"operator fixture", "test/1")
    }
    fn apply(&self, ctx: &Ctx, input: &[f64], output: &mut [f64]) -> Result<()> {
        assert_eq!(
            ctx.memory().used(),
            operator::materialization::<f64>(3)?.peak_bytes
        );
        self.inputs.lock().unwrap().push(input.to_vec());
        output.copy_from_slice(input);
        if self.nonfinite {
            output[0] = f64::NAN;
        }
        if self.cancel {
            ctx.cancel_token().cancel();
        }
        Ok(())
    }
}

#[test]
fn materialization_reserves_whole_peak_and_uses_ordered_unit_vectors() {
    let plan = operator::materialization::<f64>(3).unwrap();
    assert_eq!(plan.matrix_bytes, 72);
    assert_eq!(plan.peak_bytes, plan.matrix_bytes + plan.scratch_bytes);
    for threads in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let op = Observed {
                    inputs: Mutex::default(),
                    cancel: false,
                    nonfinite: false,
                };
                let short = Ctx::new().with_memory_limit(plan.peak_bytes - 1);
                assert_eq!(op.matrix(&short).unwrap_err().code(), "MEM_EXCEEDED");
                assert!(op.inputs.lock().unwrap().is_empty());
                assert_eq!(short.memory().used(), 0);
                let exact = Ctx::new().with_memory_limit(plan.peak_bytes);
                let matrix = op.matrix(&exact).unwrap();
                assert_eq!(matrix.as_slice(), &[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
                assert_eq!(
                    *op.inputs.lock().unwrap(),
                    vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]]
                );
                assert_eq!(exact.memory().used(), 0);
            });
    }
    assert!(operator::materialization::<f64>(0).is_err());
    assert!(operator::materialization::<Complex>(usize::MAX).is_err());
    // This square fits usize but exceeds Vec's isize-sized allocation limit.
    assert!(operator::matrix_bytes::<f64>(1_usize << (usize::BITS / 2 - 2)).is_err());
}

#[test]
fn materialization_releases_storage_on_bad_output_and_cancellation() {
    for (cancel, nonfinite) in [(true, false), (false, true)] {
        let op = Observed {
            inputs: Mutex::default(),
            cancel,
            nonfinite,
        };
        let ctx = Ctx::new();
        assert!(op.matrix(&ctx).is_err());
        assert_eq!(op.inputs.lock().unwrap().len(), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let op = Observed {
        inputs: Mutex::default(),
        cancel: false,
        nonfinite: false,
    };
    assert!(op.matrix(&ctx).is_err());
    assert!(op.inputs.lock().unwrap().is_empty());
}

#[test]
fn actions_refuse_bad_shapes_nonfinite_channels_and_overflow() {
    let ctx = Ctx::new();
    let matrix = Matrix::from_col_major(1, 1, vec![2.]).unwrap();
    let mut output = [17.];
    assert!(operator::dense_apply(&ctx, &matrix, &[], &mut output).is_err());
    assert_eq!(bits(&output), bits(&[17.]));
    assert!(operator::dense_apply(&ctx, &matrix, &[f64::NAN], &mut output).is_err());
    assert_eq!(bits(&output), bits(&[17.]));
    let bad = Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap();
    assert!(operator::dense_apply(&ctx, &bad, &[1.], &mut output).is_err());
    assert_eq!(bits(&output), bits(&[17.]));
    assert!(operator::dense_apply(&ctx, &matrix, &[f64::MAX], &mut output).is_err());
    assert!(operator::diagonal_apply(&ctx, &[1.], &mut output, |_| Ok(f64::INFINITY)).is_err());
    let mut complex = [Complex::ZERO];
    assert!(
        operator::diagonal_apply(&ctx, &[Complex::new(1., f64::NAN)], &mut complex, |_| Ok(
            Complex::ONE
        ))
        .is_err()
    );
    let mut dual = [Dual::constant(0.)];
    assert!(
        operator::diagonal_apply(
            &ctx,
            &[Dual {
                value: 1.,
                derivative: f64::INFINITY
            }],
            &mut dual,
            |_| Ok(Dual::constant(1.))
        )
        .is_err()
    );
    ctx.cancel_token().cancel();
    assert!(operator::dense_apply(&ctx, &matrix, &[1.], &mut output).is_err());
}

#[test]
fn molecular_adapter_checks_backend_shape_and_values_before_action() {
    struct Broken(bool);
    impl IntegralEngine for Broken {
        fn name(&self) -> &'static str {
            "test-only"
        }
        fn one_electron(
            &self,
            _: &Ctx,
            _: &qemicore_mol::Molecule,
            _: &BasisSet,
            _: OneElectronOperator,
            _: Derivative,
        ) -> Result<Matrix<f64>> {
            if self.0 {
                Ok(Matrix::square(2))
            } else {
                Matrix::from_col_major(1, 1, vec![f64::NAN])
            }
        }
        fn eri_dense(
            &self,
            _: &Ctx,
            _: &BasisSet,
            _: qemicore_ints::Screening,
            _: Derivative,
        ) -> Result<Vec<f64>> {
            panic!("one-body actions must not request ERIs")
        }
    }
    let ctx = Ctx::new();
    let mol = xyz::parse("1\nhelium\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let view = GaussianBasis::new(&ctx, &basis).unwrap();
    for wrong_shape in [true, false] {
        let engine = Broken(wrong_shape);
        let op = MolecularOperator::new(view, &mol, &engine, OneElectronOperator::Overlap);
        assert!(op.matrix(&ctx).is_err());
        let mut output = [17.];
        assert!(op.apply(&ctx, &[1.], &mut output).is_err());
        assert_eq!(bits(&output), bits(&[17.]));
    }
}

#[test]
fn dense_sum_overflow_and_mid_action_cancellation_are_errors() {
    let ctx = Ctx::new();
    let matrix = Matrix::from_col_major(2, 2, vec![f64::MAX; 4]).unwrap();
    assert!(operator::dense_apply(&ctx, &matrix, &[1.; 2], &mut [0.; 2]).is_err());
    let matrix = Matrix::from_col_major(2, 1, vec![1.; 2]).unwrap();
    assert!(operator::dense_apply(&ctx, &matrix, &[1.; 2], &mut [0.; 2]).is_err());
    let mut output = [17.; 517];
    let result = operator::diagonal_apply(&ctx, &[1.; 517], &mut output, |i| {
        if i == 0 {
            ctx.cancel_token().cancel();
        }
        Ok(2.)
    });
    assert!(result.is_err());
    assert_eq!(output[0].to_bits(), 2_f64.to_bits());
    assert_eq!(output[256].to_bits(), 17_f64.to_bits());
    assert_eq!(ctx.memory().used(), 0);
}
