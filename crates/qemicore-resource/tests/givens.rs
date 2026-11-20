//! Gates declared before execution: reconstruction/projector bounds + 2e-12,
//! 64-bit vector error < 2e-12, exact angle registers and repeated fingerprints.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_resource::encoding::givens;
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn replay(n: usize, angles: &[givens::Rotation], bits: u32) -> Vec<f64> {
    let mut vector = vec![0.0; n];
    vector[0] = 1.0;
    for (i, rotation) in angles.iter().enumerate() {
        let slots = (1_u128 << bits) as f64;
        let angle = std::f64::consts::TAU * (rotation.numerator as f64 / slots);
        assert_eq!(angle.to_bits(), rotation.encoded_angle.to_bits());
        let mut plane = Matrix::identity(n);
        plane.set(i, i, angle.cos());
        plane.set(i + 1, i + 1, angle.cos());
        plane.set(i, i + 1, -angle.sin());
        plane.set(i + 1, i, angle.sin());
        vector = (0..n)
            .map(|p| (0..n).map(|q| plane.get(p, q) * vector[q]).sum())
            .collect();
    }
    vector
}

#[test]
fn angle_registers_replay_orbitals_and_bound_projector_spectra() {
    let ctx = Ctx::new();
    for orbital in [
        vec![1.0],
        vec![0.6, -0.8],
        vec![0.1, -0.4, 0.2, 0.7],
        vec![0.0, 0.0, -1.0],
    ] {
        for bits in [3, 4, 8, 16, 32, 64] {
            let p = givens::prepare(&ctx, &orbital, bits).unwrap();
            let actual = replay(orbital.len(), p.rotations(), bits);
            let distance = actual
                .iter()
                .zip(p.ideal())
                .fold(0.0_f64, |d, (x, y)| d.hypot(x - y));
            assert!(distance <= p.vector_bound() + 2e-12);
            assert!(p.reconstruction_residual() < 2e-12);
            for (x, y) in actual.iter().zip(p.encoded()) {
                assert!((x - y).abs() < 2e-12);
            }
            let mut difference = Matrix::zeros(orbital.len(), orbital.len());
            for i in 0..orbital.len() {
                for j in 0..orbital.len() {
                    difference.set(i, j, actual[i] * actual[j] - p.ideal()[i] * p.ideal()[j]);
                }
            }
            for value in eigh(&ctx, &difference).unwrap().0 {
                assert!(value.abs() <= p.projector_bound() + 2e-12);
            }
            if bits == 64 {
                assert!(distance < 2e-12);
            }
            for r in p.rotations() {
                assert!(r.numerator.abs() <= 1_i128 << (bits - 1));
            }
        }
    }
}

#[test]
fn normalization_handles_extreme_scales_and_sign_gauges() {
    let ctx = Ctx::new();
    let reference = givens::prepare(&ctx, &[0.125, -0.25, 0.5], 12).unwrap();
    for orbital in [
        vec![-0.125, 0.25, -0.5],
        vec![0.25, -0.5, 1.0],
        vec![f64::MAX / 4.0, -f64::MAX / 2.0, f64::MAX],
    ] {
        let p = givens::prepare(&ctx, &orbital, 12).unwrap();
        assert_eq!(p.rotations(), reference.rotations());
        assert_eq!(p.encoded(), reference.encoded());
    }
    let tiny = givens::prepare(&ctx, &[f64::from_bits(1), 0.0], 64).unwrap();
    assert_eq!(tiny.ideal(), &[1.0, 0.0]);
    assert_eq!(tiny.encoded(), &[1.0, 0.0]);
    let negative_zero = givens::prepare(&ctx, &[-0.0, -1.0, 0.0], 64).unwrap();
    let positive_zero = givens::prepare(&ctx, &[0.0, 1.0, -0.0], 64).unwrap();
    assert_eq!(negative_zero.rotations(), positive_zero.rotations());
}

#[test]
fn precision_reduces_the_envelope_and_repeats_identical_bits() {
    let ctx = Ctx::new();
    let input = [0.17, -0.31, 0.73, -0.2];
    let coarse = givens::prepare(&ctx, &input, 3).unwrap();
    let fine = givens::prepare(&ctx, &input, 20).unwrap();
    assert!(coarse.vector_bound() > 0.01);
    assert!(fine.vector_bound() < 1e-5);
    for bits in [3, 8, 20, 64] {
        let a = givens::prepare(&ctx, &input, bits).unwrap();
        let b = givens::prepare(&ctx, &input, bits).unwrap();
        assert_eq!(a.rotations(), b.rotations());
        assert_eq!(a.vector_bound().to_bits(), b.vector_bound().to_bits());
        println!(
            "GIVENS_FINGERPRINT {bits} {:?} {:?} {}",
            a.rotations()
                .iter()
                .map(|r| r.numerator)
                .collect::<Vec<_>>(),
            a.encoded().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            a.vector_bound().to_bits()
        );
    }
}

#[test]
fn invalid_input_cancellation_and_retained_memory_are_enforced() {
    let ctx = Ctx::new();
    for orbital in [vec![], vec![0.0, 0.0], vec![f64::INFINITY], vec![f64::NAN]] {
        assert!(matches!(
            givens::prepare(&ctx, &orbital, 8),
            Err(QError::InvalidInput { .. })
        ));
    }
    for bits in [0, 2, 65, u32::MAX] {
        assert!(matches!(
            givens::prepare(&ctx, &[1.0], bits),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert!(givens::workspace_bytes(usize::MAX).is_err());
    let n = 32_768;
    let bytes = givens::workspace_bytes(n).unwrap();
    let input = vec![1.0; n];
    let exact = Ctx::new().with_memory_limit(bytes);
    let p = givens::prepare(&exact, &input, 8).unwrap();
    assert_eq!(exact.memory().used(), bytes / 2);
    drop(p);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        givens::prepare(&short, &input, 8),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        givens::prepare(&cancelled, &input, 8),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}
