use super::partition_grid as partition;
use super::*;
use qemicore_tensor::dual::Dual;

fn reference(_ctx: &Ctx, atom: usize, electrons: u32, out: &mut [f64]) -> Result<()> {
    let pair = match electrons {
        0 => [0.0, 0.0],
        1 => [0.9, 0.1],
        2 => [1.4, 0.6],
        _ => return Err(invalid("unrequested reference")),
    };
    out.copy_from_slice(&if atom == 0 { pair } else { [pair[1], pair[0]] });
    Ok(())
}

#[test]
fn ionic_interpolation_reaches_the_same_fixed_point_from_different_starts() {
    let ctx = Ctx::new();
    for initial in [[1.0, 1.0], [0.6, 1.4]] {
        for mixing in [1.0, 0.5] {
            let got = partition(
                &ctx,
                &[1.0, 1.0],
                &[1.2, 0.8],
                &initial,
                &[[0, 2]; 2],
                Settings {
                    max_iterations: 500,
                    convergence: 1e-10,
                    mixing,
                },
                reference,
            )
            .unwrap();
            assert!(got.converged);
            assert!((got.populations[0] - 1.5).abs() < 1e-8);
            assert!((got.populations[1] - 0.5).abs() < 1e-8);
            assert!((got.populations.iter().sum::<f64>() - got.electrons).abs() < 1e-14);
            assert!((got.promolecule_electrons - 2.0).abs() < 1e-13);
            assert_eq!(got.unassigned_electrons.to_bits(), 0.0_f64.to_bits());
            assert!(got.residual <= 1e-10);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn cycle_limits_use_unmixed_residual_and_retain_the_actual_reference() {
    let ctx = Ctx::new();
    let got = partition(
        &ctx,
        &[1.0, 1.0],
        &[1.2, 0.8],
        &[1.0, 1.0],
        &[[0, 2]; 2],
        Settings {
            max_iterations: 1,
            mixing: 1e-9,
            ..Settings::default()
        },
        reference,
    )
    .unwrap();
    assert!(!got.converged);
    assert_eq!(got.iterations, 1);
    assert_eq!(got.reference_populations, vec![1.0, 1.0]);
    assert!((got.residual - 0.16).abs() < 1e-14);
    assert!((got.populations[0] - 1.16).abs() < 1e-14);
    let missing = partition(
        &ctx,
        &[1.0],
        &[0.2],
        &[0.0],
        &[[0, 0]],
        Settings {
            max_iterations: 2,
            ..Settings::default()
        },
        |_, _, _, v| {
            v.fill(0.0);
            Ok(())
        },
    )
    .unwrap();
    assert!(!missing.converged);
    assert_eq!(missing.unassigned_electrons.to_bits(), 0.2_f64.to_bits());
    assert_eq!(missing.populations, vec![0.0]);
}

#[test]
fn integer_endpoints_never_request_an_extra_reference_or_extrapolate() {
    let ctx = Ctx::new();
    let got = partition(
        &ctx,
        &[1.0, 1.0],
        &[0.9, 0.1],
        &[1.0],
        &[[1, 1]],
        Settings::default(),
        reference,
    )
    .unwrap();
    assert!(got.converged);
    assert_eq!(got.iterations, 1);
    assert!(
        partition(
            &ctx,
            &[1.0, 1.0],
            &[1.8, 0.2],
            &[1.0],
            &[[1, 1]],
            Settings::default(),
            reference
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    assert!(bracket(f64::from(u32::MAX), [0, u32::MAX]).is_ok());
    assert!(bracket(f64::from(u32::MAX) + 0.5, [0, u32::MAX]).is_err());
    assert!(bracket(f64::NAN, [0, 2]).is_err());
}

#[test]
fn invalid_samples_partial_callbacks_memory_and_cancellation_are_explicit() {
    let bytes = workspace_bytes(2, 2).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    partition(
        &exact,
        &[1.0, 1.0],
        &[1.2, 0.8],
        &[1.0, 1.0],
        &[[0, 2]; 2],
        Settings::default(),
        reference,
    )
    .unwrap();
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        partition(
            &short,
            &[1.0, 1.0],
            &[1.2, 0.8],
            &[1.0, 1.0],
            &[[0, 2]; 2],
            Settings::default(),
            reference
        ),
        Err(QError::MemoryExceeded { .. })
    ));
    for bad in [-0.1, f64::NAN, f64::INFINITY] {
        assert!(
            partition(
                &exact,
                &[1.0, 1.0],
                &[bad, 0.8],
                &[1.0, 1.0],
                &[[0, 2]; 2],
                Settings::default(),
                reference
            )
            .is_err()
        );
        assert!(
            partition(
                &exact,
                &[1.0, 1.0],
                &[1.2, 0.8],
                &[1.0, 1.0],
                &[[0, 2]; 2],
                Settings::default(),
                |_, _, _, v| {
                    v.fill(bad);
                    Ok(())
                }
            )
            .is_err()
        );
        assert_eq!(exact.memory().used(), 0);
    }
    assert!(
        partition(
            &exact,
            &[1.0, 1.0],
            &[1.2, 0.8],
            &[1.0, 1.0],
            &[[0, 2]; 2],
            Settings::default(),
            |_, _, _, v| {
                v[0] = 1.0;
                Ok(())
            }
        )
        .is_err()
    );
    assert!(matches!(
        partition(
            &exact,
            &[1.0, 1.0],
            &[1.2, 0.8],
            &[1.0, 1.0],
            &[[0, 2]; 2],
            Settings::default(),
            |ctx, _, _, v| {
                v.fill(1.0);
                ctx.cancel_token().cancel();
                Ok(())
            }
        ),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(exact.memory().used(), 0);
    assert!(workspace_bytes(usize::MAX, usize::MAX).is_err());
    assert!(workspace_bytes(0, 2).is_err());
    assert!(
        Settings {
            mixing: 0.0,
            ..Settings::default()
        }
        .validate()
        .is_err()
    );
}

#[test]
fn interpolation_retains_the_dual_channel() {
    let value = interpolate(
        Dual::constant(0.9),
        Dual::constant(1.4),
        Dual {
            value: 0.5,
            derivative: 1.0,
        },
    );
    assert!((value.value - 1.15).abs() < 1e-15);
    assert!((value.derivative - 0.5).abs() < 1e-15);
}
