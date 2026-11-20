use super::*;
use qemicore_mol::{Atom, Point};

fn fixture(masses: [f64; 2]) -> (Molecule, Vibrations) {
    let mol = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0., 0., 1.4)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let mut h = Matrix::zeros(6, 6);
    for (i, j, value) in [(2, 2, 0.35), (5, 5, 0.35), (2, 5, -0.35), (5, 2, -0.35)] {
        h.set(i, j, value);
    }
    let modes = run_with_masses(&Ctx::new(), &mol, &h, &masses).unwrap();
    (mol, modes)
}

fn linear(d: &[[f64; 3]]) -> [f64; 3] {
    let z = d[1][2] - d[0][2];
    [2. * z, -z, 0.5 * z]
}

#[test]
fn analytic_ir_matches_linear_dipole_mass_phase_and_numerical_route() {
    let (mol, modes) = fixture([1., 2.]);
    let ctx = Ctx::new();
    let mut calls = 0;
    let got = infrared_response(&ctx, &mol, &modes, |_, d| {
        calls += 1;
        Ok(linear(d))
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(got.bands.evaluations, 1);
    let d = got.bands.dipole_derivatives[0].unwrap();
    let mass = (2. / 3.) * ELECTRON_MASSES_PER_U;
    assert!((d.iter().map(|v| v * v).sum::<f64>() - 5.25 / mass).abs() < 1e-14);
    let numerical = infrared(&ctx, &mol, &modes, 0.005, |_, m| {
        let z = m.atoms[1].position.z - m.atoms[0].position.z;
        Ok([2. * z, -z, 0.5 * z])
    })
    .unwrap();
    for (a, b) in d.into_iter().zip(numerical.dipole_derivatives[0].unwrap()) {
        assert!((a - b).abs() < 1e-12);
    }
    assert!((got.bands.intensities[0].unwrap() - numerical.intensities[0].unwrap()).abs() < 1e-7);
    let mut flipped = modes.clone();
    for d in flipped.normal_modes[0].displacements.iter_mut().flatten() {
        *d = -*d;
    }
    let reversed = infrared_response(&ctx, &mol, &flipped, |_, d| Ok(linear(d))).unwrap();
    assert_eq!(
        reversed.bands.dipole_derivatives[0]
            .unwrap()
            .map(f64::to_bits),
        d.map(|v| (-v).to_bits())
    );
    assert_eq!(reversed.bands.intensities, got.bands.intensities);
    let (_, heavy) = fixture([4., 8.]);
    let scaled = infrared_response(&ctx, &mol, &heavy, |_, d| Ok(linear(d))).unwrap();
    assert!(
        (4. * scaled.bands.intensities[0].unwrap() - got.bands.intensities[0].unwrap()).abs()
            < 1e-8
    );
    drop(got);
    drop(reversed);
    drop(scaled);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn analytic_ir_degenerate_subspace_intensity_is_gauge_invariant() {
    let (mol, mut modes) = fixture([1., 1.]);
    let mode = modes.normal_modes[0].clone();
    let mut x = mode.clone();
    for d in &mut x.displacements {
        *d = [d[2], 0., 0.];
    }
    let mut y = mode;
    for d in &mut y.displacements {
        *d = [0., d[2], 0.];
    }
    modes.wavenumbers = vec![1000.; 2];
    modes.normal_modes = vec![x, y];
    let response = |_: &Ctx, d: &[[f64; 3]]| Ok([2. * d[0][0] + d[1][1], -d[1][0], 0.3 * d[0][1]]);
    let ctx = Ctx::new();
    let first = infrared_response(&ctx, &mol, &modes, response).unwrap();
    let (s, c) = 0.37_f64.sin_cos();
    let original = modes.normal_modes.clone();
    for (a, d) in modes.normal_modes[0].displacements.iter_mut().enumerate() {
        *d = std::array::from_fn(|k| {
            c * original[0].displacements[a][k] + s * original[1].displacements[a][k]
        });
    }
    for (a, d) in modes.normal_modes[1].displacements.iter_mut().enumerate() {
        *d = std::array::from_fn(|k| {
            -s * original[0].displacements[a][k] + c * original[1].displacements[a][k]
        });
    }
    let rotated = infrared_response(&ctx, &mol, &modes, response).unwrap();
    let sum = |r: &InfraredResponse<'_>| r.bands.intensities.iter().flatten().sum::<f64>();
    assert!((sum(&first) - sum(&rotated)).abs() < 1e-12 * sum(&first));
}

#[test]
fn analytic_ir_skips_nonpositive_and_atomic_modes_and_retains_output_memory() {
    let (mol, mut modes) = fixture([1., 2.]);
    let required = 128 * mol.len() as u64 + 64 * modes.normal_modes.len() as u64;
    let ctx = Ctx::new().with_memory_limit(required);
    let result = infrared_response(&ctx, &mol, &modes, |_, d| Ok(linear(d))).unwrap();
    // The shared workspace deliberately does not charge sub-MiB allocations.
    assert_eq!(ctx.memory().used(), 0);
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(required - 1);
    assert_eq!(
        infrared_response(&short, &mol, &modes, |_, _| panic!("admission first"))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    // Exercise actual retained accounting without allocating a large Hessian.
    let mut large_mol = mol.clone();
    large_mol.atoms = vec![mol.atoms[0].clone(); 8192];
    let mut large_modes = modes.clone();
    large_modes.normal_modes[0]
        .displacements
        .resize(8192, [0.; 3]);
    let required = 128 * large_mol.len() as u64 + 64;
    let large_ctx = Ctx::new().with_memory_limit(required);
    let result =
        infrared_response(&large_ctx, &large_mol, &large_modes, |_, d| Ok(linear(d))).unwrap();
    assert_eq!(large_ctx.memory().used(), required);
    drop(result);
    assert_eq!(large_ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(required - 1);
    assert_eq!(
        infrared_response(&short, &large_mol, &large_modes, |_, _| panic!(
            "admission first"
        ))
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for frequency in [0., -1000.] {
        modes.wavenumbers[0] = frequency;
        let result = infrared_response(&ctx, &mol, &modes, |_, _| panic!("not a band")).unwrap();
        assert_eq!(result.bands.evaluations, 0);
        assert_eq!(result.bands.intensities, [None]);
        assert_eq!(result.bands.dipole_derivatives, [None]);
    }
    let ctx = Ctx::new();
    let atom = Molecule::new(
        vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        1,
    )
    .unwrap();
    let modes = run(&ctx, &atom, &Matrix::zeros(3, 3)).unwrap();
    let result = infrared_response(&ctx, &atom, &modes, |_, _| panic!("no modes")).unwrap();
    assert!(result.bands.intensities.is_empty());
    assert_eq!(result.bands.evaluations, 0);
}

#[test]
fn analytic_ir_validation_callback_failures_and_cancellation_release_storage() {
    let (mol, modes) = fixture([1., 2.]);
    let ctx = Ctx::new();
    for case in 0..6 {
        let mut bad = modes.clone();
        match case {
            0 => bad.wavenumbers[0] = f64::NAN,
            1 => bad.normal_modes.clear(),
            2 => bad.normal_modes[0].reduced_mass = 0.,
            3 => bad.normal_modes[0].displacements[0][0] = f64::INFINITY,
            4 => bad.normal_modes[0].displacements.clear(),
            _ => bad.normal_modes[0].reduced_mass = f64::NAN,
        }
        assert!(infrared_response(&ctx, &mol, &bad, |_, _| panic!("validate first")).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert_eq!(
            infrared_response(&ctx, &mol, &modes, |_, _| Ok([bad; 3]))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let error = infrared_response(&ctx, &mol, &modes, |_, _| {
        Err(QError::Unsupported {
            what: "oracle".into(),
            hint: None,
        })
    })
    .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert_eq!(ctx.memory().used(), 0);
    let error = infrared_response(&ctx, &mol, &modes, |c, _| {
        c.cancel_token().cancel();
        Ok([0.; 3])
    })
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        infrared_response(&ctx, &mol, &modes, |_, _| panic!("already cancelled"))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
