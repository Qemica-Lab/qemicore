use super::*;
use qemicore_mol::{Atom, Point};

/// Pairwise Morse surface with exact gradients; its reference geometry is
/// not a minimum, but every quantity tested here is a property of the
/// matrix, not of stationarity.
fn morse(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
    let n = mol.atoms.len();
    let mut e = 0.0;
    let mut g = vec![[0.0; 3]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let zz = f64::from(mol.atoms[i].z + mol.atoms[j].z);
            let (d, a, re) = (0.05 + 0.01 * zz, 1.0, 1.2 + 0.08 * zz);
            let (p, q) = (mol.atoms[i].position, mol.atoms[j].position);
            let v = [q.x - p.x, q.y - p.y, q.z - p.z];
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let x = (-a * (r - re)).exp();
            e += d * (1.0 - x).powi(2);
            let de = 2.0 * d * a * x * (1.0 - x) / r;
            for k in 0..3 {
                g[j][k] += de * v[k];
                g[i][k] -= de * v[k];
            }
        }
    }
    (e, g)
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(1.43, 1.11, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(-1.43, 1.11, 0.0)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn ammonia() -> Molecule {
    let (r, h) = (1.77, 0.68);
    let a = std::f64::consts::TAU / 3.0;
    let mut atoms = vec![Atom::new("N", Point::bohr(0.0, 0.0, 0.0)).unwrap()];
    for k in 0..3 {
        let t = a * f64::from(k);
        atoms.push(Atom::new("H", Point::bohr(r * t.cos(), r * t.sin(), -h)).unwrap());
    }
    Molecule::new(atoms, 0, 1).unwrap()
}

/// Deterministic symmetric perturbation with entries in `[-scale, scale]`.
fn perturbation(n: usize, scale: f64, seed: u64) -> Matrix<f64> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1u64 << 53) as f64).mul_add(2.0, -1.0)
    };
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let v = scale * next();
            m.set(i, j, v);
            m.set(j, i, v);
        }
    }
    m
}

fn add(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    a.axpy(1.0, b).unwrap()
}

fn abs(a: &Matrix<f64>) -> Matrix<f64> {
    let mut out = a.clone();
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out.set(i, j, a.get(i, j).abs());
        }
    }
    out
}

/// The first-order shift reproduces the exact frequency change of a small
/// symmetric perturbation, and the element-wise bound contains it.
#[test]
fn first_order_shift_and_bound_match_the_exact_change() {
    let ctx = Ctx::new();
    let mol = water();
    let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
        .unwrap()
        .matrix;
    let dh = perturbation(9, 2e-5, 7);
    let error = HessianError {
        shift: Some(dh.clone()),
        bound: Some(abs(&dh)),
        sigma: None,
    };
    let result = run(&ctx, &mol, &h, None, &error).unwrap();
    let moved = crate::vibrations::run(&ctx, &mol, &add(&h, &dh)).unwrap();
    for (k, m) in result.modes.iter().enumerate() {
        let exact = moved.wavenumbers[k] - m.wavenumber;
        let predicted = m.shift.unwrap();
        assert!(
            (predicted - exact).abs() < 0.02 * exact.abs() + 1e-3,
            "mode {k}: predicted {predicted:.5} exact {exact:.5} cm-1"
        );
        assert!(m.bound.unwrap() >= exact.abs(), "mode {k} bound too small");
        assert!(m.sign_resolved && m.cluster == 1);
    }
}

/// Under independent element noise the predicted σ matches the empirical
/// spread of many perturbed analyses.
#[test]
fn independent_sigma_matches_a_sampled_spread() {
    let ctx = Ctx::new();
    let mol = water();
    let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
        .unwrap()
        .matrix;
    let s = 1e-5;
    let mut sigma = Matrix::zeros(9, 9);
    for i in 0..9 {
        for j in 0..9 {
            sigma.set(i, j, s);
        }
    }
    let error = HessianError {
        sigma: Some(sigma),
        ..HessianError::default()
    };
    let result = run(&ctx, &mol, &h, None, &error).unwrap();
    let samples = 400;
    let mut sums = [0.0_f64; 3];
    for seed in 0..samples {
        // Uniform on [-a, a] has σ = a/√3.
        let dh = perturbation(9, s * 3.0_f64.sqrt(), 1000 + seed);
        let moved = crate::vibrations::run(&ctx, &mol, &add(&h, &dh)).unwrap();
        for (k, sum) in sums.iter_mut().enumerate() {
            *sum += (moved.wavenumbers[k] - result.modes[k].wavenumber).powi(2);
        }
    }
    for (k, sum) in sums.iter().enumerate() {
        let empirical = (sum / samples as f64).sqrt();
        let predicted = result.modes[k].sigma.unwrap();
        assert!(
            (empirical / predicted - 1.0).abs() < 0.15,
            "mode {k}: empirical {empirical:.4} predicted {predicted:.4} cm-1"
        );
    }
}

/// A degenerate pair is perturbed inside its level: the sorted predicted
/// shifts match the sorted exact ones, which no per-mode formula does.
#[test]
fn degenerate_levels_use_degenerate_perturbation_theory() {
    let ctx = Ctx::new();
    let mol = ammonia();
    let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
        .unwrap()
        .matrix;
    let dh = perturbation(12, 1e-5, 99);
    let error = HessianError {
        shift: Some(dh.clone()),
        bound: Some(abs(&dh)),
        sigma: None,
    };
    let result = run(&ctx, &mol, &h, None, &error).unwrap();
    let moved = crate::vibrations::run(&ctx, &mol, &add(&h, &dh)).unwrap();
    let paired: Vec<usize> = (0..result.modes.len())
        .filter(|&k| result.modes[k].cluster == 2)
        .collect();
    assert_eq!(paired.len(), 4, "two degenerate e pairs expected");
    for k in paired {
        let exact = moved.wavenumbers[k] - result.modes[k].wavenumber;
        let predicted = result.modes[k].shift.unwrap();
        assert!(
            (predicted - exact).abs() < 0.05 * exact.abs() + 2e-3,
            "mode {k}: predicted {predicted:.5} exact {exact:.5}"
        );
        assert!(result.modes[k].bound.unwrap() >= exact.abs());
    }
}

/// A near-zero mode whose error interval straddles zero is flagged, given a
/// finite half-width, and its thermal contribution is evaluated at the
/// interval ends.
#[test]
fn an_unresolved_soft_mode_is_flagged_not_differentiated() {
    let m = ModeUncertainty {
        wavenumber: 5.0,
        eigenvalue: (5.0 / WAVENUMBERS_PER_HARTREE).powi(2),
        shift: None,
        bound: Some(20.0),
        sigma: None,
        interval: [-19.4, 20.6],
        sign_resolved: false,
        cluster: 1,
    };
    let stiff = ModeUncertainty {
        wavenumber: 1500.0,
        eigenvalue: (1500.0 / WAVENUMBERS_PER_HARTREE).powi(2),
        shift: None,
        bound: Some(1.0),
        sigma: None,
        interval: [1499.0, 1501.0],
        sign_resolved: true,
        cluster: 1,
    };
    let c = Conditions::default();
    let out = propagate(&[m, stiff], &c).unwrap();
    assert_eq!(out.unresolved_modes, vec![0]);
    let b = out.zero_point_energy.bound.unwrap();
    // ZPE: soft mode spread is max(|0 - 2.5|, |12.5 - 2.5|) = 10 cm-1 of
    // ν/2, i.e. 10 cm-1; the stiff one adds 0.5 cm-1.
    let expected = (10.0 + 0.5) / WAVENUMBERS_PER_HARTREE;
    assert!((b - expected).abs() < 1e-12, "{b} vs {expected}");
    assert!(out.entropy.bound.unwrap().is_finite());
}

/// The closed-form sensitivities agree with central differences of the real
/// thermochemistry routine, for harmonic and quasi-RRHO entropy and with
/// independent scales — which also pins the two constants copied from
/// `thermo`.
#[test]
fn derivatives_match_finite_differences_of_thermo() {
    let ctx = Ctx::new();
    let mol = water();
    let group = qemicore_mol::symmetry::detect(&mol).unwrap().group;
    let base = [80.0, 1650.0, 3700.0];
    let conditions = [
        Conditions::default(),
        Conditions {
            entropy_model: EntropyModel::QuasiRrho,
            temperature: 350.0,
            ..Conditions::default()
        },
        Conditions {
            frequency_scale: 0.95,
            zpe_scale: Some(0.97),
            thermal_scale: Some(0.99),
            entropy_scale: Some(0.9),
            entropy_model: EntropyModel::QuasiRrho,
            ..Conditions::default()
        },
        // Li et al.'s enthalpy interpolation changes ∂H/∂ν of soft modes;
        // ignoring it would mis-propagate H and G.
        Conditions {
            enthalpy_model: crate::thermo::EnthalpyModel::HeadGordon,
            entropy_model: EntropyModel::QuasiRrho,
            zpe_scale: Some(0.97),
            thermal_scale: Some(0.9),
            ..Conditions::default()
        },
        Conditions {
            enthalpy_model: crate::thermo::EnthalpyModel::HeadGordonUndampedZpe,
            frequency_scale: 0.96,
            ..Conditions::default()
        },
    ];
    for c in conditions {
        let thermo = |w: &[f64]| crate::thermo::run(&ctx, &mol, group, w, 1, c).unwrap();
        for k in 0..3 {
            let step = 1e-3 * base[k];
            let mut plus = base;
            let mut minus = base;
            plus[k] += step;
            minus[k] -= step;
            let (tp, tm) = (thermo(&plus), thermo(&minus));
            let fd = |a: f64, b: f64| (a - b) / (2.0 * step);
            let d = sensitivity(base[k], &c);
            for (name, analytic, numeric) in [
                (
                    "zpe",
                    d.zero_point_energy,
                    fd(tp.zero_point_energy, tm.zero_point_energy),
                ),
                ("H", d.enthalpy, fd(tp.enthalpy, tm.enthalpy)),
                (
                    "S",
                    d.entropy,
                    fd(tp.entropy.vibrational, tm.entropy.vibrational),
                ),
                ("G", d.gibbs, fd(tp.gibbs, tm.gibbs)),
            ] {
                assert!(
                    (analytic - numeric).abs() <= 1e-5 * numeric.abs() + 1e-15,
                    "{name} mode {k} {c:?}: {analytic:e} vs {numeric:e}"
                );
            }
            // The contribution functions reproduce thermo's sums too.
            let total: f64 = base.iter().map(|w| contributions(*w, &c)[3]).sum();
            assert!((total - thermo(&base).entropy.vibrational).abs() < 1e-14);
            // ...and the energy they put into H, which the unresolved-mode
            // path of `propagate` evaluates instead of differentiating.
            let energy = |w: f64| {
                let [_, u, z, _] = contributions(w, &c);
                z + u
            };
            let fd_h = (energy(base[k] + step) - energy(base[k] - step)) / (2.0 * step);
            assert!(
                (fd_h - d.enthalpy).abs() <= 1e-5 * d.enthalpy.abs() + 1e-15,
                "contributions H mode {k} {c:?}: {fd_h:e} vs {:e}",
                d.enthalpy
            );
        }
    }
}

/// The finite-difference error model (asymmetry + gradient noise, with the
/// Richardson pair as truncation bound) brackets the actual frequency error
/// of a coarse-step Hessian without being wildly pessimistic.
#[test]
fn the_finite_difference_model_brackets_the_actual_error() {
    let ctx = Ctx::new();
    let mol = water();
    let step = 2e-2;
    let coarse =
        crate::hessian::diagnostics::build_diagnosed(&ctx, &mol, step, |_, m| Ok(morse(m)))
            .unwrap();
    let exact = crate::hessian::build(&ctx, &mol, 1e-4, |_, m| Ok(morse(m))).unwrap();
    let all: Vec<usize> = (0..9).collect();
    let refined =
        crate::hessian::richardson::refine(&ctx, &mol, step, &coarse.raw, &all, |_, m| {
            Ok(morse(m))
        })
        .unwrap();
    let error = HessianError::finite_difference(
        &coarse.raw,
        FiniteDifferenceNoise {
            step,
            gradient_noise: Some(1e-10),
            pair: Some((&refined.columns, &refined.pair_difference)),
            refined: false,
        },
    )
    .unwrap();
    let result = run(&ctx, &mol, &coarse.hessian.matrix, None, &error).unwrap();
    let truth = crate::vibrations::run(&ctx, &mol, &exact.matrix).unwrap();
    for (k, m) in result.modes.iter().enumerate() {
        let actual = (m.wavenumber - truth.wavenumbers[k]).abs();
        let bound = m.bound.unwrap();
        assert!(
            actual <= bound,
            "mode {k}: actual {actual:.4} bound {bound:.4}"
        );
        assert!(
            bound <= 30.0 * actual.max(1e-3),
            "mode {k}: bound {bound:.4} vs {actual:.4}"
        );
    }
}

/// The refinement ranking puts the coordinates that dominate a target mode
/// first, and the stopping rule reads the bars.
#[test]
fn refinement_priority_names_the_dominant_columns() {
    let ctx = Ctx::new();
    let mol = water();
    let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
        .unwrap()
        .matrix;
    let mut b = Matrix::zeros(9, 9);
    for i in 0..9 {
        for j in 0..9 {
            b.set(i, j, 1e-6);
        }
    }
    let error = HessianError {
        bound: Some(b),
        ..HessianError::default()
    };
    let ranked = refinement_priority(&ctx, &mol, &h, None, &error, &[0]).unwrap();
    assert_eq!(ranked.len(), 9);
    assert!(ranked.windows(2).all(|w| w[0].reduction >= w[1].reduction));
    // Hydrogen coordinates dominate every mode of water in mass-weighted
    // coordinates.
    assert!(ranked[0].column >= 3, "top column {}", ranked[0].column);
    assert!(ranked.iter().all(|c| c.dominant_mode == 0));
    let result = run(&ctx, &mol, &h, None, &error).unwrap();
    let widest = result
        .modes
        .iter()
        .map(|m| m.bound.unwrap())
        .fold(0.0, f64::max);
    assert!(meets_tolerance(&result.modes, &[0, 1, 2], widest));
    assert!(!meets_tolerance(&result.modes, &[0, 1, 2], 0.5 * widest));
}

#[test]
fn malformed_error_models_are_refused() {
    let ctx = Ctx::new();
    let mol = water();
    let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
        .unwrap()
        .matrix;
    assert!(run(&ctx, &mol, &h, None, &HessianError::default()).is_err());
    let negative = HessianError {
        bound: Some(perturbation(9, 1.0, 3)),
        ..HessianError::default()
    };
    assert!(run(&ctx, &mol, &h, None, &negative).is_err());
    assert!(HessianError::from_column_bounds(&[1.0, -1.0]).is_err());
    let cols = HessianError::from_column_bounds(&[1.0, 3.0]).unwrap();
    assert!((cols.bound.unwrap().get(0, 1) - 2.0).abs() < 1e-15);
}

/// Harmonic springs between every atom pair: gradients exactly linear in the
/// coordinates, so central differences carry no truncation and only the
/// injected gradient noise remains.
fn springs(mol: &Molecule) -> Vec<[f64; 3]> {
    let n = mol.atoms.len();
    let mut g = vec![[0.0; 3]; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let k = 0.1 + 0.05 * (i + 2 * j) as f64;
            let (p, q) = (mol.atoms[i].position, mol.atoms[j].position);
            let v = [q.x - p.x, q.y - p.y, q.z - p.z];
            for c in 0..3 {
                g[j][c] += k * v[c];
                g[i][c] -= k * v[c];
            }
        }
    }
    g
}

/// The gradient-noise term of the finite-difference model matches the
/// sampled spread of Hessians built from noisy gradients: diagonal elements
/// (one route), off-diagonal ones (two averaged routes), and on a
/// Richardson-refined Hessian the refined/refined, refined/unrefined and
/// refined-diagonal elements (half-step noise doubled, `√65/3`).
#[test]
fn gradient_noise_term_matches_sampled_finite_difference_noise() {
    use std::cell::Cell;
    let ctx = Ctx::new();
    let mol = water();
    let (step, eps) = (1e-2, 1e-6);
    let state = Cell::new(12_345_u64);
    let noisy = |_: &Ctx, m: &Molecule| {
        let mut g = springs(m);
        for c in g.iter_mut().flatten() {
            let s = state
                .get()
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state.set(s);
            // Uniform on [-a, a] has σ = a/√3.
            let u = ((s >> 11) as f64 / (1u64 << 53) as f64).mul_add(2.0, -1.0);
            *c += eps * 3.0_f64.sqrt() * u;
        }
        Ok((0.0, g))
    };
    let exact = |_: &Ctx, m: &Molecule| Ok((0.0, springs(m)));
    let columns = [3, 4, 5, 6];
    let clean = crate::hessian::diagnostics::build_diagnosed(&ctx, &mol, step, exact).unwrap();
    let clean_refined =
        crate::hessian::richardson::refine(&ctx, &mol, step, &clean.raw, &columns, exact).unwrap();
    let model = |refined: bool| {
        let raw = if refined {
            &clean_refined.raw
        } else {
            &clean.raw
        };
        HessianError::finite_difference(
            raw,
            FiniteDifferenceNoise {
                step,
                gradient_noise: Some(eps),
                pair: refined.then_some((&columns[..], &clean_refined.pair_difference)),
                refined,
            },
        )
        .unwrap()
        .sigma
        .unwrap()
    };
    let (plain_model, refined_model) = (model(false), model(true));
    let samples = 400;
    let mut plain_sq: Matrix<f64> = Matrix::zeros(9, 9);
    let mut refined_sq: Matrix<f64> = Matrix::zeros(9, 9);
    for _ in 0..samples {
        let built = crate::hessian::diagnostics::build_diagnosed(&ctx, &mol, step, noisy).unwrap();
        let refined =
            crate::hessian::richardson::refine(&ctx, &mol, step, &built.raw, &columns, noisy)
                .unwrap();
        for i in 0..9 {
            for j in 0..9 {
                let d = built.hessian.matrix.get(i, j) - clean.hessian.matrix.get(i, j);
                plain_sq.set(i, j, plain_sq.get(i, j) + d * d);
                let d = refined.hessian.matrix.get(i, j) - clean_refined.hessian.matrix.get(i, j);
                refined_sq.set(i, j, refined_sq.get(i, j) + d * d);
            }
        }
    }
    // (i, j) pairs: unrefined diagonal and off-diagonal, refined diagonal,
    // refined/refined, refined/unrefined.
    for (sq, predicted, pairs) in [
        (&plain_sq, &plain_model, &[(0, 0), (0, 1), (2, 7)][..]),
        (
            &refined_sq,
            &refined_model,
            &[(0, 0), (0, 1), (4, 4), (3, 5), (4, 6), (4, 1), (0, 6)][..],
        ),
    ] {
        for &(i, j) in pairs {
            let empirical = (sq.get(i, j) / f64::from(samples)).sqrt();
            let p = predicted.get(i, j);
            assert!(
                (empirical / p - 1.0).abs() < 0.15,
                "({i},{j}): sampled {empirical:.4e} predicted {p:.4e}"
            );
        }
    }
}

/// The ranking's reduction for a lone target mode is exactly what zeroing
/// that column's error does to the mode's reported bar, under the bound model
/// and under the standard-deviation model alike.
#[test]
fn refinement_reduction_equals_the_bar_change_of_removing_the_column() {
    let ctx = Ctx::new();
    let mol = water();
    let h = crate::hessian::build(&ctx, &mol, 1e-3, |_, m| Ok(morse(m)))
        .unwrap()
        .matrix;
    let magnitude = abs(&perturbation(9, 1e-6, 11));
    let without = |c: usize| {
        let mut m = magnitude.clone();
        for i in 0..9 {
            m.set(c, i, 0.0);
            m.set(i, c, 0.0);
        }
        m
    };
    for use_bound in [true, false] {
        let model = |m: Matrix<f64>| {
            if use_bound {
                HessianError {
                    bound: Some(m),
                    ..HessianError::default()
                }
            } else {
                HessianError {
                    sigma: Some(m),
                    ..HessianError::default()
                }
            }
        };
        let bar = |m: &ModeUncertainty| if use_bound { m.bound } else { m.sigma }.unwrap();
        let base = run(&ctx, &mol, &h, None, &model(magnitude.clone())).unwrap();
        for k in 0..3 {
            assert_eq!(base.modes[k].cluster, 1);
            let ranked =
                refinement_priority(&ctx, &mol, &h, None, &model(magnitude.clone()), &[k]).unwrap();
            for entry in ranked.iter().take(4) {
                let after = run(&ctx, &mol, &h, None, &model(without(entry.column))).unwrap();
                let actual = bar(&base.modes[k]) - bar(&after.modes[k]);
                assert!(
                    (entry.reduction - actual).abs() <= 1e-9 * actual.abs().max(1e-6),
                    "bound {use_bound} mode {k} column {}: ranked {:.6e} actual {actual:.6e}",
                    entry.column,
                    entry.reduction
                );
            }
        }
    }
}
