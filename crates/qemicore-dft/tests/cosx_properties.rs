//! The identities a seminumerical exchange has to satisfy whatever its grid:
//! the energy and the matrix belong together, the matrix has the symmetry of
//! its density, the fitted collocation reproduces the overlap, a translated
//! molecule gives the same numbers, and nothing depends on the thread count.

mod cosx_support;

use cosx_support::{System, molecule, water, water_cation};
use qemicore_common::ctx::Ctx;
use qemicore_dft::cosx::{Cosx, Fitting, GridLevel, Settings, Symmetry, diagnostics};
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_scf::fock::Density;
use qemicore_tensor::dense::Matrix;

fn settings(level: u8, fitting: Fitting, screening: PairScreening) -> Settings {
    Settings {
        level: GridLevel::new(level).expect("level"),
        fitting,
        screening,
    }
}

fn pseudo_random(n: usize, seed: u64) -> Matrix<f64> {
    let mut state = seed;
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            m.set(i, j, ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
        }
    }
    m
}

fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            acc += a.get(i, j) * b.get(i, j);
        }
    }
    acc
}

fn bits(m: &Matrix<f64>) -> Vec<u64> {
    m.as_slice().iter().map(|v| v.to_bits()).collect()
}

/// **The exchange matrix is the derivative of the exchange energy.**
///
/// The energy is quadratic in the density, so a central difference along any
/// symmetric direction is exact up to rounding: `E(P+hδ) − E(P−hδ)` must be
/// `2h · (−½ tr δK(P))` for a closed shell and `2h · (−tr δK(P_α))` for one
/// spin channel. Fitted and unfitted — the fitted case is the one a
/// one-index fit would fail.
#[test]
fn the_exchange_energy_is_consistent_with_the_matrix() {
    let ctx = Ctx::new();
    let system = System::new(water_cation(), "6-31G");
    let n = system.basis.n_functions();
    let r = pseudo_random(n, 7);
    let p = r.axpy(1.0, &r.transpose()).expect("axpy");
    let s = pseudo_random(n, 13);
    let beta = s.axpy(1.0, &s.transpose()).expect("axpy");
    let d = pseudo_random(n, 29);
    let delta = d.axpy(1.0, &d.transpose()).expect("axpy");
    let h = 1e-3;
    let plus = p.axpy(h, &delta).expect("axpy");
    let minus = p.axpy(-h, &delta).expect("axpy");

    for fitting in [Fitting::None, Fitting::Overlap] {
        let cosx = Cosx::new(
            &ctx,
            &system.mol,
            &system.basis,
            settings(1, fitting, PairScreening::Unscreened),
        )
        .expect("cosx");
        let k = cosx.exchange(&ctx, &p).expect("K");

        let energy = |density: &Matrix<f64>| {
            cosx.exchange_energy(&ctx, &Density::Restricted(density))
                .expect("energy")
        };
        let finite = energy(&plus) - energy(&minus);
        let analytic = 2.0 * h * (-0.5 * trace(&delta, &k));
        assert!(analytic.abs() > 1e-4, "trivial direction");
        assert!(
            (finite - analytic).abs() < 1e-10 * analytic.abs().max(1.0),
            "{fitting:?}, restricted: finite difference {finite:.12e} against {analytic:.12e}"
        );

        let spin = |alpha: &Matrix<f64>| {
            cosx.exchange_energy(&ctx, &Density::Unrestricted { alpha, beta: &beta })
                .expect("energy")
        };
        let finite = spin(&plus) - spin(&minus);
        let analytic = 2.0 * h * (-trace(&delta, &k));
        assert!(
            (finite - analytic).abs() < 1e-10 * analytic.abs().max(1.0),
            "{fitting:?}, unrestricted: finite difference {finite:.12e} against {analytic:.12e}"
        );
    }
}

/// **The matrix has the symmetry of its density**, and `K(P)ᵀ = K(Pᵀ)`.
///
/// Symmetric in, symmetric out, to the bit; antisymmetric in, antisymmetric
/// out, to the bit; a general density and its transpose give transposed
/// matrices; the map is linear; and two densities in one build are the two
/// single builds bit for bit.
#[test]
fn the_exchange_has_the_symmetry_of_its_density() {
    let ctx = Ctx::new();
    let system = System::new(water(), "6-31G");
    let n = system.basis.n_functions();
    let r = pseudo_random(n, 3);
    let symmetric = r.axpy(1.0, &r.transpose()).expect("axpy");
    let antisymmetric = r.axpy(-1.0, &r.transpose()).expect("axpy");
    let general = pseudo_random(n, 17);

    for fitting in [Fitting::None, Fitting::Overlap] {
        let cosx = Cosx::new(
            &ctx,
            &system.mol,
            &system.basis,
            settings(1, fitting, PairScreening::Unscreened),
        )
        .expect("cosx");

        let k = cosx.exchange(&ctx, &symmetric).expect("K");
        assert!(k.max_abs() > 0.1, "trivial fixture");
        assert_eq!(
            bits(&k),
            bits(&k.transpose()),
            "{fitting:?}: K is not symmetric"
        );
        let through_general = cosx.exchange_general(&ctx, &symmetric).expect("K");
        assert!(
            k.axpy(-1.0, &through_general).expect("axpy").max_abs() < 1e-12,
            "{fitting:?}: the general path disagrees with the symmetric one"
        );

        let ka = cosx.exchange_general(&ctx, &antisymmetric).expect("K");
        assert!(ka.max_abs() > 1e-3, "trivial fixture");
        for i in 0..n {
            for j in 0..n {
                // Exact equality of values: the diagonal is a signed zero.
                assert!(
                    (ka.get(i, j) + ka.get(j, i)).abs() <= 0.0,
                    "{fitting:?}: K(P) is not antisymmetric at ({i},{j})"
                );
            }
        }

        let kg = cosx.exchange_general(&ctx, &general).expect("K");
        let kt = cosx
            .exchange_general(&ctx, &general.transpose())
            .expect("K");
        assert!(
            kg.transpose().axpy(-1.0, &kt).expect("axpy").max_abs() < 1e-12,
            "{fitting:?}: K(P)ᵀ ≠ K(Pᵀ)"
        );

        let combined = symmetric.axpy(0.37, &general).expect("axpy");
        let k_combined = cosx.exchange_general(&ctx, &combined).expect("K");
        let expected = through_general.axpy(0.37, &kg).expect("axpy");
        assert!(
            k_combined.axpy(-1.0, &expected).expect("axpy").max_abs() < 1e-11,
            "{fitting:?}: the exchange is not linear"
        );

        let other = pseudo_random(n, 41);
        let other = other.axpy(1.0, &other.transpose()).expect("axpy");
        let pair = cosx
            .build(&ctx, &[&symmetric, &other], Symmetry::Symmetric)
            .expect("pair");
        assert_eq!(bits(&pair.exchange[0]), bits(&k));
        assert_eq!(
            bits(&pair.exchange[1]),
            bits(&cosx.exchange(&ctx, &other).expect("K"))
        );
        assert!(pair.neglected <= 0.0, "unscreened builds leave nothing out");
    }
}

/// **The general exchange converges to the analytic general exchange**: the
/// contraction the response and stability drivers ask for, on a density with
/// no symmetry and on an antisymmetric one, against the dense builders.
#[test]
fn the_general_exchange_converges_to_the_dense_one() {
    let ctx = Ctx::new();
    let system = System::new(water(), "6-31G");
    let dense = system.dense();
    let n = system.basis.n_functions();
    let general = pseudo_random(n, 23);
    let antisymmetric = general.axpy(-1.0, &general.transpose()).expect("axpy");
    for (name, density) in [("general", &general), ("antisymmetric", &antisymmetric)] {
        let exact = dense.build_exchange_general(&ctx, density).expect("exact");
        let mut previous = f64::INFINITY;
        for level in [1, 2, 3] {
            let cosx = Cosx::new(
                &ctx,
                &system.mol,
                &system.basis,
                settings(level, Fitting::Overlap, PairScreening::default()),
            )
            .expect("cosx");
            let k = cosx.exchange_general(&ctx, density).expect("K");
            let error = k.axpy(-1.0, &exact).expect("axpy").max_abs();
            println!(
                "cosx general exchange, {name} density, level {level}: max |ΔK| = {error:.3e} \
                 (largest element {:.3})",
                exact.max_abs()
            );
            assert!(error < previous, "{name}: error rose at level {level}");
            previous = error;
        }
        assert!(previous < 2e-4, "{name}: level 3 is off by {previous:.3e}");
    }
}

/// **The fitted collocation reproduces the two-centre overlap exactly**, on a
/// grid whose bare quadrature visibly does not.
#[test]
fn the_fitted_collocation_reproduces_the_overlap() {
    let ctx = Ctx::new();
    let system = System::new(water(), "cc-pVDZ");
    let unscreened = PairScreening::Unscreened;
    let fitted = Cosx::new(
        &ctx,
        &system.mol,
        &system.basis,
        settings(1, Fitting::Overlap, unscreened),
    )
    .expect("cosx");
    let bare = fitted
        .numerical_overlap()
        .axpy(-1.0, &system.overlap)
        .expect("axpy")
        .max_abs();
    let repaired = fitted
        .collocation_overlap()
        .expect("overlap")
        .axpy(-1.0, &system.overlap)
        .expect("axpy")
        .max_abs();
    println!(
        "cosx level 1, water/cc-pVDZ: quadrature overlap off by {bare:.3e}, fitted collocation \
         by {repaired:.3e}"
    );
    assert!(
        bare > 1e-5,
        "the bare grid is already exact; the test shows nothing"
    );
    assert!(
        repaired < 1e-10,
        "the fitted overlap is off by {repaired:.3e}"
    );

    let plain = Cosx::new(
        &ctx,
        &system.mol,
        &system.basis,
        settings(1, Fitting::None, unscreened),
    )
    .expect("cosx");
    assert_eq!(plain.fitting(), Fitting::None);
    assert_eq!(fitted.fitting(), Fitting::Overlap);
    assert_eq!(
        bits(&plain.collocation_overlap().expect("overlap")),
        bits(plain.numerical_overlap())
    );
}

/// **Translation changes nothing; rotation changes what the grid cannot
/// resolve.** The grid is built on the atoms and moves with them, so a
/// translated molecule gives the same exchange energy to rounding. The
/// angular rules have a fixed orientation in the laboratory frame, so a
/// rotated molecule gives an energy that differs by the grid's own error —
/// printed here per level, and required to fall as the grid is refined.
#[test]
fn the_exchange_is_translation_invariant_and_rotation_invariant_to_grid_accuracy() {
    let ctx = Ctx::new();
    let atoms: [(&str, [f64; 3]); 3] = [
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 1.43, 1.11]),
        ("H", [0.0, -1.43, 1.11]),
    ];
    // A rotation by 0.7 rad about (1, 2, 3)/√14, then a shift.
    let (axis, angle) = ([1.0_f64, 2.0, 3.0], 0.7_f64);
    let norm = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    let u = axis.map(|v| v / norm);
    let (c, s) = (angle.cos(), angle.sin());
    let rotate = |r: [f64; 3]| {
        let dot = u[0] * r[0] + u[1] * r[1] + u[2] * r[2];
        let cross = [
            u[1] * r[2] - u[2] * r[1],
            u[2] * r[0] - u[0] * r[2],
            u[0] * r[1] - u[1] * r[0],
        ];
        [0, 1, 2].map(|k| r[k] * c + cross[k] * s + u[k] * dot * (1.0 - c))
    };
    let shifted: Vec<(&str, [f64; 3])> = atoms
        .iter()
        .map(|(z, r)| (*z, [r[0] + 3.25, r[1] - 1.5, r[2] + 0.75]))
        .collect();
    let rotated: Vec<(&str, [f64; 3])> = atoms.iter().map(|(z, r)| (*z, rotate(*r))).collect();

    let original = System::new(molecule(&atoms, 0, 1), "6-31G");
    let translated = System::new(molecule(&shifted, 0, 1), "6-31G");
    let turned = System::new(molecule(&rotated, 0, 1), "6-31G");
    let energy = |system: &System, level: u8| {
        let dense = system.dense();
        let rhf = system.rhf(&dense);
        let cosx = Cosx::new(
            &ctx,
            &system.mol,
            &system.basis,
            settings(level, Fitting::Overlap, PairScreening::default()),
        )
        .expect("cosx");
        diagnostics::analytic_error(&ctx, &cosx, &dense, &Density::Restricted(&rhf.density))
            .expect("comparison")
    };

    let mut previous = f64::INFINITY;
    for level in [1, 2, 3] {
        let here = energy(&original, level);
        let there = energy(&translated, level);
        let around = energy(&turned, level);
        assert!(
            (here.analytic - there.analytic).abs() < 1e-9
                && (here.analytic - around.analytic).abs() < 1e-9,
            "the exact exchange energy moved with the frame"
        );
        let translation = (here.seminumerical - there.seminumerical).abs();
        let rotation = (here.seminumerical - around.seminumerical).abs();
        println!(
            "cosx invariance, level {level}: translation {translation:.2e} Eh, rotation \
             {rotation:.2e} Eh (grid error {:.2e} Eh)",
            here.energy_error.abs()
        );
        assert!(
            translation < 1e-9,
            "translation moved the energy by {translation:.3e}"
        );
        assert!(
            rotation < previous,
            "rotation dependence rose at level {level}"
        );
        previous = rotation;
    }
    assert!(
        previous < 2e-5,
        "at level 3 a rotation still moves the energy by {previous:.3e}"
    );
}

/// **What the kernel's screening leaves out of `K` is within the bound the
/// build reports**, and the default screening changes nothing visible.
#[test]
fn the_screened_exchange_is_within_its_neglected_bound() {
    let ctx = Ctx::new();
    let system = System::new(water(), "6-31G");
    let rhf = system.rhf(&system.dense());
    let build = |screening| {
        Cosx::new(
            &ctx,
            &system.mol,
            &system.basis,
            settings(1, Fitting::Overlap, screening),
        )
        .expect("cosx")
        .build(&ctx, &[&rhf.density], Symmetry::Symmetric)
        .expect("build")
    };
    let exact = build(PairScreening::Unscreened);
    assert_eq!(exact.stats.skipped, 0);
    for threshold in [1e-3, 1e-6, 1e-12] {
        let screened = build(PairScreening::Rigorous { threshold });
        let error = screened.exchange[0]
            .axpy(-1.0, &exact.exchange[0])
            .expect("axpy")
            .max_abs();
        println!(
            "cosx kernel screening {threshold:e}: skipped {} of {} pair-points, max |ΔK| \
             {error:.2e} ≤ bound {:.2e}",
            screened.stats.skipped,
            screened.stats.skipped + screened.stats.evaluated,
            screened.neglected
        );
        assert!(
            error <= screened.neglected + 1e-14,
            "threshold {threshold:e}: error {error:.3e} above the bound {:.3e}",
            screened.neglected
        );
        if threshold <= 1e-12 {
            assert!(
                error < 1e-10,
                "the default screening is visible: {error:.3e}"
            );
        }
    }
}

/// **Bitwise the same on one, two and eight threads.**
#[test]
fn the_exchange_does_not_depend_on_the_thread_count() {
    let system = System::new(water_cation(), "6-31G");
    let n = system.basis.n_functions();
    let r = pseudo_random(n, 5);
    let alpha = r.axpy(1.0, &r.transpose()).expect("axpy");
    let general = pseudo_random(n, 9);
    let build = || {
        let ctx = Ctx::new();
        let cosx = Cosx::new(
            &ctx,
            &system.mol,
            &system.basis,
            settings(1, Fitting::Overlap, PairScreening::default()),
        )
        .expect("cosx");
        let symmetric = cosx.exchange(&ctx, &alpha).expect("K");
        let any = cosx.exchange_general(&ctx, &general).expect("K");
        let mut out = bits(&symmetric);
        out.extend(bits(&any));
        out.extend(bits(cosx.numerical_overlap()));
        out
    };
    let reference = build();
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(build);
        assert_eq!(got, reference, "{threads} threads changed the bits");
    }
}

/// Unknown levels, bad thresholds, and empty, ragged and too-coarse grids
/// are refused by name.
#[test]
fn refusals_at_construction() {
    let ctx = Ctx::new();
    let system = System::new(water(), "6-31G");
    let n = system.basis.n_functions();

    for level in [0, 6, 200] {
        assert_eq!(
            GridLevel::new(level).expect_err("level").code(),
            "INVALID_INPUT",
            "level {level}"
        );
    }
    assert_eq!(GridLevel::default().number(), 2);
    assert!(GridLevel::new(5).expect("5").finer().is_none());
    assert!(GridLevel::new(1).expect("1").coarser().is_none());

    for threshold in [0.0, -1.0, f64::NAN] {
        let err = Cosx::new(
            &ctx,
            &system.mol,
            &system.basis,
            settings(1, Fitting::None, PairScreening::Rigorous { threshold }),
        )
        .expect_err("threshold");
        assert_eq!(err.code(), "INVALID_INPUT", "threshold {threshold}");
    }

    let grid = MolecularGrid::build(&ctx, &system.mol, GridLevel::new(1).expect("1").settings())
        .expect("grid");
    let mut empty = grid.clone();
    empty.points.clear();
    empty.weights.clear();
    let from = |grid: &MolecularGrid, fitting| {
        Cosx::from_grid(
            &ctx,
            &system.basis,
            grid,
            &system.overlap,
            fitting,
            PairScreening::Unscreened,
        )
    };
    assert_eq!(
        from(&empty, Fitting::None).expect_err("empty grid").code(),
        "INVALID_INPUT"
    );
    let mut ragged = grid.clone();
    ragged.weights.pop();
    assert_eq!(
        from(&ragged, Fitting::None)
            .expect_err("ragged grid")
            .code(),
        "INVALID_INPUT"
    );
    // Six points cannot resolve thirteen functions: the fit is refused, and
    // the same grid without fitting is accepted for what it is.
    let tiny = MolecularGrid::build(
        &ctx,
        &system.mol,
        GridSettings {
            radial: 1,
            angular_degree: 1,
            prune: false,
        },
    )
    .expect("grid");
    assert!(tiny.len() < n);
    assert_eq!(
        from(&tiny, Fitting::Overlap)
            .expect_err("singular fit")
            .code(),
        "UNSUPPORTED"
    );
    assert!(from(&tiny, Fitting::None).is_ok());
    assert_eq!(
        Cosx::from_grid(
            &ctx,
            &system.basis,
            &grid,
            &Matrix::zeros(n + 1, n + 1),
            Fitting::Overlap,
            PairScreening::Unscreened,
        )
        .expect_err("overlap shape")
        .code(),
        "INVALID_INPUT"
    );
}

/// Malformed densities, the memory ceiling, cancellation and a degenerate
/// grid comparison are refused by name.
#[test]
fn refusals_at_build() {
    let ctx = Ctx::new();
    let system = System::new(water(), "6-31G");
    let n = system.basis.n_functions();
    let grid = MolecularGrid::build(&ctx, &system.mol, GridLevel::new(1).expect("1").settings())
        .expect("grid");
    let from = |grid: &MolecularGrid, fitting| {
        Cosx::from_grid(
            &ctx,
            &system.basis,
            grid,
            &system.overlap,
            fitting,
            PairScreening::Unscreened,
        )
    };
    let cosx = from(&grid, Fitting::Overlap).expect("cosx");
    assert_eq!(cosx.level(), None, "a caller's grid has no native level");
    let symmetric = Matrix::identity(n);
    let lopsided = pseudo_random(n, 1);
    let mut poisoned = symmetric.clone();
    poisoned.set(0, 0, f64::NAN);
    assert_eq!(
        cosx.exchange(&ctx, &lopsided)
            .expect_err("asymmetric")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        cosx.exchange(&ctx, &Matrix::zeros(n + 1, n + 1))
            .expect_err("shape")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        cosx.exchange_general(&ctx, &poisoned)
            .expect_err("NaN")
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        cosx.build(&ctx, &[], Symmetry::Symmetric)
            .expect_err("no densities")
            .code(),
        "INVALID_INPUT"
    );

    // Memory: the build needs its quoted workspace free and holds its own
    // buffers only while it runs.
    let quote = cosx.workspace_bytes(2).expect("quote");
    let tight = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        cosx.exchange(&tight, &symmetric)
            .expect_err("memory")
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tight.memory().used(), 0);
    let enough = Ctx::new().with_memory_limit(quote);
    cosx.exchange(&enough, &symmetric).expect("fits exactly");
    assert_eq!(
        enough.memory().used(),
        0,
        "the slab reservation is released"
    );

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        cosx.exchange(&cancelled, &symmetric)
            .expect_err("cancelled")
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        Cosx::new(
            &cancelled,
            &system.mol,
            &system.basis,
            settings(1, Fitting::Overlap, PairScreening::default()),
        )
        .expect_err("cancelled")
        .code(),
        "CANCELLED"
    );
}

/// A grid compared with itself and an exchange fraction outside `(0, 1]` are
/// refused: the measured term would be zero or meaningless by construction.
#[test]
fn refusals_of_the_grid_comparison() {
    let ctx = Ctx::new();
    let system = System::new(water(), "6-31G");
    let symmetric = Matrix::identity(system.basis.n_functions());
    let grid = MolecularGrid::build(&ctx, &system.mol, GridLevel::new(1).expect("1").settings())
        .expect("grid");
    let from = |fitting| {
        Cosx::from_grid(
            &ctx,
            &system.basis,
            &grid,
            &system.overlap,
            fitting,
            PairScreening::Unscreened,
        )
    };
    let cosx = from(Fitting::Overlap).expect("cosx");
    let density = Density::Restricted(&symmetric);
    assert_eq!(
        diagnostics::grid_convergence(
            &ctx,
            &system.mol,
            &system.basis,
            &density,
            settings(1, Fitting::Overlap, PairScreening::default()),
            GridLevel::new(1).expect("1"),
            1.0,
        )
        .expect_err("same level")
        .code(),
        "INVALID_INPUT"
    );
    let other = from(Fitting::None).expect("cosx");
    for fraction in [0.0, 1.5, f64::NAN] {
        assert_eq!(
            diagnostics::between(&ctx, &cosx, &other, &density, fraction)
                .expect_err("fraction")
                .code(),
            "INVALID_INPUT",
            "fraction {fraction}"
        );
    }
}
