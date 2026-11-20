//! ωB97M-V assembled: the semilocal quadrature, the range-separated exact
//! exchange and the nonlocal correlation through the SCF driver.
//!
//! The parts are checked where they live. What can only be seen here is
//! whether they make one variational method: the Kohn–Sham matrix is the
//! derivative of the energy with all three components present, the driver
//! converges to a stationary point of that energy, and the energy it reports
//! is the one assembled independently of it.
//!
//! Every calculation here uses a small molecule, a small basis and a coarse
//! nonlocal grid so that the suite stays affordable in a debug build; the
//! numbers printed are for those conditions and are not benchmarks.

use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::functional::wb97m_v::{MINIMUM_ANGULAR_DEGREE, MINIMUM_RADIAL, Wb97mV};
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_dft::range_separated::{self, Converged, Integrals, Job, Prepared, Reference};
use qemicore_dft::xc::XcIntegrator;
use qemicore_ints::Screening;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::finite_basis::contributed;
use qemicore_scf::fock::{Contribution, Density};
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_tensor::dense::Matrix;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// Lithium hydride, off every axis: a core, a valence shell and `p` functions.
fn lithium_hydride(charge: i32, multiplicity: u32) -> Molecule {
    molecule(
        &[("Li", [0.10, -0.20, 0.05]), ("H", [1.60, 1.45, 2.05])],
        charge,
        multiplicity,
    )
}

/// The functional's grid floor.
fn floor() -> GridSettings {
    GridSettings {
        radial: MINIMUM_RADIAL,
        angular_degree: MINIMUM_ANGULAR_DEGREE,
        prune: true,
    }
}

/// A nonlocal grid coarse enough for a debug build.
fn coarse_nonlocal() -> GridSettings {
    GridSettings {
        radial: 24,
        angular_degree: 11,
        prune: true,
    }
}

fn job<'a>(mol: &'a Molecule, basis: &'a BasisSet, reference: Reference) -> Job<'a> {
    Job {
        mol,
        basis,
        grid: floor(),
        nonlocal_grid: coarse_nonlocal(),
        integrals: Integrals::Dense,
        screening: Screening { threshold: 0.0 },
        reference,
        scf: contributed::Settings::default().scf,
        guess: None,
    }
}

fn pseudo_random_symmetric(n: usize, seed: u64, scale: f64) -> Matrix<f64> {
    let mut state = seed;
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let value = scale * (((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
            m.set(i, j, value);
            m.set(j, i, value);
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

fn spin_densities(state: &Converged) -> (&Matrix<f64>, Option<&Matrix<f64>>) {
    match state {
        Converged::Restricted(r) => (&r.density, None),
        Converged::Unrestricted(r) => (&r.alpha.density, Some(&r.beta.density)),
    }
}

/// The largest element of `F P S − S P F`, which vanishes at a stationary
/// point of the energy `F` is the derivative of.
fn commutator(f: &Matrix<f64>, p: &Matrix<f64>, s: &Matrix<f64>) -> f64 {
    let fps = f.matmul(p).unwrap().matmul(s).unwrap();
    let spf = s.matmul(p).unwrap().matmul(f).unwrap();
    fps.axpy(-1.0, &spf).unwrap().max_abs()
}

/// The Kohn–Sham matrix `Prepared::evaluate` returns is the derivative of the
/// energy it returns, with the semilocal quadrature, both exact-exchange
/// operators and the nonlocal correlation all present: a restricted density
/// and each spin of an unrestricted one, along random symmetric directions.
///
/// The step is small because the functional reads `τ`: a finite step in a
/// density-matrix element moves `t = τ^UEG/τ` across a wide range in the tail.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the restricted and the unrestricted probe share the molecule and the basis"
)]
fn the_fock_matrix_is_the_derivative_of_the_energy_through_all_three_components() {
    let ctx = Ctx::new();

    // Restricted, at the converged density of a closed shell.
    let mol = lithium_hydride(0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let n = basis.n_functions();
    let prepared = Prepared::new(
        &ctx,
        Box::new(Wb97mV),
        &job(&mol, &basis, Reference::Restricted),
    )
    .expect("prepared");
    let outcome = prepared.solve(&ctx).expect("scf");
    let (density, _) = spin_densities(&outcome.state);
    let value = prepared
        .evaluate(&ctx, &Density::Restricted(density))
        .expect("evaluate");
    let Contribution::Restricted(fock) = &value.fock else {
        panic!("a restricted density must give one matrix");
    };
    let h = 2e-6;
    for trial in 0..2 {
        let direction = pseudo_random_symmetric(n, 17 + trial, 1.0);
        let energy_at = |sign: f64| {
            let displaced = density.axpy(sign * h, &direction).unwrap();
            prepared
                .evaluate(&ctx, &Density::Restricted(&displaced))
                .expect("evaluate")
                .energy_total
        };
        let numeric = (energy_at(1.0) - energy_at(-1.0)) / (2.0 * h);
        let analytic = trace(fock, &direction);
        println!(
            "restricted, direction {trial}: Tr FΔ = {analytic:.9e}, finite difference {numeric:.9e}"
        );
        assert!(
            (numeric - analytic).abs() < 2e-6 * analytic.abs().max(1.0),
            "{analytic} vs {numeric}"
        );
    }

    // Unrestricted, on the doublet cation, whose two spins differ in density,
    // gradient and τ. The beta channel holds one core electron, so a random
    // direction is not a usable probe there: where that density has decayed,
    // any step in a random direction is larger than the density itself and
    // drives it through zero, where the functional is cut off and no
    // difference quotient means anything. The directions are therefore
    // orbital rotations, the directions an SCF actually moves in: one spin's
    // occupied orbital `i` is turned into a virtual `a` by an angle `θ`,
    // which keeps the density a density, and the energy is differenced in
    // `θ` about `θ = 0.2`, away from the stationary point.
    let cation = lithium_hydride(1, 2);
    let prepared = Prepared::new(
        &ctx,
        Box::new(Wb97mV),
        &job(&cation, &basis, Reference::Unrestricted),
    )
    .expect("prepared");
    let outcome = prepared.solve(&ctx).expect("scf");
    let Converged::Unrestricted(state) = &outcome.state else {
        panic!("an unrestricted solve must return an unrestricted state");
    };
    let channels = [&state.alpha, &state.beta];
    for (spin, (i, a)) in [
        (0_usize, (1_usize, 2_usize)),
        (0, (0, 4)),
        (1, (0, 1)),
        (1, (0, 3)),
    ] {
        // The rotated spin's density and its derivative in θ; the other
        // spin's density is the converged one.
        let rotated = |theta: f64| {
            let c = &channels[spin].coefficients;
            let (sin, cos) = theta.sin_cos();
            let (mut density, mut slope) = (Matrix::zeros(n, n), Matrix::zeros(n, n));
            for mu in 0..n {
                for nu in 0..n {
                    let mut value = 0.0;
                    for k in 0..channels[spin].n_occupied {
                        if k != i {
                            value += c.get(mu, k) * c.get(nu, k);
                        }
                    }
                    let occupied = |x: usize| cos * c.get(x, i) + sin * c.get(x, a);
                    let virtual_ = |x: usize| cos * c.get(x, a) - sin * c.get(x, i);
                    density.set(mu, nu, value + occupied(mu) * occupied(nu));
                    slope.set(
                        mu,
                        nu,
                        occupied(mu) * virtual_(nu) + virtual_(mu) * occupied(nu),
                    );
                }
            }
            (density, slope)
        };
        let evaluate_at = |theta: f64| {
            let (density, slope) = rotated(theta);
            let (alpha, beta) = if spin == 0 {
                (&density, &state.beta.density)
            } else {
                (&state.alpha.density, &density)
            };
            let value = prepared
                .evaluate(&ctx, &Density::Unrestricted { alpha, beta })
                .expect("evaluate");
            let fock = if spin == 0 {
                value.fock.alpha()
            } else {
                value.fock.beta()
            };
            (value.energy_total, trace(fock, &slope))
        };
        let (theta, h) = (0.2, 1e-4);
        let (_, analytic) = evaluate_at(theta);
        let numeric = (evaluate_at(theta + h).0 - evaluate_at(theta - h).0) / (2.0 * h);
        println!(
            "unrestricted, spin {spin}, rotation {i} → {a}: dE/dθ = {analytic:.9e}, finite \
             difference {numeric:.9e}"
        );
        assert!(
            analytic.abs() > 1e-3,
            "the probe must be away from stationarity"
        );
        assert!(
            (numeric - analytic).abs() < 2e-7 * analytic.abs().max(1.0),
            "{analytic} vs {numeric}"
        );
    }
}

/// The driver converges to a stationary point of the energy assembled
/// independently of it, and reports that energy: its total against
/// `Prepared::evaluate` at the converged density, and the commutator
/// `F P S − S P F` of the independently assembled matrix. Restricted and
/// unrestricted solutions of a closed shell agree; so do dense and
/// integral-direct two-electron integrals.
#[test]
fn the_scf_is_self_consistent_and_its_variants_agree() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(0, 1);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");

    let restricted = Prepared::new(
        &ctx,
        Box::new(Wb97mV),
        &job(&mol, &basis, Reference::Restricted),
    )
    .expect("prepared");
    let rks = restricted.solve(&ctx).expect("rks");
    let e = &rks.evaluation;
    println!(
        "LiH/6-31G RKS: E = {:.10} (assembled apart from the driver: {:.10})",
        rks.energy_total, e.energy_total
    );
    println!(
        "  one-electron {:.8}, Coulomb {:.8}, exact exchange {:.8}, semilocal xc {:.8}, VV10 {:.8}",
        e.one_electron, e.coulomb, e.exact_exchange, e.semilocal, e.nonlocal
    );
    assert!((rks.energy_total - e.energy_total).abs() < 1e-9);
    assert_eq!(rks.functional, "wB97M-V");
    assert!((rks.range_separation.omega - 0.3).abs() < 1e-16);
    assert!(rks.nonlocal_correlation.is_some());
    assert!(rks.points > 0 && rks.nonlocal_points > 0);
    assert!(e.nonlocal > 0.0 && e.semilocal < 0.0 && e.exact_exchange < 0.0);
    let (density, _) = spin_densities(&rks.state);
    let Contribution::Restricted(fock) = &e.fock else {
        panic!("a restricted density must give one matrix");
    };
    let residual = commutator(fock, density, restricted.overlap());
    println!("  max |FPS − SPF| = {residual:.2e}");
    assert!(residual < 2e-6, "{residual:e}");

    let mut uks_job = job(&mol, &basis, Reference::Unrestricted);
    let uks = range_separated::run(&ctx, Box::new(Wb97mV), &uks_job).expect("uks");
    println!("LiH/6-31G UKS: E = {:.10}", uks.energy_total);
    assert!((uks.energy_total - rks.energy_total).abs() < 2e-8);
    assert!((uks.evaluation.energy_total - uks.energy_total).abs() < 1e-9);

    uks_job.reference = Reference::Restricted;
    uks_job.integrals = Integrals::Direct;
    let direct = range_separated::run(&ctx, Box::new(Wb97mV), &uks_job).expect("direct");
    println!(
        "LiH/6-31G RKS, direct integrals: E = {:.10}",
        direct.energy_total
    );
    assert!((direct.energy_total - rks.energy_total).abs() < 2e-8);

    // An open shell: the doublet cation, stationary in both spins.
    let cation = lithium_hydride(1, 2);
    let prepared = Prepared::new(
        &ctx,
        Box::new(Wb97mV),
        &job(&cation, &basis, Reference::Unrestricted),
    )
    .expect("prepared");
    let doublet = prepared.solve(&ctx).expect("uks");
    assert!((doublet.energy_total - doublet.evaluation.energy_total).abs() < 1e-9);
    let (alpha, beta) = spin_densities(&doublet.state);
    for (fock, density) in [
        (doublet.evaluation.fock.alpha(), alpha),
        (doublet.evaluation.fock.beta(), beta.expect("beta")),
    ] {
        let residual = commutator(fock, density, prepared.overlap());
        assert!(residual < 2e-6, "{residual:e}");
    }
    println!(
        "LiH+/6-31G UKS: E = {:.10}; ionisation energy {:.6} Eh",
        doublet.energy_total,
        doublet.energy_total - rks.energy_total
    );
    assert!(doublet.energy_total > rks.energy_total);
}

/// The hydrogen and helium atoms in cc-pVQZ, beside the exact energies.
///
/// No published ωB97M-V total energy could be read: the paper reports
/// statistics over its datasets, not energies, and its supplementary data
/// were not accessible. What is printed here is therefore a comparison with
/// the exact non-relativistic energies, −0.5 and −2.903724 Hartree (the
/// helium value recalled, and consistent with the −2.904 that Table III of
/// the VV10 paper prints), which the
/// functional was not built to reproduce (absolute atomic energies entered
/// its training with negligible weight), and the assertion is only that the
/// errors are of the size expected of a hybrid functional: below 10 mEh.
#[test]
fn the_hydrogen_and_helium_atoms_are_near_their_exact_energies() {
    let ctx = Ctx::new();
    let grid = GridSettings {
        radial: 99,
        angular_degree: 29,
        prune: true,
    };
    for (symbol, multiplicity, reference, exact) in [
        ("H", 2, Reference::Unrestricted, -0.5),
        ("He", 1, Reference::Restricted, -2.903_724),
    ] {
        let mol = molecule(&[(symbol, [0.0; 3])], 0, multiplicity);
        let basis = BasisSet::build("cc-pVQZ", &mol).expect("basis");
        let mut job = job(&mol, &basis, reference);
        job.grid = grid;
        job.nonlocal_grid = GridSettings {
            radial: 30,
            angular_degree: 11,
            prune: true,
        };
        let outcome = range_separated::run(&ctx, Box::new(Wb97mV), &job).expect("scf");
        let e = &outcome.evaluation;
        println!(
            "{symbol}/cc-pVQZ: E(wB97M-V) = {:.6} Eh; exact {exact:.6}; difference {:+.2} mEh \
             (semilocal xc {:.6}, exact exchange {:.6}, VV10 {:.6})",
            outcome.energy_total,
            1e3 * (outcome.energy_total - exact),
            e.semilocal,
            e.exact_exchange,
            e.nonlocal
        );
        assert!((outcome.energy_total - exact).abs() < 1e-2);
    }
}

/// Every path that would run part of the functional as if it were the whole
/// refuses it, by name.
#[test]
fn consumers_that_cannot_supply_every_term_refuse_the_functional_by_name() {
    let ctx = Ctx::new();
    let mol = lithium_hydride(0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let named = |result: Result<(), QError>, what: &str| {
        let error = result.expect_err(what);
        assert!(
            matches!(error, QError::Unsupported { .. }),
            "{what}: {error}"
        );
        let text = error.to_string();
        assert!(text.contains("wB97M-V"), "{what}: {text}");
    };

    // The ordinary exchange-correlation contribution and its integrator: the
    // path every SCF, gradient, response, TDDFT and Hessian driver builds on.
    named(
        XcContribution::new(&ctx, &mol, &basis, Box::new(Wb97mV), floor()).map(|_| ()),
        "XcContribution::new",
    );
    let grid = MolecularGrid::build(&ctx, &mol, floor()).expect("grid");
    named(
        XcIntegrator::new(&ctx, Box::new(Wb97mV), grid.clone(), &basis).map(|_| ()),
        "XcIntegrator::new",
    );
    // The nuclear-response integrator (analytic Hessians, CPKS).
    named(
        qemicore_dft::xc::geometry::Integrator::new(&ctx, Box::new(Wb97mV), grid.clone(), &basis)
            .map(|_| ()),
        "xc::geometry::Integrator::new",
    );
    // The semilocal part alone has an energy and a potential, and no
    // gradient and no response kernel of the functional.
    let semilocal =
        XcIntegrator::semilocal_part(&ctx, Box::new(Wb97mV), grid, &basis).expect("semilocal");
    let n = basis.n_functions();
    let density = pseudo_random_symmetric(n, 3, 0.1);
    named(
        semilocal
            .gradient(&ctx, &basis, &density, &density)
            .map(|_| ()),
        "XcIntegrator::gradient",
    );
    named(
        semilocal
            .response(&ctx, [&density, &density], [&density, &density])
            .map(|_| ()),
        "XcIntegrator::response",
    );

    // The range-separated driver itself refuses what it is not for.
    let base = job(&mol, &basis, Reference::Restricted);
    for (label, functional) in [
        ("PBE", Box::new(Pbe) as Box<dyn Functional>),
        ("PBE0", Box::new(Pbe0)),
    ] {
        let error = range_separated::run(&ctx, functional, &base).expect_err(label);
        assert!(
            matches!(error, QError::Unsupported { .. }),
            "{label}: {error}"
        );
        assert!(error.to_string().contains(label), "{error}");
    }
    // An open shell under a restricted reference.
    let cation = lithium_hydride(1, 2);
    assert!(matches!(
        range_separated::run(
            &ctx,
            Box::new(Wb97mV),
            &job(&cation, &basis, Reference::Restricted)
        ),
        Err(QError::InvalidInput { .. })
    ));
    // A grid below the functional's floor.
    let mut coarse = base;
    coarse.grid = GridSettings {
        radial: MINIMUM_RADIAL - 1,
        angular_degree: MINIMUM_ANGULAR_DEGREE,
        prune: true,
    };
    named(
        range_separated::run(&ctx, Box::new(Wb97mV), &coarse).map(|_| ()),
        "a grid below the floor",
    );
    // Newton steps: the driver has no response kernel for the contribution.
    let mut newton = base;
    newton.scf.second_order.mode = SecondOrderMode::OnStall;
    assert!(range_separated::run(&ctx, Box::new(Wb97mV), &newton).is_err());
    // Dense integrals over the memory budget: two arrays of 8 n⁴ bytes, 2 MB
    // for the nineteen functions of cc-pVDZ against a 1 MiB limit.
    let larger = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let small = Ctx::new().with_memory_limit(1 << 20);
    assert!(matches!(
        range_separated::run(
            &small,
            Box::new(Wb97mV),
            &job(&mol, &larger, Reference::Restricted)
        ),
        Err(QError::MemoryExceeded { .. })
    ));
    // Cancellation.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        range_separated::run(&cancelled, Box::new(Wb97mV), &base),
        Err(QError::Cancelled { .. })
    ));
}
