//! The SCF route against a plain-loop statement of its own arithmetic, its
//! basis values against the table, and its screening against no screening.

use super::*;
use crate::basis_eval;
use crate::functional::b3lyp::B3lyp;
use crate::functional::lda::Svwn;
use crate::functional::pbe::PbeExchangeVwn;
use crate::functional::r2scan::{R2scan, R2scanh};
use crate::functional::scan::Scan;
use crate::functional::wb97m_v::Wb97mV;
use crate::grid::{GridSettings, MolecularGrid};
use qemicore_mol::{Atom, Molecule};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

/// Water in cc-pVDZ: solid-harmonic `d` shells and general contractions, the
/// cases the evaluator's transform and primitive screening must get right.
fn system(settings: GridSettings) -> (BasisSet, MolecularGrid) {
    let mol = water();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let grid = MolecularGrid::build(&Ctx::new(), &mol, settings).expect("grid");
    (basis, grid)
}

/// Two different positive-semidefinite spin densities that are nobody's SCF
/// solution, scaled to a water-like electron count.
fn spin_densities(nbf: usize) -> (Matrix<f64>, Matrix<f64>) {
    let build = |vectors: usize, seed: f64| {
        let mut p = Matrix::zeros(nbf, nbf);
        for k in 0..vectors {
            #[allow(clippy::cast_precision_loss, reason = "small indices")]
            let c: Vec<f64> = (0..nbf)
                .map(|mu| ((mu as f64 + 1.3) * (k as f64 + seed)).sin() * 0.3 + 0.05)
                .collect();
            for mu in 0..nbf {
                for nu in 0..nbf {
                    p.set(mu, nu, p.get(mu, nu) + c[mu] * c[nu]);
                }
            }
        }
        p
    };
    (build(5, 0.7), build(4, 1.9))
}

/// The SCF route written as plain loops: the same blocks, the same
/// screened values (from the same evaluator), and every sum spelled out as
/// the chain the GEMM kernel forms — `acc = a.mul_add(b, acc)` from `+0.0`,
/// `k` ascending — with the same per-block and per-group folds. For a
/// functional of `τ`: `τ` as one chain per point over the axes and, within
/// each, the functions, and the `τ` term of the potential as the chain that
/// continues each element's `Φ·Aᵀ` chain, axis by axis.
///
/// Returns the energy, `∫ρ` and the potential per spin.
#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "a plain-loop statement of the arithmetic, indexed as the formulas are"
)]
fn reference(
    layout: &Layout,
    functional: &dyn Functional,
    grid: &MolecularGrid,
    densities: &[&Matrix<f64>],
) -> (f64, f64, Vec<Matrix<f64>>) {
    let nbf = layout.nbf;
    let closed = densities.len() == 1;
    let gradients = layout.gradients;
    let kinetic = functional.needs_kinetic();
    // S_ij = P_ij + P_ji.
    let s: Vec<Vec<f64>> = densities
        .iter()
        .map(|p| {
            let mut out = vec![0.0; nbf * nbf];
            for i in 0..nbf {
                for j in 0..nbf {
                    out[i * nbf + j] = p.get(i, j) + p.get(j, i);
                }
            }
            out
        })
        .collect();
    let spins = s.len();
    let mut v = vec![vec![0.0; nbf * nbf]; spins];
    let mut energy = 0.0;
    let mut electrons = 0.0;
    let mut work = Work::new(layout.widest, layout.lmax, gradients, false, false);
    for group in layout.blocks.chunks(GROUP) {
        let mut partial = vec![vec![0.0; nbf * nbf]; spins];
        for block in group {
            layout.evaluate(block, &grid.points, &mut work, gradients);
            let (n, f) = (block.len, &block.functions);
            let m = f.len();
            let phi = |i: usize, p: usize| work.phi[i * BLOCK + p];
            let grad = |axis: usize, i: usize, p: usize| work.gradient[axis][i * BLOCK + p];
            // ρ and ∇ρ per spin and point.
            let mut rho = vec![vec![0.0; n]; spins];
            let mut nabla = vec![vec![[0.0; 3]; n]; spins];
            let mut tau = vec![vec![0.0; n]; spins];
            for spin in 0..spins {
                for p in 0..n {
                    if kinetic {
                        // τ_p = ¼ Σ_axis Σ_i Y_ip ∂φ_ip, Y_ip = Σ_k S_ik ∂φ_kp.
                        let mut value = 0.0_f64;
                        for axis in 0..3 {
                            for i in 0..m {
                                let mut y = 0.0_f64;
                                for k in 0..m {
                                    y = s[spin][f[i] * nbf + f[k]].mul_add(grad(axis, k, p), y);
                                }
                                value = y.mul_add(grad(axis, i, p), value);
                            }
                        }
                        tau[spin][p] = 0.25 * value;
                    }
                    let mut value = 0.0;
                    let mut g = [0.0; 3];
                    for i in 0..m {
                        // X_ip = Σ_k S_ik φ_kp
                        let mut x = 0.0_f64;
                        for k in 0..m {
                            x = s[spin][f[i] * nbf + f[k]].mul_add(phi(k, p), x);
                        }
                        value = x.mul_add(phi(i, p), value);
                        if gradients {
                            for (axis, slot) in g.iter_mut().enumerate() {
                                *slot = x.mul_add(grad(axis, i, p), *slot);
                            }
                        }
                    }
                    rho[spin][p] = 0.5 * value;
                    nabla[spin][p] = g;
                }
            }
            let other = usize::from(!closed);
            let mut block_energy = 0.0;
            let mut block_electrons = 0.0;
            let mut terms = Vec::with_capacity(n);
            // ¼ w ∂e/∂τ_σ per spin and point.
            let mut quarter = vec![[0.0; 2]; n];
            for p in 0..n {
                let w = grid.weights[block.start + p];
                let term = if kinetic {
                    let (term, half) = kinetic::point_term(
                        functional,
                        w,
                        [rho[0][p], rho[other][p]],
                        [nabla[0][p], nabla[other][p]],
                        [tau[0][p], tau[other][p]],
                    )
                    .expect("term");
                    quarter[p] = [0.5 * half[0], 0.5 * half[1]];
                    term
                } else {
                    functional_term(
                        functional,
                        w,
                        gradients,
                        false,
                        closed,
                        [rho[0][p], rho[other][p]],
                        [nabla[0][p], nabla[other][p]],
                    )
                    .expect("term")
                };
                block_electrons += term.electrons;
                if term.active {
                    block_energy += term.energy;
                }
                terms.push((w, term));
            }
            energy += block_energy;
            electrons += block_electrons;
            for spin in 0..spins {
                // A_νp = ½ s_p φ_νp + Σ_axis (w v_axis) ∇_axis φ_νp, zero
                // where the point is inactive.
                let a = |nu: usize, p: usize| {
                    let (w, term) = &terms[p];
                    if !term.active {
                        return 0.0;
                    }
                    let (scale, vector) = if spin == 0 {
                        (term.scale_alpha, term.vector_alpha)
                    } else {
                        (term.scale_beta, term.vector_beta)
                    };
                    let mut value = (0.5 * scale) * phi(nu, p);
                    if gradients {
                        for (axis, &component) in vector.iter().enumerate() {
                            value = (w * component).mul_add(grad(axis, nu, p), value);
                        }
                    }
                    value
                };
                if !terms.iter().any(|(_, t)| t.active) {
                    continue;
                }
                for mu in 0..m {
                    for nu in 0..m {
                        let mut acc = 0.0_f64;
                        for p in 0..n {
                            acc = phi(mu, p).mul_add(a(nu, p), acc);
                        }
                        if kinetic {
                            for axis in 0..3 {
                                for p in 0..n {
                                    let b = quarter[p][spin] * grad(axis, nu, p);
                                    acc = grad(axis, mu, p).mul_add(b, acc);
                                }
                            }
                        }
                        partial[spin][f[mu] * nbf + f[nu]] += acc;
                    }
                }
            }
        }
        for spin in 0..spins {
            for (x, y) in v[spin].iter_mut().zip(&partial[spin]) {
                *x += y;
            }
        }
    }
    let potentials = v
        .iter()
        .map(|v| {
            let mut m = Matrix::zeros(nbf, nbf);
            for i in 0..nbf {
                for j in 0..nbf {
                    m.set(i, j, v[i * nbf + j] + v[j * nbf + i]);
                }
            }
            m
        })
        .collect();
    (energy, electrons, potentials)
}

fn same_bits(label: &str, got: &Matrix<f64>, want: &Matrix<f64>) {
    for (k, (a, b)) in got.as_slice().iter().zip(want.as_slice()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}[{k}]: {a:.17e} vs {b:.17e}"
        );
    }
}

/// With no screening the block evaluator reproduces the table.
///
/// The per-point arithmetic is that of `basis_eval::evaluate_shell`,
/// vectorized across points; this is what lets the screening be measured
/// against the exact basis rather than against a second evaluator. Equal as
/// numbers, which is bitwise except for the sign of an exact zero (the
/// transform skips its zero entries; see `evaluate_shell`).
#[test]
#[allow(clippy::float_cmp, reason = "exact equality is the claim")]
fn unscreened_block_values_are_the_tables() {
    let (basis, grid) = system(GridSettings::coarse());
    let ctx = Ctx::new();
    let table = basis_eval::evaluate(&ctx, &basis, &grid.points, true).expect("table");
    let layout = Layout::new(&ctx, &basis, &grid.points, true, 0.0).expect("layout");
    let nbf = layout.functions();
    assert_eq!(nbf, table.nbf);
    for index in 0..layout.block_count() {
        let (start, len, functions, phi, gradient) = layout.sample_block(index, &grid.points);
        assert_eq!(functions.len(), nbf, "block {index} dropped a function");
        let gradient = gradient.expect("gradients");
        for p in 0..len {
            for (row, &mu) in functions.iter().enumerate() {
                let want = table.row(start + p)[mu];
                let got = phi[row * BLOCK + p];
                assert!(got == want, "φ_{mu} at {}: {got:e} vs {want:e}", start + p);
                let want = table.gradient(start + p, mu);
                for axis in 0..3 {
                    let got = gradient[axis][row * BLOCK + p];
                    assert!(
                        got == want[axis],
                        "∇φ_{mu} at {}: {got:e} vs {:e}",
                        start + p,
                        want[axis]
                    );
                }
            }
        }
    }
}

/// The quadrature is the plain-loop statement of its arithmetic, bitwise,
/// open and closed, with and without gradients, and with the
/// kinetic-energy density (SCAN, r2SCAN, a hybrid of it, and the semilocal
/// part of ωB97M-V).
///
/// The load-bearing test for the route's determinism claim: the GEMMs, the
/// pointwise chains, the gather and scatter, and both folds have to be
/// exactly the ones written out above. Run under several pool sizes, which
/// must not matter.
#[test]
fn the_quadrature_is_its_reference_bitwise() {
    let (basis, grid) = system(GridSettings::coarse());
    let ctx = Ctx::new();
    let nbf = basis.n_functions();
    let (alpha, beta) = spin_densities(nbf);
    for (name, functional) in [
        ("SVWN", Box::new(Svwn) as Box<dyn Functional>),
        ("PBE-x/VWN", Box::new(PbeExchangeVwn)),
        ("SCAN", Box::new(Scan)),
        ("r2SCAN", Box::new(R2scan)),
        ("r2SCANh", Box::new(R2scanh)),
        ("wB97M-V", Box::new(Wb97mV)),
    ] {
        let layout = Layout::new(
            &ctx,
            &basis,
            &grid.points,
            functional.needs_gradient() || functional.needs_kinetic(),
            AO_CUTOFF,
        )
        .expect("layout");
        assert!(
            layout.mean_significant() < nbf as f64,
            "{name}: screening dropped nothing, so the test does not exercise it"
        );
        let (energy, electrons, potentials) =
            reference(&layout, functional.as_ref(), &grid, &[&alpha, &beta]);
        let (closed_energy, closed_electrons, closed_potential) =
            reference(&layout, functional.as_ref(), &grid, &[&alpha]);
        for threads in [1, 2, 3, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let (open, shut, count) = pool.install(|| {
                let open = layout
                    .quadrature(
                        &ctx,
                        functional.as_ref(),
                        &grid.points,
                        &grid.weights,
                        Densities::Open {
                            alpha: &alpha,
                            beta: &beta,
                        },
                    )
                    .expect("open");
                let shut = layout
                    .quadrature(
                        &ctx,
                        functional.as_ref(),
                        &grid.points,
                        &grid.weights,
                        Densities::Closed(&alpha),
                    )
                    .expect("closed");
                let count = layout
                    .electrons(&ctx, &grid.points, &grid.weights, &alpha, &beta)
                    .expect("electrons");
                (open, shut, count)
            });
            let label = format!("{name} on {threads} threads");
            assert_eq!(open.energy.to_bits(), energy.to_bits(), "{label}: E");
            assert_eq!(open.electrons.to_bits(), electrons.to_bits(), "{label}: N");
            assert_eq!(count.to_bits(), electrons.to_bits(), "{label}: electrons()");
            same_bits(&label, open.potential.alpha(), &potentials[0]);
            same_bits(&label, open.potential.beta(), &potentials[1]);
            assert_eq!(shut.energy.to_bits(), closed_energy.to_bits(), "{label}");
            assert_eq!(
                shut.electrons.to_bits(),
                closed_electrons.to_bits(),
                "{label}"
            );
            same_bits(&label, shut.potential.alpha(), &closed_potential[0]);
        }
    }
}

/// Screening at [`AO_CUTOFF`] moves the B3LYP energy and potential of a
/// water density by rounding-size amounts, while dropping real work.
///
/// Against the unscreened layout, whose values are the table's bits (above):
/// the effect of the threshold, measured.
#[test]
fn screening_moves_the_energy_by_less_than_its_tolerance() {
    let (basis, grid) = system(GridSettings::medium());
    let ctx = Ctx::new();
    let nbf = basis.n_functions();
    let (alpha, _) = spin_densities(nbf);
    let exact = Layout::new(&ctx, &basis, &grid.points, true, 0.0).expect("exact");
    let screened = Layout::new(&ctx, &basis, &grid.points, true, AO_CUTOFF).expect("screened");
    let run = |layout: &Layout| {
        layout
            .quadrature(
                &ctx,
                &B3lyp,
                &grid.points,
                &grid.weights,
                Densities::Closed(&alpha),
            )
            .expect("xc")
    };
    let (a, b) = (run(&exact), run(&screened));
    let shift = (a.energy - b.energy).abs();
    let potential = a
        .potential
        .alpha()
        .axpy(-1.0, b.potential.alpha())
        .expect("difference")
        .max_abs();
    println!(
        "water/cc-pVDZ B3LYP: |ΔE| = {shift:.2e}, max |ΔV| = {potential:.2e}, \
         significant functions {:.1} of {nbf}",
        screened.mean_significant()
    );
    assert!(shift < 1e-11, "screening moved E_xc by {shift:e}");
    assert!(potential < 1e-10, "screening moved V by {potential:e}");
    // Water is small, so whole functions rarely drop; primitives do (zero
    // coefficients of the general contraction, tight exponents far out).
    let (kept, all) = screened.kept_primitives();
    println!("primitives evaluated: {kept} of {all}");
    assert!(
        kept * 10 < all * 7,
        "screening kept {kept} of {all} primitives"
    );
}

/// The screening radius is where the bound crosses the cutoff: below it on
/// the far side, at or above it just inside, for values and gradients, `s`
/// through `d`, tight and diffuse.
#[test]
fn the_reach_is_the_crossing_of_the_bound() {
    for (l, alpha, c) in [
        (0, 6665.0, 0.36),
        (0, 0.15, 0.2),
        (1, 9.4, 2.1),
        (2, 0.55, 1.3),
    ] {
        for gradients in [false, true] {
            let r2 = reach(l, alpha, c, gradients, 1e-15);
            assert!(r2.is_finite() && r2 > 0.0);
            let r = r2.sqrt();
            let n = i32::try_from(l).expect("small");
            let bound = |r: f64| {
                let e = (-alpha * r * r).exp();
                let slope = f64::from(l) * if n > 0 { r.powi(n - 1) } else { 0.0 }
                    + 2.0 * alpha * r.powi(n + 1);
                c * e
                    * if gradients {
                        r.powi(n).max(slope)
                    } else {
                        r.powi(n)
                    }
            };
            assert!(bound(r * 1.0001) < 1e-15, "l={l} α={alpha}");
            assert!(bound(r * 0.999) >= 1e-15, "l={l} α={alpha}");
        }
    }
    assert!(reach(0, 1.0, 1.0, true, 0.0).is_infinite());
    assert_eq!(
        reach(0, 1.0, 1e-20, true, 1e-15).to_bits(),
        0.0_f64.to_bits()
    );
}
