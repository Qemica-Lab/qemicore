//! The `τ` quadrature against things that share none of its code.
//!
//! These build the integrator from its parts, on the ordinary coarse grids:
//! every identity checked here — `∫τ` is the kinetic energy, the potential is
//! the derivative of the energy, the nuclear gradient is the derivative of the
//! energy, the parallel passes are the serial loop — holds on any grid, and a
//! grid fine enough for SCAN's *energy* would make each of them minutes long.
//!
//! Two routes are in play. The SCF route is the blocked one (`blocked.rs`,
//! whose own tests pin it bitwise to a plain-loop statement of its
//! arithmetic). The table route — one point at a time from a table of every
//! basis gradient — is what every `τ` quadrature ran before, and is kept
//! here as the reference: pinned bitwise to its serial loop, and the blocked
//! route is held to it within rounding.
//! The grid floor is exercised where it is enforced, through the public
//! constructor, in `tests/meta_gga_consumers.rs`.

use super::super::{XcIntegrator, function_atoms};
use super::*;
use crate::basis_eval::{self, BasisValues};
use crate::functional::kinetic::MetaValue;
use crate::functional::pbe::Pbe;
use crate::functional::r2scan::{R2scan, R2scanh};
use crate::functional::scan::Scan;
use crate::functional::wb97m_v::Wb97mV;
use crate::grid::{GridSettings, MolecularGrid};
use qemicore_basis::BasisSet;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::grad::numerical::numerical_gradient;
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;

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

fn hydroxyl() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.05, -0.02, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.31, 0.22, 0.89)).expect("H"),
        ],
        0,
        2,
    )
    .expect("molecule")
}

/// A converged Hartree–Fock density, spin-summed.
fn converged(mol: &Molecule) -> (BasisSet, Matrix<f64>) {
    let basis = BasisSet::build("STO-3G", mol).expect("basis");
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    let result = rhf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings).expect("scf");
    (basis, result.density)
}

/// An integrator assembled from its parts, on any grid.
fn prepared(
    functional: Box<dyn Functional>,
    mol: &Molecule,
    basis: &BasisSet,
    settings: GridSettings,
) -> XcIntegrator {
    let ctx = Ctx::new();
    let grid = MolecularGrid::build(&ctx, mol, settings).expect("grid");
    let values = basis_eval::evaluate(&ctx, basis, &grid.points, true).expect("values");
    XcIntegrator::assemble_parts(
        &ctx,
        functional,
        grid,
        basis,
        true,
        Some(std::sync::Arc::new(values)),
    )
    .expect("integrator")
}

/// The table an integrator from [`prepared`] holds.
fn table(integrator: &XcIntegrator) -> &BasisValues {
    integrator.table(&Ctx::new()).expect("table")
}

/// Two different positive-semidefinite spin densities that are nobody's SCF
/// solution: sums of outer products of fixed vectors.
fn spin_densities(nbf: usize) -> (Matrix<f64>, Matrix<f64>) {
    let build = |vectors: usize, seed: f64| {
        let mut p = Matrix::zeros(nbf, nbf);
        for k in 0..vectors {
            #[allow(clippy::cast_precision_loss, reason = "small indices")]
            let c: Vec<f64> = (0..nbf)
                .map(|mu| ((mu as f64 + 1.3) * (k as f64 + seed)).sin() * 0.5 + 0.1)
                .collect();
            for mu in 0..nbf {
                for nu in 0..nbf {
                    p.set(mu, nu, p.get(mu, nu) + c[mu] * c[nu]);
                }
            }
        }
        p
    };
    (build(3, 0.7), build(2, 1.9))
}

/// The table route's quadrature on an integrator from [`prepared`]: the
/// point-by-point reference.
fn table_route(integrator: &XcIntegrator, ctx: &Ctx, densities: Densities<'_>) -> XcValue {
    integrator
        .kernel(table(integrator))
        .quadrature_with_kinetic(ctx, densities)
        .expect("table route")
}

fn same_bits(label: &str, got: &Matrix<f64>, want: &Matrix<f64>) {
    assert_eq!(got.rows(), want.rows(), "{label}: shape");
    for mu in 0..got.rows() {
        for nu in 0..got.cols() {
            let (a, b) = (got.get(mu, nu), want.get(mu, nu));
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}[{mu},{nu}]: {a:.17e} vs {b:.17e}"
            );
        }
    }
}

/// `∫ τ_σ = Tr(P^σ T)`, with `T` the analytic kinetic-energy matrix.
///
/// Integration by parts turns `½∫∇φ_μ·∇φ_ν` into `⟨μ|−½∇²|ν⟩`, which the
/// integral engine computes in closed form and which shares nothing with the
/// grid, the basis-gradient table or the contraction here. A factor of two, a
/// transposed gradient index or a missing axis in `τ` all fail it.
#[test]
fn the_kinetic_energy_density_integrates_to_the_kinetic_energy() {
    let mol = water();
    let (basis, density) = converged(&mol);
    let half = density.axpy(-0.5, &density).expect("half");
    let nbf = basis.n_functions();
    let kinetic_matrix = MdEngine::new()
        .one_electron(
            &Ctx::new(),
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .expect("kinetic");
    let mut exact = 0.0;
    for mu in 0..nbf {
        for nu in 0..nbf {
            exact += half.get(mu, nu) * kinetic_matrix.get(mu, nu);
        }
    }

    let mut previous = f64::INFINITY;
    for settings in [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings::fine(),
    ] {
        let integrator = prepared(Box::new(Scan), &mol, &basis, settings);
        let mut buffer = vec![0.0; nbf];
        let mut integral = 0.0;
        let values = table(&integrator);
        for p in 0..integrator.grid.len() {
            let gradients = values.gradients_at(p).expect("gradients");
            integral += integrator.grid.weights[p] * kinetic_density(&half, gradients, &mut buffer);
        }
        let error = (integral - exact).abs();
        println!(
            "∫τ on ({}, {}): {integral:.10} against Tr(PT) = {exact:.10}, error {error:.2e}",
            settings.radial, settings.angular_degree
        );
        assert!(
            error < previous,
            "the error grew to {error:e} on refinement"
        );
        previous = error;
    }
    assert!(previous < 1e-5, "the fine grid leaves {previous:e}");
}

/// The quadrature as one serial loop, written out from the formulas.
fn serial_reference(
    integrator: &XcIntegrator,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> (f64, Matrix<f64>, Matrix<f64>) {
    let values = table(integrator);
    let nbf = values.nbf;
    let kernel = integrator.kernel(values);
    let mut scratch = Scratch::new(nbf);
    let mut energy = 0.0;
    let mut v_alpha = Matrix::zeros(nbf, nbf);
    let mut v_beta = Matrix::zeros(nbf, nbf);
    for p in 0..integrator.grid.len() {
        let phi = values.row(p);
        let weight = integrator.grid.weights[p];
        let grads = values.gradients_at(p).expect("gradients");
        let rho_a = quadratic_form(alpha, phi, &mut scratch.row);
        let rho_b = quadratic_form(beta, phi, &mut scratch.row);
        let grad_a = kernel.density_gradient(alpha, p, phi, &mut scratch);
        let grad_b = kernel.density_gradient(beta, p, phi, &mut scratch);
        let tau_a = kinetic_density(alpha, grads, &mut scratch.row);
        let tau_b = kinetic_density(beta, grads, &mut scratch.row);
        let point = Density {
            rho_alpha: rho_a,
            rho_beta: rho_b,
            sigma_aa: dot3(grad_a, grad_a),
            sigma_ab: dot3(grad_a, grad_b),
            sigma_bb: dot3(grad_b, grad_b),
        };
        if point.total() < DENSITY_CUTOFF {
            continue;
        }
        let evaluated = integrator.functional.evaluate_kinetic(
            &point,
            &Kinetic {
                tau_alpha: tau_a,
                tau_beta: tau_b,
            },
        );
        let value = evaluated.value;
        energy += weight * value.e;
        let vector_a = axpy3(2.0 * value.v_sigma_aa, grad_a, value.v_sigma_ab, grad_b);
        let vector_b = axpy3(2.0 * value.v_sigma_bb, grad_b, value.v_sigma_ab, grad_a);
        for mu in 0..nbf {
            let grad_mu = values.gradient(p, mu);
            for nu in 0..nbf {
                let grad_nu = values.gradient(p, nu);
                let combined = [
                    phi[mu] * grad_nu[0] + phi[nu] * grad_mu[0],
                    phi[mu] * grad_nu[1] + phi[nu] * grad_mu[1],
                    phi[mu] * grad_nu[2] + phi[nu] * grad_mu[2],
                ];
                let product = phi[mu] * phi[nu];
                let kinetic = dot3(grad_mu, grad_nu);
                let term_a = (weight * value.v_rho_alpha) * product
                    + weight * dot3(vector_a, combined)
                    + (0.5 * weight * evaluated.v_tau_alpha) * kinetic;
                let term_b = (weight * value.v_rho_beta) * product
                    + weight * dot3(vector_b, combined)
                    + (0.5 * weight * evaluated.v_tau_beta) * kinetic;
                v_alpha.set(mu, nu, v_alpha.get(mu, nu) + term_a);
                v_beta.set(mu, nu, v_beta.get(mu, nu) + term_b);
            }
        }
    }
    (energy, v_alpha, v_beta)
}

/// The table route's two-pass parallel quadrature is the serial loop, bit for
/// bit; its closed-shell shortcut is the general path, bit for bit; and
/// neither moves with the thread count. This is what makes it a reference.
#[test]
fn the_table_route_is_the_serial_loop_on_any_number_of_threads() {
    let mol = water();
    let (basis, density) = converged(&mol);
    let half = density.axpy(-0.5, &density).expect("half");
    let quarter = half.axpy(-0.5, &half).expect("quarter");
    let ctx = Ctx::new();
    let integrator = prepared(Box::new(Scan), &mol, &basis, GridSettings::coarse());

    let (energy, v_alpha, v_beta) = serial_reference(&integrator, &half, &quarter);
    let in_pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                table_route(
                    &integrator,
                    &ctx,
                    Densities::Open {
                        alpha: &half,
                        beta: &quarter,
                    },
                )
            })
    };
    for threads in [1, 2, 3, 8] {
        let got = in_pool(threads);
        assert_eq!(
            got.energy.to_bits(),
            energy.to_bits(),
            "{threads} threads: {:.17e} vs {energy:.17e}",
            got.energy
        );
        same_bits(
            &format!("V_alpha on {threads} threads"),
            got.potential.alpha(),
            &v_alpha,
        );
        same_bits(
            &format!("V_beta on {threads} threads"),
            got.potential.beta(),
            &v_beta,
        );
    }

    let general = table_route(
        &integrator,
        &ctx,
        Densities::Open {
            alpha: &half,
            beta: &half,
        },
    );
    let closed = table_route(&integrator, &ctx, Densities::Closed(&half));
    assert_eq!(closed.energy.to_bits(), general.energy.to_bits());
    assert_eq!(closed.electrons.to_bits(), general.electrons.to_bits());
    same_bits(
        "closed V",
        closed.potential.alpha(),
        general.potential.alpha(),
    );
    same_bits(
        "general V_beta",
        general.potential.beta(),
        general.potential.alpha(),
    );
    assert!(matches!(closed.potential, XcPotential::Same(_)));
    assert!(general.potential.alpha().is_symmetric(1e-13));
    // The electron count is the density-only pass's, exactly.
    let electrons = integrator
        .kernel(table(&integrator))
        .electrons(&ctx, &half, &half)
        .expect("electrons");
    assert_eq!(electrons.to_bits(), general.electrons.to_bits());
}

/// Water in cc-pVDZ on the coarse grid, with a table: solid-harmonic `d`
/// shells and general contractions, so the blocked route screens.
fn water_dz(functional: Box<dyn Functional>) -> XcIntegrator {
    let mol = water();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    prepared(functional, &mol, &basis, GridSettings::coarse())
}

/// The largest difference between two matrices, relative to the largest
/// element of the second.
fn relative_difference(got: &Matrix<f64>, want: &Matrix<f64>) -> f64 {
    let scale = want.as_slice().iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    got.as_slice()
        .iter()
        .zip(want.as_slice())
        .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()))
        / scale
}

/// The blocked route — what an SCF iteration runs — is the table route
/// within rounding: energy, electron count and both spin potentials, open
/// and closed, for every kind of `τ` functional the crate has (SCAN, r2SCAN,
/// a global hybrid of it, and the semilocal part of ωB97M-V).
///
/// The two share the point convention (`point_term`) and nothing else: the
/// table route contracts one point at a time from the unscreened table, the
/// blocked route forms `ρ`, `∇ρ` and `τ` from GEMMs over screened blocks and
/// assembles the potential as `Φ·Aᵀ + Σ_k ∂_kΦ·B_kᵀ`. A factor, an axis or a
/// transposition wrong in either `τ` or its potential term fails by the size
/// of the term. The densities are unequal and are nobody's SCF solution.
///
/// The blocked route's own contracts are asserted beside it: the closed
/// shell is bitwise the alpha half of the general path, the electron count
/// is bitwise the evaluation's, and nothing moves with the thread count.
#[test]
fn the_blocked_route_is_the_table_route_within_rounding() {
    let ctx = Ctx::new();
    let cases: [(&str, fn() -> Box<dyn Functional>); 4] = [
        ("SCAN", || Box::new(Scan)),
        ("r2SCAN", || Box::new(R2scan)),
        ("r2SCANh", || Box::new(R2scanh)),
        ("wB97M-V", || Box::new(Wb97mV)),
    ];
    for (name, functional) in cases {
        let integrator = water_dz(functional());
        let (alpha, beta) = spin_densities(integrator.nbf);
        // Scaled to a water-like electron count, so the functional is
        // evaluated where it is used.
        let alpha = alpha.axpy(-0.9, &alpha).expect("scale");
        let beta = beta.axpy(-0.9, &beta).expect("scale");

        let table = table_route(
            &integrator,
            &ctx,
            Densities::Open {
                alpha: &alpha,
                beta: &beta,
            },
        );
        let blocked = integrator.evaluate(&ctx, &alpha, &beta).expect("blocked");
        let energy = ((blocked.energy - table.energy) / table.energy).abs();
        let electrons = ((blocked.electrons - table.electrons) / table.electrons).abs();
        let v_alpha = relative_difference(blocked.potential.alpha(), table.potential.alpha());
        let v_beta = relative_difference(blocked.potential.beta(), table.potential.beta());
        println!(
            "{name} open: E {:.12} (rel {energy:.1e}), N rel {electrons:.1e}, V rel {v_alpha:.1e} \
             {v_beta:.1e}",
            blocked.energy
        );
        assert!(energy < 1e-13, "{name}: energy differs by {energy:e}");
        assert!(
            electrons < 1e-13,
            "{name}: electrons differ by {electrons:e}"
        );
        assert!(
            v_alpha < 1e-12 && v_beta < 1e-12,
            "{name}: potentials differ by {v_alpha:e}, {v_beta:e}"
        );
        assert!(blocked.potential.alpha().is_symmetric(0.0));

        let table = table_route(&integrator, &ctx, Densities::Closed(&alpha));
        let closed = integrator.evaluate_closed(&ctx, &alpha).expect("closed");
        let energy = ((closed.energy - table.energy) / table.energy).abs();
        let v = relative_difference(closed.potential.alpha(), table.potential.alpha());
        println!("{name} closed: E rel {energy:.1e}, V rel {v:.1e}");
        assert!(
            energy < 1e-13,
            "{name}: closed energy differs by {energy:e}"
        );
        assert!(v < 1e-12, "{name}: closed potential differs by {v:e}");

        let general = integrator.evaluate(&ctx, &alpha, &alpha).expect("general");
        assert_eq!(closed.energy.to_bits(), general.energy.to_bits());
        assert_eq!(closed.electrons.to_bits(), general.electrons.to_bits());
        same_bits(
            "closed V",
            closed.potential.alpha(),
            general.potential.alpha(),
        );
        same_bits(
            "general V_beta",
            general.potential.beta(),
            general.potential.alpha(),
        );
        assert!(matches!(closed.potential, XcPotential::Same(_)));
        let count = integrator
            .electrons(&ctx, &alpha, &beta)
            .expect("electrons");
        assert_eq!(count.to_bits(), blocked.electrons.to_bits());

        for threads in [1, 2, 3, 8] {
            let again = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| integrator.evaluate(&ctx, &alpha, &beta).expect("blocked"));
            assert_eq!(again.energy.to_bits(), blocked.energy.to_bits());
            same_bits(
                &format!("{name} V_alpha on {threads} threads"),
                again.potential.alpha(),
                blocked.potential.alpha(),
            );
            same_bits(
                &format!("{name} V_beta on {threads} threads"),
                again.potential.beta(),
                blocked.potential.beta(),
            );
        }
    }
}

/// The largest element of the alpha-spin `τ` term of the potential,
/// accumulated on its own.
fn largest_kinetic_element(
    integrator: &XcIntegrator,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
) -> f64 {
    let values = table(integrator);
    let nbf = values.nbf;
    let kernel = integrator.kernel(values);
    let mut scratch = Scratch::new(nbf);
    let mut alone: Matrix<f64> = Matrix::zeros(nbf, nbf);
    for p in 0..integrator.grid.len() {
        let phi = values.row(p);
        let grads = values.gradients_at(p).expect("gradients");
        let rho_a = quadratic_form(alpha, phi, &mut scratch.row);
        let rho_b = quadratic_form(beta, phi, &mut scratch.row);
        if rho_a + rho_b < DENSITY_CUTOFF {
            continue;
        }
        let grad_a = kernel.density_gradient(alpha, p, phi, &mut scratch);
        let grad_b = kernel.density_gradient(beta, p, phi, &mut scratch);
        let evaluated = Scan.evaluate_kinetic(
            &Density {
                rho_alpha: rho_a,
                rho_beta: rho_b,
                sigma_aa: dot3(grad_a, grad_a),
                sigma_ab: dot3(grad_a, grad_b),
                sigma_bb: dot3(grad_b, grad_b),
            },
            &Kinetic {
                tau_alpha: kinetic_density(alpha, grads, &mut scratch.row),
                tau_beta: kinetic_density(beta, grads, &mut scratch.row),
            },
        );
        let scale = 0.5 * integrator.grid.weights[p] * evaluated.v_tau_alpha;
        for mu in 0..nbf {
            for nu in 0..nbf {
                let term = scale * dot3(values.gradient(p, mu), values.gradient(p, nu));
                alone.set(mu, nu, alone.get(mu, nu) + term);
            }
        }
    }
    alone.as_slice().iter().fold(0.0, |a, v| a.max(v.abs()))
}

/// The potential is the derivative of the energy with respect to each element
/// of each spin's density matrix, `τ` term included.
///
/// One element is displaced at a time, which is why `τ`, like `∇ρ`, is
/// written without assuming a symmetric matrix. The densities are unequal and
/// are not an SCF solution, so nothing cancels. A `τ` term dropped, halved or
/// doubled fails by an amount of the order of the term itself, which the
/// second assertion shows is thousands of times the tolerance.
#[test]
fn the_potential_is_the_derivative_of_the_energy() {
    let mol = hydroxyl();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let nbf = basis.n_functions();
    let (alpha, beta) = spin_densities(nbf);
    let ctx = Ctx::new();
    let integrator = prepared(Box::new(Scan), &mol, &basis, GridSettings::coarse());
    let reference = integrator.evaluate(&ctx, &alpha, &beta).expect("xc");

    let mut worst: f64 = 0.0;
    let mut worst_coarse_step: f64 = 0.0;
    let mut largest: f64 = 0.0;
    for (mu, nu) in [
        (0, 0),
        (1, 1),
        (0, 1),
        (1, 0),
        (2, 5),
        (3, 4),
        (4, 4),
        (5, 2),
        (5, 5),
    ] {
        for spin in 0..2 {
            let analytic = if spin == 0 {
                reference.potential.alpha().get(mu, nu)
            } else {
                reference.potential.beta().get(mu, nu)
            };
            // Fourth-order central difference in the single element, at a
            // ladder of steps. SCAN is stiff in `α`, and a step that suits one
            // element carries another across the switch: at `1e-3` the
            // difference is wrong in the third figure for a core element and
            // exact to nine for a valence one. A wrong potential agrees at no
            // step.
            let difference = |step: f64| {
                let displaced = |k: f64| {
                    let (mut a, mut b) = (alpha.clone(), beta.clone());
                    let target = if spin == 0 { &mut a } else { &mut b };
                    target.set(mu, nu, target.get(mu, nu) + k * step);
                    integrator.evaluate(&ctx, &a, &b).expect("xc").energy
                };
                (8.0 * (displaced(1.0) - displaced(-1.0)) - (displaced(2.0) - displaced(-2.0)))
                    / (12.0 * step)
            };
            let gap = [1e-4, 1e-5, 1e-6]
                .into_iter()
                .map(|step| (difference(step) - analytic).abs())
                .fold(f64::INFINITY, f64::min);
            worst_coarse_step = worst_coarse_step.max((difference(1e-3) - analytic).abs());
            worst = worst.max(gap);
            largest = largest.max(analytic.abs());
            assert!(
                gap < 2e-8,
                "V[{spin}][{mu},{nu}] is {analytic:.12} and ∂E/∂P misses it by {gap:.3e}"
            );
        }
    }
    println!(
        "energy–potential consistency: worst gap {worst:.2e} on elements up to {largest:.3} \
         (with a single step of 1e-3: {worst_coarse_step:.2e})"
    );

    // The τ term is not small: without it the same check would fail.
    let tau_term = largest_kinetic_element(&integrator, &alpha, &beta);
    assert!(
        tau_term > 1e3 * worst.max(1e-12) && tau_term > 1e-3,
        "the τ term peaks at {tau_term:.3e} against a gap of {worst:.3e}"
    );
    assert!(reference.potential.alpha().is_symmetric(1e-13));
    assert!(reference.potential.beta().is_symmetric(1e-13));
    println!("largest element of the τ term alone: {tau_term:.3e}");
}

/// A functional that does not read `τ`, sent down this path, gives what the
/// pinned density-and-gradient path gives.
///
/// The two are separate code, so this is what ties them together: the same
/// densities, gradients, cutoffs and fold order, with a `τ` term that is
/// exactly zero. Compared as numbers — adding `±0` can flip the sign of a
/// zero, which is the only difference adding nothing can make.
#[test]
#[allow(
    clippy::float_cmp,
    reason = "exact equality up to the sign of zero is the claim"
)]
fn a_gga_through_the_kinetic_path_is_the_pinned_quadrature() {
    let mol = water();
    let (basis, density) = converged(&mol);
    let half = density.axpy(-0.5, &density).expect("half");
    let quarter = half.axpy(-0.5, &half).expect("quarter");
    let ctx = Ctx::new();
    let integrator = prepared(Box::new(Pbe), &mol, &basis, GridSettings::coarse());
    // The pinned table-route quadrature, which the `τ` route extends; the
    // SCF route of a GGA is a different arithmetic (`blocked.rs`).
    let values = table(&integrator);
    let pinned = integrator
        .kernel(values)
        .quadrature(
            &ctx,
            Densities::Open {
                alpha: &half,
                beta: &quarter,
            },
        )
        .expect("xc");
    let through = integrator
        .kernel(values)
        .quadrature_with_kinetic(
            &ctx,
            Densities::Open {
                alpha: &half,
                beta: &quarter,
            },
        )
        .expect("xc");
    assert_eq!(pinned.energy.to_bits(), through.energy.to_bits());
    assert_eq!(pinned.electrons.to_bits(), through.electrons.to_bits());
    for (a, b) in [
        (pinned.potential.alpha(), through.potential.alpha()),
        (pinned.potential.beta(), through.potential.beta()),
    ] {
        assert!(
            a.as_slice().iter().zip(b.as_slice()).all(|(x, y)| x == y),
            "the potentials differ"
        );
    }
}

/// The nuclear gradient is the derivative of the quadrature energy at a fixed
/// density: basis functions, grid points and Becke weights all moving.
///
/// Nothing sits between the formula and its finite difference — no SCF, no
/// stationarity — and the density is spin-polarised with `∇ρ_α ≠ ∇ρ_β` and
/// `τ_α ≠ τ_β`, so the term this file adds, `(∂e/∂τ_σ) ∂τ_σ/∂R`, which
/// contracts the second derivatives of the basis functions, cannot hide
/// behind the others. PBE on the same density is the control: it runs the
/// same code with the term absent and must reach the same floor.
#[test]
fn the_nuclear_gradient_is_the_derivative_of_the_energy_at_a_fixed_density() {
    let mol = hydroxyl();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let (alpha, beta) = spin_densities(basis.n_functions());
    let ctx = Ctx::new();
    let settings = GridSettings::coarse();
    let make: [(&str, fn() -> Box<dyn Functional>); 2] =
        [("PBE", || Box::new(Pbe)), ("SCAN", || Box::new(Scan))];
    for (name, functional) in make {
        let integrator = prepared(functional(), &mol, &basis, settings);
        let terms = integrator
            .gradient_terms(&ctx, &basis, &alpha, &beta)
            .expect("gradient");
        let analytic = terms.total();
        let numerical = numerical_gradient(&ctx, &mol, 1e-4, &|ctx: &Ctx, moved: &Molecule| {
            let basis = BasisSet::build("STO-3G", moved)?;
            Ok(prepared(functional(), moved, &basis, settings)
                .evaluate(ctx, &alpha, &beta)?
                .energy)
        })
        .expect("numerical");
        let mut worst: f64 = 0.0;
        let mut largest: f64 = 0.0;
        for (atom, triple) in analytic.iter().enumerate() {
            for (axis, &component) in triple.iter().enumerate() {
                worst = worst.max((component - numerical.components[atom][axis]).abs());
                largest = largest.max(component.abs());
            }
        }
        println!(
            "fixed density, {name}: gradient gap {worst:.3e} on components up to {largest:.3}"
        );
        assert!(largest > 1e-2, "{name}: the fixture exercises nothing");
        assert!(
            worst < 2e-7,
            "{name}: the XC gradient misses its own derivative by {worst:.3e}"
        );
        // Translating the whole molecule changes nothing.
        for axis in 0..3 {
            let net: f64 = analytic.iter().map(|t| t[axis]).sum();
            assert!(net.abs() < 1e-9, "{name}: net force {net:e} along {axis}");
        }
        assert_eq!(function_atoms(&basis).len(), basis.n_functions());
    }
}

/// A functional that returns a non-finite `∂e/∂τ` is a named error, the
/// reservation is what the quote says, an exhausted budget refuses, and a
/// cancelled run returns nothing.
#[test]
fn failures_are_errors_and_resources_are_accounted() {
    #[derive(Debug)]
    struct Poisoned;
    impl Functional for Poisoned {
        fn name(&self) -> &'static str {
            "poisoned"
        }
        fn needs_gradient(&self) -> bool {
            true
        }
        fn needs_kinetic(&self) -> bool {
            true
        }
        fn evaluate(&self, _density: &Density) -> Value {
            Value::default()
        }
        fn evaluate_kinetic(&self, _density: &Density, _kinetic: &Kinetic) -> MetaValue {
            MetaValue {
                v_tau_beta: f64::INFINITY,
                ..MetaValue::default()
            }
        }
    }

    let mol = water();
    let (basis, density) = converged(&mol);
    let half = density.axpy(-0.5, &density).expect("half");
    let ctx = Ctx::new();

    let poisoned = prepared(Box::new(Poisoned), &mol, &basis, GridSettings::coarse());
    let error = poisoned
        .evaluate_closed(&ctx, &half)
        .expect_err("non-finite");
    assert_eq!(error.code(), "NUMERIC");
    let error = poisoned
        .gradient_terms(&ctx, &basis, &half, &half)
        .expect_err("non-finite");
    assert_eq!(error.code(), "NUMERIC");

    // The table route reserves its per-point terms, as quoted.
    let integrator = prepared(Box::new(Scan), &mol, &basis, GridSettings::medium());
    let points = integrator.grid.len();
    let bytes = quadrature_workspace_bytes_with_kinetic(points).expect("quote");
    assert_eq!(
        bytes,
        quadrature_workspace_bytes(points).expect("quote") + 16 * points as u64
    );
    assert!(bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD);
    let closed = Densities::Closed(&half);
    let exact = Ctx::new().with_memory_limit(bytes);
    table_route(&integrator, &exact, closed);
    assert_eq!(exact.memory().used(), 0, "the reservation was not returned");
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = integrator
        .kernel(table(&integrator))
        .quadrature_with_kinetic(&short, closed)
        .expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert!(quadrature_workspace_bytes_with_kinetic(usize::MAX).is_err());

    // The blocked route reserves its block scratch, as quoted: a function of
    // the basis alone, on one large enough to be accounted at all.
    let larger = water_dz(Box::new(Scan));
    let m = larger.nbf;
    let mut p = Matrix::zeros(m, m);
    for mu in 0..m {
        p.set(mu, mu, 0.2);
    }
    for (open, run) in [
        (
            false,
            &(|ctx: &Ctx| larger.evaluate_closed(ctx, &p)) as &dyn Fn(&Ctx) -> Result<XcValue>,
        ),
        (true, &|ctx: &Ctx| larger.evaluate(ctx, &p, &p)),
    ] {
        let quote =
            crate::xc::scf_workspace_bytes_with_kinetic(&larger.basis, open).expect("quote");
        assert!(quote > crate::xc::scf_workspace_bytes(&larger.basis, open, true).expect("quote"));
        assert!(quote >= qemicore_common::ctx::MemoryBudget::THRESHOLD);
        let exact = Ctx::new().with_memory_limit(quote);
        run(&exact).expect("fits exactly");
        assert_eq!(exact.memory().used(), 0, "the reservation was not returned");
        let short = Ctx::new().with_memory_limit(quote - 1);
        match run(&short).expect_err("one byte short") {
            QError::MemoryExceeded {
                requested_bytes,
                available_bytes,
            } => assert_eq!((requested_bytes, available_bytes), (quote, quote - 1)),
            other => panic!("{other:?}"),
        }
        assert_eq!(short.memory().used(), 0);
    }

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let error = integrator
        .evaluate_closed(&cancelled, &half)
        .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    let error = integrator
        .gradient_terms(&cancelled, &basis, &half, &half)
        .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
}
