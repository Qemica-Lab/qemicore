//! CASSCF on a selected wavefunction (`casscf::run_selected`) against the
//! complete-active-space calculation it approximates.
//!
//! With `ε₁ = 0` the selected space is the whole sector and the result must
//! be the dense route's; with `ε₁ > 0` the energy is variational in a
//! smaller space, so it lies above and comes down as `ε₁` does. The
//! gradient — active–active rotations included — is checked against
//! central differences of the energy of the frozen determinant list. No
//! external reference exists for systems this small: every comparison is
//! against this crate's own dense CASSCF, selected CI and finite
//! differences. Every active space is at most four electrons in four
//! orbitals.

mod cc_support;

use cc_support::{Molecular, molecular, molecule, rotated};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{
    self, Optimizer, OrbitalHessian, SelectedCasscf, Selection, Settings, StateAverage,
};
use qemicore_corr::sci;
use qemicore_tensor::dense::Matrix;

fn tight() -> Settings {
    Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-7,
        max_iterations: 400,
        ..Settings::default()
    }
}

fn selection(epsilon: f64) -> Selection {
    let defaults = Selection::default();
    Selection {
        sci: sci::Settings {
            epsilon_variational: epsilon,
            epsilon_perturbative: 0.0,
            residual_tolerance: 1e-10,
            ..defaults.sci
        },
        ..defaults
    }
}

fn reference(mol: &Molecular) -> casscf::Reference<'_> {
    reference_with(mol, &mol.coefficients)
}

fn reference_with<'a>(mol: &'a Molecular, coefficients: &'a Matrix<f64>) -> casscf::Reference<'a> {
    casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    }
}

fn water(ctx: &Ctx) -> Molecular {
    let atoms = [
        ("O", [0.0, -0.143_225_816_552, 0.0]),
        ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
    ];
    molecular(ctx, &molecule(&atoms, 0), "6-31G")
}

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn nitrogen(ctx: &Ctx) -> Molecular {
    let atoms = [("N", [0.0; 3]), ("N", [0.0, 0.0, 2.5])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

fn selected(
    ctx: &Ctx,
    mol: &Molecular,
    space: &ActiveSpace,
    sector: Sector,
    settings: Settings,
    selection: &Selection,
) -> SelectedCasscf {
    casscf::run_selected(
        ctx,
        &reference(mol),
        space,
        sector,
        None,
        &[],
        settings,
        selection,
    )
    .expect("selected casscf")
}

/// `C_act C_actᵀ`: the active subspace, whatever basis spans it.
fn active_projector(coefficients: &Matrix<f64>, space: &ActiveSpace) -> Matrix<f64> {
    let nbf = coefficients.rows();
    let mut out = Matrix::square(nbf);
    for &k in &space.active {
        for mu in 0..nbf {
            for nu in 0..nbf {
                let value = out.get(mu, nu) + coefficients.get(mu, k) * coefficients.get(nu, k);
                out.set(mu, nu, value);
            }
        }
    }
    out
}

/// A matrix over water's 6-31G functions reflected in the plane `x = 0`
/// that exchanges the hydrogens: the oxygen `p_x` functions change sign and
/// the two hydrogens' functions change places.
fn water_mirror_image(matrix: &Matrix<f64>) -> Matrix<f64> {
    // O: 1s, 2s, 2p(x, y, z), 3s, 3p(x, y, z); then two s functions on
    // each hydrogen.
    let image = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 9, 10];
    let sign = |k: usize| if k == 2 || k == 6 { -1.0 } else { 1.0 };
    assert_eq!(matrix.rows(), image.len());
    let mut out = Matrix::square(image.len());
    for mu in 0..image.len() {
        for nu in 0..image.len() {
            out.set(
                image[mu],
                image[nu],
                sign(mu) * sign(nu) * matrix.get(mu, nu),
            );
        }
    }
    out
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}

const PAIR: Sector = Sector { alpha: 1, beta: 1 };
const TWO_PAIRS: Sector = Sector { alpha: 2, beta: 2 };

#[test]
fn the_whole_sector_selected_is_the_dense_casscf() {
    let ctx = Ctx::new();
    let water = water(&ctx);
    let lih = lih(&ctx);
    for (name, mol, electrons, orbitals, sector, mirrored) in [
        ("LiH CAS(2,2)", &lih, 2, 2, PAIR, false),
        ("water CAS(2,2)", &water, 2, 2, PAIR, false),
        ("water CAS(4,4)", &water, 4, 4, TWO_PAIRS, false),
        (
            "water CAS(4,4) M_S = 1",
            &water,
            4,
            4,
            Sector { alpha: 3, beta: 1 },
            true,
        ),
    ] {
        let space = active::window(mol.occupied, mol.nmo(), electrons, orbitals).expect("window");
        let dense = casscf::run(&ctx, &reference(mol), &space, sector, tight()).expect("dense");
        let sparse = selected(&ctx, mol, &space, sector, tight(), &selection(0.0));
        let gap = (sparse.energy_total - dense.energy_total).abs();
        let ours = active_projector(&sparse.coefficients, &space);
        let theirs = active_projector(&dense.coefficients, &space);
        let same = largest_difference(ours.as_slice(), theirs.as_slice());
        // A solution that breaks the molecule's mirror symmetry has an
        // image of the same energy, and which of the two an optimisation
        // reaches is its path's business: the subspace is compared with
        // both.
        let image = mirrored
            .then(|| largest_difference(ours.as_slice(), water_mirror_image(&theirs).as_slice()));
        println!("  active subspace against the dense one {same:.2e}, its mirror image {image:?}");
        let subspace = image.map_or(same, |image| image.min(same));
        println!(
            "{name}: dense {:.12} ({} iterations), selected {:.12} ({} iterations, {} spaces), \
             |difference| {gap:.2e}, active subspace {subspace:.2e}",
            dense.energy_total,
            dense.iterations,
            sparse.energy_total,
            sparse.iterations,
            sparse.selections.len()
        );
        assert!(gap < 1e-8, "{name}: {gap:e}");
        assert!(subspace < 1e-5, "{name}: {subspace:e}");
        // A zero threshold selects every determinant the state is coupled
        // to. One that symmetry decouples exactly stays out, and the space
        // is then the state's symmetry block: the same energy, with the
        // active–active rotations still parameters. When the space is the
        // whole sector it is the dense route's list and they are not.
        if sparse.wavefunction.complete() {
            assert_eq!(
                sparse.wavefunction.determinants, dense.wavefunction.determinants,
                "{name}"
            );
            assert_eq!(sparse.active_rotations, 0, "{name}");
            assert_eq!(sparse.rotations, dense.rotations, "{name}");
        } else {
            assert_eq!(sparse.rotations, dense.rotations + sparse.active_rotations);
        }
        assert!(sparse.reselections <= 1, "{name}");
        assert!(
            largest_difference(&sparse.natural_occupations, &dense.natural_occupations) < 1e-6,
            "{name}"
        );
        assert!((sparse.spin_squared - dense.spin_squared).abs() < 1e-7);
        let correction = sparse.perturbative.expect("correction");
        assert!(correction.energy_pt2.abs() < 1e-12, "{name}");
    }
}

#[test]
fn the_energy_falls_to_the_exact_one_as_the_threshold_does() {
    let ctx = Ctx::new();
    for (name, mol) in [("water 6-31G", water(&ctx)), ("N2 STO-3G", nitrogen(&ctx))] {
        let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
        let exact = casscf::run(&ctx, &reference(&mol), &space, TWO_PAIRS, tight())
            .expect("dense")
            .energy_total;
        println!("{name} CAS(4,4): exact {exact:.12}");
        println!(
            "  eps1      determinants  E_var            E_var - exact  E_PT2        spaces  \
             iterations  aa rotations"
        );
        let mut previous = f64::INFINITY;
        let mut smallest = usize::MAX;
        for epsilon in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 0.0] {
            let settings = Settings {
                optimizer: Optimizer::QuasiNewton,
                ..tight()
            };
            let result = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &selection(epsilon));
            let error = result.energy_total - exact;
            let correction = result.perturbative.expect("correction");
            println!(
                "  {epsilon:<8.0e}  {:>12}  {:.12}  {error:>13.3e}  {:>11.3e}  {:>6}  {:>10}  \
                 {:>12}",
                result.wavefunction.dimension(),
                result.energy_total,
                correction.energy_pt2,
                result.selections.len(),
                result.iterations,
                result.active_rotations,
            );
            // Variational in a subspace: never below the complete space.
            assert!(error > -1e-9, "{name} at {epsilon:e}: {error:e}");
            assert!(
                result.energy_total <= previous + 1e-9,
                "{name} at {epsilon:e}: {} after {previous}",
                result.energy_total
            );
            assert!(correction.energy_pt2 <= 0.0);
            // The energy never rose on the way: not within a space, and not
            // when a space was enlarged.
            for pair in result.history.windows(2) {
                assert!(
                    pair[1].energy <= pair[0].energy + 1e-10,
                    "{name} at {epsilon:e}: {pair:?}"
                );
            }
            assert_eq!(
                result.reselections as usize + 1,
                result.selections.len(),
                "{name}"
            );
            assert_eq!(
                result.selections.last().expect("a space").dimension,
                result.wavefunction.dimension()
            );
            previous = result.energy_total;
            smallest = smallest.min(result.wavefunction.dimension());
            if epsilon == 0.0 {
                assert!(error.abs() < 1e-8, "{name}: {error:e}");
            }
        }
        // The ladder did leave the complete space.
        assert!(smallest < 36, "{name}: {smallest}");
    }
}

/// The energy of the frozen list at orbitals with columns `p` and `a` of
/// `coefficients` rotated by `angle`.
fn frozen_energy(
    ctx: &Ctx,
    mol: &Molecular,
    space: &ActiveSpace,
    coefficients: &Matrix<f64>,
    list: &[u64],
    selection: &Selection,
    (a, p): (usize, usize),
    angle: f64,
) -> f64 {
    let turned = rotated(coefficients, p, a, angle);
    casscf::selected_orbital_gradient(
        ctx,
        &reference_with(mol, &turned),
        space,
        TWO_PAIRS,
        0,
        list,
        selection,
    )
    .expect("gradient")
    .energy
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one converged calculation, differentiated away from convergence and at it"
)]
fn the_gradient_of_a_frozen_list_is_its_finite_difference_and_vanishes_at_convergence() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let chosen = selection(1e-2);
    let settings = Settings {
        optimizer: Optimizer::QuasiNewton,
        ..tight()
    };
    let result = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &chosen);
    let list = &result.wavefunction.determinants;
    assert!(!result.wavefunction.complete());
    assert_eq!(result.active_rotations, 6);

    // Away from convergence — the Hartree–Fock orbitals, the converged
    // list — every element against a central difference.
    let step = 1e-4;
    let analytic = casscf::selected_orbital_gradient(
        &ctx,
        &reference(&mol),
        &space,
        TWO_PAIRS,
        0,
        list,
        &chosen,
    )
    .expect("gradient");
    let is_active = |k: usize| space.active.contains(&k);
    let mut worst = 0.0_f64;
    let mut largest_active = 0.0_f64;
    let mut active_pairs = 0;
    for (&pair, &value) in analytic.rotations.iter().zip(&analytic.values) {
        let both_active = is_active(pair.0) && is_active(pair.1);
        // Every active–active pair, and a sample of the others.
        if !both_active && (pair.0 + pair.1) % 5 != 0 {
            continue;
        }
        let up = frozen_energy(
            &ctx,
            &mol,
            &space,
            &mol.coefficients,
            list,
            &chosen,
            pair,
            step,
        );
        let down = frozen_energy(
            &ctx,
            &mol,
            &space,
            &mol.coefficients,
            list,
            &chosen,
            pair,
            -step,
        );
        let numeric = (up - down) / (2.0 * step);
        worst = worst.max((numeric - value).abs());
        if both_active {
            active_pairs += 1;
            largest_active = largest_active.max(value.abs());
        }
    }
    println!(
        "Hartree-Fock orbitals: gradient against central differences {worst:.2e}; largest \
         active-active element {largest_active:.2e} over {active_pairs} pairs"
    );
    assert_eq!(active_pairs, 6);
    assert!(worst < 1e-6, "{worst:e}");
    // The active–active gradient is a real one: not rounding.
    assert!(largest_active > 1e-4, "{largest_active:e}");

    // At convergence: every active–active derivative of the frozen-list
    // energy vanishes, analytically and by difference.
    let converged = casscf::selected_orbital_gradient(
        &ctx,
        &reference_with(&mol, &result.coefficients),
        &space,
        TWO_PAIRS,
        0,
        list,
        &chosen,
    )
    .expect("gradient");
    assert!((converged.energy - result.energy_total).abs() < 1e-10);
    let mut worst_analytic = 0.0_f64;
    let mut worst_numeric = 0.0_f64;
    for (&pair, &value) in converged.rotations.iter().zip(&converged.values) {
        worst_analytic = worst_analytic.max(value.abs());
        if !(is_active(pair.0) && is_active(pair.1)) {
            continue;
        }
        let up = frozen_energy(
            &ctx,
            &mol,
            &space,
            &result.coefficients,
            list,
            &chosen,
            pair,
            step,
        );
        let down = frozen_energy(
            &ctx,
            &mol,
            &space,
            &result.coefficients,
            list,
            &chosen,
            pair,
            -step,
        );
        worst_numeric = worst_numeric.max(((up - down) / (2.0 * step)).abs());
    }
    println!(
        "converged orbitals: largest gradient element {worst_analytic:.2e}; largest \
         active-active central difference {worst_numeric:.2e}"
    );
    assert!(worst_analytic < 1e-6, "{worst_analytic:e}");
    assert!(worst_numeric < 1e-6, "{worst_numeric:e}");
}

#[test]
fn the_result_is_the_selected_ci_of_its_own_orbitals() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let chosen = selection(1e-2);
    let settings = Settings {
        optimizer: Optimizer::QuasiNewton,
        ..tight()
    };
    let result = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &chosen);
    // Selection from the returned list at the returned orbitals adds
    // nothing, and its energies are the ones reported.
    let again = sci::run_with(
        &ctx,
        &result.active_hamiltonian,
        TWO_PAIRS,
        &result.wavefunction.determinants,
        &chosen.sci,
        &chosen.options,
    )
    .expect("sci");
    assert_eq!(again.determinants, result.wavefunction.determinants);
    assert!((again.energy_variational - result.energy_electronic).abs() < 1e-10);
    let correction = result.perturbative.expect("correction");
    assert!((again.energy_pt2 - correction.energy_pt2).abs() < 1e-12);
    assert!(correction.energy_pt2 < 0.0);
    assert!((correction.energy_total - result.energy_total - correction.energy_pt2).abs() < 1e-12);
    assert!(correction.external_determinants > 0);
    // The densities are the variational state's: E_var, not E_var + E_PT2.
    let m = 4;
    let h = &result.active_hamiltonian;
    let mut energy = h.core_energy;
    for t in 0..m {
        for u in 0..m {
            energy += h.one_body.get(t, u)
                * (result.density.alpha.get(t, u) + result.density.beta.get(t, u));
            for v in 0..m {
                for w in 0..m {
                    let index = ((t * m + u) * m + v) * m + w;
                    energy += 0.5 * h.two_body[index] * result.two_particle_density[index];
                }
            }
        }
    }
    assert!((energy - result.energy_electronic).abs() < 1e-9);
    assert!((energy - result.energy_electronic - correction.energy_pt2).abs() > 1e-6);
    // Closed under spin flips by default: a singlet.
    assert!(result.spin_squared.abs() < 1e-8, "{}", result.spin_squared);
    // The budget names the selection error beside the convergence term.
    assert_eq!(result.budget.terms.len(), 2);

    // Without the correction nothing is reported and the omission is named.
    let bare = selected(
        &ctx,
        &mol,
        &space,
        TWO_PAIRS,
        settings,
        &Selection {
            perturbative: false,
            ..chosen
        },
    );
    assert!(bare.perturbative.is_none());
    assert_eq!(bare.energy_total.to_bits(), result.energy_total.to_bits());
    assert!(
        bare.budget
            .omitted
            .iter()
            .any(|line| line.contains("selection error"))
    );
}

#[test]
fn the_optimisers_and_hessian_forms_agree_on_a_selected_space() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let chosen = selection(1e-2);
    let mut energies = Vec::new();
    for (name, optimizer, hessian) in [
        (
            "default, stored",
            Optimizer::FixedDensity,
            OrbitalHessian::Stored,
        ),
        (
            "default, applied",
            Optimizer::FixedDensity,
            OrbitalHessian::Applied,
        ),
        (
            "quasi-newton, stored",
            Optimizer::QuasiNewton,
            OrbitalHessian::Stored,
        ),
        (
            "quasi-newton, applied",
            Optimizer::QuasiNewton,
            OrbitalHessian::Applied,
        ),
    ] {
        let settings = Settings {
            optimizer,
            hessian,
            ..tight()
        };
        let result = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &chosen);
        println!(
            "{name}: {:.12}, {} determinants, {} spaces, {} iterations, gradient {:.1e}",
            result.energy_total,
            result.wavefunction.dimension(),
            result.selections.len(),
            result.iterations,
            result.gradient_norm
        );
        assert!(result.gradient_norm <= 1e-7);
        energies.push((name, result.energy_total, result.wavefunction.determinants));
    }
    for (name, energy, determinants) in &energies[1..] {
        assert!((energy - energies[0].1).abs() < 1e-8, "{name}");
        assert_eq!(determinants, &energies[0].2, "{name}");
    }
}

#[test]
fn the_selection_options_are_honoured() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let exact = casscf::run(&ctx, &reference(&mol), &space, TWO_PAIRS, tight())
        .expect("dense")
        .energy_total;
    let settings = Settings {
        optimizer: Optimizer::QuasiNewton,
        ..tight()
    };
    let closed = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &selection(3e-3));
    // Spin closure off: allowed, variational, and no larger a space.
    let open = Selection {
        options: sci::Options::default(),
        ..selection(3e-3)
    };
    let unclosed = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &open);
    println!(
        "closed: {} determinants, <S^2> {:.2e}, {:.12}; unclosed: {} determinants, <S^2> \
         {:.2e}, {:.12}",
        closed.wavefunction.dimension(),
        closed.spin_squared,
        closed.energy_total,
        unclosed.wavefunction.dimension(),
        unclosed.spin_squared,
        unclosed.energy_total
    );
    assert!(unclosed.energy_total > exact - 1e-9);
    assert!(unclosed.wavefunction.dimension() <= closed.wavefunction.dimension());
    // The perturbative criterion selects too.
    let ranked = Selection {
        sci: sci::Settings {
            criterion: sci::Criterion::Perturbative,
            epsilon_variational: 1e-4,
            ..selection(0.0).sci
        },
        ..selection(0.0)
    };
    let cipsi = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &ranked);
    println!(
        "perturbative criterion: {} determinants, {:.12}",
        cipsi.wavefunction.dimension(),
        cipsi.energy_total
    );
    assert!(cipsi.energy_total > exact - 1e-9);
    assert!(!cipsi.wavefunction.complete());
    // A batched correction is the unbatched one.
    let batched = Selection {
        options: sci::Options {
            pt2_batch: Some(3),
            ..selection(1e-2).options
        },
        ..selection(1e-2)
    };
    let whole = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &selection(1e-2));
    let in_batches = selected(&ctx, &mol, &space, TWO_PAIRS, settings, &batched);
    assert_eq!(
        in_batches
            .perturbative
            .expect("correction")
            .energy_pt2
            .to_bits(),
        whole.perturbative.expect("correction").energy_pt2.to_bits()
    );
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let chosen = selection(1e-2);
    let mut results = Vec::new();
    for (threads, hessian) in [
        (1, OrbitalHessian::Stored),
        (4, OrbitalHessian::Stored),
        (1, OrbitalHessian::Applied),
        (3, OrbitalHessian::Applied),
    ] {
        let settings = Settings {
            optimizer: Optimizer::QuasiNewton,
            hessian,
            ..tight()
        };
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| selected(&ctx, &mol, &space, TWO_PAIRS, settings, &chosen));
        results.push(result);
    }
    for pair in results.chunks(2) {
        assert_eq!(
            pair[0].energy_total.to_bits(),
            pair[1].energy_total.to_bits()
        );
        assert_eq!(
            pair[0].coefficients.as_slice(),
            pair[1].coefficients.as_slice()
        );
        assert_eq!(pair[0].wavefunction, pair[1].wavefunction);
        assert_eq!(pair[0].history, pair[1].history);
        assert_eq!(pair[0].selections, pair[1].selections);
        assert_eq!(
            pair[0]
                .perturbative
                .expect("correction")
                .energy_pt2
                .to_bits(),
            pair[1]
                .perturbative
                .expect("correction")
                .energy_pt2
                .to_bits()
        );
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "every refusal of one entry point, on one molecule"
)]
fn what_the_selected_route_does_not_do_is_refused_by_name() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let chosen = selection(1e-2);
    let run =
        |ctx: &Ctx, average: Option<&StateAverage>, settings: Settings, selection: &Selection| {
            casscf::run_selected(
                ctx,
                &reference(&mol),
                &space,
                TWO_PAIRS,
                average,
                &[],
                settings,
                selection,
            )
        };

    let average = StateAverage::equal(2).expect("average");
    let error = run(&ctx, Some(&average), tight(), &chosen).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("state-averaged"), "{error}");

    let second = Settings {
        optimizer: Optimizer::SecondOrder,
        ..tight()
    };
    let error = run(&ctx, None, second, &chosen).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("second-order"), "{error}");

    let sampled = Selection {
        options: sci::Options {
            pt2_tail: Some(sci::Semistochastic {
                epsilon_deterministic: 1e-3,
                draws: 10,
                samples: 4,
                seed: 1,
            }),
            ..chosen.options
        },
        ..chosen
    };
    let error = run(&ctx, None, tight(), &sampled).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("sampled"), "{error}");

    let none = Selection {
        max_selections: 0,
        ..chosen
    };
    assert_eq!(
        run(&ctx, None, tight(), &none).unwrap_err().code(),
        "INVALID_INPUT"
    );

    // This calculation enlarges its space once: allowed one space, it is
    // an error that lists the space, not an energy.
    let once = Selection {
        max_selections: 1,
        ..chosen
    };
    let error = run(&ctx, None, tight(), &once).unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("still growing"), "{error}");

    // A space ceiling the selection would pass.
    let small = Selection {
        sci: sci::Settings {
            max_determinants: 3,
            ..chosen.sci
        },
        ..chosen
    };
    assert_eq!(
        run(&ctx, None, tight(), &small).unwrap_err().code(),
        "UNSUPPORTED"
    );

    // Admission: the figure is the one the run is refused above, and it
    // does not see the sector's dimension beyond the ceiling.
    let nbf = mol.coefficients.rows();
    let bytes = casscf::selected_workspace_bytes(
        nbf,
        mol.nmo(),
        space.core.len(),
        4,
        0,
        TWO_PAIRS,
        Optimizer::FixedDensity,
        &chosen,
    )
    .expect("bytes");
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = run(&short, None, tight(), &chosen).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    run(&exact, None, tight(), &chosen).expect("admitted");
    assert_eq!(exact.memory().used(), 0);
    let sector_cost =
        sci::workspace_bytes_with(4, TWO_PAIRS, &chosen.sci, &chosen.options).expect("sci bytes");
    assert!(bytes >= sector_cost + 8 * 4_u64.pow(4));
    // An active space the dense solver refuses outright is priced.
    let wide = casscf::selected_workspace_bytes(
        40,
        40,
        4,
        16,
        0,
        Sector { alpha: 8, beta: 8 },
        Optimizer::FixedDensity,
        &Selection::default(),
    )
    .expect("priced");
    assert!(wide > 0);
    assert!(casscf::workspace_bytes(40, 40, 4, 16, 0, Sector { alpha: 8, beta: 8 }).is_err());
}
