//! The DMFT loop against closed forms — no interaction on the Bethe lattice
//! and on a chain's own mesh, the atomic limit — and its measured behaviour
//! across the Mott transition and with the bath size; the solver seam, the
//! hand-off, refusals and non-convergence.

use std::sync::atomic::{AtomicUsize, Ordering};

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::{self, Sector};
use qemicore_embed::ScfSettings;
use qemicore_embed::dmft::{self, DmftResult, LatticeGreen, Problem, Settings};
use qemicore_embed::impurity::{
    EdSettings, ExactDiagonalisation, ImpurityModel, ImpuritySolution, ImpuritySolver, Matsubara,
};
use qemicore_embed::lattice::{self, Basis, Boundary, HubbardParameters};
use qemicore_tensor::complex::Complex;

const ED: ExactDiagonalisation = ExactDiagonalisation(EdSettings {
    sector: None,
    continued_fraction_steps: 200,
    ground_tolerance: 1e-9,
    degeneracy_tolerance: 1e-8,
});

/// The half-filled Bethe lattice of half-bandwidth one, bath constrained to
/// particle–hole symmetry.
fn bethe(u: f64, bath: usize, solver: &dyn ImpuritySolver) -> DmftResult {
    let settings = Settings {
        bath_orbitals: bath,
        particle_hole_symmetric: true,
        ..Settings::default()
    };
    dmft::run(
        &Ctx::new(),
        &Problem::bethe(1.0, u, 0.5 * u),
        settings,
        solver,
    )
    .expect("dmft")
}

fn half_filled(sector: usize) -> ExactDiagonalisation {
    ExactDiagonalisation(EdSettings {
        sector: Some(Sector {
            alpha: sector,
            beta: sector,
        }),
        ..EdSettings::default()
    })
}

/// Without interaction the loop stops after one iteration with a vanishing
/// self-energy, and the local Green's function is the Bethe lattice's own,
/// `G(iω) = −2i [(ω² + D²)^½ − ω] / D²`, whatever the bath. The bath only
/// enters the kinetic energy, which is compared with the exact
/// `−4D/(3π)` for three, five and seven levels: the measured bath-size
/// sequence against a closed form.
#[test]
fn without_interaction_the_loop_returns_the_lattice_green_function() {
    let exact_kinetic = -4.0 / (3.0 * std::f64::consts::PI);
    let mut errors = Vec::new();
    let mut deviations = Vec::new();
    for bath in [3, 5, 7] {
        let result = bethe(0.0, bath, &half_filled(bath.div_ceil(2)));
        assert!(result.converged && result.history.len() == 1);
        for (omega, (sigma, green)) in result
            .frequencies
            .iter()
            .zip(result.self_energy.iter().zip(&result.green_local))
        {
            assert!(sigma.abs() < 1e-9, "{bath}: {sigma:?}");
            let exact = Complex::new(0.0, -2.0 * ((omega * omega + 1.0).sqrt() - omega));
            assert!((*green - exact).abs() < 1e-9);
        }
        // Z divides the self-energy's round-off by the first frequency.
        assert!((result.quasiparticle_weight - 1.0).abs() < 1e-6);
        assert!((result.double_occupancy - 0.25).abs() < 1e-9);
        assert!((result.filling - 1.0).abs() < 1e-9);
        println!(
            "U = 0, {bath} bath levels: kinetic energy {:.8} (exact {exact_kinetic:.8}), largest \
             |Δ_fit − Δ| {:.3e}",
            result.kinetic_energy, result.bath.largest_deviation
        );
        errors.push((result.kinetic_energy - exact_kinetic).abs());
        deviations.push(result.bath.largest_deviation);
        assert_eq!(result.errors[0].name, "bath.fit_residual");
        assert_eq!(result.errors[0].basis, Basis::Measured);
    }
    assert!(errors[0] > errors[1] && errors[1] > errors[2], "{errors:?}");
    assert!(deviations[0] > deviations[1] && deviations[1] > deviations[2]);
    assert!(errors[1] < 0.01 * exact_kinetic.abs());
}

/// The same theorem on a lattice given by its levels: a chain of 64 sites
/// from the lattice module. The loop's local Green's function is the k sum
/// written here, and the kinetic energy is close to the chain's `−4/π`.
#[test]
fn a_chain_from_the_lattice_module_is_embedded_through_its_levels() {
    let ctx = Ctx::new();
    let twisted = [
        Boundary::Antiperiodic,
        Boundary::Periodic,
        Boundary::Periodic,
    ];
    let chain = lattice::hubbard([64, 1, 1], twisted, &HubbardParameters::one_band(1.0, 0.0))
        .expect("chain");
    let problem = dmft::problem(&ctx, &chain, 0.0).expect("problem");
    assert!(problem.local_level.abs() < 1e-12 && problem.interaction == 0.0);
    let LatticeGreen::Levels { energies } = &problem.lattice else {
        panic!("levels expected");
    };
    assert_eq!(energies.len(), 64);
    let settings = Settings {
        particle_hole_symmetric: true,
        ..Settings::default()
    };
    let result = dmft::run(&ctx, &problem, settings, &half_filled(3)).expect("dmft");
    assert!(result.converged && result.history.len() == 1);
    for (omega, green) in result.frequencies.iter().zip(&result.green_local) {
        let mut exact = Complex::ZERO;
        for m in 0..64 {
            let level = -2.0 * (std::f64::consts::TAU * (f64::from(m) + 0.5) / 64.0).cos();
            let z = Complex::new(-level, *omega);
            let norm = z.norm_sqr();
            exact += Complex::new(z.re / norm, -z.im / norm).scale(1.0 / 64.0);
        }
        assert!((*green - exact).abs() < 1e-8 * exact.abs().max(1.0));
    }
    assert!((result.kinetic_energy + 4.0 / std::f64::consts::PI).abs() < 0.02);

    let mut two = HubbardParameters::one_band(1.0, 1.0);
    two.orbitals = 2;
    two.electrons = 2.0;
    let wide = lattice::hubbard([6, 1, 1], [Boundary::Periodic; 3], &two).expect("two");
    assert_eq!(
        dmft::problem(&ctx, &wide, 0.0).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let mut extended = HubbardParameters::one_band(1.0, 1.0);
    extended.v = 0.3;
    let repelling = lattice::hubbard([6, 1, 1], [Boundary::Periodic; 3], &extended).expect("v");
    let error = dmft::problem(&ctx, &repelling, 0.5).unwrap_err();
    assert!(error.to_string().contains("inter-site"), "{error}");
}

/// The atomic limit inside the loop: a Bethe lattice of zero bandwidth has
/// no hybridisation, the bath decouples, and the self-energy is the closed
/// form `U/2 + U²/(4iω)` — from a ground state that is degenerate across
/// three sectors, which are averaged.
#[test]
fn the_atomic_limit_of_the_loop_is_the_closed_form() {
    let u = 2.0;
    let settings = Settings {
        bath_orbitals: 1,
        ..Settings::default()
    };
    let result =
        dmft::run(&Ctx::new(), &Problem::bethe(0.0, u, 0.5 * u), settings, &ED).expect("dmft");
    // The self-energy is right at the first solve; the mixing then takes a
    // dozen iterations to carry the constant start over to it.
    assert!(result.converged && result.history.len() <= 20);
    assert!(
        result.solution.sectors.len() == 3,
        "{:?}",
        result.solution.sectors
    );
    for (omega, sigma) in result.frequencies.iter().zip(&result.self_energy) {
        let exact = Complex::new(0.5 * u, -0.25 * u * u / omega);
        assert!((*sigma - exact).abs() < 1e-8, "{sigma:?} vs {exact:?}");
    }
    assert!(result.double_occupancy.abs() < 1e-10 && result.kinetic_energy.abs() < 1e-10);
    assert!(result.quasiparticle_weight < 1e-2);
}

/// The Mott transition of the half-filled Bethe lattice with three bath
/// levels: the quasiparticle weight and the double occupancy fall
/// monotonically with `U`, the self-energy is causal and particle–hole
/// symmetric throughout, and with four levels `U = 4D` is an insulator.
///
/// Measured (three levels): `Z` = 1, 0.733, 0.287, 0.123, 0.031 and
/// `⟨n↑n↓⟩` = 0.250, 0.164, 0.081, 0.044, 0.021 at `U/D` = 0, 1, 2, 2.5, 3.
/// The transition point depends on the bath: the bracket printed is where
/// `Z` crosses 0.01 here. The literature's `U_c2 ≈ 2.9 D` for the
/// paramagnetic Bethe lattice is recalled, not asserted.
#[test]
fn the_quasiparticle_weight_falls_to_zero_across_the_mott_transition() {
    let mut previous: Option<DmftResult> = None;
    let mut last_metal = 0.0;
    for u in [0.0, 1.0, 2.0, 2.5, 3.0] {
        let result = bethe(u, 3, &ED);
        println!(
            "3 bath levels, U = {u}: Z = {:.5}, <n_up n_down> = {:.5}, E = {:.6}, {} iterations, \
             fit {:.2e}",
            result.quasiparticle_weight,
            result.double_occupancy,
            result.energy_per_site,
            result.history.len(),
            result.bath.largest_deviation
        );
        assert!(result.converged, "U = {u}");
        assert!((result.filling - 1.0).abs() < 1e-8);
        for (sigma, green) in result.self_energy.iter().zip(&result.green_local) {
            assert!(sigma.im <= 1e-9, "causality at U = {u}: {sigma:?}");
            assert!((sigma.re - 0.5 * u).abs() < 1e-6 && green.re.abs() < 1e-6);
        }
        if let Some(before) = &previous {
            assert!(result.quasiparticle_weight < before.quasiparticle_weight);
            assert!(result.double_occupancy < before.double_occupancy);
        }
        if result.quasiparticle_weight > 0.01 {
            last_metal = u;
        }
        previous = Some(result);
    }
    let insulator = bethe(4.0, 4, &ED);
    println!(
        "4 bath levels, U = 4: Z = {:.5}, <n_up n_down> = {:.5}; Z crosses 0.01 between U = \
         {last_metal} and 4 (literature U_c2 about 2.9, recalled)",
        insulator.quasiparticle_weight, insulator.double_occupancy
    );
    assert!(insulator.converged && insulator.quasiparticle_weight < 1e-2);
    assert!(insulator.double_occupancy < previous.expect("a metal").double_occupancy);
    assert!(last_metal >= 2.5);
}

/// A solver that counts its calls and otherwise is the default: the loop
/// reaches the impurity only through the trait.
struct Counting(AtomicUsize);

impl ImpuritySolver for Counting {
    fn name(&self) -> &'static str {
        "counting"
    }

    fn solve(&self, ctx: &Ctx, model: &ImpurityModel, grid: Matsubara) -> Result<ImpuritySolution> {
        self.0.fetch_add(1, Ordering::Relaxed);
        ED.solve(ctx, model, grid)
    }
}

/// Bath convergence at `U = 2D` — three against five levels as a measured
/// term — through a solver supplied from outside, and the last impurity
/// handed off as a quantum region whose exact energy the dense determinant
/// solver confirms.
#[test]
fn the_bath_size_term_the_solver_seam_and_the_handoff() {
    let ctx = Ctx::new();
    let counting = Counting(AtomicUsize::new(0));
    let small = bethe(2.0, 3, &counting);
    assert_eq!(counting.0.load(Ordering::Relaxed), small.history.len());
    let default = bethe(2.0, 3, &ED);
    assert_eq!(
        small.energy_per_site.to_bits(),
        default.energy_per_site.to_bits()
    );
    let large = bethe(2.0, 5, &half_filled(3));
    assert!(small.converged && large.converged);
    let term = dmft::bath_term(&small, &large);
    println!("U = 2: {}", term.detail);
    assert_eq!(term.basis, Basis::Measured);
    assert!(term.value.expect("measured") < 0.05);
    assert!((small.quasiparticle_weight - large.quasiparticle_weight).abs() < 0.02);
    assert!(large.bath.largest_deviation < small.bath.largest_deviation);
    assert!(
        small
            .errors
            .iter()
            .any(|t| t.name == "bath.size" && t.value.is_none())
    );

    let handoff = large
        .handoff(&ctx, ScfSettings::default())
        .expect("handoff");
    assert_eq!((handoff.orbitals, handoff.spin_orbitals), (6, 12));
    assert_eq!(handoff.sector, Sector { alpha: 3, beta: 3 });
    let exact = casci::run(&ctx, &handoff.region.hamiltonian, handoff.sector).expect("exact");
    assert!((exact.active_energy - handoff.exact_energy).abs() < 1e-8);
    assert_eq!(
        handoff.region.hamiltonian.two_body[0].to_bits(),
        2.0_f64.to_bits()
    );
    println!(
        "hand-off: {} orbitals, {} qubits, {} determinants, exact energy {:.8}, mean field {:.8}",
        handoff.orbitals,
        handoff.spin_orbitals,
        handoff.determinants,
        handoff.exact_energy,
        handoff.region.mean_field_energy
    );
}

/// The bath fit recovers a bath it can represent exactly, identically on a
/// second run; a loop cut short comes back unconverged with its history;
/// settings and symmetry claims that do not hold are refused.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one refusal after another on one problem"
)]
fn the_bath_fit_non_convergence_and_refusals() {
    let ctx = Ctx::new();
    let grid = Matsubara {
        beta: 50.0,
        count: 64,
    };
    let truth = ImpurityModel {
        level: 0.0,
        interaction: 0.0,
        bath_levels: vec![-0.6, 0.4],
        bath_couplings: vec![0.35, 0.5],
    };
    let target: Vec<Complex> = (0..64)
        .map(|n| truth.hybridisation(Complex::new(0.0, grid.frequency(n))))
        .collect();
    let fit = |start: (&[f64], &[f64])| {
        dmft::fit_bath(&ctx, &target, grid, start.0, start.1, 1.0, false).expect("fit")
    };
    let first = fit((&[-0.4, 0.2], &[0.4, 0.4]));
    let second = fit((&[-0.4, 0.2], &[0.4, 0.4]));
    assert!(
        first.converged && first.largest_deviation < 1e-8,
        "{first:?}"
    );
    assert!((first.levels[0] + 0.6).abs() < 1e-6 && (first.levels[1] - 0.4).abs() < 1e-6);
    assert!((first.couplings[0].abs() - 0.35).abs() < 1e-6);
    assert_eq!(first.levels[1].to_bits(), second.levels[1].to_bits());
    assert_eq!(
        dmft::fit_bath(&ctx, &target, grid, &[0.1], &[0.1, 0.2], 1.0, false)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );

    let problem = Problem::bethe(1.0, 2.0, 1.0);
    let brief = Settings {
        bath_orbitals: 3,
        max_iterations: 2,
        ..Settings::default()
    };
    let cut = dmft::run(&ctx, &problem, brief, &ED).expect("cut");
    assert!(!cut.converged && cut.history.len() == 2);
    assert_eq!(cut.require_converged().unwrap_err().code(), "SCF_NO_CONV");
    assert!(cut.errors[1].detail.contains("not converged"));

    let refused = |problem: &Problem, settings: Settings| {
        dmft::run(&ctx, problem, settings, &ED)
            .unwrap_err()
            .code()
            .to_owned()
    };
    for settings in [
        Settings {
            fit_frequencies: 0,
            ..brief
        },
        Settings {
            fit_frequencies: 1000,
            ..brief
        },
        Settings {
            mixing: 0.0,
            ..brief
        },
        Settings {
            convergence: -1.0,
            ..brief
        },
        Settings {
            max_iterations: 0,
            ..brief
        },
        Settings {
            grid: Matsubara {
                beta: -1.0,
                count: 8,
            },
            ..brief
        },
    ] {
        assert_eq!(refused(&problem, settings), "INVALID_INPUT");
    }
    assert_eq!(
        refused(
            &problem,
            Settings {
                bath_orbitals: 16,
                ..brief
            }
        ),
        "UNSUPPORTED"
    );
    // Away from half filling there is no particle–hole symmetry to impose.
    let doped = Problem::bethe(1.0, 2.0, 0.7);
    assert_eq!(
        refused(
            &doped,
            Settings {
                particle_hole_symmetric: true,
                ..brief
            }
        ),
        "INVALID_INPUT"
    );
    assert_eq!(
        refused(&Problem::bethe(-1.0, 2.0, 1.0), brief),
        "INVALID_INPUT"
    );
    // Doped, unconstrained: the filling is an output and moves off one.
    let off = dmft::run(
        &ctx,
        &doped,
        Settings {
            bath_orbitals: 3,
            max_iterations: 30,
            ..Settings::default()
        },
        &ED,
    )
    .expect("doped");
    println!(
        "doped Bethe lattice, U = 2, mu = 0.7: filling {:.5}, converged {}",
        off.filling, off.converged
    );
    assert!(off.filling < 0.999 && off.filling > 0.3);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        dmft::run(&cancelled, &problem, brief, &ED)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
