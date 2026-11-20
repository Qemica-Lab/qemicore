//! The exact-diagonalisation impurity solver against the Lehmann sum from a
//! full dense diagonalisation, against closed forms, and against the dense
//! determinant solver; its refusals, admission and thread independence.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::sci;
use qemicore_embed::ScfSettings;
use qemicore_embed::impurity::{
    self, EdSettings, ExactDiagonalisation, ImpurityModel, ImpuritySolver, Matsubara,
};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::linalg;
use support::in_pool;

const GRID: Matsubara = Matsubara {
    beta: 40.0,
    count: 48,
};

fn solve(model: &ImpurityModel, settings: EdSettings) -> impurity::ImpuritySolution {
    impurity::run(&Ctx::new(), model, GRID, settings).expect("solve")
}

/// Every determinant of a sector, ascending, in the solver's spin-orbital
/// convention (`2p` is `p↑`).
fn determinants(orbitals: usize, sector: Sector) -> Vec<u64> {
    (0_u64..1 << (2 * orbitals))
        .filter(|state| {
            let up = (state & 0x5555_5555_5555_5555).count_ones() as usize;
            let down = (state & 0xAAAA_AAAA_AAAA_AAAA).count_ones() as usize;
            up == sector.alpha && down == sector.beta
        })
        .collect()
}

/// Every eigenpair of a sector by the dense Slater–Condon matrix.
fn spectrum(
    ctx: &Ctx,
    model: &ImpurityModel,
    sector: Sector,
) -> (Vec<u64>, Vec<f64>, Vec<Vec<f64>>) {
    let states = determinants(model.orbitals(), sector);
    let matrix =
        sci::hamiltonian_matrix(ctx, &model.hamiltonian(), sector, &states).expect("dense");
    let (values, vectors) = linalg::eigh(ctx, &matrix).expect("eigh");
    let columns = (0..states.len())
        .map(|k| (0..states.len()).map(|i| vectors.get(i, k)).collect())
        .collect();
    (states, values, columns)
}

/// `d†_σ` (`create`) or `d_σ` on the impurity, with the fermion sign.
fn apply(state: u64, sigma: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << sigma;
    if (state & bit != 0) == create {
        return None;
    }
    let sign = if (state & (bit - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((state ^ bit, sign))
}

/// The spin-averaged Green's function as a Lehmann sum over every eigenstate
/// of the neighbouring sectors, from the lowest state over **all** sectors.
fn lehmann(ctx: &Ctx, model: &ImpurityModel) -> (f64, Vec<Complex>) {
    let n = model.orbitals();
    let mut best: Option<(f64, Sector)> = None;
    for alpha in 0..=n {
        for beta in 0..=alpha {
            let sector = Sector { alpha, beta };
            let (_, values, _) = spectrum(ctx, model, sector);
            if best.is_none_or(|(energy, _)| values[0] < energy - 1e-10) {
                best = Some((values[0], sector));
            }
        }
    }
    let (ground, sector) = best.expect("a sector");
    let (states, _, vectors) = spectrum(ctx, model, sector);
    let mut green = vec![Complex::ZERO; GRID.count];
    for sigma in 0..2 {
        for (create, sign) in [(true, 1.0), (false, -1.0)] {
            let count = if sigma == 0 {
                sector.alpha
            } else {
                sector.beta
            };
            if (create && count == n) || (!create && count == 0) {
                continue;
            }
            let moved = if create { count + 1 } else { count - 1 };
            let target = if sigma == 0 {
                Sector {
                    alpha: moved,
                    beta: sector.beta,
                }
            } else {
                Sector {
                    alpha: sector.alpha,
                    beta: moved,
                }
            };
            let (other, energies, eigenvectors) = spectrum(ctx, model, target);
            for (energy, eigenvector) in energies.iter().zip(&eigenvectors) {
                let mut overlap = 0.0;
                for (state, amplitude) in states.iter().zip(&vectors[0]) {
                    if let Some((moved, phase)) = apply(*state, sigma, create) {
                        let slot = other.binary_search(&moved).expect("in sector");
                        overlap += phase * amplitude * eigenvector[slot];
                    }
                }
                for (slot, value) in green.iter_mut().enumerate() {
                    let z = Complex::new(-sign * (energy - ground), GRID.frequency(slot));
                    let norm = z.norm_sqr();
                    *value +=
                        Complex::new(z.re / norm, -z.im / norm).scale(0.5 * overlap * overlap);
                }
            }
        }
    }
    (ground, green)
}

/// The continued fractions are the exact Lehmann sums: for baths of one, two
/// and three levels without any symmetry, the Green's function, the
/// self-energy's defining relation, the ground-state energy and the sector
/// agree with a dense diagonalisation of every sector written here.
#[test]
fn the_green_function_is_the_lehmann_sum_of_a_full_diagonalisation() {
    let ctx = Ctx::new();
    for (levels, couplings, level, u) in [
        (vec![0.35], vec![0.6], -0.9, 2.0),
        (vec![-0.7, 0.45], vec![0.5, 0.3], -1.2, 2.5),
        (vec![-1.1, 0.15, 0.8], vec![0.45, 0.25, 0.55], -0.8, 1.7),
    ] {
        let model = ImpurityModel {
            level,
            interaction: u,
            bath_levels: levels,
            bath_couplings: couplings,
        };
        let solution = solve(&model, EdSettings::default());
        let (ground, green) = lehmann(&ctx, &model);
        assert!((solution.ground_energy - ground).abs() < 1e-10);
        assert!(solution.chains_exhausted && solution.norm_defect < 1e-12);
        for (slot, (mine, exact)) in solution.green.iter().zip(&green).enumerate() {
            assert!(
                (*mine - *exact).abs() < 1e-10,
                "{slot}: {mine:?} vs {exact:?}"
            );
            let z = Complex::new(0.0, GRID.frequency(slot));
            let dyson =
                z - Complex::real(level) - model.hybridisation(z) - solution.self_energy[slot];
            assert!((dyson * *mine - Complex::ONE).abs() < 1e-10);
            // Causality.
            assert!(solution.self_energy[slot].im <= 1e-10 && mine.im < 0.0);
        }
        assert!(solution.occupation > 0.0 && solution.occupation < 2.0);
        assert!(solution.double_occupancy > 0.0 && solution.double_occupancy < 0.5);
    }
}

/// Without interaction the self-energy vanishes for any bath and the Green's
/// function is `1/(iω − ε_d − Δ)`.
#[test]
fn without_interaction_the_self_energy_is_zero() {
    let model = ImpurityModel {
        level: 0.3,
        interaction: 0.0,
        bath_levels: vec![-0.9, -0.2, 0.4, 1.3],
        bath_couplings: vec![0.5, 0.2, 0.3, 0.4],
    };
    let solution = solve(&model, EdSettings::default());
    for (slot, (green, sigma)) in solution.green.iter().zip(&solution.self_energy).enumerate() {
        let z = Complex::new(0.0, GRID.frequency(slot));
        let inverse = z - Complex::real(model.level) - model.hybridisation(z);
        assert!(sigma.abs() < 1e-10, "{slot}: {sigma:?}");
        assert!((inverse * *green - Complex::ONE).abs() < 1e-10);
    }
}

/// The atomic limit at half filling in closed form,
/// `Σ(iω) = U/2 + U²/(4iω)`: for the impurity alone, and with bath levels
/// that do not couple. The ground state is the spin doublet, found in the
/// `(1, 0)` sector and averaged over spin.
#[test]
fn the_atomic_limit_has_its_closed_form_self_energy() {
    let u = 3.0;
    for (levels, couplings) in [(vec![], vec![]), (vec![-0.8, 1.1], vec![0.0, 0.0])] {
        let model = ImpurityModel {
            level: -0.5 * u,
            interaction: u,
            bath_levels: levels,
            bath_couplings: couplings,
        };
        let solution = solve(&model, EdSettings::default());
        assert!((solution.occupation - 1.0).abs() < 1e-12);
        assert!(solution.double_occupancy.abs() < 1e-12);
        assert!(solution.hybridisation_energy.abs() < 1e-12);
        for (slot, sigma) in solution.self_energy.iter().enumerate() {
            let omega = GRID.frequency(slot);
            let exact = Complex::new(0.5 * u, -0.25 * u * u / omega);
            assert!(
                (*sigma - exact).abs() < 1e-10,
                "{slot}: {sigma:?} vs {exact:?}"
            );
        }
    }
}

/// A particle–hole symmetric model with five bath levels.
fn symmetric(u: f64) -> ImpurityModel {
    ImpurityModel {
        level: -0.5 * u,
        interaction: u,
        bath_levels: vec![-0.9, -0.2, 0.0, 0.2, 0.9],
        bath_couplings: vec![0.3, 0.2, 0.1, 0.2, 0.3],
    }
}

/// Above the dense solver's hand-over the ground state comes from the
/// Lanczos iteration here: in a sector of 400 determinants it has the dense
/// determinant solver's energy, the search over sectors finds the
/// half-filled one, and particle–hole symmetry shows as one electron on the
/// impurity, `Re Σ = U/2` and `Re G = 0`.
#[test]
fn the_lanczos_ground_state_is_the_dense_one_and_respects_the_symmetry() {
    let ctx = Ctx::new();
    let u = 2.0;
    let model = symmetric(u);
    let sector = Sector { alpha: 3, beta: 3 };
    let dense = casci::run(&ctx, &model.hamiltonian(), sector).expect("dense");
    let searched = solve(&model, EdSettings::default());
    let fixed = solve(
        &model,
        EdSettings {
            sector: Some(sector),
            ..EdSettings::default()
        },
    );
    assert_eq!(searched.sectors, vec![sector]);
    assert_eq!(searched.largest_sector, 400);
    assert!((searched.ground_energy - dense.active_energy).abs() < 1e-9);
    assert!((fixed.ground_energy - dense.active_energy).abs() < 1e-9);
    assert!((searched.occupation - 1.0).abs() < 1e-9);
    for ((a, b), sigma) in searched
        .green
        .iter()
        .zip(&fixed.green)
        .zip(&searched.self_energy)
    {
        assert!((*a - *b).abs() < 1e-12);
        assert!(a.re.abs() < 1e-9 && (sigma.re - 0.5 * u).abs() < 1e-8);
        assert!(sigma.im < 0.0);
    }
}

/// The hand-off to the quantum stack: the region is the model's Hamiltonian
/// over impurity and bath orbitals in the ground sector, and the energy
/// beside it is what the dense determinant solver finds for that region.
#[test]
fn the_handoff_is_the_impurity_hamiltonian_with_its_exact_energy() {
    let ctx = Ctx::new();
    let model = symmetric(2.0);
    let solver = ExactDiagonalisation(EdSettings::default());
    assert_eq!(solver.name(), "exact diagonalisation");
    let solution = solver.solve(&ctx, &model, GRID).expect("solve");
    let handoff =
        impurity::handoff(&ctx, &model, &solution, ScfSettings::default()).expect("handoff");
    assert_eq!(
        (
            handoff.orbitals,
            handoff.spin_orbitals,
            handoff.determinants
        ),
        (6, 12, 400)
    );
    assert_eq!((handoff.region.alpha, handoff.region.beta), (3, 3));
    assert_eq!(handoff.region.frozen_orbitals, 0);
    assert_eq!(
        handoff.region.hamiltonian.two_body[0].to_bits(),
        2.0_f64.to_bits()
    );
    assert_eq!(
        handoff.region.hamiltonian.one_body.get(0, 3).to_bits(),
        0.1_f64.to_bits()
    );
    let exact = casci::run(&ctx, &handoff.region.hamiltonian, handoff.sector).expect("exact");
    assert!((exact.active_energy - handoff.exact_energy).abs() < 1e-9);
    assert!(handoff.region.mean_field_energy > handoff.exact_energy);

    // An open-shell ground sector has no closed-shell region.
    let atom = ImpurityModel {
        level: -1.0,
        interaction: 2.0,
        bath_levels: vec![],
        bath_couplings: vec![],
    };
    let doublet = solver.solve(&ctx, &atom, GRID).expect("atom");
    let error = impurity::handoff(&ctx, &atom, &doublet, ScfSettings::default()).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
}

/// Malformed input and sizes above the ceilings are refused by name; memory
/// is admitted first and released; a cancelled context stops.
#[test]
fn refusals_ceilings_memory_and_cancellation() {
    let ctx = Ctx::new();
    let good = symmetric(2.0);
    let code = |model: &ImpurityModel, grid: Matsubara, settings: EdSettings| {
        impurity::run(&ctx, model, grid, settings)
            .unwrap_err()
            .code()
            .to_owned()
    };
    let defaults = EdSettings::default();
    let mut ragged = good.clone();
    ragged.bath_couplings.pop();
    assert_eq!(code(&ragged, GRID, defaults), "INVALID_INPUT");
    let mut infinite = good.clone();
    infinite.level = f64::NAN;
    assert_eq!(code(&infinite, GRID, defaults), "INVALID_INPUT");
    for grid in [
        Matsubara {
            beta: 0.0,
            count: 8,
        },
        Matsubara {
            beta: 10.0,
            count: 0,
        },
    ] {
        assert_eq!(code(&good, grid, defaults), "INVALID_INPUT");
    }
    for settings in [
        EdSettings {
            continued_fraction_steps: 0,
            ..defaults
        },
        EdSettings {
            ground_tolerance: 0.0,
            ..defaults
        },
        EdSettings {
            sector: Some(Sector { alpha: 7, beta: 0 }),
            ..defaults
        },
    ] {
        assert_eq!(code(&good, GRID, settings), "INVALID_INPUT");
    }
    let wide = ImpurityModel {
        level: 0.0,
        interaction: 1.0,
        bath_levels: vec![0.1; 16],
        bath_couplings: vec![0.1; 16],
    };
    assert_eq!(code(&wide, GRID, defaults), "UNSUPPORTED");
    // Ten orbitals at half filling: 63 504 determinants against 16 384.
    let large = ImpurityModel {
        level: 0.0,
        interaction: 1.0,
        bath_levels: vec![0.1; 9],
        bath_couplings: vec![0.1; 9],
    };
    let error = impurity::run(
        &ctx,
        &large,
        GRID,
        EdSettings {
            sector: Some(Sector { alpha: 5, beta: 5 }),
            ..defaults
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("16384"), "{error}");
    assert_eq!(ctx.memory().used(), 0);

    let bytes = impurity::workspace_bytes(6, None).expect("bytes");
    assert_eq!(bytes % (1 << 20), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = impurity::run(&short, &good, GRID, defaults).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);
    let roomy = Ctx::new().with_memory_limit(bytes + (64 << 20));
    impurity::run(&roomy, &good, GRID, defaults).expect("fits");
    assert_eq!(roomy.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        impurity::run(&cancelled, &good, GRID, defaults)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(impurity::workspace_bytes(17, None).is_err());
}

/// The sparse product runs in parallel from 1024 determinants; a model of
/// seven orbitals reaches sectors of 1225, and its Green's function is the
/// same to the bit on one, two and eight threads.
#[test]
fn the_solution_does_not_depend_on_the_thread_count() {
    let model = ImpurityModel {
        level: -1.0,
        interaction: 2.0,
        bath_levels: vec![-1.0, -0.5, -0.1, 0.1, 0.5, 1.0],
        bath_couplings: vec![0.3, 0.2, 0.15, 0.15, 0.2, 0.3],
    };
    let settings = EdSettings {
        sector: Some(Sector { alpha: 4, beta: 3 }),
        continued_fraction_steps: 60,
        ..EdSettings::default()
    };
    let bits = |threads| {
        in_pool(threads, || {
            let solution = impurity::run(&Ctx::new(), &model, GRID, settings).expect("solve");
            assert!(solution.largest_sector >= impurity::PARALLEL_DIMENSION);
            (
                solution.ground_energy.to_bits(),
                solution.green[0].im.to_bits(),
                solution.self_energy[7].re.to_bits(),
            )
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}
