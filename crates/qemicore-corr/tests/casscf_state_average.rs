//! State-averaged CASSCF against results that are exact by construction.
//!
//! - **Full CI.** With every orbital active nothing rotates, and the
//!   state-averaged energy is the weighted sum of the full-CI energies of
//!   the sector's states of its spin, from any starting orbitals. Those
//!   energies are taken here as the sector's spectrum less the spectrum of
//!   the next spin projection, with no `S²` evaluation.
//! - **The derivative it claims to zero.** The state-averaged orbital
//!   gradient is a central difference of the weighted CASCI energies,
//!   computed through `active::hamiltonian` and `casci::lowest_of_spin`,
//!   under the plane rotation of each orbital pair — closed and open shell.
//! - **Stationarity and the variational principle.** At the converged
//!   orbitals every central difference vanishes; the average is below its
//!   value in the Hartree–Fock and in the state-specific CASSCF orbitals, and
//!   the lowest state in them is above its own state-specific CASSCF energy.
//! - **One state.** A one-state average of a sector whose lowest state has
//!   its own spin is the state-specific CASSCF.
//! - **Relative weights.** `[2, 2]` and `[1, 1]` are one average, to the bit.
//! - **The relaxed check.** Its curvature is the lowest eigenvalue of the
//!   Hessian of the relaxed energy by central differences of the exact
//!   gradient over every rotation, and a saddle the fixed-density model calls
//!   a minimum is left.
//!
//! Every active space is at most four electrons in four orbitals.

mod cc_support;

use cc_support::{Molecular, molecular, molecule, rotated};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, CasscfResult, Settings, StateAverage};
use qemicore_corr::mrpt;
use qemicore_tensor::dense::Matrix;

/// Convergence well below the comparisons. The iteration is linear and an
/// average's coefficient response is larger than one state's, so it takes
/// more macro-iterations than the default allows (about 0.8 per iteration on
/// the water average below).
fn tight() -> Settings {
    Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        max_iterations: 200,
        ..Settings::default()
    }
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

fn closed(electrons: usize) -> Sector {
    Sector {
        alpha: electrons / 2,
        beta: electrons / 2,
    }
}

fn lih(ctx: &Ctx) -> Molecular {
    let atoms = [("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

/// `Σ w_I E_I` of the CASCI states in the given orbitals, total energy.
fn averaged_casci(
    ctx: &Ctx,
    mol: &Molecular,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
    sector: Sector,
    average: &StateAverage,
) -> f64 {
    let h = active::hamiltonian(ctx, &mol.core, &mol.eri, coefficients, space).expect("active");
    let roots = casci::lowest_of_spin(ctx, &h, sector, average.states()).expect("roots");
    average
        .weights()
        .iter()
        .zip(&roots)
        .map(|(w, root)| w * root.reference.energy)
        .sum::<f64>()
        + mol.nuclear
}

/// Energies of the states of spin `S = M_S` of `sector`: its spectrum less
/// that of `M_S + 1`.
fn energies_of_spin(ctx: &Ctx, h: &active::ActiveHamiltonian, sector: Sector) -> Vec<f64> {
    let n = h.one_body.rows();
    let all = |sector: Sector| -> Vec<f64> {
        casci::dimension(n, sector).map_or(Vec::new(), |d| {
            casci::roots(ctx, h, sector, d)
                .expect("roots")
                .iter()
                .map(|r| r.energy)
                .collect()
        })
    };
    let mut higher = if sector.beta == 0 {
        Vec::new()
    } else {
        all(Sector {
            alpha: sector.alpha + 1,
            beta: sector.beta - 1,
        })
    };
    let mut out = Vec::new();
    for energy in all(sector) {
        if let Some(k) = higher.iter().position(|e| (e - energy).abs() < 1e-9) {
            higher.remove(k);
        } else {
            out.push(energy);
        }
    }
    out
}

#[test]
fn with_every_orbital_active_the_average_is_the_weighted_full_ci_states() {
    let ctx = Ctx::new();
    let chain = [
        ("H", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.0, 1.8]),
        ("H", [0.0, 0.0, 3.6]),
        ("H", [0.0, 0.0, 5.4]),
    ];
    let mol = molecular(&ctx, &molecule(&chain, 0), "STO-3G");
    let n = mol.nmo();
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..n).collect(),
        electrons: 4,
    };
    let h = active::hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients, &space).expect("h");
    let singlets = energies_of_spin(&ctx, &h, closed(4));
    let scrambled = rotated(&rotated(&mol.coefficients, 0, 3, -0.7), 1, 2, 0.4);
    for weights in [vec![1.0, 1.0, 1.0], vec![0.6, 0.3, 0.1]] {
        let average = StateAverage::new(&weights).expect("weights");
        let exact: f64 = average
            .weights()
            .iter()
            .zip(&singlets)
            .map(|(w, e)| w * e)
            .sum::<f64>()
            + mol.nuclear;
        for start in [&mol.coefficients, &scrambled] {
            let result = casscf::run_state_averaged(
                &ctx,
                &reference_with(&mol, start),
                &space,
                closed(4),
                &average,
                tight(),
            )
            .expect("sa-casscf");
            assert_eq!(result.rotations, 0);
            assert!((result.energy_total - exact).abs() < 1e-9);
            let states = result.state_average.as_ref().expect("states");
            assert_eq!(states.len(), 3);
            for (state, energy) in states.iter().zip(&singlets) {
                assert!((state.energy_total - energy - mol.nuclear).abs() < 1e-9);
                assert!(state.spin_squared.abs() < 1e-9);
            }
            assert_eq!(
                result.wavefunction.energy.to_bits(),
                states[0].wavefunction.energy.to_bits()
            );
        }
    }
}

#[test]
fn the_averaged_gradient_is_the_derivative_of_the_averaged_casci_energy() {
    let ctx = Ctx::new();
    let mol = lih(&ctx);
    let mut start = mol.coefficients.clone();
    for (p, q, angle) in [
        (0, 1, 0.2),
        (1, 3, 0.3),
        (2, 4, -0.25),
        (0, 5, 0.1),
        (3, 4, 0.6),
    ] {
        start = rotated(&start, p, q, angle);
    }
    // Two singlets in (2, 2); two triplets in (2, 3) with M_S = 1; two
    // doublets of the cation in (1, 2).
    for (electrons, sector, active, weights) in [
        (4, closed(2), vec![1, 2], vec![0.7, 0.3]),
        (
            4,
            Sector { alpha: 2, beta: 0 },
            vec![1, 2, 3],
            vec![0.5, 0.5],
        ),
        (3, Sector { alpha: 1, beta: 0 }, vec![1, 2], vec![0.5, 0.5]),
    ] {
        let space = ActiveSpace {
            core: vec![0],
            active,
            electrons: sector.alpha + sector.beta,
        };
        let reference = casscf::Reference {
            electrons,
            ..reference_with(&mol, &start)
        };
        let average = StateAverage::new(&weights).expect("weights");
        let gradient =
            casscf::state_averaged_orbital_gradient(&ctx, &reference, &space, sector, &average, 0)
                .expect("gradient");
        assert!(
            (gradient.energy - averaged_casci(&ctx, &mol, &start, &space, sector, &average)).abs()
                < 1e-10
        );
        let mut largest = 0.0_f64;
        for (&(a, p), &value) in gradient.rotations.iter().zip(&gradient.values) {
            let at = |angle: f64| {
                averaged_casci(
                    &ctx,
                    &mol,
                    &rotated(&start, p, a, angle),
                    &space,
                    sector,
                    &average,
                )
            };
            let numeric = (at(1e-4) - at(-1e-4)) / 2e-4;
            assert!(
                (numeric - value).abs() < 1e-7,
                "{sector:?} {:?}: {value} against {numeric}",
                (a, p)
            );
            largest = largest.max(value.abs());
        }
        assert!(largest > 1e-2, "the test point must not be stationary");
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

fn converged(
    ctx: &Ctx,
    mol: &Molecular,
    space: &ActiveSpace,
    average: &StateAverage,
) -> CasscfResult {
    casscf::run_state_averaged(
        ctx,
        &reference_with(mol, &mol.coefficients),
        space,
        closed(space.electrons),
        average,
        tight(),
    )
    .expect("sa-casscf")
}

#[test]
fn the_converged_average_is_stationary_and_below_its_value_in_other_orbitals() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let sector = closed(4);
    let average = StateAverage::equal(2).expect("weights");
    let result = converged(&ctx, &mol, &space, &average);
    assert!(result.gradient_norm < 1e-8);
    let states = result.state_average.as_ref().expect("states");
    assert_eq!(states.len(), 2);
    let weighted: f64 = states.iter().map(|s| s.weight * s.energy_total).sum();
    assert!((weighted - result.energy_total).abs() < 1e-10);
    assert!(states[0].energy_total < states[1].energy_total);
    // The averaged densities: trace of the one-particle density is the
    // active electron count.
    let trace: f64 = (0..4)
        .map(|p| result.density.alpha.get(p, p) + result.density.beta.get(p, p))
        .sum();
    assert!((trace - 4.0).abs() < 1e-10);
    let occupations: f64 = result.natural_occupations.iter().sum();
    assert!((occupations - 4.0).abs() < 1e-10);

    // Stationary by central differences of the averaged CASCI energy.
    let order: Vec<usize> = space.core.iter().chain(&space.active).copied().collect();
    let virtuals: Vec<usize> = (0..mol.nmo()).filter(|k| !order.contains(k)).collect();
    for (p, a) in [
        (space.core[0], space.active[0]),
        (space.active[1], virtuals[0]),
        (space.active[0], space.active[3]),
    ] {
        let at = |angle: f64| {
            averaged_casci(
                &ctx,
                &mol,
                &rotated(&result.coefficients, p, a, angle),
                &space,
                sector,
                &average,
            )
        };
        let slope = (at(1e-4) - at(-1e-4)) / 2e-4;
        assert!(slope.abs() < 1e-6, "({p}, {a}): {slope}");
    }

    // Below the average in the HF orbitals and in the state-specific ones;
    // its lowest state above the state-specific minimum.
    let specific = casscf::run(
        &ctx,
        &reference_with(&mol, &mol.coefficients),
        &space,
        sector,
        tight(),
    )
    .expect("casscf");
    for orbitals in [&mol.coefficients, &specific.coefficients] {
        let other = averaged_casci(&ctx, &mol, orbitals, &space, sector, &average);
        assert!(
            result.energy_total < other - 1e-6,
            "{} {other}",
            result.energy_total
        );
    }
    assert!(states[0].energy_total > specific.energy_total + 1e-6);

    // Perturbation theory re-solves one state; on an average it is refused.
    let refused = mrpt::run(&ctx, &result, &mrpt::Settings::default()).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
}

#[test]
fn one_state_is_the_state_specific_casscf_and_weights_are_relative() {
    let ctx = Ctx::new();
    let mol = water(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let specific = casscf::run(
        &ctx,
        &reference_with(&mol, &mol.coefficients),
        &space,
        closed(4),
        tight(),
    )
    .expect("casscf");
    let one = converged(&ctx, &mol, &space, &StateAverage::equal(1).expect("one"));
    assert!((one.energy_total - specific.energy_total).abs() < 1e-10);
    assert!(specific.spin_squared.abs() < 1e-9);

    let halves = converged(
        &ctx,
        &mol,
        &space,
        &StateAverage::new(&[1.0, 1.0]).expect("w"),
    );
    let doubled = converged(
        &ctx,
        &mol,
        &space,
        &StateAverage::new(&[2.0, 2.0]).expect("w"),
    );
    assert_eq!(
        halves.energy_total.to_bits(),
        doubled.energy_total.to_bits()
    );
    assert_eq!(halves.coefficients, doubled.coefficients);
    assert_eq!(
        StateAverage::new(&[3.0, 1.0]).expect("w").weights(),
        &[0.75, 0.25]
    );
    for bad in [vec![], vec![1.0, 0.0], vec![1.0, -1.0], vec![f64::NAN]] {
        assert_eq!(
            StateAverage::new(&bad).unwrap_err().code(),
            "INVALID_INPUT",
            "{bad:?}"
        );
    }
}

#[test]
fn an_average_that_cuts_a_degenerate_level_is_refused() {
    let ctx = Ctx::new();
    // Two identical hydrogen molecules a thousand bohr apart: the first
    // excited singlet is one molecule's or the other's, a level of two whose
    // splitting, the transition dipoles' coupling, is of order 1e-9 Eh.
    let atoms = [
        ("H", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.0, 1.4]),
        ("H", [1000.0, 0.0, 0.0]),
        ("H", [1000.0, 0.0, 1.4]),
    ];
    let mol = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..4).collect(),
        electrons: 4,
    };
    let refused = casscf::run_state_averaged(
        &ctx,
        &reference_with(&mol, &mol.coefficients),
        &space,
        closed(4),
        &StateAverage::equal(2).expect("weights"),
        tight(),
    )
    .unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED", "{refused}");
    assert!(refused.to_string().contains("degenerate"), "{refused}");
}

/// Water in 6-31G at the job tests' geometry, in bohr.
fn water_job_geometry(ctx: &Ctx) -> Molecular {
    let b = 1.0 / 0.529_177_210_903;
    let atoms = [
        ("O", [0.0, 0.0, 0.0]),
        ("H", [0.0, 0.757 * b, 0.587 * b]),
        ("H", [0.0, -0.757 * b, 0.587 * b]),
    ];
    molecular(ctx, &molecule(&atoms, 0), "6-31G")
}

#[test]
fn the_relaxed_check_leaves_a_saddle_the_model_calls_a_minimum() {
    let ctx = Ctx::new();
    let mol = water_job_geometry(&ctx);
    let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
    let sector = closed(4);
    let average = StateAverage::equal(3).expect("weights");
    let result = casscf::run_state_averaged(
        &ctx,
        &reference_with(&mol, &mol.coefficients),
        &space,
        sector,
        &average,
        tight(),
    )
    .expect("sa-casscf");
    let check = result.relaxed.expect("relaxed check");
    // From the Hartree–Fock orbitals the model's first minimum is a saddle
    // of the relaxed energy (model curvature +0.016, relaxed −0.020).
    assert!(check.escapes >= 1, "{check:?}");
    assert!(check.lowest_curvature > casscf::RELAXED_NEGATIVE_CURVATURE);

    // The check's curvature is the lowest eigenvalue of the Hessian of the
    // relaxed energy by central differences of the exact gradient over every
    // rotation, taken here column by column.
    let gradient = |c: &Matrix<f64>| {
        casscf::state_averaged_orbital_gradient(
            &ctx,
            &reference_with(&mol, c),
            &space,
            sector,
            &average,
            0,
        )
        .expect("gradient")
    };
    let pairs = gradient(&result.coefficients).rotations;
    let r = pairs.len();
    let h = 1e-4;
    let mut hessian = Matrix::zeros(r, r);
    for (j, &(a, p)) in pairs.iter().enumerate() {
        let plus = gradient(&rotated(&result.coefficients, p, a, h)).values;
        let minus = gradient(&rotated(&result.coefficients, p, a, -h)).values;
        for i in 0..r {
            hessian.set(i, j, (plus[i] - minus[i]) / (2.0 * h));
        }
    }
    let mut symmetric = Matrix::zeros(r, r);
    for i in 0..r {
        for j in 0..r {
            symmetric.set(i, j, 0.5 * (hessian.get(i, j) + hessian.get(j, i)));
        }
    }
    let (values, _) = qemicore_tensor::linalg::eigh(&ctx, &symmetric).expect("eigh");
    assert!(
        (values[0] - check.lowest_curvature).abs() < 1e-5,
        "{} against {}",
        values[0],
        check.lowest_curvature
    );
    assert!(values[0] > 0.0);
    // And the model is no lower than the relaxed energy's curvature.
    assert!(result.lowest_curvature.expect("model") > values[0]);
}
