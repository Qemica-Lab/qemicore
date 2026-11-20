//! The quantum Krylov solver against the classical default on the same
//! problems: an Anderson impurity's ground state, density matrix, double
//! occupancy and Green's function; the lowest states of a sector with their
//! spins; the DMFT loop driven by each solver on the same impurity; quantum
//! defect embedding's ground and excited states; the product formula's term;
//! the registry's choice by verdict and its fallback; and the refusals.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_embed::Reference;
use qemicore_embed::dmft::{self, Problem as DmftProblem, Settings as DmftSettings};
use qemicore_embed::fragment;
use qemicore_embed::qdet::{self, Screening, Selection, Settings as QdetSettings};
use qemicore_estim::hadamard_test::Evolution;
use qemicore_estim::krylov_solver::{self, QuantumKrylov, Settings};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening as Eri};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;
use qemicore_wannier::active_ed::ExactDiagonalisation;
use qemicore_wannier::model::Basis;
use qemicore_wannier::solver::{
    AsImpurity, Axis, GreenRequest, ImpurityModel, Matsubara, Particles, Problem, Registry,
    Request, Solution, Solver, SolverKind, Temperature, Verdict,
};

const GRID: Matsubara = Matsubara {
    beta: 40.0,
    count: 24,
};

fn anderson(bath: usize) -> ImpurityModel {
    let levels = [-0.7, 0.15, 0.6];
    let couplings = [0.35, 0.3, 0.4];
    ImpurityModel {
        level: -0.9,
        interaction: 2.0,
        bath_levels: levels[..bath].to_vec(),
        bath_couplings: couplings[..bath].to_vec(),
    }
}

fn term<'a>(solution: &'a Solution, name: &str) -> &'a qemicore_wannier::model::ErrorTerm {
    solution
        .errors
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("no {name} term"))
}

/// One impurity with two and with three bath levels (six and eight qubits),
/// grand-canonically: the ground energy within `1e-8`, the sector, the
/// density matrix, the double occupancy and the Green's function on the
/// Matsubara axis and the real axis within `1e-6` of exact diagonalisation,
/// with the residual bound covering the energy difference.
#[test]
fn the_quantum_solver_matches_exact_diagonalisation_on_an_impurity() {
    let ctx = Ctx::new();
    let quantum = QuantumKrylov::default();
    let ed = ExactDiagonalisation::default();
    for bath in [2, 3] {
        let model = anderson(bath);
        let problem = Problem::impurity(&model, GRID);
        let exact = Solver::solve(&ed, &ctx, &problem).expect("ed");
        let found = Solver::solve(&quantum, &ctx, &problem).expect("quantum");
        assert_eq!(found.solver.kind, SolverKind::QuantumSimulated);
        assert!(
            (found.energy - exact.energy).abs() < 1e-8,
            "{bath}: {} vs {}",
            found.energy,
            exact.energy
        );
        assert_eq!(found.sectors, exact.sectors);
        let residual = term(&found, "solver.residual");
        assert_eq!(residual.basis, Basis::Bound);
        let bound = residual.value.expect("measured");
        assert!(bound < 1e-6, "{bound}");
        assert!((found.energy - exact.energy).abs() <= bound + 1e-12);
        let (a, b) = (
            found.one_rdm.as_ref().expect("quantum"),
            exact.one_rdm.as_ref().expect("ed"),
        );
        for p in 0..model.orbitals() {
            for q in 0..model.orbitals() {
                assert!((a.get(p, q) - b.get(p, q)).abs() < 1e-6, "{p}{q}");
            }
        }
        assert!((found.double_occupancy[0] - exact.double_occupancy[0]).abs() < 1e-6);
        let (ga, gb) = (
            found.green.as_ref().expect("quantum"),
            exact.green.as_ref().expect("ed"),
        );
        for (x, y) in ga.values.iter().zip(&gb.values) {
            assert!((*x - *y).abs() < 1e-6, "{bath}: {x:?} vs {y:?}");
        }
        assert!(ga.norm_defect < 1e-6);
        assert!(term(&found, "sampling.shots").value.is_none());

        let mut real = problem.clone();
        real.request.green = Some(GreenRequest {
            orbital: 0,
            axis: Axis::Real {
                frequencies: vec![-2.0, -0.5, 0.0, 0.4, 1.5],
                broadening: 0.1,
            },
        });
        let exact = Solver::solve(&ed, &ctx, &real).expect("ed");
        let found = Solver::solve(&quantum, &ctx, &real).expect("quantum");
        let (ga, gb) = (
            found.green.as_ref().expect("quantum"),
            exact.green.as_ref().expect("ed"),
        );
        for (x, y) in ga.values.iter().zip(&gb.values) {
            assert!((*x - *y).abs() < 1e-6, "{bath}: {x:?} vs {y:?}");
        }
    }
}

fn dimer(t: f64, u: f64) -> ActiveHamiltonian {
    let mut one_body = Matrix::zeros(2, 2);
    one_body.set(0, 1, -t);
    one_body.set(1, 0, -t);
    let mut two_body = vec![0.0; 16];
    two_body[0] = u;
    two_body[15] = u;
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: 0.0,
    }
}

/// The Hubbard dimer's four `(1, 1)` states, the triplet's `S_z = 0` member
/// among them, with `⟨S²⟩`: references beyond the aufbau determinant put the
/// open-shell states in the space. And three orbitals with every kind of
/// integral in the `(2, 1)` sector.
#[test]
fn the_lowest_states_of_a_sector_and_their_spins() {
    let ctx = Ctx::new();
    let quantum = QuantumKrylov::default();
    let ed = ExactDiagonalisation::default();
    let n = 3;
    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..=p {
            let value = ((1 + p * 3 + q * 5) as f64 * 0.83).sin();
            one_body.set(p, q, value);
            one_body.set(q, p, value);
        }
    }
    let mut two_body = vec![0.0; n * n * n * n];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let (a, b) = (p.min(q) + n * p.max(q), r.min(s) + n * r.max(s));
                    let key = a.min(b) + n * n * a.max(b);
                    two_body[((p * n + q) * n + r) * n + s] = 0.3 * (key as f64 * 0.57).cos();
                }
            }
        }
    }
    let general = ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: 0.0,
    };
    for (hamiltonian, sector, states) in [
        (dimer(1.0, 4.0), Sector { alpha: 1, beta: 1 }, 4),
        (general, Sector { alpha: 2, beta: 1 }, 4),
    ] {
        let problem = Problem {
            hamiltonian,
            particles: Particles::Sector(sector),
            temperature: Temperature::Zero,
            request: Request {
                states,
                one_rdm: true,
                double_occupancy: vec![0, 1],
                green: None,
            },
        };
        let exact = Solver::solve(&ed, &ctx, &problem).expect("ed");
        let found = Solver::solve(&quantum, &ctx, &problem).expect("quantum");
        assert_eq!(found.states.len(), states);
        for (x, y) in found.states.iter().zip(&exact.states) {
            assert!((x.energy - y.energy).abs() < 1e-8, "{x:?} vs {y:?}");
            assert!(
                (x.spin_squared - y.spin_squared).abs() < 1e-6,
                "{x:?} vs {y:?}"
            );
            assert_eq!(x.sector, sector);
        }
        for (x, y) in found.double_occupancy.iter().zip(&exact.double_occupancy) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}

/// The product formula instead of the oracle, on the half-filled dimer: the
/// energy is a Rayleigh quotient of `H` and so no lower than the exact one,
/// the formula's distance is reported as a bound on the basis, and a fine
/// enough step brings the energy to the exact one.
#[test]
fn a_product_formula_basis_is_reported_and_converges() {
    let ctx = Ctx::new();
    let problem = Problem {
        hamiltonian: dimer(1.0, 2.0),
        particles: Particles::Sector(Sector { alpha: 1, beta: 1 }),
        temperature: Temperature::Zero,
        request: Request::energy(),
    };
    let exact = Solver::solve(&ExactDiagonalisation::default(), &ctx, &problem).expect("ed");
    let solver = QuantumKrylov(Settings {
        evolution: Evolution::Trotter { order: 2, steps: 4 },
        ..Settings::default()
    });
    let found = Solver::solve(&solver, &ctx, &problem).expect("trotter");
    let trotter = term(&found, "krylov.trotter");
    assert_eq!(trotter.basis, Basis::Bound);
    assert!(trotter.value.expect("measured") > 0.0);
    assert!(found.energy >= exact.energy - 1e-10);
    assert!(
        found.energy - exact.energy < 1e-6,
        "{} vs {}",
        found.energy,
        exact.energy
    );
}

/// The DMFT loop on the half-filled Bethe lattice with three bath levels,
/// three iterations, driven once by exact diagonalisation and once by the
/// quantum solver through `AsImpurity`: the same impurity at each iteration,
/// and the same self-energy, filling and double occupancy within `1e-6` —
/// the quantum and the classical solver run against each other on the same
/// impurity.
#[test]
fn the_dmft_loop_with_the_quantum_solver_is_the_loop_with_the_classical_one() {
    let ctx = Ctx::new();
    let settings = DmftSettings {
        bath_orbitals: 3,
        grid: Matsubara {
            beta: 40.0,
            count: 48,
        },
        fit_frequencies: 24,
        max_iterations: 3,
        ..DmftSettings::default()
    };
    let problem = DmftProblem::bethe(1.0, 2.0, 1.0);
    let ed = ExactDiagonalisation::default();
    let quantum = QuantumKrylov::default();
    let classical = dmft::run(&ctx, &problem, settings, &ed).expect("classical");
    let through = dmft::run(&ctx, &problem, settings, &AsImpurity(&quantum)).expect("quantum");
    assert_eq!(through.solution.solver, krylov_solver::IDENTITY.name);
    assert_eq!(classical.history.len(), through.history.len());
    for (a, b) in classical.history.iter().zip(&through.history) {
        assert!((a.double_occupancy - b.double_occupancy).abs() < 1e-6);
        assert!((a.filling - b.filling).abs() < 1e-6);
        assert!((a.change - b.change).abs() < 1e-5);
    }
    for (a, b) in classical.self_energy.iter().zip(&through.self_energy) {
        assert!((*a - *b).abs() < 1e-6, "{a:?} vs {b:?}");
    }
    for (a, b) in classical
        .bath
        .levels
        .iter()
        .zip(&through.bath.levels)
        .chain(classical.bath.couplings.iter().zip(&through.bath.couplings))
    {
        assert!((a - b).abs() < 1e-6);
    }
    println!(
        "three iterations: Z {:.8} vs {:.8}, <n_up n_down> {:.8} vs {:.8}",
        classical.quasiparticle_weight,
        through.quasiparticle_weight,
        classical.double_occupancy,
        through.double_occupancy
    );
}

/// The registry keeps exact diagonalisation as the default; a quantum
/// verdict selects the quantum solver on a problem it admits, and on one it
/// refuses — a finite temperature, more qubits than its budget — falls back
/// to the default with the refusal recorded.
#[test]
fn the_verdict_selects_the_quantum_solver_and_a_refusal_falls_back() {
    let ctx = Ctx::new();
    let ed = ExactDiagonalisation::default();
    let quantum = QuantumKrylov::default();
    let registry = Registry::new(&ed).expect("registry").with(&quantum);
    let cold = Problem::impurity(&anderson(2), GRID);
    let verdict = Verdict::quantum("the resource estimate favours the quantum route");

    let (solution, choice) = registry.solve(&ctx, &verdict, &cold).expect("quantum");
    assert_eq!(choice.chosen, krylov_solver::IDENTITY);
    assert!(!choice.fallback && choice.declined.is_empty());
    assert_eq!(solution.solver, krylov_solver::IDENTITY);

    let (solution, choice) = registry
        .solve(
            &ctx,
            &Verdict::classical("exact diagonalisation reaches the target"),
            &cold,
        )
        .expect("classical");
    assert_eq!(solution.solver.kind, SolverKind::ClassicalExact);
    assert!(!choice.fallback);

    let mut hot = cold.clone();
    hot.temperature = Temperature::Finite { beta: GRID.beta };
    let (solution, choice) = registry.solve(&ctx, &verdict, &hot).expect("fallback");
    assert_eq!(solution.solver.kind, SolverKind::ClassicalExact);
    assert!(choice.fallback);
    assert_eq!(choice.declined.len(), 1);
    assert!(choice.declined[0].reason.contains("finite temperature"));
    assert!(choice.summary().contains("fell back"));

    let wide = Problem::impurity(
        &ImpurityModel {
            bath_levels: vec![-0.5, -0.2, 0.2, 0.5],
            bath_couplings: vec![0.3; 4],
            ..anderson(0)
        },
        GRID,
    );
    let selection = registry.select(&verdict, &wide).expect("select");
    assert_eq!(selection.choice.chosen.kind, SolverKind::ClassicalExact);
    assert!(selection.choice.declined[0].reason.contains("qubits"));
}

/// Refused by name before any work: a finite temperature, more qubits than
/// the budget, excited states of a grand-canonical problem; and settings out
/// of range.
#[test]
fn what_the_quantum_solver_does_not_do_is_refused() {
    let ctx = Ctx::new();
    let quantum = QuantumKrylov::default();
    let mut hot = Problem::impurity(&anderson(1), GRID);
    hot.temperature = Temperature::Finite { beta: GRID.beta };
    let error = Solver::solve(&quantum, &ctx, &hot).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("thermal-state preparation"),
        "{error}"
    );
    let narrow = QuantumKrylov(Settings {
        max_qubits: 4,
        ..Settings::default()
    });
    let error = narrow
        .admits(&Problem::impurity(&anderson(2), GRID))
        .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    let mut excited = Problem::impurity(&anderson(1), GRID);
    excited.request.states = 2;
    assert_eq!(quantum.admits(&excited).unwrap_err().code(), "UNSUPPORTED");
    for settings in [
        Settings {
            max_qubits: 11,
            ..Settings::default()
        },
        Settings {
            threshold: 1.0,
            ..Settings::default()
        },
        Settings {
            dimension: Some(0),
            ..Settings::default()
        },
    ] {
        let error = QuantumKrylov(settings)
            .admits(&Problem::impurity(&anderson(1), GRID))
            .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}

/// Three H₂ molecules in STO-3G, the middle one stretched — the defect of the
/// embedding tests — taken natively to a converged Hartree–Fock reference.
struct Chain {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
    function_atoms: Vec<usize>,
    atoms: usize,
    positions: Vec<[f64; 3]>,
    centre: [f64; 3],
}

fn chain(ctx: &Ctx) -> Chain {
    let mut atoms = Vec::new();
    let mut x = 0.0;
    let mut centre = [0.0; 3];
    for index in 0..3 {
        let bond = if index == 1 { 2.4 } else { 1.4 };
        atoms.push([x, 0.0, 0.0]);
        atoms.push([x + bond, 0.0, 0.0]);
        if index == 1 {
            centre = [x + 0.5 * bond, 0.0, 0.0];
        }
        x += bond + 3.0;
    }
    let mol = Molecule::new(
        atoms
            .iter()
            .map(|[x, y, z]| Atom::new("H", Point::bohr(*x, *y, *z)).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let eri = engine
        .eri_dense(ctx, &basis, Eri::default(), Derivative::Value)
        .expect("two-electron integrals");
    let mut settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let scf = rhf::run_with(ctx, &mol, &basis, &engine, settings, None).expect("scf");
    Chain {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
        function_atoms: fragment::function_atoms(&basis),
        atoms: mol.atoms.len(),
        positions: atoms,
        centre,
    }
}

/// Quantum defect embedding with the quantum solver for the active space's
/// ground and excited states, against the classical default on the same
/// effective Hamiltonians: the bare and the cRPA-screened Hamiltonian's four
/// lowest `S_z = 0` states, their spins and excitation energies.
#[test]
fn quantum_defect_embedding_with_the_quantum_solver() {
    let ctx = Ctx::new();
    let system = chain(&ctx);
    let reference = Reference {
        core_hamiltonian: &system.core,
        overlap: &system.overlap,
        eri: &system.eri,
        coefficients: &system.coefficients,
        alpha: system.occupied,
        beta: system.occupied,
        function_atoms: &system.function_atoms,
        atoms: system.atoms,
        nuclear_repulsion: system.nuclear,
    };
    let settings = QdetSettings {
        selection: Selection {
            centre: system.centre,
            radius: 1.3,
            threshold: 0.5,
        },
        screening: Screening::Crpa,
        states: 4,
    };
    let classical = qdet::run(&ctx, &reference, &system.positions, settings).expect("classical");
    let quantum = qdet::run_with(
        &ctx,
        &reference,
        &system.positions,
        settings,
        &QuantumKrylov::default(),
    )
    .expect("quantum");
    let screened = |r: &qdet::QdetResult| r.screened.clone().expect("screened");
    for (a, b) in [
        (&classical.bare, &quantum.bare),
        (&screened(&classical), &screened(&quantum)),
    ] {
        assert_eq!(b.solver, krylov_solver::IDENTITY);
        assert_eq!(a.states.len(), b.states.len());
        for (x, y) in a.states.iter().zip(&b.states) {
            assert!((x.energy - y.energy).abs() < 1e-8, "{x:?} vs {y:?}");
            assert!((x.excitation - y.excitation).abs() < 1e-8);
            assert!((x.spin_squared - y.spin_squared).abs() < 1e-6);
            assert_eq!(x.multiplicity, y.multiplicity);
        }
    }
}
