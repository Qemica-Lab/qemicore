//! The solver seam: the exact-diagonalisation default reproduces the
//! impurity route both DMFT loops call to the bit, through every way of
//! reaching it; the general trait on the Hubbard dimer against its closed
//! form and on a single level against its Green's function on both axes; the
//! refusals; and the registry, which keeps the classical default unless the
//! verdict is quantum and falls back when a quantum solver refuses.
#![allow(
    clippy::float_cmp,
    reason = "bitwise identity is the claim of the first tests"
)]

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_wannier::active_ed::{self, EdSettings, ExactDiagonalisation};
use qemicore_wannier::crossover::{Crossover, DoubleKind, ErrorKind, Method, Omitted, Row};
use qemicore_wannier::dmft::{self, Lattice, Settings};
use qemicore_wannier::hubbard::{Boundary, Cluster, Filling};
use qemicore_wannier::model::Basis;
use qemicore_wannier::solver::{
    AsImpurity, Axis, GreenRequest, Identity, ImpurityModel, ImpuritySolver, Matsubara, Particles,
    Problem, Registry, Request, Route, Solution, Solver, SolverKind, Temperature, Verdict,
};

const ED: ExactDiagonalisation = ExactDiagonalisation(EdSettings {
    sector: None,
    continued_fraction_steps: 200,
    ground_tolerance: 1e-9,
    degeneracy_tolerance: 1e-8,
});

const GRID: Matsubara = Matsubara {
    beta: 40.0,
    count: 32,
};

/// The exact-diagonalisation solver behind the general trait only: no
/// impurity route of its own, so [`AsImpurity`] must build the impurity
/// solution from the general solve.
struct Opaque;

impl Solver for Opaque {
    fn identity(&self) -> Identity {
        Identity {
            name: "opaque exact diagonalisation",
            module: "tests/solver.rs",
            kind: SolverKind::ClassicalExact,
        }
    }

    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution> {
        Solver::solve(&ED, ctx, problem)
    }
}

/// A solver that returns only energies.
struct EnergyOnly;

impl Solver for EnergyOnly {
    fn identity(&self) -> Identity {
        Identity {
            name: "energy only",
            module: "tests/solver.rs",
            kind: SolverKind::ClassicalExact,
        }
    }

    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution> {
        let mut plain = problem.clone();
        plain.request = Request::energy();
        Solver::solve(&ED, ctx, &plain)
    }
}

fn anderson() -> ImpurityModel {
    ImpurityModel {
        level: -0.8,
        interaction: 2.0,
        bath_levels: vec![-0.6, 0.1, 0.7],
        bath_couplings: vec![0.35, 0.3, 0.25],
    }
}

fn bits(values: &[Complex]) -> Vec<(u64, u64)> {
    values
        .iter()
        .map(|z| (z.re.to_bits(), z.im.to_bits()))
        .collect()
}

/// The default reproduces the impurity solver to the bit through the
/// impurity trait, through [`AsImpurity`] (which hands over the solver's own
/// route) and, for the Green's function, through the general solve; the
/// opaque route agrees to rounding.
#[test]
fn the_default_reproduces_the_impurity_route_to_the_bit() {
    let ctx = Ctx::new();
    let model = anderson();
    let direct = active_ed::run(&ctx, &model, GRID, EdSettings::default()).expect("run");
    let through_trait = ImpuritySolver::solve(&ED, &ctx, &model, GRID).expect("trait");
    let through_seam = AsImpurity(&ED).solve(&ctx, &model, GRID).expect("seam");
    for other in [&through_trait, &through_seam] {
        assert_eq!(bits(&other.green), bits(&direct.green));
        assert_eq!(bits(&other.self_energy), bits(&direct.self_energy));
        assert_eq!(
            other.ground_energy.to_bits(),
            direct.ground_energy.to_bits()
        );
        assert_eq!(
            other.hybridisation_energy.to_bits(),
            direct.hybridisation_energy.to_bits()
        );
    }
    let general = Solver::solve(&ED, &ctx, &Problem::impurity(&model, GRID)).expect("general");
    let green = general.green.as_ref().expect("asked for");
    assert_eq!(bits(&green.values), bits(&direct.green));
    assert_eq!(general.energy.to_bits(), direct.ground_energy.to_bits());
    assert_eq!(general.sectors, direct.sectors);
    assert_eq!(general.degeneracy, direct.degeneracy);

    let opaque = AsImpurity(&Opaque)
        .solve(&ctx, &model, GRID)
        .expect("opaque");
    assert_eq!(opaque.solver, "opaque exact diagonalisation");
    assert_eq!(bits(&opaque.green), bits(&direct.green));
    assert_eq!(bits(&opaque.self_energy), bits(&direct.self_energy));
    for (a, b) in [
        (opaque.occupation, direct.occupation),
        (opaque.double_occupancy, direct.double_occupancy),
        (opaque.hybridisation_energy, direct.hybridisation_energy),
    ] {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
}

/// `dmft::run` is `dmft::run_with` at its default, the exact-diagonalisation
/// solver of `active_ed`, to the bit; the loop through the opaque route
/// reaches the same fixed point.
#[test]
fn the_dmft_loop_reaches_the_impurity_only_through_the_seam() {
    let bethe = Lattice::Bethe {
        half_bandwidth: 1.0,
    };
    let settings = Settings {
        frequencies: 64,
        fit_frequencies: 32,
        ..Settings::new(2.0, 1.0)
    };
    let ctx = Ctx::new();
    let default = dmft::run(&ctx, &bethe, &settings).expect("default");
    let explicit = dmft::run_with(&ctx, &bethe, &settings, &ED).expect("explicit");
    assert_eq!(
        default.energy_per_site.to_bits(),
        explicit.energy_per_site.to_bits()
    );
    assert_eq!(default.self_energy, explicit.self_energy);
    assert_eq!(default.cost, explicit.cost);
    let opaque = dmft::run_with(&ctx, &bethe, &settings, &AsImpurity(&Opaque)).expect("opaque");
    assert!(default.converged && opaque.converged);
    assert_eq!(opaque.degeneracy, default.degeneracy);
    for (a, b) in [
        (opaque.energy_per_site, default.energy_per_site),
        (opaque.quasiparticle_weight, default.quasiparticle_weight),
        (opaque.double_occupancy, default.double_occupancy),
    ] {
        assert!((a - b).abs() < 1e-8, "{a} vs {b}");
    }
}

/// The two-site Hubbard model, `h = −t` between the sites and `(pp|pp) = U`.
fn dimer(t: f64, u: f64, shift: f64) -> ActiveHamiltonian {
    let mut one_body = Matrix::zeros(2, 2);
    one_body.set(0, 1, -t);
    one_body.set(1, 0, -t);
    one_body.set(0, 0, shift);
    one_body.set(1, 1, shift);
    let mut two_body = vec![0.0; 16];
    two_body[0] = u;
    two_body[15] = u;
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: 0.5,
    }
}

/// In the `(1, 1)` sector the dimer's four states are the covalent singlet
/// `(U − √(U² + 16t²))/2`, the triplet's `S_z = 0` member at 0, the ionic
/// singlet at `U` and the upper singlet; the ground state's double occupancy
/// per site is `∂E/∂U / 2`, its bond density follows from the kinetic energy,
/// and grand-canonically at `μ = U/2` the ground state is the same singlet.
#[test]
fn the_hubbard_dimer_meets_its_closed_form_through_the_general_trait() {
    let ctx = Ctx::new();
    let (t, u) = (1.0_f64, 4.0_f64);
    let root = (u * u + 16.0 * t * t).sqrt();
    let problem = Problem {
        hamiltonian: dimer(t, u, 0.0),
        particles: Particles::Sector(Sector { alpha: 1, beta: 1 }),
        temperature: Temperature::Zero,
        request: Request {
            states: 4,
            one_rdm: true,
            double_occupancy: vec![0, 1],
            green: None,
        },
    };
    let solution = Solver::solve(&ED, &ctx, &problem).expect("dimer");
    let expected = [0.5 * (u - root), 0.0, u, 0.5 * (u + root)];
    let spins = [0.0, 2.0, 0.0, 0.0];
    assert_eq!(solution.states.len(), 4);
    for ((state, e), s2) in solution.states.iter().zip(expected).zip(spins) {
        assert!((state.energy - e).abs() < 1e-12, "{state:?} vs {e}");
        assert!((state.spin_squared - s2).abs() < 1e-12, "{state:?}");
    }
    assert!((solution.energy - expected[0]).abs() < 1e-12);
    assert_eq!(solution.degeneracy, 1);
    let double = 0.25 * (1.0 - u / root);
    for d in &solution.double_occupancy {
        assert!((d - double).abs() < 1e-12, "{d} vs {double}");
    }
    let gamma = solution.one_rdm.as_ref().expect("asked for");
    // E = −2t γ₀₁ + U (D₀ + D₁).
    let bond = -(solution.energy - 2.0 * u * double) / (2.0 * t);
    assert!((gamma.get(0, 0) - 1.0).abs() < 1e-12 && (gamma.get(1, 1) - 1.0).abs() < 1e-12);
    assert!((gamma.get(0, 1) - bond).abs() < 1e-12 && (gamma.get(1, 0) - bond).abs() < 1e-12);
    let residual = &solution.errors[0];
    assert_eq!(residual.name, "solver.residual");
    assert_eq!(residual.basis, Basis::Bound);
    assert!(residual.value.expect("measured") < 1e-12);

    let mu = 0.5 * u;
    let grand = Problem {
        hamiltonian: dimer(t, u, -mu),
        particles: Particles::GrandCanonical,
        request: Request::energy(),
        ..problem
    };
    let solution = Solver::solve(&ED, &ctx, &grand).expect("grand");
    assert!((solution.energy - (expected[0] - 2.0 * mu)).abs() < 1e-12);
    assert_eq!(solution.sectors, vec![Sector { alpha: 1, beta: 1 }]);
}

/// A single level `ε` below the chemical potential, without interaction, is
/// doubly occupied and has `G(z) = 1/(z − ε)` on the Matsubara and on the
/// real axis.
#[test]
fn a_single_level_has_its_green_function_on_both_axes() {
    let ctx = Ctx::new();
    let level = -0.3;
    let mut one_body = Matrix::zeros(1, 1);
    one_body.set(0, 0, level);
    for axis in [
        Axis::Matsubara(GRID),
        Axis::Real {
            frequencies: vec![-1.0, -0.3, 0.0, 0.5],
            broadening: 0.05,
        },
    ] {
        let problem = Problem {
            hamiltonian: ActiveHamiltonian {
                one_body: one_body.clone(),
                two_body: vec![0.0],
                core_energy: 0.0,
            },
            particles: Particles::GrandCanonical,
            temperature: Temperature::Zero,
            request: Request {
                green: Some(GreenRequest { orbital: 0, axis }),
                ..Request::energy()
            },
        };
        let solution = Solver::solve(&ED, &ctx, &problem).expect("level");
        assert!((solution.energy - 2.0 * level).abs() < 1e-14);
        let green = solution.green.expect("asked for");
        assert!(green.exact && green.norm_defect < 1e-14);
        for (z, g) in green.points.iter().zip(&green.values) {
            let d = *z - Complex::real(level);
            let exact = Complex::new(d.re / d.norm_sqr(), -d.im / d.norm_sqr());
            assert!((*g - exact).abs() < 1e-13, "{z:?}: {g:?} vs {exact:?}");
        }
    }
}

/// Every refusal is named: a Green's function of a fixed sector at a finite
/// temperature (its Lehmann sum needs the neighbouring sectors, which a
/// canonical ensemble does not hold), a grid at another `β`, excited states of a
/// grand-canonical problem, integrals without the chemists' symmetries, an
/// orbital that does not exist, and a solver without a Green's function
/// behind the impurity seam.
#[test]
fn what_the_solver_does_not_do_is_refused_by_name() {
    let ctx = Ctx::new();
    let base = Problem {
        hamiltonian: dimer(1.0, 2.0, 0.0),
        particles: Particles::Sector(Sector { alpha: 1, beta: 1 }),
        temperature: Temperature::Zero,
        request: Request::energy(),
    };
    let code = |problem: &Problem| {
        Solver::solve(&ED, &ctx, problem)
            .unwrap_err()
            .code()
            .to_owned()
    };
    let hot = Problem {
        temperature: Temperature::Finite { beta: 10.0 },
        request: Request {
            green: Some(GreenRequest {
                orbital: 0,
                axis: Axis::Matsubara(Matsubara {
                    beta: 10.0,
                    count: 8,
                }),
            }),
            ..Request::energy()
        },
        ..base.clone()
    };
    assert_eq!(code(&hot), "UNSUPPORTED");
    assert!(ED.admits(&hot).is_err());
    let mismatched = Problem {
        request: Request {
            green: Some(GreenRequest {
                orbital: 0,
                axis: Axis::Matsubara(GRID),
            }),
            ..Request::energy()
        },
        ..hot.clone()
    };
    assert_eq!(code(&mismatched), "INVALID_INPUT");
    let excited = Problem {
        particles: Particles::GrandCanonical,
        request: Request {
            states: 2,
            ..Request::energy()
        },
        ..base.clone()
    };
    assert_eq!(code(&excited), "UNSUPPORTED");
    let mut skewed = base.clone();
    skewed.hamiltonian.one_body.set(0, 1, -0.5);
    assert_eq!(code(&skewed), "INVALID_INPUT");
    let mut missing = base.clone();
    missing.request.double_occupancy = vec![2];
    assert_eq!(code(&missing), "INVALID_INPUT");

    let error = AsImpurity(&EnergyOnly)
        .solve(&ctx, &anderson(), GRID)
        .unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("Green"), "{error}");
}

/// A stand-in for a quantum solver, with a switch for each way it can
/// decline: before any work, during the solve, or by failing outright.
struct Quantum {
    name: &'static str,
    refuse_admission: bool,
    refuse_solve: bool,
    fail: bool,
}

impl Quantum {
    const fn new(name: &'static str) -> Self {
        Self {
            name,
            refuse_admission: false,
            refuse_solve: false,
            fail: false,
        }
    }
}

impl Solver for Quantum {
    fn identity(&self) -> Identity {
        Identity {
            name: self.name,
            module: "tests/solver.rs",
            kind: SolverKind::QuantumSimulated,
        }
    }

    fn admits(&self, problem: &Problem) -> Result<()> {
        if self.refuse_admission {
            return Err(QError::Unsupported {
                what: format!("{} orbitals on four qubits", problem.orbitals()),
                hint: None,
            });
        }
        Ok(())
    }

    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution> {
        if self.fail {
            return Err(QError::Numeric {
                operation: "tests/quantum".into(),
                message: "the phase estimate did not settle".into(),
            });
        }
        if self.refuse_solve {
            return Err(QError::Unsupported {
                what: "the circuit exceeds the gate budget".into(),
                hint: None,
            });
        }
        let mut solution = Solver::solve(&ED, ctx, problem)?;
        solution.solver = self.identity();
        Ok(solution)
    }
}

fn problem() -> Problem {
    Problem {
        hamiltonian: dimer(1.0, 4.0, 0.0),
        particles: Particles::Sector(Sector { alpha: 1, beta: 1 }),
        temperature: Temperature::Zero,
        request: Request::energy(),
    }
}

/// The classical default runs under a classical or an undetermined verdict
/// without any alternative being tried; under a quantum verdict the first
/// quantum alternative that admits the problem runs; a quantum default is
/// refused.
#[test]
fn the_registry_keeps_the_classical_default_unless_the_verdict_is_quantum() {
    let ctx = Ctx::new();
    let quantum = Quantum::new("statevector phase estimation");
    let registry = Registry::new(&ED).expect("registry").with(&quantum);
    for verdict in [
        Verdict::classical("exact diagonalisation reaches the target"),
        Verdict::undetermined("no resource estimate"),
    ] {
        let selection = registry.select(&verdict, &problem()).expect("select");
        assert_eq!(selection.choice.chosen, ED.identity());
        assert!(selection.choice.declined.is_empty() && !selection.choice.fallback);
        let (solution, choice) = registry.solve(&ctx, &verdict, &problem()).expect("solve");
        assert_eq!(solution.solver, ED.identity());
        assert_eq!(choice, selection.choice);
    }
    let verdict = Verdict::quantum("the resource estimate is below the classical cost");
    let (solution, choice) = registry.solve(&ctx, &verdict, &problem()).expect("quantum");
    assert_eq!(solution.solver.name, "statevector phase estimation");
    assert!(!choice.fallback && choice.declined.is_empty());
    assert!(choice.summary().contains("statevector phase estimation"));
    assert!(Registry::new(&quantum).is_err());
}

/// A quantum solver that refuses before any work, or during its solve, is
/// recorded with its reason and the classical default answers; one that
/// fails rather than refuses fails the step.
#[test]
fn a_refusing_quantum_solver_falls_back_to_the_classical_default() {
    let ctx = Ctx::new();
    let verdict = Verdict::quantum("a resource estimate favours phase estimation");
    let early = Quantum {
        refuse_admission: true,
        ..Quantum::new("too small")
    };
    let late = Quantum {
        refuse_solve: true,
        ..Quantum::new("over budget")
    };
    let registry = Registry::new(&ED).expect("registry").with(&early);
    let selection = registry.select(&verdict, &problem()).expect("select");
    assert_eq!(selection.choice.chosen, ED.identity());
    assert!(selection.choice.fallback);
    assert_eq!(selection.choice.declined.len(), 1);
    assert!(selection.choice.declined[0].reason.contains("four qubits"));

    let registry = Registry::new(&ED)
        .expect("registry")
        .with(&early)
        .with(&late);
    let (solution, choice) = registry
        .solve(&ctx, &verdict, &problem())
        .expect("fallback");
    assert_eq!(solution.solver, ED.identity());
    let direct = Solver::solve(&ED, &ctx, &problem()).expect("direct");
    assert_eq!(solution.energy.to_bits(), direct.energy.to_bits());
    assert!(choice.fallback);
    let names: Vec<&str> = choice.declined.iter().map(|d| d.solver.name).collect();
    assert_eq!(names, ["too small", "over budget"]);
    assert!(choice.summary().contains("fell back"));

    let broken = Quantum {
        fail: true,
        ..Quantum::new("broken")
    };
    let registry = Registry::new(&ED).expect("registry").with(&broken);
    let error = registry.solve(&ctx, &verdict, &problem()).unwrap_err();
    assert_eq!(error.code(), "NUMERIC", "{error}");
}

fn row(method: Method, error: Option<f64>) -> Row {
    Row {
        method,
        energy_per_site: -0.5,
        energy_error: error,
        energy_error_kind: if error.is_some() {
            ErrorKind::Residual
        } else {
            ErrorKind::None
        },
        double_occupancy: 0.1,
        double_occupancy_error: None,
        double_occupancy_kind: DoubleKind::Exact,
        cost: Vec::new(),
        notes: Vec::new(),
    }
}

/// The crossover comparison is classical where exact diagonalisation meets
/// the target and undetermined where it does not or did not run; it is
/// never quantum.
#[test]
fn the_verdict_from_the_classical_comparison() {
    let cluster = Cluster::chain(4, 1.0, 4.0, Boundary::Open).expect("chain");
    let comparison = |rows: Vec<Row>, omitted: Vec<Omitted>| Crossover {
        cluster: cluster.clone(),
        filling: Filling::half(4).expect("half"),
        rows,
        omitted,
    };
    let exact = comparison(
        vec![
            row(Method::ExactDiagonalisation, Some(1e-12)),
            row(Method::Dmft, None),
        ],
        Vec::new(),
    );
    let verdict = Verdict::from_crossover(&exact, 1e-6).expect("verdict");
    assert_eq!(verdict.route, Route::Classical, "{}", verdict.reason);
    assert_eq!(
        Verdict::from_crossover(&exact, 1e-14).expect("tight").route,
        Route::Undetermined
    );
    let large = comparison(
        vec![row(Method::Afqmc, Some(1e-3))],
        vec![Omitted {
            method: Method::ExactDiagonalisation,
            reason: "the sector is above the ceiling".into(),
        }],
    );
    let verdict = Verdict::from_crossover(&large, 1e-6).expect("verdict");
    assert_eq!(verdict.route, Route::Undetermined);
    assert!(
        verdict.reason.contains("above the ceiling"),
        "{}",
        verdict.reason
    );
    assert!(Verdict::from_crossover(&exact, 0.0).is_err());
}
