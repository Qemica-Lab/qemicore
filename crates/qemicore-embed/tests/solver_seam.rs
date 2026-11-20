//! The solver seam from this crate's side: quantum defect embedding hands its
//! effective Hamiltonians to a `qemicore_wannier::solver::Solver`, and the
//! default reproduces the dense diagonalisation it always made to the bit;
//! the DMFT loop reached through `AsImpurity` is the loop reached through the
//! exact-diagonalisation solver itself, to the bit.

mod support;

use std::sync::atomic::{AtomicUsize, Ordering};

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_embed::dmft::{self, Problem as DmftProblem, Settings as DmftSettings};
use qemicore_embed::impurity::{EdSettings, ExactDiagonalisation, Matsubara};
use qemicore_embed::lattice::Basis;
use qemicore_embed::qdet::{self, Screening, Selection, Settings};
use qemicore_wannier::solver::{AsImpurity, Identity, Problem, Solution, Solver};
use support::hartree_fock;

/// Exact diagonalisation under another name, counting its solves.
struct Counting(AtomicUsize);

impl Solver for Counting {
    fn identity(&self) -> Identity {
        Identity {
            name: "counting",
            ..Solver::identity(&ExactDiagonalisation::default())
        }
    }

    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Solver::solve(&ExactDiagonalisation::default(), ctx, problem)
    }
}

/// Three H₂ molecules, the middle one stretched: the defect of
/// `tests/qdet.rs`.
#[test]
fn quantum_defect_embedding_solves_through_the_trait_and_the_default_is_unchanged() {
    let ctx = Ctx::new();
    let mut atoms = Vec::new();
    let mut x = 0.0;
    let mut centre = [0.0; 3];
    for index in 0..3 {
        let bond = if index == 1 { 2.4 } else { 1.4 };
        atoms.push(("H", [x, 0.0, 0.0]));
        atoms.push(("H", [x + bond, 0.0, 0.0]));
        if index == 1 {
            centre = [x + 0.5 * bond, 0.0, 0.0];
        }
        x += bond + 3.0;
    }
    let system = hartree_fock(&ctx, &atoms, "STO-3G");
    let at: Vec<[f64; 3]> = atoms.iter().map(|(_, r)| *r).collect();
    let settings = Settings {
        selection: Selection {
            centre,
            radius: 1.3,
            threshold: 0.5,
        },
        screening: Screening::Crpa,
        states: 4,
    };
    let default = qdet::run(&ctx, &system.reference(), &at, settings).expect("default");
    let counting = Counting(AtomicUsize::new(0));
    let through =
        qdet::run_with(&ctx, &system.reference(), &at, settings, &counting).expect("trait");
    // The bare and the screened Hamiltonian: one solve each.
    assert_eq!(counting.0.load(Ordering::Relaxed), 2);
    let screened = |r: &qdet::QdetResult| r.screened.clone().expect("screened");
    for (a, b) in [
        (&default.bare, &through.bare),
        (&screened(&default), &screened(&through)),
    ] {
        assert_eq!(a.states, b.states);
        for (x, y) in a.states.iter().zip(&b.states) {
            assert_eq!(x.energy.to_bits(), y.energy.to_bits());
            assert_eq!(x.spin_squared.to_bits(), y.spin_squared.to_bits());
        }
        assert_eq!(a.solver.name, "exact diagonalisation");
        assert_eq!(b.solver.name, "counting");
        let residual = &a.solver_errors[0];
        assert_eq!(residual.name, "solver.residual");
        assert_eq!(residual.basis, Basis::Bound);
        assert!(residual.value.expect("measured") < 1e-10);
    }
}

/// The DMFT loop through `AsImpurity` is the loop through the solver itself.
#[test]
fn the_dmft_loop_through_the_general_seam_is_the_same_loop() {
    let ed = ExactDiagonalisation(EdSettings::default());
    let settings = DmftSettings {
        bath_orbitals: 3,
        grid: Matsubara {
            beta: 50.0,
            count: 64,
        },
        fit_frequencies: 32,
        ..DmftSettings::default()
    };
    let problem = DmftProblem::bethe(1.0, 2.0, 1.0);
    let ctx = Ctx::new();
    let direct = dmft::run(&ctx, &problem, settings, &ed).expect("direct");
    let seam = dmft::run(&ctx, &problem, settings, &AsImpurity(&ed)).expect("seam");
    assert!(direct.converged);
    assert_eq!(
        direct.energy_per_site.to_bits(),
        seam.energy_per_site.to_bits()
    );
    assert_eq!(direct.self_energy, seam.self_energy);
    assert_eq!(direct.history, seam.history);
}
