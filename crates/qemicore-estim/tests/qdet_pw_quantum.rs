//! The point-defect pipeline of `qemicore_embed::qdet_pw` with the quantum
//! solver as its step: supercell → plane-wave Kohn–Sham reference at Γ →
//! the defect's active space → its ground and excited states, the solver
//! chosen by a registry under a quantum verdict, against the classical
//! default on the same pipeline. The defect is the model of the embed test:
//! one hydrogen of a compressed H₂ crystal (2 × 2 × 1 supercell, 3 Ha) replaced
//! by helium with charge +1, a (2e, 2o) active space of four qubits.

#![allow(
    clippy::float_cmp,
    reason = "the test compares solver identities and exact multiplicities"
)]

use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_embed::qdet_pw::{self, Defect, DefectKind, Settings, Step};
use qemicore_estim::krylov_solver::{self, QuantumKrylov};
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_wannier::active_ed::ExactDiagonalisation;
use qemicore_wannier::solver::{Registry, Verdict};

#[test]
fn the_defect_pipeline_with_the_quantum_solver_chosen_by_verdict() {
    let ctx = Ctx::new();
    let a = 5.5;
    let lattice =
        Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]].map(|v| v.map(Length::bohr)))
            .expect("lattice");
    let h = 0.7 / a;
    let primitive = Crystal::new(
        &ctx,
        lattice,
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.5 - h, 0.5, 0.5],
            },
            Site {
                z: 1,
                fractional: [0.5 + h, 0.5, 0.5],
            },
        ],
    )
    .expect("crystal");
    let defect = Defect {
        kind: DefectKind::Substitution { z: 2 },
        site: 0,
        supercell: [2, 2, 1],
        charge: 1,
    };
    let mut settings = Settings::new(3.0);
    settings.scf.allow_low_cutoff = true;
    settings.scf.extra_bands = 6;
    settings.scf.energy_tolerance = 1e-7;
    settings.scf.density_tolerance = 1e-5;
    settings.radius = 2.5;
    settings.threshold = 0.4;

    let classical =
        qdet_pw::run(&ctx, &primitive, &defect, &Pbe, &settings, Step::Exact).expect("classical");
    let ed = ExactDiagonalisation::default();
    let quantum = QuantumKrylov::default();
    let registry = Registry::new(&ed).expect("registry").with(&quantum);
    let verdict = Verdict::quantum("asserted by the test");
    let routed = qdet_pw::run(
        &ctx,
        &primitive,
        &defect,
        &Pbe,
        &settings,
        Step::Routed {
            registry: &registry,
            verdict: &verdict,
        },
    )
    .expect("quantum");
    assert_eq!(routed.active, classical.active);
    assert_eq!(routed.choices.len(), 2);
    for choice in &routed.choices {
        assert_eq!(choice.chosen, krylov_solver::IDENTITY);
        assert!(!choice.fallback);
    }
    let screened = |r: &qdet_pw::DefectQdet| r.screened.clone().expect("screened");
    for (x, y) in [
        (&classical.bare, &routed.bare),
        (&screened(&classical), &screened(&routed)),
    ] {
        assert_eq!(y.solver, krylov_solver::IDENTITY);
        assert_eq!(x.states.len(), y.states.len());
        for (p, q) in x.states.iter().zip(&y.states) {
            assert!((p.energy - q.energy).abs() < 1e-8, "{p:?} vs {q:?}");
            assert!((p.excitation - q.excitation).abs() < 1e-8);
            assert_eq!(p.multiplicity, q.multiplicity);
        }
        assert_eq!(y.states[0].multiplicity, Some(1));
        assert_eq!(y.states[1].multiplicity, Some(3));
    }
}
