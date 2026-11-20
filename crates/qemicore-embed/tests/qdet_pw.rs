//! The plane-wave point-defect pipeline on the cheapest defect the bundled
//! pseudopotentials allow: one hydrogen of a compressed H₂ molecular crystal
//! replaced by helium in a 2 × 2 × 1 supercell, charged +1 so that the
//! defect is the closed-shell HeH⁺ cation. Its σ orbital (mostly He 1s, below
//! the host's bands) and σ* orbital (the lowest empty band) are the active
//! space: a singlet ground state and a triplet as the lowest excitation.
//!
//! The cutoff (3 Ha) is far below the pseudopotentials' hints and the cell is
//! tiny so the suite stays near ten seconds in debug: the numbers are those
//! of this crude model, and what is asserted is what holds at any cutoff —
//! the orbital selection, the double-counting identities, the order of the
//! interactions, the multiplicities and determinism.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare exact values and keep one scenario per function"
)]

use qemicore_common::{QError, ctx::Ctx, units::Length};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_embed::qdet::Screening;
use qemicore_embed::qdet_pw::{self, Defect, DefectKind, DefectQdet, Settings, Step};
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_pw::occupations::Occupations;
use qemicore_pw::scf;
use qemicore_tensor::dense::Matrix;
use qemicore_wannier::active_ed::ExactDiagonalisation;
use qemicore_wannier::solver::{Registry, Solver, Verdict};

/// Lattice constant of the cubic primitive cell, in Bohr.
const A: f64 = 5.5;

/// One H₂ molecule, 1.4 Bohr long along x, in the middle of a cubic cell.
fn hydrogen_crystal(ctx: &Ctx, periodic: [bool; 3]) -> Crystal {
    let lattice =
        Lattice::new([[A, 0.0, 0.0], [0.0, A, 0.0], [0.0, 0.0, A]].map(|v| v.map(Length::bohr)))
            .unwrap();
    let h = 0.7 / A;
    Crystal::new(
        ctx,
        lattice,
        periodic,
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
    .unwrap()
}

fn helium(charge: i32) -> Defect {
    Defect {
        kind: DefectKind::Substitution { z: 2 },
        site: 0,
        supercell: [2, 2, 1],
        charge,
    }
}

fn settings() -> Settings {
    let mut settings = Settings::new(3.0);
    settings.scf.allow_low_cutoff = true;
    settings.scf.extra_bands = 6;
    settings.scf.energy_tolerance = 1e-7;
    settings.scf.density_tolerance = 1e-5;
    settings.radius = 2.5;
    settings.threshold = 0.4;
    settings
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(work)
}

fn term<'a>(result: &'a DefectQdet, name: &str) -> &'a qemicore_embed::lattice::ErrorTerm {
    result
        .errors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no term {name}"))
}

fn max_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn a_helium_substitution_through_supercell_kohn_sham_and_embedding() {
    let ctx = Ctx::new();
    let primitive = hydrogen_crystal(&ctx, [true; 3]);
    let defect = helium(1);
    let settings = settings();
    let cell = qdet_pw::supercell(&ctx, &primitive, &defect).unwrap();
    assert_eq!(cell.crystal.sites().len(), 8);
    assert_eq!(cell.host, 1);
    assert_eq!(cell.crystal.sites()[0].z, 2);
    assert_eq!(cell.crystal.sites().iter().filter(|s| s.z == 2).count(), 1);
    assert!((cell.electrons - 8.0).abs() < 1e-12);
    let expected = [(0.5 - 0.7 / A) * A, 0.5 * A, 0.5 * A];
    for (x, y) in cell.centre.iter().zip(expected) {
        assert!((x - y).abs() < 1e-12);
    }

    let mut scf_settings = settings.scf;
    scf_settings.charge = 1.0;
    let ground = scf::run(&ctx, &cell.crystal, &Pbe, &scf_settings).unwrap();
    assert!(ground.converged);
    let result = in_pool(1, || {
        qdet_pw::from_ground(&ctx, &cell, &ground, &settings, Step::Exact).unwrap()
    });

    // The Kohn-Sham levels at Γ, made real, are the eigenvalues.
    let eigenvalues = &ground.kpoints[0].eigenvalues[0];
    assert_eq!(result.levels.len(), eigenvalues.len());
    for (level, eigenvalue) in result.levels.iter().zip(eigenvalues) {
        assert!((level - eigenvalue).abs() < 1e-10, "{level} {eigenvalue}");
    }
    assert!(term(&result, "orbitals.reality").value.unwrap() < 1e-10);

    // The σ orbital sits almost entirely in the sphere and is the most
    // compact; σ* is the lowest empty band; nothing else reaches 0.4.
    println!(
        "levels {:?}\nL_V {:?}\nparticipation {:?}",
        result.levels, result.localisation, result.participation
    );
    assert_eq!(result.occupied, 4);
    assert_eq!(result.active, vec![0, 4]);
    assert_eq!(result.electrons, 2);
    assert!(result.localisation[0] > 0.95);
    let compact = result.participation[0];
    assert!(result.participation[1..].iter().all(|&p| p > 2.0 * compact));
    let rejected = term(&result, "active_space.localisation").value.unwrap();
    assert!(rejected < 0.4 && rejected > 0.2, "{rejected}");

    // H^KS over the active orbitals is diagonal with the levels.
    assert_eq!(result.kohn_sham.get(0, 0), result.levels[0]);
    assert_eq!(result.kohn_sham.get(1, 1), result.levels[4]);
    assert_eq!(result.kohn_sham.get(0, 1), 0.0);

    // The double counting: the Fock matrix of either effective Hamiltonian
    // at the Kohn-Sham determinant is H^KS.
    let screened = result.screened.as_ref().unwrap();
    for solved in [&result.bare, screened] {
        let fock = qdet_pw::reference_fock(&solved.hamiltonian, 1);
        assert!(max_difference(&fock, &result.kohn_sham) < 1e-12);
        assert_eq!(solved.hamiltonian.core_energy, 0.0);
    }
    // Without interaction there is nothing to count twice, and the states
    // are sums of Kohn-Sham levels: 2ε_σ, then ε_σ + ε_σ* (triplet and
    // singlet together).
    let zero = vec![0.0; 16];
    let one_body = qdet_pw::effective_one_body(&result.kohn_sham, &zero, 1).unwrap();
    assert_eq!(max_difference(&one_body, &result.kohn_sham), 0.0);
    let free = ActiveHamiltonian {
        one_body,
        two_body: zero,
        core_energy: 0.0,
    };
    let problem = qemicore_wannier::solver::Problem {
        hamiltonian: free,
        particles: qemicore_wannier::solver::Particles::Sector(qemicore_corr::casci::Sector {
            alpha: 1,
            beta: 1,
        }),
        temperature: qemicore_wannier::solver::Temperature::Zero,
        request: qemicore_wannier::solver::Request {
            states: 2,
            ..qemicore_wannier::solver::Request::energy()
        },
    };
    let solution = ExactDiagonalisation::default()
        .solve(&ctx, &problem)
        .unwrap();
    let (s, p) = (result.levels[0], result.levels[4]);
    assert!((solution.states[0].energy - 2.0 * s).abs() < 1e-12);
    assert!((solution.states[1].energy - (s + p)).abs() < 1e-12);

    // The states: a singlet ground state, a triplet, then the open-shell
    // singlet, for the bare and the screened interaction alike.
    for solved in [&result.bare, screened] {
        let multiplicities: Vec<Option<u32>> =
            solved.states.iter().map(|s| s.multiplicity).collect();
        println!(
            "{:?}: {:?}",
            solved.screening,
            solved
                .states
                .iter()
                .map(|s| (s.excitation, s.multiplicity))
                .collect::<Vec<_>>()
        );
        assert_eq!(&multiplicities[..3], &[Some(1), Some(3), Some(1)]);
        assert!(solved.states[1].excitation > 0.1);
        assert_eq!(
            solved.solver.name,
            ExactDiagonalisation::default().identity().name
        );
    }
    // Screening lowers every diagonal element of the interaction, the
    // constrained interaction less than the full one.
    let diagonal = |h: &ActiveHamiltonian, p: usize| h.two_body[((p * 2 + p) * 2 + p) * 2 + p];
    let mut rpa_settings = settings;
    rpa_settings.screening = Screening::Rpa;
    let rpa = in_pool(1, || {
        qdet_pw::from_ground(&ctx, &cell, &ground, &rpa_settings, Step::Exact).unwrap()
    });
    let rpa = rpa.screened.unwrap();
    for p in 0..2 {
        let (v, w, full) = (
            diagonal(&result.bare.hamiltonian, p),
            diagonal(&screened.hamiltonian, p),
            diagonal(&rpa.hamiltonian, p),
        );
        assert!(full <= w && w < v, "{full} {w} {v}");
    }
    assert!(result.screening_transitions > 0);
    assert!(term(&result, "screening.effect").value.unwrap() > 0.0);
    for name in [
        "screening.model",
        "double_counting",
        "supercell.size",
        "basis.cutoff",
        "defect.charge",
        "scf.residual",
    ] {
        term(&result, name);
    }
    assert!(term(&result, "defect.charge").value.unwrap() > 0.0);

    // Bitwise the same on two threads.
    let again = in_pool(2, || {
        qdet_pw::from_ground(&ctx, &cell, &ground, &settings, Step::Exact).unwrap()
    });
    let energies = |r: &DefectQdet| -> Vec<u64> {
        r.bare
            .states
            .iter()
            .chain(&r.screened.as_ref().unwrap().states)
            .map(|s| s.energy.to_bits())
            .collect()
    };
    assert_eq!(energies(&result), energies(&again));
    assert_eq!(
        screened.hamiltonian.two_body,
        again.screened.as_ref().unwrap().hamiltonian.two_body
    );
    assert_eq!(result.localisation, again.localisation);

    // A registry under a quantum verdict with no quantum solver falls back
    // to the classical default, records it, and answers the same.
    let classical = ExactDiagonalisation::default();
    let registry = Registry::new(&classical).unwrap();
    let verdict = Verdict::quantum("asserted by the test");
    let routed = qdet_pw::from_ground(
        &ctx,
        &cell,
        &ground,
        &settings,
        Step::Routed {
            registry: &registry,
            verdict: &verdict,
        },
    )
    .unwrap();
    assert_eq!(routed.choices.len(), 2);
    assert!(routed.choices.iter().all(|c| c.fallback));
    assert_eq!(energies(&routed), energies(&result));

    // Settings refused after the ground state.
    let mut bad = settings;
    bad.threshold = 0.0;
    assert!(matches!(
        qdet_pw::from_ground(&ctx, &cell, &ground, &bad, Step::Exact),
        Err(QError::InvalidInput { .. })
    ));
    bad.threshold = 0.999;
    let Err(QError::InvalidInput { message, .. }) =
        qdet_pw::from_ground(&ctx, &cell, &ground, &bad, Step::Exact)
    else {
        panic!("an empty selection is refused");
    };
    assert!(message.contains("largest"), "{message}");
}

#[test]
fn what_the_pipeline_does_not_do_is_refused_by_name() {
    let ctx = Ctx::new();
    let primitive = hydrogen_crystal(&ctx, [true; 3]);
    let refused = |result: Result<qdet_pw::DefectCell, QError>| result.unwrap_err();

    // The supercell.
    let slab = hydrogen_crystal(&ctx, [true, true, false]);
    assert!(matches!(
        refused(qdet_pw::supercell(&ctx, &slab, &helium(1))),
        QError::Unsupported { .. }
    ));
    let mut defect = helium(1);
    defect.supercell = [2, 0, 1];
    assert!(matches!(
        refused(qdet_pw::supercell(&ctx, &primitive, &defect)),
        QError::InvalidInput { .. }
    ));
    defect = helium(1);
    defect.site = 2;
    assert!(matches!(
        refused(qdet_pw::supercell(&ctx, &primitive, &defect)),
        QError::InvalidInput { .. }
    ));
    defect = helium(1);
    defect.kind = DefectKind::Substitution { z: 1 };
    assert!(matches!(
        refused(qdet_pw::supercell(&ctx, &primitive, &defect)),
        QError::InvalidInput { .. }
    ));
    defect = helium(1);
    defect.supercell = [9, 9, 9];
    assert!(matches!(
        refused(qdet_pw::supercell(&ctx, &primitive, &defect)),
        QError::Unsupported { .. }
    ));
    // A vacancy is built: one atom fewer, the electron count follows.
    let vacancy = Defect {
        kind: DefectKind::Vacancy,
        site: 1,
        supercell: [2, 2, 1],
        charge: -1,
    };
    let cell = qdet_pw::supercell(&ctx, &primitive, &vacancy).unwrap();
    assert_eq!(cell.crystal.sites().len(), 7);
    assert!((cell.electrons - 8.0).abs() < 1e-12);

    // Before any plane-wave work: open shells, k meshes, smearing and a
    // charge that is not the defect's.
    let settings = settings();
    let run = |defect: &Defect, settings: &Settings| {
        qdet_pw::run(&ctx, &primitive, defect, &Pbe, settings, Step::Exact).unwrap_err()
    };
    let neutral_vacancy = Defect {
        charge: 0,
        ..vacancy
    };
    for open in [helium(0), neutral_vacancy] {
        let QError::Unsupported { what, .. } = run(&open, &settings) else {
            panic!("an odd electron count is refused");
        };
        assert!(what.contains("open-shell"), "{what}");
    }
    let mut sampled = settings;
    sampled.scf.kmesh.divisions = [2, 1, 1];
    assert!(matches!(
        run(&helium(1), &sampled),
        QError::Unsupported { .. }
    ));
    let mut smeared = settings;
    smeared.scf.occupations = Occupations::Gaussian { width: 0.01 };
    assert!(matches!(
        run(&helium(1), &smeared),
        QError::Unsupported { .. }
    ));
    let mut charged = settings;
    charged.scf.charge = -1.0;
    assert!(matches!(
        run(&helium(1), &charged),
        QError::InvalidInput { .. }
    ));
}
