//! DFT+U: the plain run recovered at `U = 0`, the occupation matrices against
//! an independent projection, integer occupations on an atom, the Hubbard
//! Hamiltonian against the potential the functional implies, and forces
//! against finite differences.
//!
//! The bundled pseudopotentials stop at argon, so every shell here is an s or
//! p shell and no transition-metal oxide is, or could be, compared.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, kpoints::Centering};
use qemicore_pw::{
    bands, forces,
    hamiltonian::{self, inner},
    hubbard::{self, Shell},
    scf::{self, Ground, Settings, Spin},
    stress,
};

fn tight(cutoff: f64, divisions: [u32; 3]) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff), divisions);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings.energy_tolerance = 1e-10;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.max_iterations = 80;
    settings.kmesh.centering = Centering::MonkhorstPack;
    settings
}

fn converge(ctx: &Ctx, crystal: &Crystal, settings: &Settings) -> Ground {
    let ground = scf::run(ctx, crystal, &Pbe, settings).unwrap();
    assert!(ground.converged, "{:?}", ground.history.last());
    ground
}

fn displaced_silicon(ctx: &Ctx, shift: [f64; 3]) -> Crystal {
    let first = [0.01, -0.02, 0.015];
    common::crystal(
        ctx,
        common::fcc(10.26),
        &[
            (14, std::array::from_fn(|a| first[a] + shift[a])),
            (14, [0.26, 0.235, 0.255]),
        ],
    )
}

const SILICON_3P: Shell = Shell {
    z: 14,
    n: 3,
    l: 1,
    u: 0.0,
};

/// A shell with `U = 0` is tabulated and changes nothing: energy, density,
/// eigenvalues and forces are those of the run without it, bit for bit. Its
/// occupation matrices are checked against a projection done here from the
/// public wavefunctions and orbital columns.
#[test]
fn zero_u_is_the_plain_run_and_the_occupations_are_the_projected_charge() {
    let ctx = Ctx::new();
    let silicon = displaced_silicon(&ctx, [0.0; 3]);
    let plain_settings = tight(2.2, [2, 2, 2]);
    let mut settings = plain_settings;
    settings.hubbard[0] = Some(SILICON_3P);
    let plain = converge(&ctx, &silicon, &plain_settings);
    let tabulated = converge(&ctx, &silicon, &settings);
    assert_eq!(
        plain.energies.total.to_bits(),
        tabulated.energies.total.to_bits()
    );
    assert_eq!(plain.history, tabulated.history);
    assert_eq!(plain.kpoints, tabulated.kpoints);
    assert!(
        plain.density[0]
            .iter()
            .zip(&tabulated.density[0])
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(
        forces::run(&ctx, &plain).unwrap(),
        forces::run(&ctx, &tabulated).unwrap()
    );
    assert!(plain.hubbard.is_empty() && tabulated.hubbard_potential().is_none());
    assert_eq!(tabulated.energies.hubbard, 0.0);

    // Independent projection: n_mm' = Σ_k w_k Σ_b f Re[⟨φ_m|ψ⟩⟨ψ|φ_m'⟩].
    assert_eq!(tabulated.hubbard.len(), 2);
    let mut expected = [[0.0; 9]; 2];
    let mut largest_norm: f64 = 0.0;
    for (k, point) in tabulated.kpoints.iter().enumerate() {
        let block = tabulated.block(k);
        assert_eq!(block.hubbard_shells(), &[0..3, 3..6]);
        for column in block.hubbard_columns() {
            assert_eq!((column.l, column.channel), (1, 1));
            // The norm of the orbital's Bloch sum on the sphere bounds the
            // eigenvalues of the occupation matrix.
            largest_norm = largest_norm.max(inner(&column.values, &column.values).re);
        }
        for (band, &filling) in point.occupations[0].iter().enumerate() {
            let coefficients = tabulated.coefficients(k, 0, band);
            let overlaps: Vec<_> = block
                .hubbard_columns()
                .iter()
                .map(|column| inner(&column.values, coefficients))
                .collect();
            for (shell, matrix) in expected.iter_mut().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        matrix[a * 3 + b] += point.weight
                            * filling
                            * (overlaps[3 * shell + a] * overlaps[3 * shell + b].conj()).re;
                    }
                }
            }
        }
    }
    println!(
        "Si 3p at 2.2 Ha: orbital norm on the sphere {largest_norm:.4}, traces per spin {:?}",
        tabulated
            .hubbard
            .iter()
            .map(|o| o.traces[0])
            .collect::<Vec<_>>()
    );
    // Above one: the silicon 3p orbital overlaps its own periodic images.
    assert!(largest_norm > 1.0 && largest_norm < 1.6);
    let recomputed = hubbard::run(&ctx, &tabulated).unwrap();
    for (shell, occupation) in tabulated.hubbard.iter().enumerate() {
        assert_eq!((occupation.shell.site, occupation.shell.l), (shell, 1));
        assert_eq!(occupation.shell.atomic_occupation, 2.0);
        let matrix = &occupation.matrices[0];
        let mut trace = 0.0;
        for a in 0..3 {
            trace += expected[shell][a * 3 + a];
            for b in 0..3 {
                assert!((matrix[a * 3 + b] - expected[shell][a * 3 + b]).abs() < 1e-12);
                assert!((matrix[a * 3 + b] - matrix[b * 3 + a]).abs() < 1e-12);
                assert!(
                    (matrix[a * 3 + b] - recomputed[shell].matrices[0][a * 3 + b]).abs() < 1e-12
                );
            }
        }
        // The trace is the charge projected on the shell: positive, and
        // bounded by the three orbitals' norms.
        assert!((occupation.traces[0] - trace).abs() < 1e-12);
        assert!(trace > 1.0 && trace < 3.0 * largest_norm);
        assert_eq!(occupation.energy, 0.0);
    }
}

fn derivative(f: &(dyn Fn(f64) -> f64 + Sync), h: f64) -> f64 {
    let mut values = [0.0; 4];
    std::thread::scope(|scope| {
        for (value, factor) in values.iter_mut().zip([1.0, -1.0, 2.0, -2.0]) {
            scope.spawn(move || *value = f(factor * h));
        }
    });
    (8.0 * (values[0] - values[1]) - (values[2] - values[3])) / (12.0 * h)
}

/// `U` on the 3p shell of displaced silicon: the energy is the stated
/// functional of the occupation matrices, the two energy expressions agree,
/// the bands at a mesh point are the self-consistent ones, and the force is
/// the derivative of the energy.
#[test]
fn forces_with_a_hubbard_u_match_finite_differences_of_the_energy() {
    let ctx = Ctx::new();
    let mut settings = tight(2.2, [2, 2, 2]);
    settings.hubbard[0] = Some(Shell {
        u: 0.15,
        ..SILICON_3P
    });
    let ground = converge(&ctx, &displaced_silicon(&ctx, [0.0; 3]), &settings);
    let e = ground.energies;
    // E_U = (U/2) Σ_{atoms, spins} tr[n(1 − n)], two spins per matrix here.
    let mut expected = 0.0;
    for occupation in &ground.hubbard {
        let n = &occupation.matrices[0];
        let mut trace = 0.0;
        for a in 0..3 {
            trace += n[a * 3 + a];
            for b in 0..3 {
                trace -= n[a * 3 + b] * n[b * 3 + a];
            }
        }
        expected += 2.0 * 0.5 * 0.15 * trace;
    }
    assert!(e.hubbard > 0.05 && (e.hubbard - expected).abs() < 1e-12);
    let sum = e.kinetic + e.local + e.nonlocal + e.hartree + e.xc + e.ewald + e.hubbard;
    assert!((sum - e.total).abs() < 1e-12);
    assert!((e.total - e.harris_foulkes).abs() < 1e-8);
    let potential = ground.hubbard_potential().unwrap();
    assert_eq!((potential.len(), potential[0].len()), (1, 2));

    let computed = forces::run(&ctx, &ground).unwrap();
    let direction = [0.6, -0.3, 0.5];
    let lattice = common::fcc(10.26).vectors_bohr();
    let cartesian: [f64; 3] =
        std::array::from_fn(|x| (0..3).map(|i| direction[i] * lattice[i][x]).sum::<f64>());
    let energy = |step: f64| {
        let crystal = displaced_silicon(&ctx, direction.map(|d| d * step));
        converge(&ctx, &crystal, &settings).energies.total
    };
    let numeric = -derivative(&energy, 2e-3);
    let analytic: f64 = (0..3).map(|x| computed.total[0][x] * cartesian[x]).sum();
    let hubbard_part: f64 = (0..3).map(|x| computed.hubbard[0][x] * cartesian[x]).sum();
    println!(
        "Si with U(3p) = 0.15 Ha: force along the probe {analytic:.9}, finite difference {numeric:.9}; Hubbard part {hubbard_part:.6}"
    );
    assert!(
        hubbard_part.abs() > 1e-3,
        "the Hubbard term must matter here"
    );
    assert!((analytic - numeric).abs() < 2e-6, "{analytic} vs {numeric}");

    // Bands at fixed density include the Hubbard term of the converged
    // occupations: at a mesh point they are the self-consistent eigenvalues.
    let again = bands::run(&ctx, &ground, &[ground.kpoints[1].fractional], 4).unwrap();
    for (a, b) in again.eigenvalues[0][0]
        .iter()
        .zip(&ground.kpoints[1].eigenvalues[0])
    {
        assert!((a - b).abs() < 1e-6, "{a} vs {b}");
    }
    // A restart from the result is done in a confirming cycle with its
    // occupations carried over; the run is bitwise the same on one thread
    // (checked on a two-point mesh, which is all the accumulation needs); and
    // a cancelled context stops the occupation analysis.
    let mut small = settings;
    small.kmesh.divisions = [2, 2, 1];
    let silicon = displaced_silicon(&ctx, [0.0; 3]);
    let many = converge(&ctx, &silicon, &small);
    let single = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| converge(&ctx, &silicon, &small));
    assert_eq!(many.kpoints.len(), 2);
    assert_eq!(
        single.energies.total.to_bits(),
        many.energies.total.to_bits()
    );
    assert_eq!(single.hubbard, many.hubbard);
    assert_eq!(
        forces::run(&ctx, &single).unwrap(),
        forces::run(&ctx, &many).unwrap()
    );
    let again = scf::run_from(
        &ctx,
        &displaced_silicon(&ctx, [0.0; 3]),
        &Pbe,
        &settings,
        &ground,
    )
    .unwrap();
    assert!(again.converged && again.history.len() <= 3);
    assert!((again.energies.total - e.total).abs() < 1e-8);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        hubbard::run(&cancelled, &ground),
        Err(QError::Cancelled { .. })
    ));
    // No stress with a nonzero U.
    assert!(matches!(
        stress::run(&ctx, &Pbe, &ground),
        Err(QError::Unsupported { .. })
    ));
}

/// A spin-polarised nitrogen atom, 2s²2p³: the majority 2p shell is full and
/// the minority one empty. The minority occupation matrix is exactly zero, so
/// that channel's `E_U` vanishes and its potential is `+U/2` on the shell. The
/// majority occupations are equal and just below one — the norm the truncated
/// orbital has at this cutoff. Every eigenvalue obeys
/// `ε = ⟨ψ|H₀[ρ]|ψ⟩ + Σ V_mm' ⟨ψ|φ_m⟩⟨φ_m'|ψ⟩` with `V = U(½ − n)`, where the
/// first term is evaluated here by applying the Hamiltonian without the
/// Hubbard term: the 2p levels move by `∓U/2` times their weight on the shell.
#[test]
fn a_polarised_nitrogen_atom_has_integer_occupations_and_levels_shifted_by_half_u() {
    let ctx = Ctx::new();
    let atom = common::crystal(&ctx, common::cubic(6.5), &[(7, [0.5; 3])]);
    let u = 0.2;
    let run = |u: f64| {
        let mut settings = Settings::new(Energy::hartree(4.5), [1, 1, 1]);
        settings.allow_low_cutoff = true;
        settings.extra_bands = 0;
        settings.spin = Spin::Collinear {
            initial_moment: 3.0,
            fixed_moment: Some(3.0),
        };
        settings.hubbard[0] = Some(Shell {
            z: 7,
            n: 2,
            l: 1,
            u,
        });
        converge(&ctx, &atom, &settings)
    };
    let (mut plain, mut corrected) = (None, None);
    std::thread::scope(|scope| {
        scope.spawn(|| plain = Some(run(0.0)));
        scope.spawn(|| corrected = Some(run(u)));
    });
    let (plain, corrected) = (plain.unwrap(), corrected.unwrap());
    let shell = &corrected.hubbard[0];
    let filling = shell.matrices[0][0];
    println!(
        "N atom at 4.5 Ha in a 6.5 Bohr box: majority 2p occupation {filling:.4}, minority {:e}; E_U = {:.6} Ha",
        shell.matrices[1][0], corrected.energies.hubbard
    );
    // Minority: empty, to rounding. Majority: isotropic and nearly full.
    assert!(shell.matrices[1].iter().all(|x| x.abs() < 1e-12));
    assert!(shell.traces[1].abs() < 1e-12);
    assert!(filling > 0.75 && filling < 1.0);
    for a in 0..3 {
        for b in 0..3 {
            let expected = if a == b { filling } else { 0.0 };
            assert!((shell.matrices[0][a * 3 + b] - expected).abs() < 1e-6);
        }
    }
    // E_U is what the nearly full majority shell leaves: (U/2)·3·n(1 − n).
    let expected = 0.5 * u * 3.0 * filling * (1.0 - filling);
    assert!((corrected.energies.hubbard - expected).abs() < 1e-7);
    assert!((shell.energy - corrected.energies.hubbard).abs() < 1e-14);
    let potential = corrected.hubbard_potential().unwrap();
    for a in 0..3 {
        assert!((potential[1][0][a * 3 + a] - 0.5 * u).abs() < 1e-12);
        assert!((potential[0][0][a * 3 + a] - u * (0.5 - filling)).abs() < 1e-6);
    }
    // The eigenvalue identity, for every band of both spins.
    let block = corrected.block(0);
    let grid = corrected.system().grid();
    let mut shifts = Vec::new();
    for spin in 0..2 {
        let vectors: Vec<Vec<_>> = (0..4)
            .map(|band| corrected.coefficients(0, spin, band).to_vec())
            .collect();
        let images = hamiltonian::run(
            &ctx,
            grid,
            block,
            &corrected.effective_potential()[spin],
            &vectors,
        )
        .unwrap();
        for band in 0..4 {
            let bare = inner(&vectors[band], &images[band]).re;
            let overlaps = block.project_hubbard(&vectors[band]);
            let mut hubbard_term = 0.0;
            let mut weight = 0.0;
            for a in 0..3 {
                weight += overlaps[a].norm_sqr();
                for b in 0..3 {
                    hubbard_term +=
                        potential[spin][0][a * 3 + b] * (overlaps[a].conj() * overlaps[b]).re;
                }
            }
            let level = corrected.kpoints[0].eigenvalues[spin][band];
            assert!(
                (level - bare - hubbard_term).abs() < 1e-7,
                "spin {spin} band {band}: {level} vs {bare} + {hubbard_term}"
            );
            shifts.push((
                weight,
                hubbard_term,
                level - plain.kpoints[0].eigenvalues[spin][band],
            ));
        }
    }
    // Majority 2p (bands 1–3 of spin 0): weight n on the shell, lowered by
    // U(n − ½)n, about U/2. Compared with the run without U the level moves by
    // that much up to the relaxation of the orbitals.
    for &(weight, term, moved) in &shifts[1..4] {
        assert!((weight - filling).abs() < 1e-6);
        assert!((term - u * (0.5 - filling) * filling).abs() < 1e-6);
        assert!(term < -0.25 * u && (moved - term).abs() < 0.1 * term.abs());
    }
    // The 2s levels have no weight on the p shell and no Hubbard term.
    for &(weight, term, _) in [&shifts[0], &shifts[4]] {
        assert!(weight < 1e-10 && term.abs() < 1e-10);
    }
    // Minority 2p-like empty levels are raised by exactly (U/2) × weight.
    let raised: Vec<_> = shifts[5..].iter().filter(|s| s.0 > 0.5).collect();
    assert!(!raised.is_empty());
    for &&(weight, term, _) in &raised {
        assert!((term - 0.5 * u * weight).abs() < 1e-10);
    }
}

#[test]
fn hubbard_shells_that_cannot_be_evaluated_are_refused() {
    let ctx = Ctx::new();
    let silicon = common::diamond(&ctx, 14, 10.26);
    let base = tight(2.2, [1, 1, 1]);
    let with = |shell: Shell| {
        let mut settings = base;
        settings.hubbard[0] = Some(shell);
        scf::run(&ctx, &silicon, &Pbe, &settings)
    };
    // A d shell: no bundled element could validate one.
    assert!(matches!(
        with(Shell { z: 14, n: 3, l: 2, u: 0.1 }),
        Err(QError::Unsupported { what, .. }) if what.contains("l = 2")
    ));
    // An element that is not there, an orbital the file does not carry, a
    // nonfinite U, the same shell twice.
    for shell in [
        Shell {
            z: 8,
            n: 2,
            l: 1,
            u: 0.1,
        },
        Shell {
            z: 14,
            n: 2,
            l: 1,
            u: 0.1,
        },
        Shell {
            z: 14,
            n: 3,
            l: 1,
            u: f64::NAN,
        },
    ] {
        assert!(
            matches!(with(shell), Err(QError::InvalidInput { field, .. }) if field == "pw.hubbard")
        );
    }
    let mut twice = base;
    twice.hubbard[0] = Some(Shell {
        u: 0.1,
        ..SILICON_3P
    });
    twice.hubbard[1] = Some(Shell {
        u: 0.2,
        ..SILICON_3P
    });
    assert!(matches!(
        scf::run(&ctx, &silicon, &Pbe, &twice),
        Err(QError::InvalidInput { field, .. }) if field == "pw.hubbard"
    ));
    // Occupations of a state that has no shell.
    let mut quick = base;
    quick.energy_tolerance = 1e-6;
    quick.density_tolerance = 1e-4;
    let ground = converge(&ctx, &silicon, &quick);
    assert!(hubbard::run(&ctx, &ground).is_err());
}
