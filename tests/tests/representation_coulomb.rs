//! A native plane-wave basis through SCF, properties and the Hamiltonian layer
//! with a real two-electron interaction: the uniform-background Coulomb model.
//!
//! References are closed forms of that model and a hand-built configuration
//! matrix. This is a representation conformance test, not a periodic
//! electronic engine: there are no ions, pseudopotentials or k points.
use qemicore_common::{
    QError,
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_corr::active::{ActiveSpace, complex as active};
use qemicore_ops::{fock, jordan_wigner::complex as jw};
use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
use qemicore_props::{expectation, field};
use qemicore_scf::finite_basis::complex as scf;
use qemicore_tensor::{
    basis::Basis, complex::Complex as C, dense::Matrix, hermitian, mean_field::TwoElectron,
    operator::OneBody,
};
use std::f64::consts::{PI, TAU};

fn orthorhombic(a: f64, b: f64, c: f64) -> Lattice {
    Lattice::new([[a, 0., 0.], [0., b, 0.], [0., 0., c]].map(|v| v.map(Length::bohr))).unwrap()
}

/// Occupied-first unitary frame: the listed plane waves lead, every column is
/// mixed with a deterministic complex perturbation, then re-orthonormalized.
fn rotated(n: usize, first: &[usize], strength: f64) -> Matrix<C> {
    let mut order = first.to_vec();
    order.extend((0..n).filter(|mu| !first.contains(mu)));
    let mut columns: Vec<Vec<C>> = Vec::with_capacity(n);
    for (j, &mu) in order.iter().enumerate() {
        let mut v: Vec<_> = (0..n)
            .map(|i| {
                let x = (i * 7 + j * 13 + 1) as f64;
                C::new((0.37 * x).sin(), (0.61 * x).cos()).scale(strength)
            })
            .collect();
        v[mu] += C::ONE;
        for u in &columns {
            let overlap = u
                .iter()
                .zip(&v)
                .fold(C::ZERO, |sum, (&a, &b)| sum + a.conj() * b);
            for (x, &y) in v.iter_mut().zip(u) {
                *x = *x - y * overlap;
            }
        }
        let norm = v.iter().fold(0., |sum, z| sum + z.norm_sqr()).sqrt();
        columns.push(v.into_iter().map(|z| z.scale(1. / norm)).collect());
    }
    Matrix::from_col_major(n, n, columns.concat()).unwrap()
}

/// Exactly Hermitian spin-summed density of the leading `occupied` columns.
fn closed_shell(frame: &Matrix<C>, occupied: usize) -> Matrix<C> {
    let n = frame.rows();
    let mut density = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..=mu {
            let z = (0..occupied).fold(C::ZERO, |sum, o| {
                sum + (frame.get(mu, o) * frame.get(nu, o).conj()).scale(2.)
            });
            let z = if mu == nu { C::real(z.re) } else { z };
            density.set(mu, nu, z);
            density.set(nu, mu, z.conj());
        }
    }
    density
}

fn sum(a: &Matrix<C>, b: &Matrix<C>, factor: f64) -> Matrix<C> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&a, &b)| a + b.scale(factor))
            .collect(),
    )
    .unwrap()
}

/// Kinetic-plus-supplied one-body Hamiltonian with the Coulomb model interaction.
fn hamiltonian<'a>(
    overlap: &'a Matrix<C>,
    core: &'a Matrix<C>,
    interaction: &'a dyn TwoElectron<Value = C>,
) -> scf::Hamiltonian<'a> {
    scf::Hamiltonian {
        overlap,
        core,
        interaction,
        constant: Energy::hartree(0.),
    }
}

/// `Tr(P A)` through the representation-independent property layer.
fn trace(ctx: &Ctx, p: &Matrix<C>, a: &Matrix<C>) -> f64 {
    let value = expectation::density_matrix(ctx, p, a).unwrap();
    assert!(value.im.abs() < 1e-11, "{value:?}");
    value.re
}

fn controls(coulomb: &qemicore_pbc::plane_wave::Coulomb<'_>) -> scf::Settings {
    scf::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        provider_workspace_bytes: coulomb.workspace_bytes(),
        ..Default::default()
    }
}

/// Fourteen electrons in the 19 plane waves `|n|² <= 2` of a 4 Bohr cube.
/// Closed forms: `E = 24 pi²/L² - 25.5/(pi L)`, `eps_0 = -6/(pi L)`,
/// `eps_1 = 2 pi²/L² - 3.25/(pi L)`, `eps_2 = 4 pi²/L² - (107/30)/(pi L)`.
#[test]
fn rotated_plane_wave_guess_converges_to_the_closed_form_electron_gas_state() {
    let ctx = Ctx::new();
    let l = 4.;
    let waves = PlaneWaves::from_cutoff(&ctx, orthorhombic(l, l, l), Energy::hartree(2.5)).unwrap();
    let n = waves.dimension();
    assert_eq!(n, 19);
    let shell = |mu: usize| waves.modes()[mu].iter().map(|i| i * i).sum::<i64>();
    let occupied: Vec<_> = (0..n).filter(|&mu| shell(mu) <= 1).collect();
    assert_eq!(occupied.len(), 7);
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let core = waves.kinetic_operator().matrix(&ctx).unwrap();
    let coulomb = waves.coulomb(&ctx).unwrap();
    let h = hamiltonian(&metric, &core, &coulomb);
    let energy = 24. * PI * PI / (l * l) - 25.5 / (PI * l);
    let levels = [
        -6. / (PI * l),
        2. * PI * PI / (l * l) - 3.25 / (PI * l),
        4. * PI * PI / (l * l) - (107. / 30.) / (PI * l),
    ];

    let guess = rotated(n, &occupied, 0.05);
    // The guess is a genuinely different, complex, non-uniform determinant.
    let leaked = (0..7).fold(0., |sum, o| {
        sum + (0..n)
            .filter(|mu| !occupied.contains(mu))
            .fold(0., |sum, mu| sum + guess.get(mu, o).norm_sqr())
    });
    assert!(leaked > 0.05, "{leaked}");
    assert!(guess.as_slice().iter().any(|z| z.im.abs() > 0.02));
    let state = scf::run_rhf(&ctx, h, 7, controls(&coulomb), Some(&guess), None).unwrap();
    assert!(state.iterations > 2, "{}", state.iterations);
    assert!(state.residual <= 1e-11);
    assert!(
        (state.energy_total - energy).abs() < 1e-10,
        "{}",
        state.energy_total
    );
    // The kinetic-only guess is already this momentum-conserving solution.
    let direct = scf::run_rhf(&ctx, h, 7, controls(&coulomb), None, None).unwrap();
    assert!((direct.energy_total - energy).abs() < 1e-12);

    for channel in &state.channels {
        let e = &channel.orbital_energies;
        assert_eq!((e.len(), channel.occupied), (n, 7));
        assert!((e[0] - levels[0]).abs() < 1e-9);
        assert!(e[1..7].iter().all(|x| (x - levels[1]).abs() < 1e-9));
        assert!(e[7..].iter().all(|x| (x - levels[2]).abs() < 1e-9));
        for mu in 0..n {
            for nu in 0..n {
                // Momentum conservation: the converged Fock matrix is diagonal.
                let expected = if mu == nu {
                    levels[usize::try_from(shell(mu).min(2)).unwrap()]
                } else {
                    0.
                };
                assert!((channel.fock.get(mu, nu) - C::real(expected)).abs() < 1e-9);
                let filled = f64::from(mu == nu && shell(mu) <= 1);
                assert!((channel.density.get(mu, nu) - C::real(filled)).abs() < 1e-9);
            }
        }
    }

    // Property layer on that state: kinetic expectation and the density field.
    let total = sum(&state.channels[0].density, &state.channels[1].density, 1.);
    let kinetic = expectation::density(&ctx, &waves.kinetic_operator(), &total).unwrap();
    assert!((kinetic.re - 24. * PI * PI / (l * l)).abs() < 1e-9);
    assert!(kinetic.im.abs() < 1e-12);
    assert!((trace(&ctx, &total, &core) - kinetic.re).abs() < 1e-12);
    assert!((state.energy_total - kinetic.re + 25.5 / (PI * l)).abs() < 1e-9);
    let electrons = expectation::density(&ctx, &waves.overlap_operator(), &total).unwrap();
    assert!((electrons.re - 14.).abs() < 1e-10);
    let points: Vec<_> = [
        [0., 0., 0.],
        [0.7, -1.3, 2.9],
        [3.1, 0.2, -0.4],
        [9.5, 4.4, 1.1],
    ]
    .map(|p| p.map(Length::bohr))
    .into();
    let mut sampled = vec![0.; points.len()];
    field::density_into(&ctx, &waves, &total, &points, &mut sampled).unwrap();
    // A closed momentum shell is the uniform density N/V.
    assert!(
        sampled
            .iter()
            .all(|rho| (rho - 14. / (l * l * l)).abs() < 1e-9)
    );
    // The rotated starting determinant was not uniform, so that is a result.
    let start = closed_shell(&guess, 7);
    field::density_into(&ctx, &waves, &start, &points, &mut sampled).unwrap();
    assert!(
        sampled
            .iter()
            .any(|rho| (rho - 14. / (l * l * l)).abs() > 1e-3)
    );
    assert!(
        coulomb
            .build_j(&ctx, &start)
            .unwrap()
            .as_slice()
            .iter()
            .any(|z| z.abs() > 1e-3)
    );
}

/// With a non-uniform one-body potential the Hartree term no longer vanishes.
/// One electron must be free of self-interaction, and a closed shell must obey
/// the Hellmann-Feynman derivative of the variational energy.
#[test]
fn nonuniform_states_are_self_interaction_free_and_variational() {
    let ctx = Ctx::new();
    let l = 4.;
    let waves = PlaneWaves::from_cutoff(&ctx, orthorhombic(l, l, l), Energy::hartree(2.5)).unwrap();
    let n = waves.dimension();
    let at = |mode: [i64; 3]| waves.modes().iter().position(|m| *m == mode).unwrap();
    let (zero, x, y, xy) = (at([0, 0, 0]), at([1, 0, 0]), at([0, 1, 0]), at([1, 1, 0]));
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let mut core = waves.kinetic_operator().matrix(&ctx).unwrap();
    for (i, j, z) in [
        (zero, x, C::new(0.2, 0.1)),
        (zero, y, C::new(-0.1, 0.15)),
        (x, xy, C::new(0.05, -0.2)),
    ] {
        core.set(i, j, z);
        core.set(j, i, z.conj());
    }
    let coulomb = waves.coulomb(&ctx).unwrap();

    // One electron: J and K cancel on the occupied orbital, so Hartree-Fock is
    // the exact lowest eigenvalue of the one-body Hamiltonian.
    let guess = rotated(n, &[zero], 0.05);
    let one = scf::run_uhf(
        &ctx,
        hamiltonian(&metric, &core, &coulomb),
        [1, 0],
        controls(&coulomb),
        Some([&guess, &guess]),
        None,
    )
    .unwrap();
    let (values, vectors) = hermitian::eigh(&ctx, &core).unwrap();
    assert!(one.iterations > 2);
    assert!((one.energy_total - values[0]).abs() < 1e-10);
    assert!((one.channels[0].orbital_energies[0] - values[0]).abs() < 1e-9);
    let density = &one.channels[0].density;
    let (j, k) = coulomb.build_jk(&ctx, density).unwrap();
    // The Hartree potential of this localized electron is substantial ...
    assert!(j.as_slice().iter().any(|z| z.abs() > 5e-3));
    for mu in 0..n {
        // ... and exchange removes it exactly from the occupied orbital.
        let residual = (0..n).fold(C::ZERO, |sum, nu| {
            sum + (j.get(mu, nu) - k.get(mu, nu)) * vectors.get(nu, 0)
        });
        assert!(residual.abs() < 1e-9, "{mu}: {residual:?}");
    }
    assert!((trace(&ctx, density, &sum(&j, &k, -1.))).abs() < 1e-10);

    // Seven closed shells: the energy is assembled independently from provider
    // output, and its field derivative is the density expectation of the probe.
    let solve = |core: &Matrix<C>| {
        scf::run_rhf(
            &ctx,
            hamiltonian(&metric, core, &coulomb),
            7,
            controls(&coulomb),
            None,
            None,
        )
        .unwrap()
    };
    let state = solve(&core);
    let spin = &state.channels[0].density;
    let total = sum(spin, &state.channels[1].density, 1.);
    let (j, k) = coulomb.build_jk(&ctx, &total).unwrap();
    assert!(j.as_slice().iter().any(|z| z.abs() > 5e-3));
    let assembled = trace(&ctx, &total, &core) + 0.5 * trace(&ctx, &total, &sum(&j, &k, -0.5));
    assert!((state.energy_total - assembled).abs() < 1e-11);
    let g = coulomb.build_g(&ctx, &total).unwrap();
    for (&f, (&h, &g)) in state.channels[0]
        .fock
        .as_slice()
        .iter()
        .zip(core.as_slice().iter().zip(g.as_slice()))
    {
        assert!((f - h - g).abs() < 1e-12);
    }
    let mut probe = Matrix::zeros(n, n);
    for (i, j, z) in [(x, xy, C::new(0.3, -0.4)), (y, xy, C::new(-0.2, 0.5))] {
        probe.set(i, j, z);
        probe.set(j, i, z.conj());
    }
    let expected = trace(&ctx, &total, &probe);
    assert!(expected.abs() > 1e-2);
    for step in [1e-4, 5e-5] {
        let energy = |t| solve(&sum(&core, &probe, t)).energy_total;
        let derivative = (energy(step) - energy(-step)) / (2. * step);
        assert!(
            (derivative - expected).abs() < 2e-8,
            "{derivative} vs {expected}"
        );
    }
}

/// Lowest eigenvalue of a real symmetric 3x3 matrix by the trigonometric
/// solution of its characteristic cubic.
fn lowest(a: [[f64; 3]; 3]) -> f64 {
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.;
    let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    let p = (((0..3).fold(0., |sum, i| sum + (a[i][i] - q).powi(2)) + 2. * off) / 6.).sqrt();
    let b: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| (a[i][j] - q * f64::from(i == j)) / p));
    let determinant = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let angle = (determinant / 2.).clamp(-1., 1.).acos() / 3.;
    q + 2. * p * (angle + TAU / 3.).cos()
}

/// Two electrons in the five plane waves of a 6 x 2.5 x 2.5 Bohr cell, through
/// the active projection, the Jordan-Wigner map and sector diagonalisation.
/// The frame is the plane-wave (momentum) frame, where the integrals are real;
/// a rotated degenerate +/-k frame would be complex and the real-only sector
/// solver would refuse it.
#[test]
fn two_electron_ground_state_matches_the_zero_momentum_singlet_configuration_matrix() {
    let ctx = Ctx::new();
    let (a, b) = (6., 2.5);
    let waves = PlaneWaves::from_cutoff(&ctx, orthorhombic(a, b, b), Energy::hartree(2.5)).unwrap();
    let n = waves.dimension();
    assert_eq!(n, 5);
    let m: Vec<_> = waves.modes().iter().map(|mode| mode[0]).collect();
    assert_eq!(m[0], 0);
    let mut sorted = m.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, [-2, -1, 0, 1, 2]);
    assert!(
        waves
            .modes()
            .iter()
            .all(|mode| mode[1] == 0 && mode[2] == 0)
    );

    let k1 = TAU / a;
    let volume = a * b * b;
    let v = |transfer: i64| 4. * PI / (volume * (transfer as f64 * k1).powi(2));
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let core = waves.kinetic_operator().matrix(&ctx).unwrap();
    let coulomb = waves.coulomb(&ctx).unwrap();
    let h = hamiltonian(&metric, &core, &coulomb);
    let space = ActiveSpace {
        core: vec![],
        active: (0..n).collect(),
        electrons: 2,
    };
    let projected = active::run(
        &ctx,
        h,
        &Matrix::identity(n),
        &space,
        active::Settings {
            provider_workspace_bytes: coulomb.workspace_bytes(),
        },
    )
    .unwrap();
    for p in 0..n {
        for q in 0..n {
            let kinetic = if p == q {
                (m[p] as f64 * k1).powi(2) / 2.
            } else {
                0.
            };
            assert!((projected.one_body().get(p, q) - C::real(kinetic)).abs() < 1e-14);
            for r in 0..n {
                for s in 0..n {
                    let transfer = m[p] - m[q];
                    let expected = if transfer != 0 && transfer == m[s] - m[r] {
                        v(transfer)
                    } else {
                        0.
                    };
                    let value = projected.two_body()[((p * n + q) * n + r) * n + s];
                    assert!((value - C::real(expected)).abs() < 1e-14, "{p}{q}{r}{s}");
                }
            }
        }
    }
    assert_eq!(projected.electrons(), 2);
    assert!(projected.constant().as_hartree().abs() < f64::MIN_POSITIVE);

    let mapped = jw::hamiltonian(
        &ctx,
        projected.one_body(),
        projected.two_body(),
        projected.constant(),
    )
    .unwrap();
    assert_eq!(mapped.view().qubits(), 10);
    let (energy, vector) = fock::ground_state_in_sector(&ctx, mapped.view(), 2, 0).unwrap();

    // Zero-momentum singlets |0 0>, |k1 -k1>, |k2 -k2>: kinetic k² per pair,
    // direct and exchange transfers on the diagonal, sqrt(2) from the closed shell.
    let root = 2_f64.sqrt();
    let reference = lowest([
        [0., root * v(1), root * v(2)],
        [root * v(1), k1 * k1 + v(2), v(1) + v(3)],
        [root * v(2), v(1) + v(3), 4. * k1 * k1 + v(4)],
    ]);
    assert!(
        (energy - reference).abs() < 1e-12,
        "{energy} vs {reference}"
    );
    // Correlation is real here: the state is below the mean-field energy zero.
    assert!(reference < -0.05);

    // The mean-field state of the same Hamiltonian: both electrons in the
    // constant mode, with no Hartree or exchange energy at all.
    let state = scf::run_rhf(&ctx, h, 1, controls(&coulomb), None, None).unwrap();
    assert!(state.energy_total.abs() < 1e-13);
    let determinant = fock::hartree_fock_state(10, 2).unwrap();
    let mean_field = fock::expectation(mapped.view(), &determinant).unwrap();
    assert!((mean_field - state.energy_total).abs() < 1e-13);
    assert!(vector[0b11].abs() > 0.9 && vector[0b11].abs() < 1. - 1e-4);
}

/// A doubly occupied constant mode folded as a frozen core, which is the one
/// path that reaches the provider's restricted build through the projection.
/// A uniform core has no Hartree potential and no energy in this model; its
/// exchange lowers every other mode `m` by `v(m)`, and momentum conservation
/// keeps the folded operator diagonal.
#[test]
fn frozen_uniform_core_folds_only_its_exchange_into_the_active_operator() {
    let ctx = Ctx::new();
    let (a, b) = (6., 2.5);
    let waves = PlaneWaves::from_cutoff(&ctx, orthorhombic(a, b, b), Energy::hartree(2.5)).unwrap();
    let n = waves.dimension();
    let m: Vec<_> = waves.modes().iter().map(|mode| mode[0]).collect();
    assert_eq!((n, m[0]), (5, 0));
    let k1 = TAU / a;
    let v = |transfer: i64| 4. * PI / (a * b * b * (transfer as f64 * k1).powi(2));
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let core = waves.kinetic_operator().matrix(&ctx).unwrap();
    let coulomb = waves.coulomb(&ctx).unwrap();
    let space = ActiveSpace {
        core: vec![0],
        active: (1..n).collect(),
        electrons: 2,
    };
    let projected = active::run(
        &ctx,
        hamiltonian(&metric, &core, &coulomb),
        &Matrix::identity(n),
        &space,
        active::Settings {
            provider_workspace_bytes: coulomb.workspace_bytes(),
        },
    )
    .unwrap();
    assert!(projected.core_energy().abs() < f64::MIN_POSITIVE);
    assert!(projected.constant().as_hartree().abs() < f64::MIN_POSITIVE);
    for (p, &mode) in m.iter().enumerate().skip(1) {
        for q in 1..n {
            let expected = if p == q {
                (mode as f64 * k1).powi(2) / 2. - v(mode)
            } else {
                0.
            };
            let value = projected.one_body().get(p - 1, q - 1);
            assert!((value - C::real(expected)).abs() < 1e-14, "{p}{q}");
        }
    }
    // The exchange shift is not a rounding-level effect.
    assert!(v(1) > 0.3 && v(2) > 0.07);
}

/// A refusal only the provider can make reaches the caller unchanged through
/// both shared drivers. The provider belongs to a 19-function cube while the
/// metric and core are those of the 5-function cell, so the drivers accept the
/// Hamiltonian and the provider refuses the first density it is handed. The
/// same calls with the matching provider succeed.
#[test]
fn a_provider_refusal_surfaces_unchanged_through_the_shared_drivers() {
    let ctx = Ctx::new();
    let waves =
        PlaneWaves::from_cutoff(&ctx, orthorhombic(6., 2.5, 2.5), Energy::hartree(2.5)).unwrap();
    let cube =
        PlaneWaves::from_cutoff(&ctx, orthorhombic(4., 4., 4.), Energy::hartree(2.5)).unwrap();
    let n = waves.dimension();
    assert_eq!((n, cube.dimension()), (5, 19));
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let core = waves.kinetic_operator().matrix(&ctx).unwrap();
    let matching = waves.coulomb(&ctx).unwrap();
    let foreign = cube.coulomb(&ctx).unwrap();
    let provider: &dyn TwoElectron<Value = C> = &foreign;
    assert!(provider.supports_density_differences());

    // What the provider itself says about a density of the wrong dimension.
    let refusal = provider.build_j(&ctx, &Matrix::zeros(n, n)).unwrap_err();
    assert!(matches!(
        &refusal,
        QError::InvalidInput { field, .. } if field == "basis.plane_wave.coulomb"
    ));

    let frame = Matrix::identity(n);
    let held = ctx.memory().used();
    let spaces = [
        // No core: the first provider call is a Coulomb probe.
        ActiveSpace {
            core: vec![],
            active: (0..n).collect(),
            electrons: 2,
        },
        // A frozen core: the first provider call is the restricted build.
        ActiveSpace {
            core: vec![0],
            active: (1..n).collect(),
            electrons: 2,
        },
    ];
    for (interaction, refused) in [(&foreign, true), (&matching, false)] {
        let h = hamiltonian(&metric, &core, interaction);
        let funded = active::Settings {
            provider_workspace_bytes: interaction.workspace_bytes(),
        };
        let outcomes = [
            scf::run_rhf(&ctx, h, 1, controls(interaction), None, None).map(drop),
            scf::run_uhf(&ctx, h, [1, 0], controls(interaction), None, None).map(drop),
            active::run(&ctx, h, &frame, &spaces[0], funded).map(drop),
            active::run(&ctx, h, &frame, &spaces[1], funded).map(drop),
        ];
        for outcome in outcomes {
            if refused {
                assert_eq!(outcome.unwrap_err(), refusal);
            } else {
                outcome.unwrap();
            }
        }
    }
    // Neither a refused nor a completed run leaves a charge behind.
    assert_eq!(ctx.memory().used(), held);
}
