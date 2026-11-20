//! Phonons of an fcc Lennard-Jones crystal against direct lattice sums.
//!
//! The reference is independent of the code under test: the dynamical matrix
//! of a Bravais lattice of atoms interacting through a pair potential is a sum
//! over lattice vectors of the potential's first and second derivatives, and
//! so are its elastic constants. Both are written in `phonons_support` from
//! `φ′` and `φ″`. The potential is switched off below twice the
//! nearest-neighbour distance, so a `4 × 4 × 4` supercell contains it and the
//! Fourier interpolation is exact at every wave vector.
//!
//! What is left between the two is the truncation of the central difference,
//! `O(step²)`, about `1e-6` of a force constant at the step used here.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use std::sync::OnceLock;

use phonons_support::{LennardJones, Mat3, det, electron_masses, fcc, reduced, row_times};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::{ForceConstants, Probe, convergence, dispersion, dynamical, thermo};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

const MASS: f64 = 39.948;
const STEP: f64 = 1e-3;
/// Relative agreement expected of a force constant differenced at [`STEP`].
const TRUNCATION: f64 = 1e-5;

struct Fixture {
    model: LennardJones,
    /// Cubic lattice constant at zero stress, Bohr.
    constant: f64,
    lattice: Mat3,
    crystal: Crystal,
    /// From the `4 × 4 × 4` supercell, sum rule imposed.
    constants: ForceConstants,
}

fn compute(crystal: &Crystal, model: &LennardJones, settings: &Settings) -> ForceConstants {
    force_constants::compute(&Ctx::new(), crystal, &[MASS], settings, model.engine())
        .expect("force constants")
}

fn settings(matrix: [[i32; 3]; 3]) -> Settings {
    Settings {
        step: STEP,
        ..Settings::new(matrix)
    }
}

fn fixture() -> &'static Fixture {
    static FIXTURE: OnceLock<Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let model = LennardJones::short();
        let constant = model.fcc_lattice_constant();
        let lattice = fcc(constant);
        let crystal = Crystal {
            lattice,
            fractional: vec![[0.0; 3]],
            species: vec![0],
        };
        let constants = compute(
            &crystal,
            &model,
            &settings([[4, 0, 0], [0, 4, 0], [0, 0, 4]]),
        );
        Fixture {
            model,
            constant,
            lattice,
            crystal,
            constants,
        }
    })
}

/// `(2π/a)` times a vector: a Cartesian wave vector from its usual notation.
fn wave_vector(constant: f64, units: [f64; 3]) -> [f64; 3] {
    units.map(|x| std::f64::consts::TAU / constant * x)
}

/// Ascending eigenvalues of the lattice-sum dynamical matrix.
fn reference_eigenvalues(fixture: &Fixture, q: [f64; 3]) -> Vec<f64> {
    let d = fixture.model.bravais_dynamical(&fixture.lattice, MASS, q);
    let mut matrix = Matrix::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            matrix.set(i, j, 0.5 * (d[i][j] + d[j][i]));
        }
    }
    eigh(&Ctx::new(), &matrix).expect("eigenvalues").0
}

/// The fixture is what the tests assume: the potential ends inside the
/// supercell's inscribed radius, the lattice is at zero stress, and the
/// supercell reports no truncation.
#[test]
fn the_fixture_is_an_unstressed_crystal_inside_its_supercell() {
    let f = fixture();
    let nearest = f.constant / std::f64::consts::SQRT_2;
    assert!((1.0..1.2).contains(&(nearest / f.model.sigma)));
    assert!((f.constants.truncation.inscribed_radius - 2.0 * nearest).abs() < 1e-9);
    assert!(f.model.r_cut < f.constants.truncation.inscribed_radius);
    let (_, forces, stress) = f.model.evaluate(&f.lattice, &[[0.0; 3]]);
    assert!(forces[0].iter().all(|x| x.abs() < 1e-14));
    assert!(stress.iter().flatten().all(|x| x.abs() < 1e-14));
    assert_eq!(f.constants.evaluations, 6);
    assert_eq!(f.constants.supercell.atoms(), 64);
    assert_eq!(f.constants.truncation.warning(), None);
    // The mean force of a displaced pair is the force at rest to O(step²).
    assert!(f.constants.residual_force < 1e-6);
}

/// The dynamical matrix, element by element, against the direct lattice sum
/// at Γ, X, L and a general wave vector; X and L are flagged exact, the
/// general one interpolated.
#[test]
fn the_dynamical_matrix_is_the_direct_lattice_sum() {
    let f = fixture();
    let scale = reference_eigenvalues(f, wave_vector(f.constant, [1.0, 0.0, 0.0]))[2];
    let cases = [
        ("Γ", [0.0, 0.0, 0.0], true),
        ("X", [1.0, 0.0, 0.0], true),
        ("L", [0.5, 0.5, 0.5], true),
        ("general", [0.31, 0.17, 0.44], false),
    ];
    for (name, units, exact) in cases {
        let q = wave_vector(f.constant, units);
        let reference = f.model.bravais_dynamical(&f.lattice, MASS, q);
        let (found, defect) = dynamical::matrix(&f.constants, reduced(&f.lattice, q)).expect("D");
        assert!(defect < 1e-12 * scale);
        for i in 0..3 {
            for j in 0..3 {
                let entry = found.get(i, j);
                assert!(
                    (entry.re - reference[i][j]).abs() < TRUNCATION * scale,
                    "{name} ({i},{j}): {:e} against {:e}",
                    entry.re,
                    reference[i][j]
                );
                // A Bravais lattice has inversion symmetry: D is real.
                assert!(entry.im.abs() < 1e-9 * scale);
            }
        }
        let modes =
            dynamical::solve(&Ctx::new(), &f.constants, reduced(&f.lattice, q)).expect("modes");
        assert_eq!(modes.exact, exact, "{name}");
        for (found, expected) in modes.eigenvalues.iter().zip(reference_eigenvalues(f, q)) {
            assert!((found - expected).abs() < TRUNCATION * scale, "{name}");
        }
    }
    // X and L in reduced coordinates are what the textbooks say.
    let x = reduced(&f.lattice, wave_vector(f.constant, [1.0, 0.0, 0.0]));
    let l = reduced(&f.lattice, wave_vector(f.constant, [0.5, 0.5, 0.5]));
    for i in 0..3 {
        assert!((x[i] - [0.0, 0.5, 0.5][i]).abs() < 1e-12);
        assert!((l[i] - 0.5).abs() < 1e-12);
    }
}

/// The three acoustic modes vanish at Γ: to the reported defect of the sum
/// rule when it is not imposed, and to round-off when it is.
#[test]
fn the_acoustic_modes_vanish_at_gamma_to_the_reported_defect() {
    let f = fixture();
    let ctx = Ctx::new();
    let top = reference_eigenvalues(f, wave_vector(f.constant, [1.0, 0.0, 0.0]))[2];
    let matrix = [[2, 0, 0], [0, 2, 0], [0, 0, 2]];

    let raw = compute(
        &f.crystal,
        &f.model,
        &Settings {
            correct_acoustic_sum: false,
            ..settings(matrix)
        },
    );
    assert!(!raw.acoustic_sum_corrected);
    assert_eq!(raw.acoustic_sum_correction, 0.0);
    let gamma = dynamical::solve(&ctx, &raw, [0.0; 3]).expect("modes");
    // D(Γ) is the row sum over the mass, so no eigenvalue exceeds three
    // times its largest element.
    let bound = 3.0 * raw.acoustic_sum_defect / electron_masses(MASS);
    for value in &gamma.eigenvalues {
        assert!(
            value.abs() <= bound * (1.0 + 1e-9) + 1e-30,
            "{value:e} > {bound:e}"
        );
    }
    // Pair forces obey Newton's third law to round-off, and so does their
    // central difference: the defect is noise, not truncation.
    assert!(raw.acoustic_sum_defect < 1e-10 * raw.truncation.largest);

    let imposed = compute(&f.crystal, &f.model, &settings(matrix));
    assert!(imposed.acoustic_sum_corrected);
    assert!(imposed.acoustic_sum_residual < 1e-13 * imposed.truncation.largest);
    let gamma = dynamical::solve(&ctx, &imposed, [0.0; 3]).expect("modes");
    for value in &gamma.eigenvalues {
        assert!(value.abs() < 1e-12 * top);
    }
    assert_eq!(gamma.frequencies.len(), 3);
}

/// Along Δ (Γ–X) and Λ (Γ–L) the two transverse branches of a cubic crystal
/// are degenerate and the longitudinal one is not.
#[test]
fn the_transverse_branches_are_degenerate_along_delta_and_lambda() {
    let f = fixture();
    let ctx = Ctx::new();
    let top = reference_eigenvalues(f, wave_vector(f.constant, [1.0, 0.0, 0.0]))[2];
    for end in [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5]] {
        for step in 1..=7 {
            let t = f64::from(step) / 8.0;
            let q = wave_vector(f.constant, end.map(|x| t * x));
            let modes =
                dynamical::solve(&ctx, &f.constants, reduced(&f.lattice, q)).expect("modes");
            let values = &modes.eigenvalues;
            assert!(
                (values[1] - values[0]).abs() < 1e-10 * top,
                "transverse split {:e}",
                values[1] - values[0]
            );
            assert!(values[2] - values[1] > 1e-3 * top, "longitudinal apart");
        }
    }
    // A general direction has three distinct branches.
    let q = wave_vector(f.constant, [0.31, 0.17, 0.44]);
    let values = dynamical::solve(&ctx, &f.constants, reduced(&f.lattice, q))
        .expect("modes")
        .eigenvalues;
    assert!(values[1] - values[0] > 1e-3 * top && values[2] - values[1] > 1e-3 * top);
}

/// Sound velocities against the elastic constants of the same potential:
/// `ρv² = C₁₁, C₄₄` along [100]; `(C₁₁+C₁₂+2C₄₄)/2, C₄₄, (C₁₁−C₁₂)/2` along
/// [110]; `(C₁₁+2C₁₂+4C₄₄)/3, (C₁₁−C₁₂+C₄₄)/3` along [111]. The elastic
/// constants are a lattice sum, and they are also the derivative of the
/// model's stress with respect to strain — the curvature a cell relaxation of
/// this crystal sees.
#[test]
fn the_sound_velocities_obey_the_elastic_relations() {
    let f = fixture();
    let c11 = f.model.elastic(&f.lattice, [0, 0, 0, 0]);
    let c12 = f.model.elastic(&f.lattice, [0, 0, 1, 1]);
    let c44 = f.model.elastic(&f.lattice, [0, 1, 0, 1]);
    assert!(c11 > c12 && c44 > 0.0);
    // Central forces: the Cauchy relation.
    assert!((c12 - c44).abs() < 1e-12 * c11);

    // The same constants from the stress of a strained cell.
    let stress_at = |strain: Mat3| {
        let deformed = f.lattice.map(|row| {
            let moved = row_times(row, &strain);
            [row[0] + moved[0], row[1] + moved[1], row[2] + moved[2]]
        });
        f.model.evaluate(&deformed, &[[0.0; 3]]).2
    };
    let h = 1e-4;
    let derivative = |strain: Mat3, component: (usize, usize)| {
        let plus = stress_at(strain.map(|row| row.map(|x| x * h)));
        let minus = stress_at(strain.map(|row| row.map(|x| -x * h)));
        (plus[component.0][component.1] - minus[component.0][component.1]) / (2.0 * h)
    };
    let uniaxial = [[1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]];
    let shear = [[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0; 3]];
    assert!((derivative(uniaxial, (0, 0)) - c11).abs() < 1e-6 * c11);
    assert!((derivative(uniaxial, (1, 1)) - c12).abs() < 1e-6 * c11);
    // A shear `ε_xy = ε_yx = h/2` is the engineering strain `γ = h`.
    assert!((derivative(shear, (0, 1)) - c44).abs() < 1e-6 * c11);

    let density = electron_masses(MASS) / det(&f.lattice);
    let ctx = Ctx::new();
    let cases: [([f64; 3], [f64; 3], [f64; 3]); 3] = [
        ([1.0, 0.0, 0.0], [c44, c44, c11], [0.0, 0.0, 1.0]),
        (
            [1.0, 1.0, 0.0],
            [0.5 * (c11 - c12), c44, 0.5 * (c11 + c12 + 2.0 * c44)],
            [0.0, 0.0, 1.0],
        ),
        (
            [1.0, 1.0, 1.0],
            [
                (c11 - c12 + c44) / 3.0,
                (c11 - c12 + c44) / 3.0,
                (c11 + 2.0 * c12 + 4.0 * c44) / 3.0,
            ],
            [0.0, 0.0, 1.0],
        ),
    ];
    for (direction, mut moduli, character) in cases {
        moduli.sort_by(f64::total_cmp);
        let sound = dispersion::sound(&ctx, &f.constants, direction).expect("sound");
        for branch in 0..3 {
            let found = density * sound.velocities[branch] * sound.velocities[branch];
            assert!(
                (found - moduli[branch]).abs() < 2.0 * TRUNCATION * c11,
                "{direction:?} branch {branch}: ρv² = {found:e} against {:e}",
                moduli[branch]
            );
        }
        // The fastest wave is longitudinal along these symmetry directions.
        assert!((sound.longitudinal[2] - character[2]).abs() < 1e-6);
        assert!(sound.longitudinal[0] < 1e-6 && sound.longitudinal[1] < 1e-6);
        let si = sound.metres_per_second();
        assert!((si[2] / sound.velocities[2] - 2_187_691.263_64).abs() < 1e-2);
    }
}

/// A supercell that is not diagonal — the conventional cube doubled, 32
/// primitive cells — is exact at each of its 32 commensurate wave vectors,
/// X and L among them, although the potential reaches beyond its inscribed
/// radius.
#[test]
fn a_general_supercell_matrix_is_exact_at_its_commensurate_points() {
    let f = fixture();
    let matrix = [[-2, 2, 2], [2, -2, 2], [2, 2, -2]];
    let constants = compute(&f.crystal, &f.model, &settings(matrix));
    assert_eq!(constants.supercell.cells(), 32);
    assert_eq!(constants.evaluations, 6);
    // The cube of edge 2a.
    for (i, row) in constants.supercell.lattice.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let expected = if i == j { 2.0 * f.constant } else { 0.0 };
            assert!((value - expected).abs() < 1e-12);
        }
    }
    assert!(f.model.r_cut > constants.truncation.inscribed_radius);
    assert!(constants.truncation.warning().is_some());

    let scale = reference_eigenvalues(f, wave_vector(f.constant, [1.0, 0.0, 0.0]))[2];
    let to_cartesian = phonons_support::inverse(&f.lattice);
    let points = constants.supercell.commensurate_points();
    assert_eq!(points.len(), 32);
    let ctx = Ctx::new();
    for q in &points {
        // `q_cart = 2π A⁻¹ q` for a lattice with rows as vectors.
        let cartesian =
            phonons_support::times(&to_cartesian, *q).map(|x| std::f64::consts::TAU * x);
        let modes = dynamical::solve(&ctx, &constants, *q).expect("modes");
        assert!(modes.exact);
        for (found, expected) in modes
            .eigenvalues
            .iter()
            .zip(reference_eigenvalues(f, cartesian))
        {
            assert!(
                (found - expected).abs() < TRUNCATION * scale,
                "q = {q:?}: {found:e} against {expected:e}"
            );
        }
    }
    for special in [[0.0, 0.5, 0.5], [0.5, 0.5, 0.5]] {
        assert!(constants.supercell.is_commensurate(special));
    }
    // Between them the folded interaction shows.
    let q = wave_vector(f.constant, [0.31, 0.17, 0.44]);
    let modes = dynamical::solve(&ctx, &constants, reduced(&f.lattice, q)).expect("modes");
    assert!(!modes.exact);
    let worst = modes
        .eigenvalues
        .iter()
        .zip(reference_eigenvalues(f, q))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        worst > 10.0 * TRUNCATION * scale,
        "interpolation error {worst:e}"
    );
}

/// Two supercells give a measured term: the change of the frequencies at
/// stated wave vectors and of the free energy, labelled as a difference of
/// two runs. The larger supercell here is exact, so the measured change is
/// the smaller one's true error, which the lattice sum confirms.
#[test]
fn two_supercells_give_a_measured_convergence_term() {
    let f = fixture();
    let ctx = Ctx::new();
    let small = compute(
        &f.crystal,
        &f.model,
        &settings([[2, 0, 0], [0, 2, 0], [0, 0, 2]]),
    );
    let general = reduced(&f.lattice, wave_vector(f.constant, [0.31, 0.17, 0.44]));
    let x = [0.0, 0.5, 0.5];
    let temperatures = [0.0, 300.0];
    let probe = Probe {
        points: &[general, x],
        mesh: [4, 4, 4],
        temperatures: &temperatures,
        zero_wavenumber: thermo::ZERO_WAVENUMBER,
    };
    let report = convergence::compare(&ctx, &small, &f.constants, &probe).expect("comparison");

    // The independent measure: the small supercell against the lattice sum.
    let q = wave_vector(f.constant, [0.31, 0.17, 0.44]);
    let coarse = dynamical::solve(&ctx, &small, general).expect("modes");
    let mut expected = 0.0_f64;
    for (found, exact) in coarse.frequencies.iter().zip(reference_eigenvalues(f, q)) {
        expected = expected.max((found - exact.sqrt()).abs());
    }
    assert!(expected > 1e-6, "the small supercell must be visibly wrong");
    assert!((report.frequency_change - expected).abs() < 1e-4 * expected);
    assert_eq!(report.frequency_change_at.0, general);
    assert!(
        report.frequency_change_rms > 0.0 && report.frequency_change_rms < report.frequency_change
    );

    let term = &report.frequency_term;
    assert_eq!(term.kind, TermKind::Supercell);
    assert_eq!(term.basis, ConfidenceBasis::Calibrated);
    assert_eq!(term.coverage, None);
    assert_eq!(term.plus, report.frequency_change);
    let source = term.source.as_deref().expect("a source");
    assert!(
        source.starts_with("measured:") && source.contains("not a bound"),
        "{source}"
    );
    assert!(source.contains("[2 0 0; 0 2 0; 0 0 2]") && source.contains("[4 0 0; 0 4 0; 0 0 4]"));

    // X is commensurate with both supercells: no change there beyond the
    // truncation of the difference, which is not the same in the two.
    let at_x = convergence::compare(
        &ctx,
        &small,
        &f.constants,
        &Probe {
            points: &[x],
            ..probe
        },
    )
    .expect("comparison");
    assert!(at_x.frequency_change < TRUNCATION * coarse.frequencies[2]);

    assert_eq!(report.free_energy_refused, None);
    assert_eq!(report.free_energy.len(), 2);
    for (entry, temperature) in report.free_energy.iter().zip(temperatures) {
        assert_eq!(entry.temperature, temperature);
        assert_eq!(entry.term.kind, TermKind::Supercell);
        assert_eq!(entry.term.plus, entry.change.abs());
        assert!(
            entry
                .term
                .source
                .as_deref()
                .expect("source")
                .starts_with("measured:")
        );
    }
    // A 4 × 4 × 4 mesh is commensurate with the large supercell but not with
    // the small one, so the free energies differ.
    assert!(report.free_energy[0].change.abs() > 1e-9);
    assert_eq!(report.omitted.len(), 3);

    // Refusals: the supercells the wrong way round, and two different crystals.
    let swapped = convergence::compare(&ctx, &f.constants, &small, &probe).expect_err("order");
    assert_eq!(swapped.code(), "INVALID_INPUT");
    let mut heavier = small.clone();
    heavier.masses[0] *= 2.0;
    let mixed = convergence::compare(&ctx, &heavier, &f.constants, &probe).expect_err("masses");
    assert_eq!(mixed.code(), "INVALID_INPUT");
    let empty = convergence::compare(
        &ctx,
        &small,
        &f.constants,
        &Probe {
            points: &[],
            ..probe
        },
    )
    .expect_err("no points");
    assert_eq!(empty.code(), "INVALID_INPUT");
}
