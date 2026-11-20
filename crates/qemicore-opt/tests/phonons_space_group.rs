//! Symmetry-reduced displacements and the non-analytic term, against
//! references independent of the code under test.
//!
//! - **The full scheme.** [`force_constants::compute`] displaces every atom
//!   along every axis; the reduced scheme must give the same force constants
//!   from fewer engine calls. The space groups are found here by brute force
//!   — every integer matrix with entries in `{−1, 0, 1}` that preserves the
//!   lattice metric, with every translation that carries the basis onto
//!   itself — and share no code with the crate.
//! - **Closed forms of a diatomic crystal.** For rocksalt with isotropic
//!   nearest-neighbour springs `k`, `ω_TO² = 6k/μ`, and with charges `±Z`
//!   and dielectric tensor `ε∞` the longitudinal mode along `q̂` is
//!   `ω_LO² = ω_TO² + 4π |Zᵀq̂|² / (Ω μ q̂·ε∞·q̂)`.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use std::cell::Cell;

use phonons_support::{
    Bond, LennardJones, Mat3, Springs, det, electron_masses, fcc, inverse, norm, row_times, scaled,
};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_opt::cell::{Crystal, Operation};
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::non_analytic::{self, Dielectric};
use qemicore_opt::phonons::symmetric::{self, Reduced};
use qemicore_opt::phonons::{self as phonon, ForceConstants, Request, Sample, dynamical};

// ───────────────────────────── space groups ─────────────────────────────

/// Every operation `s → W s + w` of a crystal with `W` in `{−1, 0, 1}`.
fn space_group(crystal: &Crystal) -> Vec<Operation> {
    let a = &crystal.lattice;
    let mut metric = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            metric[i][j] = (0..3).map(|k| a[i][k] * a[j][k]).sum();
        }
    }
    let scale = metric.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    let wrap = |x: f64| x - x.floor();
    let mut out = Vec::new();
    for code in 0..19_683_u32 {
        let mut w = [[0.0; 3]; 3];
        let mut rest = code;
        for entry in w.iter_mut().flatten() {
            *entry = f64::from(rest % 3) - 1.0;
            rest /= 3;
        }
        // Wᵀ G W = G.
        let mut isometry = true;
        for i in 0..3 {
            for j in 0..3 {
                let mut value = 0.0;
                for k in 0..3 {
                    for l in 0..3 {
                        value += w[k][i] * metric[k][l] * w[l][j];
                    }
                }
                isometry &= (value - metric[i][j]).abs() <= 1e-9 * scale;
            }
        }
        if !isometry {
            continue;
        }
        let moved = |s: [f64; 3]| [0, 1, 2].map(|i| (0..3).map(|j| w[i][j] * s[j]).sum::<f64>());
        let first = moved(crystal.fractional[0]);
        for (b, target) in crystal.fractional.iter().enumerate() {
            if crystal.species[b] != crystal.species[0] {
                continue;
            }
            let t = [0, 1, 2].map(|i| wrap(target[i] - first[i]));
            let maps = crystal.fractional.iter().enumerate().all(|(k, s)| {
                let image = moved(*s);
                crystal.fractional.iter().enumerate().any(|(m, other)| {
                    crystal.species[m] == crystal.species[k]
                        && (0..3).all(|i| {
                            let d = image[i] + t[i] - other[i];
                            (d - d.round()).abs() < 1e-9
                        })
                })
            });
            if maps {
                out.push(Operation {
                    rotation: w,
                    translation: t,
                });
            }
        }
    }
    out
}

// ───────────────────────────── a pair model ─────────────────────────────

/// The switched Lennard-Jones potential of `phonons_support` with a strength
/// per species pair; the species of an atom is its index modulo the
/// primitive cell's atom count, the order the method documents.
struct Ionic {
    model: LennardJones,
    primitive: usize,
    strengths: [[f64; 2]; 2],
    species: Vec<usize>,
}

impl Ionic {
    fn evaluate(&self, lattice: &Mat3, fractional: &[[f64; 3]]) -> Sample {
        let cutoff = self.model.r_cut;
        let volume = det(lattice).abs();
        let ranges = [0, 1, 2].map(|i| {
            let (a, b) = (lattice[(i + 1) % 3], lattice[(i + 2) % 3]);
            let normal = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            (cutoff * norm(normal) / volume).ceil() as i32 + 1
        });
        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; fractional.len()];
        for (i, first) in fractional.iter().enumerate() {
            for (j, second) in fractional.iter().enumerate() {
                let strength = self.strengths[self.species[i % self.primitive]]
                    [self.species[j % self.primitive]];
                let wrapped = [0, 1, 2].map(|k| {
                    let d = second[k] - first[k];
                    d - d.round()
                });
                for n0 in -ranges[0]..=ranges[0] {
                    for n1 in -ranges[1]..=ranges[1] {
                        for n2 in -ranges[2]..=ranges[2] {
                            let s = [
                                wrapped[0] + f64::from(n0),
                                wrapped[1] + f64::from(n1),
                                wrapped[2] + f64::from(n2),
                            ];
                            let v = row_times(s, lattice);
                            let r = norm(v);
                            if !(1e-9..cutoff).contains(&r) {
                                continue;
                            }
                            let [value, slope, _] = self.model.derivatives(r);
                            energy += 0.5 * strength * value;
                            for a in 0..3 {
                                forces[i][a] += strength * slope * v[a] / r;
                            }
                        }
                    }
                }
            }
        }
        Sample { energy, forces }
    }

    fn engine(&self) -> impl Fn(&Ctx, &Request<'_>) -> Result<Sample> + '_ {
        move |_, request| Ok(self.evaluate(&request.lattice, request.fractional))
    }
}

struct Case {
    crystal: Crystal,
    masses: Vec<f64>,
    model: Ionic,
    full: usize,
    reduced: usize,
}

fn case(name: &'static str) -> Case {
    let model = LennardJones::short();
    let (lattice, fractional, species, masses, strengths, reduced) = match name {
        "fcc" => (
            fcc(model.fcc_lattice_constant()),
            vec![[0.0; 3]],
            vec![0],
            vec![39.948],
            [[1.0, 1.0], [1.0, 1.0]],
            1,
        ),
        "diamond" => (
            fcc(12.0),
            vec![[0.0; 3], [0.25; 3]],
            vec![0, 0],
            vec![28.085, 28.085],
            [[1.0, 1.0], [1.0, 1.0]],
            1,
        ),
        "rocksalt" => (
            fcc(11.0),
            vec![[0.0; 3], [0.5; 3]],
            vec![0, 1],
            vec![22.99, 35.45],
            [[1.0, 1.6], [1.6, 0.7]],
            2,
        ),
        _ => unreachable!(),
    };
    let primitive = fractional.len();
    Case {
        crystal: Crystal {
            lattice,
            fractional,
            species: species.iter().map(|s| *s as u32).collect(),
        },
        masses,
        model: Ionic {
            model,
            primitive,
            strengths,
            species,
        },
        full: 6 * primitive,
        reduced,
    }
}

fn full(case: &Case, settings: &Settings) -> ForceConstants {
    force_constants::compute(
        &Ctx::new(),
        &case.crystal,
        &case.masses,
        settings,
        case.model.engine(),
    )
    .expect("full force constants")
}

fn reduced(case: &Case, settings: &Settings, operations: &[Operation]) -> Reduced {
    symmetric::run(
        &Ctx::new(),
        &case.crystal,
        &case.masses,
        settings,
        operations,
        case.model.engine(),
    )
    .expect("reduced force constants")
}

/// Largest difference of any force constant, and the largest force constant.
fn difference(a: &ForceConstants, b: &ForceConstants) -> (f64, f64) {
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for home in 0..a.primitive_atoms() {
        for other in 0..a.supercell.atoms() {
            let (x, y) = (a.block(home, other), b.block(home, other));
            for i in 0..3 {
                for j in 0..3 {
                    worst = worst.max((x[i][j] - y[i][j]).abs());
                    largest = largest.max(x[i][j].abs());
                }
            }
        }
    }
    (worst, largest)
}

// ───────────────────────────── reduction ─────────────────────────────

/// fcc, diamond and rocksalt: 48 operations each, one or two engine calls
/// where the full scheme makes six or twelve, and every force constant equal
/// to the full scheme's to `1e-10` of the largest, with the sum rule imposed
/// or not.
#[test]
fn reduced_displacements_reproduce_the_full_scheme_on_cubic_crystals() {
    for name in ["fcc", "diamond", "rocksalt"] {
        let case = case(name);
        let operations = space_group(&case.crystal);
        assert_eq!(operations.len(), 48, "{name}");
        for correct in [true, false] {
            let settings = Settings {
                correct_acoustic_sum: correct,
                ..Settings::diagonal([2, 2, 2])
            };
            let reference = full(&case, &settings);
            let result = reduced(&case, &settings, &operations);
            let plan = &result.plan;
            assert_eq!(plan.full_evaluations, case.full, "{name}");
            assert_eq!(plan.evaluations, case.reduced, "{name}");
            assert_eq!(result.force_constants.evaluations, case.reduced, "{name}");
            assert_eq!(reference.evaluations, case.full, "{name}");
            assert!(plan.displacements.iter().all(|d| !d.backward), "{name}");
            assert!(plan.symmetry_residual < 1e-12, "{name}");
            let (worst, largest) = difference(&reference, &result.force_constants);
            assert!(largest > 1e-4, "{name}: a real force field");
            assert!(worst <= 1e-10 * largest, "{name}: {worst:e} of {largest:e}");
            // The acoustic sum rule: imposed exactly, or as small as the full
            // scheme's when it is not.
            let constants = &result.force_constants;
            if correct {
                assert!(
                    constants.acoustic_sum_residual < 1e-14 * largest.max(1.0),
                    "{name}"
                );
            } else {
                assert!(
                    (constants.acoustic_sum_defect - reference.acoustic_sum_defect).abs()
                        <= 1e-10 * largest,
                    "{name}"
                );
            }
        }
        // The two atoms of diamond are one orbit; rocksalt's are two.
        let plan = symmetric::plan(&case.crystal, &Settings::diagonal([2, 2, 2]), &operations)
            .expect("plan");
        match name {
            "diamond" => assert_eq!(plan.representatives, vec![0, 0]),
            "rocksalt" => assert_eq!(plan.representatives, vec![0, 1]),
            _ => assert_eq!(plan.representatives, vec![0]),
        }
    }
}

/// A non-diagonal supercell the point group leaves invariant — the cubic
/// cell of fcc — works the same, and one it does not leave invariant is
/// refused by name.
#[test]
fn a_supercell_must_be_invariant_under_the_operations() {
    let case = case("fcc");
    let operations = space_group(&case.crystal);
    let cubic = Settings::new([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]);
    let (worst, largest) = difference(
        &full(&case, &cubic),
        &reduced(&case, &cubic, &operations).force_constants,
    );
    assert!(worst <= 1e-10 * largest, "{worst:e}");

    let calls = Cell::new(0_usize);
    let error = symmetric::run(
        &Ctx::new(),
        &case.crystal,
        &case.masses,
        &Settings::diagonal([2, 1, 1]),
        &operations,
        |_, r| {
            calls.set(calls.get() + 1);
            Ok(case.model.evaluate(&r.lattice, r.fractional))
        },
    )
    .expect_err("not invariant");
    match error {
        QError::InvalidInput { field, message } => {
            assert_eq!(field, "phonons.symmetry");
            assert!(message.contains("supercell lattice"), "{message}");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(calls.get(), 0);
}

/// A hexagonal crystal, where the images of a Cartesian axis under the
/// six-fold axis are not Cartesian axes: the force constants come from a
/// least-squares combination of rotated displacements. On an engine that is
/// exactly harmonic the central difference is exact, so the result equals
/// the full scheme's to round-off from two engine calls instead of six.
#[test]
fn a_hexagonal_crystal_is_rebuilt_from_rotated_displacements() {
    let (a, c) = (5.0, 8.0);
    let lattice = [
        [a, 0.0, 0.0],
        [-0.5 * a, 0.5 * 3.0_f64.sqrt() * a, 0.0],
        [0.0, 0.0, c],
    ];
    let bond = |offset: [i32; 3], radial: f64, transverse: f64| {
        let v = row_times(offset.map(f64::from), &lattice);
        let e = v.map(|x| x / norm(v));
        let mut k = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let unit = if i == j { 1.0 } else { 0.0 };
                k[i][j] = radial * e[i] * e[j] + transverse * (unit - e[i] * e[j]);
            }
        }
        Bond {
            from: 0,
            to: 0,
            offset,
            k,
        }
    };
    let model = Springs {
        crystal: Crystal {
            lattice,
            fractional: vec![[0.0; 3]],
            species: vec![0],
        },
        masses: vec![24.3],
        bonds: vec![
            bond([1, 0, 0], 0.05, 0.01),
            bond([0, 1, 0], 0.05, 0.01),
            bond([1, 1, 0], 0.05, 0.01),
            bond([0, 0, 1], 0.03, 0.004),
        ],
        onsite: Vec::new(),
    };
    let operations = space_group(&model.crystal);
    assert_eq!(operations.len(), 24, "6/mmm");
    let repeats = [3, 3, 2];
    let settings = Settings::diagonal(repeats);
    let reference = force_constants::compute(
        &Ctx::new(),
        &model.crystal,
        &model.masses,
        &settings,
        model.engine(repeats),
    )
    .expect("full");
    let result = symmetric::run(
        &Ctx::new(),
        &model.crystal,
        &model.masses,
        &settings,
        &operations,
        model.engine(repeats),
    )
    .expect("reduced");
    assert_eq!(result.plan.evaluations, 2);
    let axes: Vec<usize> = result.plan.displacements.iter().map(|d| d.axis).collect();
    assert_eq!(axes, vec![0, 2], "x reaches the plane, z the axis");
    let (worst, largest) = difference(&reference, &result.force_constants);
    assert!(
        worst <= 1e-12 * largest.max(1e-3),
        "{worst:e} of {largest:e}"
    );
}

/// Operations that are not a symmetry, a set without the identity, and the
/// usual refusals of the full scheme are refused before any engine call;
/// memory is admitted first and cancellation stops the displacements.
#[test]
fn bad_operations_memory_and_cancellation_are_handled() {
    let lattice = case("fcc");
    let case = case("rocksalt");
    let operations = space_group(&case.crystal);
    let settings = Settings::diagonal([2, 2, 2]);
    let calls = Cell::new(0_usize);
    let counting = |_: &Ctx, r: &Request<'_>| {
        calls.set(calls.get() + 1);
        Ok(case.model.evaluate(&r.lattice, r.fractional))
    };
    let ctx = Ctx::new();
    let mut shifted = operations.clone();
    shifted[5].translation[0] += 0.1;
    let mut partial = operations.clone();
    partial.remove(0);
    let wrong_masses = vec![1.0];
    for (ops, masses) in [
        (&shifted, &case.masses),
        (&partial, &case.masses),
        (&operations, &wrong_masses),
    ] {
        let error = symmetric::run(&ctx, &case.crystal, masses, &settings, ops, counting)
            .expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
    // A sodium operation that swaps the two species is not a symmetry.
    let swap = vec![
        Operation {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0; 3],
        },
        Operation {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.5; 3],
        },
    ];
    assert!(
        symmetric::run(
            &ctx,
            &case.crystal,
            &case.masses,
            &settings,
            &swap,
            counting
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);

    // Memory: an 8 × 8 × 8 fcc supercell, large enough to be charged.
    let needed = symmetric::workspace_bytes(1, 512, 1);
    assert!(needed > 1 << 20);
    let tight = Ctx::new().with_memory_limit(needed - 1);
    let error = symmetric::run(
        &tight,
        &lattice.crystal,
        &lattice.masses,
        &Settings::diagonal([8, 8, 8]),
        &space_group(&lattice.crystal),
        |_: &Ctx, r: &Request<'_>| {
            calls.set(calls.get() + 1);
            Ok(lattice.model.evaluate(&r.lattice, r.fractional))
        },
    )
    .expect_err("over budget");
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(calls.get(), 0);
    assert_eq!(tight.memory().used(), 0);

    let cancelled = Ctx::new();
    let stop = |ctx: &Ctx, r: &Request<'_>| {
        calls.set(calls.get() + 1);
        ctx.cancel_token().cancel();
        Ok(case.model.evaluate(&r.lattice, r.fractional))
    };
    let error = symmetric::run(
        &cancelled,
        &case.crystal,
        &case.masses,
        &settings,
        &operations,
        stop,
    )
    .expect_err("cancelled");
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(calls.get(), 1, "no call after the cancellation");
    assert_eq!(cancelled.memory().used(), 0);
}

/// The driver takes the operations through its settings and reports the
/// plan; the zone-centre modes are the full scheme's.
#[test]
fn the_phonon_driver_reduces_when_given_operations() {
    let case = case("diamond");
    let mut settings = phonon::Settings::new([[2, 0, 0], [0, 2, 0], [0, 0, 2]], [2, 2, 2], 1e-4);
    let without = phonon::run(
        &Ctx::new(),
        &case.crystal,
        &case.masses,
        &settings,
        case.model.engine(),
    )
    .expect("full");
    settings.symmetry = space_group(&case.crystal);
    let with = phonon::run(
        &Ctx::new(),
        &case.crystal,
        &case.masses,
        &settings,
        case.model.engine(),
    )
    .expect("reduced");
    assert!(without.symmetry.is_none());
    let plan = with.symmetry.as_ref().expect("plan");
    assert_eq!((plan.full_evaluations, plan.evaluations), (12, 1));
    let scale = without
        .gamma
        .eigenvalues
        .iter()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    for (a, b) in with
        .gamma
        .eigenvalues
        .iter()
        .zip(&without.gamma.eigenvalues)
    {
        assert!((a - b).abs() <= 1e-9 * scale);
    }
}

// ───────────────────────────── LO–TO splitting ─────────────────────────────

const K: f64 = 0.02;
const MASSES: [f64; 2] = [22.99, 35.45];
const A_ROCKSALT: f64 = 10.6;

/// Rocksalt with an isotropic spring `K` between each ion and its six
/// unlike neighbours: `ω_TO² = 6K/μ` at Γ.
fn rocksalt_springs() -> Springs {
    let lattice = fcc(A_ROCKSALT);
    let to_fractional = inverse(&lattice);
    let h = 0.5 * A_ROCKSALT;
    let neighbours = [
        [h, 0.0, 0.0],
        [-h, 0.0, 0.0],
        [0.0, h, 0.0],
        [0.0, -h, 0.0],
        [0.0, 0.0, h],
        [0.0, 0.0, -h],
    ];
    let bonds = neighbours
        .iter()
        .map(|d| {
            let s = row_times(*d, &to_fractional);
            let offset = [0, 1, 2].map(|i| s[i] - 0.5);
            assert!(offset.iter().all(|x| (x - x.round()).abs() < 1e-12));
            Bond {
                from: 0,
                to: 1,
                offset: offset.map(|x| x.round() as i32),
                k: scaled(K),
            }
        })
        .collect();
    Springs {
        crystal: Crystal {
            lattice,
            fractional: vec![[0.0; 3], [0.5; 3]],
            species: vec![0, 1],
        },
        masses: MASSES.to_vec(),
        bonds,
        onsite: Vec::new(),
    }
}

fn rocksalt_constants() -> ForceConstants {
    let model = rocksalt_springs();
    force_constants::compute(
        &Ctx::new(),
        &model.crystal,
        &model.masses,
        &Settings::diagonal([2, 2, 2]),
        model.engine([2, 2, 2]),
    )
    .expect("force constants")
}

const CHARGE: Mat3 = [[2.1, 0.3, 0.0], [0.1, 1.9, 0.2], [0.0, 0.4, 2.0]];
const EPSILON: Mat3 = [[3.0, 0.2, 0.1], [0.2, 2.5, 0.0], [0.1, 0.0, 4.0]];

fn dielectric(charge: Mat3, shift: f64, epsilon: Mat3) -> Dielectric {
    let negative = charge.map(|row| row.map(|z| -z));
    let mut anion = negative;
    for i in 0..3 {
        anion[i][i] += shift;
    }
    Dielectric {
        born_charges: vec![charge, anion],
        epsilon_infinity: epsilon,
    }
}

/// `ω_TO²` and `ω_LO²` of the closed form, atomic units.
fn closed_form(charge: &Mat3, epsilon: &Mat3, direction: [f64; 3]) -> (f64, f64) {
    let q = direction.map(|x| x / norm(direction));
    let mu = electron_masses(MASSES[0] * MASSES[1] / (MASSES[0] + MASSES[1]));
    let transverse = 6.0 * K / mu;
    let projected = [0, 1, 2].map(|a| (0..3).map(|g| q[g] * charge[g][a]).sum::<f64>());
    let screening: f64 = (0..3)
        .map(|a| (0..3).map(|b| q[a] * epsilon[a][b] * q[b]).sum::<f64>())
        .sum();
    let volume = det(&fcc(A_ROCKSALT));
    let shift = 4.0 * std::f64::consts::PI * projected.iter().map(|z| z * z).sum::<f64>()
        / (volume * mu * screening);
    (transverse, transverse + shift)
}

/// Along any direction: three acoustic zeros, two transverse optical modes
/// at `ω_TO²`, and the longitudinal one at the closed form, for an
/// anisotropic charge and dielectric tensor. Without the term the three
/// optical modes are degenerate.
#[test]
fn the_longitudinal_mode_of_a_diatomic_crystal_has_its_closed_form() {
    let constants = rocksalt_constants();
    let data = dielectric(CHARGE, 0.0, EPSILON);
    for direction in [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, -0.7, 0.2]] {
        let result = non_analytic::run(
            &Ctx::new(),
            &constants,
            &data,
            direction,
            &non_analytic::Settings::default(),
        )
        .expect("zone centre");
        let (transverse, longitudinal) = closed_form(&CHARGE, &EPSILON, direction);
        let values = &result.modes.eigenvalues;
        let scale = longitudinal;
        for v in &values[..3] {
            assert!(v.abs() <= 1e-10 * scale, "acoustic {v:e}");
        }
        for v in &values[3..5] {
            assert!(
                (v - transverse).abs() <= 1e-10 * scale,
                "{v} vs {transverse}"
            );
        }
        assert!(
            (values[5] - longitudinal).abs() <= 1e-10 * scale,
            "{} vs {longitudinal}",
            values[5]
        );
        assert!(longitudinal > 1.2 * transverse, "a visible splitting");
        let analytic = &result.analytic.eigenvalues;
        for v in &analytic[3..] {
            assert!((v - transverse).abs() <= 1e-10 * scale);
        }
        assert_eq!(result.neutrality_defect, 0.0);
        assert!(result.modes.exact);
        assert!(
            result
                .omitted
                .iter()
                .any(|o| o.contains("away from the zone centre"))
        );
        assert!((norm(result.direction) - 1.0).abs() < 1e-15);
    }
}

/// A set off neutrality by `δ` on the anion's diagonal is reported and
/// corrected by subtracting the mean, which gives the closed form of the
/// charges `Z − δ/2`; too far off it is refused; uncorrected, it lifts an
/// acoustic mode.
#[test]
fn charge_neutrality_is_measured_imposed_and_enforced() {
    let constants = rocksalt_constants();
    let delta = 0.02;
    let off = dielectric(CHARGE, delta, EPSILON);
    let direction = [0.3, -0.7, 0.2];
    let result = non_analytic::run(
        &Ctx::new(),
        &constants,
        &off,
        direction,
        &non_analytic::Settings::default(),
    )
    .expect("corrected");
    assert!((result.neutrality_defect - delta).abs() < 1e-15);
    assert!((result.neutrality_correction - 0.5 * delta).abs() < 1e-15);
    let mut shifted = CHARGE;
    for i in 0..3 {
        shifted[i][i] -= 0.5 * delta;
    }
    let (_, longitudinal) = closed_form(&shifted, &EPSILON, direction);
    assert!((result.modes.eigenvalues[5] - longitudinal).abs() <= 1e-10 * longitudinal);

    let raw = non_analytic::run(
        &Ctx::new(),
        &constants,
        &off,
        direction,
        &non_analytic::Settings {
            impose_neutrality: false,
            ..non_analytic::Settings::default()
        },
    )
    .expect("uncorrected");
    assert!(raw.modes.eigenvalues[2] > 1e-6 * longitudinal);

    let far = dielectric(CHARGE, 0.5, EPSILON);
    let error = non_analytic::run(
        &Ctx::new(),
        &constants,
        &far,
        direction,
        &non_analytic::Settings::default(),
    )
    .expect_err("too far from neutral");
    assert_eq!(error.code(), "INVALID_INPUT");
}

#[test]
fn malformed_dielectric_data_and_directions_are_refused() {
    let constants = rocksalt_constants();
    let settings = non_analytic::Settings::default();
    let good = dielectric(CHARGE, 0.0, EPSILON);
    let mut one = good.clone();
    one.born_charges.pop();
    let mut nan = good.clone();
    nan.born_charges[0][1][1] = f64::NAN;
    let mut asymmetric = good.clone();
    asymmetric.epsilon_infinity[0][1] += 0.1;
    let mut antiscreening = good.clone();
    antiscreening.epsilon_infinity = [[0.8, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    for (data, field) in [
        (&one, "phonons.born_charges"),
        (&nan, "phonons.born_charges"),
        (&asymmetric, "phonons.epsilon_infinity"),
        (&antiscreening, "phonons.epsilon_infinity"),
    ] {
        match non_analytic::run(&Ctx::new(), &constants, data, [1.0, 0.0, 0.0], &settings) {
            Err(QError::InvalidInput { field: found, .. }) => assert_eq!(found, field),
            other => panic!("{field}: {other:?}"),
        }
    }
    for direction in [[0.0; 3], [f64::NAN, 1.0, 0.0]] {
        assert!(non_analytic::run(&Ctx::new(), &constants, &good, direction, &settings).is_err());
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        non_analytic::run(&ctx, &constants, &good, [1.0, 0.0, 0.0], &settings)
            .expect_err("cancelled")
            .code(),
        "CANCELLED"
    );
    // The analytic modes are the dynamical matrix's at Γ.
    let gamma = dynamical::solve(&Ctx::new(), &constants, [0.0; 3]).expect("gamma");
    let result = non_analytic::run(&Ctx::new(), &constants, &good, [1.0, 0.0, 0.0], &settings)
        .expect("zone centre");
    assert_eq!(result.analytic.eigenvalues, gamma.eigenvalues);
}
