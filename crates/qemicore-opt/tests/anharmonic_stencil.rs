//! The opened-up force-field stencil (`anharmonic::displacements`) and the
//! mode-partitioned force field (`anharmonic::partition`) on polynomial
//! surfaces whose every constant and dipole derivative is typed in.
//!
//! The surfaces are quartic in the dimensionless normal coordinates and the
//! dipole cubic, so every difference the stencil takes is exact up to
//! round-off: the constants and derivatives come back to the digits typed.

mod anharmonic_support;

use anharmonic_support::{
    CM, NormalCoordinateSurface, Term, masses, modes_of, positions, pyramid, springs,
};
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::displacements::{self, Plan, Point};
use qemicore_opt::anharmonic::{force_field, partition};
use qemicore_opt::vibrations::Vibrations;

fn term(powers: &[(usize, usize)], coefficient: f64) -> Term {
    Term {
        powers: powers.to_vec(),
        coefficient,
    }
}

/// A six-mode quartic potential: diagonal terms on every mode, a strong
/// `q_4² q_0` coupling (so mode 0 screens as an auxiliary of mode 4), and
/// couplings among the rest.
fn terms() -> Vec<Term> {
    let mut out = Vec::new();
    for m in 0..6 {
        out.push(term(&[(m, 3)], -20.0 - 3.0 * m as f64));
        out.push(term(&[(m, 4)], 2.0 + 0.5 * m as f64));
    }
    out.extend([
        term(&[(0, 1), (4, 2)], 60.0),
        term(&[(1, 1), (5, 2)], 4.0),
        term(&[(2, 2), (3, 1)], 9.0),
        term(&[(0, 1), (1, 1), (2, 1)], 7.0),
        term(&[(4, 2), (5, 2)], 3.0),
        term(&[(1, 2), (2, 2)], -1.5),
        term(&[(0, 1), (4, 1), (5, 1)], 5.0),
        term(&[(3, 3), (5, 1)], 0.7),
    ]);
    out
}

/// Dimensionless normal coordinates of a geometry: `√(ω/μ) Σ m d·Δx`.
fn coordinates(reference: &Molecule, modes: &Vibrations, mol: &Molecule) -> Vec<f64> {
    let mass = masses(reference);
    let (x0, x) = (positions(reference), positions(mol));
    modes
        .normal_modes
        .iter()
        .zip(&modes.wavenumbers)
        .map(|(mode, w)| {
            let scale = (w / CM / mode.reduced_mass).sqrt();
            let mut sum = 0.0;
            for a in 0..x.len() {
                for k in 0..3 {
                    sum += mass[a] * mode.displacements[a][k] * (x[a][k] - x0[a][k]);
                }
            }
            scale * sum
        })
        .collect()
}

/// The typed dipole: `μ_i`, `μ_ij` (with `μ_ii`), `μ_iii` and `μ_iij`.
struct TypedDipole {
    first: Vec<[f64; 3]>,
    second: Vec<([usize; 2], [f64; 3])>,
    third: Vec<([usize; 3], [f64; 3])>,
}

fn typed_dipole() -> TypedDipole {
    TypedDipole {
        first: (0..6)
            .map(|m: i32| [0.01 * (f64::from(m) + 1.0), -0.004 * f64::from(m), 0.002])
            .collect(),
        second: vec![
            ([0, 0], [0.003, 0.0, -0.001]),
            ([4, 4], [0.0, 0.002, 0.0005]),
            ([0, 4], [0.0015, -0.0007, 0.0]),
            ([1, 5], [0.0, 0.0, 0.0011]),
        ],
        third: vec![
            ([4, 4, 4], [0.0004, 0.0, 0.0]),
            ([0, 4, 4], [0.0, 0.0003, -0.0002]),
            ([1, 1, 5], [0.0001, 0.0, 0.0]),
        ],
    }
}

/// `μ(q)` from the typed derivatives, unrestricted-sum convention.
fn dipole_at(d: &TypedDipole, q: &[f64]) -> [f64; 3] {
    let mut mu = [0.1, -0.2, 0.3];
    for (i, v) in d.first.iter().enumerate() {
        for a in 0..3 {
            mu[a] += v[a] * q[i];
        }
    }
    for ([i, j], v) in &d.second {
        let factor = if i == j { 0.5 } else { 1.0 };
        for a in 0..3 {
            mu[a] += factor * v[a] * q[*i] * q[*j];
        }
    }
    for (key, v) in &d.third {
        let distinct = {
            let mut k = key.to_vec();
            k.dedup();
            k.len()
        };
        // (1/6) Σ over permutations: 1/6 for iii, 1/2 for iij, 1 for ijk.
        let factor = match distinct {
            1 => 1.0 / 6.0,
            2 => 0.5,
            _ => 1.0,
        };
        for a in 0..3 {
            mu[a] += factor * v[a] * q[key[0]] * q[key[1]] * q[key[2]];
        }
    }
    mu
}

struct Setup {
    mol: Molecule,
    modes: Vibrations,
    surface: NormalCoordinateSurface,
    dipole: TypedDipole,
}

fn setup() -> Setup {
    let mol = pyramid();
    let modes = modes_of(&springs(&mol, 0.35), &mol);
    assert_eq!(modes.wavenumbers.len(), 6);
    let surface = NormalCoordinateSurface::new(&mol, &modes, terms());
    Setup {
        mol,
        modes,
        surface,
        dipole: typed_dipole(),
    }
}

fn evaluate(s: &Setup) -> impl Fn(&Ctx, &Molecule) -> qemicore_common::Result<Point> + Sync + '_ {
    move |_ctx: &Ctx, mol: &Molecule| {
        let (energy, gradient) = s.surface.evaluate(mol);
        let q = coordinates(&s.mol, &s.modes, mol);
        Ok(Point {
            energy,
            gradient,
            dipole: Some(dipole_at(&s.dipole, &q)),
        })
    }
}

fn serial() -> force_field::Settings {
    force_field::Settings {
        parallel: false,
        ..force_field::Settings::default()
    }
}

#[test]
fn the_full_plan_is_the_force_field_bit_for_bit_and_recovers_the_dipole() {
    let ctx = Ctx::new();
    let s = setup();
    let direct = force_field::run(
        &ctx,
        &s.mol,
        &s.modes,
        &serial(),
        |_ctx: &Ctx, mol: &Molecule| Ok(s.surface.evaluate(mol)),
    )
    .unwrap();
    let plan = Plan::full(6, force_field::DEFAULT_STEP, false).unwrap();
    let opened =
        displacements::run(&ctx, &s.mol, &s.modes, &serial(), &plan, evaluate(&s)).unwrap();
    let field = &opened.field;
    assert_eq!(field.evaluations, direct.evaluations);
    assert_eq!(
        field.constants.cubic_terms().count(),
        direct.constants.cubic_terms().count()
    );
    assert_eq!(
        field.constants.quartic_terms().count(),
        direct.constants.quartic_terms().count()
    );
    for ((a, x), (b, y)) in field
        .constants
        .cubic_terms()
        .zip(direct.constants.cubic_terms())
    {
        assert_eq!((a, x.to_bits()), (b, y.to_bits()));
    }
    for ((a, x), (b, y)) in field
        .constants
        .quartic_terms()
        .zip(direct.constants.quartic_terms())
    {
        assert_eq!((a, x.to_bits()), (b, y.to_bits()));
    }
    assert_eq!(
        field.cubic_asymmetry.to_bits(),
        direct.cubic_asymmetry.to_bits()
    );
    assert_eq!(
        field.quartic_asymmetry.to_bits(),
        direct.quartic_asymmetry.to_bits()
    );
    assert_eq!(
        field.step_sensitivity.to_bits(),
        direct.step_sensitivity.to_bits()
    );
    assert_eq!(
        field.harmonic_residual.to_bits(),
        direct.harmonic_residual.to_bits()
    );
    assert_eq!(opened.undetermined_cubic, 0);
    // Without triples only the C(6,4) four-distinct quartic constants are missing.
    assert_eq!(opened.undetermined_quartic, 15);

    let dipole = opened.dipole.as_ref().expect("dipoles on every point");
    let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9);
    for (i, v) in s.dipole.first.iter().enumerate() {
        assert!(
            close(dipole.first()[i], *v),
            "μ_{i}: {:?} vs {v:?}",
            dipole.first()[i]
        );
    }
    for ([i, j], v) in &s.dipole.second {
        assert!(close(dipole.second(*i, *j), *v), "μ_{i}{j}");
    }
    for ([i, j, k], v) in &s.dipole.third {
        assert!(close(dipole.third(*i, *j, *k), *v), "μ_{i}{j}{k}");
    }
    // An untyped coefficient comes back zero, and the distinct-index ones are
    // counted as not determined.
    assert!(close(dipole.second(2, 3), [0.0; 3]));
    assert_eq!(dipole.omitted_three_distinct(), 20);
    assert!(opened.dipole_asymmetry < 1e-9);

    // The plan's geometries are the ones evaluated, in order.
    let geometries = displacements::geometries(&s.mol, &s.modes, &plan).unwrap();
    assert_eq!(geometries.len() + 1, plan.evaluations());
}

#[test]
fn a_partition_evaluates_fewer_points_and_keeps_every_constant_it_reaches() {
    let ctx = Ctx::new();
    let s = setup();
    let plan = Plan::full(6, force_field::DEFAULT_STEP, false).unwrap();
    let full = displacements::run(&ctx, &s.mol, &s.modes, &serial(), &plan, evaluate(&s)).unwrap();
    let parted = partition::run(
        &ctx,
        &s.mol,
        &s.modes,
        &serial(),
        &[4, 5],
        &partition::Auxiliary::Automatic(partition::DEFAULT_AUXILIARY_THRESHOLD),
        evaluate(&s),
    )
    .unwrap();
    println!(
        "partition: auxiliary {:?}, strengths {:?}, {} evaluations against {}",
        parted.partition.auxiliary(),
        parted.strengths,
        parted.assembled.field.evaluations,
        parted.full_evaluations
    );
    // The typed q_4² q_0 coupling makes mode 0 the auxiliary.
    assert!(parted.partition.auxiliary().contains(&0));
    let singles = 2 + parted.partition.auxiliary().len();
    assert_eq!(parted.assembled.field.evaluations, 1 + 4 * singles + 4 * 9);
    assert!(parted.assembled.field.evaluations < full.field.evaluations);
    let reduced = &parted.assembled.field.constants;
    let complete = &full.field.constants;
    // Every cubic constant with a primary index is determined and exact.
    for (key, value) in complete.cubic_terms() {
        if key.iter().any(|m| *m >= 4) {
            assert!(
                (reduced.cubic(key[0], key[1], key[2]) - value).abs() < 1e-6,
                "{key:?}"
            );
        }
    }
    // Every quartic constant the partial plan does assemble is the full
    // field's, through whichever routes exist; the semi-diagonal φ_iijj that
    // second order needs is there for every pair with a primary index.
    for (key, value) in reduced.quartic_terms() {
        let expected = complete.quartic(key[0], key[1], key[2], key[3]);
        assert!(
            (value - expected).abs() < 1e-6,
            "{key:?}: {value} vs {expected}"
        );
    }
    for p in [4, 5] {
        for j in 0..6 {
            let present = reduced.quartic_terms().any(|(key, _)| {
                let mut want = [p, p, j, j];
                want.sort_unstable();
                key == want
            });
            assert!(present, "φ_{p}{p}{j}{j} missing");
        }
    }
    // A spectator-only constant typed non-zero is not reached.
    assert!(complete.cubic(2, 2, 3).abs() > 1.0);
    assert_eq!(reduced.cubic(2, 2, 3).to_bits(), 0.0_f64.to_bits());
    assert!(parted.assembled.undetermined_cubic > 0);
    // The plan the workflow would schedule is the one evaluated.
    let scheduled = parted.partition.plan(force_field::DEFAULT_STEP).unwrap();
    assert_eq!(scheduled.evaluations(), parted.assembled.field.evaluations);
}

/// A plan with only some three-mode corners reports the four-distinct
/// quartic constants and three-distinct dipole derivatives it still lacks,
/// rather than none: one triple of six modes reaches three of the fifteen
/// `φ_ijkl` and one of the twenty `μ_ijk`.
#[test]
fn a_partial_set_of_triples_counts_what_it_does_not_reach() {
    let ctx = Ctx::new();
    let s = setup();
    let singles: Vec<usize> = (0..6).collect();
    let mut pairs = Vec::new();
    for i in 0..6 {
        for j in (i + 1)..6 {
            pairs.push([i, j]);
        }
    }
    let plan = Plan::new(6, force_field::DEFAULT_STEP, &singles, &pairs, &[[0, 1, 2]]).unwrap();
    let opened =
        displacements::run(&ctx, &s.mol, &s.modes, &serial(), &plan, evaluate(&s)).unwrap();
    assert_eq!(opened.field.constants.omitted_four_mode_quartic(), 12);
    assert_eq!(opened.undetermined_quartic, 12);
    assert_eq!(opened.dipole.as_ref().unwrap().omitted_three_distinct(), 19);
}
