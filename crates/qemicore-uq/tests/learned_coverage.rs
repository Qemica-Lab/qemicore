//! Coverage, measured: many seeded replications of train, calibrate, test.
//!
//! The model chemistry is the Morse-against-harmonic diatomic with one thing
//! added: the high level also depends on a coordinate the descriptor does
//! not see (`amplitude·cos θ`, `θ` uniform). That is the commonest way a
//! kernel model is wrong in chemistry, an incomplete descriptor, and it
//! makes the truth a function the kernel cannot represent at any length
//! scale. The records and the fresh test points are drawn independently from
//! one distribution, so they are exchangeable and the guarantee applies.
//!
//! Two versions are used. In the *uniform* one the hidden coordinate matters
//! equally everywhere. In the *localised* one it is a two-valued state (two
//! spin states, say, that the descriptor cannot tell apart) which splits the
//! high level by `±4e-3` Hartree over the last fifth of the range and not at
//! all below it. A stationary kernel, with one noise level for the whole
//! range, is then misspecified in a way its fitted variance cannot absorb.
//!
//! # The tolerance
//!
//! With `n` held-out points and rank `k = ⌈c(n+1)⌉` the coverage of one
//! replication, given its held-out set, is `Beta(k, n+1−k)` with mean
//! `k/(n+1)`. Over `R` replications of `m` fresh points each the standard
//! error of the pooled coverage is `√((v_β + p(1−p)/m)/R)`; `tolerance`
//! returns three of them.
#![allow(clippy::cast_precision_loss, clippy::float_cmp)] // Exact equalities are the point: bits kept, values copied.

mod learned_support;

use learned_support::{Diatomic, SplitMix64, bond_length_contract, domain};
use qemicore_common::ctx::Ctx;
use qemicore_uq::learned::calibrate::{self, Score};
use qemicore_uq::learned::gp::{self, Hyper, Search};
use qemicore_uq::learned::kernel::Kernel;
use qemicore_uq::learned::train::{self, Record, TrainingSet};
use qemicore_uq::learned::{LearnedRung, Verdict};

const RECORDS: usize = 60;
const HELD: usize = 30;
const FRESH: usize = 20;
/// Where the localised hidden state begins to matter, in Bohr: the last
/// fifth of the range.
const ONSET: f64 = 2.68;

/// How the hidden coordinate moves the high level.
#[derive(Clone, Copy)]
enum Hidden {
    /// `2e-3·cos θ` Hartree everywhere, `θ` uniform.
    Uniform,
    /// `±4e-3` Hartree beyond [`ONSET`], either sign equally likely, and
    /// nothing below it.
    Localised,
}

impl Hidden {
    /// A bond length and the correction there, at a random hidden state.
    fn sample(self, rng: &mut SplitMix64) -> (f64, f64) {
        let r = rng.between(1.4, 3.0);
        let theta = rng.between(0.0, std::f64::consts::TAU);
        let shift = match self {
            Self::Uniform => 2e-3 * theta.cos(),
            Self::Localised if r >= ONSET => 4e-3 * theta.cos().signum(),
            Self::Localised => 0.0,
        };
        (r, Diatomic::delta(r) + shift)
    }
}

fn records(rng: &mut SplitMix64, hidden: Hidden) -> TrainingSet {
    TrainingSet {
        domain: domain(),
        descriptor: bond_length_contract(),
        records: (0..RECORDS)
            .map(|index| {
                let (r, delta) = hidden.sample(rng);
                Record {
                    id: format!("r{index}"),
                    features: vec![r],
                    low: Diatomic::low(r),
                    high: Diatomic::low(r) + delta,
                    gradients: None,
                    elements: vec![1, 9],
                    atoms: 2,
                }
            })
            .collect(),
    }
}

/// Three standard errors of a pooled coverage; see the file documentation.
fn tolerance(level: f64, replications: usize) -> f64 {
    let n = HELD as f64;
    let k = (level * (n + 1.0)).ceil();
    let (a, b) = (k, n + 1.0 - k);
    let beta = a * b / ((a + b) * (a + b) * (a + b + 1.0));
    let p = k / (n + 1.0);
    3.0 * ((beta + p * (1.0 - p) / FRESH as f64) / replications as f64).sqrt()
}

/// What was counted over the fresh points of every replication.
#[derive(Default)]
struct Tally {
    points: usize,
    covered: usize,
    kept: usize,
    kept_and_covered: usize,
    within_two_sigma: usize,
    half_width: f64,
    /// Fresh points beyond [`ONSET`], and those of them the interval covers.
    beyond: usize,
    beyond_covered: usize,
    /// The model's two-sigma coverage in each replication.
    raw: Vec<f64>,
}

impl Tally {
    fn rate(&self, count: usize) -> f64 {
        count as f64 / self.points as f64
    }
}

fn replicate(replications: usize, hidden: Hidden, settings: &train::Settings, seed: u64) -> Tally {
    let ctx = Ctx::new();
    let mut tally = Tally::default();
    for replication in 0..replications {
        let mut rng = SplitMix64(seed + replication as u64);
        let rung: LearnedRung =
            train::run(&ctx, &records(&mut rng, hidden), settings).expect("rung");
        let model = rung.model();
        assert_eq!(model.calibration.held_out.len(), HELD);
        let before = tally.within_two_sigma;
        for _ in 0..FRESH {
            let (r, reference) = hidden.sample(&mut rng);
            // The marginal statement is about every fresh point, kept or not,
            // so the interval is formed from the fit and the calibration
            // directly, as the rung would form it.
            let prediction = model.fit.predict(&[r]).expect("predict");
            let centre = model
                .calibration
                .centre(prediction.mean, prediction.deviation);
            let half_width = model.calibration.half_width(prediction.deviation);
            let covered = (centre - reference).abs() <= half_width;
            tally.points += 1;
            tally.covered += usize::from(covered);
            tally.half_width += half_width;
            tally.beyond += usize::from(r >= ONSET);
            tally.beyond_covered += usize::from(r >= ONSET && covered);
            tally.within_two_sigma +=
                usize::from((prediction.mean - reference).abs() <= 2.0 * prediction.deviation);
            match rung.predict(&[r]).expect("verdict") {
                Verdict::Eligible(correction) => {
                    assert_eq!(correction.half_width.to_bits(), half_width.to_bits());
                    assert_eq!(correction.correction.to_bits(), centre.to_bits());
                    tally.kept += 1;
                    tally.kept_and_covered += usize::from(covered);
                }
                Verdict::Dropped(_) => {}
            }
        }
        tally
            .raw
            .push((tally.within_two_sigma - before) as f64 / FRESH as f64);
    }
    tally
}

/// A stationary kernel with fixed hyperparameters: one length scale and one
/// noise-to-signal ratio for the whole range.
fn misspecified(score: Score) -> train::Settings {
    train::Settings {
        gp: gp::Settings {
            kernel: Kernel::Matern52,
            hyper: Hyper::Fixed {
                length_scale: 1.0,
                nugget: 1e-4,
            },
        },
        calibrate: calibrate::Settings {
            coverage: 0.90,
            keep: 0.95,
            score,
        },
        held_out_fraction: 0.5,
        seed: 0,
        gradients: false,
        exchange: true,
    }
}

/// The conformal interval covers at its nominal level on fresh points, the
/// envelope keeps them at its own, and both together hold at the union
/// bound.
#[test]
fn the_conformal_interval_covers_at_its_nominal_level() {
    let replications = 200;
    let tally = replicate(
        replications,
        Hidden::Uniform,
        &misspecified(Score::Absolute),
        10_000,
    );
    let coverage = tally.rate(tally.covered);
    let kept = tally.rate(tally.kept);
    let joint = tally.rate(tally.kept_and_covered);
    println!(
        "uniform hidden coordinate, absolute score, {} fresh points: coverage {coverage:.4} \
         (nominal 0.90, exact 28/31 = 0.9032), kept {kept:.4} (nominal 0.95, exact 30/31 = \
         0.9677), kept and covered {joint:.4} (bound 0.85), model two-sigma coverage {:.4} \
         (Gaussian 0.9545), mean half-width {:.3e} Ha",
        tally.points,
        tally.rate(tally.within_two_sigma),
        tally.half_width / tally.points as f64
    );
    assert_eq!(tally.points, replications * FRESH);
    let slack = tolerance(0.90, replications);
    assert!(
        coverage >= 0.90 - slack,
        "coverage {coverage} below 0.90 - {slack}"
    );
    // Not conservative either: the level is the exact rank, 28 of 31.
    assert!(
        coverage <= 28.0 / 31.0 + slack,
        "coverage {coverage} is slack"
    );
    let keep_slack = tolerance(0.95, replications);
    assert!(kept >= 0.95 - keep_slack, "kept {kept}");
    assert!(kept <= 30.0 / 31.0 + keep_slack, "kept {kept} is slack");
    assert!(joint >= 0.85 - slack, "kept and covered {joint}");
}

/// Why the conformal layer exists. Under the localised hidden state the
/// stationary kernel is misspecified, and the model's own two-sigma
/// interval, nominally 95.45%, under-covers: 91.7% measured, more than
/// eight standard errors of its replication-to-replication scatter below
/// its claim. The conformal interval on the same fits covers at its level.
///
/// The deficit is a few points and not a collapse, for a reason worth
/// stating: the signal variance is the maximum-likelihood one, which scales
/// the model's variance to the size of its own errors. Under the *uniform*
/// hidden coordinate that is enough, and the model's interval over-covers
/// (98%). What the fitted variance cannot do is put the width where the
/// errors are, and nothing bounds how far below its claim it may fall.
///
/// What the conformal interval does **not** do is measured here too: its
/// coverage is marginal. Beyond the onset, where the errors are, it covers
/// 57% of the time, and below the onset always. The guarantee is about the
/// average over the population and about no part of it.
#[test]
fn the_model_variance_under_covers_where_the_conformal_interval_does_not() {
    let replications = 200;
    let tally = replicate(
        replications,
        Hidden::Localised,
        &misspecified(Score::Absolute),
        40_000,
    );
    let coverage = tally.rate(tally.covered);
    let raw = tally.rate(tally.within_two_sigma);
    let scatter = (tally.raw.iter().map(|x| (x - raw) * (x - raw)).sum::<f64>()
        / (replications * (replications - 1)) as f64)
        .sqrt();
    println!(
        "localised hidden state, {} fresh points: conformal coverage {coverage:.4} (nominal \
         0.90), model two-sigma coverage {raw:.4} +- {scatter:.4} (Gaussian 0.9545); \
         conformal coverage beyond the onset {:.4} on {} points; mean half-width {:.3e} Ha",
        tally.points,
        tally.beyond_covered as f64 / tally.beyond as f64,
        tally.beyond,
        tally.half_width / tally.points as f64
    );
    let slack = tolerance(0.90, replications);
    assert!(
        coverage >= 0.90 - slack,
        "coverage {coverage} below 0.90 - {slack}"
    );
    assert!(
        raw + 3.0 * scatter < 0.9545,
        "the misspecified model's two-sigma interval covered {raw} +- {scatter}; it was \
         expected to fall short of 0.9545"
    );
    let beyond = tally.beyond_covered as f64 / tally.beyond as f64;
    assert!(
        beyond < 0.80,
        "conformal coverage beyond the onset was {beyond}: the documented limit, that the \
         guarantee is marginal, no longer shows on this problem"
    );
}

/// The normalised score has the same marginal guarantee.
#[test]
fn the_normalised_score_covers_at_its_nominal_level() {
    let replications = 200;
    for (hidden, seed) in [(Hidden::Uniform, 20_000), (Hidden::Localised, 50_000)] {
        let tally = replicate(replications, hidden, &misspecified(Score::Normalised), seed);
        let coverage = tally.rate(tally.covered);
        println!(
            "normalised score, {} fresh points: coverage {coverage:.4}, mean half-width \
             {:.3e} Ha, coverage beyond the onset {:.4}",
            tally.points,
            tally.half_width / tally.points as f64,
            tally.beyond_covered as f64 / tally.beyond as f64
        );
        let slack = tolerance(0.90, replications);
        assert!(
            coverage >= 0.90 - slack,
            "coverage {coverage} below 0.90 - {slack}"
        );
    }
}

/// The default path, hyperparameters by maximum likelihood, at a second
/// level. Fewer replications, since each one searches; the tolerance widens
/// accordingly.
#[test]
fn the_default_search_covers_at_another_level() {
    let replications = 60;
    let mut settings = misspecified(Score::Absolute);
    settings.gp.hyper = Hyper::MaximumLikelihood(Search {
        grid: (5, 4),
        rounds: 3,
        ..Search::default()
    });
    settings.calibrate.coverage = 0.80;
    let tally = replicate(replications, Hidden::Uniform, &settings, 30_000);
    let coverage = tally.rate(tally.covered);
    println!(
        "searched hyperparameters, {} fresh points: coverage {coverage:.4} (nominal 0.80, \
         exact 25/31 = 0.8065), model two-sigma coverage {:.4}",
        tally.points,
        tally.rate(tally.within_two_sigma)
    );
    let slack = tolerance(0.80, replications);
    assert!(
        coverage >= 0.80 - slack,
        "coverage {coverage} below 0.80 - {slack}"
    );
    assert!(
        coverage <= 25.0 / 31.0 + slack,
        "coverage {coverage} is slack"
    );
}
