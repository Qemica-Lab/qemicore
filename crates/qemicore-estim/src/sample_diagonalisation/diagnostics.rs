//! What a set of samples was worth to a sample-based diagonalisation.
//!
//! The energy [`super::run`] returns is a variational upper bound with no
//! stated distance to the ground energy, and nothing in it says whether
//! the samples were a good way to choose the determinants. The quantities
//! here are the ones the criticism of the method asks for (Reinholdt et
//! al. 2025), computed from the counts and from classical calculations
//! this workspace owns:
//!
//! - **How many determinants, and how fast they were arriving.** The
//!   distinct determinants with the sector's electron counts, the fraction
//!   of the sector they are, and the *discovery curve*: the expected number
//!   of distinct determinants in `n` of the shots, drawn without
//!   replacement, and the expected number of new ones the next shot brings.
//!   Both are closed forms of the counts (the rarefaction curve of a
//!   histogram), so no draw is involved. At the full sample the rate is the
//!   Good–Turing estimate: the fraction of shots whose determinant was seen
//!   exactly once.
//! - **Energy against dimension.** The Hamiltonian diagonalised in the
//!   space of the `k` most frequent determinants, `k` doubling up to all of
//!   them, each space built the way the run built its batches.
//! - **A classical selection at the same dimension.** Heat-bath selected CI
//!   from the Aufbau determinant, its threshold lowered until it holds at
//!   least as many determinants as the best batch, truncated to exactly
//!   that many by amplitude and diagonalised again. Its energy beside the
//!   sampled one says whether sampling chose determinants better than a
//!   laptop does.
//! - **Coverage of a reference**, when the caller has one: the weight of
//!   the reference state on the sampled determinants and on the best
//!   batch's space, and the total-variation distance between the sample's
//!   distribution and the reference's.
//! - **Where the samples came from.** The caller declares it
//!   ([`Origin`]), and the statement says what follows: samples of a
//!   classically held state or of an evolution simulated here were produced
//!   classically, and imported counts are of unknown origin.
//!
//! Nothing here changes the result of the run it describes.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_corr::sci;

use super::{
    Options, Output, Selection, check, invalid, no_outcome_in_sector, round_pool, selected_space,
    sorted_counts,
};

/// The first heat-bath threshold tried, in Hartree.
const FIRST_EPSILON: f64 = 0.1;

/// The factor the threshold falls by from one attempt to the next.
const EPSILON_STEP: f64 = 0.25;

/// Heat-bath attempts before the comparison settles for the space it has:
/// the last threshold is `0.1 · 4⁻¹³ ≈ 1.5e-9` Hartree.
const EPSILON_ATTEMPTS: usize = 14;

/// Where a set of counts came from, as the caller declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// Drawn from a state held classically as a vector: Hartree–Fock, a
    /// configuration-interaction or matrix-product state.
    ClassicalState,
    /// Drawn from time-evolved states simulated exactly in this program
    /// ([`super::sample_time_evolution`]).
    SimulatedEvolution,
    /// Supplied from outside ([`super::import_counts`], or counts given
    /// with a request): hardware, or another simulator.
    Imported,
}

/// A state to measure the samples against, in the convention of
/// `qemicore_corr::casci`.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// Its determinants, each once.
    pub determinants: &'a [u64],
    /// Their amplitudes; any nonzero norm.
    pub coefficients: &'a [f64],
}

/// What [`diagnose`] is told beyond the run itself.
#[derive(Debug, Clone, Copy)]
pub struct DiagnosticOptions<'a> {
    /// Where the counts came from.
    pub origin: Origin,
    /// The selection the run used.
    pub selection: Selection,
    /// Whether to run the classical selection at equal dimension.
    pub classical: bool,
    /// A reference state, when there is one.
    pub reference: Option<Reference<'a>>,
}

/// One point of the discovery curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Discovery {
    /// Shots `n`, of those with the sector's electron counts.
    pub shots: u64,
    /// Expected distinct determinants in `n` shots drawn without
    /// replacement from the counts.
    pub expected_distinct: f64,
    /// Expected new determinants in one more shot: for `n` below the
    /// sample, the exact expectation over the counts; at the full sample,
    /// the Good–Turing estimate.
    pub new_per_shot: f64,
}

/// One rung of the energy ladder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rung {
    /// Most frequent determinants taken.
    pub determinants: usize,
    /// Determinants of the space built from them.
    pub dimension: usize,
    /// Its lowest energy, core energy included.
    pub energy: f64,
}

/// A classical selection at the dimension of the best batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassicalComparison {
    /// Determinants of the classical space: those of the best batch, or
    /// fewer when the selection closed on a smaller space.
    pub dimension: usize,
    /// Its lowest energy, core energy included.
    pub energy: f64,
    /// The heat-bath threshold that produced the selection, in Hartree.
    pub epsilon: f64,
    /// Determinants the selection held before it was truncated.
    pub selected: usize,
    /// Whether the selection is the whole sector.
    pub complete: bool,
    /// Determinants of the best batch.
    pub sampled_dimension: usize,
    /// The energy of the best batch.
    pub sampled_energy: f64,
    /// `sampled_energy − energy`: positive when the classical selection is
    /// lower.
    pub difference: f64,
}

/// The classical comparison, or why there is none.
#[derive(Debug, Clone, PartialEq)]
pub enum Classical {
    /// It ran.
    Compared(ClassicalComparison),
    /// It was not asked for.
    NotRequested,
    /// The selected-CI calculation refused; its message.
    Refused(String),
}

/// How much of a reference state the samples hold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coverage {
    /// Weight of the reference on the distinct sampled determinants.
    pub sampled_weight: f64,
    /// Weight of the reference on the space of the best batch.
    pub space_weight: f64,
    /// `½ Σ |p_sample − p_reference|` over determinants: zero when the
    /// sample's distribution is the reference's, one when they share no
    /// determinant.
    pub total_variation: f64,
}

/// The diagnostics of one run.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostics {
    /// Shots in the counts.
    pub shots: u64,
    /// Shots whose outcome has the sector's electron counts.
    pub valid_shots: u64,
    /// Distinct outcomes.
    pub distinct_outcomes: usize,
    /// Distinct outcomes with the sector's electron counts: the unique
    /// configurations sampled.
    pub distinct_valid: usize,
    /// Determinants in the sector.
    pub sector_dimension: u128,
    /// `distinct_valid / sector_dimension`.
    pub sector_fraction: f64,
    /// Valid determinants seen exactly once.
    pub singletons: usize,
    /// The Good–Turing estimate of the probability that one more shot
    /// returns a determinant not yet seen: `singletons / valid_shots`.
    pub unseen_probability: f64,
    /// The discovery curve, at doubling shot counts and at the full sample.
    pub discovery: Vec<Discovery>,
    /// Energy against dimension, at doubling numbers of the most frequent
    /// determinants and at all of them; shorter when a space would pass
    /// the run's determinant ceiling.
    pub ladder: Vec<Rung>,
    /// The classical selection at equal dimension.
    pub classical: Classical,
    /// Coverage of the reference, when one was given.
    pub reference: Option<Coverage>,
    /// Where the counts came from, as declared.
    pub origin: Origin,
    /// Whether the distribution was produced classically: `Some(true)` for
    /// a classically held state or a simulated evolution, `None` when the
    /// counts were imported and this program cannot tell.
    pub classically_produced: Option<bool>,
    /// The same in a sentence, with the classical comparison.
    pub statement: String,
}

/// `ln Γ(x)` for `x > 0`: Stirling's series above 15, reached by the
/// recurrence from below.
fn ln_gamma(x: f64) -> f64 {
    let mut shift = 0.0;
    let mut y = x;
    while y < 15.0 {
        shift += y.ln();
        y += 1.0;
    }
    let inverse = 1.0 / y;
    let square = inverse * inverse;
    let series =
        inverse * (1.0 / 12.0 - square * (1.0 / 360.0 - square * (1.0 / 1260.0 - square / 1680.0)));
    (y - 0.5) * y.ln() - y + 0.5 * (2.0 * std::f64::consts::PI).ln() + series - shift
}

/// The probability that a determinant seen `count` times among `total`
/// shots is absent from `drawn` of them taken without replacement:
/// `C(total − count, drawn) / C(total, drawn)`.
fn absent(count: u64, total: u64, drawn: u64) -> f64 {
    if total - drawn < count {
        return 0.0;
    }
    if count <= 64 {
        let mut ratio = 1.0;
        for j in 0..count {
            ratio *= (total - drawn - j) as f64 / (total - j) as f64;
        }
        return ratio;
    }
    let (n, c, k) = (total as f64, count as f64, drawn as f64);
    (ln_gamma(n - c + 1.0) - ln_gamma(n - c - k + 1.0) - ln_gamma(n + 1.0) + ln_gamma(n - k + 1.0))
        .exp()
}

/// The discovery curve of the valid determinants `pool`.
fn discovery(pool: &[(u64, u64)], total: u64, unseen: f64) -> Vec<Discovery> {
    let mut points = Vec::new();
    let mut n = 1_u64;
    while n < total {
        points.push(n);
        n = n.saturating_mul(2);
    }
    points.push(total);
    points
        .into_iter()
        .map(|shots| {
            let (mut expected, mut rate) = (0.0, 0.0);
            for &(_, count) in pool {
                let missing = absent(count, total, shots);
                expected += 1.0 - missing;
                if shots < total {
                    rate += missing * count as f64 / (total - shots) as f64;
                }
            }
            Discovery {
                shots,
                expected_distinct: expected,
                new_per_shot: if shots < total { rate } else { unseen },
            }
        })
        .collect()
}

/// Energy against dimension over the most frequent determinants.
fn ladder(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    pool: &[(u64, u64)],
    options: &Options,
    selection: Selection,
) -> Result<Vec<Rung>> {
    let mut ranked = pool.to_vec();
    ranked.sort_unstable_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));
    let mut sizes = Vec::new();
    let mut k = 1;
    while k < ranked.len() {
        sizes.push(k);
        k *= 2;
    }
    sizes.push(ranked.len());
    let mut rungs = Vec::with_capacity(sizes.len());
    for taken in sizes {
        ctx.check_cancelled()?;
        let mut drawn: Vec<u64> = ranked[..taken].iter().map(|&(state, _)| state).collect();
        drawn.sort_unstable();
        let (determinants, _, _) = selected_space(&drawn, options.spin_symmetrise, selection);
        if determinants.len() > options.space.max_determinants {
            break;
        }
        let found = sci::diagonalise_space(ctx, h, sector, &determinants, &options.space)?;
        rungs.push(Rung {
            determinants: taken,
            dimension: determinants.len(),
            energy: found.energy,
        });
    }
    Ok(rungs)
}

/// Heat-bath selected CI truncated to `target` determinants.
fn classical(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    output: &Output,
    options: &Options,
) -> Result<Classical> {
    let target = output.state.determinants.len();
    let ceiling = usize::try_from(output.sector_dimension)
        .unwrap_or(usize::MAX)
        .min(sci::MAX_SELECTED);
    let mut epsilon = FIRST_EPSILON;
    let mut best: Option<(sci::SciResult, f64)> = None;
    for _ in 0..EPSILON_ATTEMPTS {
        ctx.check_cancelled()?;
        let settings = sci::Settings {
            epsilon_variational: epsilon,
            // Only the variational space is wanted: every term of the
            // perturbative sum is screened out.
            epsilon_perturbative: f64::MAX,
            max_determinants: ceiling,
            residual_tolerance: options.space.residual_tolerance,
            max_solver_iterations: options.space.max_solver_iterations,
            ..sci::Settings::default()
        };
        match sci::run(ctx, h, sector, &[], &settings) {
            Ok(result) => {
                let enough = result.determinants.len() >= target || result.complete;
                best = Some((result, epsilon));
                if enough {
                    break;
                }
            }
            Err(error @ QError::Cancelled { .. }) => return Err(error),
            Err(error) => {
                if best.is_none() {
                    return Ok(Classical::Refused(error.to_string()));
                }
                break;
            }
        }
        epsilon *= EPSILON_STEP;
    }
    let Some((result, epsilon)) = best else {
        return Ok(Classical::Refused(
            "no heat-bath selection was attempted".into(),
        ));
    };
    let mut order: Vec<usize> = (0..result.determinants.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        result.coefficients[b]
            .abs()
            .total_cmp(&result.coefficients[a].abs())
            .then(result.determinants[a].cmp(&result.determinants[b]))
    });
    let mut kept: Vec<u64> = order
        .into_iter()
        .take(target)
        .map(|i| result.determinants[i])
        .collect();
    kept.sort_unstable();
    let found = match sci::diagonalise_space(ctx, h, sector, &kept, &options.space) {
        Ok(found) => found,
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => return Ok(Classical::Refused(error.to_string())),
    };
    Ok(Classical::Compared(ClassicalComparison {
        dimension: kept.len(),
        energy: found.energy,
        epsilon,
        selected: result.determinants.len(),
        complete: result.complete,
        sampled_dimension: target,
        sampled_energy: output.solution.energy,
        difference: output.solution.energy - found.energy,
    }))
}

/// The coverage of `reference` by the valid determinants `pool` and by the
/// space `best`, both ascending.
fn coverage(
    reference: Reference<'_>,
    pool: &[(u64, u64)],
    valid_shots: u64,
    best: &[u64],
    orbitals: usize,
    sector: Sector,
) -> Result<Coverage> {
    let refuse = |message: String| {
        invalid(
            "estim.sample_diagonalisation.diagnostics.reference",
            message,
        )
    };
    if reference.determinants.len() != reference.coefficients.len() {
        return Err(refuse(format!(
            "{} determinants and {} amplitudes",
            reference.determinants.len(),
            reference.coefficients.len()
        )));
    }
    let mut entries: Vec<(u64, f64)> = reference
        .determinants
        .iter()
        .copied()
        .zip(reference.coefficients.iter().map(|c| c * c))
        .collect();
    entries.sort_unstable_by_key(|&(state, _)| state);
    let norm: f64 = entries.iter().map(|&(_, w)| w).sum();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(refuse(format!("the squared norm is {norm}")));
    }
    let width = 2 * orbitals;
    for (index, &(state, _)) in entries.iter().enumerate() {
        if (width < 64 && state >> width != 0) || !super::in_sector(state, sector) {
            return Err(refuse(format!(
                "{state:#b} is not a determinant of the sector"
            )));
        }
        if index > 0 && entries[index - 1].0 == state {
            return Err(refuse(format!("determinant {state:#b} is listed twice")));
        }
    }
    let (mut sampled_weight, mut space_weight, mut variation) = (0.0, 0.0, 0.0);
    let mut matched = 0_u64;
    for &(state, weight) in &entries {
        let weight = weight / norm;
        if best.binary_search(&state).is_ok() {
            space_weight += weight;
        }
        match pool.binary_search_by_key(&state, |&(s, _)| s) {
            Ok(at) => {
                sampled_weight += weight;
                matched += pool[at].1;
                variation += (pool[at].1 as f64 / valid_shots as f64 - weight).abs();
            }
            Err(_) => variation += weight,
        }
    }
    // Sampled determinants the reference does not hold at all.
    variation += (valid_shots - matched) as f64 / valid_shots as f64;
    Ok(Coverage {
        sampled_weight,
        space_weight,
        total_variation: 0.5 * variation,
    })
}

/// The statement of where the distribution came from and how the sampled
/// space compares with a classical one.
fn statement(origin: Origin, classical: &Classical, unseen: f64) -> String {
    let mut text = String::from(match origin {
        Origin::ClassicalState => {
            "The samples were drawn from a state this program held classically as a vector, so \
             the distribution was produced classically and the calculation is circular: it \
             tests the diagonalisation, not a quantum sampler."
        }
        Origin::SimulatedEvolution => {
            "The samples were drawn from time-evolved states simulated exactly on a classical \
             computer, so at this size the distribution was produced classically; on hardware \
             the evolution is a product formula under noise, which this run does not model."
        }
        Origin::Imported => {
            "The counts were supplied from outside; this program cannot tell how they were \
             produced or whether a classical computer could have produced them."
        }
    });
    match classical {
        Classical::Compared(c) => {
            let verdict = if c.difference > 1e-9 {
                "the classical selection is lower"
            } else if c.difference < -1e-9 {
                "the sampled space is lower"
            } else {
                "the two agree"
            };
            let _ = write!(
                text,
                " Heat-bath selected CI truncated to {} determinants gives {:.10} Eh against \
                 {:.10} Eh from the sampled space of {} determinants: {verdict} (difference \
                 {:.3e} Eh).",
                c.dimension, c.energy, c.sampled_energy, c.sampled_dimension, c.difference
            );
        }
        Classical::NotRequested => {
            text.push_str(" No classical selection was run beside it.");
        }
        Classical::Refused(reason) => {
            let _ = write!(
                text,
                " The classical selection at equal dimension was refused: {reason}"
            );
        }
    }
    let _ = write!(
        text,
        " An estimated {unseen:.3e} of further shots would return a determinant not yet seen."
    );
    text
}

/// The diagnostics of the run that produced `output` from `counts` with
/// `options` (module docs).
///
/// # Errors
/// The refusals of [`super::run`] for the counts and the options; a
/// reference whose lists differ in length, whose norm is zero or
/// nonfinite, or that holds a determinant outside the sector or twice
/// ([`QError::InvalidInput`], field
/// `estim.sample_diagonalisation.diagnostics.reference`); the refusals of
/// `qemicore_corr::sci::diagonalise_space` on a rung of the ladder;
/// cancellation. A classical selection that refuses is reported in
/// [`Diagnostics::classical`], not raised.
pub fn diagnose(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    counts: &[(u64, u64)],
    output: &Output,
    options: &Options,
    settings: &DiagnosticOptions<'_>,
) -> Result<Diagnostics> {
    let ctx = ctx.child("estim/sample_diagonalisation/diagnostics");
    ctx.check_cancelled()?;
    let n = check(h, sector, counts, options)?;
    let (sorted, shots) = sorted_counts(counts)?;
    let (pool, valid_shots, _) = round_pool(&sorted, n, sector, None, options.seed, 1);
    if pool.is_empty() {
        return Err(no_outcome_in_sector(sector));
    }
    let singletons = pool.iter().filter(|&&(_, count)| count == 1).count();
    let unseen_probability = singletons as f64 / valid_shots as f64;
    let rungs = ladder(&ctx, h, sector, &pool, options, settings.selection)?;
    let classical = if settings.classical {
        classical(&ctx, h, sector, output, options)?
    } else {
        Classical::NotRequested
    };
    let reference = settings
        .reference
        .map(|reference| {
            coverage(
                reference,
                &pool,
                valid_shots,
                &output.state.determinants,
                n,
                sector,
            )
        })
        .transpose()?;
    let statement = statement(settings.origin, &classical, unseen_probability);
    Ok(Diagnostics {
        shots,
        valid_shots,
        distinct_outcomes: sorted.len(),
        distinct_valid: pool.len(),
        sector_dimension: output.sector_dimension,
        sector_fraction: pool.len() as f64 / output.sector_dimension as f64,
        singletons,
        unseen_probability,
        discovery: discovery(&pool, valid_shots, unseen_probability),
        ladder: rungs,
        classical,
        reference,
        origin: settings.origin,
        classically_produced: match settings.origin {
            Origin::ClassicalState | Origin::SimulatedEvolution => Some(true),
            Origin::Imported => None,
        },
        statement,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_gamma_function_is_the_log_of_factorials() {
        let mut factorial = 1.0_f64;
        for n in 1..40_u32 {
            factorial *= f64::from(n);
            let got = ln_gamma(f64::from(n) + 1.0);
            assert!(
                (got - factorial.ln()).abs() < 1e-12 * factorial.ln().max(1.0),
                "{n}"
            );
        }
        // Γ(1/2) = √π.
        assert!((ln_gamma(0.5) - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-13);
    }

    #[test]
    fn absence_is_hypergeometric_by_both_routes() {
        // C(7, 3) / C(10, 3) = 35 / 120.
        assert!((absent(3, 10, 3) - 35.0 / 120.0).abs() < 1e-15);
        assert!(absent(8, 10, 3).abs() < f64::MIN_POSITIVE);
        // The product and the log-gamma route agree where both apply.
        let (total, drawn) = (5_000_u64, 700_u64);
        for count in [1_u64, 20, 64] {
            let product = absent(count, total, drawn);
            let (n, c, k) = (total as f64, count as f64, drawn as f64);
            let logs = (ln_gamma(n - c + 1.0) - ln_gamma(n - c - k + 1.0) - ln_gamma(n + 1.0)
                + ln_gamma(n - k + 1.0))
            .exp();
            assert!((product - logs).abs() < 1e-9 * product, "{count}");
        }
    }

    #[test]
    fn the_discovery_curve_ends_at_every_determinant() {
        let pool = [(1_u64, 5_u64), (2, 1), (4, 1), (8, 3)];
        let curve = discovery(&pool, 10, 0.2);
        assert_eq!(curve.last().unwrap().shots, 10);
        assert!((curve.last().unwrap().expected_distinct - 4.0).abs() < 1e-12);
        assert!((curve.last().unwrap().new_per_shot - 0.2).abs() < f64::EPSILON);
        // One shot shows one determinant; the second is new unless it
        // repeats the first: 1 − Σ c(c − 1) / (N(N − 1)).
        assert!((curve[0].expected_distinct - 1.0).abs() < 1e-12);
        let repeat = (5.0 * 4.0 + 3.0 * 2.0) / 90.0;
        assert!((curve[0].new_per_shot - (1.0 - repeat)).abs() < 1e-12);
        assert!(
            curve
                .windows(2)
                .all(|w| w[0].expected_distinct < w[1].expected_distinct)
        );
    }
}
