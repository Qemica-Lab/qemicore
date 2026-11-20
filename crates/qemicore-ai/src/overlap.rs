//! A learned ground-state overlap estimate with a conformal interval
//! (`OverlapEstimator`).
//!
//! # What it answers, and what it may not touch
//!
//! [`qemicore_stateprep::overlap::run`] reports what is *known* about a trial
//! state's overlap `p₀` with the ground state: its energy and variance
//! exactly, `p₀` itself when the sector is small enough to diagonalise, and
//! rigorous lower bounds when the caller supplies spectral bounds. When none
//! of those exists it reports no figure, and phase estimation has no
//! repetition count. This estimator fills only that gap: an **estimate** of
//! `p₀`, labelled as one, from features the default analysis has already
//! computed. The never-worse check of
//! [`qemicore_stateprep::overlap::estimator`] refuses a proposal that
//! touches an exact figure or a bound, so an exact or bounded report passes
//! through unchanged.
//!
//! # The model
//!
//! A Gaussian process ([`crate::model`]) regresses `−ln p₀` on five
//! features of the system and the trial state:
//!
//! 1. `ln D`, the logarithm of the particle sector's dimension;
//! 2. `σ/w`, the trial state's energy standard deviation over the spectral
//!    width of the one-body matrix;
//! 3. `σ/g`, the same over the one-body gap at the trial's filling (the gap
//!    between the highest occupied and lowest unoccupied one-body levels),
//!    capped at [`GAP_RATIO_CAP`];
//! 4. the filling, electrons over spin orbitals;
//! 5. `‖(pq|rs)‖_F/(√n·w)`, the interaction strength: the Frobenius norm of
//!    the two-body tensor is invariant under orbital rotations, so it does
//!    not depend on the basis the trial is written in.
//!
//! The interval is split-conformal on held-out families in `−ln p₀`, so the
//! reported `[lower, upper]` on `p₀` is its image under `exp(−·)`, clipped to
//! `[0, 1]`. [`LearnedOverlap::predict`] returns the estimate with that
//! interval, and the report the trait returns carries both: the point
//! estimate in [`Report::estimate`] and the interval in
//! [`Report::estimate_interval`], so the decision record keeps the interval
//! the never-worse check accepted (it refuses one that is not a probability
//! interval around the estimate).
//!
//! # Training
//!
//! [`train`] computes exact overlaps with this engine's own sector
//! diagonalisation on Hubbard chains (open, four and six sites; periodic,
//! six sites) at half filling over a range of `U/t`, from a Néel
//! determinant and from the free-fermion determinant, and on linear H4 in
//! STO-3G at several spacings from its RHF determinant.
//!
//! # What is not here
//!
//! - **A guarantee.** The interval's coverage is marginal over held-out
//!   models drawn as the training ones were; a query from another family
//!   of Hamiltonians is outside the envelope or, worse, inside it by
//!   accident. The card says what was measured.
//! - **Multi-determinant trials.** Every training trial is one
//!   determinant; a trial of several determinants is refused.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::model_card::ModelCard;
use qemicore_common::provenance::record::{ProviderIdentity, ProviderKind, Recorded};
use qemicore_common::{QError, Result};
use qemicore_corr::active::{self as rules, ActiveSpace};
use qemicore_ints::{Derivative, EriArray, IntegralEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::rhf;
use qemicore_stateprep::exact::sector_dimension;
use qemicore_stateprep::overlap::estimator::{self, DETERMINISTIC_ID, OverlapEstimator};
use qemicore_stateprep::overlap::{self, Kind, Options, Report, Trial, repetitions};
use qemicore_stateprep::{Expansion, System};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use serde::{Deserialize, Serialize};

use crate::model::{self, CardText, Domain, Example, Regressor, Settings};

/// Schema of the weights file.
pub const SCHEMA: &str = "qemicore.ai.overlap/1";
/// Versioned model identifier.
pub const MODEL_ID: &str = "qemicore.ai.overlap.gp/1";
/// Provider id.
pub const PROVIDER_ID: &str = "qemicore.ai.overlap.gp";
/// Cap on the variance-over-gap feature.
pub const GAP_RATIO_CAP: f64 = 50.0;
/// Interaction strengths of the Hubbard training models, in units of `t`.
pub const TRAINING_U: [f64; 9] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
/// Atom spacings of the H4 training chains, bohr.
pub const TRAINING_SPACING: [f64; 6] = [1.4, 1.7, 2.0, 2.4, 2.8, 3.2];

/// The committed weights.
pub const COMMITTED: &str = include_str!("../models/overlap.json");

/// An out-of-distribution probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    /// What was probed.
    pub id: String,
    /// The envelope statistic.
    pub statistic: f64,
    /// Whether the estimator refused it.
    pub refused: bool,
    /// The exact overlap, for the record.
    pub exact: Option<f64>,
}

/// The weights file's model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlapModel {
    /// [`MODEL_ID`].
    pub implementation: String,
    /// Training examples: one per (system, trial).
    pub examples: Vec<Example>,
    /// The regressor of `−ln p₀`.
    pub regressor: Regressor,
    /// Systems it should refuse; empty for retrained weights, which were
    /// not probed.
    pub probes: Vec<Probe>,
    /// What the flywheel added; absent for the committed weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retrained: Option<model::Retrained>,
}

/// An estimate with its interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// The point estimate of `p₀`.
    pub estimate: f64,
    /// Lower end of the conformal interval on `p₀`.
    pub lower: f64,
    /// Upper end, at most one.
    pub upper: f64,
    /// Envelope statistic.
    pub statistic: f64,
    /// Envelope threshold.
    pub threshold: f64,
}

/// The learned estimator.
#[derive(Debug, Clone)]
pub struct LearnedOverlap {
    identity: ProviderIdentity,
    card: ModelCard,
    model: OverlapModel,
}

/// The features of `trial` on `system`, from the default analysis `report`.
///
/// # Errors
/// [`qemicore_common::QError::Unsupported`] for a trial of more than one
/// determinant; linear-algebra failures.
pub fn features(
    ctx: &Ctx,
    system: &System,
    _trial: &Trial<'_>,
    report: &Report,
) -> Result<Vec<f64>> {
    if report.determinants != 1 {
        return Err(model::out_of_distribution(format!(
            "a trial of {} determinants; the estimator was trained on single determinants",
            report.determinants
        )));
    }
    let (levels, _) = linalg::eigh(ctx, &system.one_body)?;
    // The Frobenius norm of (pq|rs) is invariant under orbital rotation, so
    // the same Hamiltonian has the same interaction strength in any basis.
    let interaction = system.two_body.iter().map(|v| v * v).sum::<f64>().sqrt();
    features_from(
        &levels,
        interaction,
        (system.alpha, system.beta),
        report.variance,
    )
}

/// The features from the invariants a prepare document records beside an
/// exact overlap (`descriptors`: the one-body levels, ascending, and
/// `‖(pq|rs)‖_F`), the sector and the trial's energy variance: what
/// [`features`] computes from the system itself, operation for operation.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for no levels or a sector they
/// cannot hold.
pub fn features_from(
    levels: &[f64],
    interaction: f64,
    (alpha, beta): (usize, usize),
    variance: f64,
) -> Result<Vec<f64>> {
    let n = levels.len();
    if n == 0 || alpha > n || beta > n {
        return Err(model::invalid(
            "overlap.descriptors",
            format!("{n} one-body levels for {alpha} alpha and {beta} beta electrons"),
        ));
    }
    let width = (levels[n - 1] - levels[0]).max(f64::MIN_POSITIVE);
    let filled = alpha.max(beta);
    let gap = if filled == 0 || filled >= n {
        f64::INFINITY
    } else {
        (levels[filled] - levels[filled - 1]).abs()
    };
    let sigma = variance.max(0.0).sqrt();
    let dimension = sector_dimension(n, alpha, beta) as f64;
    Ok(vec![
        dimension.ln(),
        sigma / width,
        (sigma / gap.max(f64::MIN_POSITIVE)).min(GAP_RATIO_CAP),
        (alpha + beta) as f64 / (2 * n) as f64,
        interaction / ((n as f64).sqrt() * width),
    ])
}

impl OverlapModel {
    /// The estimate at a report's features.
    ///
    /// # Errors
    /// As [`features`]; [`qemicore_common::QError::Unsupported`] outside the
    /// envelope.
    pub fn estimate(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        report: &Report,
    ) -> Result<Estimate> {
        let x = features(ctx, system, trial, report)?;
        let answer = self.regressor.answer(&x)?;
        if !answer.in_distribution() {
            return Err(model::out_of_distribution(format!(
                "the system lies outside the overlap estimator's envelope (statistic {:.4} > \
                 threshold {:.4})",
                answer.statistic, answer.threshold
            )));
        }
        let p = |y: f64| (-y).exp().clamp(0.0, 1.0);
        Ok(Estimate {
            estimate: p(answer.centre),
            lower: p(answer.centre + answer.half_width),
            upper: p(answer.centre - answer.half_width),
            statistic: answer.statistic,
            threshold: answer.threshold,
        })
    }
}

impl LearnedOverlap {
    /// The estimator over the committed weights.
    ///
    /// # Errors
    /// As [`LearnedOverlap::from_json`].
    pub fn committed(ctx: &Ctx) -> Result<Self> {
        Self::from_json(ctx, COMMITTED)
    }

    /// The estimator over a weights file, hash checked and calibration
    /// replayed.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a file that is not a
    /// sealed overlap model or does not replay.
    pub fn from_json(ctx: &Ctx, text: &str) -> Result<Self> {
        let (model, hash): (OverlapModel, String) = model::open(text, SCHEMA)?;
        if model.implementation != MODEL_ID {
            return Err(model::invalid(
                "overlap.implementation",
                format!("{:?} is not {MODEL_ID:?}", model.implementation),
            ));
        }
        model.regressor.replay(ctx)?;
        let card = card(&model, &hash);
        let version = model
            .retrained
            .as_ref()
            .map_or_else(|| "1".to_owned(), |r| r.version.clone());
        Ok(Self {
            identity: ProviderIdentity {
                id: PROVIDER_ID.to_owned(),
                version,
                kind: ProviderKind::Learned,
                model_card: Some(card.reference()?),
            },
            card,
            model,
        })
    }

    /// The model card.
    #[must_use]
    pub fn card(&self) -> &ModelCard {
        &self.card
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &OverlapModel {
        &self.model
    }

    /// The estimate and its interval for `trial`, from the default analysis
    /// without diagonalisation.
    ///
    /// # Errors
    /// The default analysis's failures; as [`OverlapModel::estimate`].
    pub fn predict(&self, ctx: &Ctx, system: &System, trial: &Trial<'_>) -> Result<Estimate> {
        let options = Options {
            exact: false,
            ..Options::default()
        };
        let report = overlap::run(ctx, system, trial, &options)?;
        self.model.estimate(ctx, system, trial, &report)
    }

    /// Run under the never-worse check of
    /// [`qemicore_stateprep::overlap::estimator::recorded`].
    ///
    /// # Errors
    /// As that function.
    pub fn recorded(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        options: &Options,
    ) -> Result<Recorded<Report>> {
        estimator::recorded(ctx, self, system, trial, options)
    }
}

impl OverlapEstimator for LearnedOverlap {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn estimate(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        options: &Options,
    ) -> Result<Report> {
        let mut report = overlap::run(ctx, system, trial, options)?;
        let bounded = [report.eckart_bound, report.variance_bound]
            .into_iter()
            .flatten()
            .any(|b| b > 0.0);
        // An exact figure, a positive bound or the caller's own estimate is
        // what the report is about; a learned estimate adds nothing to it.
        if report.exact.is_some() || bounded || report.estimate.is_some() {
            return Ok(report);
        }
        let estimate = self.model.estimate(ctx, system, trial, &report)?;
        report.estimate = Some(estimate.estimate);
        report.estimate_interval = Some([estimate.lower, estimate.upper]);
        report.qpe = if estimate.estimate > 0.0 {
            Some(repetitions(
                estimate.estimate,
                Kind::Estimate,
                options.confidence,
            )?)
        } else {
            None
        };
        Ok(report)
    }
}

fn card(model: &OverlapModel, hash: &str) -> ModelCard {
    let refused = model.probes.iter().filter(|p| p.refused).count();
    let committed = format!(
        "exact ground-state overlaps from this engine's sector diagonalisation: Hubbard \
         chains (open 4 and 6 sites, periodic 6 sites, half filling, U/t in {TRAINING_U:?}) \
         from Néel and free-fermion determinants, and linear H4/STO-3G at spacings \
         {TRAINING_SPACING:?} bohr from its RHF determinant"
    );
    let (model_id, data) = match &model.retrained {
        None => (MODEL_ID.to_owned(), committed),
        Some(r) => (
            model::retrained_id(PROVIDER_ID, &r.version),
            r.statement(&format!(
                "{committed}; each stored prepare document's exact overlap of a \
                 single-determinant state read as stored, its features from the invariants \
                 the document records"
            )),
        ),
    };
    CardText {
        model_id,
        weights_hash: hash.to_owned(),
        training_data: format!(
            "{data}; {}",
            model::calibration_statement("-ln p0", &model.regressor)
        ),
        validity_domain: vec![
            "single-determinant trial states of real symmetric active-space Hamiltonians".into(),
            format!(
                "features (ln D, sigma/width, sigma/gap, filling, |V|/(sqrt(n) width)) within \
                 {:?} and the envelope",
                model.regressor.feature_range
            ),
            "an estimate only: never an exact overlap or a bound".into(),
        ],
        out_of_distribution: if model.probes.is_empty() {
            "no probes were run for these weights; every query is tested against the envelope"
                .to_owned()
        } else {
            format!(
                "{refused} of {} probes refused: {}",
                model.probes.len(),
                model
                    .probes
                    .iter()
                    .map(|p| format!(
                        "{} (statistic {:.3}, {})",
                        p.id,
                        p.statistic,
                        if p.refused { "refused" } else { "kept" }
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        },
        fallback_conditions: vec![
            "a trial of more than one determinant".into(),
            "a system outside the envelope".into(),
            "a report that already has an exact overlap, a positive bound or an estimate \
             (passed through unchanged)"
                .into(),
            "a proposal the never-worse check refuses".into(),
        ],
        deterministic_default: DETERMINISTIC_ID.to_owned(),
    }
    .card()
}

// ---------------------------------------------------------------- training

/// The Hubbard chain of `n` sites, `t = 1`, at half filling.
#[must_use]
pub fn hubbard(n: usize, u: f64, periodic: bool) -> System {
    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n - 1 {
        one_body.set(p, p + 1, -1.0);
        one_body.set(p + 1, p, -1.0);
    }
    if periodic && n > 2 {
        one_body.set(0, n - 1, -1.0);
        one_body.set(n - 1, 0, -1.0);
    }
    let mut two_body = vec![0.0; n * n * n * n];
    for p in 0..n {
        two_body[((p * n + p) * n + p) * n + p] = u;
    }
    System {
        one_body,
        two_body,
        core_energy: 0.0,
        alpha: n / 2,
        beta: n / 2,
    }
}

/// The Néel determinant: alpha on even sites, beta on odd.
///
/// # Errors
/// As [`Expansion::single`].
pub fn neel(n: usize) -> Result<Expansion> {
    let bits = (0..n).fold(0_u64, |acc, p| {
        acc | if p % 2 == 0 {
            1 << (2 * p)
        } else {
            1 << (2 * p + 1)
        }
    });
    Expansion::single(n, bits)
}

/// The system in the eigenbasis of its one-body matrix, where the lowest
/// determinant is the free-fermion ground state.
///
/// # Errors
/// Linear-algebra failures.
pub fn free_fermion_basis(ctx: &Ctx, system: &System) -> Result<System> {
    let n = system.orbitals();
    let (_, c) = linalg::eigh(ctx, &system.one_body)?;
    let one_body = c.transpose().matmul(&system.one_body)?.matmul(&c)?;
    let mut two_body = vec![0.0; n * n * n * n];
    let source = &system.two_body;
    // Four quarter transformations, each O(n⁵).
    let mut work = source.clone();
    for axis in 0..4 {
        let mut next = vec![0.0; n * n * n * n];
        for (index, slot) in next.iter_mut().enumerate() {
            let mut digits = [
                index / (n * n * n),
                index / (n * n) % n,
                index / n % n,
                index % n,
            ];
            let target = digits[axis];
            let mut acc = 0.0;
            for k in 0..n {
                digits[axis] = k;
                let at = ((digits[0] * n + digits[1]) * n + digits[2]) * n + digits[3];
                acc += c.get(k, target) * work[at];
            }
            *slot = acc;
        }
        work = next;
    }
    // Symmetrise the rounding away: the system check is relative 1e-12.
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let at = |a: usize, b: usize, c: usize, d: usize| ((a * n + b) * n + c) * n + d;
                    let images = [
                        at(p, q, r, s),
                        at(q, p, r, s),
                        at(p, q, s, r),
                        at(q, p, s, r),
                        at(r, s, p, q),
                        at(s, r, p, q),
                        at(r, s, q, p),
                        at(s, r, q, p),
                    ];
                    two_body[at(p, q, r, s)] = images.iter().map(|&i| work[i]).sum::<f64>() / 8.0;
                }
            }
        }
    }
    let mut sym = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            sym.set(p, q, 0.5 * (one_body.get(p, q) + one_body.get(q, p)));
        }
    }
    Ok(System {
        one_body: sym,
        two_body,
        core_energy: system.core_energy,
        alpha: system.alpha,
        beta: system.beta,
    })
}

/// Linear H4 in STO-3G at `spacing` bohr, in its RHF orbitals, with the
/// nuclear repulsion in the core energy.
///
/// # Errors
/// SCF, integral and transformation failures.
pub fn hydrogen_chain(ctx: &Ctx, atoms: usize, spacing: f64) -> Result<System> {
    let mol = Molecule::new(
        (0..atoms)
            .map(|k| Atom::new("H", Point::bohr(0.0, 0.0, spacing * k as f64)))
            .collect::<Result<Vec<_>>>()?,
        0,
        1,
    )?;
    let basis = BasisSet::build("STO-3G", &mol)?;
    let engine = qemicore_ints::MdEngine::new();
    let settings = ScfSettings {
        keep_integrals: true,
        ..ScfSettings::default()
    };
    let mut reference = rhf::run(ctx, &mol, &basis, &engine, settings)?;
    let eri = reference
        .eri
        .take()
        .map(EriArray::into_vec)
        .ok_or_else(|| QError::Internal {
            location: "ai::overlap".into(),
            message: "the reference kept no integrals".into(),
        })?;
    let h_core = engine
        .one_electron(
            ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )?
        .axpy(
            1.0,
            &engine.one_electron(
                ctx,
                &mol,
                &basis,
                OneElectronOperator::NuclearAttraction,
                Derivative::Value,
            )?,
        )?;
    let n = reference.coefficients.cols();
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..n).collect(),
        electrons: atoms,
    };
    let (h, _) = rules::hamiltonian_symmetric(ctx, &h_core, &eri, &reference.coefficients, &space)?;
    Ok(System {
        one_body: h.one_body,
        two_body: h.two_body,
        core_energy: h.core_energy + reference.energy_nuclear,
        alpha: atoms / 2,
        beta: atoms / 2,
    })
}

/// The exact overlap and the features of one (system, trial).
fn labelled(ctx: &Ctx, system: &System, trial: &Expansion) -> Result<(Vec<f64>, f64)> {
    let report = overlap::run(
        ctx,
        system,
        &Trial::Determinants(trial),
        &Options::default(),
    )?;
    let exact = report
        .exact
        .as_ref()
        .ok_or_else(|| model::invalid("overlap", "the training sector was not diagonalised"))?;
    let x = features(ctx, system, &Trial::Determinants(trial), &report)?;
    Ok((x, exact.overlap))
}

/// The training systems: family, group and system with its trial.
fn systems(ctx: &Ctx) -> Result<Vec<(String, String, System, Expansion)>> {
    let mut out = Vec::new();
    for (n, periodic) in [(4, false), (6, false), (6, true)] {
        let lattice = if periodic { "ring" } else { "chain" };
        for u in TRAINING_U {
            let site = hubbard(n, u, periodic);
            out.push((
                format!("hubbard-{lattice}{n}-neel"),
                format!("hubbard-{lattice}{n}-neel@{u}"),
                site.clone(),
                neel(n)?,
            ));
            let free = free_fermion_basis(ctx, &site)?;
            out.push((
                format!("hubbard-{lattice}{n}-free"),
                format!("hubbard-{lattice}{n}-free@{u}"),
                free,
                Expansion::hartree_fock(n, n / 2, n / 2)?,
            ));
        }
    }
    for spacing in TRAINING_SPACING {
        out.push((
            "h4-rhf".into(),
            format!("h4-rhf@{spacing}"),
            hydrogen_chain(ctx, 4, spacing)?,
            Expansion::hartree_fock(4, 2, 2)?,
        ));
    }
    Ok(out)
}

/// The domain of the regressor.
#[must_use]
pub fn domain() -> Domain {
    Domain {
        dataset: "qemicore-ai exact overlaps".into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        method: MODEL_ID.into(),
        level: "exact sector diagonalisation".into(),
        reference: "exact ground-state overlap".into(),
        quantity: "-ln p0 of a single-determinant trial".into(),
        system_class: "half-filled Hubbard chains and rings, linear H4/STO-3G".into(),
        hartree: false,
    }
}

/// The training examples.
///
/// # Errors
/// SCF, transformation and diagonalisation failures; cancellation.
pub fn examples(ctx: &Ctx) -> Result<Vec<Example>> {
    let mut out = Vec::new();
    for (_, group, system, trial) in systems(ctx)? {
        let (features, p0) = labelled(ctx, &system, &trial)?;
        out.push(Example {
            id: group.clone(),
            group,
            features,
            target: -p0.max(f64::MIN_POSITIVE).ln(),
        });
    }
    Ok(out)
}

/// Fit the regressor.
///
/// # Errors
/// As [`model::train`].
pub fn fit(ctx: &Ctx, examples: &[Example]) -> Result<Regressor> {
    model::train(ctx, examples, &domain(), &Settings::default())
}

/// The example of one stored exact overlap `p0`, with `features` from
/// [`features_from`]: the target as [`examples`] takes it.
#[must_use]
pub fn store_example(id: &str, group: &str, features: Vec<f64>, p0: f64) -> Example {
    Example {
        id: id.to_owned(),
        group: group.to_owned(),
        features,
        target: -p0.max(f64::MIN_POSITIVE).ln(),
    }
}

/// Refit the regressor on `base`'s examples plus `added`, deduplicated by
/// id (the committed example kept), as a retrained version. The probes are
/// not rerun: they are empty, and the card says so.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] when nothing is added; as
/// [`fit`].
pub fn retrain(
    ctx: &Ctx,
    base: &OverlapModel,
    added: &[Example],
    retrained: model::Retrained,
) -> Result<OverlapModel> {
    let examples = model::merged_examples(&base.examples, added)?;
    Ok(OverlapModel {
        implementation: MODEL_ID.to_owned(),
        regressor: fit(ctx, &examples)?,
        examples,
        probes: Vec::new(),
        retrained: Some(retrained),
    })
}

/// Generate, fit and probe: the content of `models/overlap.json`.
///
/// # Errors
/// As [`examples`] and [`fit`].
pub fn train(ctx: &Ctx) -> Result<OverlapModel> {
    let examples = examples(ctx)?;
    let regressor = fit(ctx, &examples)?;
    let mut model = OverlapModel {
        implementation: MODEL_ID.to_owned(),
        examples,
        regressor,
        probes: Vec::new(),
        retrained: None,
    };
    let mut probes = Vec::new();
    let cases: Vec<(String, System, Expansion)> = vec![
        (
            "hubbard-chain8-neel@12".into(),
            hubbard(8, 12.0, false),
            neel(8)?,
        ),
        (
            "hubbard-chain8-free@0.25".into(),
            { free_fermion_basis(ctx, &hubbard(8, 0.25, false))? },
            Expansion::hartree_fock(8, 4, 4)?,
        ),
        (
            "h6-rhf@4.0".into(),
            hydrogen_chain(ctx, 6, 4.0)?,
            Expansion::hartree_fock(6, 3, 3)?,
        ),
    ];
    for (id, system, trial) in cases {
        let report = overlap::run(
            ctx,
            &system,
            &Trial::Determinants(&trial),
            &Options::default(),
        )?;
        let x = features(ctx, &system, &Trial::Determinants(&trial), &report)?;
        let answer = model.regressor.answer(&x)?;
        probes.push(Probe {
            id,
            statistic: answer.statistic,
            refused: !answer.in_distribution(),
            exact: report.exact.as_ref().map(|e| e.overlap),
        });
    }
    model.probes = probes;
    Ok(model)
}
