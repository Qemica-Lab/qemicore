//! A class decided from what a run reports about its own reference.
//!
//! # The rule
//!
//! [`RULE`] reads three diagnostics a native Hartree–Fock or MP2 job already
//! produces and applies the inequalities the engine's own warnings apply:
//!
//! * the lowest orbital-Hessian eigenvalue stability analysis computed lies
//!   below minus its threshold (`SCF_UNSTABLE`);
//! * `<S²>` exceeds its pure-state value by more than a threshold
//!   (`SPIN_CONTAMINATION`);
//! * the smallest MP2 orbital-energy denominator lies below a threshold
//!   (`MP2_SMALL_GAP`).
//!
//! Any one of them makes the reference [`Class::Flagged`]. With none, the
//! reference is [`Class::Clean`] only when stability analysis ran and its
//! solves converged; when it did not run, or stopped unconverged without
//! finding a negative eigenvalue, nothing was shown and the class is
//! [`Class::Undiagnosed`], which no caller may read as clean.
//!
//! MP2 over no pair of electrons has no gap. Its result says so in a marker
//! (`correlation.no_pairs`), whatever its denominator field holds: exactly
//! zero, a sentinel, when every occupied orbital was frozen, and for one
//! active electron the denominator of a same-spin term that vanishes
//! identically. The rule reads the marker, or in a result written before it
//! the sentinel, as [`Gap::NoPairs`] and does not flag; and the engine does
//! not warn either: its warning asks the MP2 result whether there was a pair
//! to correlate. (Until 2026-10-12 it compared the denominator field with the
//! threshold, and fired on the sentinel and on a stretched one-electron
//! molecule alike.)
//!
//! # What the eigenvalue is, and what clean is not
//!
//! The eigenvalue is the lowest one the engine's Davidson solves *returned*.
//! A returned value is an upper bound on the lowest eigenvalue of its class
//! of rotation, and "converged" says the roots a solve followed were
//! resolved, not that no lower root exists. So a value below the threshold
//! proves an instability, and a value above it shows only that the search
//! found nothing lower: [`Class::Clean`] means **no flag was found**, not
//! that the reference is a minimum.
//!
//! This is not hypothetical. The W4-11 bundle first vendored on 2026-10-12
//! was measured with a solve that followed one root from six coordinates,
//! and recorded the ethynyl radical (`cch`) at `+0.055` Ha, converged, in the
//! spin-flip class, where an unrestricted determinant with unpaired spin has
//! an exact zero mode (a rotation of the total spin). The solve was replaced
//! (four roots from sixteen coordinates and, for spin-flip rotations, the
//! generator of that rotation; see `qemicore_scf::stability`) and the set
//! measured again the same day. `cch` is now recorded at `+2.0e-13` Ha; four
//! closed-shell eigenvalues came down as well (`alf3`, `cl2o`, `hocl`,
//! `sif4`, by `0.007` to `0.023` Ha, none across the threshold); and two
//! labels moved, `oxirane` and `propane`, undiagnosed before because their
//! solves had not converged and clean now. Of the 152 species 100 are clean
//! and 52 flagged. Of the 46 open-shell ones 11 record an eigenvalue below
//! the threshold and 35 one within `2.1e-9` Ha of zero: a zero mode at the
//! noise of the converged density, inside the threshold, which says nothing
//! about the distance to an instability. The present solve is still a search
//! and not a proof, so 100 clean labels rest on it.
//!
//! For an extrapolated basis the three diagnostics are those of the largest
//! rung alone: the engine runs the smaller rungs without stability analysis
//! and reports no diagnostics for them.
//!
//! The thresholds are inputs ([`Thresholds`]), not constants of this crate:
//! the caller passes the engine's own, and they are written into the bundle
//! and, with the content identity of the recorded diagnostics, into every
//! model's identity. No threshold is fitted to a residual.
//!
//! # What the rule is not
//!
//! Not a multireference diagnostic, and not blind. A flag says a warning
//! predicate held; a single-determinant reference can be poor with none of the
//! three, and good with one. The rule was chosen *after* the pooled W4-11
//! residuals had been looked at and their largest outliers seen to be mostly
//! spin-contaminated radicals, so the validation counts of a bundle built
//! under it are not independent of that choice. And unlike a multiplicity, the
//! class is known only after the calculation has run: it can label a result,
//! not select a level beforehand.
//!
//! # The bundle
//!
//! [`ReferenceBundle`] is the class-keyed bundle of
//! [`calibration::classed`](crate::calibration::classed) under this rule: the
//! same predeclared partition, the same group-level held-out fit, the same
//! replay. Its populations are [`Population::Clean`], [`Population::NotClean`]
//! (flagged and undiagnosed together: an undiagnosed reference is never given
//! the clean figure) and [`Population::Pooled`]. The bundle records the
//! thresholds and, for every species of the benchmark, the diagnostics its
//! label was decided from; a reader re-derives every label from them and
//! refuses one that is not the rule's. Species that are only reference points
//! of a reaction (atoms, H2, the hydrides) are recorded and key nothing: an
//! observation's class is its substrate's.

use std::collections::BTreeMap;

use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result, hash::content_hash};
use serde::{Deserialize, Serialize};

use crate::calibration::classed::{self, Bundle, Key, Rule};

/// The class rule. Its version moves whenever what decides a label does.
pub const RULE: &str = "native-reference-flags/1";
/// Schema of a bundle under this rule.
pub const SCHEMA: &str = "reference-class-calibration/1";
/// Most species a bundle records.
pub const MAX_SPECIES: usize = 65_536;
const MAX_TEXT: usize = 1024;
/// The code of the engine warning the stability flag repeats.
const UNSTABLE_WARNING: &str = "SCF_UNSTABLE";

/// What stability analysis computed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum Stability {
    /// It did not run: switched off, or declined for the method.
    NotRun,
    /// It ran.
    Analysed {
        /// Whether every Davidson solve met its tolerances: the residuals of
        /// the roots each solve followed, not evidence that no lower root
        /// exists.
        converged: bool,
        /// Lowest orbital-Hessian eigenvalue the solves returned over the
        /// analysed classes of rotation, in Hartree: an upper bound on the
        /// lowest. Absent when the method had no rotation to vary, which
        /// cannot be unstable.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        lowest_eigenvalue: Option<f64>,
    },
}

/// What the run reports about its determinant's spin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum Spin {
    /// No `<S²>` is reported: a closed-shell restricted determinant, pure by
    /// construction.
    NotReported,
    /// `<S²>` of the determinant and of the pure state it was asked for.
    Measured {
        /// `<S²>` of the converged determinant.
        s_squared: f64,
        /// `S(S+1)` of the requested multiplicity.
        exact: f64,
    },
}

/// What MP2 reports about its denominators.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum Gap {
    /// No MP2 ran.
    NotRun,
    /// MP2 had no pair of electrons to correlate, so no denominator is a
    /// gap. The result says so in `correlation.no_pairs`; one written before
    /// that marker existed says it only as a denominator of exactly zero,
    /// which is a sentinel.
    NoPairs,
    /// The smallest orbital-energy denominator met, in Hartree.
    Smallest {
        /// That denominator.
        denominator: f64,
    },
}

/// The three diagnostics [`RULE`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostics {
    /// Stability analysis of the converged solution.
    pub stability: Stability,
    /// Spin of the determinant.
    pub spin: Spin,
    /// MP2 denominators.
    pub mp2: Gap,
}

impl Diagnostics {
    /// The diagnostics of a finished job, as its result records them.
    ///
    /// The correlation block's denominator is read as MP2's. The block does
    /// not name its method, so that is the caller's responsibility: in this
    /// build both writers of the block fill it from an MP2 result and from
    /// nothing else, and a result whose block came from another method must
    /// not be passed here. The block's `no_pairs` marker, or a denominator of
    /// exactly zero (the sentinel of a result written before the marker),
    /// becomes [`Gap::NoPairs`].
    ///
    /// The stability block is absent from a result whose analysis did not
    /// run, and also from one written before the block existed or by a path
    /// that does not write it; all three read as [`Stability::NotRun`], which
    /// is never clean. The one such result that is refused is one that warns
    /// `SCF_UNSTABLE`: its analysis ran and found an instability the result
    /// does not record, and "not run" would be false of it.
    ///
    /// # Errors
    /// Refuses a result that carries an error or did not converge, a result
    /// with one of `<S²>` and its pure-state value but not the other, any
    /// non-finite diagnostic, and a result whose `SCF_UNSTABLE` warning and
    /// stability block disagree: the warning without an eigenvalue below
    /// minus the block's threshold, or such an eigenvalue without the
    /// warning.
    pub fn from_result(result: &CalcResult) -> Result<Self> {
        if let Some(error) = &result.error {
            return Err(invalid(format!(
                "a failed job has no reference to classify: {error}"
            )));
        }
        if !result.diag.converged {
            return Err(invalid(
                "the SCF did not converge; there is no reference to classify".into(),
            ));
        }
        let diagnostics = Self {
            stability: result
                .diag
                .stability
                .as_ref()
                .map_or(Stability::NotRun, |report| Stability::Analysed {
                    converged: report.converged,
                    lowest_eigenvalue: report.lowest_eigenvalue,
                }),
            spin: match (result.diag.s_squared, result.diag.s_squared_exact) {
                (None, None) => Spin::NotReported,
                (Some(s_squared), Some(exact)) => Spin::Measured { s_squared, exact },
                _ => {
                    return Err(invalid(
                        "the result reports one of <S^2> and its pure-state value without the \
                         other"
                            .into(),
                    ));
                }
            },
            mp2: match &result.correlation {
                None => Gap::NotRun,
                // The marker, or in a result written before it the sentinel,
                // compared exactly: see `Gap::NoPairs`.
                Some(correlation)
                    if correlation.no_pairs || correlation.smallest_denominator == 0.0 =>
                {
                    Gap::NoPairs
                }
                Some(correlation) => Gap::Smallest {
                    denominator: correlation.smallest_denominator,
                },
            },
        };
        diagnostics.check()?;
        // The engine raises the warning and writes the block from one report
        // under one threshold, so they agree on every result that carries
        // both. A result that warns with no block to show for it would read
        // as "stability not run" beside a warning that says it ran.
        let warned = result
            .warnings
            .iter()
            .any(|warning| warning.code == UNSTABLE_WARNING);
        let recorded = result.diag.stability.as_ref().is_some_and(|report| {
            report
                .lowest_eigenvalue
                .is_some_and(|lowest| lowest < -report.threshold)
        });
        if warned != recorded {
            return Err(invalid(format!(
                "the result {} {UNSTABLE_WARNING} and its stability block {}; the two were not \
                 written from one analysis, so the reference cannot be classified from this \
                 result",
                if warned { "warns" } else { "does not warn" },
                match (&result.diag.stability, recorded) {
                    (None, _) => "is absent",
                    (Some(_), true) => "records an eigenvalue below minus its threshold",
                    (Some(_), false) => "records none below minus its threshold",
                }
            )));
        }
        Ok(diagnostics)
    }

    /// Every number present is finite.
    fn check(&self) -> Result<()> {
        let finite = |name: &str, value: f64| {
            if value.is_finite() {
                Ok(())
            } else {
                Err(invalid(format!("{name} is not finite")))
            }
        };
        if let Stability::Analysed {
            lowest_eigenvalue: Some(lowest),
            ..
        } = self.stability
        {
            finite("the lowest orbital-Hessian eigenvalue", lowest)?;
        }
        if let Spin::Measured { s_squared, exact } = self.spin {
            finite("<S^2>", s_squared)?;
            finite("the pure-state <S^2>", exact)?;
        }
        if let Gap::Smallest { denominator } = self.mp2 {
            finite("the smallest MP2 denominator", denominator)?;
        }
        Ok(())
    }
}

/// The thresholds [`RULE`] compares against. The engine's own are
/// `qemicore_scf::stability::DEFAULT_THRESHOLD`, the `0.1` of the
/// `SPIN_CONTAMINATION` warning and `qemicore_corr::mp2::SMALL_GAP`; this
/// crate depends on neither, so the caller passes them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    /// Unstable when the lowest eigenvalue is below minus this, in Hartree.
    pub stability: f64,
    /// Contaminated when `<S²>` exceeds its pure-state value by more than this.
    pub spin_excess: f64,
    /// A small gap when the smallest MP2 denominator is below this, in Hartree.
    pub small_gap: f64,
}

impl Thresholds {
    /// # Errors
    /// A threshold that is not finite and positive.
    fn check(&self) -> Result<()> {
        for (name, value) in [
            ("stability", self.stability),
            ("spin_excess", self.spin_excess),
            ("small_gap", self.small_gap),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(invalid(format!(
                    "the {name} threshold must be finite and positive"
                )));
            }
        }
        Ok(())
    }

    /// Whether these are the other's, bit for bit.
    fn same_bits(&self, other: &Self) -> bool {
        [self.stability, self.spin_excess, self.small_gap].map(f64::to_bits)
            == [other.stability, other.spin_excess, other.small_gap].map(f64::to_bits)
    }

    /// The thresholds as a model's identity carries them.
    fn describe(&self) -> String {
        format!(
            "stability {:?} Ha, <S^2> excess {:?}, MP2 denominator {:?} Ha",
            self.stability, self.spin_excess, self.small_gap
        )
    }
}

/// What [`RULE`] says of one reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// Analysed, converged, and none of the three flags: no flag was found,
    /// which is not a proof that the reference is a minimum.
    Clean,
    /// At least one flag.
    Flagged,
    /// No flag, and stability was not established: never clean.
    Undiagnosed,
}

impl Class {
    /// The class in a sentence.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Flagged => "flagged",
            Self::Undiagnosed => "undiagnosed",
        }
    }
}

/// Why a reference is not clean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// The lowest orbital-Hessian eigenvalue is below minus the threshold.
    ScfUnstable,
    /// `<S²>` exceeds its pure-state value by more than the threshold.
    SpinContamination,
    /// The smallest MP2 denominator is below the threshold.
    Mp2SmallGap,
    /// Stability analysis did not run.
    StabilityNotRun,
    /// Stability analysis did not converge and found nothing negative.
    StabilityUnconverged,
}

impl Reason {
    /// The engine warning whose predicate this flag repeats, for the three
    /// that are flags.
    #[must_use]
    pub const fn warning(self) -> Option<&'static str> {
        match self {
            Self::ScfUnstable => Some(UNSTABLE_WARNING),
            Self::SpinContamination => Some("SPIN_CONTAMINATION"),
            Self::Mp2SmallGap => Some("MP2_SMALL_GAP"),
            Self::StabilityNotRun | Self::StabilityUnconverged => None,
        }
    }
}

/// A class and everything that decided it, in a fixed order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verdict {
    /// The class.
    pub class: Class,
    /// Every flag that held when flagged; why stability is not established
    /// when undiagnosed; empty when clean.
    pub reasons: Vec<Reason>,
}

/// [`RULE`]: the class of one reference under explicit thresholds.
///
/// The comparisons are the warnings' own and strict in the same direction: a
/// value exactly at its threshold is not flagged. A flag wins over an
/// unestablished stability, so an unconverged solve that already found a
/// negative eigenvalue is flagged, not undiagnosed.
///
/// # Errors
/// Refuses a threshold that is not finite and positive and a diagnostic that
/// is not finite.
pub fn classify(diagnostics: &Diagnostics, thresholds: &Thresholds) -> Result<Verdict> {
    thresholds.check()?;
    diagnostics.check()?;
    let mut reasons = Vec::new();
    if let Stability::Analysed {
        lowest_eigenvalue: Some(lowest),
        ..
    } = diagnostics.stability
        && lowest < -thresholds.stability
    {
        reasons.push(Reason::ScfUnstable);
    }
    if let Spin::Measured { s_squared, exact } = diagnostics.spin
        && s_squared - exact > thresholds.spin_excess
    {
        reasons.push(Reason::SpinContamination);
    }
    if let Gap::Smallest { denominator } = diagnostics.mp2
        && denominator < thresholds.small_gap
    {
        reasons.push(Reason::Mp2SmallGap);
    }
    if !reasons.is_empty() {
        return Ok(Verdict {
            class: Class::Flagged,
            reasons,
        });
    }
    Ok(match diagnostics.stability {
        Stability::NotRun => Verdict {
            class: Class::Undiagnosed,
            reasons: vec![Reason::StabilityNotRun],
        },
        Stability::Analysed {
            converged: false, ..
        } => Verdict {
            class: Class::Undiagnosed,
            reasons: vec![Reason::StabilityUnconverged],
        },
        Stability::Analysed {
            converged: true, ..
        } => Verdict {
            class: Class::Clean,
            reasons,
        },
    })
}

/// A population a model is fitted on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Population {
    /// Substrates the rule finds clean.
    Clean,
    /// Substrates it finds flagged or undiagnosed.
    NotClean,
    /// Every substrate: the rule not applied.
    Pooled,
}

impl Population {
    /// Every population a bundle holds, in its recorded order.
    pub const ALL: [Self; 3] = [Self::Clean, Self::NotClean, Self::Pooled];

    /// The population a class belongs to. Never [`Population::Pooled`], and
    /// never [`Population::Clean`] for an undiagnosed reference.
    #[must_use]
    pub const fn of(class: Class) -> Self {
        match class {
            Class::Clean => Self::Clean,
            Class::Flagged | Class::Undiagnosed => Self::NotClean,
        }
    }

    /// Whether a substrate of this class belongs to this population.
    #[must_use]
    pub const fn admits(self, class: Class) -> bool {
        match self {
            Self::Clean => matches!(class, Class::Clean),
            Self::NotClean => !matches!(class, Class::Clean),
            Self::Pooled => true,
        }
    }

    /// The population in a sentence.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::NotClean => "not-clean",
            Self::Pooled => "pooled",
        }
    }
}

/// One observation and the class of the species it is about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    /// The observation's name in its source calibration.
    pub observation: String,
    /// The species the observation is about. The observation names it as one
    /// of its space-separated words, which is checked and is only that.
    pub substrate: String,
    /// The substrate's formula: the partition's dependency group.
    pub formula: String,
    /// What [`RULE`] says of the substrate's recorded diagnostics. Recorded
    /// so the file can be read; recomputed and held to the rule whenever it
    /// is loaded.
    pub class: Class,
}

/// One benchmark species as the run that labelled it left it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeciesRecord {
    /// The total energy of the run the diagnostics are from, in Hartree. A
    /// declaration here: the tool that writes a bundle holds it to the
    /// calibration's residuals, and nothing in this crate interprets it.
    pub energy_hartree: f64,
    /// What the run reported.
    pub diagnostics: Diagnostics,
    /// What [`RULE`] says of them. Recomputed whenever the bundle is loaded.
    pub class: Class,
    /// Why, when not clean. Recomputed likewise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<Reason>,
}

impl SpeciesRecord {
    /// A record with the verdict [`RULE`] gives the diagnostics.
    ///
    /// # Errors
    /// A non-finite energy, and everything [`classify`] refuses.
    pub fn new(
        energy_hartree: f64,
        diagnostics: Diagnostics,
        thresholds: &Thresholds,
    ) -> Result<Self> {
        if !energy_hartree.is_finite() {
            return Err(invalid("a species' total energy is not finite".into()));
        }
        let verdict = classify(&diagnostics, thresholds)?;
        Ok(Self {
            energy_hartree,
            diagnostics,
            class: verdict.class,
            reasons: verdict.reasons,
        })
    }
}

/// [`RULE`] with everything a label is decided from: the thresholds and the
/// recorded diagnostics of every species.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeReferenceFlags {
    /// The thresholds every label was decided under.
    pub thresholds: Thresholds,
    /// Every species of the benchmark by name, substrates and reference
    /// points alike.
    pub species: BTreeMap<String, SpeciesRecord>,
}

impl NativeReferenceFlags {
    /// The rule over measured species, each labelled here.
    ///
    /// # Errors
    /// An empty or oversized table, a blank or oversized name, and everything
    /// [`SpeciesRecord::new`] refuses.
    pub fn new(
        thresholds: Thresholds,
        measured: impl IntoIterator<Item = (String, f64, Diagnostics)>,
    ) -> Result<Self> {
        let mut species = BTreeMap::new();
        for (name, energy, diagnostics) in measured {
            let record = SpeciesRecord::new(energy, diagnostics, &thresholds)?;
            if species.insert(name.clone(), record).is_some() {
                return Err(invalid(format!("species {name:?} was measured twice")));
            }
        }
        let rule = Self {
            thresholds,
            species,
        };
        rule.check()?;
        Ok(rule)
    }

    /// A member labelled by this rule's record of its substrate.
    ///
    /// # Errors
    /// A substrate the rule holds no diagnostics for.
    pub fn member(&self, observation: &str, substrate: &str, formula: &str) -> Result<Member> {
        let record = self.species.get(substrate).ok_or_else(|| {
            invalid(format!(
                "{observation:?} is about {substrate:?}, which has no recorded diagnostics"
            ))
        })?;
        Ok(Member {
            observation: observation.to_owned(),
            substrate: substrate.to_owned(),
            formula: formula.to_owned(),
            class: record.class,
        })
    }

    /// The table is bounded and every recorded verdict is the rule's.
    fn check(&self) -> Result<()> {
        self.thresholds.check()?;
        if self.species.is_empty() || self.species.len() > MAX_SPECIES {
            return Err(invalid(format!(
                "a bundle records between one and {MAX_SPECIES} species"
            )));
        }
        for (name, record) in &self.species {
            if name.trim().is_empty() || name.len() > MAX_TEXT {
                return Err(invalid(format!(
                    "a species name is blank or over {MAX_TEXT} bytes"
                )));
            }
            let derived =
                SpeciesRecord::new(record.energy_hartree, record.diagnostics, &self.thresholds)?;
            if derived.class != record.class {
                return Err(invalid(format!(
                    "species {name:?} is recorded as {} and {RULE} makes it {} from its recorded \
                     diagnostics and thresholds",
                    record.class.label(),
                    derived.class.label()
                )));
            }
            if derived.reasons != record.reasons {
                return Err(invalid(format!(
                    "species {name:?} is recorded as {} for {:?} and {RULE} gives {:?} from its \
                     recorded diagnostics and thresholds",
                    record.class.label(),
                    record.reasons,
                    derived.reasons
                )));
            }
        }
        Ok(())
    }
}

impl Rule for NativeReferenceFlags {
    type Class = Population;
    type Member = Member;
    type Evidence = Self;

    const SCHEMA: &'static str = SCHEMA;
    const RULE: &'static str = RULE;
    const FIELD: &'static str = "reference_class_calibration";
    const KIND: &'static str = "reference-class bundle";
    const CLASSES: &'static [Population] = &Population::ALL;
    const POOLED: Population = Population::Pooled;
    const POOLED_OVER: &'static str = "over every reference class";
    const DECLARED_TWICE: &'static str = "two classes or formulas";

    fn label(class: Population) -> &'static str {
        class.label()
    }

    fn system_class(&self, class: Population) -> Result<String> {
        // The thresholds and the content identity of everything the labels
        // were decided from: a model fitted under other thresholds, or beside
        // other recorded diagnostics, is another model.
        let decided = format!(
            "{RULE}; {}; evidence {}",
            self.thresholds.describe(),
            content_hash(self, SCHEMA)?
        );
        Ok(match class {
            Population::Clean => format!("substrates with a clean reference ({decided})"),
            Population::NotClean => {
                format!("substrates with a flagged or undiagnosed reference ({decided})")
            }
            Population::Pooled => {
                format!("substrates of every reference class, pooled ({decided})")
            }
        })
    }

    fn key(member: &Member) -> Key<'_> {
        Key {
            observation: &member.observation,
            substrate: &member.substrate,
            formula: &member.formula,
        }
    }

    fn admits(class: Population, member: &Member) -> bool {
        class.admits(member.class)
    }

    fn same_declaration(a: &Member, b: &Member) -> bool {
        a.class == b.class && a.formula == b.formula
    }

    fn evidence(&self) -> Option<Self> {
        Some(self.clone())
    }

    fn restore(evidence: Option<Self>) -> Result<Self> {
        let rule = evidence.ok_or_else(|| {
            invalid(format!(
                "a {SCHEMA} bundle records the thresholds and diagnostics its labels were \
                 decided from; this one has none"
            ))
        })?;
        rule.check()?;
        Ok(rule)
    }

    fn retained_bytes(&self) -> Result<u64> {
        self.check()?;
        let text: usize = self.species.keys().map(String::len).sum();
        Ok((text as u64).saturating_add(self.species.len() as u64 * 256))
    }

    fn check_label(&self, member: &Member) -> std::result::Result<(), String> {
        match self.species.get(&member.substrate) {
            None => Err(format!(
                "{:?} is about {:?}, which has no recorded diagnostics",
                member.observation, member.substrate
            )),
            Some(record) if record.class != member.class => Err(format!(
                "{:?} is labelled {} and the recorded diagnostics of its substrate {:?} make it \
                 {}; the label is not {RULE}'s",
                member.observation,
                member.class.label(),
                member.substrate,
                record.class.label()
            )),
            Some(_) => Ok(()),
        }
    }
}

/// A class-keyed bundle under [`RULE`].
pub type ReferenceBundle = Bundle<NativeReferenceFlags>;

impl Bundle<NativeReferenceFlags> {
    /// Hold the bundle to the thresholds the caller's engine uses, bit for
    /// bit. A bundle is internally consistent under whatever thresholds it
    /// records; this is what makes them the engine's.
    ///
    /// # Errors
    /// Recorded thresholds that are not these.
    pub fn hold_to_thresholds(&self, thresholds: &Thresholds) -> Result<()> {
        let recorded = &self.rule().thresholds;
        if !recorded.same_bits(thresholds) {
            return Err(invalid(format!(
                "the bundle's labels were decided under {recorded:?} and this build's thresholds \
                 are {thresholds:?}"
            )));
        }
        Ok(())
    }

    /// Hold every recorded substrate to the benchmark set: it must be a
    /// species of the set with the recorded formula, and the bundle must
    /// record diagnostics for exactly the set's species.
    ///
    /// # Errors
    /// The first species or member that is not, by name.
    pub fn hold_to_population(&self, formulas: &BTreeMap<String, String>) -> Result<()> {
        let population = &self.provenance().population;
        let recorded = &self.rule().species;
        if let Some(name) = recorded.keys().find(|name| !formulas.contains_key(*name)) {
            return Err(invalid(format!(
                "diagnostics are recorded for {name:?}, not a species of {population}"
            )));
        }
        if let Some(name) = formulas.keys().find(|name| !recorded.contains_key(*name)) {
            return Err(invalid(format!(
                "no diagnostics are recorded for {name:?}, a species of {population}"
            )));
        }
        for (quantity, record) in self.quantities() {
            for member in &record.members {
                if formulas.get(&member.substrate) != Some(&member.formula) {
                    return Err(invalid(format!(
                        "{quantity}: {:?} is recorded with formula {:?}, and {population} \
                         declares {:?}",
                        member.substrate,
                        member.formula,
                        formulas.get(&member.substrate)
                    )));
                }
            }
        }
        Ok(())
    }
}

/// The input and request of a bundle under [`RULE`].
pub type Input<'a> = classed::Input<'a, Member>;
/// See [`Input`].
pub type Request<'a> = classed::Request<'a, Member>;

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "reference_class".into(),
        message,
    }
}

#[cfg(test)]
mod tests;
