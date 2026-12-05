//! Held-out error models keyed by the heaviest row of a closed-shell
//! molecule's elements, over a population that also holds open shells.
//!
//! # What a class is here
//!
//! One rule, [`RULE`]: an observation whose substrate has multiplicity one is
//! **first-row** when every element of the substrate is hydrogen to neon and
//! **second-row** when its heaviest element is sodium to argon
//! ([`Row`](super::row::Row), the labels of [`row`](super::row)). An
//! observation whose substrate is open-shell has **no label** and belongs to
//! no population of the bundle, the pooled one included: the pooled model is
//! over the closed-shell substrates of every row. Both the multiplicity and
//! the elements are part of a job's specification, so a job's class is known
//! before anything is computed.
//!
//! # Why not [`row`](super::row) itself
//!
//! That rule labels every member of its source. It serves a population
//! measured on closed shells only. A calibration that holds both spin
//! classes needs a rule that leaves the open shells out, and says so in its
//! name: a model's identity includes the rule, so the two cannot be taken
//! for each other.
//!
//! # Why the open shells are left out
//!
//! The population this was written for — a second-order level against a
//! coupled-cluster benchmark — misses open-shell substrates by an amount set
//! by spin contamination, in either row, and its second-row open shells are
//! too few to fit. Their model is the spin-class one
//! ([`classed`](super::classed)); this rule adds nothing to it.
//!
//! # Everything else
//!
//! The partition, the fit, the unsupported record, the fallback and the
//! replay are [`classed`](super::classed)'s. What that module does not
//! claim, this one does not either.

use std::collections::BTreeMap;

use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::classed::{self, Bundle, Key, NoEvidence, Rule, Species};
use super::row::{Row, of_formula};

/// Bundle schema.
pub const SCHEMA: &str = "closed-shell-row-class-calibration/1";
/// The rule's versioned name.
pub const RULE: &str = "closed-shell-substrate-heaviest-row/1";

const MAX_TEXT: usize = 1024;

/// [`RULE`]: the label of a substrate, `None` for an open shell.
///
/// # Errors
/// A multiplicity of zero, and, for a closed shell, as [`of_formula`].
pub fn label(multiplicity: u32, formula: &str) -> Result<Option<Row>> {
    match multiplicity {
        0 => Err(invalid(format!(
            "a multiplicity of zero for {formula:?} is not a spin multiplicity"
        ))),
        1 => of_formula(formula).map(Some).map_err(|error| match error {
            QError::InvalidInput { message, .. } => invalid(message),
            other => other,
        }),
        _ => Ok(None),
    }
}

/// The population as an estimator request names it.
#[must_use]
pub const fn system_class(class: Row) -> &'static str {
    match class {
        Row::FirstRow => {
            "closed-shell substrates of hydrogen to neon (closed-shell-substrate-heaviest-row/1)"
        }
        Row::SecondRow => {
            "closed-shell substrates whose heaviest element is sodium to argon \
             (closed-shell-substrate-heaviest-row/1)"
        }
        Row::Pooled => "closed-shell substrates of every row to argon, pooled",
    }
}

/// One observation and what its label was decided from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    /// The observation's name in its source calibration.
    pub observation: String,
    /// The species the observation is about.
    pub substrate: String,
    /// The substrate's spin multiplicity, as its benchmark set declares it.
    pub multiplicity: u32,
    /// The substrate's formula: the partition's dependency group, and what a
    /// closed shell's label is decided from.
    pub formula: String,
    /// The label [`RULE`] gives: a row for a closed shell, none for an open
    /// one. Recorded so the file can be read; recomputed and held to the rule
    /// whenever it is loaded.
    pub class: Option<Row>,
}

impl Member {
    /// A member with the label [`RULE`] gives it.
    ///
    /// # Errors
    /// As [`label`].
    pub fn new(
        observation: &str,
        substrate: &str,
        multiplicity: u32,
        formula: &str,
    ) -> Result<Self> {
        Ok(Self {
            observation: observation.to_owned(),
            substrate: substrate.to_owned(),
            multiplicity,
            formula: formula.to_owned(),
            class: label(multiplicity, formula)?,
        })
    }
}

/// [`RULE`]: a closed-shell substrate's class is the heaviest row among its
/// elements; an open-shell substrate has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClosedShellRow;

fn name(class: Option<Row>) -> &'static str {
    class.map_or("open-shell, in no class", Row::label)
}

impl Rule for ClosedShellRow {
    type Class = Row;
    type Member = Member;
    type Evidence = NoEvidence;

    const SCHEMA: &'static str = SCHEMA;
    const RULE: &'static str = RULE;
    const FIELD: &'static str = "closed_shell_row_class_calibration";
    const KIND: &'static str = "closed-shell row-class bundle";
    const CLASSES: &'static [Row] = &Row::ALL;
    const POOLED: Row = Row::Pooled;
    const POOLED_OVER: &'static str = "over every row of the closed-shell substrates";
    const DECLARED_TWICE: &'static str = "two formulas or multiplicities";

    fn label(class: Row) -> &'static str {
        class.label()
    }

    fn system_class(&self, class: Row) -> Result<String> {
        Ok(system_class(class).to_owned())
    }

    fn key(member: &Member) -> Key<'_> {
        Key {
            observation: &member.observation,
            substrate: &member.substrate,
            formula: &member.formula,
        }
    }

    fn admits(class: Row, member: &Member) -> bool {
        member.class.is_some_and(|label| class.admits(label))
    }

    fn same_declaration(a: &Member, b: &Member) -> bool {
        a.formula == b.formula && a.multiplicity == b.multiplicity
    }

    fn check_label(&self, member: &Member) -> std::result::Result<(), String> {
        if member.formula.len() > MAX_TEXT {
            return Err(format!(
                "{:?} has a formula over {MAX_TEXT} bytes",
                member.observation
            ));
        }
        match label(member.multiplicity, &member.formula) {
            Ok(class) if class == member.class => Ok(()),
            Ok(class) => Err(format!(
                "{:?} is labelled {} and the multiplicity {} and formula {:?} of its substrate \
                 {:?} make it {}; the label is not {RULE}'s",
                member.observation,
                name(member.class),
                member.multiplicity,
                member.formula,
                member.substrate,
                name(class)
            )),
            Err(error) => Err(error.to_string()),
        }
    }

    fn evidence(&self) -> Option<NoEvidence> {
        None
    }

    fn restore(evidence: Option<NoEvidence>) -> Result<Self> {
        match evidence {
            None => Ok(Self),
            Some(never) => match never {},
        }
    }

    fn retained_bytes(&self) -> Result<u64> {
        Ok(0)
    }
}

/// A class-keyed bundle under [`RULE`].
pub type ClosedRowBundle = Bundle<ClosedShellRow>;

impl Bundle<ClosedShellRow> {
    /// Build a bundle under [`RULE`].
    ///
    /// # Errors
    /// As [`Bundle::build_under`].
    pub fn build(ctx: &qemicore_common::ctx::Ctx, request: &Request<'_>) -> Result<Self> {
        Self::build_under(ctx, ClosedShellRow, request)
    }

    /// Hold every recorded substrate to the benchmark set: it must be a
    /// species of the set with the recorded multiplicity and formula.
    ///
    /// # Errors
    /// The first member that is not, by name.
    pub fn hold_to_population(&self, species: &BTreeMap<String, Species>) -> Result<()> {
        let population = &self.provenance().population;
        for (quantity, record) in self.quantities() {
            for member in &record.members {
                let declared = species.get(&member.substrate);
                if declared.is_none_or(|declared| {
                    declared.multiplicity != member.multiplicity
                        || declared.formula != member.formula
                }) {
                    return Err(invalid(format!(
                        "{quantity}: {:?} is recorded with multiplicity {} and formula {:?}, \
                         and {population} declares {declared:?}",
                        member.substrate, member.multiplicity, member.formula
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
        field: "closed_shell_row_class_calibration".into(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use qemicore_common::ctx::Ctx;

    use super::super::classed::Provenance;
    use super::*;
    use crate::estimator::ResidualUnits;
    use crate::{Calibration, ErrorModel};

    /// A closed shell is labelled by its row; an open shell has no label,
    /// whatever its elements; a multiplicity of zero is refused.
    #[test]
    fn only_a_closed_shell_has_a_row() {
        assert_eq!(label(1, "H2O1").expect("water"), Some(Row::FirstRow));
        assert_eq!(label(1, "O3S1").expect("SO3"), Some(Row::SecondRow));
        assert_eq!(label(2, "H1O1").expect("OH"), None);
        assert_eq!(label(3, "O1S1").expect("SO"), None);
        assert_eq!(label(2, "BR1").expect("an open shell is not read"), None);
        assert!(label(1, "BR1H1").is_err(), "past argon");
        assert!(label(0, "H2").is_err());
        let radical = Member::new("r", "oh", 2, "H1O1").expect("member");
        for class in Row::ALL {
            assert!(!ClosedShellRow::admits(class, &radical), "{class:?}");
        }
        let water = Member::new("w", "h2o", 1, "H2O1").expect("member");
        assert!(ClosedShellRow::admits(Row::FirstRow, &water));
        assert!(ClosedShellRow::admits(Row::Pooled, &water));
        assert!(!ClosedShellRow::admits(Row::SecondRow, &water));
    }

    /// Three populations in one source: closed-shell carbon and sulfur
    /// species with different spreads, and radicals wider than both.
    fn synthetic() -> (Calibration, Vec<Member>) {
        let mut names = Vec::new();
        let mut residuals = Vec::new();
        let mut members = Vec::new();
        for k in 0..40_u32 {
            for (formula, multiplicity, width) in [
                (format!("C{}H2", k + 1), 1, 1e-3),
                (format!("H2S{}", k + 1), 1, 8e-3),
                (format!("C{}H1", k + 1), 2, 5e-2),
            ] {
                let name = format!("reaction {formula}");
                // A fixed, sign-alternating spread: no randomness in a test.
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                residuals.push(sign * width * f64::from(k + 1) / 40.0);
                members.push(Member::new(&name, &formula, multiplicity, &formula).expect("member"));
                names.push(name);
            }
        }
        let model =
            ErrorModel::fit("M", "B", "ref", "reaction energy", residuals, 0.9).expect("model");
        let calibration = Calibration {
            schema: crate::calibration::SCHEMA.into(),
            engine: env!("CARGO_PKG_VERSION").into(),
            reference: "ref".into(),
            reference_note: "synthetic".into(),
            reactions: names,
            models: [(Calibration::key("M", "B"), model)].into(),
        };
        (calibration, members)
    }

    /// **The open shells fit nothing.** Each row's model is its closed-shell
    /// members', the pooled one is over the closed shells alone and so far
    /// narrower than the radicals' spread, the bundle replays, and a label
    /// given to a radical is refused.
    #[test]
    fn the_models_are_the_closed_shells_alone() {
        let ctx = Ctx::new();
        let (calibration, members) = synthetic();
        let provenance = Provenance {
            population: "synthetic".into(),
            population_file: "synthetic.json".into(),
            population_blake3: "0".repeat(64),
            command: "none".into(),
            note: "a test".into(),
        };
        let bundle = ClosedRowBundle::build(
            &ctx,
            &Request {
                coverage: 0.9,
                provenance: &provenance,
                inputs: &[Input {
                    source: &calibration,
                    source_file: "synthetic-calibration.json",
                    units: ResidualUnits::Hartree,
                    members: &members,
                }],
            },
        )
        .expect("bundle");
        let adopted = |row: Row| {
            let adoption = bundle.adopt("reaction energy", row).expect("adopted");
            assert_eq!(adoption.used, row);
            (
                adoption.estimate.prediction().half_width,
                adoption.evidence.members,
            )
        };
        let (first, second, pooled) = (
            adopted(Row::FirstRow),
            adopted(Row::SecondRow),
            adopted(Row::Pooled),
        );
        assert_eq!((first.1, second.1, pooled.1), (40, 40, 80), "no radical");
        assert!(first.0 < pooled.0 && pooled.0 <= second.0);
        assert!(pooled.0 < 1e-2, "the radicals' 5e-2 is in no model");

        let json = bundle.to_json().expect("json");
        assert!(json.contains(SCHEMA) && json.contains(RULE));
        let sources = [("synthetic-calibration.json", &calibration)];
        ClosedRowBundle::from_json(&ctx, &json, &sources).expect("replays");
        let labelled = json.replacen("\"class\": null", "\"class\": \"first_row\"", 1);
        assert_ne!(labelled, json);
        let refusal =
            ClosedRowBundle::from_json(&ctx, &labelled, &sources).expect_err("a labelled radical");
        assert!(
            refusal.to_string().contains("the label is not"),
            "{refusal}"
        );

        let mut species: BTreeMap<String, Species> = members
            .iter()
            .map(|member| {
                (
                    member.substrate.clone(),
                    Species {
                        multiplicity: member.multiplicity,
                        formula: member.formula.clone(),
                    },
                )
            })
            .collect();
        bundle.hold_to_population(&species).expect("the set's own");
        species.get_mut("C1H2").expect("a member").multiplicity = 3;
        assert!(bundle.hold_to_population(&species).is_err());
    }
}
