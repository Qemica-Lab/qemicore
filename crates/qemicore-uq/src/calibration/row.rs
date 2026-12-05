//! Held-out error models keyed by the heaviest row of a molecule's elements.
//!
//! # What a class is here
//!
//! One rule, [`RULE`]: an observation is **first-row** when every element of
//! the species it is about (its *substrate*) is hydrogen to neon, and
//! **second-row** when its heaviest element is sodium to argon. The elements
//! are part of a job's specification, so a job's class is known before
//! anything is computed and nothing about a result can move it. A substrate
//! with an element past argon has no class under this rule and cannot be a
//! member.
//!
//! No chemistry is inferred. The rule exists because one population measured
//! here — a coupled-cluster composite in a basis without tight d functions —
//! misses hypervalent second-row molecules by several times what it misses
//! first-row ones by, so one pooled width overstates the error of the first
//! and understates the error of the second. The row is the key a
//! specification can decide; whether a particular second-row molecule is
//! hypervalent is not asked, so every second-row molecule takes the width
//! the hypervalent ones set.
//!
//! # Everything else
//!
//! The partition, the per-population fit, the unsupported record, the
//! fallback to the pooled model and the replay are [`classed`](super::classed)'s,
//! written once over [`Rule`]. What that module does not claim, this one does
//! not either: the bound is marginal over exchangeable formula groups of the
//! benchmark, the key was chosen after the benchmark's spread was seen to
//! differ by row, and no job coverage is certified.

use std::collections::BTreeMap;

use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::classed::{self, Bundle, Key, NoEvidence, Rule};

/// Bundle schema.
pub const SCHEMA: &str = "row-class-calibration/1";
/// The rule's versioned name.
pub const RULE: &str = "substrate-heaviest-row/1";

/// Element symbols hydrogen to argon, upper-cased, by atomic number less one.
const SYMBOLS: [&str; 18] = [
    "H", "HE", "LI", "BE", "B", "C", "N", "O", "F", "NE", "NA", "MG", "AL", "SI", "P", "S", "CL",
    "AR",
];
const MAX_TEXT: usize = 1024;

/// A population a model is fitted on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Row {
    /// Substrates of hydrogen to neon only.
    FirstRow,
    /// Substrates whose heaviest element is sodium to argon.
    SecondRow,
    /// Every substrate: the rule not applied.
    Pooled,
}

impl Row {
    /// Every population a bundle holds, in its recorded order.
    pub const ALL: [Self; 3] = [Self::FirstRow, Self::SecondRow, Self::Pooled];

    /// [`RULE`]: the label of a molecule whose heaviest element has this
    /// atomic number. `None` for zero and past argon. Never [`Row::Pooled`].
    #[must_use]
    pub const fn of_atomic_number(heaviest: u32) -> Option<Self> {
        match heaviest {
            1..=10 => Some(Self::FirstRow),
            11..=18 => Some(Self::SecondRow),
            _ => None,
        }
    }

    /// [`RULE`]: the label of a molecule from its atoms' atomic numbers.
    /// `None` for no atoms, and when any is zero or past argon.
    #[must_use]
    pub fn of_atomic_numbers(numbers: impl IntoIterator<Item = u32>) -> Option<Self> {
        let mut heaviest = 0;
        for number in numbers {
            Self::of_atomic_number(number)?;
            heaviest = heaviest.max(number);
        }
        Self::of_atomic_number(heaviest)
    }

    /// Whether a substrate labelled `label` belongs to this population.
    #[must_use]
    pub fn admits(self, label: Self) -> bool {
        self == Self::Pooled || self == label
    }

    /// The class in a sentence.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FirstRow => "first-row",
            Self::SecondRow => "second-row",
            Self::Pooled => "pooled",
        }
    }

    /// The population as an estimator request names it.
    #[must_use]
    pub const fn system_class(self) -> &'static str {
        match self {
            Self::FirstRow => "substrates of hydrogen to neon (substrate-heaviest-row/1)",
            Self::SecondRow => {
                "substrates whose heaviest element is sodium to argon (substrate-heaviest-row/1)"
            }
            Self::Pooled => "substrates of every row to argon, pooled",
        }
    }
}

/// [`RULE`]: the label of a formula as the bundles write one — each element's
/// upper-cased symbol followed by its count, `C2H4O1`, `AL1CL3`.
///
/// # Errors
/// A formula that is not of that form, or that names an element past argon.
pub fn of_formula(formula: &str) -> Result<Row> {
    let malformed = || {
        invalid(format!(
            "{formula:?} is not a formula of upper-cased element symbols each followed by its \
             count"
        ))
    };
    let mut numbers = Vec::new();
    let mut rest = formula;
    while !rest.is_empty() {
        let letters = rest
            .find(|c: char| !c.is_ascii_uppercase())
            .filter(|at| *at > 0)
            .ok_or_else(malformed)?;
        let (symbol, tail) = rest.split_at(letters);
        let digits = tail
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(tail.len());
        if digits == 0 {
            return Err(malformed());
        }
        let number = SYMBOLS
            .iter()
            .position(|known| *known == symbol)
            .ok_or_else(|| {
                invalid(format!(
                    "{formula:?} names {symbol:?}, which is not an element from hydrogen to \
                     argon; {RULE} labels no heavier molecule"
                ))
            })?;
        numbers.push(u32::try_from(number + 1).map_err(|_| malformed())?);
        rest = &tail[digits..];
    }
    Row::of_atomic_numbers(numbers).ok_or_else(malformed)
}

/// One observation and what its label was decided from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    /// The observation's name in its source calibration.
    pub observation: String,
    /// The species the observation is about.
    pub substrate: String,
    /// The substrate's formula: the partition's dependency group, and what
    /// the label is decided from.
    pub formula: String,
    /// The label [`RULE`] gives that formula. Recorded so the file can be
    /// read; recomputed and held to the rule whenever it is loaded.
    pub class: Row,
}

impl Member {
    /// A member with the label [`RULE`] gives its formula.
    ///
    /// # Errors
    /// As [`of_formula`].
    pub fn new(observation: &str, substrate: &str, formula: &str) -> Result<Self> {
        Ok(Self {
            observation: observation.to_owned(),
            substrate: substrate.to_owned(),
            formula: formula.to_owned(),
            class: of_formula(formula)?,
        })
    }
}

/// [`RULE`]: the class is the heaviest row among the substrate's elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HeaviestRow;

impl Rule for HeaviestRow {
    type Class = Row;
    type Member = Member;
    type Evidence = NoEvidence;

    const SCHEMA: &'static str = SCHEMA;
    const RULE: &'static str = RULE;
    const FIELD: &'static str = "row_class_calibration";
    const KIND: &'static str = "row-class bundle";
    const CLASSES: &'static [Row] = &Row::ALL;
    const POOLED: Row = Row::Pooled;
    const POOLED_OVER: &'static str = "over every row";
    const DECLARED_TWICE: &'static str = "two formulas";

    fn label(class: Row) -> &'static str {
        class.label()
    }

    fn system_class(&self, class: Row) -> Result<String> {
        Ok(class.system_class().to_owned())
    }

    fn key(member: &Member) -> Key<'_> {
        Key {
            observation: &member.observation,
            substrate: &member.substrate,
            formula: &member.formula,
        }
    }

    fn admits(class: Row, member: &Member) -> bool {
        class.admits(member.class)
    }

    fn same_declaration(a: &Member, b: &Member) -> bool {
        a.formula == b.formula
    }

    fn check_label(&self, member: &Member) -> std::result::Result<(), String> {
        if member.formula.len() > MAX_TEXT {
            return Err(format!(
                "{:?} has a formula over {MAX_TEXT} bytes",
                member.observation
            ));
        }
        match of_formula(&member.formula) {
            Ok(class) if class == member.class => Ok(()),
            Ok(class) => Err(format!(
                "{:?} is labelled {} and the formula {:?} of its substrate {:?} makes it {}; the \
                 label is not {RULE}'s",
                member.observation,
                member.class.label(),
                member.formula,
                member.substrate,
                class.label()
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
pub type RowBundle = Bundle<HeaviestRow>;

impl Bundle<HeaviestRow> {
    /// Build a bundle under [`RULE`].
    ///
    /// # Errors
    /// As [`Bundle::build_under`].
    pub fn build(ctx: &qemicore_common::ctx::Ctx, request: &Request<'_>) -> Result<Self> {
        Self::build_under(ctx, HeaviestRow, request)
    }

    /// Hold every recorded substrate to the benchmark set: it must be a
    /// species of the set with the recorded formula.
    ///
    /// # Errors
    /// The first member that is not, by name.
    pub fn hold_to_population(&self, formulas: &BTreeMap<String, String>) -> Result<()> {
        let population = &self.provenance().population;
        for (quantity, record) in self.quantities() {
            for member in &record.members {
                if formulas.get(&member.substrate) != Some(&member.formula) {
                    return Err(invalid(format!(
                        "{quantity}: {:?} is recorded with formula {:?}, and {population} declares \
                         {:?}",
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
        field: "row_class_calibration".into(),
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

    /// The label is the heaviest row, from atomic numbers and from a
    /// formula alike; nothing past argon has one.
    #[test]
    fn the_label_is_the_heaviest_row() {
        assert_eq!(Row::of_atomic_numbers([8, 1, 1]), Some(Row::FirstRow));
        assert_eq!(Row::of_atomic_numbers([10]), Some(Row::FirstRow));
        assert_eq!(Row::of_atomic_numbers([16, 8, 8]), Some(Row::SecondRow));
        assert_eq!(Row::of_atomic_numbers([11, 17]), Some(Row::SecondRow));
        assert_eq!(Row::of_atomic_numbers([35, 1]), None, "past argon");
        assert_eq!(Row::of_atomic_numbers([0, 1]), None);
        assert_eq!(Row::of_atomic_numbers([]), None);
        for (formula, row) in [
            ("C2H4O1", Row::FirstRow),
            ("H2", Row::FirstRow),
            ("B1F3", Row::FirstRow),
            ("AL1CL3", Row::SecondRow),
            ("C1CL2", Row::SecondRow),
            ("F4SI1", Row::SecondRow),
            ("O3S1", Row::SecondRow),
        ] {
            assert_eq!(of_formula(formula).expect(formula), row, "{formula}");
        }
        for formula in ["", "C2h4", "C", "2C", "BR1H1", "C1 O1", "XX1"] {
            assert!(of_formula(formula).is_err(), "{formula:?}");
        }
        assert!(Row::Pooled.admits(Row::SecondRow) && !Row::FirstRow.admits(Row::SecondRow));
    }

    /// Two populations with different spreads, forty formulas each.
    fn synthetic() -> (Calibration, Vec<Member>) {
        let mut names = Vec::new();
        let mut residuals = Vec::new();
        let mut members = Vec::new();
        for k in 0..40_u32 {
            for (formula, width) in [
                (format!("C{}H2", k + 1), 1e-3),
                (format!("S{}H2", k + 1), 8e-3),
            ] {
                let name = format!("reaction {formula}");
                // A fixed, sign-alternating spread: no randomness in a test.
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                residuals.push(sign * width * f64::from(k + 1) / 40.0);
                members.push(Member::new(&name, &formula, &formula).expect("member"));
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

    fn provenance() -> Provenance {
        Provenance {
            population: "synthetic".into(),
            population_file: "synthetic.json".into(),
            population_blake3: "0".repeat(64),
            command: "none".into(),
            note: "a test".into(),
        }
    }

    /// **Each row gets its own model, and the pooled one is between them.**
    /// The bundle replays from its source, and a flipped label is refused.
    #[test]
    fn each_row_is_fitted_on_its_own_members() {
        let ctx = Ctx::new();
        let (calibration, members) = synthetic();
        let provenance = provenance();
        let bundle = RowBundle::build(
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
        let width = |row: Row| {
            let adoption = bundle.adopt("reaction energy", row).expect("adopted");
            assert_eq!(adoption.used, row);
            assert!(adoption.fallback.is_none());
            adoption.estimate.prediction().half_width
        };
        let (first, second, pooled) = (
            width(Row::FirstRow),
            width(Row::SecondRow),
            width(Row::Pooled),
        );
        assert!(
            first < pooled && pooled <= second,
            "{first} {pooled} {second}"
        );
        assert!(second > 5.0 * first);

        let json = bundle.to_json().expect("json");
        assert!(json.contains(SCHEMA) && json.contains(RULE));
        let sources = [("synthetic-calibration.json", &calibration)];
        RowBundle::from_json(&ctx, &json, &sources).expect("replays");
        let flipped = json.replacen("\"class\": \"second_row\"", "\"class\": \"first_row\"", 1);
        assert_ne!(flipped, json);
        let refusal = RowBundle::from_json(&ctx, &flipped, &sources).expect_err("a flipped label");
        assert!(
            refusal.to_string().contains("the label is not"),
            "{refusal}"
        );

        let mut formulas: BTreeMap<String, String> = members
            .iter()
            .map(|member| (member.substrate.clone(), member.formula.clone()))
            .collect();
        bundle
            .hold_to_population(&formulas)
            .expect("the set's formulas");
        formulas.insert("C1H2".into(), "C1H4".into());
        assert!(bundle.hold_to_population(&formulas).is_err());
    }
}
