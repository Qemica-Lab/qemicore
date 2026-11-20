//! Targets in the answer's units: the inverse of each relation.
//!
//! The accuracy contract takes a tolerance on an energy, because energy is
//! what its ladder climbs. A user states a tolerance on an answer: "factor of 2
//! in k(298 K)", "±0.5 pKa units", "±30 mV". Each relation in this layer maps
//! the governing free-energy difference to its answer monotonically and in
//! closed form, so the inverse is exact:
//!
//! | target                | tolerance on the free-energy difference |
//! |-----------------------|------------------------------------------|
//! | factor `f` in `k`     | `k_BT ln f`                              |
//! | factor `f` in `K`     | `k_BT ln f`                              |
//! | `±x` pKa units        | `x · k_BT ln 10`                         |
//! | `±V` volts            | `n · V` electronvolts                    |
//! | `±ε` of an energy     | `ε`                                      |
//!
//! [`parse`] reads the string, [`resolve`] inverts the relation, and [`run`]
//! compares the tolerance with a propagated budget and says which term has to
//! shrink, and by how much.
//!
//! # The grammar
//!
//! A number and a unit, as the contract's own `"1 kcal/mol"`: the split is at
//! the first letter or `/` that is not a decimal exponent, the unit is
//! case-insensitive, and the same energy units are accepted — `kcal/mol`,
//! `kJ/mol`, `eV`, `mHa`, `Ha` and their short forms. To those are added `pKa`
//! (optionally `pKa units`), `V` and `mV`. A leading `±`, `+/-` or `+-` is
//! allowed and means nothing: every target is two-sided.
//!
//! One form is not a number and a unit: `factor of N in k` for a rate constant
//! and `factor of N in K` for an equilibrium constant, optionally with the
//! temperature, `k(298 K)`. Here alone case matters, because chemistry spells
//! the two constants with the same letter; `rate` and `Keq` are accepted for
//! anyone who would rather not rely on it.
//!
//! # A stated temperature is checked, not assumed
//!
//! `k(298 K)` names the rate at 298 K. It is resolved against a relation at
//! any temperature within [`TEMPERATURE_MATCH_KELVIN`] of the one it names —
//! so a `factor of 2 in k(298 K)` resolves against the default
//! 298.15 K — and the tolerance is then that of the relation's own
//! temperature, with [`temperature_match`] the statement a result carries
//! that the two differed. A temperature further away is refused: it names a
//! different rate. Half a kelvin is the width of the habit of writing room
//! temperature as 298 K rather than 298.15 K, and it moves `k_BT ln f` by
//! under 0.2 %, far below the resolution of any factor a target names.
//!
//! # Which term must shrink
//!
//! For an unmet target every source of the budget gets a [`Requirement`]: the
//! factor it alone would have to shrink by for the composed interval to meet
//! the tolerance with the others unchanged, found by bisection on the budget's
//! own composition rule rather than by a formula per rule. Where even removing
//! it would not suffice, that is what is reported, with the interval that would
//! remain. The uniform factor by which *every* term would have to shrink is
//! exact for all three rules, which are homogeneous of degree one.
//!
//! # A reference's width counts
//!
//! A potential is stated against a reference electrode and a relative pKa
//! against a reference acid; each reference carries a literature range of its
//! own that acts on the answer and not on the free energy. [`assess`] compares
//! the target with [`answer_budget`] — the answer on the free-energy scale,
//! reference terms included — so that the absolute SHE potential's range
//! (4.28 to 4.44 V, [`super::references`]) decides a millivolt target when it
//! should, and is named as the term to improve when it dominates. [`run`]
//! keeps comparing exactly the budget it is handed.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, TermKind};
use qemicore_common::units::{Energy, HARTREE_PER_EV};
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, Route, Source, linear};

use super::{invalid, kt, same};

/// Bisections that locate the factor a single term must shrink by.
const SHRINK_BISECTIONS: usize = 200;

/// How far, in kelvin, a temperature named in a target may lie from the
/// relation's and still name the same answer. See the module documentation.
pub const TEMPERATURE_MATCH_KELVIN: f64 = 0.5;

/// A tolerance in the units of an answer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    /// A tolerance on the governing energy itself, Hartree.
    Energy {
        /// The tolerance, Hartree.
        hartree: f64,
    },
    /// A rate constant known to within this factor either way.
    RateFactor {
        /// The factor, above one.
        factor: f64,
        /// The temperature the target names, if it names one.
        temperature: Option<f64>,
    },
    /// An equilibrium constant known to within this factor either way.
    EquilibriumFactor {
        /// The factor, above one.
        factor: f64,
        /// The temperature the target names, if it names one.
        temperature: Option<f64>,
    },
    /// A pKa known to within this many units either way.
    Pka {
        /// The tolerance in pKa units.
        units: f64,
    },
    /// A potential known to within this many volts either way.
    Potential {
        /// The tolerance in volts.
        volts: f64,
    },
}

/// The relation an answer came from, with what its inverse needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Relation {
    /// The answer is the energy itself.
    Energy,
    /// `k ∝ exp(−ΔG‡/k_BT)` at this temperature, Kelvin.
    Rate {
        /// Temperature, Kelvin.
        temperature: f64,
    },
    /// `K = exp(−ΔG°/k_BT)` at this temperature, Kelvin.
    Equilibrium {
        /// Temperature, Kelvin.
        temperature: f64,
    },
    /// `pKa = ΔG°/(k_BT ln 10)` at this temperature, Kelvin.
    Pka {
        /// Temperature, Kelvin.
        temperature: f64,
    },
    /// `E° = −ΔG°/(nF)` for this many electrons.
    Potential {
        /// Electrons transferred.
        electrons: u32,
    },
}

/// What one error source would have to do for a target to be met.
#[derive(Debug, Clone, PartialEq)]
pub struct Requirement {
    /// The source's identity.
    pub id: String,
    /// Which approximation it accounts for.
    pub kind: TermKind,
    /// Its present reach on the governing energy, Hartree: the larger side.
    pub current: f64,
    /// The reach it must come down to, Hartree, with every other source
    /// unchanged. `None` when removing it entirely would still not meet the
    /// target.
    pub required: Option<f64>,
    /// The budget's half-width were this source removed entirely, Hartree.
    pub floor: f64,
}

/// A target compared with a budget.
#[derive(Debug, Clone, PartialEq)]
pub struct Assessment {
    /// The target, as parsed.
    pub target: Target,
    /// The relation it was resolved against.
    pub relation: Relation,
    /// The tolerance on the governing free-energy difference, Hartree.
    pub tolerance: f64,
    /// The budget's half-width, Hartree: the larger of its two sides. `None`
    /// for an incomplete budget, which has no interval.
    pub achieved: Option<f64>,
    /// Whether the budget meets the target. Never true for an incomplete one.
    pub met: bool,
    /// The basis the verdict rests on: the budget's weakest.
    pub basis: Option<ConfidenceBasis>,
    /// The factor by which every source together would have to shrink:
    /// `tolerance / achieved`, below one exactly when the target is unmet.
    pub uniform_scale: Option<f64>,
    /// For an unmet target, one entry per source, in the order of the
    /// budget's dominant-term report: the first is the energy to improve.
    pub requirements: Vec<Requirement>,
    /// The identity of the budget's dominant source, met or not: the
    /// reference electrode's literature range, for a potential whose budget
    /// it dominates. `None` for an incomplete budget or one of zero width.
    pub dominant: Option<String>,
}

/// Read a target string. See the module documentation for the grammar.
///
/// # Errors
/// Returns [`QError::InvalidInput`], naming the forms that work, for an
/// unparseable number, an unknown unit, a non-positive tolerance or a factor
/// that is not above one.
pub fn parse(text: &str) -> Result<Target> {
    let trimmed = text.trim();
    let body = ["±", "+/-", "+-"]
        .iter()
        .find_map(|sign| trimmed.strip_prefix(sign))
        .unwrap_or(trimmed)
        .trim();
    if let Some(rest) = strip_word(body, "factor") {
        return parse_factor(trimmed, strip_word(rest, "of").unwrap_or(rest));
    }
    let split = body
        .char_indices()
        .find(|&(at, c)| (c.is_alphabetic() || c == '/') && !is_exponent(body, at))
        .map(|(at, _)| at)
        .ok_or_else(|| bad_target(trimmed, "no unit"))?;
    let (number, unit) = body.split_at(split);
    let value = positive(trimmed, number)?;
    let unit = unit.split_whitespace().collect::<Vec<_>>().join(" ");
    Ok(match unit.to_ascii_lowercase().as_str() {
        "kcal/mol" | "kcal" => Target::Energy {
            hartree: Energy::kcal_per_mol(value).as_hartree(),
        },
        "kj/mol" | "kj" => Target::Energy {
            hartree: Energy::kj_per_mol(value).as_hartree(),
        },
        "ev" => Target::Energy {
            hartree: Energy::electronvolt(value).as_hartree(),
        },
        "mha" | "mhartree" => Target::Energy {
            hartree: value * 1e-3,
        },
        "ha" | "hartree" | "au" => Target::Energy { hartree: value },
        "pka" | "pka unit" | "pka units" => Target::Pka { units: value },
        "v" => Target::Potential { volts: value },
        "mv" => Target::Potential {
            volts: value * 1e-3,
        },
        other => return Err(bad_target(trimmed, &format!("unknown unit {other:?}"))),
    })
}

/// The tolerance on the governing free-energy difference that `target` means
/// for `relation`, in Hartree.
///
/// # Errors
/// Returns [`QError::InvalidInput`] when the target is not in the units of the
/// relation's answer, names a temperature other than the relation's, or the
/// relation's temperature or electron count is not positive.
pub fn resolve(target: &Target, relation: &Relation) -> Result<f64> {
    let thermal = |temperature: f64| -> Result<f64> {
        if temperature.is_finite() && temperature > 0.0 {
            Ok(kt(temperature))
        } else {
            Err(invalid(
                "target.relation",
                format!("the temperature must be positive and finite, got {temperature} K"),
            ))
        }
    };
    let named = |stated: Option<f64>, actual: f64| -> Result<()> {
        match stated {
            Some(t) if !same(t, actual) && (t - actual).abs() > TEMPERATURE_MATCH_KELVIN => {
                Err(invalid(
                    "target",
                    format!(
                        "the target names {t} K and the answer was computed at {actual} K, \
                         more than the {TEMPERATURE_MATCH_KELVIN} K a named temperature may \
                         differ by. They are different rates; state the target at {actual} K, \
                         or without a temperature"
                    ),
                ))
            }
            _ => Ok(()),
        }
    };
    let tolerance = match (*target, *relation) {
        (Target::Energy { hartree }, _) => hartree,
        (
            Target::RateFactor {
                factor,
                temperature,
            },
            Relation::Rate { temperature: at },
        )
        | (
            Target::EquilibriumFactor {
                factor,
                temperature,
            },
            Relation::Equilibrium { temperature: at },
        ) => {
            named(temperature, at)?;
            thermal(at)? * factor.ln()
        }
        (Target::Pka { units }, Relation::Pka { temperature }) => {
            units * thermal(temperature)? * std::f64::consts::LN_10
        }
        (Target::Potential { volts }, Relation::Potential { electrons }) => {
            if electrons == 0 {
                return Err(invalid(
                    "target.relation",
                    "a potential transfers at least one electron".into(),
                ));
            }
            f64::from(electrons) * volts * HARTREE_PER_EV
        }
        (target, relation) => {
            return Err(invalid(
                "target",
                format!(
                    "the target {target:?} is not in the units of the answer {relation:?}; a \
                     rate takes \"factor of N in k\", an equilibrium constant \"factor of N in \
                     K\", a pKa \"N pKa units\", a potential \"N mV\", and any of them an energy"
                ),
            ));
        }
    };
    if tolerance.is_finite() && tolerance > 0.0 {
        Ok(tolerance)
    } else {
        Err(invalid(
            "target",
            format!("the target {target:?} resolves to a tolerance of {tolerance} Ha"),
        ))
    }
}

/// The statement a result carries when `target` names a temperature that
/// differs from `relation`'s but lies within [`TEMPERATURE_MATCH_KELVIN`] of
/// it; `None` when it names none, names the same one, or the relation has no
/// temperature. Whether the target resolves at all is [`resolve`]'s to say.
#[must_use]
pub fn temperature_match(target: &Target, relation: &Relation) -> Option<String> {
    let stated = match *target {
        Target::RateFactor { temperature, .. } | Target::EquilibriumFactor { temperature, .. } => {
            temperature?
        }
        _ => return None,
    };
    let actual = match *relation {
        Relation::Rate { temperature }
        | Relation::Equilibrium { temperature }
        | Relation::Pka { temperature } => temperature,
        Relation::Energy | Relation::Potential { .. } => return None,
    };
    (!same(stated, actual) && (stated - actual).abs() <= TEMPERATURE_MATCH_KELVIN).then(|| {
        format!(
            "the target names {stated} K and the answer is at {actual} K: accepted as the same \
             temperature, within the {TEMPERATURE_MATCH_KELVIN} K a named temperature may \
             differ by, and the tolerance is resolved at {actual} K"
        )
    })
}

/// The free-energy scale of one unit of a *linear* answer: Hartree per pKa
/// unit or per volt, one for an energy.
///
/// [`run`] wants the budget of the governing free energy. A relative pKa or a
/// potential against a reference also carries the reference's own uncertainty,
/// which is in the answer's units and not in the free energy; scaling the
/// answer's propagated interval by this factor ([`energy_equivalent`]) puts
/// both on the energy scale.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a rate or an equilibrium constant, which
/// are not linear in the free energy, and [`QError::InvalidInput`] for a
/// non-positive temperature or electron count.
pub fn energy_per_unit(relation: &Relation) -> Result<f64> {
    match *relation {
        Relation::Energy => Ok(1.0),
        Relation::Pka { .. } => resolve(&Target::Pka { units: 1.0 }, relation),
        Relation::Potential { .. } => resolve(&Target::Potential { volts: 1.0 }, relation),
        Relation::Rate { .. } | Relation::Equilibrium { .. } => Err(QError::Unsupported {
            what: "an energy equivalent of a rate or equilibrium constant".into(),
            hint: Some(
                "pass the free-energy difference the constant was computed from instead".into(),
            ),
        }),
    }
}

/// A linear answer's propagated interval — a pKa, a potential — on the energy
/// scale, so that [`run`] sees every source that acts on the answer.
///
/// # Errors
/// As [`energy_per_unit`], and [`QError::Unsupported`] when `answer` was not
/// propagated by the linear route.
pub fn energy_equivalent(
    ctx: &Ctx,
    relation: &Relation,
    answer: &Propagated,
) -> Result<Propagated> {
    let scale = energy_per_unit(relation)?;
    let quantity = answer.as_quantity()?;
    linear::run(
        ctx,
        &format!("{} (energy equivalent)", answer.label),
        &[(scale, &quantity)],
        0.0,
        answer.combination,
    )
}

/// Compare `target` with the budget of the governing free-energy difference.
///
/// `budget` is that difference as the relation's result reports it —
/// `Rate::free_energy_of_activation`, `Equilibrium::free_energy` and so on —
/// or an [`energy_equivalent`]: a linear-route quantity in Hartree.
///
/// # Errors
/// Returns everything [`resolve`] does; [`QError::Unsupported`] when `budget`
/// was not propagated by the linear route; and propagates cancellation.
pub fn run(
    ctx: &Ctx,
    target: &Target,
    relation: &Relation,
    budget: &Propagated,
) -> Result<Assessment> {
    ctx.check_cancelled()?;
    let tolerance = resolve(target, relation)?;
    if budget.route != Route::Linear {
        return Err(QError::Unsupported {
            what: format!(
                "assessing a target against {:?}, which is not a linearly propagated energy",
                budget.label
            ),
            hint: Some("pass the governing free-energy difference, in Hartree".into()),
        });
    }
    let mut assessment = Assessment {
        target: *target,
        relation: *relation,
        tolerance,
        achieved: None,
        met: false,
        basis: budget.basis,
        uniform_scale: None,
        requirements: Vec::new(),
        dominant: budget.dominant().map(|c| c.source.id.clone()),
    };
    if !budget.is_complete() {
        return Ok(assessment);
    }
    let achieved = budget.half_width();
    assessment.achieved = Some(achieved);
    assessment.met = achieved <= tolerance;
    assessment.uniform_scale = (achieved > 0.0).then(|| tolerance / achieved);
    if assessment.met {
        return Ok(assessment);
    }

    let sources: Vec<&Source> = budget.contributions.iter().map(|c| &c.source).collect();
    // Half-width of the budget with source `at` scaled by `scale`, composed by
    // the budget's own rule.
    let half_width = |at: usize, scale: f64| -> f64 {
        let terms = sources
            .iter()
            .enumerate()
            .map(|(index, source)| {
                let mut term = source.as_error_term();
                if index == at {
                    term.minus *= scale;
                    term.plus *= scale;
                }
                term
            })
            .collect();
        let (minus, plus) = Budget {
            omitted: Vec::new(),
            terms,
            combination: budget.combination,
        }
        .total();
        minus.max(plus)
    };
    for (at, source) in sources.iter().enumerate() {
        ctx.check_cancelled()?;
        let current = source.minus().max(source.plus());
        let floor = half_width(at, 0.0);
        let required = (floor <= tolerance).then(|| {
            // The half-width is non-decreasing in the scale, so the largest
            // admissible scale is bracketed by 0 (met) and 1 (unmet).
            let (mut low, mut high) = (0.0_f64, 1.0_f64);
            for _ in 0..SHRINK_BISECTIONS {
                let middle = 0.5 * (low + high);
                if middle <= low || middle >= high {
                    break;
                }
                if half_width(at, middle) <= tolerance {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            current * low
        });
        assessment.requirements.push(Requirement {
            id: source.id.clone(),
            kind: source.kind,
            current,
            required,
            floor,
        });
    }
    Ok(assessment)
}

/// The sign that orients a linear answer as its governing free energy:
/// `pKa = +ΔG°/(k_BT ln 10) + …`, `E° = −ΔG°/(nF) − E_ref`.
fn orientation(relation: &Relation) -> f64 {
    match relation {
        Relation::Potential { .. } => -1.0,
        _ => 1.0,
    }
}

/// The budget a target on `relation` must be compared with: every source
/// that acts on the answer, on the scale and in the orientation of the
/// governing free energy.
///
/// For a rate, an equilibrium constant or an energy that is `governing`
/// itself. For a linear answer stated against a reference it is the answer
/// times its energy per unit and its orientation, which holds the reference's
/// own terms beside the free energy's: `ΔG° + nF·E_ref` for a potential (the
/// cell reaction against the electrode), `ΔG° + k_BT ln 10 · pKa_ref` for a
/// relative pKa. Unlike [`energy_equivalent`], the orientation is the free
/// energy's, so an asymmetric reference term keeps the side it acts on.
///
/// # Errors
/// [`QError::Unsupported`] when the answer of a linear relation was not
/// propagated by the linear route; [`QError::InvalidInput`] for a relation
/// whose temperature or electron count is not positive; cancellation.
pub fn answer_budget(
    ctx: &Ctx,
    relation: &Relation,
    answer: &Propagated,
    governing: &Propagated,
) -> Result<Propagated> {
    match relation {
        Relation::Rate { .. } | Relation::Equilibrium { .. } | Relation::Energy => {
            Ok(governing.clone())
        }
        Relation::Pka { .. } | Relation::Potential { .. } => {
            let scale = orientation(relation) * energy_per_unit(relation)?;
            let quantity = answer.as_quantity()?;
            linear::run(
                ctx,
                &format!("{} with the reference's terms", governing.label),
                &[(scale, &quantity)],
                0.0,
                answer.combination,
            )
        }
    }
}

/// Compare `target` with every source that acts on `answer`: [`run`] on
/// [`answer_budget`].
///
/// [`run`] compares a tolerance with the budget it is handed. Handed the
/// governing free energy of a potential, it never sees the reference
/// electrode, whose literature range — `−0.087/+0.16 V` for the named SHE of
/// [`super::references`] — is wider than most targets on its own; a target
/// that range alone exceeds would be called met. Through this entry point
/// the electrode's term is in the budget, `met` is false when it should be,
/// and [`Assessment::dominant`] and the first requirement name it when it
/// dominates. For a rate or an equilibrium constant this is [`run`] on
/// `governing` exactly.
///
/// # Errors
/// Everything [`run`] and [`answer_budget`] return.
pub fn assess(
    ctx: &Ctx,
    target: &Target,
    relation: &Relation,
    answer: &Propagated,
    governing: &Propagated,
) -> Result<Assessment> {
    let budget = answer_budget(ctx, relation, answer, governing)?;
    run(ctx, target, relation, &budget)
}

/// `factor [of] N in k[(T K)]`, after the leading word.
fn parse_factor(whole: &str, rest: &str) -> Result<Target> {
    let (number, symbol) = rest
        .split_once(" in ")
        .ok_or_else(|| bad_target(whole, "a factor needs to say of what: \"in k\" or \"in K\""))?;
    let factor = positive(whole, number)?;
    if factor <= 1.0 {
        return Err(bad_target(
            whole,
            "a factor must be above one; a factor of one is no tolerance at all",
        ));
    }
    let symbol = symbol.trim();
    let (name, temperature) = match symbol.split_once('(') {
        None => (symbol, None),
        Some((name, inside)) => {
            let inside = inside
                .trim()
                .strip_suffix(')')
                .ok_or_else(|| bad_target(whole, "an unclosed parenthesis"))?
                .trim();
            let kelvin = inside
                .strip_suffix('K')
                .ok_or_else(|| bad_target(whole, "the temperature must be in K"))?;
            (name.trim(), Some(positive(whole, kelvin)?))
        }
    };
    match name {
        "k" | "rate" => Ok(Target::RateFactor {
            factor,
            temperature,
        }),
        "K" | "Keq" | "K_eq" => Ok(Target::EquilibriumFactor {
            factor,
            temperature,
        }),
        other => Err(bad_target(
            whole,
            &format!("unknown constant {other:?}; write k for a rate or K for an equilibrium"),
        )),
    }
}

/// `text` without a leading whole word `word`, if it starts with one.
fn strip_word<'a>(text: &'a str, word: &str) -> Option<&'a str> {
    let rest = text.trim_start().strip_prefix(word)?;
    rest.starts_with(char::is_whitespace)
        .then(|| rest.trim_start())
}

/// A positive finite number, or a refusal naming the whole target.
fn positive(whole: &str, number: &str) -> Result<f64> {
    let value: f64 = number
        .trim()
        .parse()
        .map_err(|_| bad_target(whole, "the number does not parse"))?;
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(bad_target(whole, "the tolerance must be positive"))
    }
}

/// Whether the byte at `at` is the `e` of a decimal exponent rather than the
/// start of a unit: after a digit or a point, and before a digit or a signed
/// digit. The same rule the accuracy contract's parser applies, so `1e-3 Ha`
/// is a number and a unit while the `e` of `1 eV` starts the unit.
fn is_exponent(text: &str, at: usize) -> bool {
    let bytes = text.as_bytes();
    let digit = |index: usize| bytes.get(index).is_some_and(u8::is_ascii_digit);
    let mantissa = at
        .checked_sub(1)
        .and_then(|before| bytes.get(before))
        .is_some_and(|b| b.is_ascii_digit() || *b == b'.');
    let signed = matches!(bytes.get(at + 1), Some(b'+' | b'-'));
    matches!(bytes.get(at), Some(b'e' | b'E'))
        && mantissa
        && (digit(at + 1) || (signed && digit(at + 2)))
}

fn bad_target(text: &str, why: &str) -> QError {
    QError::InvalidInput {
        field: "task.target".into(),
        message: format!(
            "cannot read the target {text:?}: {why}. Write a positive number and a unit — an \
             energy (kcal/mol, kJ/mol, eV, mHa, Ha), \"pKa units\", \"mV\" or \"V\" — or a \
             factor: \"factor of 2 in k(298.15 K)\" for a rate, \"factor of 2 in K\" for an \
             equilibrium constant"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_contracts_energy_grammar_is_mirrored() {
        // The cases of `qemicore_workflow::contract::parse_target`.
        let hartree = |text: &str| match parse(text).unwrap() {
            Target::Energy { hartree } => hartree,
            other => panic!("{text:?} parsed as {other:?}"),
        };
        assert!((hartree("1 kcal/mol") - Energy::kcal_per_mol(1.0).as_hartree()).abs() < 1e-18);
        assert!((hartree("4.184 kJ/mol") - hartree("1 kcal")).abs() < 1e-12);
        assert!((hartree("2 mHa") - 2e-3).abs() < 1e-18);
        assert!((hartree("1e-3 Ha") - 1e-3).abs() < 1e-18);
        assert!((hartree("1eV") - Energy::electronvolt(1.0).as_hartree()).abs() < 1e-18);
        assert!((hartree(" 0.5  HARTREE ") - 0.5).abs() < 1e-18);
        assert!((hartree("±1 kcal/mol") - hartree("1 kcal/mol")).abs() < 1e-18);
        for bad in [
            "",
            "1",
            "kcal/mol",
            "-1 kcal/mol",
            "0 Ha",
            "1 furlong",
            "nan Ha",
            "1 e",
        ] {
            let refusal = parse(bad).unwrap_err();
            assert!(
                matches!(&refusal, QError::InvalidInput { field, .. } if field == "task.target")
            );
        }
    }

    #[test]
    fn answer_units_are_read() {
        assert_eq!(parse("±0.5 pKa units").unwrap(), Target::Pka { units: 0.5 });
        assert_eq!(parse("0.5 pka").unwrap(), Target::Pka { units: 0.5 });
        assert_eq!(parse("1 pKa unit").unwrap(), Target::Pka { units: 1.0 });
        assert_eq!(
            parse("+/- 30 mV").unwrap(),
            Target::Potential { volts: 0.03 }
        );
        assert_eq!(parse("0.1 V").unwrap(), Target::Potential { volts: 0.1 });
        assert_eq!(
            parse("factor of 2 in k(298 K)").unwrap(),
            Target::RateFactor {
                factor: 2.0,
                temperature: Some(298.0)
            }
        );
        assert_eq!(
            parse("factor 10 in rate").unwrap(),
            Target::RateFactor {
                factor: 10.0,
                temperature: None
            }
        );
        assert_eq!(
            parse("factor of 1.5 in K( 350.5 K )").unwrap(),
            Target::EquilibriumFactor {
                factor: 1.5,
                temperature: Some(350.5)
            }
        );
        for bad in [
            "factor of 2",
            "factor of 1 in k",
            "factor of 0.5 in k",
            "factor of 2 in q",
            "factor of 2 in k(298)",
            "factor of 2 in k(298 K",
            "factor of two in k",
            "30 mA",
            "0.5 pKa points",
        ] {
            assert!(parse(bad).is_err(), "{bad:?} should be refused");
        }
    }

    #[test]
    fn a_target_in_the_wrong_units_or_at_another_temperature_is_refused() {
        let rate = Relation::Rate {
            temperature: 298.15,
        };
        assert!(resolve(&parse("0.5 pKa units").unwrap(), &rate).is_err());
        assert!(resolve(&parse("30 mV").unwrap(), &rate).is_err());
        assert!(resolve(&parse("factor of 2 in K").unwrap(), &rate).is_err());
        // Within half a kelvin a named temperature is the relation's, and the
        // tolerance is the relation's own: k_BT ln 2 at 298.15 K.
        let near = parse("factor of 2 in k(298 K)").unwrap();
        let exact = parse("factor of 2 in k(298.15 K)").unwrap();
        assert_eq!(
            resolve(&near, &rate).unwrap().to_bits(),
            resolve(&exact, &rate).unwrap().to_bits()
        );
        assert!(
            temperature_match(&near, &rate)
                .is_some_and(|note| note.contains("298 K") && note.contains("298.15 K"))
        );
        assert_eq!(temperature_match(&exact, &rate), None);
        assert!(resolve(&parse("factor of 2 in k(298.7 K)").unwrap(), &rate).is_err());
        assert!(resolve(&parse("factor of 2 in k(297.6 K)").unwrap(), &rate).is_err());
        resolve(&parse("factor of 2 in k(298.6 K)").unwrap(), &rate).unwrap();
        resolve(&exact, &rate).unwrap();
        resolve(&parse("factor of 2 in k").unwrap(), &rate).unwrap();
        resolve(&parse("1 kcal/mol").unwrap(), &rate).unwrap();
        let cold = Relation::Rate { temperature: 0.0 };
        assert!(resolve(&parse("factor of 2 in k").unwrap(), &cold).is_err());
        let none = Relation::Potential { electrons: 0 };
        assert!(resolve(&parse("30 mV").unwrap(), &none).is_err());
        assert!(energy_per_unit(&rate).is_err());
    }
}
