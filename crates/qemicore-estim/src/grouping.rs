//! Partitioning Pauli strings into simultaneously measurable groups.
//!
//! Strings that commute can be read from the same shots. Two notions of
//! "commute" are offered, and they differ in what the measurement costs:
//!
//! - **Qubit-wise commuting** ([`Commutation::QubitWise`]): on every qubit the
//!   two strings carry the same Pauli or one carries the identity. A group is
//!   then measured after single-qubit rotations only — `H` for `X`, `S†` then
//!   `H` for `Y`.
//! - **Fully commuting** ([`Commutation::General`]): the strings commute as
//!   operators. A group is measured after the entangling Clifford circuit of
//!   [`crate::clifford::diagonalise`], at most `O(n²)` two-qubit gates. Groups
//!   are fewer and larger; the circuit is the price.
//!
//! # The colouring
//!
//! Minimum grouping is minimum clique cover, which is NP-hard, so this is the
//! sorted-insertion heuristic: strings are taken in descending weight, ties
//! broken by the canonical order of the strings, and each joins the first
//! existing group it is compatible with or opens a new one. The order is a
//! function of the input alone, so the grouping is reproducible.
//!
//! # The covering proof
//!
//! [`Output::verify`] re-derives, from the groups as returned, that every
//! requested string lies in exactly one group and that each group's circuit
//! maps each of its members to the stored `±Z_m`. [`run`] calls it before
//! returning, so a grouping that reaches a caller has passed it.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::PauliString;
use qemicore_qir::circuit::Circuit;
use qemicore_tensor::workspace::Reservation;

use crate::clifford::{self, Diagonal};
use crate::observable::within;

/// Most distinct strings one qubit-wise grouping accepts.
pub const MAX_TERMS: usize = 1 << 16;

/// Most distinct strings one fully-commuting grouping accepts. Lower than
/// [`MAX_TERMS`] because a candidate is checked against every member of a
/// group, not against one basis string.
pub const MAX_GENERAL_TERMS: usize = 1 << 13;

/// Which strings may share a group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Commutation {
    /// Qubit-wise commuting: single-qubit basis changes only.
    #[default]
    QubitWise,
    /// Fully commuting: an entangling Clifford basis change.
    General,
}

/// How to group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Options {
    /// The compatibility relation.
    pub commutation: Commutation,
}

/// One string of a group and its image under the group's circuit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Member {
    /// The string.
    pub string: PauliString,
    /// The weight it was given, which ordered the insertion.
    pub weight: f64,
    /// `circuit · string · circuit† = ±Z_mask`.
    pub image: Diagonal,
}

/// Strings measured by one setting.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    /// The members, in insertion order.
    pub members: Vec<Member>,
    /// The basis change; every qubit is measured in `Z` after it.
    pub circuit: Circuit,
}

/// What [`Output::verify`] established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coverage {
    /// Strings requested.
    pub requested: usize,
    /// Strings found in exactly one group with a verified diagonal image.
    pub covered: usize,
    /// Number of groups.
    pub groups: usize,
}

/// A grouping and where each string went.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// Register size.
    pub qubits: usize,
    /// The relation the groups satisfy.
    pub commutation: Commutation,
    /// The groups, in the order they were opened.
    pub groups: Vec<Group>,
    /// The covering proof, as verified before return.
    pub coverage: Coverage,
    location: BTreeMap<PauliString, (usize, usize)>,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "grouping".into(),
        message,
    }
}

fn internal(message: String) -> QError {
    QError::Internal {
        location: "qemicore_estim::grouping".into(),
        message,
    }
}

/// Whether `string` agrees with `basis` wherever both act.
fn fits_basis(basis: PauliString, string: PauliString) -> bool {
    let common = (basis.x | basis.z) & (string.x | string.z);
    (basis.x ^ string.x) & common == 0 && (basis.z ^ string.z) & common == 0
}

impl Output {
    /// The group and the position within it of `string`.
    #[must_use]
    pub fn locate(&self, string: &PauliString) -> Option<(usize, usize)> {
        self.location.get(string).copied()
    }

    /// Re-derive the covering proof from the groups.
    ///
    /// # Errors
    /// [`QError::Internal`] naming the first string that is missing, appears
    /// twice, is not mapped to its stored image by its group's circuit, or —
    /// for a qubit-wise grouping — shares a group with a string it does not
    /// qubit-wise commute with.
    pub fn verify(&self, requested: &[PauliString]) -> Result<Coverage> {
        let mut seen: BTreeMap<PauliString, usize> = BTreeMap::new();
        for group in &self.groups {
            let mut basis = PauliString::IDENTITY;
            for member in &group.members {
                *seen.entry(member.string).or_insert(0) += 1;
                let image = clifford::diagonal_image(&group.circuit, member.string)?;
                if image != Some(member.image) {
                    return Err(internal(format!(
                        "the circuit of a group does not map {} to its stored image",
                        member.string.label(self.qubits)
                    )));
                }
                if self.commutation == Commutation::QubitWise {
                    if !fits_basis(basis, member.string) {
                        return Err(internal(format!(
                            "{} does not qubit-wise commute with its group",
                            member.string.label(self.qubits)
                        )));
                    }
                    basis.x |= member.string.x;
                    basis.z |= member.string.z;
                }
            }
        }
        let mut covered = 0;
        for string in requested {
            match seen.get(string) {
                Some(1) => covered += 1,
                Some(count) => {
                    return Err(internal(format!(
                        "{} is measured by {count} groups",
                        string.label(self.qubits)
                    )));
                }
                None => {
                    return Err(internal(format!(
                        "{} is measured by no group",
                        string.label(self.qubits)
                    )));
                }
            }
        }
        if seen.len() != requested.len() {
            return Err(internal(format!(
                "{} strings are grouped but {} were requested",
                seen.len(),
                requested.len()
            )));
        }
        Ok(Coverage {
            requested: requested.len(),
            covered,
            groups: self.groups.len(),
        })
    }
}

/// A group under construction.
struct Open {
    members: Vec<(PauliString, f64)>,
    /// Union of the members, meaningful for qubit-wise groups.
    basis: PauliString,
}

impl Open {
    fn admits(&self, commutation: Commutation, string: PauliString) -> bool {
        match commutation {
            Commutation::QubitWise => fits_basis(self.basis, string),
            Commutation::General => self.members.iter().all(|(m, _)| m.commutes(&string)),
        }
    }
}

fn validate(qubits: usize, terms: &[(PauliString, f64)], options: Options) -> Result<()> {
    if qubits > 64 {
        return Err(QError::Unsupported {
            what: format!("grouping Pauli strings on {qubits} qubits"),
            hint: Some("Pauli strings are two 64-bit masks".into()),
        });
    }
    let ceiling = match options.commutation {
        Commutation::QubitWise => MAX_TERMS,
        Commutation::General => MAX_GENERAL_TERMS,
    };
    if terms.len() > ceiling {
        return Err(QError::Unsupported {
            what: format!("grouping {} Pauli strings", terms.len()),
            hint: Some(format!(
                "this grouping stops at {ceiling} strings; the qubit-wise relation admits \
                 {MAX_TERMS} and the fully commuting one {MAX_GENERAL_TERMS}"
            )),
        });
    }
    let mut seen = BTreeSet::new();
    for (string, weight) in terms {
        if *string == PauliString::IDENTITY {
            return Err(invalid(
                "the identity needs no measurement and cannot be grouped".into(),
            ));
        }
        if !within(qubits, string) {
            return Err(invalid(format!(
                "a string acts outside the register of {qubits} qubits"
            )));
        }
        if !(weight.is_finite() && *weight >= 0.0) {
            return Err(invalid(format!(
                "the weight of {} is {weight}, not a non-negative number",
                string.label(qubits)
            )));
        }
        if !seen.insert(*string) {
            return Err(invalid(format!("{} is listed twice", string.label(qubits))));
        }
    }
    Ok(())
}

fn close(qubits: usize, commutation: Commutation, open: Open) -> Result<Group> {
    let strings: Vec<PauliString> = open.members.iter().map(|(s, _)| *s).collect();
    let (circuit, images) = match commutation {
        Commutation::QubitWise => {
            let circuit = clifford::local_basis_change(qubits, open.basis)?;
            let mut images = Vec::with_capacity(strings.len());
            for string in &strings {
                let image = clifford::diagonal_image(&circuit, *string)?.ok_or_else(|| {
                    internal(format!(
                        "a single-qubit basis change left {} off the diagonal",
                        string.label(qubits)
                    ))
                })?;
                images.push(image);
            }
            (circuit, images)
        }
        Commutation::General => {
            let out = clifford::diagonalise(qubits, &strings)?;
            (out.circuit, out.images)
        }
    };
    let members = open
        .members
        .into_iter()
        .zip(images)
        .map(|((string, weight), image)| Member {
            string,
            weight,
            image,
        })
        .collect();
    Ok(Group { members, circuit })
}

/// One group over `members`, which must be mutually compatible under
/// `commutation`, with its circuit and images: what [`run`] does to each
/// group it has filled. For [`crate::coefficient_splitting`], whose groups
/// share strings.
pub(crate) fn close_members(
    qubits: usize,
    commutation: Commutation,
    members: Vec<(PauliString, f64)>,
) -> Result<Group> {
    let mut basis = PauliString::IDENTITY;
    for (string, _) in &members {
        basis.x |= string.x;
        basis.z |= string.z;
    }
    close(qubits, commutation, Open { members, basis })
}

impl Output {
    /// A grouping whose groups may share strings, for
    /// [`crate::coefficient_splitting`]. [`Output::locate`] names the first
    /// group that holds a string; `coverage` is the caller's own proof, since
    /// [`Output::verify`] is the proof of a partition and refuses a string
    /// measured twice.
    pub(crate) fn overlapping(
        qubits: usize,
        commutation: Commutation,
        groups: Vec<Group>,
        coverage: Coverage,
    ) -> Self {
        let mut location = BTreeMap::new();
        for (g, group) in groups.iter().enumerate() {
            for (m, member) in group.members.iter().enumerate() {
                location.entry(member.string).or_insert((g, m));
            }
        }
        Self {
            qubits,
            commutation,
            groups,
            coverage,
            location,
        }
    }
}

/// Group `terms` — distinct non-identity strings, each with a non-negative
/// weight that orders the insertion — into simultaneously measurable sets.
///
/// # Errors
/// [`QError::InvalidInput`] for an identity string, a repeated string, a
/// string outside the register or a weight that is negative or not finite;
/// [`QError::Unsupported`] above 64 qubits, above [`MAX_TERMS`] strings, or
/// above [`MAX_GENERAL_TERMS`] for the fully commuting relation;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`]; [`QError::Internal`] if
/// the covering proof fails.
pub fn run(
    ctx: &Ctx,
    qubits: usize,
    terms: &[(PauliString, f64)],
    options: &Options,
) -> Result<Output> {
    ctx.check_cancelled()?;
    validate(qubits, terms, *options)?;
    // Sorted copy, open groups, members and the location map: under 200 bytes
    // a string.
    let _memory = Reservation::new(ctx, 200 * terms.len() as u64)?;

    let mut order = terms.to_vec();
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    let mut open: Vec<Open> = Vec::new();
    for (count, &(string, weight)) in order.iter().enumerate() {
        if count.is_multiple_of(1024) {
            ctx.check_cancelled()?;
        }
        let slot = open
            .iter()
            .position(|group| group.admits(options.commutation, string));
        let group = if let Some(slot) = slot {
            &mut open[slot]
        } else {
            open.push(Open {
                members: Vec::new(),
                basis: PauliString::IDENTITY,
            });
            open.last_mut()
                .ok_or_else(|| internal("a group vanished".into()))?
        };
        group.members.push((string, weight));
        group.basis.x |= string.x;
        group.basis.z |= string.z;
    }

    let mut groups = Vec::with_capacity(open.len());
    let mut location = BTreeMap::new();
    for (g, group) in open.into_iter().enumerate() {
        ctx.check_cancelled()?;
        let closed = close(qubits, options.commutation, group)?;
        for (m, member) in closed.members.iter().enumerate() {
            location.insert(member.string, (g, m));
        }
        groups.push(closed);
    }
    let mut output = Output {
        qubits,
        commutation: options.commutation,
        groups,
        coverage: Coverage {
            requested: terms.len(),
            covered: 0,
            groups: 0,
        },
        location,
    };
    let requested: Vec<PauliString> = terms.iter().map(|(s, _)| *s).collect();
    output.coverage = output.verify(&requested)?;
    Ok(output)
}
