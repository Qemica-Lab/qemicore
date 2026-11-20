//! Property readout: property operators from the classical stack, each
//! estimated as its own observable.
//!
//! # Why not contract the measured density matrix
//!
//! A charge, a dipole component or a spin population is linear in the
//! one-particle matrix, and [`crate::rdm`] estimates that matrix element by
//! element. Contracting the estimate gives the right value and **no error
//! bar**: the elements are read from shared shots, their errors are
//! correlated, and element-wise standard errors do not determine the error
//! of a sum without the covariances. So the property is taken the other way
//! round. The classical stack writes it as a fermionic operator in the
//! active orbital basis (`qemicore_props::operators`), this module maps that
//! operator to one [`Observable`], and the estimators of this crate evaluate
//! the whole combination shot by shot — which is where an honest standard
//! error comes from.
//!
//! # The operator file, `qemicore.active-operators/1`
//!
//! The two crates cannot share a type (properties rank below the quantum
//! stack), so the JSON document is specified in both and both are tested
//! against one committed file. [`read`] accepts exactly this:
//!
//! ```text
//! {
//!   "schema": "qemicore.active-operators/1",
//!   "orbitals": m,                       active orbitals: 2m qubits
//!   "core_orbitals": n_core,             frozen, folded into the constants
//!   "sector": { "alpha": Nα, "beta": Nβ },   active electrons
//!   "contraction": "...",                the fixed sentence of CONTRACTION
//!   "orbital_hash": "<64 hex>",
//!   "fcidump_hash": "<64 hex>" or null,
//!   "operators": [
//!     { "name": "dipole_z", "units": "e*bohr",
//!       "constant": c, "frozen_core": f,
//!       "origin": [x, y, z] or null,
//!       "alpha": [[...], ...],           m rows of m numbers, alpha[p][q]
//!       "beta":  [[...], ...] }
//!   ]
//! }
//! ```
//!
//! An operator denotes
//!
//! ```text
//! constant + Σ_pq ( alpha[p][q] a†_pα a_qα + beta[p][q] a†_pβ a_qβ ),
//! ```
//!
//! whose expectation value is
//! `constant + Σ_pq (alpha[p][q]·Dα[q][p] + beta[p][q]·Dβ[q][p])` in the
//! convention `D[i,j] = ⟨a†_j a_i⟩` of this crate. Active orbital `p` is the
//! FCIDUMP's orbital `p + 1`; its α spin is qubit `2p` and its β spin qubit
//! `2p + 1`. `constant` is the part no active electron contributes — the
//! frozen core's expectation, repeated in `frozen_core`, plus the nuclear
//! term — and is added back to every estimate and reported beside it.
//!
//! Unknown fields, another schema identifier, another `contraction`
//! sentence, a block that is not `m × m`, finite and symmetric, and a
//! repeated name are refused. Numbers are read with `serde_json`'s
//! `float_roundtrip`, so each is the double the writer held.
//!
//! `orbital_hash` identifies the orbitals the operators are written in and
//! `fcidump_hash` the FCIDUMP text written from the same orbitals; both are
//! `qemicore_common::hash::content_hash` as 64 hexadecimal characters, the
//! latter of the text as one string under the schema string
//! [`FCIDUMP_HASH_SCHEMA`]. [`OperatorFile::check`] refuses a file whose
//! orbital count, sector, orbital hash or FCIDUMP hash is not the one the
//! caller holds: operators from other orbitals applied to a state give a
//! plausible wrong number, and nothing downstream could tell.
//!
//! # The mapping
//!
//! Under Jordan–Wigner, `a†_p a_q + a†_q a_p` for `p < q` of one spin is
//! `½(X_p Z⋯Z X_q + Y_p Z⋯Z Y_q)` and `a†_p a_p = ½(1 − Z_p)`. A symmetric
//! one-body operator is therefore a real combination of `2m` single-`Z`
//! strings and `2m(m − 1)` strings of Majorana degree two, built here from
//! the ladder products of [`rdm::Operators`]. Matrix elements at or below
//! [`PRUNE_THRESHOLD`] in magnitude are left out — a symmetry-forbidden
//! element that arrives as `1e-17` would otherwise claim a measurement
//! setting of its own — and the weight left out is reported per property as
//! a bound on what it can change.
//!
//! # The estimators
//!
//! - **Exact**: expectation values on the statevector; every error is zero.
//! - **Grouped Pauli** ([`crate::pauli_estimation`]): all properties are read
//!   from one set of measurement settings and the same shots.
//! - **Fermionic shadows** ([`crate::fermionic_shadows`]): every string above
//!   has Majorana degree two, so a random pairing of the `4m` Majorana
//!   operators hits it with probability `1/(4m − 1)`; the single-snapshot
//!   variance bound of that module is reported with every count.
//!
//! # Covariance between properties
//!
//! Properties read from the same shots are correlated. The estimators report
//! a variance per observable, not a covariance per pair, but the pair is
//! recovered exactly by polarisation: `A + B` and `A − B` are measured as
//! observables of their own from the same shots, and because a sample
//! variance is a quadratic form,
//! `Cov(Â, B̂) = ¼ (Var(Â+B̂) − Var(Â−B̂))` holds for the sample quantities
//! to rounding. [`Options::covariance`] asks for it. The sums and differences
//! contain no new strings, but a weight-proportional shot allocation reads
//! them, so a grouped run with covariances may divide its shots differently
//! from one without; both are unbiased. Without it each property carries its
//! own standard error and nothing is said about a pair.
//!
//! # The account
//!
//! A [`Target`] names a property and an absolute precision in **that
//! property's units** (0.01 e for a charge, 0.01 D for a dipole written in
//! Debye). The account answers how many state preparations make the property
//! that precise with probability `1 − δ`, measured alone, under each
//! estimator, with every count labelled as elsewhere in this crate: a
//! [`Confidence::Bound`] holds for any state and needs only the
//! coefficients; a [`Confidence::Estimate`] is the central limit theorem
//! with a variance — for grouped measurement the exact single-shot variance
//! of the supplied state, which is an oracle a device does not have (a pilot
//! run supplies it in practice), and for shadows the sample variance of the
//! run, when the run was a shadow run. With more than one target a joint
//! account costs all of them at once, each to its own precision, with a
//! union bound over them.
//!
//! The grouped counts are for the grouping and shot allocation of the run
//! when the run was grouped, and for qubit-wise grouping with the
//! weight-proportional allocation otherwise. An account groups the strings
//! of the properties it costs and of no others, so it is the cost of
//! measuring those properties, not of repeating a run that measured more.
//!
//! # Forces are costed, not read out
//!
//! There is no force here. A Hellmann–Feynman force is the expectation of a
//! derivative Hamiltonian, which needs derivative integrals and the
//! two-particle matrix, and in an atom-centred basis the gradient has Pulay
//! terms that are not Hellmann–Feynman terms. [`crate::force_cost`] reports
//! what estimating one would cost; this module reads out one-body
//! properties only.
//!
//! # Limits
//!
//! [`rdm::MAX_SPIN_ORBITALS`] qubits — eight active orbitals;
//! [`MAX_PROPERTIES`] properties in one run and
//! [`MAX_COVARIANCE_PROPERTIES`] when covariances are asked for. Pure states
//! on a simulator; no noise model.

use std::collections::BTreeSet;

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use qemicore_common::{QError, Result};
use qemicore_ops::PauliString;
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;
use serde::Deserialize;

use crate::observable::Observable;
use crate::stats::{self, Confidence};
use crate::{fermionic_shadows, grouping, pauli_estimation, rdm, snapshot};

/// The schema identifier of the operator file.
pub const SCHEMA: &str = "qemicore.active-operators/1";

/// The schema string the FCIDUMP hash is taken under.
pub const FCIDUMP_HASH_SCHEMA: &str = "qemicore.active-operators/1/fcidump";

/// The sentence every operator file carries in its `contraction` field.
pub const CONTRACTION: &str = "value = constant + sum_pq (alpha[p][q]*Da[q][p] + \
                               beta[p][q]*Db[q][p]), D[p][q] = <a+_q a_p> per spin over the \
                               active orbitals";

/// Most active orbitals an operator file may describe.
pub const MAX_FILE_ORBITALS: usize = 256;

/// Most operators an operator file may hold.
pub const MAX_FILE_OPERATORS: usize = 4096;

/// Most properties estimated in one run.
pub const MAX_PROPERTIES: usize = 256;

/// Most properties whose pairwise covariances are estimated in one run: each
/// pair adds two observables.
pub const MAX_COVARIANCE_PROPERTIES: usize = 32;

/// Matrix elements at or below this magnitude are not measured; the weight
/// left out is reported in [`Property::pruned_weight`].
pub const PRUNE_THRESHOLD: f64 = 1e-12;

/// Largest asymmetry of a block, relative to its largest element, accepted
/// as rounding.
pub const SYMMETRY_TOLERANCE: f64 = 1e-9;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("property.{field}"),
        message,
    }
}

/// Electrons of each spin in the active orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sector {
    /// Active α electrons.
    pub alpha: usize,
    /// Active β electrons.
    pub beta: usize,
}

/// One property as a fermionic operator on the active space.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyOperator {
    /// The property's name, unique within a file.
    pub name: String,
    /// The units of the value.
    pub units: String,
    /// The α block, `alpha[p,q]` the coefficient of `a†_pα a_qα`; symmetric.
    pub alpha: Matrix<f64>,
    /// The β block.
    pub beta: Matrix<f64>,
    /// The state-independent term: frozen core plus nuclei.
    pub constant: f64,
    /// The frozen core's share of `constant`.
    pub frozen_core: f64,
    /// The origin of a moment, in bohr.
    pub origin: Option<[f64; 3]>,
}

/// The contents of an operator file.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorFile {
    /// Number of active orbitals `m`; the register is `2m` qubits.
    pub orbitals: usize,
    /// Number of frozen core orbitals folded into the constants.
    pub core_orbitals: usize,
    /// Electrons in the active orbitals.
    pub sector: Sector,
    /// Content hash of the orbitals the operators are written in.
    pub orbital_hash: String,
    /// Content hash of the FCIDUMP text written from the same orbitals.
    pub fcidump_hash: Option<String>,
    /// The operators, names unique.
    pub operators: Vec<PropertyOperator>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SectorDoc {
    alpha: usize,
    beta: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OperatorDoc {
    name: String,
    units: String,
    constant: f64,
    frozen_core: f64,
    origin: Option<[f64; 3]>,
    alpha: Vec<Vec<f64>>,
    beta: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    schema: String,
    orbitals: usize,
    core_orbitals: usize,
    sector: SectorDoc,
    contraction: String,
    orbital_hash: String,
    fcidump_hash: Option<String>,
    operators: Vec<OperatorDoc>,
}

fn check_hash(what: &str, hash: &str) -> Result<()> {
    let hex = hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if hex {
        Ok(())
    } else {
        Err(invalid(
            "file",
            format!("the {what} {hash:?} is not 64 lowercase hexadecimal characters"),
        ))
    }
}

fn block(name: &str, spin: &str, m: usize, rows: &[Vec<f64>]) -> Result<Matrix<f64>> {
    if rows.len() != m || rows.iter().any(|row| row.len() != m) {
        return Err(invalid(
            "file",
            format!("the {spin} block of {name:?} is not {m} rows of {m} numbers"),
        ));
    }
    let mut out = Matrix::zeros(m, m);
    for (p, row) in rows.iter().enumerate() {
        for (q, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(invalid(
                    "file",
                    format!("the {spin} block of {name:?} holds a nonfinite value"),
                ));
            }
            out.set(p, q, *value);
        }
    }
    let scale = out.max_abs();
    for p in 0..m {
        for q in 0..p {
            let defect = (out.get(p, q) - out.get(q, p)).abs();
            if defect > SYMMETRY_TOLERANCE * scale {
                return Err(invalid(
                    "file",
                    format!(
                        "the {spin} block of {name:?} is not symmetric: elements ({p},{q}) and \
                         ({q},{p}) differ by {defect:e}, so the operator is not Hermitian and \
                         its expectation is not a property"
                    ),
                ));
            }
        }
    }
    Ok(out)
}

/// The hash an operator file records for the FCIDUMP `text` written from the
/// same orbitals.
///
/// # Errors
/// [`QError::Internal`] if the text cannot be hashed.
pub fn fcidump_hash(text: &str) -> Result<String> {
    Ok(content_hash(&text, FCIDUMP_HASH_SCHEMA)?.to_hex())
}

/// Read an operator file.
///
/// # Errors
/// [`QError::InvalidInput`] for text that is not the document of the module
/// documentation — malformed JSON, an unknown or missing field, another
/// schema identifier or `contraction` sentence, a sector that does not fit
/// the orbitals, a malformed hash, no operators, an empty or repeated name,
/// a block that is not `m × m`, finite and symmetric, or a nonfinite
/// constant or origin; [`QError::Unsupported`] above [`MAX_FILE_ORBITALS`]
/// orbitals or [`MAX_FILE_OPERATORS`] operators.
pub fn read(text: &str) -> Result<OperatorFile> {
    let document: Document = serde_json::from_str(text)
        .map_err(|e| invalid("file", format!("not an operator document: {e}")))?;
    if document.schema != SCHEMA {
        return Err(invalid(
            "file",
            format!("the schema is {:?}, not {SCHEMA:?}", document.schema),
        ));
    }
    if document.contraction != CONTRACTION {
        return Err(invalid(
            "file",
            format!(
                "the contraction is stated as {:?}, which is not the convention of {SCHEMA}; \
                 the operators are refused rather than reinterpreted",
                document.contraction
            ),
        ));
    }
    let m = document.orbitals;
    if m == 0 {
        return Err(invalid("file", "a file over no active orbitals".into()));
    }
    if m > MAX_FILE_ORBITALS || document.operators.len() > MAX_FILE_OPERATORS {
        return Err(QError::Unsupported {
            what: format!(
                "an operator file of {} operators over {m} active orbitals",
                document.operators.len()
            ),
            hint: Some(format!(
                "a file holds at most {MAX_FILE_OPERATORS} operators over at most \
                 {MAX_FILE_ORBITALS} orbitals"
            )),
        });
    }
    if document.sector.alpha > m || document.sector.beta > m {
        return Err(invalid(
            "file",
            format!(
                "{} alpha and {} beta electrons do not fit {m} active orbitals",
                document.sector.alpha, document.sector.beta
            ),
        ));
    }
    check_hash("orbital hash", &document.orbital_hash)?;
    if let Some(hash) = &document.fcidump_hash {
        check_hash("FCIDUMP hash", hash)?;
    }
    if document.operators.is_empty() {
        return Err(invalid("file", "the file holds no operators".into()));
    }
    let mut names = BTreeSet::new();
    let mut operators = Vec::with_capacity(document.operators.len());
    for operator in document.operators {
        if operator.name.is_empty() {
            return Err(invalid("file", "an operator has no name".into()));
        }
        if !names.insert(operator.name.clone()) {
            return Err(invalid(
                "file",
                format!("the name {:?} is used twice", operator.name),
            ));
        }
        let origin = operator.origin.unwrap_or([0.0; 3]);
        if !(operator.constant.is_finite()
            && operator.frozen_core.is_finite()
            && origin.iter().all(|c| c.is_finite()))
        {
            return Err(invalid(
                "file",
                format!(
                    "the constant, frozen-core term or origin of {:?} is not finite",
                    operator.name
                ),
            ));
        }
        operators.push(PropertyOperator {
            alpha: block(&operator.name, "alpha", m, &operator.alpha)?,
            beta: block(&operator.name, "beta", m, &operator.beta)?,
            name: operator.name,
            units: operator.units,
            constant: operator.constant,
            frozen_core: operator.frozen_core,
            origin: operator.origin,
        });
    }
    Ok(OperatorFile {
        orbitals: m,
        core_orbitals: document.core_orbitals,
        sector: Sector {
            alpha: document.sector.alpha,
            beta: document.sector.beta,
        },
        orbital_hash: document.orbital_hash,
        fcidump_hash: document.fcidump_hash,
        operators,
    })
}

/// What the caller knows about the Hamiltonian and state an operator file is
/// about to be used with. Every field that is given must match the file.
#[derive(Debug, Clone, Copy, Default)]
pub struct Expected<'a> {
    /// The number of active orbitals: the FCIDUMP's `NORB`.
    pub orbitals: Option<usize>,
    /// The active electrons of each spin, from `NELEC` and `MS2`.
    pub sector: Option<Sector>,
    /// The orbital hash the job that wrote the Hamiltonian recorded.
    pub orbital_hash: Option<&'a str>,
    /// The FCIDUMP text the Hamiltonian was read from.
    pub fcidump: Option<&'a str>,
}

impl OperatorFile {
    /// Refuse the file unless it agrees with everything `expected` gives.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the mismatch: another orbital count,
    /// another sector, another orbital hash, another FCIDUMP hash — or no
    /// FCIDUMP hash in the file when a text was given, since the file then
    /// cannot be shown to belong to it.
    pub fn check(&self, expected: &Expected<'_>) -> Result<()> {
        if let Some(orbitals) = expected.orbitals
            && orbitals != self.orbitals
        {
            return Err(invalid(
                "orbitals",
                format!(
                    "the operators are over {} active orbitals and the Hamiltonian over \
                     {orbitals}",
                    self.orbitals
                ),
            ));
        }
        if let Some(sector) = expected.sector
            && sector != self.sector
        {
            return Err(invalid(
                "sector",
                format!(
                    "the operators were written for {} alpha and {} beta active electrons, not \
                     {} and {}: their constants hold another frozen core or another molecule",
                    self.sector.alpha, self.sector.beta, sector.alpha, sector.beta
                ),
            ));
        }
        if let Some(hash) = expected.orbital_hash
            && hash != self.orbital_hash
        {
            return Err(invalid(
                "orbital_hash",
                format!(
                    "the operators are written in orbitals {} and the Hamiltonian in {hash}; \
                     operators from other orbitals give a plausible wrong number",
                    self.orbital_hash
                ),
            ));
        }
        if let Some(text) = expected.fcidump {
            let actual = fcidump_hash(text)?;
            match &self.fcidump_hash {
                None => {
                    return Err(invalid(
                        "fcidump_hash",
                        "the operator file records no FCIDUMP hash, so it cannot be shown to \
                         belong to this Hamiltonian"
                            .into(),
                    ));
                }
                Some(recorded) if *recorded != actual => {
                    return Err(invalid(
                        "fcidump_hash",
                        format!(
                            "the operator file was written beside an FCIDUMP with hash \
                             {recorded}, and this one has {actual}"
                        ),
                    ));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// The operator called `name`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the operators the file does hold.
    pub fn get(&self, name: &str) -> Result<&PropertyOperator> {
        self.operators
            .iter()
            .find(|operator| operator.name == name)
            .ok_or_else(|| {
                let known: Vec<&str> = self.operators.iter().map(|o| o.name.as_str()).collect();
                invalid(
                    "name",
                    format!(
                        "there is no operator {name:?}; the file holds {}",
                        known.join(", ")
                    ),
                )
            })
    }

    /// The operators called `names`, in that order, as a file over the same
    /// orbitals.
    ///
    /// # Errors
    /// As [`OperatorFile::get`], and [`QError::InvalidInput`] for an empty
    /// list or a name given twice.
    pub fn select(&self, names: &[&str]) -> Result<Self> {
        if names.is_empty() {
            return Err(invalid("name", "no operator is named".into()));
        }
        let mut seen = BTreeSet::new();
        let mut operators = Vec::with_capacity(names.len());
        for name in names {
            if !seen.insert(*name) {
                return Err(invalid("name", format!("{name:?} is named twice")));
            }
            operators.push(self.get(name)?.clone());
        }
        Ok(Self {
            operators,
            ..self.clone()
        })
    }
}

/// A property operator as a qubit observable, and what was left out of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Mapped {
    /// `constant + Σ_k c_k P_k` on the `2m` Jordan–Wigner qubits.
    pub observable: Observable,
    /// `Σ |O_pq|` over the matrix elements at or below [`PRUNE_THRESHOLD`]
    /// that were not mapped: the value can differ from the unpruned
    /// operator's by at most this.
    pub pruned_weight: f64,
}

/// The ladder products of a register, for mapping several operators.
///
/// # Errors
/// As [`rdm::Operators::new`]: [`QError::Unsupported`] above
/// [`rdm::MAX_SPIN_ORBITALS`] qubits.
pub fn ladders(orbitals: usize) -> Result<rdm::Operators> {
    rdm::Operators::new(2 * orbitals)
}

impl PropertyOperator {
    /// Map the operator to qubits with `ladders`, the ladder products of its
    /// `2m`-qubit register ([`ladders`]).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the blocks are not `m × m` for the
    /// register of `ladders`, hold a nonfinite value or are not symmetric to
    /// [`SYMMETRY_TOLERANCE`].
    pub fn observable(&self, ladders: &rdm::Operators) -> Result<Mapped> {
        let m = ladders.spin_orbitals() / 2;
        let mut terms: Vec<(PauliString, f64)> = Vec::new();
        let mut constant = self.constant;
        let mut pruned_weight = 0.0;
        for (spin, matrix) in [(0, &self.alpha), (1, &self.beta)] {
            if matrix.rows() != m || matrix.cols() != m || !matrix.all_finite() {
                return Err(invalid(
                    "operator",
                    format!(
                        "a block of {:?} is not a finite {m}x{m} matrix for a register of {} \
                         qubits",
                        self.name,
                        2 * m
                    ),
                ));
            }
            let scale = matrix.max_abs();
            for p in 0..m {
                for q in p..m {
                    let value = matrix.get(p, q);
                    if (value - matrix.get(q, p)).abs() > SYMMETRY_TOLERANCE * scale {
                        return Err(invalid(
                            "operator",
                            format!("a block of {:?} is not symmetric at ({p},{q})", self.name),
                        ));
                    }
                    // a†_p a_q + a†_q a_p is twice the Hermitian part of
                    // a†_q a_p; a†_p a_p is its own.
                    let factor = if p == q { value } else { 2.0 * value };
                    if value.abs() <= PRUNE_THRESHOLD {
                        pruned_weight += factor.abs();
                        continue;
                    }
                    let element = ladders.one_body(2 * p + spin, 2 * q + spin)?;
                    constant += factor * element.real.constant();
                    terms.extend(element.real.terms().iter().map(|(s, c)| (*s, factor * c)));
                }
            }
        }
        Ok(Mapped {
            observable: Observable::new(2 * m, constant, &terms)?,
            pruned_weight,
        })
    }
}

/// How the properties are estimated.
#[derive(Debug, Clone, PartialEq)]
pub enum Estimator {
    /// Exact expectation values: the limit of infinitely many shots.
    Exact,
    /// Grouped Pauli measurement with these options.
    GroupedPauli(pauli_estimation::Options),
    /// Random Majorana-pairing snapshots with these options.
    FermionicShadows(fermionic_shadows::Options),
}

impl Estimator {
    /// The estimator's name, as the job layer spells it.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::GroupedPauli(_) => "grouped_pauli",
            Self::FermionicShadows(_) => "fermionic_shadows",
        }
    }
}

/// A precision asked of one property.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// The property's name.
    pub name: String,
    /// Largest acceptable error, in the property's own units.
    pub epsilon: f64,
}

/// How [`run`] estimates and what it costs.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// The estimator.
    pub estimator: Estimator,
    /// Whether to estimate the covariance of every pair of properties by
    /// measuring their sum and difference from the same shots.
    pub covariance: bool,
    /// Precisions to cost, at most one per property.
    pub targets: Vec<Target>,
    /// `δ`: the probability with which a costed estimate may miss its
    /// target.
    pub failure_probability: f64,
}

impl Options {
    /// `estimator`, no covariances, no targets, `δ = 0.05`.
    #[must_use]
    pub const fn new(estimator: Estimator) -> Self {
        Self {
            estimator,
            covariance: false,
            targets: Vec::new(),
            failure_probability: 0.05,
        }
    }
}

/// A number of state preparations, under which estimator, and what it rests
/// on.
#[derive(Debug, Clone, PartialEq)]
pub struct Count {
    /// `grouped_pauli` or `fermionic_shadows`.
    pub estimator: &'static str,
    /// The inequality or approximation that produced the count.
    pub rule: &'static str,
    /// Whether it is a theorem or an approximation.
    pub basis: Confidence,
    /// State preparations.
    pub state_preparations: u64,
}

/// The a-priori cost of precision targets.
#[derive(Debug, Clone, PartialEq)]
pub struct Account {
    /// The properties costed: one for a property's own account, every
    /// targeted property for the joint account.
    pub properties: Vec<String>,
    /// The precision asked of each, in its own units.
    pub epsilons: Vec<f64>,
    /// `δ`: the probability that some property of the account misses.
    pub failure_probability: f64,
    /// Measurement settings of the grouped plan the counts are for.
    pub grouped_settings: usize,
    /// The largest single-snapshot variance bound of the fermionic-shadow
    /// estimator among the properties, each in units of its own `ε²`.
    pub shadow_variance_bound: f64,
    /// The counts, bounds before estimates within each estimator. Empty when
    /// every property of the account is a constant: nothing is measured.
    pub counts: Vec<Count>,
    /// Where the variances behind the estimates came from.
    pub variances: &'static str,
}

/// One property, estimated.
#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    /// The property's name.
    pub name: String,
    /// The units of every number below.
    pub units: String,
    /// The estimate: `constant + measured`.
    pub value: f64,
    /// One standard deviation of the estimator; zero for the exact one.
    pub standard_error: f64,
    /// The state-independent term added back to the measurement: the frozen
    /// core's expectation plus the nuclear term, from the operator file.
    pub constant: f64,
    /// The frozen core's share of `constant`.
    pub frozen_core: f64,
    /// What the active electrons contribute: `value − constant`.
    pub measured: f64,
    /// The median of the batch means, for a shadow estimator.
    pub median_of_means: Option<f64>,
    /// The estimator, by name.
    pub estimator: &'static str,
    /// State preparations the estimate was read from — shared with every
    /// other property of the run; zero for the exact estimator.
    pub shots: usize,
    /// Non-identity Pauli strings of the observable.
    pub pauli_terms: usize,
    /// `Σ |c_k|` over them: the estimate cannot lie further than this from
    /// the observable's own constant.
    pub one_norm: f64,
    /// Weight of the matrix elements at or below [`PRUNE_THRESHOLD`] that
    /// were not measured.
    pub pruned_weight: f64,
    /// The state-independent bound of [`fermionic_shadows::variance_bounds`]
    /// on the variance of one fermionic-shadow snapshot of this property, in
    /// its units squared: `(2n − 1)·one_norm²` on `n` modes, since every
    /// string has Majorana degree two. Reported whichever estimator ran.
    pub shadow_variance_bound: f64,
    /// The cost of this property's target, when it has one.
    pub account: Option<Account>,
}

/// What a property readout returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The estimator, by name.
    pub estimator: &'static str,
    /// Width of the register.
    pub qubits: usize,
    /// State preparations used; zero for the exact estimator.
    pub shots: usize,
    /// Distinct measurement settings: groups, or distinct pairings drawn.
    pub settings: usize,
    /// The properties, in the file's order.
    pub properties: Vec<Property>,
    /// `covariance[a][b]`: the estimated covariance of the estimates of
    /// properties `a` and `b`; the diagonal is the squared standard error.
    /// `None` unless [`Options::covariance`] was set on a sampled estimator.
    pub covariance: Option<Vec<Vec<f64>>>,
    /// The cost of every target at once, when there is more than one.
    pub joint_account: Option<Account>,
    /// What the error bars do and do not cover.
    pub note: &'static str,
}

const NOTE_EXACT: &str = "Exact expectation values on the statevector; no sampling error. The \
                          constant of each property is from the operator file and carries no \
                          error here.";
const NOTE_WITH_COVARIANCE: &str = "Every property was estimated as one observable from the \
                                    same state preparations. A standard error covers the \
                                    sampling error of that property only; the covariance \
                                    matrix covers pairs. The constants are from the operator \
                                    file and carry no error here; no device noise is modelled.";
const NOTE_WITHOUT_COVARIANCE: &str = "Every property was estimated as one observable from the \
                                       same state preparations, so the estimates are \
                                       correlated. Each standard error covers that property \
                                       alone; covariances between properties were not asked \
                                       for and no error can be attached to a combination of \
                                       them. The constants are from the operator file and \
                                       carry no error here; no device noise is modelled.";

const VARIANCES_ORACLE: &str = "grouped_pauli estimate: exact single-shot variances of the \
                                supplied state, an oracle a device does not have";
const VARIANCES_ORACLE_AND_RUN: &str = "grouped_pauli estimate: exact single-shot variances of \
                                        the supplied state, an oracle a device does not have; \
                                        fermionic_shadows estimate: sample variances of this \
                                        run's snapshots";

/// The observables measured for the covariances: for each pair `a < b`, the
/// sum and then the difference.
fn polarisation(base: &[Observable]) -> Result<Vec<Observable>> {
    let mut out = Vec::with_capacity(base.len() * base.len().saturating_sub(1));
    for (a, first) in base.iter().enumerate() {
        for second in &base[a + 1..] {
            out.push(first.add_scaled(1.0, second)?);
            out.push(first.add_scaled(-1.0, second)?);
        }
    }
    Ok(out)
}

/// `Cov = ¼ (Var(A+B) − Var(A−B))` from the estimator variances of the base
/// observables followed by those of [`polarisation`].
fn covariance_matrix(count: usize, variances: &[f64]) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; count]; count];
    for (a, variance) in variances.iter().take(count).enumerate() {
        out[a][a] = *variance;
    }
    let pairs = (0..count).flat_map(|a| (a + 1..count).map(move |b| (a, b)));
    for ((a, b), pair) in pairs.zip(variances[count..].chunks_exact(2)) {
        let value = 0.25 * (pair[0] - pair[1]);
        out[a][b] = value;
        out[b][a] = value;
    }
    out
}

/// `observable / epsilon`: the observable in units of its target.
fn in_units_of(observable: &Observable, epsilon: f64) -> Result<Observable> {
    let terms: Vec<(PauliString, f64)> = observable
        .terms()
        .iter()
        .map(|(s, c)| (*s, c / epsilon))
        .collect();
    Observable::new(observable.qubits(), observable.constant() / epsilon, &terms)
}

/// What the account is taken under.
struct Costing<'a> {
    grouping: grouping::Options,
    allocation: pauli_estimation::Allocation,
    failure_probability: f64,
    /// Single-snapshot sample variances of the run's base observables, when
    /// the run was a fermionic-shadow run.
    shadow_variances: Option<&'a [f64]>,
}

/// The cost of bringing each observable of `which` to its `epsilon`, all at
/// once.
fn account(
    ctx: &Ctx,
    state: &Statevector,
    names: &[String],
    mapped: &[Mapped],
    which: &[(usize, f64)],
    costing: &Costing<'_>,
) -> Result<Account> {
    let delta = costing.failure_probability;
    let mut scaled = Vec::with_capacity(which.len());
    for &(at, epsilon) in which {
        scaled.push(in_units_of(&mapped[at].observable, epsilon)?);
    }
    let mut out = Account {
        properties: which.iter().map(|&(at, _)| names[at].clone()).collect(),
        epsilons: which.iter().map(|&(_, epsilon)| epsilon).collect(),
        failure_probability: delta,
        grouped_settings: 0,
        shadow_variance_bound: 0.0,
        counts: Vec::new(),
        variances: if costing.shadow_variances.is_some() {
            VARIANCES_ORACLE_AND_RUN
        } else {
            VARIANCES_ORACLE
        },
    };
    if scaled.iter().all(|o| o.terms().is_empty()) {
        return Ok(out);
    }

    let plan = pauli_estimation::plan(ctx, &scaled, &costing.grouping)?;
    let variances = pauli_estimation::exact_variances(ctx, state, &plan)?;
    let grouped = pauli_estimation::sample_complexity(
        &plan,
        &pauli_estimation::Target {
            epsilon: 1.0,
            failure_probability: delta,
            allocation: costing.allocation.clone(),
        },
        Some(&variances),
    )?;
    out.grouped_settings = grouped.groups;
    out.counts.push(Count {
        estimator: "grouped_pauli",
        rule: "Hoeffding with a union bound over the properties",
        basis: grouped.hoeffding.basis,
        state_preparations: grouped.hoeffding.total,
    });
    if let Some(clt) = &grouped.clt {
        out.counts.push(Count {
            estimator: "grouped_pauli",
            rule: "central limit theorem, Bonferroni over the properties",
            basis: clt.basis,
            state_preparations: clt.total,
        });
    }

    let shadow_variances: Option<Vec<f64>> = costing.shadow_variances.map(|variances| {
        which
            .iter()
            .map(|&(at, epsilon)| variances[at] / (epsilon * epsilon))
            .collect()
    });
    let shadows =
        fermionic_shadows::sample_complexity(&scaled, 1.0, delta, shadow_variances.as_deref())?;
    out.shadow_variance_bound = shadows.variance_bound;
    out.counts.push(Count {
        estimator: "fermionic_shadows",
        rule: "median of means: ceil(4V) per batch times ceil(8 ln(L/delta)) batches, V the \
               variance bound in units of epsilon^2",
        basis: Confidence::Bound,
        state_preparations: shadows.median_of_means_snapshots,
    });
    out.counts.push(Count {
        estimator: "fermionic_shadows",
        rule: "Bernstein for the empirical mean with a union bound over the properties",
        basis: Confidence::Bound,
        state_preparations: shadows.bernstein_snapshots,
    });
    if let Some(count) = shadows.clt_snapshots {
        out.counts.push(Count {
            estimator: "fermionic_shadows",
            rule: "central limit theorem, Bonferroni over the properties",
            basis: Confidence::Estimate,
            state_preparations: count,
        });
    }
    Ok(out)
}

/// What a sampled run returned, whichever estimator it was.
struct Sampled {
    values: Vec<f64>,
    /// Variance of each estimate: the squared standard error.
    variances: Vec<f64>,
    median_of_means: Option<Vec<f64>>,
    /// Single-snapshot sample variances, for a shadow run.
    snapshot_variances: Option<Vec<f64>>,
    shots: usize,
    settings: usize,
}

fn sample(
    ctx: &Ctx,
    state: &Statevector,
    observables: &[Observable],
    estimator: &Estimator,
) -> Result<Sampled> {
    match estimator {
        Estimator::Exact => {
            let mut values = Vec::with_capacity(observables.len());
            for observable in observables {
                ctx.check_cancelled()?;
                values.push(observable.exact(state)?);
            }
            Ok(Sampled {
                variances: vec![0.0; values.len()],
                values,
                median_of_means: None,
                snapshot_variances: None,
                shots: 0,
                settings: 0,
            })
        }
        Estimator::GroupedPauli(options) => {
            let report = pauli_estimation::run(ctx, state, observables, options)?;
            let estimates = &report.sample.estimates;
            Ok(Sampled {
                values: estimates.iter().map(|e| e.value).collect(),
                variances: estimates
                    .iter()
                    .map(|e| e.standard_error * e.standard_error)
                    .collect(),
                median_of_means: None,
                snapshot_variances: None,
                shots: report.sample.total_shots,
                settings: report.plan.groups(),
            })
        }
        Estimator::FermionicShadows(options) => {
            let report: snapshot::Report =
                fermionic_shadows::run(ctx, state, observables, options)?;
            Ok(Sampled {
                values: report.estimates.iter().map(|e| e.value).collect(),
                variances: report
                    .variances
                    .iter()
                    .map(|v| v / report.snapshots as f64)
                    .collect(),
                median_of_means: Some(report.median_of_means),
                snapshot_variances: Some(report.variances),
                shots: report.snapshots,
                settings: report.settings,
            })
        }
    }
}

/// Resolve the targets to `(property index, epsilon)` in the file's order.
fn resolve_targets(file: &OperatorFile, options: &Options) -> Result<Vec<(usize, f64)>> {
    let mut out: Vec<(usize, f64)> = Vec::with_capacity(options.targets.len());
    for target in &options.targets {
        let at = file
            .operators
            .iter()
            .position(|operator| operator.name == target.name)
            .ok_or_else(|| {
                invalid(
                    "targets",
                    format!(
                        "a target names {:?}, which is not a property of this run",
                        target.name
                    ),
                )
            })?;
        if out.iter().any(|&(seen, _)| seen == at) {
            return Err(invalid(
                "targets",
                format!("{:?} has two targets", target.name),
            ));
        }
        stats::check_target(target.epsilon, options.failure_probability, 1)?;
        out.push((at, target.epsilon));
    }
    out.sort_by_key(|&(at, _)| at);
    if !out.is_empty()
        && let Estimator::GroupedPauli(grouped) = &options.estimator
        && matches!(
            grouped.allocation,
            pauli_estimation::Allocation::Fractions(_)
        )
    {
        return Err(QError::Unsupported {
            what: "a precision target together with an explicit shot allocation".into(),
            hint: Some(
                "explicit fractions belong to one grouping, and an account groups each \
                 property on its own; use the uniform or weight-proportional allocation"
                    .into(),
            ),
        });
    }
    Ok(out)
}

/// Bytes the observables of a run occupy: two blocks of up to `m²` ladder
/// products of four strings each, for every property and every sum and
/// difference.
fn workspace_bytes(orbitals: usize, observables: usize) -> u64 {
    let terms = 8 * (orbitals as u64) * (orbitals as u64);
    (observables as u64).saturating_mul(24 * terms + 96)
}

/// The ceilings and the register; returns whether covariances are measured.
fn check_request(state: &Statevector, file: &OperatorFile, options: &Options) -> Result<bool> {
    let count = file.operators.len();
    if count == 0 {
        return Err(invalid(
            "file",
            "there are no properties to estimate".into(),
        ));
    }
    if count > MAX_PROPERTIES {
        return Err(QError::Unsupported {
            what: format!("{count} properties in one readout"),
            hint: Some(format!(
                "one run estimates at most {MAX_PROPERTIES}; select the ones wanted"
            )),
        });
    }
    let with_covariance = options.covariance && !matches!(options.estimator, Estimator::Exact);
    if with_covariance && count > MAX_COVARIANCE_PROPERTIES {
        return Err(QError::Unsupported {
            what: format!("covariances among {count} properties"),
            hint: Some(format!(
                "each pair adds two observables; covariances stop at \
                 {MAX_COVARIANCE_PROPERTIES} properties"
            )),
        });
    }
    if state.qubits() != 2 * file.orbitals {
        return Err(invalid(
            "state",
            format!(
                "the operators are over {} active orbitals, {} qubits, and the state is on {}",
                file.orbitals,
                2 * file.orbitals,
                state.qubits()
            ),
        ));
    }
    Ok(with_covariance)
}

/// Estimate every property of `file` on `state`, each as one observable.
///
/// `state` is on the `2·orbitals` Jordan–Wigner qubits of the file's active
/// space. With a sampled estimator all properties are read from the same
/// state preparations. Each [`Target`] is costed for its property alone, and
/// more than one also jointly; see the module documentation for what each
/// count rests on.
///
/// # Errors
/// [`QError::InvalidInput`] for a state on another register than the file's,
/// a file whose operators are not well-formed, a target that names no
/// property, is given twice or is not a positive precision, and a failure
/// probability outside `(0, 1)`; [`QError::Unsupported`] above
/// [`rdm::MAX_SPIN_ORBITALS`] qubits, [`MAX_PROPERTIES`] properties, or
/// [`MAX_COVARIANCE_PROPERTIES`] with covariances, for a target together
/// with an explicit shot allocation, and whatever the chosen estimator
/// refuses; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    state: &Statevector,
    file: &OperatorFile,
    options: &Options,
) -> Result<Report> {
    ctx.check_cancelled()?;
    let with_covariance = check_request(state, file, options)?;
    let count = file.operators.len();
    let ladders = ladders(file.orbitals)?;
    let targets = resolve_targets(file, options)?;
    let measured = if with_covariance {
        count * count
    } else {
        count
    };
    ctx.memory()
        .check(workspace_bytes(file.orbitals, measured))?;

    let mut mapped = Vec::with_capacity(count);
    for operator in &file.operators {
        ctx.check_cancelled()?;
        mapped.push(operator.observable(&ladders)?);
    }
    let mut observables: Vec<Observable> = mapped.iter().map(|m| m.observable.clone()).collect();
    let shadow_bounds = fermionic_shadows::variance_bounds(&observables)?;
    if with_covariance {
        observables.extend(polarisation(&observables)?);
    }
    let sampled = sample(ctx, state, &observables, &options.estimator)?;

    let names: Vec<String> = file.operators.iter().map(|o| o.name.clone()).collect();
    let (grouping, allocation) = match &options.estimator {
        Estimator::GroupedPauli(grouped) => (grouped.grouping, grouped.allocation.clone()),
        Estimator::Exact | Estimator::FermionicShadows(_) => (
            grouping::Options::default(),
            pauli_estimation::Allocation::WeightProportional,
        ),
    };
    let costing = Costing {
        grouping,
        allocation,
        failure_probability: options.failure_probability,
        shadow_variances: sampled.snapshot_variances.as_deref(),
    };
    let estimator = options.estimator.name();
    let mut properties = Vec::with_capacity(count);
    for (at, (operator, mapped_operator)) in file.operators.iter().zip(&mapped).enumerate() {
        ctx.check_cancelled()?;
        let own = targets
            .iter()
            .find(|&&(target, _)| target == at)
            .map(|&target| account(ctx, state, &names, &mapped, &[target], &costing))
            .transpose()?;
        let value = sampled.values[at];
        properties.push(Property {
            name: operator.name.clone(),
            units: operator.units.clone(),
            value,
            standard_error: sampled.variances[at].max(0.0).sqrt(),
            constant: operator.constant,
            frozen_core: operator.frozen_core,
            measured: value - operator.constant,
            median_of_means: sampled.median_of_means.as_ref().map(|m| m[at]),
            estimator,
            shots: sampled.shots,
            pauli_terms: mapped_operator.observable.terms().len(),
            one_norm: mapped_operator.observable.one_norm(),
            pruned_weight: mapped_operator.pruned_weight,
            shadow_variance_bound: shadow_bounds[at].variance,
            account: own,
        });
    }
    let joint_account = if targets.len() > 1 {
        Some(account(ctx, state, &names, &mapped, &targets, &costing)?)
    } else {
        None
    };
    Ok(Report {
        estimator,
        qubits: 2 * file.orbitals,
        shots: sampled.shots,
        settings: sampled.settings,
        properties,
        covariance: with_covariance.then(|| covariance_matrix(count, &sampled.variances)),
        joint_account,
        note: if matches!(options.estimator, Estimator::Exact) {
            NOTE_EXACT
        } else if with_covariance {
            NOTE_WITH_COVARIANCE
        } else {
            NOTE_WITHOUT_COVARIANCE
        },
    })
}
