//! The operator file: property operators as JSON, schema
//! `qemicore.active-operators/1`.
//!
//! This is the contract between the classical stack, which writes it beside
//! an FCIDUMP, and the measurement layer (`qemicore_estim::property`), which
//! reads it and estimates each operator as an observable. The two crates
//! cannot share a type — properties rank below the quantum stack — so the
//! document is specified here and in that module, and both are tested
//! against the same committed file.
//!
//! # The document
//!
//! ```text
//! {
//!   "schema": "qemicore.active-operators/1",
//!   "orbitals": m,                       active orbitals
//!   "core_orbitals": n_core,             frozen, folded into the constants
//!   "sector": { "alpha": Nα, "beta": Nβ },   active electrons
//!   "contraction": "...",                the fixed sentence of CONTRACTION
//!   "orbital_hash": "<64 hex>",
//!   "fcidump_hash": "<64 hex>" or null,
//!   "operators": [
//!     { "name": "dipole_z", "units": "e*bohr",
//!       "constant": c, "frozen_core": f,
//!       "origin": [x, y, z] or null,     bohr
//!       "alpha": [[...], ...],           m rows of m numbers, alpha[p][q]
//!       "beta":  [[...], ...] }
//!   ]
//! }
//! ```
//!
//! The value of an operator on a state with spin one-particle matrices
//! `Dσ[p][q] = ⟨a†_qσ a_pσ⟩` is
//! `constant + Σ_pq (alpha[p][q]·Dα[q][p] + beta[p][q]·Dβ[q][p])`, the
//! expectation value of
//! `constant + Σ_pq (alpha[p][q] a†_pα a_qα + beta[p][q] a†_pβ a_qβ)`.
//! Orbital `p` is the `p`-th active orbital in the order the FCIDUMP numbers
//! them (its orbital `p + 1`). `frozen_core` is the part of `constant` the
//! doubly occupied core contributes; the rest is nuclear.
//!
//! Unknown fields are refused on reading, as are a wrong schema identifier, a
//! `contraction` sentence other than [`CONTRACTION`], a matrix that is not
//! `m × m`, symmetric and finite, and a repeated operator name.
//!
//! # Numbers
//!
//! Every number is written in the shortest decimal form that reads back to
//! the same double (the workspace builds `serde_json` with
//! `float_roundtrip`), so reading a file and writing it again reproduces it
//! byte for byte. A value that is not finite is refused on writing; JSON
//! cannot carry one.
//!
//! # The two hashes
//!
//! Both are `qemicore_common::hash::content_hash`, the workspace's BLAKE3
//! construction over a canonical encoding, as 64 hexadecimal characters.
//!
//! - `orbital_hash` is the hash, under the schema string
//!   [`ORBITAL_HASH_SCHEMA`], of the JSON object
//!   `{"rows": nbf, "core": n_core, "active": m, "coefficients": [...]}` whose
//!   list holds the core columns of the coefficient matrix and then the
//!   active columns, each column top to bottom. It identifies the orbitals
//!   the operators — and the Hamiltonian beside them — are written in. The
//!   FCIDUMP format has no field for it; a job that records it in its result
//!   lets a reader refuse an operator file from other orbitals.
//! - `fcidump_hash` is the hash, under [`FCIDUMP_HASH_SCHEMA`], of the
//!   FCIDUMP text as one string, byte for byte. A reader holding both files
//!   recomputes it and refuses a mismatch.

use std::collections::BTreeSet;

use qemicore_common::hash::content_hash;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use super::{
    ActiveOperator, MAX_ACTIVE_ORBITALS, MAX_OPERATORS, OperatorSet, SYMMETRY_TOLERANCE, Sector,
};

/// The schema identifier of the document.
pub const SCHEMA: &str = "qemicore.active-operators/1";

/// The schema string the orbital hash is taken under.
pub const ORBITAL_HASH_SCHEMA: &str = "qemicore.active-operators/1/orbitals";

/// The schema string the FCIDUMP hash is taken under.
pub const FCIDUMP_HASH_SCHEMA: &str = "qemicore.active-operators/1/fcidump";

/// The sentence every document carries in its `contraction` field.
pub const CONTRACTION: &str = "value = constant + sum_pq (alpha[p][q]*Da[q][p] + \
                               beta[p][q]*Db[q][p]), D[p][q] = <a+_q a_p> per spin over the \
                               active orbitals";

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "props.operators.file".into(),
        message,
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SectorDoc {
    alpha: usize,
    beta: usize,
}

#[derive(Serialize, Deserialize)]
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

#[derive(Serialize, Deserialize)]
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

#[derive(Serialize)]
struct OrbitalRecord<'a> {
    rows: usize,
    core: usize,
    active: usize,
    coefficients: &'a [f64],
}

/// The orbital hash of the document: see the module documentation.
pub(super) fn orbital_hash(core: &Matrix<f64>, active: &Matrix<f64>) -> Result<String> {
    let rows = active.rows();
    let mut coefficients = Vec::with_capacity(rows * (core.cols() + active.cols()));
    for block in [core, active] {
        for column in 0..block.cols() {
            for mu in 0..rows {
                coefficients.push(block.get(mu, column));
            }
        }
    }
    let record = OrbitalRecord {
        rows,
        core: core.cols(),
        active: active.cols(),
        coefficients: &coefficients,
    };
    Ok(content_hash(&record, ORBITAL_HASH_SCHEMA)?.to_hex())
}

/// The hash a document records for the FCIDUMP `text` written from the same
/// orbitals.
///
/// # Errors
/// [`QError::Internal`] if the text cannot be hashed.
pub fn fcidump_hash(text: &str) -> Result<String> {
    Ok(content_hash(&text, FCIDUMP_HASH_SCHEMA)?.to_hex())
}

fn check_hash(what: &str, hash: &str) -> Result<()> {
    let hex = hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if hex {
        Ok(())
    } else {
        Err(invalid(format!(
            "the {what} {hash:?} is not 64 lowercase hexadecimal characters"
        )))
    }
}

fn check_block(name: &str, spin: &str, m: usize, block: &Matrix<f64>) -> Result<()> {
    if block.rows() != m || block.cols() != m {
        return Err(invalid(format!(
            "the {spin} block of {name:?} is {}x{}, not {m}x{m}",
            block.rows(),
            block.cols()
        )));
    }
    if !block.all_finite() {
        return Err(invalid(format!(
            "the {spin} block of {name:?} holds a nonfinite value"
        )));
    }
    let scale = block.max_abs();
    for p in 0..m {
        for q in 0..p {
            let defect = (block.get(p, q) - block.get(q, p)).abs();
            if defect > SYMMETRY_TOLERANCE * scale {
                return Err(invalid(format!(
                    "the {spin} block of {name:?} is not symmetric: elements ({p},{q}) and \
                     ({q},{p}) differ by {defect:e}"
                )));
            }
        }
    }
    Ok(())
}

/// Check everything the document promises about a set.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty active space, a sector that does
/// not fit it, a malformed hash, no operators, an empty or repeated name, a
/// block that is not `m × m`, finite and symmetric, or a nonfinite constant
/// or origin; [`QError::Unsupported`] above
/// [`MAX_ACTIVE_ORBITALS`] or [`MAX_OPERATORS`].
pub fn validate(set: &OperatorSet) -> Result<()> {
    let m = set.orbitals;
    if m == 0 {
        return Err(invalid("a set over no active orbitals".into()));
    }
    if m > MAX_ACTIVE_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("property operators over {m} active orbitals"),
            hint: Some(format!(
                "the dense operator set stops at {MAX_ACTIVE_ORBITALS} active orbitals"
            )),
        });
    }
    if set.sector.alpha > m || set.sector.beta > m {
        return Err(invalid(format!(
            "{} alpha and {} beta electrons do not fit {m} active orbitals",
            set.sector.alpha, set.sector.beta
        )));
    }
    check_hash("orbital hash", &set.orbital_hash)?;
    if let Some(hash) = &set.fcidump_hash {
        check_hash("FCIDUMP hash", hash)?;
    }
    if set.operators.is_empty() {
        return Err(invalid("a set holds no operators".into()));
    }
    if set.operators.len() > MAX_OPERATORS {
        return Err(QError::Unsupported {
            what: format!("{} property operators in one set", set.operators.len()),
            hint: Some(format!("a set holds at most {MAX_OPERATORS}")),
        });
    }
    let mut names = BTreeSet::new();
    for operator in &set.operators {
        let name = operator.name.as_str();
        if name.is_empty() {
            return Err(invalid("an operator has no name".into()));
        }
        if !names.insert(name) {
            return Err(invalid(format!("the name {name:?} is used twice")));
        }
        check_block(name, "alpha", m, &operator.alpha)?;
        check_block(name, "beta", m, &operator.beta)?;
        let origin = operator.origin.unwrap_or([0.0; 3]);
        if !(operator.constant.is_finite()
            && operator.frozen_core.is_finite()
            && origin.iter().all(|c| c.is_finite()))
        {
            return Err(invalid(format!(
                "the constant, frozen-core term or origin of {name:?} is not finite"
            )));
        }
    }
    Ok(())
}

fn rows(block: &Matrix<f64>) -> Vec<Vec<f64>> {
    (0..block.rows())
        .map(|p| (0..block.cols()).map(|q| block.get(p, q)).collect())
        .collect()
}

fn block(name: &str, spin: &str, m: usize, rows: &[Vec<f64>]) -> Result<Matrix<f64>> {
    if rows.len() != m || rows.iter().any(|row| row.len() != m) {
        return Err(invalid(format!(
            "the {spin} block of {name:?} is not {m} rows of {m} numbers"
        )));
    }
    let mut out = Matrix::zeros(m, m);
    for (p, row) in rows.iter().enumerate() {
        for (q, value) in row.iter().enumerate() {
            out.set(p, q, *value);
        }
    }
    Ok(out)
}

/// Write `set` as the JSON document, ending in a newline.
///
/// # Errors
/// As [`validate`]; [`QError::Internal`] if serialisation fails.
pub fn write(set: &OperatorSet) -> Result<String> {
    validate(set)?;
    let document = Document {
        schema: SCHEMA.into(),
        orbitals: set.orbitals,
        core_orbitals: set.core_orbitals,
        sector: SectorDoc {
            alpha: set.sector.alpha,
            beta: set.sector.beta,
        },
        contraction: CONTRACTION.into(),
        orbital_hash: set.orbital_hash.clone(),
        fcidump_hash: set.fcidump_hash.clone(),
        operators: set
            .operators
            .iter()
            .map(|operator| OperatorDoc {
                name: operator.name.clone(),
                units: operator.units.clone(),
                constant: operator.constant,
                frozen_core: operator.frozen_core,
                origin: operator.origin,
                alpha: rows(&operator.alpha),
                beta: rows(&operator.beta),
            })
            .collect(),
    };
    let mut text = serde_json::to_string_pretty(&document).map_err(|e| QError::Internal {
        location: "qemicore_props::operators::file::write".into(),
        message: e.to_string(),
    })?;
    text.push('\n');
    Ok(text)
}

/// Read a set from the JSON document.
///
/// # Errors
/// [`QError::InvalidInput`] for text that is not the document — malformed
/// JSON, an unknown or missing field, another schema identifier, another
/// `contraction` sentence — and everything [`validate`] refuses.
pub fn read(text: &str) -> Result<OperatorSet> {
    let document: Document = serde_json::from_str(text)
        .map_err(|e| invalid(format!("not an operator document: {e}")))?;
    if document.schema != SCHEMA {
        return Err(invalid(format!(
            "the schema is {:?}, not {SCHEMA:?}",
            document.schema
        )));
    }
    if document.contraction != CONTRACTION {
        return Err(invalid(format!(
            "the contraction is stated as {:?}, which is not the convention of {SCHEMA}; the \
             operators are refused rather than reinterpreted",
            document.contraction
        )));
    }
    let m = document.orbitals;
    if m > MAX_ACTIVE_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("property operators over {m} active orbitals"),
            hint: Some(format!(
                "the dense operator set stops at {MAX_ACTIVE_ORBITALS} active orbitals"
            )),
        });
    }
    let mut operators = Vec::with_capacity(document.operators.len());
    for operator in document.operators {
        operators.push(ActiveOperator {
            alpha: block(&operator.name, "alpha", m, &operator.alpha)?,
            beta: block(&operator.name, "beta", m, &operator.beta)?,
            name: operator.name,
            units: operator.units,
            constant: operator.constant,
            frozen_core: operator.frozen_core,
            origin: operator.origin,
        });
    }
    let set = OperatorSet {
        orbitals: m,
        core_orbitals: document.core_orbitals,
        sector: Sector {
            alpha: document.sector.alpha,
            beta: document.sector.beta,
        },
        orbital_hash: document.orbital_hash,
        fcidump_hash: document.fcidump_hash,
        operators,
    };
    validate(&set)?;
    Ok(set)
}
