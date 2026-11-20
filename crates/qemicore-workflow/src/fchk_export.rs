//! The formatted-checkpoint export of a job (`task.fchk`).
//!
//! The writer is [`qemicore_interop::fchk`], with its own card; this module
//! decides which jobs may ask for the file and carries a job's wavefunction
//! into the writer's conventions. Nothing is computed here.
//!
//! # Which jobs
//!
//! A single-point energy of a Hartree–Fock or Kohn–Sham reference with one
//! orbital set (restricted closed shell) or two (unrestricted), on the
//! all-electron molecular route. Refused by name: a periodic job, a retained
//! interaction, an effective core potential (the file has no record for one,
//! so its electron count would not be its orbitals'), an X2C Hamiltonian
//! (the orbitals are of a relativistic Hamiltonian the file cannot say it
//! is), ROHF (one orbital set with two occupations, which the alpha and beta
//! blocks of this writer do not hold), every correlated or multireference
//! method (the file would pair the reference's orbitals with another
//! method's energy), every property but the energy, a basis-set ladder and
//! an accuracy contract (neither is one wavefunction).
//!
//! # What crosses, and how
//!
//! Atoms and coordinates in bohr, charge and multiplicity as the job states
//! them, the total energy, and per orbital set the energies and the
//! coefficients. A native shell becomes a shell of the file through
//! [`qemicore_interop::fchk::shell_from_native`], and the coefficients are
//! reordered and signed by [`qemicore_interop::fchk::function_map`], so the
//! file's orbitals are orthonormal in the file's own basis. A shell the
//! writer has no order for (`g` and above) is its refusal, unchanged.
//!
//! The total SCF density is not written: the writer has no entry for it and
//! says so in its own documentation.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::{QError, Result};
use qemicore_interop::fchk::{self, FchkAtom, FchkData, FchkOrbitals};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Longest method or basis name the header holds.
const NAME_WIDTH: usize = 30;

/// What Gaussian calls a basis given in full instead of by name; written
/// when the job's basis name does not fit the header.
const GENERAL_BASIS: &str = "GEN";

const HINT: &str = "a formatted checkpoint is written for a single-point energy \
    (task.prop = \"energy\") of an all-electron HF, RHF or UHF job, with or without a \
    functional, in one named basis. Drop task.fchk (--fchk), or request it on one of those; \
    task.molden writes the orbitals of the other references this engine can export";

fn refuse(why: &str) -> QError {
    QError::Unsupported {
        what: format!("task.fchk on {why}"),
        hint: Some(HINT.to_owned()),
    }
}

/// Refuse a checkpoint export on every job whose wavefunction the file
/// cannot hold; a job that does not ask for one passes untouched.
///
/// # Errors
/// [`QError::Unsupported`] naming the part of the request the file cannot be
/// combined with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !spec.task.fchk {
        return Ok(());
    }
    if crate::periodic::requested(spec) {
        return Err(refuse("a periodic job"));
    }
    if crate::interaction::requested(spec) {
        return Err(refuse("a retained-interaction job (engine.interaction)"));
    }
    if crate::ecp::requested(spec) || spec.method.ecp.is_some() {
        return Err(refuse(&format!(
            "an ECP job (method.method = {:?}): the file has no record of the potential, so \
             its electron count would not be its orbitals'",
            spec.method.method
        )));
    }
    if crate::x2c::requested(spec) || spec.method.nuclei.is_some() {
        return Err(refuse(&format!(
            "an X2C job (method.method = {:?}): the file cannot say its orbitals are those of \
             a relativistic Hamiltonian",
            spec.method.method
        )));
    }
    match spec.method.method.to_ascii_uppercase().as_str() {
        "HF" | "RHF" | "UHF" => {}
        "ROHF" => {
            return Err(refuse(
                "an ROHF job: one orbital set with two occupations, which the alpha and beta \
                 blocks of this writer do not hold",
            ));
        }
        _ => {
            return Err(refuse(&format!(
                "a {} job: the file would pair the reference's orbitals with another method's \
                 energy",
                spec.method.method
            )));
        }
    }
    if spec.task.prop != "energy" {
        return Err(refuse(&format!(
            "a job with task.prop = {:?}: the file is written from one converged \
             single-point wavefunction",
            spec.task.prop
        )));
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(&format!(
            "a basis-set ladder ({}): the file holds one basis",
            spec.method.basis
        )));
    }
    if let Some(target) = spec.task.target.as_deref() {
        return Err(refuse(&format!(
            "an accuracy contract (task.target = {target:?}), which may change the method \
             that runs"
        )));
    }
    Ok(())
}

/// Hold a basis to the writer's rules before anything is computed in it:
/// every shell must be one the file has a type and a function order for.
///
/// # Errors
/// The refusal of [`qemicore_interop::fchk::shell_from_native`], unchanged:
/// a shell of `g` or above.
pub(crate) fn admit(basis: &BasisSet) -> Result<()> {
    basis
        .shells
        .iter()
        .try_for_each(|shell| fchk::shell_from_native(shell).map(|_| ()))
}

/// One orbital set as the executor holds it.
pub(crate) struct OrbitalSet<'a> {
    /// Coefficients, basis functions by orbitals, in this workspace's order.
    pub(crate) coefficients: &'a Matrix<f64>,
    /// Orbital energies in hartree.
    pub(crate) energies: &'a [f64],
}

/// The header's method name: `R` or `U`, then the functional or `HF`.
fn method_label(spec: &JobSpec, unrestricted: bool) -> String {
    let spin = if unrestricted { 'U' } else { 'R' };
    let named = if spec.method.functional.is_empty() {
        if spec.method.xc.is_some() {
            "KS".to_owned()
        } else {
            "HF".to_owned()
        }
    } else {
        spec.method.functional.to_ascii_uppercase()
    };
    let label = format!("{spin}{named}");
    if label.chars().count() <= NAME_WIDTH && !label.contains(['\n', '\r']) {
        label
    } else {
        format!("{spin}KS")
    }
}

/// Orbital coefficients as the file wants them: orbital by orbital, each in
/// the file's function order and signs.
fn orbitals(map: &fchk::FunctionMap, set: &OrbitalSet<'_>) -> Result<FchkOrbitals> {
    let (functions, count) = (set.coefficients.rows(), set.coefficients.cols());
    if functions != map.len() || set.energies.len() != count {
        return Err(QError::Internal {
            location: "fchk_export::orbitals".into(),
            message: format!(
                "{count} orbitals over {functions} functions with {} energies, against a \
                 basis of {} functions",
                set.energies.len(),
                map.len()
            ),
        });
    }
    let mut native = Vec::with_capacity(functions * count);
    for orbital in 0..count {
        for function in 0..functions {
            native.push(set.coefficients.get(function, orbital));
        }
    }
    Ok(FchkOrbitals {
        energies: set.energies.to_vec(),
        coefficients: map.orbitals(&native)?,
    })
}

/// The formatted checkpoint of a converged job: one set for a restricted
/// closed shell, two (alpha, then beta) for an unrestricted reference.
///
/// # Errors
/// Memory admission for the reordered coefficients; everything
/// [`qemicore_interop::fchk::shell_from_native`],
/// [`qemicore_interop::fchk::function_map`] and
/// [`qemicore_interop::fchk::run`] refuse, unchanged — a shell above `f`,
/// its basis-function ceiling, a number the format cannot hold;
/// [`QError::Internal`] for a number of sets that is neither one nor two,
/// which [`validate_request`] refuses before the SCF.
pub(crate) fn write(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    total_energy: f64,
    sets: &[OrbitalSet<'_>],
) -> Result<String> {
    ctx.check_cancelled()?;
    let (alpha, beta) = match sets {
        [alpha] => (alpha, None),
        [alpha, beta] => (alpha, Some(beta)),
        _ => {
            return Err(QError::Internal {
                location: "fchk_export::write".into(),
                message: format!("{} orbital sets reached the checkpoint writer", sets.len()),
            });
        }
    };
    let values = sets
        .iter()
        .map(|set| (set.coefficients.rows() as u64) * (set.coefficients.cols() as u64))
        .sum::<u64>();
    // The native copy and the reordered one, and a text of sixteen bytes a
    // number.
    ctx.memory().check(values.saturating_mul(8 + 8 + 17))?;
    let shells = basis
        .shells
        .iter()
        .map(fchk::shell_from_native)
        .collect::<Result<Vec<_>>>()?;
    let map = fchk::function_map(&shells)?;
    let method = method_label(spec, beta.is_some());
    let basis_name = if spec.method.basis.chars().count() <= NAME_WIDTH
        && !spec.method.basis.contains(['\n', '\r'])
        && !spec.method.basis.trim().is_empty()
    {
        spec.method.basis.clone()
    } else {
        GENERAL_BASIS.to_owned()
    };
    let data = FchkData {
        title: format!("qemicore {method}/{basis_name}"),
        job_type: "SP".into(),
        method,
        basis_name,
        atoms: mol
            .atoms
            .iter()
            .map(|atom| FchkAtom {
                atomic_number: atom.z,
                position: [atom.position.x, atom.position.y, atom.position.z],
            })
            .collect(),
        charge: spec.mol.charge,
        multiplicity: spec.mol.mult,
        shells,
        total_energy,
        alpha: Some(orbitals(&map, alpha)?),
        beta: beta.map(|set| orbitals(&map, set)).transpose()?,
    };
    fchk::run(ctx, &data)
}

/// What the capability document says about the export.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.fchk = true; `run --fchk <file>` sets it and names the file",
        "offered_on": "a single-point energy of an all-electron HF, RHF or UHF job, with or \
                       without a functional, in one named basis",
        "refused_on": ["a periodic job", "a retained-interaction job", "an ECP job",
                       "an X2C job", "ROHF", "a correlated or multireference method",
                       "a property other than the energy", "a basis-set ladder",
                       "an accuracy contract"],
        "contents": "atoms and coordinates in bohr, charge, multiplicity, the basis, the total \
                     energy, and orbital energies and coefficients: one alpha block for a \
                     restricted closed shell, alpha and beta for an unrestricted reference",
        "function_order": "the format's own, reached through \
                           qemicore_interop::fchk::function_map; Cartesian and pure d and f",
        "max_angular_momentum": fchk::MAX_ANGULAR_MOMENTUM,
        "max_basis_functions": fchk::MAX_BASIS_FUNCTIONS,
        "total_scf_density": false,
        "validated_against_a_file_gaussian_wrote": false,
        "identity": "part of the run id, as task.molden is; an export job bypasses the result \
                     store",
    })
}
