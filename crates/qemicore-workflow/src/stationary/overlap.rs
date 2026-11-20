//! Do two structures' active spaces describe the same orbitals?
//!
//! An energy difference between two quantum estimates cancels the error of
//! the active-space truncation only if the two spaces are the same space
//! followed along the path. The same size and the same selection rule are
//! necessary and not sufficient: a window of canonical orbitals can hold a
//! lone pair at one structure and a σ* at another. This module measures it.
//!
//! # The measure
//!
//! Both structures have the same atoms in the same order and so the same
//! basis functions, each moving with its atom. The second structure is
//! superposed on the first by a proper rotation
//! ([`qemicore_opt::align::superpose`]) so that the Cartesian components of
//! its functions point the same way, and the reference and the active
//! orbitals are computed again at both with the jobs' own settings. Each set
//! of active orbitals `C` is then written in its structure's symmetrically
//! orthogonalised basis, `X = S^{1/2} C`, whose columns are orthonormal
//! vectors of one common coefficient space. The overlap of the two spaces is
//!
//! ```text
//! M = X_firstᵀ X_second,
//! ```
//!
//! and its singular values are the cosines of the principal angles between
//! them: each lies in `[0, 1]`, all are one for the same space and one is
//! zero when a direction of one space is orthogonal to the other. This
//! follows the orbitals with their atoms, which is the notion of "the same
//! orbital" along a reaction path — the spatial overlap of an orbital on an
//! atom that has moved by an Ångström says nothing about its character.
//!
//! # Limits
//!
//! A restricted Hartree–Fock reference in one basis set, as the resource
//! estimate itself takes; a selection that needs dense integrals when the
//! job's Fock build keeps none is refused. The two references are computed
//! here and not read from the store, which holds no orbitals.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::{QError, Result};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// The smallest singular value for two spaces to be called the same, when
/// the request gives none: `1/√2`, so that every principal direction of one
/// space lies more than half inside the other.
pub const DEFAULT_THRESHOLD: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Most basis functions the comparison is made over.
pub const MAX_FUNCTIONS: usize = 256;

/// The definition, as every result states it.
pub const RULE: &str = "The second structure is superposed on the first by a proper rotation \
    and the reference and active orbitals recomputed at both; each active set is written in \
    its structure's symmetrically orthogonalised basis, X = S^(1/2) C, and the singular values \
    of X1ᵀX2 are the cosines of the principal angles between the two spaces, following every \
    basis function with its atom";

fn refuse(what: &str, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

/// The active orbitals of one resource job in its orthogonalised basis.
fn orthogonal_active(ctx: &Ctx, spec: &JobSpec, mol: &Molecule) -> Result<Matrix<f64>> {
    let resolved = crate::settings::resolve(spec)?;
    let method = resolved.spec.method.method.to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "MP2")
        || !resolved.spec.method.functional.is_empty()
    {
        return Err(refuse(
            &format!(
                "an active-space overlap for a {method} reference{}",
                if resolved.spec.method.functional.is_empty() {
                    String::new()
                } else {
                    format!(" with the functional {:?}", resolved.spec.method.functional)
                }
            ),
            "the comparison recomputes a restricted Hartree-Fock reference, as the resource \
             estimate takes one",
        ));
    }
    let active = resolved
        .active_space
        .as_ref()
        .ok_or_else(|| QError::InvalidInput {
            field: "task.active_space".into(),
            message: "the job names no active space to compare".into(),
        })?;
    let basis = BasisSet::build(
        &crate::settings::largest_rung(&resolved.spec.method.basis),
        mol,
    )?;
    let nbf = basis.n_functions();
    if nbf > MAX_FUNCTIONS {
        return Err(refuse(
            &format!("an active-space overlap over {nbf} basis functions"),
            "the comparison is offered for at most 256 basis functions",
        ));
    }
    let engine = MdEngine::new();
    let needs_integrals = matches!(active.selection, "natural" | "entropy");
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: needs_integrals,
        ..resolved.scf
    };
    let reference = qemicore_scf::rhf::run_with(ctx, mol, &basis, &engine, settings, None)?;
    if needs_integrals && reference.eri.is_none() {
        return Err(refuse(
            &format!(
                "an active-space overlap for the {:?} selection on a job that holds no dense \
                 integrals",
                active.selection
            ),
            "the selection is made again from the dense integrals; run the estimates with \
             engine.fock = \"dense\"",
        ));
    }
    let (coefficients, space, ..) = crate::execute::select_active_orbitals(
        ctx,
        engine,
        mol,
        &basis,
        crate::execute::ActiveIntegrals::Dense(reference.eri.as_deref().unwrap_or(&[])),
        &reference,
        active,
    )?;
    let overlap = engine.one_electron(
        ctx,
        mol,
        &basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let (values, vectors) = eigh(ctx, &overlap)?;
    // S^{1/2} C over the active columns: U √s Uᵀ C.
    let m = space.active.len();
    let mut out = Matrix::zeros(nbf, m);
    for (column, &orbital) in space.active.iter().enumerate() {
        let mut projected = vec![0.0; nbf];
        for (k, slot) in projected.iter_mut().enumerate() {
            let mut sum = 0.0;
            for mu in 0..nbf {
                sum += vectors.get(mu, k) * coefficients.get(mu, orbital);
            }
            *slot = sum * values[k].max(0.0).sqrt();
        }
        for mu in 0..nbf {
            let mut sum = 0.0;
            for (k, weight) in projected.iter().enumerate() {
                sum += vectors.get(mu, k) * weight;
            }
            out.set(mu, column, sum);
        }
    }
    Ok(out)
}

/// The singular values, largest first, of the overlap between the active
/// spaces of two resource jobs on the same atoms: see the module
/// documentation.
///
/// # Errors
/// [`QError::InvalidInput`] for two jobs whose molecules are not the same
/// atoms in the same order, or whose active spaces differ in size;
/// [`QError::Unsupported`] for a reference that is not restricted
/// Hartree–Fock, past [`MAX_FUNCTIONS`] basis functions, and for a selection
/// the job kept no integrals for; whatever the reference calculation refuses;
/// cancellation.
pub fn run(ctx: &Ctx, first: &JobSpec, second: &JobSpec) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let stage = ctx.stage("active_overlap");
    let scoped = stage.ctx();
    let fixed = crate::settings::molecule_of(first)?;
    let moving = crate::settings::molecule_of(second)?;
    if fixed.atoms.len() != moving.atoms.len()
        || fixed
            .atoms
            .iter()
            .zip(&moving.atoms)
            .any(|(a, b)| a.z != b.z)
    {
        return Err(QError::InvalidInput {
            field: "mol".into(),
            message: "the two structures are not the same atoms in the same order, so their \
                      basis functions do not correspond"
                .into(),
        });
    }
    let aligned = qemicore_opt::align::superpose(scoped, &fixed, &moving)?;
    let left = orthogonal_active(scoped, first, &fixed)?;
    let right = orthogonal_active(scoped, second, &aligned)?;
    if left.cols() != right.cols() || left.rows() != right.rows() {
        return Err(QError::InvalidInput {
            field: "task.active_space".into(),
            message: format!(
                "the two active spaces hold {} and {} orbitals over {} and {} basis \
                 functions; an overlap is between spaces of one size",
                left.cols(),
                right.cols(),
                left.rows(),
                right.rows()
            ),
        });
    }
    let m = left.cols();
    // MᵀM, whose eigenvalues are the squared singular values.
    let cross = left.transpose().matmul(&right)?;
    let gram = cross.transpose().matmul(&cross)?;
    let (squares, _) = eigh(scoped, &gram)?;
    let mut singular: Vec<f64> = squares
        .iter()
        .take(m)
        .map(|square| square.clamp(0.0, 1.0).sqrt())
        .collect();
    singular.sort_by(|a, b| b.total_cmp(a));
    Ok(singular)
}
