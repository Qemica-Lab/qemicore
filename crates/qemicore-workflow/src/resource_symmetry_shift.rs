//! `task.symmetry_shift`: the particle-number shift of a resource estimate.
//!
//! A phase-estimation run acts on a state of one electron number, so an
//! operator that vanishes on that sector can be subtracted from the
//! Hamiltonian before it is costed. The methods are
//! [`qemicore_resource::symmetry_shift`]'s; this module is the door and the
//! bookkeeping of a job:
//!
//! - **The headline estimate.** [`integrals`] subtracts `a₁N̂ + a₂N̂²` from
//!   the integrals with the exact minimiser of the norm `lambda` is
//!   ([`CoefficientNorm::Monomial`]), before `hamiltonian::lambda` and the
//!   query count.
//! - **The factorized rows.** [`factors`] shifts each factor by a multiple
//!   of the identity for the row's own norm — single factorization and
//!   double factorization are shifted separately, each costed as the
//!   ordinary pair it then is — and folds the constant `κ` into the core
//!   energy the row's `energy_offset` restores.
//!
//! The electron number is that of the space the Hamiltonian spans: the
//! active space's, or the molecule's.
//!
//! # What is refused
//!
//! [`validate_request`] is a positive list. No shift is offered for the
//! tensor-hypercontraction normalization; a cell or a retained-interaction
//! (Bloch or lattice-model) Hamiltonian has no fixed electron-number sector
//! this module was measured on; the allocation searches, the uniform
//! preparation, the factory searches, the sparsity profile, the spectral
//! diagnostic, the force cost, the enclosed active-space construction and
//! the FCIDUMP export each read the operators a shift would replace, and
//! none was measured with one. The shift of the integrals needs the dense
//! array, so a fitted, direct or Cholesky Fock build is refused.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::symmetry_shift::{SymmetryShiftEncoding, SymmetryShiftInfo};
use qemicore_common::{QError, Result};
use qemicore_resource::symmetry_shift::{
    CoefficientNorm, FactorNorm, FactorShiftOptions, ShiftedFactors, ShiftedIntegrals,
    SymmetryShift, shift_factors, shift_integrals,
};
use qemicore_tensor::dense::Matrix;

/// The member.
pub(crate) const FIELD: &str = "task.symmetry_shift";

/// Its spellings: the default, and the one shift offered.
pub(crate) const KINDS: [&str; 2] = ["off", "particle_number"];

/// What a shifted estimate says of itself.
pub(crate) const STATEMENT: &str = "The operator subtracted vanishes on the sector of the stated \
    electron number, so no eigenvalue of that sector moves except by the stated constant; other \
    sectors are not preserved. The shift of the integrals (a1 N + a2 N^2, Loaiza, Marefat Khah, \
    Wiebe and Izmaylov, arXiv:2208.08272) is the exact minimiser of the monomial coefficient norm \
    the headline lambda is. Each factorized row is shifted separately, factor by factor, by a \
    coordinate descent that never raises the row's untruncated one-norm and does not certify its \
    minimum (the block-invariant shift of Loaiza and Izmaylov, arXiv:2304.13772); the second \
    factorization is truncated afterwards, which the non-increase statement does not cover. \
    Compressed double factorization and symmetry-shifted tensor hypercontraction are not \
    implemented. The exported Hamiltonian of the job, where there is one, is the unshifted one.";

const HINT: &str = "the particle-number shift is wired on a pinned closed-shell molecular \
    resource estimate over the dense integrals (method HF, RHF or MP2 on one basis set, \
    task.precision, task.active_space without the enclosed construction, \
    engine.cholesky_threshold with task.encoding.coefficient_bits, rotation_bits, \
    df_rotation_precision and logical_counts, and the resource block's code and factory model). \
    Drop the named member, or drop task.symmetry_shift";

/// Members of `task` a shifted estimate reads.
const TASK: [&str; 7] = [
    "prop",
    "intent",
    "experiment",
    "precision",
    "encoding",
    "active_space",
    "symmetry_shift",
];

/// Members of `method` it reads.
const METHOD: [&str; 2] = ["method", "basis"];

/// Members of `engine` it reads: the SCF controls and the factorization.
/// `fock` is read only to be held to the dense array.
const ENGINE: [&str; 10] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "second_order",
    "stability",
    "cholesky_threshold",
];

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// `task.symmetry_shift` as `true` for the particle-number shift.
fn parse(spec: &JobSpec) -> Result<bool> {
    match spec.task.symmetry_shift.as_deref() {
        None => Ok(false),
        Some(name) if name.trim().eq_ignore_ascii_case(KINDS[0]) => Ok(false),
        Some(name) if name.trim().eq_ignore_ascii_case(KINDS[1]) => Ok(true),
        Some(other) => Err(QError::InvalidInput {
            field: FIELD.into(),
            message: format!(
                "expected \"{}\" (the default) or \"{}\"; got {other:?}",
                KINDS[0], KINDS[1]
            ),
        }),
    }
}

/// Whether the job asks for the shift. A spelling [`validate_request`]
/// refuses reads as `false`.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    parse(spec).unwrap_or(false)
}

/// The canonical member: written only when it names the shift.
///
/// # Errors
/// As [`validate_request`] for the spelling.
pub(crate) fn canonical(spec: &JobSpec) -> Result<Option<String>> {
    Ok(parse(spec)?.then(|| KINDS[1].to_owned()))
}

/// The door every entry point passes before routing.
///
/// # Errors
/// [`QError::InvalidInput`] for an unknown spelling; [`QError::Unsupported`]
/// naming the member of the request the shift is not wired with.
#[allow(clippy::too_many_lines)] // The positive list in order: the document, the task, the encoding.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !parse(spec)? {
        return Ok(());
    }
    let on = |member: &str| format!("{FIELD} on a job with {member}");
    // The two refusals the method itself names, before the positive list.
    if spec.cell.is_some() {
        return Err(refuse(
            format!("{FIELD} on a [cell] job"),
            "a Bloch or materials Hamiltonian is not shifted: the shift is defined for the \
             fixed electron-number sector of a molecular Hamiltonian. Drop task.symmetry_shift",
        ));
    }
    if spec.engine.interaction.is_some() || spec.model.is_some() {
        return Err(refuse(
            format!(
                "{FIELD} on a retained-interaction or lattice-model Hamiltonian ({})",
                if spec.model.is_some() {
                    "model"
                } else {
                    "engine.interaction"
                }
            ),
            "a Bloch, lattice or supplied-interaction model is not shifted: the shift was \
             measured on molecular Hamiltonians only. Drop task.symmetry_shift",
        ));
    }
    let encoding = spec.task.encoding.as_ref();
    if encoding.is_some_and(|e| {
        e.thc.is_some()
            || e.thc_allocation.is_some()
            || e.thc_preparation_bits.is_some()
            || e.thc_rotation_precision == Some(true)
    }) {
        return Err(refuse(
            format!("{FIELD} with tensor hypercontraction (task.encoding.thc and its members)"),
            "no shift is offered for the tensor-hypercontraction normalization \
             (symmetry-shifted THC is not implemented); drop the THC members or \
             task.symmetry_shift",
        ));
    }
    if spec.task.prop != "resource" {
        return Err(refuse(
            format!("{FIELD} with task.prop = {:?}", spec.task.prop),
            "the shift is a change to the coefficients a resource estimate costs: set \
             task.prop = \"resource\", or drop task.symmetry_shift",
        ));
    }
    let value = |v: std::result::Result<serde_json::Value, serde_json::Error>| {
        v.map_err(|e| QError::Internal {
            location: "resource_symmetry_shift::validate_request".into(),
            message: e.to_string(),
        })
    };
    let document = value(serde_json::to_value(spec))?;
    let null = serde_json::Value::Null;
    let foreign = crate::mp2_variants::foreign;
    let sections = [
        "schema", "mol", "task", "method", "engine", "rng_seed", "resource",
    ];
    if let Some(member) = foreign(&document, &null, &sections).into_iter().next() {
        return Err(refuse(on(&member), HINT));
    }
    if let Some(member) = foreign(&document["task"], &null, &TASK).into_iter().next() {
        return Err(refuse(on(&format!("task.{member}")), HINT));
    }
    let method_default = value(serde_json::to_value(
        qemicore_common::schema::job::MethodSpec::default(),
    ))?;
    if let Some(member) = foreign(&document["method"], &method_default, &METHOD)
        .into_iter()
        .next()
    {
        return Err(refuse(on(&format!("method.{member}")), HINT));
    }
    let engine_default = value(serde_json::to_value(
        qemicore_common::schema::job::EngineSpec::default(),
    ))?;
    if let Some(member) = foreign(&document["engine"], &engine_default, &ENGINE)
        .into_iter()
        .next()
    {
        return Err(refuse(on(&format!("engine.{member}")), HINT));
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(
            on(&format!("a basis-set ladder ({})", spec.method.basis)),
            HINT,
        ));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "MP2") || spec.mol.mult != 1 {
        return Err(refuse(
            format!(
                "{FIELD} with method.method = {method:?} and multiplicity {}",
                spec.mol.mult
            ),
            HINT,
        ));
    }
    if let Some(fock) = spec.engine.fock.as_deref().filter(|fock| *fock != "dense") {
        return Err(refuse(
            format!("{FIELD} on a job with engine.fock = {fock:?}"),
            "the shift of the integrals needs the dense two-electron array; drop engine.fock \
             or set it to \"dense\"",
        ));
    }
    if let Some(e) = encoding {
        for (member, present) in [
            ("sf_allocation", e.sf_allocation.is_some()),
            ("df_allocation", e.df_allocation.is_some()),
            ("joint_allocation", e.joint_allocation == Some(true)),
            ("uniform_preparation", e.uniform_preparation.is_some()),
            ("parallel_factory", e.parallel_factory.is_some()),
            ("factory_optimization", e.factory_optimization.is_some()),
            (
                "heterogeneous_optimization",
                e.heterogeneous_optimization.is_some(),
            ),
        ] {
            if present {
                return Err(refuse(on(&format!("task.encoding.{member}")), HINT));
            }
        }
    }
    if let Some(active) = spec.task.active_space.as_ref() {
        let plain = |member: Option<&str>, default: &str| {
            member.is_none_or(|name| name.trim().eq_ignore_ascii_case(default))
        };
        if !plain(active.construction.as_deref(), "legacy") {
            return Err(refuse(on("task.active_space.construction"), HINT));
        }
        if !plain(active.diagnostic.as_deref(), "mp2") {
            return Err(refuse(on("task.active_space.diagnostic"), HINT));
        }
    }
    if spec.resource.as_ref().is_some_and(|r| r.refine.is_some()) {
        return Err(refuse(on("resource.refine"), HINT));
    }
    if spec.resource.as_ref().is_some_and(|r| r.layout.is_some()) {
        return Err(refuse(on("resource.layout"), HINT));
    }
    Ok(())
}

/// Refuse a shifted estimate whose reference settled on a Fock build that
/// keeps no dense array (the fitted default above the size threshold).
///
/// # Errors
/// [`QError::Unsupported`] naming the build.
pub(crate) fn admit_fock(spec: &JobSpec, scf: &qemicore_scf::ScfSettings) -> Result<()> {
    if !requested(spec) || matches!(scf.fock, qemicore_scf::driver::FockBuild::Dense) {
        return Ok(());
    }
    Err(refuse(
        format!(
            "{FIELD} on a reference whose Fock build keeps no dense two-electron array ({:?})",
            scf.fock
        ),
        "the shift of the integrals needs the dense array; set engine.fock = \"dense\"",
    ))
}

/// The shift of the integrals: `a₁N̂ + a₂N̂²` at the exact minimiser of the
/// monomial norm, for `electrons` electrons.
///
/// # Errors
/// As [`shift_integrals`].
pub(crate) fn integrals(
    electrons: usize,
    one_body: &Matrix<f64>,
    two_body: &[f64],
) -> Result<ShiftedIntegrals> {
    shift_integrals(
        SymmetryShift::ParticleNumber { electrons },
        CoefficientNorm::Monomial,
        one_body,
        two_body,
    )
}

/// The shift of a factorization for one encoding's norm, with the library's
/// default descent.
///
/// # Errors
/// As [`shift_factors`].
pub(crate) fn factors(
    ctx: &Ctx,
    electrons: usize,
    norm: FactorNorm,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<ShiftedFactors> {
    shift_factors(
        ctx,
        SymmetryShift::ParticleNumber { electrons },
        norm,
        FactorShiftOptions::default(),
        one_body,
        vectors,
    )
}

/// The block of a shifted estimate.
pub(crate) fn info(
    electrons: usize,
    shifted: &ShiftedIntegrals,
    encodings: Vec<SymmetryShiftEncoding>,
) -> SymmetryShiftInfo {
    SymmetryShiftInfo {
        kind: KINDS[1].to_owned(),
        electrons,
        norm: "monomial".to_owned(),
        linear_ha: shifted.shift.linear,
        quadratic_ha: shifted.shift.quadratic,
        energy_offset_ha: shifted.shift.energy_offset,
        lambda_before: shifted.lambda_before,
        lambda_after: shifted.lambda_after,
        encodings,
        statement: STATEMENT.to_owned(),
    }
}

/// The record of one row's factor shift.
pub(crate) fn row(encoding: &str, shifted: &ShiftedFactors) -> SymmetryShiftEncoding {
    SymmetryShiftEncoding {
        encoding: encoding.to_owned(),
        lambda_before: shifted.lambda_before.total(),
        lambda_after: shifted.lambda_after.total(),
        factors_shifted: shifted.factor_shifts.iter().filter(|a| **a != 0.0).count(),
        one_body_shift_ha: shifted.one_body_shift,
        energy_offset_ha: shifted.energy_offset,
        sweeps: shifted.sweeps,
        converged: shifted.converged,
    }
}

/// What the capability document says of the shift.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "member": FIELD,
        "values": KINDS,
        "default": KINDS[0],
        "library": "qemicore_resource::symmetry_shift",
        "headline": "the integrals shifted by a1 N + a2 N^2 at the exact minimiser of the monomial norm (shift_integrals, CoefficientNorm::Monomial) before lambda and the query count",
        "encodings": "single and double factorization, each shifted factor by factor for its own norm (shift_factors) and costed as the ordinary pair it then is; the constant is folded into the row's energy_offset",
        "electrons": "those of the space the Hamiltonian spans: the active space's, or the molecule's",
        "written_back": "only when it names particle_number",
        "reported": "resource.symmetry_shift: a1, a2, the energy offset, lambda before and after, and per row the norms, the factors moved, the passes and whether the descent stopped",
        "refused": "tensor hypercontraction; [cell], model and engine.interaction (Bloch, lattice and supplied-interaction Hamiltonians); the allocation searches, uniform preparation, factory searches, task.sparsity, task.spectral, task.force_cost, the enclosed active-space construction, exports, ECP, X2C, fragmentation, environments, basis-set ladders, the contract, and a Fock build without the dense array",
        "not_implemented": "compressed double factorization and symmetry-shifted (BLISS) tensor hypercontraction",
        "statement": STATEMENT
    })
}
