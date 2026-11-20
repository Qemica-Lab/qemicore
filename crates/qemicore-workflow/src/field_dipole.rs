//! The dipole moment of a correlated or multireference energy, by finite
//! field: `task.prop = "dipole"` on `MP2`, `CCSD`, `CCSD(T)`, `CASSCF`,
//! `NEVPT2` and `CASPT2`.
//!
//! # What runs
//!
//! `μ_k = −(E(+F e_k) − E(−F e_k)) / 2F` for each Cartesian axis `k`, where
//! `E(F)` is the method's total energy in a uniform electric field `F` of
//! strength `engine.field` (default [`qemicore_props::DEFAULT_FIELD`],
//! `2e-3` atomic units): the reference re-converged with the field in its
//! one-electron operator (`qemicore_scf::ScfSettings::electric_field`, the
//! potential measured from the coordinate origin, the nuclei's
//! `−Z F·R` included), then the method re-run on that reference with the
//! same field in the Hamiltonian it is handed — MP2 reads only the field
//! reference's orbitals and energies; coupled cluster and the
//! multireference methods take the core Hamiltonian `T + V + F·r` through
//! their supplied-Hamiltonian entry points
//! ([`crate::coupled_cluster::solve_dense`],
//! [`crate::coupled_cluster::solve_unrestricted`],
//! [`crate::multireference::evaluate_supplied`]). Six field energies beside
//! the job's own single point; the result's `field_dipole` block.
//!
//! This is the method's orbital-relaxed (response) dipole, the derivative of
//! its energy, which for MP2 and coupled cluster is not the expectation
//! value of an unrelaxed density. `props.dipole` beside it stays the
//! reference determinant's. A state-averaged job differentiates the energy it
//! reports: its target state's (`method.multireference.target`).
//!
//! # Polarizabilities and vibrational intensities (since 2026-11-07)
//!
//! `task.prop = "polarizability"` on the same methods is the second
//! derivative of the energy in the field, nineteen field energies
//! ([`polarizability`]), in the ordinary `polarizability` block with
//! `method = "finite-field-energy"`. On a numerical correlated frequency job
//! ([`crate::numerical_derivatives`]), `engine.ir_step` gives IR intensities
//! from these field dipoles at `±ir_step` along each normal mode and
//! `engine.raman_step` Raman activities from these polarizabilities at
//! `±raman_step` (`qemicore_opt::vibrations::infrared` and `raman`), both in
//! the frequency block, the field `engine.field`.
//!
//! # Accuracy
//!
//! The central difference truncates at `O(F²)` (the first
//! hyperpolarizability times `F²/6`, about `1e-6` au at the default for a
//! small molecule), and the energies' convergence enters divided by `2F`:
//! a CASSCF orbital gradient or coupled-cluster residual left at its default
//! is noise of order `1e-7` au here. Nothing is bounded; `engine.field`
//! trades the two.
//!
//! # What is refused, and why
//!
//! As for the numerical nuclear derivatives
//! ([`crate::numerical_derivatives`]), and for the same reasons: the PNO and
//! frozen-natural-orbital truncations, selected CI and the AVAS and entropy
//! selections (thresholds that can change between two fields), factorised
//! coupled cluster and the factorised multireference routes (not wired), an
//! untargeted state average (not a state's energy), exports, and an accuracy
//! target choosing the level. Hartree–Fock and Kohn–Sham jobs need none of
//! this: every energy job carries their dipole in `props.dipole`.

use crate::numerical_derivatives::Level;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::FieldDipoleBlock;
use qemicore_common::{QError, Result};

/// The property.
pub(crate) const PROPERTY: &str = "dipole";

/// Field energies per dipole: two per axis.
pub(crate) const EVALUATIONS: usize = 6;

/// Debye per atomic unit of dipole (e·a₀), CODATA 2018.
const DEBYE_PER_AU: f64 = 2.541_746_473;

/// The level a dipole job differentiates, when it names one this module
/// serves.
pub(crate) fn level(spec: &JobSpec) -> Option<Level> {
    crate::numerical_derivatives::correlated(spec)
}

/// Is this a correlated or multireference dipole job on the all-electron
/// route?
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop == PROPERTY && level(spec).is_some() && !routed_elsewhere(spec)
}

/// Is this a correlated or multireference static polarizability job on the
/// all-electron route?
pub(crate) fn polarizability_requested(spec: &JobSpec) -> bool {
    spec.task.prop == "polarizability" && level(spec).is_some() && !routed_elsewhere(spec)
}

/// Either field property of a correlated energy.
pub(crate) fn property_requested(spec: &JobSpec) -> bool {
    requested(spec) || polarizability_requested(spec)
}

/// A correlated or multireference frequency job that asks for IR
/// intensities (`engine.ir_step`) or Raman activities
/// (`engine.raman_step`): field dipoles and polarizabilities at the
/// mode-displaced geometries.
pub(crate) fn spectroscopy_requested(spec: &JobSpec) -> bool {
    spec.task.prop == "frequencies"
        && level(spec).is_some()
        && !routed_elsewhere(spec)
        && (spec.engine.ir_step.is_some() || spec.engine.raman_step.is_some())
}

/// Whether the job differences energies in a field, so reads `engine.field`.
pub(crate) fn field_needed(spec: &JobSpec) -> bool {
    property_requested(spec) || spectroscopy_requested(spec)
}

fn routed_elsewhere(spec: &JobSpec) -> bool {
    crate::periodic::requested(spec)
        || crate::interaction::requested(spec)
        || crate::ecp::requested(spec)
        || spec.method.ecp.is_some()
        || crate::x2c::requested(spec)
        || spec.method.nuclei.is_some()
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The door: every dipole request this module does not answer is refused
/// here by name, before anything is computed; the plan asks the same.
///
/// # Errors
/// [`QError::Unsupported`] naming the combination.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if routed_elsewhere(spec) {
        return Ok(());
    }
    if polarizability_requested(spec) || spectroscopy_requested(spec) {
        if let Some(level) = level(spec) {
            if polarizability_requested(spec)
                && spec
                    .engine
                    .response
                    .as_deref()
                    .is_some_and(|r| r.eq_ignore_ascii_case("analytic"))
            {
                return Err(refuse(
                    format!(
                        "an analytic polarizability (engine.response = \"analytic\") of {}",
                        level.label()
                    ),
                    "no correlated response equations exist in this build; the polarizability \
                     of a correlated energy is finite-field: second differences of its energy \
                     in a uniform field. Drop engine.response",
                ));
            }
            return validate_level(spec, level);
        }
        return Ok(());
    }
    if spec.task.prop != PROPERTY {
        return Ok(());
    }
    let Some(level) = level(spec) else {
        return Err(refuse(
            format!(
                "task.prop = \"dipole\" with method {:?}",
                spec.method.method
            ),
            "a Hartree-Fock or Kohn-Sham dipole needs no request: every energy job carries the \
             reference's dipole in props.dipole. task.prop = \"dipole\" asks for the dipole of \
             a correlated or multireference energy (MP2, CCSD, CCSD(T), CASSCF, NEVPT2, CASPT2) \
             by finite field",
        ));
    };
    validate_level(spec, level)
}

/// What every field property of a correlated level refuses.
fn validate_level(spec: &JobSpec, level: Level) -> Result<()> {
    let name = level.label();
    let subject = format!(
        "a finite-field {name} property (task.prop = {:?})",
        spec.task.prop
    );
    match level {
        Level::CoupledCluster(cc) if cc.is_pno() => {
            return Err(refuse(
                format!("{subject} on a pair-natural-orbital level"),
                "the pair-natural-orbital truncation is chosen by thresholds in each field, so \
                 the two energies of a difference need not share a space. Name canonical CCSD \
                 or CCSD(T)",
            ));
        }
        Level::CoupledCluster(_)
            if crate::coupled_cluster::route(spec) != crate::coupled_cluster::Route::Dense =>
        {
            return Err(refuse(
                format!("{subject} on a factorised coupled-cluster route"),
                "the field coupled cluster is wired on the dense route only. Drop engine.fock = \
                 \"df\" and engine.cholesky_threshold",
            ));
        }
        Level::Multireference(method) => validate_multireference(spec, method, &subject)?,
        _ => {}
    }
    if spec.method.fno_threshold.is_some() {
        return Err(refuse(
            format!("{subject} with frozen natural orbitals (method.fno_threshold)"),
            "the natural orbitals kept are chosen by an occupation threshold in each field. \
             Drop method.fno_threshold",
        ));
    }
    if spec.task.target.is_some() || spec.task.budget.is_some() {
        return Err(refuse(
            format!("{subject} chosen by the accuracy contract (task.target or task.budget)"),
            "the contract's ladder and error model are for energies. Name method.method and \
             method.basis",
        ));
    }
    if !spec.method.solvent.is_empty() || spec.embedding.is_some() {
        return Err(refuse(
            format!("{subject} in an environment"),
            "a correlated method in a solvent or embedding is not implemented. Drop the \
             environment",
        ));
    }
    Ok(())
}

fn validate_multireference(
    spec: &JobSpec,
    method: crate::multireference::Method,
    subject: &str,
) -> Result<()> {
    use crate::multireference::{Method, Route};
    if method == Method::Sci {
        return Err(refuse(
            format!("{subject} on selected configuration interaction"),
            "selected CI keeps the determinants above thresholds in each field, so the two \
             energies of a difference need not share a space. Name CASSCF, NEVPT2 or CASPT2",
        ));
    }
    if spec
        .method
        .multireference
        .as_ref()
        .is_some_and(|b| (b.states.is_some() || b.weights.is_some()) && b.target.is_none())
    {
        return Err(refuse(
            format!("{subject} of a state average (method.multireference.states)"),
            "a state-averaged energy is the weighted mean of several states, not a state's. \
             Name the state with method.multireference.target (0 is the lowest)",
        ));
    }
    if crate::multireference::route(spec) != Route::Dense {
        return Err(refuse(
            format!("{subject} on a factorised route"),
            "the field multireference energy is wired on the dense route only. Drop \
             engine.fock = \"df\" and engine.cholesky_threshold",
        ));
    }
    if let Some(selection) = spec
        .task
        .active_space
        .as_ref()
        .and_then(|a| a.selection.as_deref())
        .filter(|s| s.eq_ignore_ascii_case("avas") || s.eq_ignore_ascii_case("entropy"))
    {
        return Err(refuse(
            format!("{subject} with task.active_space.selection = {selection:?}"),
            "the AVAS and entropy rules choose the active orbitals by thresholds in each \
             field, so the two energies of a difference need not share a space. Name a window \
             (the default) or natural-orbital selection of the same size",
        ));
    }
    if spec.task.fcidump || spec.task.operators.is_some() {
        return Err(refuse(
            format!("{subject} with an export (task.fcidump or task.operators)"),
            "an export is the zero-field Hamiltonian's; run it from an energy job",
        ));
    }
    Ok(())
}

/// The dipole from its field energies: `energy(field)` is the method's
/// total in the uniform field `field`, atomic units.
///
/// # Errors
/// As `energy`.
pub(crate) fn evaluate(
    method: String,
    field: f64,
    energy: impl Fn([f64; 3]) -> Result<f64>,
) -> Result<FieldDipoleBlock> {
    let mut au = [0.0; 3];
    for (k, component) in au.iter_mut().enumerate() {
        let mut plus = [0.0; 3];
        plus[k] = field;
        let mut minus = [0.0; 3];
        minus[k] = -field;
        *component = -(energy(plus)? - energy(minus)?) / (2.0 * field);
    }
    let debye = au.map(|x| x * DEBYE_PER_AU);
    Ok(FieldDipoleBlock {
        method,
        au,
        debye,
        magnitude_debye: debye.iter().map(|x| x * x).sum::<f64>().sqrt(),
        field_au: field,
        evaluations: EVALUATIONS,
        origin_bohr: [0.0; 3],
    })
}

/// The plan's cost of a field dipole: the single point's times the seven
/// energies (the single point and six in a field). Every other job's cost
/// passes unchanged.
pub(crate) fn price(
    spec: &JobSpec,
    cost: qemicore_common::schema::plan::CostEstimate,
) -> qemicore_common::schema::plan::CostEstimate {
    use qemicore_common::schema::plan::CostEstimate;
    if !property_requested(spec) {
        return cost;
    }
    let energies = if requested(spec) {
        EVALUATIONS + 1
    } else {
        POLARIZABILITY_EVALUATIONS + 1
    };
    match cost {
        CostEstimate::Predicted {
            seconds,
            model,
            confidence,
        } => CostEstimate::Predicted {
            seconds: seconds * energies as f64,
            model: format!(
                "{model}; times {energies} energies — the single point and the field energies \
                 of the finite-field property"
            ),
            confidence,
        },
        CostEstimate::NotYet { not_yet } => CostEstimate::NotYet {
            not_yet: format!(
                "{not_yet}. The finite-field property repeats that energy {} more times, in a \
                 field",
                energies - 1
            ),
        },
    }
}

/// The static polarizability from field energies: `energy(field)` is the
/// method's total in the uniform field `field`. Second central differences,
/// `α_kk = −(E(+F e_k) + E(−F e_k) − 2E(0)) / F²` and
/// `α_kl = −(E(+,+) − E(+,−) − E(−,+) + E(−,−)) / 4F²`, nineteen energies;
/// symmetric by construction, so the reported asymmetry is zero.
///
/// # Errors
/// As `energy`.
#[expect(
    clippy::needless_range_loop,
    reason = "k and l are the field axes; the tensor's indices are which field moved, \
              and an iterator would hide which is which"
)]
pub(crate) fn polarizability(
    field: f64,
    energy: impl Fn([f64; 3]) -> Result<f64>,
) -> Result<qemicore_props::polarizability::Polarizability> {
    let at = |pairs: &[(usize, f64)]| {
        let mut f = [0.0; 3];
        for &(k, sign) in pairs {
            f[k] = sign * field;
        }
        energy(f)
    };
    let centre = at(&[])?;
    let mut tensor_au = [[0.0; 3]; 3];
    for k in 0..3 {
        let plus = at(&[(k, 1.0)])?;
        let minus = at(&[(k, -1.0)])?;
        tensor_au[k][k] = -(plus + minus - 2.0 * centre) / (field * field);
    }
    for k in 0..3 {
        for l in (k + 1)..3 {
            let pp = at(&[(k, 1.0), (l, 1.0)])?;
            let pm = at(&[(k, 1.0), (l, -1.0)])?;
            let mp = at(&[(k, -1.0), (l, 1.0)])?;
            let mm = at(&[(k, -1.0), (l, -1.0)])?;
            let value = -(pp - pm - mp + mm) / (4.0 * field * field);
            tensor_au[k][l] = value;
            tensor_au[l][k] = value;
        }
    }
    Ok(qemicore_props::polarizability::Polarizability {
        tensor_au,
        field,
        asymmetry: 0.0,
    })
}

/// Field energies per polarizability.
pub(crate) const POLARIZABILITY_EVALUATIONS: usize = 19;

/// The statement every correlated polarizability carries.
pub(crate) fn polarizability_statement(name: &str, field: f64) -> Warning {
    Warning {
        code: "FINITE_FIELD_POLARIZABILITY".into(),
        severity: Severity::Info,
        stage: "polarizability".into(),
        message: format!(
            "the {name} polarizability is the second derivative of its energy in a uniform \
             field of {field:e} au (nineteen field energies, the reference re-converged and \
             the method re-run in each): symmetric by construction, so its asymmetry is zero \
             and measures nothing. It truncates at O(F^2) and the energies' convergence enters \
             divided by F^2"
        ),
    }
}

/// The statement every field dipole carries.
pub(crate) fn statement(name: &str, field: f64) -> Warning {
    Warning {
        code: "FINITE_FIELD_DIPOLE".into(),
        severity: Severity::Info,
        stage: "dipole".into(),
        message: format!(
            "field_dipole is the {name} energy's dipole by central differences in a uniform \
             field of {field:e} au (six field energies, the reference re-converged and the \
             method re-run in each): the orbital-relaxed dipole, not an expectation value. It \
             truncates at O(F^2) and the energies' convergence enters divided by 2F; \
             props.dipole beside it is the reference determinant's"
        ),
    }
}

/// What the capabilities document says of the field dipoles.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "properties": [PROPERTY, "polarizability"],
        "methods": ["MP2", "CCSD", "CCSD(T)", "CASSCF", "NEVPT2", "CASPT2"],
        "references": "RHF or UHF (MP2, CC), RHF or ROHF (multireference), as the energy job; the dense route; a state average with method.multireference.target",
        "method": "mu_k = -(E(+F e_k) - E(-F e_k)) / 2F, six field energies, the reference re-converged and the method re-run in each field; the orbital-relaxed dipole",
        "field": "engine.field, default 2e-3 au, in the job's identity",
        "result": "field_dipole (au, debye, magnitude, field, origin = coordinate origin); props.dipole stays the reference's",
        "polarizability": "task.prop = polarizability: second central differences of the energy in the field, 19 energies, the polarizability block with method = finite-field-energy",
        "vibrational": "numerical frequencies with engine.ir_step (IR intensities from field dipoles at +-ir_step along each mode) and engine.raman_step (Raman activities from field polarizabilities at +-raman_step)",
        "refused": [
            "HF and Kohn-Sham (props.dipole already)",
            "PNO, frozen natural orbitals, selected CI, AVAS/entropy selections",
            "factorised coupled cluster and multireference routes",
            "an untargeted state average, exports, task.target/budget, environments"
        ],
        "certified_error_bound": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_linear_energy_gives_back_its_dipole() {
        let mu = [0.3, -0.2, 0.7];
        let block = evaluate("test".into(), 2e-3, |f| {
            Ok(-1.0 - mu.iter().zip(&f).map(|(m, x)| m * x).sum::<f64>() + 0.5 * f[0] * f[0])
        })
        .expect("dipole");
        for (got, want) in block.au.iter().zip(mu) {
            assert!((got - want).abs() < 1e-12, "{got} {want}");
        }
        assert_eq!(block.evaluations, 6);
    }

    /// A quadratic energy `E = E0 − μ·F − ½ Fᵀ α F` gives back `α` exactly,
    /// off-diagonal elements in their places.
    #[test]
    fn a_quadratic_energy_gives_back_its_polarizability() {
        let alpha = [[5.0, 0.3, -0.2], [0.3, 7.0, 0.1], [-0.2, 0.1, 9.0]];
        let mu = [0.1, -0.4, 0.2];
        let calls = std::cell::Cell::new(0);
        let found = polarizability(2e-3, |f| {
            calls.set(calls.get() + 1);
            let mut energy = -1.0 - mu.iter().zip(&f).map(|(m, x)| m * x).sum::<f64>();
            for (i, row) in alpha.iter().enumerate() {
                for (j, a) in row.iter().enumerate() {
                    energy -= 0.5 * f[i] * a * f[j];
                }
            }
            Ok(energy)
        })
        .expect("polarizability");
        assert_eq!(calls.get(), POLARIZABILITY_EVALUATIONS);
        for (got, want) in found.tensor_au.iter().flatten().zip(alpha.iter().flatten()) {
            assert!((got - want).abs() < 1e-7, "{got} {want}");
        }
    }
}
