//! The quantum-force cost model on a resource job:
//! `task.force_cost`.
//!
//! "Could this optimisation run on a quantum computer" has a number for an
//! answer, and this module is where a job produces it. The counting is
//! [`qemicore_estim::force_cost`]: how many state preparations make every
//! Hellmann–Feynman force component accurate to `ε_F`. What that module
//! needs and a job did not have is the derivative Hamiltonians themselves,
//! one per nuclear coordinate, over the job's active orbitals. [`run`]
//! assembles them.
//!
//! # What a derivative Hamiltonian contains
//!
//! The derivative of the active-space Hamiltonian's integrals **at fixed
//! molecular-orbital coefficients**, with every basis function moving with
//! its atom:
//!
//! ```text
//! ∂h_pq/∂x   = Cᵀ [∂T/∂x + ∂V/∂x] C  +  Σ_i^core [ 2 ∂(pq|ii)/∂x − ∂(pi|qi)/∂x ]
//! ∂(pq|rs)/∂x = the AO derivative integrals contracted with the same C
//! ```
//!
//! `∂V/∂x` includes the derivative of the operator itself. The frozen core's
//! Coulomb and exchange enter the one-body part because the core is folded
//! into the active Hamiltonian's one-body part.
//!
//! # What it does not contain
//!
//! The overlap-derivative term that restores orthonormality of the orbitals
//! at the displaced geometry, the response of the orbital coefficients, the
//! nuclear-repulsion derivative and the derivative of the core's own energy.
//! The first two are not expectation values of a derivative Hamiltonian over
//! the measured density matrices alone; the last two are classical numbers.
//! [`qemicore_estim::force_cost::EXCLUDED`] says the same of the count, and
//! the result carries both statements.
//!
//! # How the integrals are obtained
//!
//! `qemicore_ints::gradient` never materialises a derivative-integral array:
//! it contracts each derivative quartet with a density as it is computed. The
//! contraction is a quadratic form in that density, so one matrix element is
//! recovered by polarisation. With the pair density
//! `D^{pq} = ½ (c_p c_qᵀ + c_q c_pᵀ)` and
//! `Q(D) = ½ Σ D_μν D_λσ ∂(μν|λσ)/∂x` — the Coulomb part of the two-electron
//! gradient —
//!
//! ```text
//! ∂(pq|rs)/∂x = Q(D^{pq} + D^{rs}) − Q(D^{pq}) − Q(D^{rs}),      ∂(pq|pq)/∂x = 2 Q(D^{pq}).
//! ```
//!
//! That is `P (P + 1) / 2` gradient contractions for `P = m (m + 1) / 2`
//! orbital pairs, which is why the active space has a ceiling here.
//!
//! # Refusals
//!
//! `task.force_cost` anywhere but a `resource` job on the all-electron
//! restricted route with an active space and dense integrals; more than
//! [`MAX_ORBITALS`] active orbitals; and everything
//! [`qemicore_estim::force_cost::run`] refuses, whose error is the job's
//! error unchanged.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{ForceCostSpec, JobSpec};
use qemicore_common::schema::result::{ForceComponentInfo, ForceCostInfo, ResourceInfo};
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveSpace;
use qemicore_estim::force_cost::{self as estimator, Derivative, Estimator};
use qemicore_estim::grouping::Commutation;
use qemicore_estim::pauli_estimation::Allocation;
use qemicore_estim::stats::Confidence;
use qemicore_ints::gradient::{self, OneElectron};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// `ε_F` when the job gives none, in Hartree per Bohr: the tolerance a
/// geometry that means anything is converged to.
pub const DEFAULT_TOLERANCE: f64 = 1e-4;

/// `δ` when the job gives none.
pub const DEFAULT_FAILURE_PROBABILITY: f64 = 0.05;

/// Geometry steps the count is multiplied out to when the job gives none.
pub const DEFAULT_OPTIMIZATION_STEPS: u32 = 30;

/// Most active orbitals the derivative Hamiltonians are assembled over.
///
/// The polarisation identity costs `P (P + 1) / 2` two-electron gradient
/// contractions for `P = m (m + 1) / 2` pairs: 666 at eight orbitals.
pub const MAX_ORBITALS: usize = 8;

/// Derivative integrals smaller than this, in Hartree per Bohr, are zero.
///
/// An integral that vanishes by symmetry arrives from the polarisation
/// identity as the rounding of a difference of gradients. The count reads
/// which integrals are non-zero, so that rounding must not be counted.
pub const NOISE_FLOOR: f64 = 1e-12;

/// The spellings of the measurement schemes, in the order they are offered.
pub const ESTIMATORS: [&str; 4] = [
    "fermionic_shadows",
    "pauli_shadows",
    "grouped_pauli",
    "number_conserving_shadows",
];

/// The spellings of what a count rests on.
pub const CONFIDENCES: [&str; 2] = ["bound", "estimate"];

/// What the derivative Hamiltonians contain, as every result states it.
pub const INCLUDED: &str = "the derivative of the active-space Hamiltonian's integrals at \
    fixed molecular-orbital coefficients, basis functions moving with their atoms: the \
    kinetic and nuclear-attraction derivatives (with the derivative of the operator itself) \
    and the frozen core's Coulomb and exchange in the one-body part, and the two-electron \
    derivative integrals over the active orbitals";

/// What they leave out beyond the estimator's own exclusions.
pub const NOT_ASSEMBLED: &str = "The overlap-derivative (reorthonormalisation) term, the \
    response of the orbital coefficients and the derivative of the frozen core's own energy \
    are not in the derivative Hamiltonians";

/// What the multiplied-out counts are.
pub const ARITHMETIC: &str = "Plain arithmetic on the count above, not a second estimate: one \
    geometry step is one force, an optimisation is that many forces, and a preparation is \
    taken as one phase estimation at the job's task.precision. The number of steps is the \
    request's, not a prediction, and the precision a force needs of each preparation was not \
    analysed";

fn invalid(member: &str, message: String) -> QError {
    QError::InvalidInput {
        field: if member.is_empty() {
            "task.force_cost".into()
        } else {
            format!("task.force_cost.{member}")
        },
        message,
    }
}

fn refuse(what: &str, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

/// The resolved controls of the cost model.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Controls {
    tolerance: f64,
    failure_probability: f64,
    estimator: &'static str,
    confidence: &'static str,
    optimization_steps: u32,
}

fn spelled(member: &str, given: Option<&str>, table: &[&'static str]) -> Result<&'static str> {
    let Some(given) = given else {
        return Ok(table[0]);
    };
    table
        .iter()
        .copied()
        .find(|name| name.eq_ignore_ascii_case(given))
        .ok_or_else(|| {
            invalid(
                member,
                format!("expected one of {}; got {given:?}", table.join(", ")),
            )
        })
}

/// Whether the job asks for the cost model.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.force_cost.is_some()
}

/// Refuse `task.force_cost` on every job that cannot answer it.
///
/// # Errors
/// [`QError::InvalidInput`] on a job that is not a resource estimate over an
/// active space, and [`QError::Unsupported`] on a route the derivative
/// Hamiltonians are not assembled on.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    if !spec.task.prop.eq_ignore_ascii_case("resource") {
        return Err(invalid(
            "",
            format!(
                "the quantum-force cost model belongs to task.prop = \"resource\": it counts \
                 the state preparations of a force over the Hamiltonian that job estimates. \
                 task.prop is {:?}, which reads none of it. Drop the block",
                spec.task.prop
            ),
        ));
    }
    let Some(active) = spec.task.active_space.as_ref() else {
        return Err(invalid(
            "",
            "the cost model is over an active space: name one in task.active_space. The \
             derivative Hamiltonians are assembled pair by pair, which every orbital of a \
             molecule is too many for"
                .into(),
        ));
    };
    for (route, taken) in [
        (
            "a periodic cell or a crystal format",
            crate::periodic::requested(spec),
        ),
        (
            "a retained interaction (engine.interaction)",
            crate::interaction::requested(spec),
        ),
        (
            "an effective core potential (ECP method or method.ecp)",
            crate::ecp::requested(spec),
        ),
        (
            "an X2C Hamiltonian or an explicit nuclear model",
            crate::x2c::requested(spec),
        ),
        (
            "a joint or factory allocation (task.encoding)",
            crate::resource_joint::requested(spec)
                || crate::resource_factory_optimization::any_requested(spec),
        ),
        (
            "the enclosed active-space diagnostic",
            active
                .diagnostic
                .as_deref()
                .is_some_and(|name| name.eq_ignore_ascii_case("enclosed")),
        ),
        ("embedding charges", spec.embedding.is_some()),
        (
            "a solvent",
            !spec.method.solvent.is_empty() && !spec.method.solvent.eq_ignore_ascii_case("none"),
        ),
    ] {
        if taken {
            return Err(refuse(
                &format!("the quantum-force cost model (task.force_cost) with {route}"),
                "the derivative Hamiltonians are assembled on the all-electron restricted \
                 route in vacuum, from the nuclear gradient's own derivative integrals; no \
                 other route has them",
            ));
        }
    }
    if active.orbitals as usize > MAX_ORBITALS {
        return Err(too_many_orbitals(active.orbitals as usize));
    }
    controls(spec).map(|_| ())
}

fn too_many_orbitals(orbitals: usize) -> QError {
    refuse(
        &format!("the quantum-force cost model over {orbitals} active orbitals"),
        "the derivative Hamiltonians are assembled by one two-electron gradient contraction \
         per pair of orbital pairs, and are offered for at most 8 active orbitals",
    )
}

/// The controls a job resolves to, or `None` when it does not ask.
///
/// # Errors
/// [`QError::InvalidInput`] for a spelling that is not offered and for a
/// count of steps that is zero. The tolerance and the failure probability
/// are checked by the estimator, in its own words.
pub(crate) fn controls(spec: &JobSpec) -> Result<Option<Controls>> {
    let Some(block) = spec.task.force_cost.as_ref() else {
        return Ok(None);
    };
    let optimization_steps = block
        .optimization_steps
        .unwrap_or(DEFAULT_OPTIMIZATION_STEPS);
    if optimization_steps == 0 {
        return Err(invalid(
            "optimization_steps",
            "an optimisation has at least one geometry step".into(),
        ));
    }
    Ok(Some(Controls {
        tolerance: block.tolerance.unwrap_or(DEFAULT_TOLERANCE),
        failure_probability: block
            .failure_probability
            .unwrap_or(DEFAULT_FAILURE_PROBABILITY),
        estimator: spelled("estimator", block.estimator.as_deref(), &ESTIMATORS)?,
        confidence: spelled("confidence", block.confidence.as_deref(), &CONFIDENCES)?,
        optimization_steps,
    }))
}

/// The block as the identity-bearing document carries it: every member
/// spelled out.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn canonical(spec: &JobSpec) -> Result<Option<ForceCostSpec>> {
    validate_request(spec)?;
    Ok(controls(spec)?.map(|resolved| ForceCostSpec {
        tolerance: Some(resolved.tolerance),
        failure_probability: Some(resolved.failure_probability),
        estimator: Some(resolved.estimator.to_owned()),
        confidence: Some(resolved.confidence.to_owned()),
        optimization_steps: Some(resolved.optimization_steps),
    }))
}

/// `½ (c_p c_qᵀ + c_q c_pᵀ)`.
fn pair_density(coefficients: &Matrix<f64>, p: usize, q: usize) -> Matrix<f64> {
    let nbf = coefficients.rows();
    let mut out = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            out.set(
                mu,
                nu,
                0.5 * (coefficients.get(mu, p) * coefficients.get(nu, q)
                    + coefficients.get(mu, q) * coefficients.get(nu, p)),
            );
        }
    }
    out
}

/// `a + b`, element by element.
fn added(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out.set(i, j, a.get(i, j) + b.get(i, j));
        }
    }
    out
}

/// `target += factor · source`, atom by atom and axis by axis.
fn accumulate(target: &mut [[f64; 3]], source: &[[f64; 3]], factor: f64) {
    for (into, from) in target.iter_mut().zip(source) {
        for axis in 0..3 {
            into[axis] += factor * from[axis];
        }
    }
}

/// The one-body derivative of every orbital pair: kinetic, nuclear
/// attraction and the frozen core's mean field.
fn one_body(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    coefficients: &Matrix<f64>,
    core: &[usize],
    densities: &[Matrix<f64>],
) -> Result<Vec<Vec<[f64; 3]>>> {
    let nbf = basis.n_functions();
    // The core's density, `2 Σ_i c_i c_iᵀ`, and the full restricted
    // two-electron form `Q(P) = ½ P·J·P − ¼ P·K·P` of it. The cross term of
    // that form between a pair density and the core density is
    // `Σ_i [2 (pq|ii) − (pi|qi)]`, differentiated.
    let core_part = if core.is_empty() {
        None
    } else {
        let mut density = Matrix::zeros(nbf, nbf);
        for &orbital in core {
            let doubled = pair_density(coefficients, orbital, orbital);
            density = density.axpy(2.0, &doubled)?;
        }
        let own = gradient::two_electron(ctx, basis, &density)?;
        Some((density, own))
    };
    let mut out = Vec::with_capacity(densities.len());
    for density in densities {
        ctx.check_cancelled()?;
        let mut element = gradient::one_electron(ctx, mol, basis, OneElectron::Kinetic, density)?;
        let nuclear =
            gradient::one_electron(ctx, mol, basis, OneElectron::NuclearAttraction, density)?;
        accumulate(&mut element, &nuclear, 1.0);
        if let Some((core_density, core_own)) = core_part.as_ref() {
            let both = gradient::two_electron(ctx, basis, &added(density, core_density))?;
            let alone = gradient::two_electron(ctx, basis, density)?;
            accumulate(&mut element, &both, 1.0);
            accumulate(&mut element, &alone, -1.0);
            accumulate(&mut element, core_own, -1.0);
        }
        out.push(element);
    }
    Ok(out)
}

/// The Coulomb part of the two-electron gradient, `½ Σ D D ∂(μν|λσ)/∂x`.
fn coulomb(ctx: &Ctx, basis: &BasisSet, density: &Matrix<f64>) -> Result<Vec<[f64; 3]>> {
    let nbf = basis.n_functions();
    gradient::two_electron_scaled(ctx, basis, density, &Matrix::zeros(nbf, nbf), 0.0)
}

fn floored(value: f64) -> f64 {
    if value.abs() < NOISE_FLOOR {
        0.0
    } else {
        value
    }
}

/// The derivative Hamiltonians of a molecule over an active space, one per
/// nuclear coordinate: atom by atom, and `x`, `y`, `z` within an atom.
///
/// `coefficients` holds the orbitals the active space indexes, as columns in
/// the basis `basis`; `space.core` is folded into the one-body part. See the
/// module documentation for what the integrals are and are not.
///
/// # Errors
/// [`QError::Unsupported`] for more than [`MAX_ORBITALS`] active orbitals or
/// more components than the estimator takes; [`QError::InvalidInput`] for an
/// empty space, coefficients that are not over `basis`, or an orbital index
/// past them; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<Vec<Derivative>> {
    ctx.check_cancelled()?;
    let m = space.active.len();
    let nbf = basis.n_functions();
    if m == 0 {
        return Err(invalid("", "the active space has no orbital".into()));
    }
    if m > MAX_ORBITALS {
        return Err(too_many_orbitals(m));
    }
    if coefficients.rows() != nbf
        || space
            .active
            .iter()
            .chain(&space.core)
            .any(|&orbital| orbital >= coefficients.cols())
    {
        return Err(invalid(
            "",
            format!(
                "the orbitals are {}x{} and the basis has {nbf} functions; the active space \
                 indexes orbitals they do not hold",
                coefficients.rows(),
                coefficients.cols()
            ),
        ));
    }
    let atoms = mol.len();
    let components = atoms * 3;
    if components > estimator::MAX_COMPONENTS {
        return Err(refuse(
            &format!("a force of {components} components"),
            "one report covers at most 4096 components",
        ));
    }
    let pairs: Vec<(usize, usize)> = (0..m).flat_map(|p| (0..=p).map(move |q| (p, q))).collect();
    let count = pairs.len();
    // Every array held at once: the pair densities, the pair-of-pairs
    // gradients and the derivative Hamiltonians themselves.
    let bytes = 8_u64
        .saturating_mul(count as u64)
        .saturating_mul((nbf * nbf) as u64)
        .saturating_add(
            8_u64
                .saturating_mul(components as u64)
                .saturating_mul((m * m * m * m + m * m + count * count) as u64),
        );
    ctx.memory().check(bytes)?;
    let densities: Vec<Matrix<f64>> = pairs
        .iter()
        .map(|&(p, q)| pair_density(coefficients, space.active[p], space.active[q]))
        .collect();
    let one = one_body(ctx, mol, basis, coefficients, &space.core, &densities)?;

    let mut single = Vec::with_capacity(count);
    for density in &densities {
        ctx.check_cancelled()?;
        single.push(coulomb(ctx, basis, density)?);
    }
    // `two[k][l]`, `l ≤ k`: the derivative of `(pq|rs)` for the pairs `k` and `l`.
    let mut two: Vec<Vec<Vec<[f64; 3]>>> = Vec::with_capacity(count);
    for k in 0..count {
        let mut row = Vec::with_capacity(k + 1);
        for l in 0..=k {
            ctx.check_cancelled()?;
            let mut element = vec![[0.0; 3]; atoms];
            if k == l {
                accumulate(&mut element, &single[k], 2.0);
            } else {
                let both = coulomb(ctx, basis, &added(&densities[k], &densities[l]))?;
                accumulate(&mut element, &both, 1.0);
                accumulate(&mut element, &single[k], -1.0);
                accumulate(&mut element, &single[l], -1.0);
            }
            row.push(element);
        }
        two.push(row);
    }

    let pair_index = |p: usize, q: usize| {
        let (high, low) = if p >= q { (p, q) } else { (q, p) };
        high * (high + 1) / 2 + low
    };
    let mut out = Vec::with_capacity(components);
    for atom in 0..atoms {
        for axis in 0..3 {
            let mut one_body = Matrix::zeros(m, m);
            let mut two_body = vec![0.0; m * m * m * m];
            for p in 0..m {
                for q in 0..m {
                    let k = pair_index(p, q);
                    one_body.set(p, q, floored(one[k][atom][axis]));
                    for r in 0..m {
                        for s in 0..m {
                            let l = pair_index(r, s);
                            let (high, low) = if k >= l { (k, l) } else { (l, k) };
                            two_body[((p * m + q) * m + r) * m + s] =
                                floored(two[high][low][atom][axis]);
                        }
                    }
                }
            }
            out.push(Derivative { one_body, two_body });
        }
    }
    Ok(out)
}

fn estimator_of(name: &str) -> Estimator {
    match name {
        "pauli_shadows" => Estimator::PauliShadows,
        "grouped_pauli" => Estimator::GroupedPauli {
            commutation: Commutation::QubitWise,
            allocation: Allocation::WeightProportional,
        },
        "number_conserving_shadows" => Estimator::NumberConservingShadows,
        _ => Estimator::FermionicShadows,
    }
}

fn estimator_label(name: &str) -> String {
    match name {
        "grouped_pauli" => {
            "grouped_pauli (qubit-wise commuting groups, shots proportional to group weight)"
                .to_owned()
        }
        other => other.to_owned(),
    }
}

fn product(preparations: u64, steps: u32) -> Result<u64> {
    preparations
        .checked_mul(u64::from(steps))
        .ok_or_else(|| QError::Numeric {
            operation: "force_cost/arithmetic".into(),
            message: format!(
                "{preparations} state preparations times {steps} geometry steps does not fit \
                 a 64-bit count"
            ),
        })
}

/// Count the state preparations of a force for the job's active space and
/// attach the report to its resource estimate.
///
/// A job that does not ask returns its estimate unchanged.
///
/// # Errors
/// [`QError::Unsupported`] when the job kept no dense integrals to select
/// the active orbitals from; everything [`run`] and
/// [`qemicore_estim::force_cost::run`] refuse, unchanged.
#[allow(
    clippy::too_many_arguments,
    reason = "the reference, its integrals and the active space of one job, each read once"
)]
pub(crate) fn attach(
    ctx: &Ctx,
    spec: &JobSpec,
    engine: qemicore_ints::MdEngine,
    basis: &BasisSet,
    mol: &Molecule,
    reference: Option<&qemicore_scf::rhf::RhfResult>,
    eri: Option<&qemicore_ints::EriArray>,
    active: Option<&crate::settings::ActiveSpaceSettings>,
    resource: Option<ResourceInfo>,
) -> Result<Option<ResourceInfo>> {
    let Some(resolved) = controls(spec)? else {
        return Ok(resource);
    };
    let stage = ctx.stage("force_cost");
    let scoped = stage.ctx();
    let missing = |what: &str| QError::Internal {
        location: "force_cost::attach".into(),
        message: format!("a force cost was dispatched without {what}"),
    };
    let mut resource = resource.ok_or_else(|| missing("a resource estimate"))?;
    let reference = reference.ok_or_else(|| missing("a restricted reference"))?;
    let active = active.ok_or_else(|| missing("an active space"))?;
    // Read as the full array only past the opt-in above: a packed array is
    // unpacked by this read, and a job that asked for no force cost must not
    // pay for it.
    let eri: &[f64] = eri.ok_or_else(|| {
        refuse(
            "the quantum-force cost model (task.force_cost) on a job that holds no dense \
             integrals",
            "the active orbitals are selected again from the dense integrals; run the job \
             with engine.fock = \"dense\"",
        )
    })?;
    let (coefficients, space, ..) = crate::execute::select_active_orbitals(
        scoped,
        engine,
        mol,
        basis,
        crate::execute::ActiveIntegrals::Dense(eri),
        reference,
        active,
    )?;
    let derivatives = run(scoped, mol, basis, &coefficients, &space)?;
    let report = estimator::run(
        scoped,
        &derivatives,
        None,
        &estimator::Options {
            epsilon: resolved.tolerance,
            failure_probability: resolved.failure_probability,
            estimator: estimator_of(resolved.estimator),
            basis: if resolved.confidence == "estimate" {
                Confidence::Estimate
            } else {
                Confidence::Bound
            },
        },
    )?;
    let per_optimization = product(report.state_preparations, resolved.optimization_steps)?;
    let components: Vec<ForceComponentInfo> = report
        .components
        .iter()
        .enumerate()
        .map(|(index, component)| ForceComponentInfo {
            atom: index / 3,
            axis: ["x", "y", "z"][index % 3].to_owned(),
            rdm_terms: component.rdm_terms,
            rdm_weight: component.rdm_weight,
            pauli_terms: component.pauli_terms,
            one_norm: component.one_norm,
        })
        .collect();
    #[allow(
        clippy::cast_precision_loss,
        reason = "a count multiplied into a floating-point query count"
    )]
    let (per_force, per_run) = (
        report.state_preparations as f64 * resource.queries,
        per_optimization as f64 * resource.queries,
    );
    resource.force_cost = Some(ForceCostInfo {
        tolerance: resolved.tolerance,
        failure_probability: resolved.failure_probability,
        estimator: estimator_label(resolved.estimator),
        confidence: resolved.confidence.to_owned(),
        rule: report.rule.to_owned(),
        orbitals: space.orbitals(),
        rdm_terms: components.iter().map(|c| c.rdm_terms).max().unwrap_or(0),
        one_norm: components.iter().map(|c| c.one_norm).fold(0.0, f64::max),
        components,
        distinct_strings: report.distinct_strings,
        settings: report.settings,
        state_preparations: report.state_preparations,
        preparations_per_geometry_step: report.state_preparations,
        optimization_steps: resolved.optimization_steps,
        preparations_per_optimization: per_optimization,
        queries_per_preparation: resource.queries,
        queries_per_force: per_force,
        queries_per_optimization: per_run,
        arithmetic: ARITHMETIC.to_owned(),
        included: INCLUDED.to_owned(),
        excluded: format!("{}. {NOT_ASSEMBLED}", report.excluded),
    });
    Ok(Some(resource))
}

/// What the capabilities document says of the cost model.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.force_cost on task.prop = \"resource\" with task.active_space",
        "tolerance_default_ha_per_bohr": DEFAULT_TOLERANCE,
        "failure_probability_default": DEFAULT_FAILURE_PROBABILITY,
        "optimization_steps_default": DEFAULT_OPTIMIZATION_STEPS,
        "estimators": ESTIMATORS,
        "confidence": CONFIDENCES,
        "max_active_orbitals": MAX_ORBITALS,
        "max_components": estimator::MAX_COMPONENTS,
        "noise_floor_ha_per_bohr": NOISE_FLOOR,
        "included": INCLUDED,
        "excluded": format!("{}. {NOT_ASSEMBLED}", estimator::EXCLUDED),
        "refused": "number_conserving_shadows (no constant is held for its bound) and \
                    confidence = \"estimate\" (the job prepares no state to take variances \
                    in), each in the estimator's own words; every route but the all-electron \
                    restricted one in vacuum with dense integrals",
        "arithmetic": ARITHMETIC,
    })
}
