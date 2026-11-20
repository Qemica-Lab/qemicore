//! Native fixed-geometry Boys–Bernardi function counterpoise.
//! Other fragments retain basis functions but contribute no nuclear attraction,
//! nuclear repulsion or electrons. This estimates BSSE, not the remaining CBS
//! error, a binding energy relative to relaxed fragments, or a physical bound.
use crate::settings::Resolved;
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        counterpoise::{
            CounterpoiseBlock, CounterpoiseResult, CounterpoiseSpec, FragmentResult, FragmentSpec,
        },
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_mol::Molecule;
use qemicore_scf::{ScfSettings, driver::FockBuild};
use qemicore_tensor::{dual::Real, workspace::Reservation};

mod fragment;
/// Identity of the fixed-geometry reference, basis and grid convention.
pub const METHOD: &str = "boys-bernardi-native-full-basis/1";
pub(crate) const MAX_ATOMS: usize = 32;
pub(crate) const MAX_FUNCTIONS: usize = 96;
pub(crate) const MAX_POINTS: usize = 524_288;

pub(crate) fn canonical(
    spec: &JobSpec,
    scf: ScfSettings,
    frozen_core: usize,
) -> Result<Option<CounterpoiseSpec>> {
    let Some(request) = &spec.task.counterpoise else {
        return Ok(None);
    };
    let method = spec.method.method.to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "UHF" | "ROHF" | "MP2")
        || (method == "ROHF" && (!spec.method.functional.is_empty() || spec.method.xc.is_some()))
    {
        return Err(invalid(
            "counterpoise requires native HF/KS or MP2; ROHF with a functional is unsupported",
        ));
    }
    if spec.task.prop != "energy"
        || spec.task.target.is_some()
        || spec.task.budget.is_some()
        || frozen_core != 0
        || spec.method.fno_threshold.is_some()
        || matches!(scf.fock, FockBuild::DensityFitted { .. })
        || spec.method.basis.contains('[')
    {
        return Err(invalid(
            "counterpoise requires a pinned single-basis energy job, dense/direct Fock, all-electron correlation without FNO, and no target/time-budget selection",
        ));
    }
    if spec.method.method.eq_ignore_ascii_case("MP2") && !matches!(scf.fock, FockBuild::Dense) {
        return Err(invalid(
            "counterpoise MP2 currently requires dense integrals",
        ));
    }
    let mol = crate::settings::molecule_of(spec)?;
    let mut request = request.clone();
    validate_fragments(&mol, &mut request)?;
    Ok(Some(request))
}

fn validate_fragments(mol: &Molecule, request: &mut CounterpoiseSpec) -> Result<()> {
    mol.validate()?;
    if mol.len() > MAX_ATOMS || request.fragments.len() < 2 || request.fragments.len() > mol.len() {
        return Err(invalid(
            "requires 2..32 nonempty fragments forming a complete atom partition",
        ));
    }
    let mut seen = vec![false; mol.len()];
    let mut charge = 0_i64;
    for f in &mut request.fragments {
        if f.atoms.is_empty() {
            return Err(invalid("empty fragment"));
        }
        f.atoms.sort_unstable();
        for &a in &f.atoms {
            if a >= mol.len() || seen[a] {
                return Err(invalid(
                    "fragment atom indices must be disjoint, zero-based and within the complex",
                ));
            }
            seen[a] = true;
        }
        let part = molecule(mol, f)?;
        if part.n_electrons()? == 0 {
            return Err(invalid("fragments must contain electrons"));
        }
        charge += i64::from(f.charge);
    }
    if seen.contains(&false) || charge != i64::from(mol.charge) {
        return Err(invalid(
            "fragments must cover every atom and conserve the complex charge",
        ));
    }
    Ok(())
}

fn molecule(mol: &Molecule, fragment: &FragmentSpec) -> Result<Molecule> {
    Molecule::new(
        fragment
            .atoms
            .iter()
            .map(|&a| mol.atoms[a].clone())
            .collect(),
        fragment.charge,
        fragment.multiplicity,
    )
}

/// Admitted fragment-calculation peak, including dense MP2 transformations and
/// full-complex KS grid tables. Inputs and retained complex outputs are additional.
/// # Errors
/// Refuses unsupported layouts, overflow, cancellation and excessive grid size.
pub fn workspace_bytes(ctx: &Ctx, resolved: &Resolved) -> Result<u64> {
    ctx.check_cancelled()?;
    let mol = crate::settings::molecule_of(&resolved.spec)?;
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol)?;
    let n = basis.n_functions();
    if mol.len() > MAX_ATOMS || n == 0 || n > MAX_FUNCTIONS {
        return Err(invalid(
            "counterpoise supports at most 32 atoms and 96 orbital functions",
        ));
    }
    let is_ks = !resolved.spec.method.functional.is_empty() || resolved.spec.method.xc.is_some();
    let points = if is_ks {
        resolved.grid.unwrap_or_default().max_points(mol.len())?
    } else {
        0
    };
    if points > MAX_POINTS {
        return Err(invalid(
            "counterpoise KS grid exceeds 524288 unpruned points",
        ));
    }
    let history = resolved.scf.diis_space;
    let bytes = n
        .checked_pow(4)
        .and_then(|v| v.checked_mul(96))
        .and_then(|v| {
            n.checked_mul(n)
                .and_then(|m| {
                    history
                        .checked_mul(32)
                        .and_then(|h| h.checked_add(4096))
                        .and_then(|h| m.checked_mul(h))
                })
                .and_then(|m| v.checked_add(m))
        })
        .and_then(|v| {
            n.checked_mul(128)
                .and_then(|m| m.checked_add(1024))
                .and_then(|m| m.checked_mul(points))
                .and_then(|m| v.checked_add(m))
        })
        .and_then(|v| v.checked_add((8 << 20) + (1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| invalid("counterpoise workspace overflow"))?;
    Ok(bytes)
}

/// Evaluate own- and full-basis fragment energies at the supplied complex geometry.
/// `complex_energy` must be the converged total energy of this resolved job.
/// Fragments use core guesses; open HF/MP2 fragments use UHF, or ROHF for a
/// ROHF parent. KS ghost calculations retain the full complex quadrature.
/// No fragment relaxation, external engine or atom-type substitution is involved.
/// # Errors
/// Refuses invalid partitions, unsupported settings, unavailable references,
/// nonfinite arithmetic, exhausted memory and cancellation; no partial correction.
pub fn run(ctx: &Ctx, resolved: &Resolved, complex_energy: f64) -> Result<CounterpoiseBlock> {
    if !complex_energy.is_finite() {
        return Err(invalid("complex energy must be finite"));
    }
    let spec = &resolved.spec;
    let request = canonical(spec, resolved.scf, resolved.frozen_core)?
        .ok_or_else(|| invalid("missing counterpoise request"))?;
    let bytes = workspace_bytes(ctx, resolved)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let work = ctx.child("counterpoise").with_memory_limit(bytes);
    let mol = crate::settings::molecule_of(spec)?;
    let full_basis = BasisSet::build(&spec.method.basis, &mol)?;
    let mut fragments = Vec::with_capacity(request.fragments.len());
    for input in request.fragments {
        work.check_cancelled()?;
        let part = molecule(&mol, &input)?;
        let own_basis = BasisSet::build(&spec.method.basis, &part)?;
        let own = fragment::energy(&work, resolved, &part, &part, &own_basis)?;
        let ghost = fragment::energy(&work, resolved, &part, &mol, &full_basis)?;
        fragments.push(FragmentResult {
            fragment: input.into(),
            own,
            ghost,
        });
    }
    work.check_cancelled()?;
    let own: Vec<_> = fragments.iter().map(|f| f.own.total).collect();
    let ghost: Vec<_> = fragments.iter().map(|f| f.ghost.total).collect();
    let [
        uncorrected_interaction,
        corrected_interaction,
        correction,
        corrected_total,
    ] = differences(complex_energy, &own, &ghost);
    if [
        uncorrected_interaction,
        corrected_interaction,
        correction,
        corrected_total,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid("counterpoise energy difference overflow"));
    }
    Ok(CounterpoiseBlock {
        method: METHOD.into(),
        geometry_hash: mol.content_hash()?.to_string(),
        basis: full_basis.name,
        complex_energy,
        uncorrected_interaction,
        corrected_interaction,
        correction,
        corrected_total,
        fragments,
    })
}

fn differences<T: Real>(complex: T, own: &[T], ghost: &[T]) -> [T; 4] {
    let own = qemicore_tensor::reduce::sum_real(own);
    let ghost = qemicore_tensor::reduce::sum_real(ghost);
    let correction = own - ghost;
    [
        complex - own,
        complex - ghost,
        correction,
        complex + correction,
    ]
}

pub(crate) fn attach(ctx: &Ctx, resolved: &Resolved, result: &mut CalcResult) -> Result<()> {
    if resolved.spec.task.counterpoise.is_none() || result.status == Status::Fail {
        return Ok(());
    }
    result.counterpoise = Some(match run(ctx, resolved, result.energy.total) {
        Ok(data) => CounterpoiseResult::Computed {
            data: Box::new(data),
        },
        Err(error) => {
            result.status = Status::Warn;
            result.warnings.push(qemicore_common::error::Warning {code:"COUNTERPOISE_UNAVAILABLE".into(),severity:qemicore_common::error::Severity::Warning,stage:"counterpoise".into(),message:"Counterpoise could not complete every fragment calculation; the uncorrected complex energy is retained. See counterpoise.error; no partial correction is supplied.".into()});
            CounterpoiseResult::Unavailable { error }
        }
    });
    ctx.check_cancelled()
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.counterpoise".into(),
        message: message.into(),
    }
}

pub(crate) fn is_current(ctx: &Ctx, result: &CalcResult, spec: &JobSpec) -> bool {
    if spec.task.counterpoise.is_none() {
        return true;
    }
    let Some(CounterpoiseResult::Computed { data }) = &result.counterpoise else {
        return false;
    };
    current_record(ctx, data, result.energy.total, spec).unwrap_or(false)
}

fn current_record(
    ctx: &Ctx,
    data: &CounterpoiseBlock,
    complex: f64,
    spec: &JobSpec,
) -> Result<bool> {
    ctx.check_cancelled()?;
    let resolved = crate::settings::resolve(spec)?;
    let request = resolved
        .spec
        .task
        .counterpoise
        .as_ref()
        .ok_or_else(|| invalid("missing cached partition"))?;
    let mol = crate::settings::molecule_of(spec)?;
    let full = BasisSet::build(&resolved.spec.method.basis, &mol)?;
    if data.method != METHOD
        || data.geometry_hash != mol.content_hash()?.to_string()
        || data.basis != full.name
        || !complex.is_finite()
        || data.complex_energy.to_bits() != complex.to_bits()
        || data.fragments.len() != request.fragments.len()
    {
        return Ok(false);
    }
    for (f, input) in data.fragments.iter().zip(&request.fragments) {
        ctx.check_cancelled()?;
        let mol = molecule(&mol, input)?;
        let own = BasisSet::build(&resolved.spec.method.basis, &mol)?;
        if f.fragment != input.clone().into()
            || f.own.basis_functions != own.n_functions()
            || f.ghost.basis_functions != full.n_functions()
        {
            return Ok(false);
        }
        for energy in [&f.own, &f.ghost] {
            let method = resolved.spec.method.method.to_ascii_uppercase();
            let reference = if method == "ROHF" {
                "ROHF"
            } else if mol.multiplicity == 1 && method != "UHF" {
                "RHF"
            } else {
                "UHF"
            };
            let ks =
                !resolved.spec.method.functional.is_empty() || resolved.spec.method.xc.is_some();
            if energy.reference != reference
                || energy.correlation.is_some() != (method == "MP2")
                || energy.grid_electrons.is_some() != ks
                || energy.s_squared.is_some() != (reference == "UHF")
                || (method != "MP2" && energy.smallest_denominator.is_some())
                || energy.smallest_denominator.is_some_and(|v| v <= 0.0)
                || energy.grid_electrons.is_some_and(|v| v < 0.0)
                || !energy.scf.is_finite()
                || !energy.total.is_finite()
                || !energy.residual.is_finite()
                || energy.residual < 0.0
                || energy.residual >= resolved.scf.convergence
                || energy.iterations < 2
                || energy.iterations > resolved.scf.max_iterations
                || [
                    energy.correlation,
                    energy.grid_electrons,
                    energy.s_squared,
                    energy.smallest_denominator,
                ]
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
                || energy.total.to_bits()
                    != (energy.scf + energy.correlation.unwrap_or(0.0)).to_bits()
            {
                return Ok(false);
            }
        }
    }
    let own: Vec<_> = data.fragments.iter().map(|f| f.own.total).collect();
    let ghost: Vec<_> = data.fragments.iter().map(|f| f.ghost.total).collect();
    Ok(differences(complex, &own, &ghost).map(f64::to_bits)
        == [
            data.uncorrected_interaction,
            data.corrected_interaction,
            data.correction,
            data.corrected_total,
        ]
        .map(f64::to_bits))
}

#[cfg(test)]
mod tests;
