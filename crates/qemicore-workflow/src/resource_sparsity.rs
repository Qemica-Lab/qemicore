//! Optional profiles of the actual normal-ordered resource Hamiltonian.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::{JobSpec, SparsitySpec},
        result::CalcResult,
        sparsity::{SparsityChannel, SparsityCut, SparsityInfo},
    },
};
use qemicore_resource::{hamiltonian::Lambda, sparsity};
use qemicore_tensor::dense::Matrix;

const MODEL: &str = "Ordered real spatial-orbital coefficients of normal-ordered h and chemists' (pq|rs), including symmetry duplicates; not unique integrals, Pauli strings, T-prime or sparse-oracle entries. Exact signed zeros are excluded from nonzero counts. Nonzero magnitudes equal to a threshold are retained. One-norms in each channel are unweighted spatial sums; the discarded fermionic monomial expression is twice each discarded sum. It includes redundant and zero-operator terms, has no outward-rounded enclosure, and is not a physical/SCF energy certificate. No coefficient is pruned, and SCF energies, quantum cost formulas and error budgets are unchanged. Nuclear and folded-core scalar constants are not profiled; active h already includes the frozen-core mean field. Factor profiles describe the reconstructed resource factors, not the unapproximated integrals. Counts and threshold crossings are not differentiable. No external runtime is used.";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.sparsity".into(),
        message: message.into(),
    }
}

pub(crate) fn canonical(spec: &JobSpec) -> Result<Option<SparsitySpec>> {
    let Some(request) = spec.task.sparsity.as_ref() else {
        return Ok(None);
    };
    if spec.task.prop != "resource"
        || spec.mol.mult != 1
        || spec.task.target.is_some()
        || spec.task.budget.is_some()
    {
        return Err(invalid(
            "requires a pinned closed-shell resource job; target/budget contracts have no calibrated sparsity traversal cost",
        ));
    }
    Ok(Some(materialize(request)?))
}

fn materialize(request: &SparsitySpec) -> Result<SparsitySpec> {
    let thresholds = sparsity::canonical_thresholds(
        request
            .thresholds_ha
            .as_deref()
            .unwrap_or(&sparsity::DEFAULT_THRESHOLDS),
    )
    .map_err(|e| invalid(&e.to_string()))?;
    let max_entries = request.max_entries.unwrap_or(sparsity::DEFAULT_MAX_ENTRIES);
    if max_entries == 0 {
        return Err(invalid("max_entries must be positive"));
    }
    Ok(SparsitySpec {
        thresholds_ha: Some(thresholds),
        max_entries: Some(max_entries),
    })
}

pub(crate) fn workspace_bytes(resolved: &crate::settings::Resolved, n: usize) -> Result<u64> {
    let Some(request) = resolved.spec.task.sparsity.as_ref() else {
        return Ok(0);
    };
    let request = materialize(request)?;
    let n = resolved
        .active_space
        .as_ref()
        .filter(|a| a.orbitals > 0)
        .map_or(n, |a| a.orbitals);
    Ok(sparsity::work_plan::<f64>(
        n,
        request.thresholds_ha.as_ref().unwrap().len(),
        request.max_entries.unwrap(),
    )?
    .bytes)
}

pub(crate) fn dense(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[f64],
    request: Option<&SparsitySpec>,
) -> Result<(Lambda, Option<SparsityInfo>)> {
    let Some(request) = request else {
        return Ok((qemicore_resource::hamiltonian::lambda(h, g)?, None));
    };
    let request = materialize(request)?;
    let analysis = sparsity::analyze_dense(
        ctx,
        h,
        g,
        request.thresholds_ha.as_ref().unwrap(),
        request.max_entries.unwrap(),
    )?;
    convert(h.rows(), "dense-mo", request, &analysis)
}

pub(crate) fn factors(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[Matrix<f64>],
    request: Option<&SparsitySpec>,
) -> Result<(Lambda, Option<SparsityInfo>)> {
    let Some(request) = request else {
        return Ok((
            qemicore_resource::hamiltonian::lambda_from_vectors(h, g)?,
            None,
        ));
    };
    let request = materialize(request)?;
    let analysis = sparsity::analyze_factors(
        ctx,
        h,
        g,
        request.thresholds_ha.as_ref().unwrap(),
        request.max_entries.unwrap(),
    )?;
    convert(h.rows(), "factor-reconstructed-mo", request, &analysis)
}

fn channel(c: &sparsity::Channel<f64>) -> SparsityChannel {
    SparsityChannel {
        entries: c.entries,
        nonzero: c.nonzero,
        l1_ha: c.l1,
        maximum_ha: c.maximum_ha,
        cuts: c
            .cuts
            .iter()
            .map(|p| SparsityCut {
                threshold_ha: p.threshold_ha,
                kept: p.kept,
                discarded: p.discarded,
                kept_l1_ha: p.kept_l1,
                discarded_l1_ha: p.discarded_l1,
            })
            .collect(),
    }
}

fn convert(
    n: usize,
    source: &str,
    settings: SparsitySpec,
    a: &sparsity::Analysis<'_, f64>,
) -> Result<(Lambda, Option<SparsityInfo>)> {
    let lambda = Lambda {
        orbitals: n,
        one_body: 2. * a.one_body.l1,
        two_body: 2. * a.two_body.l1,
    };
    let discarded_monomial_l1_ha: Vec<_> = a
        .one_body
        .cuts
        .iter()
        .zip(&a.two_body.cuts)
        .map(|(h, g)| 2. * h.discarded_l1 + 2. * g.discarded_l1)
        .collect();
    if !lambda.total().is_finite() || discarded_monomial_l1_ha.iter().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "sparsity".into(),
            message: "spin-weighted coefficient norm overflow".into(),
        });
    }
    Ok((
        lambda,
        Some(SparsityInfo {
            method: sparsity::METHOD.into(),
            settings,
            orbitals: n,
            source: source.into(),
            one_body: channel(&a.one_body),
            two_body: channel(&a.two_body),
            discarded_monomial_l1_ha,
            model: MODEL.into(),
        }),
    ))
}

pub(crate) fn is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    let Ok(request) = canonical(spec) else {
        return false;
    };
    let Some(request) = request else {
        return result
            .resource
            .as_ref()
            .is_none_or(|r| r.sparsity.is_none());
    };
    let Some(resource) = result.resource.as_ref() else {
        return false;
    };
    let Some(info) = resource.sparsity.as_ref() else {
        return false;
    };
    let thresholds = request.thresholds_ha.as_ref().unwrap();
    let Ok(plan) = sparsity::work_plan::<f64>(
        resource.orbitals,
        thresholds.len(),
        request.max_entries.unwrap(),
    ) else {
        return false;
    };
    info.method == sparsity::METHOD
        && info.model == MODEL
        && matches!(info.source.as_str(), "dense-mo" | "factor-reconstructed-mo")
        && info.settings == request
        && info.orbitals == resource.orbitals
        && valid_channel(&info.one_body, plan.one_entries, thresholds)
        && valid_channel(&info.two_body, plan.two_entries, thresholds)
        && (2. * info.one_body.l1_ha).to_bits() == resource.lambda_one_body.to_bits()
        && (2. * info.two_body.l1_ha).to_bits() == resource.lambda_two_body.to_bits()
        && info.discarded_monomial_l1_ha.len() == thresholds.len()
        && info
            .discarded_monomial_l1_ha
            .iter()
            .zip(info.one_body.cuts.iter().zip(&info.two_body.cuts))
            .all(|(v, (h, g))| {
                v.is_finite()
                    && *v >= 0.
                    && v.to_bits() == (2. * h.discarded_l1_ha + 2. * g.discarded_l1_ha).to_bits()
            })
}

fn valid_channel(c: &SparsityChannel, entries: u64, thresholds: &[f64]) -> bool {
    c.entries == entries
        && c.nonzero <= entries
        && c.l1_ha.is_finite()
        && c.l1_ha >= 0.
        && c.maximum_ha.is_finite()
        && c.maximum_ha >= 0.
        && c.cuts.len() == thresholds.len()
        && c.cuts.iter().zip(thresholds).all(|(p, t)| {
            p.threshold_ha.to_bits() == t.to_bits()
                && p.kept.checked_add(p.discarded) == Some(c.nonzero)
                && p.kept_l1_ha.is_finite()
                && p.kept_l1_ha >= 0.
                && p.discarded_l1_ha.is_finite()
                && p.discarded_l1_ha >= 0.
        })
        && c.cuts
            .windows(2)
            .all(|p| p[0].kept >= p[1].kept && p[0].discarded <= p[1].discarded)
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"path":"task.sparsity","default":null,"method":sparsity::METHOD,
        "thresholds_ha":sparsity::DEFAULT_THRESHOLDS,"max_thresholds":sparsity::MAX_THRESHOLDS,
        "max_entries":sparsity::DEFAULT_MAX_ENTRIES,"diagnostic":"resource.sparsity","changes_hamiltonian":false,"model":MODEL})
}
