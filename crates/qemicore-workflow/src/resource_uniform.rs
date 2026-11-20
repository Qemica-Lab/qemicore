//! Ordinary SF/DF jobs with explicit, cost-consistent finite uniform preparation.
//!
//! Rebuild root aliases from the actual coefficient diagnostic weights, not
//! rounded encoded-weight/lambda quotients. This retains the adapter's circuit
//! exactly without another eigensolve or Hamiltonian contraction. The uniform
//! bound also applies after finite DF orbital replacement: each normalized
//! orbital defines a Hermitian reflection, even if different rounded orbitals
//! are not mutually orthogonal. The triangle path therefore remains additive.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
        result::EncodingInfo,
        uniform_preparation::{Branch, Info, Register, Spec},
    },
    units::Energy,
};
use qemicore_resource::encoding::{
    self, Cost, DoubleFactorization, Inputs, PrecisionSettings, SingleFactorization, alias,
    df_precision, df_rotation, sf_precision, uniform, uniform_cost, uniform_encoding,
    uniform_nested,
};
use qemicore_tensor::workspace::Reservation;

pub(crate) mod enclosure;

const SOURCE: &str = "SF/DF uniform preparation: native-nested-flagged-uniform/1; identity on failed flags, finite aliases, fixed normalization and scalar restoration; ordinary f64, not outward-rounded";
const CONVENTION: &str = "native-sf-df-uniform-adapters/1; nearest dyadic turns; successful SELECT preserves flags and ignores rotation ancillas; failure selects identity; positive inner reflection; lambda [fr I + (1-fr)(q0 B0 + sum_l ql (2 Bl^2-I))], Bj=(1-fj)Aj+fj I; root 2 lambda fr, linear envelope 2f, squared envelope max(8f(1-f),2f/(2-f)); finite alias probabilities and ideal scalar restoration fixed; uniform-only replacement, no postselection or total accuracy certificate; QPE allowance is separate";
const OMISSION: &str = "finite circuit errors still omitted: catalyst initialization, gate synthesis, physical faults and outward-rounded numerical certification; uniform preparation is accounted separately";
const DF_OMISSION: &str = "finite circuit errors still omitted: DF orbital rotations, catalyst initialization, gate synthesis, physical faults and outward-rounded numerical certification; uniform preparation is accounted separately";

pub(crate) fn validate(spec: Spec) -> Result<Spec> {
    if !(3..=64).contains(&spec.root_bits) || !(3..=64).contains(&spec.conditional_bits) {
        return Err(invalid("root_bits and conditional_bits must lie in 3..=64"));
    }
    Ok(spec)
}

/// Includes alias/analysis reservations and two serialized metadata buffers.
pub(crate) fn workspace_bytes(factors: usize) -> Result<u64> {
    factors
        .checked_add(1)
        .and_then(|n| u64::try_from(n).ok())
        .and_then(|n| n.checked_mul(8192))
        .and_then(|n| n.checked_add(4096))
        .ok_or_else(|| invalid("uniform-preparation workspace overflow"))
}

fn angles(spec: Spec) -> uniform_encoding::AngleBits {
    uniform_encoding::AngleBits {
        root: spec.root_bits,
        conditional: spec.conditional_bits,
    }
}

fn register(p: &uniform::Prepared) -> Register {
    Register {
        valid_states: p.valid_states(),
        index_bits: p.index_bits(),
        angle_bits: p.angle_bits(),
        failure_probability: p.failure_probability(),
        success_probability: p.success_probability(),
        normalization_residual: p.normalization_residual(),
        exact_target_reachable: p.exact_target_reachable(),
    }
}

fn index_bits(count: usize) -> Result<u32> {
    if count == 0 {
        return Err(invalid("uniform register cannot be empty"));
    }
    Ok(usize::BITS - (count - 1).leading_zeros())
}

fn cost(row: &EncodingInfo, n: usize, precision: f64, controls: Spec) -> Result<Cost> {
    let inputs = Inputs {
        spin_orbitals: n
            .checked_mul(2)
            .ok_or_else(|| invalid("orbital overflow"))?,
        lambda: row.lambda,
        precision,
        coefficient_bits: row
            .coefficient_bits
            .ok_or_else(|| invalid("missing coefficient width"))?,
    };
    match row.encoding.as_str() {
        "single-factorization" => uniform_cost::single(
            SingleFactorization { rank: row.rank },
            &inputs,
            angles(controls),
        ),
        "double-factorization" => uniform_cost::double(
            DoubleFactorization {
                rank: row.rank,
                eigenvectors: row
                    .eigenvectors
                    .ok_or_else(|| invalid("missing spectral count"))?,
                rotation_bits: row
                    .rotation_bits
                    .ok_or_else(|| invalid("missing orbital width"))?,
            },
            &inputs,
            angles(controls),
        ),
        _ => Err(invalid("only SF/DF preparations are supported")),
    }
}

struct Registers {
    weights: Vec<f64>,
    labels: Vec<usize>,
    preparations: Vec<uniform::Prepared>,
}

fn registers(
    ctx: &Ctx,
    row: &EncodingInfo,
    n: usize,
    rows: usize,
    conditional_bits: u32,
) -> Result<Registers> {
    let mut weights = Vec::with_capacity(rows);
    let mut labels = Vec::with_capacity(rows);
    let mut preparations = Vec::with_capacity(rows);
    if row.encoding == "single-factorization" {
        let info = row
            .coefficient_precision
            .as_ref()
            .ok_or_else(|| invalid("missing SF coefficients"))?;
        if info.branches.len() != rows {
            return Err(invalid("SF root count mismatch"));
        }
        let count = n
            .checked_add(1)
            .and_then(|m| n.checked_mul(m))
            .map(|m| m / 2)
            .ok_or_else(|| invalid("pair count overflow"))?;
        let pair_bits = index_bits(n)?
            .checked_mul(2)
            .ok_or_else(|| invalid("pair register overflow"))?;
        let p = uniform::prepare(ctx, count as u64, pair_bits, conditional_bits)?;
        for (label, b) in info.branches.iter().enumerate() {
            ctx.check_cancelled()?;
            weights.push(b.original_weight);
            labels.push(label);
            preparations.push(p);
        }
    } else if row.encoding == "double-factorization" {
        let info = row
            .df_coefficient_precision
            .as_ref()
            .ok_or_else(|| invalid("missing DF coefficients"))?;
        if info.root_labels.len() != rows || info.root_labels.first() != Some(&0) {
            return Err(invalid("DF compact root count mismatch"));
        }
        for &label in &info.root_labels {
            ctx.check_cancelled()?;
            let b = info
                .branches
                .get(label)
                .ok_or_else(|| invalid("DF root label out of range"))?;
            let &count = info
                .conditional_eigenvalues
                .get(label)
                .ok_or_else(|| invalid("DF conditional count missing"))?;
            if count == 0 || count > n || (label == 0 && count != n) {
                return Err(invalid("DF conditional register mismatch"));
            }
            weights.push(b.original_weight);
            labels.push(label);
            preparations.push(uniform::prepare(
                ctx,
                count as u64,
                index_bits(count)?,
                conditional_bits,
            )?);
        }
    } else {
        return Err(invalid("only SF/DF preparations are supported"));
    }
    Ok(Registers {
        weights,
        labels,
        preparations,
    })
}

fn analyze(ctx: &Ctx, row: &EncodingInfo, n: usize, controls: Spec) -> Result<Info> {
    ctx.check_cancelled()?;
    validate(controls)?;
    let rows = row
        .rank
        .checked_add(1)
        .ok_or_else(|| invalid("root count overflow"))?;
    let bytes = workspace_bytes(row.rank)?;
    ctx.memory().check(bytes)?;
    let _scratch = Reservation::new(ctx, bytes / 2)?;
    let Registers {
        weights,
        labels,
        preparations,
    } = registers(ctx, row, n, rows, controls.conditional_bits)?;
    let table = alias::build(
        ctx,
        &weights,
        row.coefficient_bits
            .ok_or_else(|| invalid("missing alias width"))?,
    )?;
    let root = uniform::prepare(ctx, rows as u64, index_bits(rows)?, controls.root_bits)?;
    let a = uniform_nested::analyze(
        ctx,
        Energy::hartree(row.lambda),
        &root,
        &table,
        &preparations,
    )?;
    let mut branches = Vec::with_capacity(rows);
    for (b, label) in a.branches.iter().zip(labels) {
        ctx.check_cancelled()?;
        branches.push(Branch {
            label,
            probability: b.probability,
            preparation: register(&b.preparation),
            operator_bound: b.operator_bound,
            weighted_bound: b.weighted_bound.as_hartree(),
        });
    }
    Ok(Info {
        method: uniform_encoding::METHOD.into(),
        cost_method: uniform_cost::METHOD.into(),
        root_bits: controls.root_bits,
        conditional_bits: controls.conditional_bits,
        root: register(&a.root),
        branches,
        root_bound: a.root_bound.as_hartree(),
        conditional_bound: a.conditional_bound.as_hartree(),
        bound: a.bound.as_hartree(),
        convention: CONVENTION.into(),
        enclosure: None,
    })
}

pub(crate) fn term(bound: f64) -> ErrorTerm {
    let mut t = ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound);
    t.source = Some(SOURCE.into());
    t
}

fn native_omission(row: &EncodingInfo) -> &'static str {
    if enclosure::present(row) {
        enclosure::OMISSION
    } else if row.encoding == "double-factorization" && row.df_rotation_precision.is_none() {
        DF_OMISSION
    } else {
        OMISSION
    }
}

pub(crate) fn omission(row: &EncodingInfo, legacy: &'static str) -> &'static str {
    if row.uniform_preparation.is_some() {
        native_omission(row)
    } else {
        legacy
    }
}

fn legacy_omission(s: &str) -> bool {
    [
        encoding::FINITE_PRECISION_OMISSION,
        sf_precision::OMISSION,
        df_precision::OMISSION,
        df_rotation::OMISSION,
    ]
    .contains(&s)
}

/// Rebuild physical/serial factory costs before parallel scenarios are attached.
pub(crate) fn apply(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    n: usize,
    precision: f64,
    controls: Spec,
) -> Result<()> {
    let scoped = ctx.child("uniform-preparation");
    for row in rows {
        let c = cost(row, n, precision, controls)?;
        let info = analyze(&scoped, row, n, controls)?;
        let omitted = native_omission(row);
        let mut fresh = cost_row(row, &c);
        fresh.budget = row.budget.take();
        let budget = fresh
            .budget
            .as_mut()
            .ok_or_else(|| invalid("missing encoding budget"))?;
        budget.terms.push(term(info.bound));
        budget.omitted.retain(|s| !legacy_omission(s));
        budget.omitted.push(omitted.into());
        fresh.model = fresh
            .model
            .replace(encoding::FINITE_PRECISION_OMISSION, omitted);
        fresh.coefficient_precision = row.coefficient_precision.take();
        fresh.df_coefficient_precision = row.df_coefficient_precision.take();
        fresh.df_rotation_precision = row.df_rotation_precision.take();
        fresh.energy_offset = row.energy_offset.take();
        fresh.uniform_preparation = Some(info);
        fresh.factory = Some(factory(ctx, &fresh)?);
        *row = fresh;
    }
    ctx.check_cancelled()
}

fn cost_row(row: &EncodingInfo, c: &Cost) -> EncodingInfo {
    crate::execute::encoding_cost_info(
        c,
        encoding::EncodingLambda {
            one_body: row.lambda_one_body,
            two_body: row.lambda_two_body,
        },
        row.rank,
        row.eigenvectors,
        Budget::default(),
        PrecisionSettings {
            coefficient_bits: row
                .coefficient_bits
                .unwrap_or(encoding::DEFAULT_COEFFICIENT_BITS),
            rotation_bits: row.rotation_bits.unwrap_or(encoding::DEFAULT_ROTATION_BITS),
        },
    )
}

fn factory(ctx: &Ctx, row: &EncodingInfo) -> Result<qemicore_common::schema::result::FactoryInfo> {
    qemicore_resource::factory::estimate(
        ctx,
        qemicore_resource::SurfaceCode::default(),
        qemicore_resource::Device::default(),
        row.logical_qubits,
        row.toffolis,
        qemicore_resource::factory::Settings::default(),
    )
}

/// Arithmetic/identity freshness only. Full cache audit recomputes chemistry.
#[cfg(test)]
pub(crate) fn current(
    ctx: &Ctx,
    row: &EncodingInfo,
    n: usize,
    precision: f64,
    spec: &JobSpec,
    df_allocation: Option<&qemicore_common::schema::df_allocation::DfAllocationInfo>,
) -> bool {
    current_enclosed(ctx, row, n, precision, spec, df_allocation, None)
}

pub(crate) fn current_enclosed(
    ctx: &Ctx,
    row: &EncodingInfo,
    n: usize,
    precision: f64,
    spec: &JobSpec,
    df_allocation: Option<&qemicore_common::schema::df_allocation::DfAllocationInfo>,
    df_enclosed: Option<&qemicore_common::schema::df_allocation::enclosed::Info>,
) -> bool {
    if !enclosure::expected_df(row, spec, df_enclosed) {
        return false;
    }
    let selected = crate::resource_allocation::selected_preparation(row, spec)
        .or_else(|| crate::resource_df_allocation::selected_preparation(row, df_allocation))
        .or_else(|| {
            crate::resource_df_allocation::enclosed::selected_preparation(row, df_enclosed)
        });
    let requested = selected.map(|s| s.0).or_else(|| {
        spec.task
            .encoding
            .as_ref()
            .and_then(|s| s.uniform_preparation)
    });
    let Some(controls) = requested.filter(|_| row.encoding != "tensor-hypercontraction") else {
        return row.uniform_preparation.is_none();
    };
    let Some(info) = &row.uniform_preparation else {
        return false;
    };
    if validate(controls).is_err()
        || info.method != uniform_encoding::METHOD
        || info.cost_method != uniform_cost::METHOD
        || info.convention != CONVENTION
        || info.root_bits != controls.root_bits
        || info.conditional_bits != controls.conditional_bits
        || row.rank.checked_add(1) != Some(info.branches.len())
        || (selected.is_none()
            && precision.to_bits()
                != spec
                    .task
                    .precision
                    .unwrap_or(crate::settings::DEFAULT_PRECISION)
                    .to_bits())
        || row.coefficient_bits
            != Some(selected.map_or_else(
                || {
                    spec.task
                        .encoding
                        .as_ref()
                        .and_then(|e| e.coefficient_bits)
                        .unwrap_or(encoding::DEFAULT_COEFFICIENT_BITS)
                },
                |s| s.2,
            ))
    {
        return false;
    }
    if !same_analysis(ctx, row, n, controls, info) {
        return false;
    }
    let precision = selected.map_or(precision, |s| s.1);
    let Ok(c) = cost(row, n, precision, controls) else {
        return false;
    };
    let expected_row = cost_row(row, &c);
    row.toffolis == c.toffolis
        && row.toffolis_per_step == c.toffolis_per_step
        && row.steps == c.steps
        && row.logical_qubits == c.logical_qubits
        && row.preparation_rotation_bits == Some(c.rotation_bits)
        && row.code_distance == expected_row.code_distance
        && row.physical_qubits == expected_row.physical_qubits
        && row.seconds.to_bits() == expected_row.seconds.to_bits()
        && row.model.contains(&c.model)
        && row.model.contains(native_omission(row))
        // The job's factory model, which replaced the fresh row's 15-to-1
        // scenario after the rows were built.
        && crate::resource_scheme::expected_factory(ctx, spec, row.logical_qubits, row.toffolis)
            .ok()
            .as_ref()
            == row.factory.as_ref()
        && row.budget.as_ref().is_some_and(|b| {
            if let Some(evidence) = &info.enclosure {
                return enclosure::budget_current(row, evidence);
            }
            b.terms
                .iter()
                .filter(|t| t.source.as_deref() == Some(SOURCE))
                .count()
                == 1
                && b.terms.contains(&term(info.bound))
                && b.omitted
                    .iter()
                    .filter(|s| s.as_str() == native_omission(row))
                    .count()
                    == 1
                && !b.omitted.iter().any(|s| legacy_omission(s))
        })
        && ctx.check_cancelled().is_ok()
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding.uniform_preparation".into(),
        message: message.into(),
    }
}

fn same_analysis(ctx: &Ctx, row: &EncodingInfo, n: usize, controls: Spec, info: &Info) -> bool {
    let Ok(bytes) = (if enclosure::present(row) {
        enclosure::workspace_bytes(row.rank)
    } else {
        workspace_bytes(row.rank)
    }) else {
        return false;
    };
    if ctx.memory().check(bytes).is_err() {
        return false;
    }
    let Ok(mut expected) = analyze(ctx, row, n, controls) else {
        return false;
    };
    if enclosure::present(row) {
        let Ok(evidence) = enclosure::analyze(ctx, row, n, controls) else {
            return false;
        };
        expected.enclosure = Some(evidence);
    }
    let Ok(_scratch) = Reservation::new(ctx, bytes) else {
        return false;
    };
    serde_json::to_vec(info)
        .ok()
        .zip(serde_json::to_vec(&expected).ok())
        .is_some_and(|(a, b)| a == b)
}

#[cfg(test)]
mod tests;
