use super::{df, sf, stage, wire};
use crate::encoding::{allocation, df_allocation, joint_allocation::Representation};
use qemicore_common::{Result, ctx::Ctx, schema::allocation::SfAllocationCounts, units::Energy};

pub(super) fn representation(r: Representation) -> wire::Representation {
    match r {
        Representation::Single => wire::Representation::Single,
        Representation::Double => wire::Representation::Double,
        Representation::Thc => wire::Representation::Thc,
    }
}

fn counts(c: allocation::Counts) -> SfAllocationCounts {
    SfAllocationCounts {
        toffolis_per_step: c.toffolis_per_step,
        steps: c.steps,
        toffolis: c.toffolis,
        logical_qubits: c.logical_qubits,
        preparation_rotation_bits: c.preparation_rotation_bits,
    }
}

fn outcome(o: allocation::Outcome) -> wire::Outcome {
    match o {
        allocation::Outcome::Feasible(c) => wire::Outcome::Feasible { counts: counts(c) },
        allocation::Outcome::AllowanceExhausted => wire::Outcome::AllowanceExhausted,
        allocation::Outcome::CostUnavailable => wire::Outcome::CostUnavailable,
    }
}

pub(super) fn single_windows(s: sf::Settings) -> wire::Windows {
    wire::Windows {
        coefficient: [s.allocation.min_bits, s.allocation.max_bits],
        root: [s.min_root_bits, s.max_root_bits],
        conditional: [s.min_conditional_bits, s.max_conditional_bits],
    }
}

pub(super) fn double_windows(s: &df::Settings) -> wire::Windows {
    wire::Windows {
        coefficient: [s.allocation.min_bits, s.allocation.max_bits],
        root: [s.min_root_bits, s.max_root_bits],
        conditional: [s.min_conditional_bits, s.max_conditional_bits],
    }
}

pub(super) fn single_candidate(c: &sf::Candidate) -> wire::SingleCandidate {
    let a = c.allocation;
    wire::SingleCandidate {
        rank: a.rank,
        bits: [a.coefficient_bits, c.angles.root, c.angles.conditional],
        lambda: a.lambda.as_hartree(),
        discarded_bound: a.discarded_bound.as_hartree(),
        one_body_bound: a.one_body_bound.as_hartree(),
        coefficient_bound: a.coefficient_bound.as_hartree(),
        preparation_bound: c.uniform_bound.as_hartree(),
        non_qpe_bound: a.non_qpe_bound.as_hartree(),
        qpe_precision: a.qpe_precision.map(Energy::as_hartree),
        outcome: outcome(a.outcome),
    }
}

pub(super) fn double_candidate(c: &df::Candidate) -> wire::DoubleCandidate {
    let a = c.allocation.allocation;
    wire::DoubleCandidate {
        threshold_index: a.threshold_index,
        threshold: a.threshold.as_hartree(),
        rank: a.rank,
        eigenvectors: a.eigenvectors,
        bits: [
            a.coefficient_bits,
            c.allocation.rotation_bits,
            c.angles.root,
            c.angles.conditional,
        ],
        lambda: a.lambda.map(Energy::as_hartree),
        replacement_bound: a.second_factorization_bound.as_hartree(),
        one_body_bound: a.one_body_bound.as_hartree(),
        coefficient_bound: a.coefficient_bound.map(Energy::as_hartree),
        rotation_bound: c.allocation.rotation_bound.map(Energy::as_hartree),
        preparation_bound: c.uniform_bound.map(Energy::as_hartree),
        non_qpe_bound: a.non_qpe_bound.map(Energy::as_hartree),
        qpe_precision: a.qpe_precision.map(Energy::as_hartree),
        outcome: match a.outcome {
            df_allocation::Outcome::Feasible(c) => wire::Outcome::Feasible { counts: counts(c) },
            df_allocation::Outcome::AllowanceExhausted => wire::Outcome::AllowanceExhausted,
            df_allocation::Outcome::CostUnavailable => wire::Outcome::CostUnavailable,
            df_allocation::Outcome::NoRetainedFactors => wire::Outcome::NoRetainedFactors,
        },
    }
}

pub(super) fn single(ctx: &Ctx, s: &sf::Selection<'_>) -> Result<wire::SingleInfo> {
    let mut candidates = Vec::with_capacity(s.candidates.len());
    for c in &s.candidates {
        stage(ctx, "joint-allocation-record-single")?;
        candidates.push(single_candidate(c));
    }
    Ok(wire::SingleInfo {
        method: sf::METHOD.into(),
        rank_window: [
            s.settings.allocation.min_rank,
            s.settings.allocation.max_rank,
        ],
        windows: single_windows(s.settings),
        candidates,
        selected: s.selected,
    })
}

pub(super) fn double(ctx: &Ctx, s: &df::Selection<'_>) -> Result<wire::DoubleInfo> {
    let mut thresholds = Vec::with_capacity(s.settings.allocation.thresholds.len());
    for t in &s.settings.allocation.thresholds {
        ctx.check_cancelled()?;
        thresholds.push(t.as_hartree());
    }
    let mut candidates = Vec::with_capacity(s.candidates.len());
    for c in &s.candidates {
        stage(ctx, "joint-allocation-record-double")?;
        candidates.push(double_candidate(c));
    }
    Ok(wire::DoubleInfo {
        method: df::METHOD.into(),
        thresholds,
        windows: double_windows(&s.settings),
        rotation_bits: [
            s.settings.allocation.min_rotation_bits,
            s.settings.allocation.max_rotation_bits,
        ],
        candidates,
        selected: s.selected,
    })
}
