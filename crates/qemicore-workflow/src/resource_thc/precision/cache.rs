//! Cache consistency is not an independent chemistry replay or authentication.
use super::{CONVENTION, Ctx, EncodingInfo, Info, Label, SOURCE, binding, native, term};
use qemicore_resource::encoding::{FINITE_PRECISION_OMISSION, alias};
use qemicore_tensor::{reduce, workspace::Reservation};

pub(crate) fn current(ctx: &Ctx, row: &EncodingInfo, n: usize) -> bool {
    if row.encoding != "tensor-hypercontraction" {
        return row.thc_coefficient_precision.is_none();
    }
    let Some(info) = &row.thc_coefficient_precision else {
        return false;
    };
    let Some(entries) = row
        .rank
        .checked_add(1)
        .and_then(|v| row.rank.checked_mul(v))
        .and_then(|v| (v / 2).checked_add(n))
    else {
        return false;
    };
    if ctx.check_cancelled().is_err()
        || info.method != native::METHOD
        || info.convention != CONVENTION
        || info.orbitals != n
        || n < 2
        || row.rank < n
        || info.branches.len() != entries
        || row.coefficient_bits != Some(info.coefficient_bits)
        || !(1..=64).contains(&info.coefficient_bits)
        || n.checked_mul(n) != Some(info.one_body_orbitals.len())
        || n.checked_mul(row.rank) != Some(info.leaf_orbitals.len())
        || !row.lambda.is_finite()
        || row.lambda <= 0.0
        || !row.model.contains(super::super::rotation::omission(row))
        || row.df_coefficient_precision.is_some()
        || row.coefficient_precision.is_some()
    {
        return false;
    }
    let Ok(bytes) = native::workspace_bytes(n, row.rank) else {
        return false;
    };
    if ctx.memory().check(bytes).is_err() {
        return false;
    }
    let Ok(_storage) = Reservation::new(ctx, bytes) else {
        return false;
    };
    let work = ctx.child("thc-coefficient-cache").with_memory_limit(bytes);
    if !binding(info, row).is_ok_and(|hash| hash == info.witness_hash)
        || !labels(&work, info, row.rank)
        || !info
            .one_body_orbitals
            .iter()
            .chain(&info.leaf_orbitals)
            .all(|v| v.is_finite())
    {
        return false;
    }
    replay(&work, row, info)
}

fn replay(work: &Ctx, row: &EncodingInfo, info: &Info) -> bool {
    let weights: Vec<_> = info.branches.iter().map(|b| b.ideal.abs()).collect();
    let Ok(table) = alias::build(work, &weights, info.coefficient_bits) else {
        return false;
    };
    if info.denominator != table.denominator().to_string()
        || info.probability_l1.to_bits() != table.l1_error().to_bits()
    {
        return false;
    }
    let mut errors = Vec::with_capacity(info.branches.len());
    for ((branch, sampler), count) in info.branches.iter().zip(table.rows()).zip(table.counts()) {
        if work.check_cancelled().is_err() {
            return false;
        }
        let encoded =
            (row.lambda * (*count as f64 / table.denominator() as f64)).copysign(branch.ideal);
        let error = (encoded - branch.ideal).abs();
        if branch.keep != sampler.keep.to_string()
            || branch.alternate != sampler.alternate
            || branch.outcomes != count.to_string()
            || branch.encoded.to_bits() != encoded.to_bits()
            || branch.error.to_bits() != error.to_bits()
            || !error.is_finite()
        {
            return false;
        }
        errors.push(error);
    }
    info.bound.is_finite()
        && info.bound.to_bits() == reduce::sum(&errors).to_bits()
        && row.budget.as_ref().is_some_and(|budget| {
            (if row.thc_operator_bound.is_some() {
                super::super::enclosure::current(row, info.orbitals)
            } else {
                budget
                    .terms
                    .iter()
                    .filter(|t| t.source.as_deref() == Some(SOURCE))
                    .count()
                    == 1
                    && budget.terms.contains(&term(info.bound))
            }) && budget
                .omitted
                .iter()
                .any(|s| s == super::super::rotation::omission(row))
                && !budget
                    .omitted
                    .iter()
                    .any(|s| s == FINITE_PRECISION_OMISSION)
        })
        && work.check_cancelled().is_ok()
}

fn labels(ctx: &Ctx, info: &Info, rank: usize) -> bool {
    for i in 0..info.orbitals {
        if info.branches[i].label != (Label::OneBody { orbital: i }) {
            return false;
        }
    }
    let mut i = info.orbitals;
    for mu in 0..rank {
        if ctx.check_cancelled().is_err() {
            return false;
        }
        for nu in mu..rank {
            if info.branches[i].label != (Label::Pair { mu, nu }) {
                return false;
            }
            i += 1;
        }
    }
    true
}
