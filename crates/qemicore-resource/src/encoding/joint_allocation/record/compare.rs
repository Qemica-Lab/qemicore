use super::{Selection, Settings, conversion, df, sf, stage, thc_record, wire};
use qemicore_common::{Result, ctx::Ctx};

fn bits<const N: usize>(a: [f64; N], b: [f64; N]) -> bool {
    a.map(f64::to_bits) == b.map(f64::to_bits)
}

pub(super) fn header(ctx: &Ctx, s: &Settings, r: &wire::Info) -> Result<bool> {
    let (target, fixed) = super::super::allowances(s)?;
    if !bits(
        [target.as_hartree(), fixed.as_hartree()],
        [r.target, r.fixed_bound],
    ) {
        return Ok(false);
    }
    match (s.single, &r.single) {
        (None, None) => (),
        (Some(a), Some(b))
            if b.method == sf::METHOD
                && b.rank_window == [a.allocation.min_rank, a.allocation.max_rank]
                && b.windows == conversion::single_windows(a)
                && u64::try_from(b.candidates.len()).ok() == Some(sf::history_bytes(a)? / 512) => {}
        _ => return Ok(false),
    }
    match (&s.double, &r.double) {
        (None, None) => (),
        (Some(a), Some(b))
            if b.method == df::METHOD
                && b.windows == conversion::double_windows(a)
                && b.rotation_bits
                    == [
                        a.allocation.min_rotation_bits,
                        a.allocation.max_rotation_bits,
                    ]
                && b.thresholds.len() == a.allocation.thresholds.len()
                && u64::try_from(b.candidates.len()).ok() == Some(df::history_bytes(a)? / 512) =>
        {
            for (a, b) in a.allocation.thresholds.iter().zip(&b.thresholds) {
                ctx.check_cancelled()?;
                if a.as_hartree().to_bits() != b.to_bits() {
                    return Ok(false);
                }
            }
        }
        _ => return Ok(false),
    }
    match (s.thc, &r.thc) {
        (None, None) => (),
        (Some(a), Some(b)) if thc_record::family_header_matches(a, b) => (),
        _ => return Ok(false),
    }
    ctx.check_cancelled()?;
    Ok(true)
}

pub(super) fn matches(ctx: &Ctx, s: &Selection<'_>, r: &wire::Info) -> Result<bool> {
    if r.selected != s.selected.map(conversion::representation) {
        return Ok(false);
    }
    if let (Some(a), Some(b)) = (&s.single, &r.single) {
        if a.selected != b.selected || a.candidates.len() != b.candidates.len() {
            return Ok(false);
        }
        for (a, b) in a.candidates.iter().zip(&b.candidates) {
            stage(ctx, "joint-allocation-replay-single")?;
            if !single_equal(conversion::single_candidate(a), *b) {
                return Ok(false);
            }
        }
    }
    if let (Some(a), Some(b)) = (&s.double, &r.double) {
        if a.selected != b.selected || a.candidates.len() != b.candidates.len() {
            return Ok(false);
        }
        for (a, b) in a.candidates.iter().zip(&b.candidates) {
            stage(ctx, "joint-allocation-replay-double")?;
            if !double_equal(conversion::double_candidate(a), *b) {
                return Ok(false);
            }
        }
    }
    if let (Some(a), Some(b)) = (&s.thc, &r.thc) {
        stage(ctx, "joint-allocation-replay-thc")?;
        if !thc_record::matches_family(ctx, a, b)? {
            return Ok(false);
        }
    }
    stage(ctx, "joint-allocation-replay-publish")?;
    Ok(true)
}

fn single_equal(a: wire::SingleCandidate, b: wire::SingleCandidate) -> bool {
    a.rank == b.rank
        && a.bits == b.bits
        && a.outcome == b.outcome
        && a.qpe_precision.map(f64::to_bits) == b.qpe_precision.map(f64::to_bits)
        && bits(
            [
                a.lambda,
                a.discarded_bound,
                a.one_body_bound,
                a.coefficient_bound,
                a.preparation_bound,
                a.non_qpe_bound,
            ],
            [
                b.lambda,
                b.discarded_bound,
                b.one_body_bound,
                b.coefficient_bound,
                b.preparation_bound,
                b.non_qpe_bound,
            ],
        )
}

fn double_equal(a: wire::DoubleCandidate, b: wire::DoubleCandidate) -> bool {
    a.threshold_index == b.threshold_index
        && a.rank == b.rank
        && a.eigenvectors == b.eigenvectors
        && a.bits == b.bits
        && a.outcome == b.outcome
        && bits(
            [a.threshold, a.replacement_bound, a.one_body_bound],
            [b.threshold, b.replacement_bound, b.one_body_bound],
        )
        && [
            a.lambda,
            a.coefficient_bound,
            a.rotation_bound,
            a.preparation_bound,
            a.non_qpe_bound,
            a.qpe_precision,
        ]
        .map(|v| v.map(f64::to_bits))
            == [
                b.lambda,
                b.coefficient_bound,
                b.rotation_bound,
                b.preparation_bound,
                b.non_qpe_bound,
                b.qpe_precision,
            ]
            .map(|v| v.map(f64::to_bits))
}
