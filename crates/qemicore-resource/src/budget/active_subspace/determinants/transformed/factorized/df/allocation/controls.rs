use super::{AngleBits, PreparationWindow, Result, Settings, invalid};

pub(super) fn widths(w: Option<PreparationWindow>) -> impl Iterator<Item = Option<AngleBits>> {
    let (r, c) = w.map_or(([0, 0], [0, 0]), |w| (w.root_bits, w.conditional_bits));
    (r[0]..=r[1]).flat_map(move |root| {
        (c[0]..=c[1]).map(move |conditional| (root != 0).then_some(AngleBits { root, conditional }))
    })
}
fn valid([a, b]: [u32; 2], min: u32) -> bool {
    min <= a && a <= b && b <= 64
}
pub(super) fn count(s: &Settings) -> Result<usize> {
    if !s.target.as_hartree().is_finite()
        || s.target.as_hartree() <= 0.
        || !s.prior_bound.as_hartree().is_finite()
        || s.prior_bound.as_hartree() < 0.
        || s.thresholds.is_empty()
        || !valid(s.coefficient_bits, 1)
        || !valid(s.rotation_bits, 3)
        || s.preparation
            .is_some_and(|w| !valid(w.root_bits, 3) || !valid(w.conditional_bits, 3))
    {
        return Err(invalid(
            "require finite positive target/nonnegative prior, thresholds and ordered coefficient 1..64/orbital/preparation 3..64 windows",
        ));
    }
    let mut previous = None;
    for threshold in &s.thresholds {
        let v = threshold.as_hartree();
        if !v.is_finite() || v < 0. || previous.is_some_and(|p| p >= v) {
            return Err(invalid(
                "thresholds must be finite, nonnegative and strictly increasing",
            ));
        }
        previous = Some(v);
    }
    let (root, conditional) = s
        .preparation
        .map_or(([0, 0], [0, 0]), |w| (w.root_bits, w.conditional_bits));
    [s.coefficient_bits, s.rotation_bits, root, conditional]
        .iter()
        .try_fold(s.thresholds.len(), |n, [a, b]| {
            n.checked_mul((b - a + 1) as usize)
        })
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("candidate count exceeds address space"))
}
pub(super) fn history_bytes(factors: usize, s: &Settings) -> Result<u64> {
    let per = std::mem::size_of::<super::Candidate>() as u64
        + 256
        + if s.preparation.is_some() {
            512 * (factors as u64 + 1)
        } else {
            0
        };
    (count(s)? as u64)
        .checked_mul(per)
        .and_then(|b| b.checked_add(s.thresholds.len() as u64 * 8))
        .and_then(|b| b.checked_add(4096))
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| invalid("history exceeds address space"))
}
