//! Canonical torus images and an explicitly checked tolerance equivalence relation.
use super::Work;
use crate::{hall, lattice::invalid};
use qemicore_common::Result;

pub(super) struct Partition {
    pub count: usize,
    pub residual: f64,
}

pub(super) fn images(group: &hall::Entry<'_>, f: [f64; 3]) -> Vec<[f64; 3]> {
    let f = f.map(wrap);
    let mut images: Vec<_> = group
        .operations()
        .iter()
        .map(|op| {
            std::array::from_fn(|i| {
                wrap(
                    (f64::from(op.rotation[i][0]) * f[0] + f64::from(op.rotation[i][1]) * f[1])
                        + f64::from(op.rotation[i][2]) * f[2]
                        + f64::from(op.translation_twelfths[i]) / 12.,
                )
            })
        })
        .collect();
    images.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then(a[1].total_cmp(&b[1]))
            .then(a[2].total_cmp(&b[2]))
    });
    images
}

fn wrap(v: f64) -> f64 {
    let r = v.rem_euclid(1.);
    if r >= 1. || r == 0. { 0. } else { r }
}

pub(super) fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3)
        .map(|i| {
            let d = a[i] - b[i];
            (d - d.round()).abs()
        })
        .fold(0., f64::max)
}

pub(super) fn partition(work: &mut Work<'_>, images: &[[f64; 3]]) -> Result<Partition> {
    let n = images.len();
    let mut same = vec![false; n * n];
    let mut residual = 0.0_f64;
    for i in 0..n {
        same[i * n + i] = true;
        for j in 0..i {
            work.pair()?;
            let d = distance(images[i], images[j]);
            let equal = d <= work.settings.fractional_tolerance;
            if !equal && d <= 2. * work.settings.fractional_tolerance {
                return Err(invalid(
                    "wyckoff.site.orbit",
                    "image separation is unresolved at tolerance",
                ));
            }
            if equal {
                residual = residual.max(d);
            }
            same[i * n + j] = equal;
            same[j * n + i] = equal;
        }
    }
    let mut labels = vec![0; n];
    let mut counts = vec![0; n];
    let mut count = 0;
    for i in 0..n {
        work.ctx.check_cancelled()?;
        let previous = (0..i).find(|&j| same[i * n + j]);
        labels[i] = previous.map_or_else(
            || {
                count += 1;
                count - 1
            },
            |j| labels[j],
        );
        counts[labels[i]] += 1;
        for j in 0..i {
            if same[i * n + j] != (labels[i] == labels[j]) {
                return Err(invalid(
                    "wyckoff.site.orbit",
                    "image tolerance is not an equivalence relation",
                ));
            }
        }
    }
    if count == 0
        || !n.is_multiple_of(count)
        || counts[..count].iter().any(|&size| size != n / count)
    {
        return Err(invalid(
            "wyckoff.site.orbit",
            "unequal orbit stabilizer classes",
        ));
    }
    Ok(Partition { count, residual })
}
