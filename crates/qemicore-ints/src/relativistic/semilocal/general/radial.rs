//! Composite Gauss–Legendre radial panels for one ECP centre.
//!
//! The panel layout is a function of the exponents and of the AO-to-centre
//! distances alone, never of thread count or memory. Three families of
//! breakpoints are merged:
//!
//! - geometric panels `h₀·2^k` from the origin, `h₀ = ¼/√(tightest on-centre
//!   or channel exponent)`, resolving every `r^n e^{−ζr²}` scale near `r = 0`;
//! - for every off-centre primitive whose peak `e^{−α(r−d)²}` is narrower than
//!   the panel cap, uniform panels of width `σ = 1/√(2α)` across its window
//!   `d ± √(negligible/α)`;
//! - a width cap `1/√(2ζ_min)` from the most diffuse channel term, so the
//!   channel Gaussian changes by a bounded number of e-folds on a panel.
//!
//! Each panel is integrated twice, with `COARSE` and `FINE` points; the
//! elementwise change is the reported quadrature estimate. A refinement round
//! splits every panel in two.

/// One radial interval, in Bohr.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Panel {
    pub(super) lo: f64,
    pub(super) hi: f64,
}

/// An off-centre primitive peak: distance from the ECP centre and exponent.
#[derive(Debug, Clone, Copy)]
pub(super) struct Feature {
    pub(super) distance: f64,
    pub(super) exponent: f64,
}

/// Build the panels on `[0, reach]`.
///
/// `tight` is the largest on-centre basis or channel exponent, `diffuse` the
/// smallest channel exponent, `negligible` is `−ln ε` for feature windows and
/// `split` the number of equal sub-panels per panel (refinement rounds).
pub(super) fn panels(
    features: &[Feature],
    tight: f64,
    diffuse: f64,
    reach: f64,
    negligible: f64,
    split: usize,
) -> Vec<Panel> {
    let cap = 1.0 / (2.0 * diffuse).sqrt();
    let mut points = vec![0.0, reach];
    let mut b = 0.25 / tight.sqrt();
    while b < reach {
        points.push(b);
        b *= 2.0;
    }
    for f in features {
        let sigma = 1.0 / (2.0 * f.exponent).sqrt();
        if sigma >= 0.5 * cap {
            continue;
        }
        let half = (negligible / f.exponent).sqrt();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = (half / sigma).ceil() as i64;
        for k in -steps..=steps {
            #[allow(clippy::cast_precision_loss)]
            let r = f.distance + k as f64 * sigma;
            if r > 0.0 && r < reach {
                points.push(r);
            }
        }
    }
    points.sort_by(f64::total_cmp);
    let mut merged: Vec<f64> = Vec::with_capacity(points.len());
    for p in points {
        match merged.last() {
            Some(&last) if p - last <= 1e-10 * (1.0 + p) => {}
            _ => merged.push(p),
        }
    }
    if let Some(last) = merged.last_mut() {
        *last = reach;
    }
    let mut out = Vec::with_capacity(merged.len() * split);
    for pair in merged.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let pieces = ((hi - lo) / cap).ceil().max(1.0) as usize * split;
        #[allow(clippy::cast_precision_loss)]
        let width = (hi - lo) / pieces as f64;
        for i in 0..pieces {
            #[allow(clippy::cast_precision_loss)]
            let a = lo + i as f64 * width;
            #[allow(clippy::cast_precision_loss)]
            let b = if i + 1 == pieces {
                hi
            } else {
                lo + (i + 1) as f64 * width
            };
            out.push(Panel { lo: a, hi: b });
        }
    }
    out
}

/// Consecutive panel groups of at most `nodes` fine points (at least one
/// panel each). Grouping depends only on the panel count.
pub(super) fn chunks(count: usize, per_panel: usize, nodes: usize) -> Vec<(usize, usize)> {
    let per_chunk = (nodes / per_panel).max(1);
    (0..count)
        .step_by(per_chunk)
        .map(|start| (start, (start + per_chunk).min(count)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panels_cover_the_reach_contiguously_and_resolve_peaks() {
        let features = [
            Feature {
                distance: 3.0,
                exponent: 13.0,
            },
            Feature {
                distance: 3.0,
                exponent: 0.12,
            },
        ];
        let p = panels(&features, 6420.0, 1.19, 7.0, 46.0, 1);
        assert_eq!(p[0].lo.to_bits(), 0.0_f64.to_bits());
        assert_eq!(p.last().unwrap().hi.to_bits(), 7.0_f64.to_bits());
        for w in p.windows(2) {
            assert_eq!(w[0].hi.to_bits(), w[1].lo.to_bits());
            assert!(w[0].hi > w[0].lo);
        }
        let sigma = 1.0 / 26.0_f64.sqrt();
        for panel in &p {
            if (panel.lo - 3.0).abs() < 1.0 {
                assert!(panel.hi - panel.lo <= sigma * (1.0 + 1e-9));
            }
            assert!(panel.hi - panel.lo <= 1.0 / 2.38_f64.sqrt() + 1e-12);
        }
        assert!(p[0].hi <= 0.25 / 6420.0_f64.sqrt() + 1e-15);
        let twice = panels(&features, 6420.0, 1.19, 7.0, 46.0, 2);
        assert_eq!(twice.len(), 2 * p.len());
    }

    #[test]
    fn chunks_partition_panels_in_order() {
        let c = chunks(10, 24, 100);
        assert_eq!(c, vec![(0, 4), (4, 8), (8, 10)]);
        assert_eq!(chunks(3, 24, 10), vec![(0, 1), (1, 2), (2, 3)]);
    }
}
