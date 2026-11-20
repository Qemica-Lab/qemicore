//! Seeded native Hermite moments; ordinary value kernels remain unchanged.
use super::{
    ETable, Real, Shell, components, e_table, overlap_1d, scale_by_component_norms, to_pure_2,
};

/// One bounded Cartesian moment; Hermite distances retain the original frame.
pub(crate) fn moment_at<R: Real>(
    si: &Shell,
    sj: &Shell,
    ai: [R; 3],
    bj: [R; 3],
    powers: [u8; 3],
    origin: [R; 3],
) -> Vec<R> {
    let (ci, cj) = (components(si.l), components(sj.l));
    let (ni, nj) = (ci.len(), cj.len());
    let mut out = vec![R::ZERO; ni * nj];
    for (ip, &a) in si.exponents.iter().enumerate() {
        for (jp, &b) in sj.exponents.iter().enumerate() {
            let p = a + b;
            let weight = R::from_f64(si.coefficients[ip] * sj.coefficients[jp]);
            let tables =
                [0, 1, 2].map(|d| e_table(si.l as usize, sj.l as usize, a, b, ai[d] - bj[d]));
            // Do not form Hermite distances from origin-shifted centres: a
            // large origin can erase the physical separation and its tangent.
            // This form also keeps exact zero tangents for a co-moving origin.
            let centre =
                [0, 1, 2].map(|d| (ai[d] - origin[d]) + R::from_f64(b / p) * (bj[d] - ai[d]));
            for (m, cm) in ci.iter().enumerate() {
                let im = [cm.idx.0, cm.idx.1, cm.idx.2];
                for (n, cn) in cj.iter().enumerate() {
                    let jn = [cn.idx.0, cn.idx.1, cn.idx.2];
                    let mut value = weight;
                    for d in 0..3 {
                        value *= moment_1d(&tables[d], im[d], jn[d], p, centre[d], powers[d]);
                    }
                    out[m * nj + n] += value;
                }
            }
        }
    }
    scale_by_component_norms(&mut out, si, sj, &ci, &cj);
    to_pure_2(&out, si, sj)
}

fn moment_1d<R: Real>(table: &ETable<R>, i: usize, j: usize, p: f64, centre: R, power: u8) -> R {
    if power == 0 {
        return overlap_1d(table, i, j, p);
    }
    // Same Hermite moment recurrence as the unchanged value implementation.
    // The public admission bounds every power by twelve before entering here.
    let width = usize::from(power) + 1;
    let mut moment = [R::ZERO; 13];
    moment[0] = R::from_f64((std::f64::consts::PI / p).sqrt());
    for _ in 0..power {
        let mut next = [R::ZERO; 13];
        for t in 0..width {
            let mut value = centre * moment[t];
            if t > 0 {
                value += R::from_f64(t as f64) * moment[t - 1];
            }
            if t + 1 < width {
                value += R::from_f64(0.5 / p) * moment[t + 1];
            }
            next[t] = value;
        }
        moment = next;
    }
    (0..width).fold(R::ZERO, |sum, t| {
        sum + table.get_or_zero(i, j, t) * moment[t]
    })
}
