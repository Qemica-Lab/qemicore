use super::*;
use qemicore_basis::ordering::cartesian_components;

/// Direct original Cartesian AO value and analytic Cartesian derivatives,
/// evaluated without Hermite coefficients, Coulomb recurrences or Boys functions.
fn values(shell: &Shell, point: [f64; 3]) -> Vec<(f64, [f64; 3])> {
    let d = std::array::from_fn::<_, 3, _>(|k| point[k] - coords(shell.center)[k]);
    let r2 = d.iter().map(|x| x * x).sum::<f64>();
    cartesian_components(shell.l)
        .into_iter()
        .map(|(x, y, z)| {
            let powers = [x, y, z].map(|n| i32::try_from(n).unwrap());
            let polynomial = (0..3).map(|k| d[k].powi(powers[k])).product::<f64>();
            let mut value = 0.0;
            let mut gradient = [0.0; 3];
            for (&alpha, &coefficient) in shell.exponents.iter().zip(&shell.coefficients) {
                let radial = coefficient * shell.component_norm(x, y, z) * (-alpha * r2).exp();
                value += radial * polynomial;
                for axis in 0..3 {
                    let derivative = if powers[axis] > 0 {
                        f64::from(powers[axis])
                            * (0..3)
                                .map(|k| d[k].powi(powers[k] - i32::from(k == axis)))
                                .product::<f64>()
                    } else {
                        0.0
                    };
                    gradient[axis] += radial * (derivative - 2.0 * alpha * d[axis] * polynomial);
                }
            }
            (value, gradient)
        })
        .collect()
}

fn integrate(
    a: &Shell,
    b: &Shell,
    center: [f64; 3],
    zeta: f64,
    order: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (radial, rw) = gauss_legendre_on(order, 0.0, 10.0);
    let (polar, pw) = gauss_legendre(24);
    // Independent integral representation of erf(sqrt(zeta)*r)/r.
    let (erf_nodes, erf_weights) = gauss_legendre_on(64, 0.0, 1.0);
    let (mut v, mut w) = (vec![0.0; 36], vec![0.0; 36]);
    for (&r, &wr) in radial.iter().zip(&rw) {
        let potential = -4.0
            * (zeta / std::f64::consts::PI).sqrt()
            * erf_nodes
                .iter()
                .zip(&erf_weights)
                .map(|(&t, &weight)| weight * (-zeta * r * r * t * t).exp())
                .sum::<f64>();
        for (&cos, &wc) in polar.iter().zip(&pw) {
            for iphi in 0..40 {
                let phi = std::f64::consts::TAU * f64::from(iphi) / 40.0;
                let sin = (1.0 - cos * cos).sqrt();
                let point = [
                    center[0] + r * sin * phi.cos(),
                    center[1] + r * sin * phi.sin(),
                    center[2] + r * cos,
                ];
                let va = values(a, point);
                let vb = values(b, point);
                let weight = wr * wc * r * r * std::f64::consts::TAU / 40.0 * potential;
                for i in 0..6 {
                    for j in 0..6 {
                        v[6 * i + j] += weight * va[i].0 * vb[j].0;
                        w[6 * i + j] +=
                            weight * (0..3).map(|k| va[i].1[k] * vb[j].1[k]).sum::<f64>();
                    }
                }
            }
        }
    }
    (v, w)
}

#[test]
fn finite_gaussian_dd_v_and_w_match_independent_spatial_quadrature_and_pure_transform() {
    let ctx = Ctx::new();
    let a = Shell::new(
        2,
        vec![0.8, 1.3],
        &[0.7, -0.1],
        Point::bohr(0.1, -0.2, 0.0),
        0,
    )
    .unwrap();
    let b = Shell::new(
        2,
        vec![0.5, 1.7],
        &[0.6, 0.2],
        Point::bohr(0.3, 0.2, 0.5),
        1,
    )
    .unwrap();
    let center = [0.2, -0.3, 0.4];
    let zeta = 0.7;
    let (v, w) = md::gaussian_nuclear_at(
        &ctx,
        &a,
        &b,
        coords(a.center),
        coords(b.center),
        &[(2.0, center, zeta)],
    )
    .unwrap();
    let coarse = integrate(&a, &b, center, zeta, 64);
    let fine = integrate(&a, &b, center, zeta, 96);
    for ((exact, coarse), fine) in v
        .iter()
        .chain(&w)
        .zip(coarse.0.iter().chain(&coarse.1))
        .zip(fine.0.iter().chain(&fine.1))
    {
        assert!(
            (fine - coarse).abs() < 2e-10,
            "unresolved reference quadrature"
        );
        assert!(
            (exact - fine).abs() < 2e-10,
            "Hermite {exact:e} vs quadrature {fine:e}"
        );
    }
    let (mut pa, mut pb) = (a.clone(), b.clone());
    pa.pure = true;
    pb.pure = true;
    let (vp, wp) = md::gaussian_nuclear_at(
        &ctx,
        &pa,
        &pb,
        coords(pa.center),
        coords(pb.center),
        &[(2.0, center, zeta)],
    )
    .unwrap();
    let ta = pa.transform();
    let tb = pb.transform();
    for (cart, pure) in [(&v, &vp), (&w, &wp)] {
        // Shell::transform is row-major Cartesian × pure, matching its contract.
        for i in 0..5 {
            for j in 0..5 {
                let mut expected = 0.0;
                for k in 0..6 {
                    for l in 0..6 {
                        expected += ta[k * 5 + i] * cart[k * 6 + l] * tb[l * 5 + j];
                    }
                }
                assert!((pure[i * 5 + j] - expected).abs() < 2e-12);
            }
        }
    }
}
