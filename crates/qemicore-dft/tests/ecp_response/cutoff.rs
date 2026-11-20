//! Preserve the coarse SVWN probe which straddles the existing density cutoff.
//! Piecewise kernel identities are tested locally, not across a finite jump.
use super::*;
use qemicore_dft::{
    basis_eval,
    functional::{DENSITY_CUTOFF, Density},
    grid::MolecularGrid,
};

fn sample(p: &Matrix<f64>, phi: &[f64]) -> f64 {
    (0..p.rows())
        .map(|i| phi[i] * (0..p.cols()).map(|j| p.get(i, j) * phi[j]).sum::<f64>())
        .sum()
}

fn crossed_points(
    ctx: &Ctx,
    m: &Molecule,
    b: &BasisSet,
    p: &Matrix<f64>,
    dp: &Matrix<f64>,
    h: f64,
) -> (usize, Matrix<f64>) {
    let grid = MolecularGrid::build(ctx, m, super::grid()).unwrap();
    let values = basis_eval::evaluate(ctx, b, &grid.points, false).unwrap();
    let plus = p.axpy(h, dp).unwrap();
    let minus = p.axpy(-h, dp).unwrap();
    let mut jump = Matrix::zeros(p.rows(), p.cols());
    let mut count = 0;
    for point in 0..grid.len() {
        let phi = values.row(point);
        let rho = [sample(&plus, phi), sample(&minus, phi)];
        let branch = |r: f64| [2. * r < DENSITY_CUTOFF, r < DENSITY_CUTOFF];
        if branch(rho[0]) == branch(rho[1]) || grid.weights[point] == 0. {
            continue;
        }
        count += 1;
        let potential = rho.map(|r| {
            if 2. * r < DENSITY_CUTOFF {
                0.
            } else {
                Svwn.evaluate(&Density::restricted(2. * r, 0.)).v_rho_alpha
            }
        });
        let scale = grid.weights[point] * (potential[0] - potential[1]) / (2. * h);
        for i in 0..p.rows() {
            for j in 0..p.cols() {
                jump.set(i, j, jump.get(i, j) + scale * phi[i] * phi[j]);
            }
        }
    }
    (count, jump)
}

#[test]
fn svwn_coarse_probe_exposes_cutoff_jump_and_local_kernel_remains_correct() {
    let ctx = Ctx::new();
    let m = molecule(0, 1);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &m).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let b = pair.basis();
    let r = Reference::new(
        &ctx,
        &m,
        b,
        &sites,
        settings(),
        Spin::Restricted,
        functional(0),
        grid(),
    )
    .unwrap();
    let out = r.directional(&D).unwrap();
    let p = &r.state().alpha().density;
    let dp = &out.relaxed.spin[0].density;
    let xc = r.integrator().integrator();
    let action = xc.response(&ctx, [p, p], [dp, dp]).unwrap();
    for (probe, h) in [1e-4, 5e-5, 1e-5, 5e-6].into_iter().enumerate() {
        let a = p.axpy(h, dp).unwrap();
        let b = p.axpy(-h, dp).unwrap();
        let plus = xc.evaluate(&ctx, &a, &a).unwrap();
        let minus = xc.evaluate(&ctx, &b, &b).unwrap();
        let numeric = delta(plus.potential.alpha(), minus.potential.alpha(), h);
        let (count, jump) = crossed_points(&ctx, &m, pair.basis(), p, dp, h);
        if probe == 0 {
            assert!(count > 0);
            assert!(jump.max_abs() > 1e-4);
        }
        // Removing just the independently assembled crossed-point finite
        // difference must explain the discrepancy at the original gate.
        near(action.alpha(), &numeric.axpy(-1., &jump).unwrap(), 4e-6);
        if h <= 1e-5 {
            near(action.alpha(), &numeric, 4e-6);
        }
    }
}
