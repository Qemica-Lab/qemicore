use super::*;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-9, "{a:.15} != {b:.15}");
}

// Independent unshifted contractions followed by analytic origin translation.
// Production shifts the Gaussian/nuclear centres before constructing integrals.
pub(super) fn unshifted(
    ctx: &Ctx,
    pair: &ecp_library::PairedBasis,
    p: &qemicore_tensor::dense::Matrix<f64>,
    moments: &ecp::Moments,
) {
    let trace = |op| {
        let m = MdEngine
            .one_electron(ctx, pair.molecule(), pair.basis(), op, Derivative::Value)
            .unwrap();
        let mut value = 0.;
        for i in 0..p.rows() {
            for j in 0..p.cols() {
                value += p.get(i, j) * m.get(j, i);
            }
        }
        value
    };
    let count = trace(OneElectronOperator::Overlap);
    close(count, moments.electron_count);
    let mut d = [0.; 3];
    let mut s = [[0.; 3]; 3];
    let mut o = [0.; 3];
    let mut z = 0.;
    for (a, potential) in pair.molecule().atoms.iter().zip(pair.potentials()) {
        let r = [a.position.x, a.position.y, a.position.z];
        z += f64::from(a.z);
        for i in 0..3 {
            o[i] += f64::from(a.z) * r[i];
            d[i] += f64::from(potential.local().effective_charge()) * r[i];
            for j in 0..3 {
                s[i][j] += f64::from(potential.local().effective_charge()) * r[i] * r[j];
            }
        }
    }
    for (i, value) in o.iter_mut().enumerate() {
        *value /= z;
        close(*value, moments.dipole.origin[i]);
    }
    for a in Axis::ALL {
        d[a.index()] -= trace(OneElectronOperator::Dipole(a));
    }
    for (a, b) in Axis::PAIRS {
        let (i, j) = (a.index(), b.index());
        s[i][j] -= trace(OneElectronOperator::SecondMoment(a, b));
        s[j][i] = s[i][j];
    }
    let charge = f64::from(pair.molecule().charge);
    for i in 0..3 {
        close(d[i] - charge * o[i], moments.dipole.au[i]);
        for j in 0..3 {
            s[i][j] += -o[i] * d[j] - o[j] * d[i] + charge * o[i] * o[j];
        }
    }
    let tr = s[0][0] + s[1][1] + s[2][2];
    for (i, row) in s.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            close(
                0.5 * (3. * v - if i == j { tr } else { 0. }),
                moments.quadrupole.traceless_au[i][j],
            );
        }
    }
}

#[test]
fn charged_translation_half_turn_and_atom_order_preserve_public_tensors() {
    let mut base = request("dipole");
    base.method.method = "ECP-UKS".into();
    base.mol.charge = 1;
    base.mol.mult = 2;
    // Pruning can create an odd azimuthal count: a z-axis half-turn need
    // not preserve the finite quadrature. Verify its actual rotated KS state,
    // not an unsupported claim of arbitrary-orientation grid invariance.
    let mut rotated = base.clone();
    rotated.mol.geom = "Na 0 0 0\nH -1.85 -0.1 -0.05".into();
    let (_, expected, _, _, _) = native(&rotated);
    for prop in ["dipole", "quadrupole"] {
        rotated.task.prop = prop.into();
        assert_moment(&execute(&Ctx::new(), &rotated).unwrap(), &expected, prop);
    }
    for prop in ["dipole", "quadrupole"] {
        base.task.prop = prop.into();
        let original = execute(&Ctx::new(), &base).unwrap();
        passed(&original, prop);
        for (geom, signs, shift) in [
            (
                "Na 0.5 -0.25 0.125\nH 2.35 -0.15 0.075",
                [1., 1., 1.],
                [0.5, -0.25, 0.125],
            ),
            // Half-turn about x reflects both polar and azimuthal nodes,
            // preserving every pruned product rule, even with odd counts.
            ("Na 0 0 0\nH 1.85 -0.1 0.05", [1., -1., -1.], [0.; 3]),
            ("H 1.85 0.1 -0.05\nNa 0 0 0", [1.; 3], [0.; 3]),
        ] {
            let mut job = base.clone();
            job.mol.geom = geom.into();
            let next = execute(&Ctx::new(), &job).unwrap();
            passed(&next, prop);
            close(next.energy.total, original.energy.total);
            let a = original.ecp.as_ref().unwrap();
            let b = next.ecp.as_ref().unwrap();
            if prop == "dipole" {
                let a = a.dipole.as_ref().unwrap();
                let b = b.dipole.as_ref().unwrap();
                for i in 0..3 {
                    close(b.au[i], signs[i] * a.au[i]);
                    close(
                        b.origin_bohr[i],
                        signs[i] * a.origin_bohr[i]
                            + shift[i] * qemicore_common::units::BOHR_PER_ANGSTROM,
                    );
                }
            } else {
                let a = a.quadrupole.as_ref().unwrap();
                let b = b.quadrupole.as_ref().unwrap();
                for i in 0..3 {
                    for j in 0..3 {
                        close(
                            b.traceless_au[i][j],
                            signs[i] * signs[j] * a.traceless_au[i][j],
                        );
                    }
                }
            }
        }
    }
}
