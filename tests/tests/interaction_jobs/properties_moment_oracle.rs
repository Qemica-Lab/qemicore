//! Central raw-integral traces checked through independent Legendre projections.
use super::{
    BasisSet, Ctx, Derivative, IntegralEngine, Matrix, MdEngine, OneElectronOperator, close,
};
use qemicore_common::schema::result::Properties;
use qemicore_ints::Axis;
use qemicore_mol::{Molecule, Point};
use std::collections::BTreeMap;

pub(super) fn verify(
    ctx: &Ctx,
    props: &Properties,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) {
    let charge: f64 = mol.atoms.iter().map(|a| f64::from(a.z)).sum();
    let origin = std::array::from_fn::<_, 3, _>(|k| {
        mol.atoms
            .iter()
            .map(|a| f64::from(a.z) * [a.position.x, a.position.y, a.position.z][k])
            .sum::<f64>()
            / charge
    });
    let centre = |r: Point| Point::bohr(r.x - origin[0], r.y - origin[1], r.z - origin[2]);
    let mut mol = mol.clone();
    let mut basis = basis.clone();
    for a in &mut mol.atoms {
        a.position = centre(a.position);
    }
    for s in &mut basis.shells {
        s.center = centre(s.center);
    }
    let mut raw = Raw {
        ctx,
        mol: &mol,
        basis: &basis,
        density,
        values: BTreeMap::new(),
    };
    for direction in [
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 2., 3.],
        [-2., 1., 1.],
    ] {
        let norm: f64 = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        let u = direction.map(|v| v / norm);
        projection(props, &mut raw, u);
    }
}

struct Raw<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    density: &'a Matrix<f64>,
    values: BTreeMap<Vec<usize>, f64>,
}

impl Raw<'_> {
    fn moment(&mut self, indices: &[usize]) -> f64 {
        let mut key = indices.to_vec();
        key.sort_unstable();
        if let Some(value) = self.values.get(&key) {
            return *value;
        }
        let axes: Vec<_> = key.iter().map(|i| Axis::ALL[*i]).collect();
        let op = match axes.as_slice() {
            [a] => OneElectronOperator::Dipole(*a),
            [a, b] => OneElectronOperator::SecondMoment(*a, *b),
            [a, b, c] => OneElectronOperator::ThirdMoment(*a, *b, *c),
            [a, b, c, d] => OneElectronOperator::FourthMoment(*a, *b, *c, *d),
            _ => panic!("moment rank"),
        };
        let matrix = MdEngine
            .one_electron(self.ctx, self.mol, self.basis, op, Derivative::Value)
            .unwrap();
        let mut value: f64 = self
            .mol
            .atoms
            .iter()
            .map(|a| {
                let r = [a.position.x, a.position.y, a.position.z];
                f64::from(a.z) * key.iter().map(|i| r[*i]).product::<f64>()
            })
            .sum();
        for p in 0..self.density.rows() {
            for q in 0..self.density.cols() {
                value -= self.density.get(p, q) * matrix.get(q, p);
            }
        }
        self.values.insert(key, value);
        value
    }
}

fn projection(props: &Properties, raw: &mut Raw<'_>, u: [f64; 3]) {
    let mut powers = [0.; 4];
    let mut reported = [0.; 4];
    let mut r2 = 0.;
    let mut r2_z = 0.;
    let mut r2_z2 = 0.;
    let mut r4 = 0.;
    for i in 0..3 {
        powers[0] += u[i] * raw.moment(&[i]);
        reported[0] += u[i] * props.dipole.as_ref().unwrap().au[i];
        r2 += raw.moment(&[i, i]);
        for j in 0..3 {
            powers[1] += u[i] * u[j] * raw.moment(&[i, j]);
            reported[1] += u[i] * u[j] * props.quadrupole.as_ref().unwrap().au[i][j];
            r2_z += u[j] * raw.moment(&[i, i, j]);
            r4 += raw.moment(&[i, i, j, j]);
            for k in 0..3 {
                powers[2] += u[i] * u[j] * u[k] * raw.moment(&[i, j, k]);
                reported[2] += u[i] * u[j] * u[k] * props.octupole.as_ref().unwrap().au[i][j][k];
                r2_z2 += u[j] * u[k] * raw.moment(&[i, i, j, k]);
                for l in 0..3 {
                    powers[3] += u[i] * u[j] * u[k] * u[l] * raw.moment(&[i, j, k, l]);
                    reported[3] += u[i]
                        * u[j]
                        * u[k]
                        * u[l]
                        * props.hexadecapole.as_ref().unwrap().au[i][j][k][l];
                }
            }
        }
    }
    for (actual, expected) in reported.into_iter().zip([
        powers[0],
        (3. * powers[1] - r2) / 2.,
        (5. * powers[2] - 3. * r2_z) / 2.,
        (35. * powers[3] - 30. * r2_z2 + 3. * r4) / 8.,
    ]) {
        close(actual, expected, 1e-9);
    }
}
