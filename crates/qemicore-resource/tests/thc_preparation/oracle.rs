use qemicore_resource::encoding::thc::{
    precision::Label, preparation::Analysis, rotation::Orbital,
};
use qemicore_tensor::dense::Matrix;

fn vector(o: &Orbital, width: u32, finite: bool) -> Vec<f64> {
    if !finite {
        return o.ideal.clone();
    }
    let mut out = vec![0.0; o.ideal.len()];
    out[0] = 1.0;
    for (i, r) in o.rotations.iter().enumerate() {
        let theta = r.numerator as f64 / (1_u128 << width) as f64 * std::f64::consts::TAU;
        assert_eq!(theta.to_bits(), r.encoded_angle.to_bits());
        out[i + 1] = out[i] * theta.sin();
        out[i] *= theta.cos();
    }
    assert_eq!(out, o.encoded);
    out
}

// Independent occupation-number action of 2 a_x^dagger a_x-I in one spin.
fn reflection(x: &[f64], spin: usize) -> Matrix<f64> {
    let size = 1 << (2 * x.len());
    let mut out = Matrix::zeros(size, size);
    for state in 0_usize..size {
        out.set(state, state, -1.0);
        for (q, &xq) in x.iter().enumerate() {
            let qbit = 1 << (2 * q + spin);
            if state & qbit == 0 {
                continue;
            }
            let removed = state ^ qbit;
            let aq = (state & (qbit - 1)).count_ones();
            for (p, &xp) in x.iter().enumerate() {
                let pbit = 1 << (2 * p + spin);
                if removed & pbit != 0 {
                    continue;
                }
                let parity = (aq + (removed & (pbit - 1)).count_ones()) % 2;
                let sign = if parity == 0 { 1.0 } else { -1.0 };
                let target = removed | pbit;
                out.set(target, state, out.get(target, state) + 2.0 * sign * xp * xq);
            }
        }
    }
    out
}

fn terms(a: &Analysis<'_>, finite: bool) -> Vec<Matrix<f64>> {
    let r = &a.reference;
    let refs = |o: &Orbital| {
        let x = vector(o, r.rotation_bits, finite);
        [reflection(&x, 0), reflection(&x, 1)]
    };
    let leaves: Vec<_> = r.leaves.iter().map(refs).collect();
    let size = 1 << (2 * a.layout.orbitals());
    r.coefficients
        .branches
        .iter()
        .map(|b| match b.label {
            Label::OneBody(p) => {
                let spin = refs(&r.one_body[p]);
                Matrix::zeros(size, size)
                    .axpy(0.5, &spin[0])
                    .unwrap()
                    .axpy(0.5, &spin[1])
                    .unwrap()
            }
            Label::Pair(mu, nu) => {
                let mut out = Matrix::zeros(size, size);
                for left in &leaves[mu] {
                    for right in &leaves[nu] {
                        let v = left.matmul(right).unwrap();
                        // S=[[0,V],[V^T,0]] is a Hermitian unitary. Compress its
                        // order ancilla in |+> to (V+V^T)/2, and average four spins.
                        out = out
                            .axpy(0.125, &v)
                            .unwrap()
                            .axpy(0.125, &v.transpose())
                            .unwrap();
                    }
                }
                out
            }
        })
        .collect()
}

pub(super) fn operator(a: &Analysis<'_>, finite: bool) -> Matrix<f64> {
    let size = 1 << (2 * a.layout.orbitals());
    let mut out = Matrix::zeros(size, size);
    for (b, term) in a
        .reference
        .coefficients
        .branches
        .iter()
        .zip(terms(a, finite))
    {
        out = out
            .axpy(if finite { b.encoded } else { b.ideal }, &term)
            .unwrap();
    }
    out
}

fn hadamards(state: &mut [f64], bits: u32) {
    for bit in 0..bits {
        let stride = 1 << (bit + 1);
        for start in (0..state.len()).step_by(2 * stride) {
            for offset in 0..stride {
                let i = start + offset;
                let (a, b) = (state[i], state[i + stride]);
                state[i] = (a + b) * std::f64::consts::FRAC_1_SQRT_2;
                state[i + stride] = (a - b) * std::f64::consts::FRAC_1_SQRT_2;
            }
        }
    }
}
fn rotate(state: &mut [f64], angle: f64) {
    for pair in state.chunks_exact_mut(2) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = angle.cos() * a - angle.sin() * b;
        pair[1] = angle.sin() * a + angle.cos() * b;
    }
}

// Own predicate and row permutation, without calling production Layout::row.
type Labels = Vec<Option<(usize, Label)>>;

pub(super) fn labels(n: usize, rank: usize) -> Labels {
    let side = (rank + 1).next_power_of_two();
    let mut out = vec![None; side * side];
    for p in 0..n {
        out[p * side + rank] = Some((p, Label::OneBody(p)));
    }
    let mut row = n;
    for mu in 0..rank {
        for nu in mu..rank {
            out[mu * side + nu] = Some((row, Label::Pair(mu, nu)));
            row += 1;
        }
    }
    out
}

pub(super) fn replay(a: &Analysis<'_>) -> (Vec<f64>, Labels) {
    let p = a.preparation;
    let labels = labels(a.layout.orbitals(), a.layout.rank());
    let mut state = vec![0.0; 2 * labels.len()];
    state[0] = 1.0;
    hadamards(&mut state, p.index_bits());
    let angle = p.angle().unwrap();
    let theta = angle.numerator as f64 / (1_u128 << p.angle_bits()) as f64 * std::f64::consts::TAU;
    assert_eq!(theta.to_bits(), angle.encoded.to_bits());
    rotate(&mut state, theta);
    for (i, label) in labels.iter().enumerate() {
        if label.is_some() {
            state[2 * i] *= -1.0;
        }
    }
    rotate(&mut state, -theta);
    hadamards(&mut state, p.index_bits());
    for x in &mut state[1..] {
        *x *= -1.0;
    }
    hadamards(&mut state, p.index_bits());
    let valid = labels.iter().filter(|x| x.is_some()).count();
    let mut failure = 0.0;
    for (i, label) in labels.iter().enumerate() {
        let (amplitudes, group) = if label.is_some() {
            (p.good_amplitudes(), valid)
        } else {
            (p.bad_amplitudes(), labels.len() - valid)
        };
        for bit in 0..2 {
            assert!((state[2 * i + bit] - amplitudes[bit] / (group as f64).sqrt()).abs() < 3e-13);
            if label.is_none() {
                failure += state[2 * i + bit].powi(2);
            }
        }
    }
    assert!((state.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 3e-13);
    assert!((failure - p.failure_probability()).abs() < 3e-13);
    (state, labels)
}

pub(super) fn gate_operator(a: &Analysis<'_>) -> Matrix<f64> {
    let c = &a.reference.coefficients;
    assert!(c.coefficient_bits <= 10);
    let (state, labels) = replay(a);
    let spin_terms = terms(a, true);
    let size = spin_terms[0].rows();
    let identity = Matrix::identity(size);
    let outcomes = 1_u64 << c.coefficient_bits;
    let mut weights = vec![0.0; c.branches.len()];
    let mut failure = 0.0;
    for (i, label) in labels.iter().enumerate() {
        let prob = state[2 * i].powi(2) + state[2 * i + 1].powi(2);
        if let Some((row, _)) = label {
            for comparator in 0..outcomes {
                let target = if comparator < c.rows[*row].keep {
                    *row
                } else {
                    c.rows[*row].alternate
                };
                weights[target] += prob / outcomes as f64;
            }
        } else {
            failure += prob;
        }
    }
    let mut out = Matrix::zeros(size, size)
        .axpy(failure * c.lambda.total(), &identity)
        .unwrap();
    for ((weight, term), b) in weights.iter().zip(spin_terms).zip(&c.branches) {
        let sign = if b.ideal < 0.0 { -1.0 } else { 1.0 };
        out = out.axpy(weight * sign * c.lambda.total(), &term).unwrap();
    }
    out
}

pub(super) fn hermitian_extension() {
    let left = reflection(&[1.0, 0.0], 0);
    let right = reflection(&[0.6, 0.8], 0);
    let v = left.matmul(&right).unwrap();
    assert!(
        v.axpy(-1.0, &v.transpose())
            .unwrap()
            .as_slice()
            .iter()
            .any(|x| x.abs() > 0.1)
    );
    let n = v.rows();
    let mut s = Matrix::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            s.set(i, n + j, v.get(i, j));
            s.set(n + j, i, v.get(i, j));
        }
    }
    let square = s.matmul(&s).unwrap();
    for i in 0..2 * n {
        for j in 0..2 * n {
            assert_eq!(s.get(i, j).to_bits(), s.get(j, i).to_bits());
            assert!((square.get(i, j) - if i == j { 1.0 } else { 0.0 }).abs() < 3e-13);
        }
    }
}
