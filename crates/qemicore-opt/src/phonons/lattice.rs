//! `3 × 3` arithmetic for lattices whose **rows** are the vectors.
//!
//! With rows as vectors a fractional position `s` is the Cartesian point
//! `r = s A` (a row vector times the matrix), and `s = r A⁻¹`. Every function
//! here is written for that convention; none is used the other way round.

pub(super) type Mat3 = [[f64; 3]; 3];

pub(super) fn det(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `m⁻¹`, or `None` for a singular or non-finite matrix.
pub(super) fn inverse(m: &Mat3) -> Option<Mat3> {
    let d = det(m);
    if !(d.is_finite() && d != 0.0) {
        return None;
    }
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            // Cofactor of (j, i): the adjugate is the transposed cofactor matrix.
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, e) = ((i + 1) % 3, (i + 2) % 3);
            *value = (m[a][c] * m[b][e] - m[a][e] * m[b][c]) / d;
        }
    }
    Some(out)
}

/// The row vector `v m`: fractional to Cartesian when `m` is a lattice,
/// Cartesian to fractional when `m` is its inverse.
pub(super) fn row_times(v: [f64; 3], m: &Mat3) -> [f64; 3] {
    [0, 1, 2].map(|j| v[0] * m[0][j] + v[1] * m[1][j] + v[2] * m[2][j])
}

pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn length(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

/// The Cartesian wave vector of reduced coordinates `q`, in Bohr⁻¹:
/// `Σ_i q_i b_i` with `b_i · a_j = 2π δ_ij`.
pub(super) fn cartesian_wave_vector(q: [f64; 3], inverse: &Mat3) -> [f64; 3] {
    [0, 1, 2].map(|alpha| {
        std::f64::consts::TAU
            * (q[0] * inverse[alpha][0] + q[1] * inverse[alpha][1] + q[2] * inverse[alpha][2])
    })
}
