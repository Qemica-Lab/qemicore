//! Several eigenpairs of one determinant sector, for state interaction and
//! state averaging.
//!
//! [`super::run`] returns the lowest root of a sector; a spin–orbit state
//! interaction needs the lowest few, and in the `N_α = N_β` sector those are
//! singlets, triplet `M_S = 0` components and higher multiplicities mixed in
//! energy order. The matrix, its symmetry check, its scaling and the
//! eigensolver are those of [`super::run`]: the lowest root returned by
//! [`roots`] is the root it returns, bit for bit. Nothing in [`roots`]
//! classifies spin; a consumer measures `⟨S²⟩` of each vector.
//!
//! [`lowest_of_spin`] does classify: it returns the lowest roots whose total
//! spin is the one the sector is high-spin for, `S = |N_α − N_β| / 2`. The
//! Hamiltonian is spin-free, so every level is a spin multiplet; a level is
//! every eigenvalue within [`DEGENERACY`] of its lowest, and within a level
//! of several eigenvectors `S²` is diagonalised so that each vector kept is
//! a spin eigenstate, whatever combination the eigensolver returned.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

use super::{
    Reference, Sector, Solver, build, determinants, dimension, invalid, numeric, validate,
};
use crate::active::ActiveHamiltonian;

/// Eigenvalues of the active Hamiltonian closer than this, in Hartree, are
/// one level in [`lowest_of_spin`].
pub const DEGENERACY: f64 = 1e-8;

/// Largest `|⟨S²⟩ − S(S + 1)|` of a vector [`lowest_of_spin`] accepts as a
/// spin eigenstate.
pub const SPIN_TOLERANCE: f64 = 1e-6;

/// The sector's Hamiltonian, symmetrised to rounding and scaled to unit
/// largest element, its determinants, and the scale.
fn scaled(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
) -> Result<(Matrix<f64>, Vec<u64>, f64)> {
    let n = h.one_body.rows();
    let d = dimension(n, sector)?;
    validate(ctx, h)?;
    let dets = determinants(n, sector, d);
    let mut matrix = build(ctx, &h.one_body, &h.two_body, &dets)?;
    let scale = matrix
        .as_slice()
        .iter()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    if scale > 0.0 {
        for col in 0..d {
            for row in 0..=col {
                let a = matrix.get(row, col) / scale;
                let b = matrix.get(col, row) / scale;
                if (a - b).abs() > 1e-10 {
                    return Err(numeric("assembled Hamiltonian is not symmetric"));
                }
                let average = 0.5 * a + 0.5 * b;
                matrix.set(row, col, average);
                matrix.set(col, row, average);
            }
        }
    }
    Ok((matrix, dets, scale))
}

/// The reference of the vector `coefficients` at the scaled eigenvalue
/// `value`: energies, residual and norm error measured against `matrix`.
fn record(
    matrix: &Matrix<f64>,
    dets: &[u64],
    scale: f64,
    core_energy: f64,
    value: f64,
    coefficients: Vec<f64>,
) -> Result<Reference> {
    let d = dets.len();
    let active_energy = value * scale;
    let energy = active_energy + core_energy;
    let mut residual = 0.0_f64;
    let mut norm = 0.0;
    for row in 0..d {
        let mut applied = 0.0;
        for (col, &c) in coefficients.iter().enumerate() {
            applied += matrix.get(row, col) * c;
        }
        residual = residual.hypot(applied - value * coefficients[row]);
        norm += coefficients[row] * coefficients[row];
    }
    let residual_norm = residual * scale;
    let norm_error = (norm - 1.0).abs();
    if ![active_energy, energy, residual_norm, norm_error]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(numeric("nonfinite energy or eigenpair diagnostics"));
    }
    Ok(Reference {
        active_energy,
        energy,
        determinants: dets.to_vec(),
        coefficients,
        residual_norm,
        norm_error,
    })
}

/// The `count` lowest eigenpairs of `h` in `sector`, ascending.
///
/// Each [`Reference`] carries the full determinant list of the sector and
/// its own residual. Degenerate roots are whatever orthonormal basis of their
/// eigenspace the eigensolver returns.
///
/// # Errors
/// As [`super::run`], and [`qemicore_common::QError::InvalidInput`] for zero
/// roots or more roots than the sector holds.
pub fn roots(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    count: usize,
) -> Result<Vec<Reference>> {
    ctx.check_cancelled()?;
    let n = h.one_body.rows();
    let d = dimension(n, sector)?;
    if count == 0 || count > d {
        return Err(invalid(
            "root count must be between one and the sector dimension",
        ));
    }
    let _memory = Reservation::new(ctx, super::workspace_bytes(n, sector)?)?;
    let (matrix, dets, scale) = scaled(ctx, h, sector)?;
    let (values, vectors) = linalg::eigh(ctx, &matrix)?;
    let mut out = Vec::with_capacity(count);
    for (root, &value) in values.iter().enumerate().take(count) {
        ctx.check_cancelled()?;
        let coefficients: Vec<f64> = (0..d).map(|i| vectors.get(i, root)).collect();
        out.push(record(
            &matrix,
            &dets,
            scale,
            h.core_energy,
            value,
            coefficients,
        )?);
    }
    Ok(out)
}

/// [`roots`] by the solver `solver` names. On the direct route the roots
/// are converged to [`super::direct::RESIDUAL_TOLERANCE`] each.
///
/// # Errors
/// As [`roots`] or, on the direct route, as [`super::lowest_with`].
pub fn roots_with(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    count: usize,
    solver: Solver,
) -> Result<Vec<Reference>> {
    if solver.is_direct(h.one_body.rows(), sector)? {
        super::direct::solve_roots(ctx, h, sector, count)
    } else {
        roots(ctx, h, sector, count)
    }
}

/// [`lowest_of_spin`] by the solver `solver` names. The direct route
/// returns the same states — the lowest of the sector's own spin, spin
/// eigenstates to [`SPIN_TOLERANCE`], with the same refusal of a count that
/// ends inside a degenerate level — found by a penalised iteration and a
/// measurement of every root ([`super::direct`], "Spin").
///
/// # Errors
/// As [`lowest_of_spin`] or, on the direct route, as [`super::lowest_with`]
/// with the spin refusals of [`lowest_of_spin`].
pub fn lowest_of_spin_with(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    count: usize,
    solver: Solver,
) -> Result<Vec<SpinRoot>> {
    if solver.is_direct(h.one_body.rows(), sector)? {
        super::direct::lowest_of_spin(ctx, h, sector, count)
    } else {
        lowest_of_spin(ctx, h, sector, count)
    }
}

/// One root of [`lowest_of_spin`]: the eigenpair and its measured `⟨S²⟩`.
#[derive(Debug, Clone)]
pub struct SpinRoot {
    /// The eigenpair, as [`super::run`] reports one.
    pub reference: Reference,
    /// `⟨S²⟩` of its vector, within [`SPIN_TOLERANCE`] of `S(S + 1)`.
    pub spin_squared: f64,
}

/// `⟨u|S²|v⟩` for real vectors over `dets`, by polarisation of the
/// quadratic form [`crate::sci::spin_squared`] evaluates.
fn spin_element(ctx: &Ctx, m: usize, dets: &[u64], u: &[f64], v: &[f64]) -> Result<f64> {
    let plus: Vec<f64> = u.iter().zip(v).map(|(a, b)| a + b).collect();
    let minus: Vec<f64> = u.iter().zip(v).map(|(a, b)| a - b).collect();
    Ok(0.25
        * (crate::sci::spin_squared(ctx, m, dets, &plus)?
            - crate::sci::spin_squared(ctx, m, dets, &minus)?))
}

/// The Rayleigh quotient `vᵀ M v` of a unit vector.
fn rayleigh(matrix: &Matrix<f64>, v: &[f64]) -> f64 {
    let mut quotient = 0.0;
    for (row, &x) in v.iter().enumerate() {
        let mut applied = 0.0;
        for (col, &c) in v.iter().enumerate() {
            applied += matrix.get(row, col) * c;
        }
        quotient += x * applied;
    }
    quotient
}

/// The vectors of one level as spin eigenstates: `(⟨S²⟩, vector, scaled
/// eigenvalue)`, the eigenvalue the solver's for a level of one vector and
/// the Rayleigh quotient of the rotated vector otherwise.
fn level_states(
    ctx: &Ctx,
    matrix: &Matrix<f64>,
    dets: &[u64],
    orbitals: usize,
    values: &[f64],
    columns: Vec<Vec<f64>>,
) -> Result<Vec<(f64, Vec<f64>, f64)>> {
    if let [v] = columns.as_slice() {
        let s2 = crate::sci::spin_squared(ctx, orbitals, dets, v)?;
        return Ok(vec![(
            s2,
            columns.into_iter().next().unwrap_or_default(),
            values[0],
        )]);
    }
    let k = columns.len();
    let d = dets.len();
    let mut s2 = Matrix::square(k);
    for a in 0..k {
        for b in 0..=a {
            let value = if a == b {
                crate::sci::spin_squared(ctx, orbitals, dets, &columns[a])?
            } else {
                spin_element(ctx, orbitals, dets, &columns[a], &columns[b])?
            };
            s2.set(a, b, value);
            s2.set(b, a, value);
        }
    }
    let (eigen, rotation) = linalg::eigh(ctx, &s2)?;
    Ok((0..k)
        .map(|j| {
            let mut v = vec![0.0; d];
            for (a, source) in columns.iter().enumerate() {
                let weight = rotation.get(a, j);
                for (target, x) in v.iter_mut().zip(source) {
                    *target += weight * x;
                }
            }
            let value = rayleigh(matrix, &v);
            (eigen[j], v, value)
        })
        .collect())
}

/// The `count` lowest roots of `h` in `sector` whose total spin is the one
/// the sector is high-spin for, `S = |N_α − N_β| / 2`, ascending.
///
/// The matrix and eigensolver are [`roots`]'s. Levels are walked upward; a
/// level of one eigenvector keeps it if its `⟨S²⟩` is `S(S + 1)`, and a
/// level of several (eigenvalues within [`DEGENERACY`] Hartree) has `S²`
/// diagonalised in its span first, the vectors of spin `S` kept with their
/// energies as Rayleigh quotients. The roots are as orthonormal as the
/// eigensolver's vectors.
///
/// # Errors
/// As [`super::run`]; [`qemicore_common::QError::InvalidInput`] for zero
/// roots, or when the sector holds fewer than `count` states of that spin;
/// [`qemicore_common::QError::Unsupported`] when the `count`-th root falls
/// inside a level that has more states of that spin, since which of them a
/// calculation took would be the eigensolver's choice; and
/// [`qemicore_common::QError::Numeric`] for a vector that is not a spin
/// eigenstate to [`SPIN_TOLERANCE`].
pub fn lowest_of_spin(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    count: usize,
) -> Result<Vec<SpinRoot>> {
    ctx.check_cancelled()?;
    let n = h.one_body.rows();
    let d = dimension(n, sector)?;
    if count == 0 {
        return Err(invalid("at least one root is needed"));
    }
    let _memory = Reservation::new(ctx, super::workspace_bytes(n, sector)?)?;
    let (matrix, dets, scale) = scaled(ctx, h, sector)?;
    let (values, vectors) = linalg::eigh(ctx, &matrix)?;
    let spin = 0.5 * sector.alpha.abs_diff(sector.beta) as f64;
    let target = spin * (spin + 1.0);
    let column = |k: usize| -> Vec<f64> { (0..d).map(|i| vectors.get(i, k)).collect() };
    // A spin value S' ≥ S has S'(S' + 1) on the half-integer ladder above S.
    let allowed = |s2: f64| {
        let s = 0.5 * ((1.0 + 4.0 * s2.max(0.0)).sqrt() - 1.0);
        let nearest = spin + (s - spin).round().max(0.0);
        (s2 - nearest * (nearest + 1.0)).abs() <= SPIN_TOLERANCE
    };
    let mut out: Vec<SpinRoot> = Vec::with_capacity(count);
    let mut first = 0;
    while first < d && out.len() < count {
        ctx.check_cancelled()?;
        let mut last = first + 1;
        while last < d && (values[last] - values[first]) * scale <= DEGENERACY {
            last += 1;
        }
        let level = level_states(
            ctx,
            &matrix,
            &dets,
            n,
            &values[first..last],
            (first..last).map(column).collect(),
        )?;
        if let Some((s2, _, _)) = level.iter().find(|(s2, _, _)| !allowed(*s2)) {
            return Err(numeric(&format!(
                "a root of the sector is not a spin eigenstate: <S^2> = {s2:.9}, between the \
                 values of two multiplicities; levels of different spin lie closer than the \
                 {DEGENERACY:e} Eh that groups a level"
            )));
        }
        let kept: Vec<(f64, Vec<f64>, f64)> = level
            .into_iter()
            .filter(|(s2, _, _)| (s2 - target).abs() <= SPIN_TOLERANCE)
            .collect();
        if out.len() + kept.len() > count {
            return Err(QError::Unsupported {
                what: format!(
                    "{count} states of spin S = {spin}: the last falls inside a level of {} \
                     degenerate states of that spin (within {DEGENERACY:e} Eh), and which of \
                     them would be taken is the eigensolver's choice",
                    kept.len()
                ),
                hint: Some(format!(
                    "take the whole level: {} or {} states",
                    out.len(),
                    out.len() + kept.len()
                )),
            });
        }
        for (s2, v, value) in kept {
            out.push(SpinRoot {
                reference: record(&matrix, &dets, scale, h.core_energy, value, v)?,
                spin_squared: s2,
            });
        }
        first = last;
    }
    if out.len() < count {
        return Err(invalid(&format!(
            "the sector holds {} states of spin S = {spin}; {count} were asked for",
            out.len()
        )));
    }
    Ok(out)
}

/// Which eigenstate of a sector a reference is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Root {
    /// The lowest state of the sector, of whatever total spin: [`super::run`].
    #[default]
    Lowest,
    /// State `index` (from zero) of the `count` lowest states of the
    /// sector's own spin, `S = |N_α − N_β| / 2`: [`lowest_of_spin`] with
    /// `count`, so a degenerate level the `count` states end on is refused
    /// whichever index is asked for, as it is for a state average of
    /// `count` states.
    OfSpin {
        /// Which of the states, from zero.
        index: usize,
        /// How many of the lowest states of that spin `index` counts in.
        count: usize,
    },
}

/// The reference [`Root`] names, solved in `h`.
///
/// # Errors
/// As [`super::run`] for [`Root::Lowest`] and [`lowest_of_spin`] for
/// [`Root::OfSpin`], and [`qemicore_common::QError::InvalidInput`] for an
/// index at or above its count.
pub fn solve(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector, root: Root) -> Result<Reference> {
    match root {
        Root::Lowest => super::run(ctx, h, sector),
        Root::OfSpin { index, count } => {
            if index >= count {
                return Err(invalid(&format!(
                    "state {index} of {count}: the index counts from zero"
                )));
            }
            Ok(lowest_of_spin(ctx, h, sector, count)?
                .swap_remove(index)
                .reference)
        }
    }
}

/// [`solve`] by the solver `solver` names.
///
/// # Errors
/// As [`solve`], with [`super::lowest_with`] and [`lowest_of_spin_with`] in
/// place of their dense forms.
pub fn solve_with(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    root: Root,
    solver: Solver,
) -> Result<Reference> {
    match root {
        Root::Lowest => super::lowest_with(ctx, h, sector, solver),
        Root::OfSpin { index, count } => {
            if index >= count {
                return Err(invalid(&format!(
                    "state {index} of {count}: the index counts from zero"
                )));
            }
            Ok(lowest_of_spin_with(ctx, h, sector, count, solver)?
                .swap_remove(index)
                .reference)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dense::Matrix;

    #[test]
    fn the_lowest_root_is_the_single_root_solve_bit_for_bit() {
        let ctx = Ctx::new();
        let h = ActiveHamiltonian {
            one_body: Matrix::from_col_major(2, 2, vec![-1.1, 0.15, 0.15, -0.4]).unwrap(),
            two_body: {
                let mut g = vec![0.0; 16];
                let at = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
                for (p, q, r, s, v) in [
                    (0, 0, 0, 0, 0.65),
                    (1, 1, 1, 1, 0.68),
                    (0, 0, 1, 1, 0.64),
                    (0, 1, 0, 1, 0.18),
                    (0, 0, 0, 1, 0.05),
                    (0, 1, 1, 1, -0.03),
                ] {
                    for (a, b, c, d) in [
                        (p, q, r, s),
                        (q, p, r, s),
                        (p, q, s, r),
                        (q, p, s, r),
                        (r, s, p, q),
                        (s, r, p, q),
                        (r, s, q, p),
                        (s, r, q, p),
                    ] {
                        g[at(a, b, c, d)] = v;
                    }
                }
                g
            },
            core_energy: -3.0,
        };
        let sector = Sector { alpha: 1, beta: 1 };
        let single = super::super::run(&ctx, &h, sector).unwrap();
        let all = roots(&ctx, &h, sector, 4).unwrap();
        assert_eq!(single.energy.to_bits(), all[0].energy.to_bits());
        assert_eq!(single.coefficients, all[0].coefficients);
        for pair in all.windows(2) {
            assert!(pair[0].energy <= pair[1].energy);
        }
        for (i, a) in all.iter().enumerate() {
            for (j, b) in all.iter().enumerate() {
                let dot: f64 = a
                    .coefficients
                    .iter()
                    .zip(&b.coefficients)
                    .map(|(x, y)| x * y)
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-12);
            }
            assert!(a.residual_norm < 1e-10);
        }
        assert!(roots(&ctx, &h, sector, 0).is_err());
        assert!(roots(&ctx, &h, sector, 5).is_err());
    }

    /// Two copies of a two-orbital fragment that do not interact: active
    /// orbitals 0, 1 on one and 2, 3 on the other, so that many levels are
    /// degenerate and mix spins in whatever basis the eigensolver returns.
    fn two_fragments() -> ActiveHamiltonian {
        let m = 4;
        let mut one = Matrix::zeros(m, m);
        let mut two = vec![0.0; m.pow(4)];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
        for base in [0, 2] {
            one.set(base, base, -1.1);
            one.set(base + 1, base + 1, -0.4);
            one.set(base, base + 1, 0.15);
            one.set(base + 1, base, 0.15);
            for (p, q, r, s, v) in [
                (0, 0, 0, 0, 0.65),
                (1, 1, 1, 1, 0.68),
                (0, 0, 1, 1, 0.64),
                (0, 1, 0, 1, 0.18),
                (0, 0, 0, 1, 0.05),
                (0, 1, 1, 1, -0.03),
            ] {
                let (p, q, r, s) = (p + base, q + base, r + base, s + base);
                for (a, b, c, d) in [
                    (p, q, r, s),
                    (q, p, r, s),
                    (p, q, s, r),
                    (q, p, s, r),
                    (r, s, p, q),
                    (s, r, p, q),
                    (r, s, q, p),
                    (s, r, q, p),
                ] {
                    two[at(a, b, c, d)] = v;
                }
            }
        }
        ActiveHamiltonian {
            one_body: one,
            two_body: two,
            core_energy: -2.5,
        }
    }

    /// The energies of the states of spin exactly `S = M_S` in the sector
    /// `(alpha, beta)`: its spectrum less the spectrum of `M_S + 1`, where
    /// every multiplet of higher spin also has a component. Independent of
    /// any `S²` evaluation.
    fn energies_of_spin(ctx: &Ctx, h: &ActiveHamiltonian, sector: Sector) -> Vec<f64> {
        let n = h.one_body.rows();
        let all = |sector: Sector| -> Vec<f64> {
            match dimension(n, sector) {
                Ok(d) => roots(ctx, h, sector, d)
                    .unwrap()
                    .iter()
                    .map(|r| r.energy)
                    .collect(),
                Err(_) => Vec::new(),
            }
        };
        let mut higher = if sector.beta == 0 {
            Vec::new()
        } else {
            all(Sector {
                alpha: sector.alpha + 1,
                beta: sector.beta - 1,
            })
        };
        let mut out = Vec::new();
        for energy in all(sector) {
            if let Some(k) = higher.iter().position(|e| (e - energy).abs() < 1e-9) {
                higher.remove(k);
            } else {
                out.push(energy);
            }
        }
        assert!(higher.is_empty(), "a higher multiplet without a component");
        out
    }

    #[test]
    fn spin_roots_are_the_states_of_the_sectors_spin_and_refuse_to_cut_a_level() {
        let ctx = Ctx::new();
        let h = two_fragments();
        for sector in [Sector { alpha: 2, beta: 2 }, Sector { alpha: 3, beta: 1 }] {
            let spin = 0.5 * (sector.alpha - sector.beta) as f64;
            let target = spin * (spin + 1.0);
            let expected = energies_of_spin(&ctx, &h, sector);
            // 36 − 16 singlets and 16 − 1 triplets.
            assert_eq!(expected.len(), if sector.beta == 2 { 20 } else { 15 });
            let mut refused = 0;
            for count in 1..=expected.len() {
                let cuts =
                    count < expected.len() && expected[count] - expected[count - 1] <= DEGENERACY;
                match lowest_of_spin(&ctx, &h, sector, count) {
                    Ok(found) => {
                        assert!(!cuts, "{sector:?}: {count} states cut a level");
                        assert_eq!(found.len(), count);
                        for (k, root) in found.iter().enumerate() {
                            assert!((root.reference.energy - expected[k]).abs() < 1e-9);
                            assert!((root.spin_squared - target).abs() < 1e-9);
                            assert!(root.reference.residual_norm < 1e-9);
                            for other in &found[..k] {
                                let dot: f64 = root
                                    .reference
                                    .coefficients
                                    .iter()
                                    .zip(&other.reference.coefficients)
                                    .map(|(x, y)| x * y)
                                    .sum();
                                assert!(dot.abs() < 1e-9);
                            }
                        }
                    }
                    Err(error) => {
                        assert!(cuts, "{sector:?}: {count} states refused: {error}");
                        assert_eq!(error.code(), "UNSUPPORTED");
                        refused += 1;
                    }
                }
            }
            assert!(refused > 0, "the fragments must have a degenerate level");
            let beyond = lowest_of_spin(&ctx, &h, sector, expected.len() + 1).unwrap_err();
            assert_eq!(beyond.code(), "INVALID_INPUT");
        }
        assert!(lowest_of_spin(&ctx, &h, Sector { alpha: 2, beta: 2 }, 0).is_err());
    }
}
