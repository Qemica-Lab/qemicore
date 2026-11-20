//! Fock-space exact diagonalisation for spin-½ fermions with a real symmetric
//! one-body matrix and on-site Hubbard interactions: the engine under
//! [`crate::ed`] and [`crate::kanamori`].
//!
//! # Conventions
//!
//! A basis state of a sector `(N↑, N↓)` is a pair of bit strings, orbital `p`
//! at bit `p`. Fermionic order puts every spin-up orbital before every
//! spin-down one, each in increasing `p`, so a spin-down operator carries the
//! sign `(−1)^{N↑}` of passing the whole up string, and a same-spin hop
//! `c†_i c_j` carries `(−1)` to the number of occupied orbitals passed. The
//! index of `(up, down)` in a sector is `a·n↓ + b`, with `a` and `b` the
//! positions of the strings among the strings of their popcount in
//! increasing order. The Hamiltonian is
//! `Σ_{ijσ} h_ij c†_iσ c_jσ + Σ_i U_i n_i↑ n_i↓` and is applied on the fly
//! from per-spin hop tables, never stored.
//!
//! # Inter-orbital interactions
//!
//! A sector may carry the inter-orbital part of the Kanamori interaction
//! ([`Multiorbital`], used by [`crate::kanamori`]): orbitals are grouped into
//! sites of `per_site` consecutive orbitals, and within each site
//!
//! ```text
//! U′ Σ_{a≠b} n_a↑ n_b↓ + (U′ − J) Σ_{a<b,σ} n_aσ n_bσ
//!   − J Σ_{a≠b} c†_a↑ c_a↓ c†_b↓ c_b↑ + J Σ_{a≠b} c†_a↑ c†_a↓ c_b↓ c_b↑
//! ```
//!
//! is added to `H` (the last two, spin flip and pair hopping, only when
//! asked for). Every term conserves `N↑` and `N↓`, so the sectors are the
//! same. The diagonal part is counted from the popcounts of each site's
//! strings; the spin-flip and pair-hopping terms are not products of an
//! up-string and a down-string operator, so they are applied by acting with
//! the four ladder operators on the joint string `up | down << n` (the
//! fermionic order of this module) and locating the result by binary search
//! in both string lists. Each of the two term sets is Hermitian and real, so
//! `y_i += Σ_j H_ij x_j` is gathered from the terms applied to `|i⟩`.
//!
//! # Lanczos
//!
//! Every Krylov run here is fully reorthogonalised, twice per step, against
//! every vector it has made and against every vector it is told to deflate,
//! so that a run carried to the dimension of the space is exact to
//! rounding. The lowest eigenpair of the tridiagonal matrix is found by
//! Sturm bisection and inverse iteration; a run stops when the residual norm
//! `‖Hψ − Eψ‖ = β_m |y_m|` is at most [`RESIDUAL_TOLERANCE`] times
//! `max(1, |E|)`, when the space is exhausted, or when the next vector would
//! vanish. A run that reaches [`MAX_KRYLOV`] steps unconverged is refused,
//! never returned.
//!
//! A single-vector Krylov space cannot see the multiplicity of an
//! eigenvalue, so a degenerate ground state is collected by deflation: the
//! next run starts orthogonal to the states already found and stays there,
//! and its lowest eigenvalue is the next one of the sector.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, workspace::Reservation};

use crate::linear::{invalid, numeric};

/// Largest Krylov space a run builds.
pub(crate) const MAX_KRYLOV: usize = 600;

/// Residual tolerance of a ground-state run, relative to `max(1, |E|)`.
pub(crate) const RESIDUAL_TOLERANCE: f64 = 1e-10;

/// A Lanczos run ends when the next vector's norm falls below this fraction
/// of the scale of the operator: the Krylov space is then invariant.
const BREAKDOWN: f64 = 1e-12;

/// Most orbitals a Fock space here may have.
pub(crate) const MAX_ORBITALS: usize = 16;

/// The operator: `h` row-major `n × n`, symmetric, and `U_i` per orbital.
#[derive(Debug, Clone)]
pub(crate) struct Operator {
    pub(crate) orbitals: usize,
    pub(crate) one_body: Vec<f64>,
    pub(crate) hubbard: Vec<f64>,
}

impl Operator {
    /// Largest absolute matrix element, a scale for tolerances.
    pub(crate) fn scale(&self) -> f64 {
        self.one_body
            .iter()
            .chain(&self.hubbard)
            .fold(0.0_f64, |m, x| m.max(x.abs()))
            .max(1.0)
    }
}

/// The inter-orbital Kanamori interaction on sites of `per_site`
/// consecutive orbitals (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Multiorbital {
    /// Orbitals per site; the orbital count must be a multiple of it.
    pub(crate) per_site: usize,
    /// Inter-orbital density–density interaction `U′`.
    pub(crate) u_prime: f64,
    /// Hund's exchange `J`.
    pub(crate) j: f64,
    /// Whether the spin-flip and pair-hopping terms are included (the full
    /// Kanamori form) or left out (density–density only).
    pub(crate) exchange_terms: bool,
}

/// `c†_m` (`create`) or `c_m` on the joint string `state`: the new string and
/// whether the sign is negative, or `None` when the result vanishes.
fn act(state: u64, mode: usize, create: bool) -> Option<(u64, bool)> {
    let occupied = state >> mode & 1 == 1;
    if occupied == create {
        return None;
    }
    let passed = (state & ((1_u64 << mode) - 1)).count_ones();
    Some((state ^ (1_u64 << mode), passed % 2 == 1))
}

/// Apply the ladder operators `ops`, rightmost first, to the joint string.
fn act_all(state: u64, ops: &[(usize, bool)]) -> Option<(u64, bool)> {
    let mut current = state;
    let mut negative = false;
    for &(mode, create) in ops.iter().rev() {
        let (next, sign) = act(current, mode, create)?;
        current = next;
        negative ^= sign;
    }
    Some((current, negative))
}

/// The strings of one spin with a fixed popcount, and their hop table.
#[derive(Debug, Clone)]
pub(crate) struct Spin {
    pub(crate) configs: Vec<u32>,
    diagonal: Vec<f64>,
    offsets: Vec<usize>,
    targets: Vec<u32>,
    amplitudes: Vec<f64>,
}

fn below(config: u32, p: usize) -> u32 {
    (config & ((1_u32 << p) - 1)).count_ones()
}

fn strings(orbitals: usize, count: usize) -> Vec<u32> {
    if count > orbitals {
        return Vec::new();
    }
    if count == 0 {
        return vec![0];
    }
    // Gosper's hack: the next larger integer with the same popcount.
    let mut out = Vec::new();
    let mut c: u64 = (1_u64 << count) - 1;
    let limit = 1_u64 << orbitals;
    while c < limit {
        out.push(u32::try_from(c).unwrap_or(u32::MAX));
        let low = c & c.wrapping_neg();
        let ripple = c + low;
        c = (((ripple ^ c) >> 2) / low) | ripple;
    }
    out
}

impl Spin {
    pub(crate) fn new(op: &Operator, count: usize) -> Self {
        let n = op.orbitals;
        let configs = strings(n, count);
        let mut diagonal = Vec::with_capacity(configs.len());
        let mut offsets = Vec::with_capacity(configs.len() + 1);
        let mut targets = Vec::new();
        let mut amplitudes = Vec::new();
        offsets.push(0);
        for &c in &configs {
            let mut d = 0.0;
            for p in 0..n {
                if c >> p & 1 == 1 {
                    d += op.one_body[p * n + p];
                }
            }
            diagonal.push(d);
            for j in 0..n {
                if c >> j & 1 == 0 {
                    continue;
                }
                let s1 = below(c, j);
                let removed = c ^ (1 << j);
                for i in 0..n {
                    let h = op.one_body[i * n + j];
                    if i == j || h == 0.0 || removed >> i & 1 == 1 {
                        continue;
                    }
                    let s2 = below(removed, i);
                    let target = removed | (1 << i);
                    let sign = if (s1 + s2).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    let position = configs.binary_search(&target).unwrap_or(0);
                    targets.push(u32::try_from(position).unwrap_or(u32::MAX));
                    amplitudes.push(sign * h);
                }
            }
            offsets.push(targets.len());
        }
        Self {
            configs,
            diagonal,
            offsets,
            targets,
            amplitudes,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.configs.len()
    }

    pub(crate) fn position(&self, config: u32) -> Option<usize> {
        self.configs.binary_search(&config).ok()
    }

    fn hops(&self) -> usize {
        self.targets.len()
    }
}

/// A sector `(N↑, N↓)` of an operator.
#[derive(Debug, Clone)]
pub(crate) struct Sector {
    pub(crate) up_count: usize,
    pub(crate) down_count: usize,
    pub(crate) up: Spin,
    pub(crate) down: Spin,
    hubbard: Vec<f64>,
    orbitals: usize,
    multiorbital: Option<Multiorbital>,
}

impl Sector {
    pub(crate) fn new(op: &Operator, up_count: usize, down_count: usize) -> Self {
        Self {
            up_count,
            down_count,
            up: Spin::new(op, up_count),
            down: Spin::new(op, down_count),
            hubbard: op.hubbard.clone(),
            orbitals: op.orbitals,
            multiorbital: None,
        }
    }

    /// The sector with the inter-orbital interaction `multiorbital` added;
    /// `None` gives exactly [`Sector::new`].
    pub(crate) fn with_multiorbital(
        op: &Operator,
        up_count: usize,
        down_count: usize,
        multiorbital: Option<Multiorbital>,
    ) -> Self {
        let mut sector = Self::new(op, up_count, down_count);
        sector.multiorbital = multiorbital;
        sector
    }

    pub(crate) fn dimension(&self) -> usize {
        self.up.len() * self.down.len()
    }

    /// Nonzero off-diagonal elements of `H` in this sector.
    pub(crate) fn nonzeros(&self) -> usize {
        let mut count = self.up.hops() * self.down.len() + self.down.hops() * self.up.len();
        if let Some(m) = self.multiorbital
            && m.exchange_terms
        {
            for &cu in &self.up.configs {
                for &cd in &self.down.configs {
                    self.exchange_terms(m, cu, cd, |_, _| count += 1);
                }
            }
        }
        count
    }

    /// The diagonal inter-orbital energy of the configuration `(up, down)`.
    fn multiorbital_diagonal(&self, m: Multiorbital, up: u32, down: u32) -> f64 {
        let low = (1_u32 << m.per_site) - 1;
        let mut e = 0.0;
        for site in 0..self.orbitals / m.per_site {
            let mask = low << (site * m.per_site);
            let nu = (up & mask).count_ones();
            let nd = (down & mask).count_ones();
            let opposite = nu * nd - (up & down & mask).count_ones();
            let same = nu * nu.saturating_sub(1) / 2 + nd * nd.saturating_sub(1) / 2;
            e += m.u_prime * f64::from(opposite) + (m.u_prime - m.j) * f64::from(same);
        }
        e
    }

    /// Every spin-flip and pair-hopping term applied to `|up, down⟩`: calls
    /// `visit(index, amplitude)` with the sector index of each nonzero result.
    fn exchange_terms(
        &self,
        m: Multiorbital,
        up: u32,
        down: u32,
        mut visit: impl FnMut(usize, f64),
    ) {
        let n = self.orbitals;
        let nd = self.down.len();
        let state = u64::from(up) | u64::from(down) << n;
        let low = (1_u64 << n) - 1;
        let both = up & down;
        for site in 0..n / m.per_site {
            let first = site * m.per_site;
            for a in first..first + m.per_site {
                for b in first..first + m.per_site {
                    if a == b {
                        continue;
                    }
                    // −J c†_a↑ c_a↓ c†_b↓ c_b↑: needs b↑ and a↓ occupied, a↑ and b↓ empty.
                    let flip = up >> b & 1 == 1
                        && up >> a & 1 == 0
                        && down >> a & 1 == 1
                        && down >> b & 1 == 0;
                    // +J c†_a↑ c†_a↓ c_b↓ c_b↑: needs b doubly occupied and a empty.
                    let pair = both >> b & 1 == 1 && (up | down) >> a & 1 == 0;
                    let terms: [(bool, f64, [(usize, bool); 4]); 2] = [
                        (
                            flip,
                            -m.j,
                            [(a, true), (n + a, false), (n + b, true), (b, false)],
                        ),
                        (
                            pair,
                            m.j,
                            [(a, true), (n + a, true), (n + b, false), (b, false)],
                        ),
                    ];
                    for (allowed, coupling, ops) in terms {
                        if !allowed {
                            continue;
                        }
                        let Some((result, negative)) = act_all(state, &ops) else {
                            continue;
                        };
                        let up2 = u32::try_from(result & low).unwrap_or(u32::MAX);
                        let down2 = u32::try_from(result >> n).unwrap_or(u32::MAX);
                        if let (Some(ta), Some(tb)) =
                            (self.up.position(up2), self.down.position(down2))
                        {
                            visit(ta * nd + tb, if negative { -coupling } else { coupling });
                        }
                    }
                }
            }
        }
    }

    fn interaction(&self, up: u32, down: u32) -> f64 {
        let both = up & down;
        if both == 0 {
            return 0.0;
        }
        let mut e = 0.0;
        for (p, u) in self.hubbard.iter().enumerate() {
            if both >> p & 1 == 1 {
                e += u;
            }
        }
        e
    }

    /// `y = H x`.
    pub(crate) fn apply(&self, x: &[f64], y: &mut [f64]) {
        let nd = self.down.len();
        for a in 0..self.up.len() {
            let cu = self.up.configs[a];
            let du = self.up.diagonal[a];
            for b in 0..nd {
                let index = a * nd + b;
                let cd = self.down.configs[b];
                let mut total = (du + self.down.diagonal[b] + self.interaction(cu, cd)) * x[index];
                for h in self.up.offsets[a]..self.up.offsets[a + 1] {
                    total += self.up.amplitudes[h] * x[self.up.targets[h] as usize * nd + b];
                }
                for h in self.down.offsets[b]..self.down.offsets[b + 1] {
                    total += self.down.amplitudes[h] * x[a * nd + self.down.targets[h] as usize];
                }
                y[index] = total;
            }
        }
        if let Some(m) = self.multiorbital {
            self.apply_multiorbital(m, x, y);
        }
    }

    /// `y += H_inter x` for the inter-orbital part.
    fn apply_multiorbital(&self, m: Multiorbital, x: &[f64], y: &mut [f64]) {
        let nd = self.down.len();
        for a in 0..self.up.len() {
            let cu = self.up.configs[a];
            for b in 0..nd {
                let index = a * nd + b;
                let cd = self.down.configs[b];
                let mut total = self.multiorbital_diagonal(m, cu, cd) * x[index];
                if m.exchange_terms {
                    self.exchange_terms(m, cu, cd, |target, amplitude| {
                        total += amplitude * x[target];
                    });
                }
                y[index] += total;
            }
        }
    }

    /// `⟨ψ|H|ψ⟩` of this sector's operator.
    pub(crate) fn expectation(&self, psi: &[f64]) -> f64 {
        let mut y = vec![0.0; psi.len()];
        self.apply(psi, &mut y);
        dot(psi, &y)
    }

    /// `⟨ψ| n_p↑ n_p↓ |ψ⟩` for a normalised `ψ`.
    pub(crate) fn double_occupancy(&self, psi: &[f64], p: usize) -> f64 {
        let nd = self.down.len();
        let mut total = 0.0;
        for a in 0..self.up.len() {
            if self.up.configs[a] >> p & 1 == 0 {
                continue;
            }
            for b in 0..nd {
                if self.down.configs[b] >> p & 1 == 1 {
                    total += psi[a * nd + b] * psi[a * nd + b];
                }
            }
        }
        total
    }

    /// `c†_pσ |ψ⟩` in the sector with one more electron of spin `σ`
    /// (`up = true` for ↑), or `c_pσ |ψ⟩` with one fewer when `create` is
    /// false. `target` must be that sector.
    pub(crate) fn ladder(
        &self,
        psi: &[f64],
        p: usize,
        up: bool,
        create: bool,
        target: &Sector,
    ) -> Vec<f64> {
        let mut out = vec![0.0; target.dimension()];
        let nd = self.down.len();
        let tnd = target.down.len();
        for a in 0..self.up.len() {
            let cu = self.up.configs[a];
            for b in 0..nd {
                let amplitude = psi[a * nd + b];
                if amplitude == 0.0 {
                    continue;
                }
                let cd = self.down.configs[b];
                let (string, passed) = if up {
                    (cu, below(cu, p))
                } else {
                    (cd, u32::try_from(self.up_count).unwrap_or(0) + below(cd, p))
                };
                let occupied = string >> p & 1 == 1;
                if occupied == create {
                    continue;
                }
                let flipped = string ^ (1 << p);
                let sign = if passed.is_multiple_of(2) { 1.0 } else { -1.0 };
                let index = if up {
                    target.up.position(flipped).map(|ta| ta * tnd + b)
                } else {
                    target.down.position(flipped).map(|tb| a * tnd + tb)
                };
                if let Some(index) = index {
                    out[index] += sign * amplitude;
                }
            }
        }
        out
    }
}

/// Counters a Krylov run accumulates.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Work {
    pub(crate) matvecs: u64,
    pub(crate) runs: u64,
    pub(crate) largest_dimension: u64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |s, (x, y)| s + x * y)
}

fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * xi;
    }
}

fn orthogonalise(w: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for v in basis {
            let c = dot(v, w);
            axpy(-c, v, w);
        }
    }
}

/// Orthogonalise against the deflated states and the Krylov basis together,
/// twice. Removing the deflated components only once, before the basis
/// pass, lets the basis vectors' own rounding-level deflated components
/// return into `w`, and they compound from step to step (seen growing by a
/// factor of about five per step on a 16-state sector, to `1e-4` at the
/// last step). With nothing deflated this is exactly
/// `orthogonalise(w, basis)`.
fn orthogonalise_both(w: &mut [f64], deflate: &[Vec<f64>], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for v in deflate.iter().chain(basis) {
            let c = dot(v, w);
            axpy(-c, v, w);
        }
    }
}

/// A deterministic start vector, the same for the same `(salt, dimension)`.
pub(crate) fn start_vector(dimension: usize, salt: u64) -> Vec<f64> {
    (0..dimension as u64)
        .map(|k| {
            let mut z = salt
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(k.wrapping_mul(0xD1B5_4A32_D192_ED03))
                .wrapping_add(0x2545_F491_4F6C_DD1D);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
        })
        .collect()
}

/// Number of eigenvalues of the tridiagonal `(α, β)` strictly below `x`.
fn sturm(alpha: &[f64], beta: &[f64], x: f64) -> usize {
    let mut count = 0;
    let mut d = 1.0;
    for (k, a) in alpha.iter().enumerate() {
        let off = if k == 0 {
            0.0
        } else {
            beta[k - 1] * beta[k - 1]
        };
        d = a - x - if k == 0 { 0.0 } else { off / d };
        if d == 0.0 {
            d = -f64::EPSILON * (a.abs() + x.abs()).max(f64::MIN_POSITIVE);
        }
        if d < 0.0 {
            count += 1;
        }
    }
    count
}

/// The lowest eigenvalue of the tridiagonal matrix by bisection.
fn lowest_tridiagonal(alpha: &[f64], beta: &[f64]) -> f64 {
    let m = alpha.len();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for k in 0..m {
        let r = if k > 0 { beta[k - 1].abs() } else { 0.0 }
            + if k + 1 < m { beta[k].abs() } else { 0.0 };
        lo = lo.min(alpha[k] - r);
        hi = hi.max(alpha[k] + r);
    }
    let scale = lo.abs().max(hi.abs()).max(f64::MIN_POSITIVE);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if hi - lo <= 4.0 * f64::EPSILON * scale || mid <= lo || mid >= hi {
            break;
        }
        if sturm(alpha, beta, mid) >= 1 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Solve the tridiagonal system `(sub, diag, sup) x = b` in place in `b`, by
/// Gaussian elimination with partial pivoting (the scheme of LAPACK's
/// `dgtsv`). A zero pivot is replaced by a tiny one: the solver serves
/// inverse iteration, where the matrix is singular to rounding by design.
fn tridiagonal_solve(sub: &mut [f64], diag: &mut [f64], sup: &mut [f64], b: &mut [f64]) {
    let n = diag.len();
    let tiny = f64::EPSILON * diag.iter().fold(f64::MIN_POSITIVE, |m, x| m.max(x.abs()));
    let mut second = vec![0.0; n];
    for i in 0..n.saturating_sub(1) {
        if diag[i].abs() >= sub[i].abs() {
            if diag[i] == 0.0 {
                diag[i] = tiny;
            }
            let fact = sub[i] / diag[i];
            diag[i + 1] -= fact * sup[i];
            b[i + 1] -= fact * b[i];
        } else {
            let fact = diag[i] / sub[i];
            diag[i] = sub[i];
            let temp = diag[i + 1];
            diag[i + 1] = sup[i] - fact * temp;
            if i + 2 < n {
                second[i] = sup[i + 1];
                sup[i + 1] = -fact * second[i];
            }
            sup[i] = temp;
            let tb = b[i];
            b[i] = b[i + 1];
            b[i + 1] = tb - fact * b[i + 1];
        }
    }
    if diag[n - 1] == 0.0 {
        diag[n - 1] = tiny;
    }
    b[n - 1] /= diag[n - 1];
    if n > 1 {
        b[n - 2] = (b[n - 2] - sup[n - 2] * b[n - 1]) / diag[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        b[i] = (b[i] - sup[i] * b[i + 1] - second[i] * b[i + 2]) / diag[i];
    }
}

/// The normalised eigenvector of the tridiagonal matrix at eigenvalue
/// `theta`, by two steps of inverse iteration.
fn tridiagonal_vector(alpha: &[f64], beta: &[f64], theta: f64) -> Vec<f64> {
    let m = alpha.len();
    if m == 1 {
        return vec![1.0];
    }
    let mut y = vec![1.0; m];
    for _ in 0..3 {
        let mut sub = beta[..m - 1].to_vec();
        let mut sup = beta[..m - 1].to_vec();
        let mut diag: Vec<f64> = alpha.iter().map(|a| a - theta).collect();
        tridiagonal_solve(&mut sub, &mut diag, &mut sup, &mut y);
        let norm = dot(&y, &y).sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return vec![f64::NAN; m];
        }
        for v in &mut y {
            *v /= norm;
        }
    }
    // A canonical sign: the first component of largest magnitude positive.
    let pivot = y.iter().copied().fold(
        0.0_f64,
        |best, v| if v.abs() > best.abs() { v } else { best },
    );
    if pivot < 0.0 {
        for v in &mut y {
            *v = -*v;
        }
    }
    y
}

/// One lowest eigenpair.
#[derive(Debug, Clone)]
pub(crate) struct Eigenpair {
    pub(crate) value: f64,
    pub(crate) vector: Vec<f64>,
    pub(crate) residual: f64,
}

fn krylov_bytes(dimension: usize, vectors: usize) -> Result<u64> {
    u64::try_from(dimension)
        .ok()
        .and_then(|d| d.checked_mul(u64::try_from(vectors + 3).ok()?))
        .and_then(|e| e.checked_mul(8))
        .ok_or_else(|| invalid("fock.dimension", "Krylov storage overflows u64"))
}

/// The lowest eigenpair of the sector's `H` restricted to the orthogonal
/// complement of `deflate` (exact eigenvectors), or `None` when that
/// complement is empty.
pub(crate) fn lowest(
    ctx: &Ctx,
    sector: &Sector,
    deflate: &[Vec<f64>],
    salt: u64,
    scale: f64,
    work: &mut Work,
) -> Result<Option<Eigenpair>> {
    let dim = sector.dimension();
    if dim <= deflate.len() {
        return Ok(None);
    }
    let steps = dim.saturating_sub(deflate.len()).min(MAX_KRYLOV);
    let _reservation = Reservation::new(ctx, krylov_bytes(dim, steps)?)?;
    let mut v = start_vector(dim, salt);
    orthogonalise(&mut v, deflate);
    let norm = dot(&v, &v).sqrt();
    if norm <= BREAKDOWN {
        return Err(numeric(
            "fock.lanczos",
            "the start vector lies in the deflated space",
        ));
    }
    for x in &mut v {
        *x /= norm;
    }
    work.runs += 1;
    work.largest_dimension = work.largest_dimension.max(dim as u64);
    let mut basis: Vec<Vec<f64>> = vec![v];
    let mut alpha = Vec::new();
    let mut beta: Vec<f64> = Vec::new();
    let mut w = vec![0.0; dim];
    loop {
        ctx.check_cancelled()?;
        let j = basis.len() - 1;
        sector.apply(&basis[j], &mut w);
        work.matvecs += 1;
        let a = dot(&basis[j], &w);
        alpha.push(a);
        orthogonalise_both(&mut w, deflate, &basis);
        let b = dot(&w, &w).sqrt();
        let theta = lowest_tridiagonal(&alpha, &beta);
        let y = tridiagonal_vector(&alpha, &beta, theta);
        let last = y[y.len() - 1];
        let residual = b * last.abs();
        let exhausted = basis.len() >= steps || b <= BREAKDOWN * scale;
        if residual <= RESIDUAL_TOLERANCE * theta.abs().max(1.0) || exhausted {
            if residual > RESIDUAL_TOLERANCE * theta.abs().max(1.0) && b > BREAKDOWN * scale {
                return Err(numeric(
                    "fock.lanczos",
                    format!(
                        "no convergence in {} steps (residual {residual:e})",
                        basis.len()
                    ),
                ));
            }
            let mut vector = vec![0.0; dim];
            for (coefficient, v) in y.iter().zip(&basis) {
                axpy(*coefficient, v, &mut vector);
            }
            orthogonalise(&mut vector, deflate);
            let n = dot(&vector, &vector).sqrt();
            if !(n.is_finite() && n > 0.5) {
                return Err(numeric("fock.lanczos", "Ritz vector lost its norm"));
            }
            for x in &mut vector {
                *x /= n;
            }
            return Ok(Some(Eigenpair {
                value: theta,
                vector,
                residual,
            }));
        }
        beta.push(b);
        let next: Vec<f64> = w.iter().map(|x| x / b).collect();
        basis.push(next);
    }
}

/// Every eigenstate of the sector with energy below `ceiling`, in
/// ascending order, collected by deflation. At most `limit` are collected;
/// more is refused.
pub(crate) fn below_ceiling(
    ctx: &Ctx,
    sector: &Sector,
    first: Eigenpair,
    ceiling: f64,
    limit: usize,
    scale: f64,
    work: &mut Work,
) -> Result<Vec<Eigenpair>> {
    let mut found = vec![first];
    let mut salt = 1;
    loop {
        let deflate: Vec<Vec<f64>> = found.iter().map(|e| e.vector.clone()).collect();
        let Some(next) = lowest(ctx, sector, &deflate, salt, scale, work)? else {
            return Ok(found);
        };
        if next.value >= ceiling {
            return Ok(found);
        }
        if found.len() >= limit {
            return Err(numeric(
                "fock.degeneracy",
                format!("more than {limit} degenerate ground states in one sector"),
            ));
        }
        found.push(next);
        salt += 1;
    }
}

/// The ground manifold over a set of sectors: every eigenstate, in every
/// listed sector, within `tolerance` of the lowest energy found in any of
/// them, with its sector. At most `limit` states in all.
pub(crate) fn ground_manifold(
    ctx: &Ctx,
    op: &Operator,
    sectors: &[(usize, usize)],
    tolerance: f64,
    limit: usize,
    work: &mut Work,
) -> Result<(f64, Vec<(Sector, Vec<Eigenpair>)>)> {
    let built = sectors
        .iter()
        .map(|&(up, down)| Sector::new(op, up, down))
        .collect();
    ground_manifold_of(ctx, built, op.scale(), tolerance, limit, work)
}

/// [`ground_manifold`] over sectors already built, with the energy `scale`
/// that sets the breakdown threshold.
pub(crate) fn ground_manifold_of(
    ctx: &Ctx,
    sectors: Vec<Sector>,
    scale: f64,
    tolerance: f64,
    limit: usize,
    work: &mut Work,
) -> Result<(f64, Vec<(Sector, Vec<Eigenpair>)>)> {
    let mut lowest_by_sector = Vec::with_capacity(sectors.len());
    for sector in sectors {
        if let Some(pair) = lowest(ctx, &sector, &[], 0, scale, work)? {
            lowest_by_sector.push((sector, pair));
        }
    }
    let minimum = lowest_by_sector
        .iter()
        .fold(f64::INFINITY, |m, (_, p)| m.min(p.value));
    if !minimum.is_finite() {
        return Err(numeric("fock.ground", "no sector produced a ground state"));
    }
    let ceiling = minimum + tolerance;
    let mut manifold = Vec::new();
    let mut count = 0;
    for (sector, pair) in lowest_by_sector {
        if pair.value >= ceiling {
            continue;
        }
        let states = below_ceiling(ctx, &sector, pair, ceiling, limit, scale, work)?;
        count += states.len();
        if count > limit {
            return Err(numeric(
                "fock.degeneracy",
                format!("more than {limit} degenerate ground states"),
            ));
        }
        manifold.push((sector, states));
    }
    Ok((minimum, manifold))
}

/// `1 / z` for a complex `z`.
pub(crate) fn inverse(z: Complex) -> Complex {
    let d = z.norm_sqr();
    Complex::new(z.re / d, -z.im / d)
}

/// Check that the operator fits this engine.
pub(crate) fn check(op: &Operator) -> Result<()> {
    if op.orbitals == 0 || op.orbitals > MAX_ORBITALS {
        return Err(invalid(
            "fock.orbitals",
            format!(
                "1 to {MAX_ORBITALS} orbitals are supported, got {}",
                op.orbitals
            ),
        ));
    }
    let n = op.orbitals;
    if op.one_body.len() != n * n || op.hubbard.len() != n {
        return Err(invalid("fock.operator", "matrix shapes do not match"));
    }
    if op
        .one_body
        .iter()
        .chain(&op.hubbard)
        .any(|x| !x.is_finite())
    {
        return Err(invalid("fock.operator", "matrix elements must be finite"));
    }
    for i in 0..n {
        for j in 0..i {
            let (a, b) = (op.one_body[i * n + j], op.one_body[j * n + i]);
            if (a - b).abs() > 1e-14 * a.abs().max(b.abs()).max(1.0) {
                return Err(invalid(
                    "fock.operator",
                    "the one-body matrix must be symmetric",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_inter_orbital_sector_matrix_is_symmetric() {
        // Two sites of two orbitals with hoppings, every sector: H_ij = H_ji.
        let n = 4;
        let mut one_body = vec![0.0; n * n];
        for (i, j, t) in [(0, 2, -1.0), (1, 3, -0.7), (0, 3, -0.2), (0, 1, -0.15)] {
            one_body[i * n + j] = t;
            one_body[j * n + i] = t;
        }
        let op = Operator {
            orbitals: n,
            one_body,
            hubbard: vec![3.0; n],
        };
        let m = Multiorbital {
            per_site: 2,
            u_prime: 1.9,
            j: 0.45,
            exchange_terms: true,
        };
        for up in 0..=n {
            for down in 0..=n {
                let sector = Sector::with_multiorbital(&op, up, down, Some(m));
                let d = sector.dimension();
                let mut columns = Vec::with_capacity(d);
                for k in 0..d {
                    let mut e = vec![0.0; d];
                    e[k] = 1.0;
                    let mut y = vec![0.0; d];
                    sector.apply(&e, &mut y);
                    columns.push(y);
                }
                for (i, row) in columns.iter().enumerate() {
                    for (k, column) in columns.iter().enumerate() {
                        assert!(
                            (column[i] - row[k]).abs() < 1e-14,
                            "({up}, {down}) {i} {k}: {} vs {}",
                            column[i],
                            row[k]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gosper_enumerates_every_string_in_order() {
        let s = strings(5, 2);
        assert_eq!(s.len(), 10);
        assert!(s.windows(2).all(|w| w[0] < w[1]));
        assert!(s.iter().all(|c| c.count_ones() == 2 && *c < 32));
        assert_eq!(strings(3, 0), vec![0]);
        assert!(strings(2, 3).is_empty());
    }

    #[test]
    fn the_pivoted_tridiagonal_solver_inverts_a_matrix_needing_pivots() {
        // [[0, 1, 0], [2, 1, 1], [0, 3, 1]] x = b, with x = (1, 2, 3).
        let mut sub = vec![2.0, 3.0];
        let mut diag = vec![0.0, 1.0, 1.0];
        let mut sup = vec![1.0, 1.0];
        let mut b = vec![2.0, 2.0 + 2.0 + 3.0, 6.0 + 3.0];
        tridiagonal_solve(&mut sub, &mut diag, &mut sup, &mut b);
        for (x, e) in b.iter().zip([1.0, 2.0, 3.0]) {
            assert!((x - e).abs() < 1e-13, "{b:?}");
        }
    }

    #[test]
    fn bisection_finds_the_lowest_eigenvalue_of_a_path_graph() {
        // The path of m sites with unit hopping: −2 cos(π/(m+1)).
        let m = 7;
        let alpha = vec![0.0; m];
        let beta = vec![-1.0; m - 1];
        let lowest = lowest_tridiagonal(&alpha, &beta);
        let exact = -2.0 * (std::f64::consts::PI / (m as f64 + 1.0)).cos();
        assert!((lowest - exact).abs() < 1e-14);
        let y = tridiagonal_vector(&alpha, &beta, lowest);
        for (k, v) in y.iter().enumerate() {
            let e = (std::f64::consts::PI * (k as f64 + 1.0) / (m as f64 + 1.0)).sin()
                * (2.0 / (m as f64 + 1.0)).sqrt();
            assert!((v - e).abs() < 1e-12);
        }
    }
}
