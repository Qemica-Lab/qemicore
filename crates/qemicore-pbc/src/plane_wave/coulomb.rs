//! Uniform-background Coulomb model interaction in the native Gamma basis.
//!
//! With `phi_p = exp(i G_p.r)/sqrt(V)` and the shared mean-field convention
//! `(pq|rs) = integral phi_p* phi_q v phi_r* phi_s`, products of plane waves
//! are plane waves, so the periodic kernel conserves momentum:
//! `(pq|rs) = 4 pi / (V |Q|²)` when `Q = G_p - G_q = G_s - G_r` is nonzero and
//! zero otherwise. Hence `J_pq = v(G_p - G_q) sum_r P_{r+Q,r}` and
//! `K_pq = sum_{r != p} v(G_p - G_r) P_{r,s}` with `G_s = G_q - (G_p - G_r)`,
//! every sum restricted to modes inside the basis.
//!
//! The `Q = 0` term is excluded, which is a uniform neutralising background
//! and nothing else. No Madelung or self-image constant, exchange finite-size
//! correction, ion, pseudopotential, shifted k point or spinor is included.
//! This is a model interaction that lets a plane-wave state pass through the
//! shared two-electron interface. It is NOT a periodic electronic engine, and
//! no job dispatches it. The Hamiltonian is the homogeneous-electron-gas form
//! of Babbush et al., Phys. Rev. X 8, 011044 (2018), without its ionic term.
//!
//! Every output element is one serial sum in ascending function order, so
//! results do not depend on the thread count. Returned matrices follow the
//! shared admission-only policy; the tables stay reserved until drop. The
//! Fourier scratch of a Coulomb build is admitted with its matrices and held as
//! a [`Reservation`] for that build, which the budget charges from one MiB up.

use super::PlaneWaves;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
};
use qemicore_tensor::{
    basis::Basis,
    complex::Complex,
    dense::Matrix,
    mean_field::{SpinPair, TwoElectron},
    workspace::Reservation,
};

const MAX_FUNCTIONS: usize = 512;
const ABSENT: u32 = u32::MAX;
const MIB: u64 = 1 << 20;
const CONVENTION: &str = "(pq|rs)=4pi/(V|Q|^2),Q=Gp-Gq=Gs-Gr;Q=0 excluded (uniform neutralising \
                          background);no Madelung/self-image constant;no exchange finite-size \
                          correction;no ions, pseudopotential, k shift or spinors";

/// Fixed linear Coulomb/exchange map of one borrowed Gamma plane-wave basis.
/// Holds the pair-difference index, the mode shift table and the kernel values;
/// no four-index array is ever formed. Signed density differences are valid
/// inputs. See the module documentation for everything this model leaves out.
#[derive(Debug)]
pub struct Coulomb<'a> {
    basis: &'a PlaneWaves<'a>,
    /// Index of the distinct difference `G_p - G_q`, row-major in `(p, q)`.
    pair: Vec<u32>,
    /// Function index of `G_r + Q_d`, or `ABSENT`, row-major in `(d, r)`.
    shift: Vec<u32>,
    /// `4 pi / (V |Q_d|²)` in Hartree; exactly zero for the excluded `Q = 0`.
    kernel: Vec<f64>,
    _memory: Reservation<'a>,
}

/// Build the uniform-background Coulomb provider of a Gamma plane-wave basis.
/// Distinct difference vectors are found by sorting, and shifted modes by
/// binary search over the sorted modes; no hashing is involved.
///
/// # Errors
/// Refuses more than 512 functions, an unrepresentable kernel value, memory
/// exhaustion and cancellation. No partial provider is returned.
///
/// ```
/// use qemicore_common::{ctx::Ctx, units::{Energy, Length}};
/// use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
/// use qemicore_tensor::{basis::Basis, complex::Complex, dense::Matrix, mean_field::TwoElectron};
/// # fn main() -> qemicore_common::Result<()> {
/// let ctx = Ctx::new();
/// let cell = Lattice::new([[4.,0.,0.], [0.,4.,0.], [0.,0.,4.]]
///     .map(|v| v.map(Length::bohr)))?;
/// let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(1.3))?;
/// let coulomb = waves.coulomb(&ctx)?;
/// // One electron in the constant mode: a uniform density has no Hartree
/// // potential, and its exchange hole lowers every other mode.
/// let zero = waves.modes().iter().position(|m| *m == [0, 0, 0]).unwrap();
/// let x = waves.modes().iter().position(|m| *m == [1, 0, 0]).unwrap();
/// let mut density = Matrix::zeros(waves.dimension(), waves.dimension());
/// density.set(zero, zero, Complex::ONE);
/// let (j, k) = coulomb.build_jk(&ctx, &density)?;
/// assert!(j.as_slice().iter().all(|z| *z == Complex::ZERO));
/// assert!((k.get(x, x).re - 1. / (std::f64::consts::PI * 4.)).abs() < 1e-14);
/// # Ok(())
/// # }
/// ```
pub fn run<'a>(ctx: &'a Ctx, basis: &'a PlaneWaves<'a>) -> Result<Coulomb<'a>> {
    ctx.check_cancelled()?;
    let n = basis.dimension();
    if n > MAX_FUNCTIONS {
        return Err(unsupported("more than 512 basis functions"));
    }
    let modes = basis.modes();
    // Transient: every ordered difference (three i64) and the sorted mode order.
    let scratch = Reservation::new(ctx, class(bytes(&[(n * n, 24), (n, 8)])?))?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by_key(|&i| modes[i]);
    let mut distinct = Vec::with_capacity(n * n);
    for (p, a) in modes.iter().enumerate() {
        if p.is_multiple_of(64) {
            ctx.check_cancelled()?;
        }
        distinct.extend(modes.iter().map(|b| combine(*a, *b, -1)));
    }
    distinct.sort_unstable();
    distinct.dedup();
    let count = distinct.len();
    let memory = Reservation::new(
        ctx,
        class(bytes(&[(n * n, 4), (count * n, 4), (count, 8)])?),
    )?;

    let reciprocal = basis.lattice.reciprocal_vectors();
    let volume = basis.volume_bohr3();
    let mut kernel = Vec::with_capacity(count);
    for (d, m) in distinct.iter().enumerate() {
        if d.is_multiple_of(1024) {
            ctx.check_cancelled()?;
        }
        if *m == [0; 3] {
            kernel.push(0.);
            continue;
        }
        let q: [f64; 3] = std::array::from_fn(|a| {
            (m[0] as f64 * reciprocal[0][a] + m[1] as f64 * reciprocal[1][a])
                + m[2] as f64 * reciprocal[2][a]
        });
        let squared = (q[0] * q[0] + q[1] * q[1]) + q[2] * q[2];
        let value = 4. * std::f64::consts::PI / (volume * squared);
        if !(squared > 0. && value.is_finite() && value > 0.) {
            return Err(numeric("unrepresentable Coulomb kernel value"));
        }
        kernel.push(value);
    }

    let mut pair = Vec::with_capacity(n * n);
    for (p, a) in modes.iter().enumerate() {
        if p.is_multiple_of(64) {
            ctx.check_cancelled()?;
        }
        for b in modes {
            let d = distinct
                .binary_search(&combine(*a, *b, -1))
                .map_err(|_| internal("pair difference is missing from its own table"))?;
            pair.push(index(d)?);
        }
    }
    let mut shift = Vec::with_capacity(count * n);
    for (d, m) in distinct.iter().enumerate() {
        if d.is_multiple_of(64) {
            ctx.check_cancelled()?;
        }
        for g in modes {
            let target = combine(*g, *m, 1);
            shift.push(match order.binary_search_by_key(&target, |&i| modes[i]) {
                Ok(position) => index(order[position])?,
                Err(_) => ABSENT,
            });
        }
    }
    drop(scratch);
    ctx.check_cancelled()?;
    Ok(Coulomb {
        basis,
        pair,
        shift,
        kernel,
        _memory: memory,
    })
}

impl Coulomb<'_> {
    /// Number of ordered basis functions, equal to the borrowed basis dimension.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.basis.dimension()
    }

    /// Provider identity: the basis identity and the complete interaction
    /// convention, including the excluded `Q = 0` term and every omission.
    ///
    /// # Errors
    /// Propagates the basis hash's memory and cancellation refusals.
    pub fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        content_hash(
            &(self.basis.content_hash(ctx)?.to_hex(), CONVENTION),
            "plane-wave-coulomb/0.1",
        )
    }

    /// Transient scratch of one Coulomb build beyond its returned matrices:
    /// one complex Fourier sum per distinct difference vector, held for the
    /// build and released on return. The general exchange map has none.
    /// Callers that fund a provider region add this to its matrix allowance.
    #[must_use]
    pub fn workspace_bytes(&self) -> u64 {
        self.kernel.len() as u64 * 16
    }

    fn validate(&self, ctx: &Ctx, density: &Matrix<Complex>, hermitian: bool) -> Result<()> {
        ctx.check_cancelled()?;
        let n = self.dimension();
        if density.rows() != n || density.cols() != n {
            return Err(invalid("density must match the plane-wave dimension"));
        }
        for j in 0..n {
            ctx.check_cancelled()?;
            for i in 0..n {
                let z = density.get(i, j);
                if !(z.re.is_finite() && z.im.is_finite()) {
                    return Err(invalid("density must be finite"));
                }
                if hermitian && i <= j && z != density.get(j, i).conj() {
                    return Err(invalid("density must be exactly Hermitian"));
                }
            }
        }
        Ok(())
    }

    /// Admission for `matrices` returned complex matrices and optional scratch.
    fn admit(&self, ctx: &Ctx, matrices: usize, scratch: bool) -> Result<()> {
        let n = self.dimension();
        let scratch = if scratch { self.kernel.len() } else { 0 };
        ctx.memory()
            .check(bytes(&[(matrices * n * n, 16), (scratch, 16)])?)
    }

    /// `rho_d = sum_r P_{r+Q_d,r}` for every distinct difference, `r` ascending.
    /// The sums are scratch in a scope the build controls, so they come with
    /// the reservation that covers them; the caller keeps both for the build.
    fn fourier<'c>(
        &self,
        ctx: &'c Ctx,
        density: &Matrix<Complex>,
    ) -> Result<(Vec<Complex>, Reservation<'c>)> {
        let n = self.dimension();
        let memory = Reservation::new(ctx, self.workspace_bytes())?;
        let mut out = Vec::with_capacity(self.kernel.len());
        for (d, row) in self.shift.chunks_exact(n).enumerate() {
            if d.is_multiple_of(64) {
                ctx.check_cancelled()?;
            }
            let mut total = Complex::ZERO;
            for (r, &s) in row.iter().enumerate() {
                if s != ABSENT {
                    total += density.get(s as usize, r);
                }
            }
            out.push(total);
        }
        Ok((out, memory))
    }

    fn coulomb_element(&self, rho: &[Complex], p: usize, q: usize) -> Complex {
        if p == q {
            return Complex::ZERO;
        }
        let d = self.pair[p * self.dimension() + q] as usize;
        rho[d].scale(self.kernel[d])
    }

    /// `K_pq = sum_{r != p} v(G_p - G_r) P_{r,s}`, `G_s = G_q + (G_r - G_p)`.
    /// The kernel is even, so the `G_r - G_p` entry serves both lookups.
    fn exchange_element(&self, density: &Matrix<Complex>, p: usize, q: usize) -> Complex {
        let n = self.dimension();
        let mut total = Complex::ZERO;
        for r in 0..n {
            if r == p {
                continue;
            }
            let d = self.pair[r * n + p] as usize;
            let s = self.shift[d * n + q];
            if s != ABSENT {
                total += density.get(r, s as usize).scale(self.kernel[d]);
            }
        }
        total
    }

    /// Fill one triangle and conjugate it, so the result is exactly Hermitian.
    fn hermitian(
        &self,
        ctx: &Ctx,
        element: impl Fn(usize, usize) -> Complex,
    ) -> Result<Matrix<Complex>> {
        let n = self.dimension();
        let mut out = Matrix::zeros(n, n);
        for q in 0..n {
            ctx.check_cancelled()?;
            for p in 0..=q {
                let z = finite(element(p, q))?;
                if p == q {
                    out.set(p, p, Complex::real(z.re));
                } else {
                    out.set(p, q, z);
                    out.set(q, p, z.conj());
                }
            }
        }
        ctx.check_cancelled()?;
        Ok(out)
    }

    fn jk(
        &self,
        ctx: &Ctx,
        density: &Matrix<Complex>,
    ) -> Result<(Matrix<Complex>, Matrix<Complex>)> {
        let (rho, _scratch) = self.fourier(ctx, density)?;
        Ok((
            self.hermitian(ctx, |p, q| self.coulomb_element(&rho, p, q))?,
            self.hermitian(ctx, |p, q| self.exchange_element(density, p, q))?,
        ))
    }
}

impl TwoElectron for Coulomb<'_> {
    type Value = Complex;

    fn supports_density_differences(&self) -> bool {
        true
    }

    fn build_g(&self, ctx: &Ctx, density: &Matrix<Complex>) -> Result<Matrix<Complex>> {
        self.validate(ctx, density, true)?;
        self.admit(ctx, 1, true)?;
        let (rho, _scratch) = self.fourier(ctx, density)?;
        self.hermitian(ctx, |p, q| {
            self.coulomb_element(&rho, p, q) + self.exchange_element(density, p, q).scale(-0.5)
        })
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<Complex>) -> Result<Matrix<Complex>> {
        self.validate(ctx, density, true)?;
        self.admit(ctx, 1, true)?;
        let (rho, _scratch) = self.fourier(ctx, density)?;
        self.hermitian(ctx, |p, q| self.coulomb_element(&rho, p, q))
    }

    fn build_jk(
        &self,
        ctx: &Ctx,
        density: &Matrix<Complex>,
    ) -> Result<(Matrix<Complex>, Matrix<Complex>)> {
        self.validate(ctx, density, true)?;
        self.admit(ctx, 2, true)?;
        self.jk(ctx, density)
    }

    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<Complex>,
        beta: &Matrix<Complex>,
    ) -> Result<SpinPair<Complex>> {
        self.validate(ctx, alpha, true)?;
        self.validate(ctx, beta, true)?;
        self.admit(ctx, 4, true)?;
        let (ja, ka) = self.jk(ctx, alpha)?;
        let (jb, kb) = self.jk(ctx, beta)?;
        Ok((ja, ka, jb, kb))
    }

    fn build_exchange_general(
        &self,
        ctx: &Ctx,
        density: &Matrix<Complex>,
    ) -> Result<Matrix<Complex>> {
        self.validate(ctx, density, false)?;
        self.admit(ctx, 1, false)?;
        let n = self.dimension();
        let mut out = Matrix::zeros(n, n);
        for q in 0..n {
            ctx.check_cancelled()?;
            for p in 0..n {
                out.set(p, q, finite(self.exchange_element(density, p, q))?);
            }
        }
        ctx.check_cancelled()?;
        Ok(out)
    }
}

/// `a + sign * b` on integer modes, which are bounded by the FFT box.
fn combine(a: [i64; 3], b: [i64; 3], sign: i64) -> [i64; 3] {
    std::array::from_fn(|i| a[i] + sign * b[i])
}

fn index(value: usize) -> Result<u32> {
    u32::try_from(value)
        .ok()
        .filter(|&v| v != ABSENT)
        .ok_or_else(|| internal("table index does not fit its storage"))
}

/// Checked byte count of `(elements, size)` regions.
fn bytes(regions: &[(usize, usize)]) -> Result<u64> {
    regions
        .iter()
        .try_fold(0_usize, |total, &(count, size)| {
            total.checked_add(count.checked_mul(size)?)
        })
        .filter(|&total| isize::try_from(total).is_ok())
        .map(|total| total as u64)
        .ok_or_else(|| unsupported("table byte count overflow"))
}

/// Fixed MiB classes, never below the accounting threshold.
fn class(bytes: u64) -> u64 {
    bytes.max(1).div_ceil(MIB) * MIB
}

fn finite(z: Complex) -> Result<Complex> {
    if z.re.is_finite() && z.im.is_finite() {
        Ok(z)
    } else {
        Err(numeric("nonfinite Coulomb or exchange matrix element"))
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.plane_wave.coulomb".into(),
        message: message.into(),
    }
}

fn unsupported(message: &str) -> QError {
    QError::Unsupported {
        what: format!("plane-wave uniform-background Coulomb model: {message}"),
        hint: Some("reduce the cutoff or cell size; no matrix-free provider exists yet".into()),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "plane-wave Coulomb model".into(),
        message: message.into(),
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "plane_wave::coulomb".into(),
        message: message.into(),
    }
}
