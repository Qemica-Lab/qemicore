//! Complex active Hamiltonians from actual shared finite-basis providers.
//! Only the active tensor is materialized. Basis/interaction identity, linearity
//! and physical accuracy remain caller assertions; no realification is used.
use super::ActiveSpace;
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_scf::finite_basis::complex::Hamiltonian;
use qemicore_tensor::{complex::Complex as C, dense::Matrix, hermitian as h, mean_field};

/// Provider scratch beyond eight complex matrices and fixed overhead.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Additional transient provider bytes, isolated from solver/output funding.
    pub provider_workspace_bytes: u64,
}

/// Read-only, lifetime-funded complex active Hamiltonian.
/// No physical/model, frozen-core, active-space or roundoff bound is inferred.
#[derive(Debug)]
pub struct Projected {
    one_body: Matrix<C>,
    two_body: Vec<C>,
    core_energy: f64,
    constant: Energy,
    electrons: usize,
    _storage: Ctx,
}
impl Projected {
    /// Effective active one-body matrix, including the frozen-core potential.
    pub fn one_body(&self) -> &Matrix<C> {
        &self.one_body
    }
    /// Complex chemists' `(pq|rs)`, indexed `((p*m+q)*m+r)*m+s`.
    pub fn two_body(&self) -> &[C] {
        &self.two_body
    }
    /// Electronic frozen-core energy alone, in Hartree.
    pub fn core_energy(&self) -> f64 {
        self.core_energy
    }
    /// Total scalar offset: original supplied constant plus frozen-core energy.
    pub fn constant(&self) -> Energy {
        self.constant
    }
    /// Active electron count; no ground-state or automatic selection assertion.
    pub fn electrons(&self) -> usize {
        self.electrons
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "active.complex".into(),
        message: message.into(),
    }
}
fn rounded(n: Option<u64>) -> Result<u64> {
    n.and_then(|n| n.checked_add((1 << 20) - 1))
        .map(|n| (n >> 20) << 20)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("workspace overflow"))
}
/// Retained output charge, including a possibly empty active space.
///
/// # Errors
/// Refuses checked byte/address-space overflow.
pub fn output_bytes(m: usize) -> Result<u64> {
    rounded(
        (m as u64)
            .checked_pow(4)
            .and_then(|v| v.checked_add((m as u64).checked_mul(m as u64)?))
            .and_then(|v| v.checked_mul(16))
            .and_then(|v| v.checked_add(4096)),
    )
}
fn regions(n: usize, m: usize, settings: Settings) -> Result<[u64; 3]> {
    if m > n {
        return Err(invalid("active dimension exceeds basis"));
    }
    let matrix = qemicore_tensor::operator::matrix_bytes::<C>(n)?;
    let eigen = h::eigh_workspace_bytes(n)?;
    Ok([
        output_bytes(m)?,
        rounded(matrix.checked_mul(32).and_then(|v| v.checked_add(eigen)))?,
        rounded(
            matrix
                .checked_mul(8)
                .and_then(|v| v.checked_add(4096))
                .and_then(|v| v.checked_add(settings.provider_workspace_bytes)),
        )?,
    ])
}
/// Simultaneous output/solver/provider charge, with independent MiB regions.
/// Input and provider-owned storage are additional. Retained context clones
/// keep their own parent charge; returning output does not retain solver scratch.
///
/// # Errors
/// Refuses empty input basis, invalid dimensions and size overflow.
pub fn workspace_bytes(n: usize, m: usize, settings: Settings) -> Result<u64> {
    regions(n, m, settings)?
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("workspace overflow"))
}

/// Project supplied complex operators, folding a doubly occupied frozen core.
/// Requires a finite metric-orthonormal frame and ascending disjoint indices.
/// Uses `m²` Hermitian Coulomb probes and at most one core G build; no AO n⁴
/// tensor is constructed. The provider must represent a fixed linear interaction.
///
/// # Errors
/// Refuses invalid matrices, metric/frame/space, provider outputs, tensor symmetry,
/// nonfinite arithmetic, insufficient memory or cancellation, with no partial result.
pub fn run(
    ctx: &Ctx,
    ham: Hamiltonian<'_>,
    c: &Matrix<C>,
    space: &ActiveSpace,
    settings: Settings,
) -> Result<Projected> {
    ctx.check_cancelled()?;
    let n = ham.overlap.rows();
    let m = space.active.len();
    if n == 0
        || c.rows() != n
        || c.cols() == 0
        || c.cols() > n
        || ham.core.rows() != n
        || !ham.constant.as_hartree().is_finite()
        || space.electrons > m.saturating_mul(2)
    {
        return Err(invalid(
            "invalid complex projection dimensions or electron count",
        ));
    }
    for indices in [&space.core, &space.active] {
        if indices.iter().any(|&i| i >= c.cols()) || indices.windows(2).any(|v| v[0] >= v[1]) {
            return Err(invalid("indices must be ascending and in range"));
        }
    }
    if space
        .core
        .iter()
        .any(|i| space.active.binary_search(i).is_ok())
    {
        return Err(invalid("core and active indices overlap"));
    }
    h::validate(ctx, ham.overlap)?;
    h::validate(ctx, ham.core)?;
    ctx.memory().check(workspace_bytes(n, m, settings)?)?;
    let [output, solver, provider] = regions(n, m, settings)?;
    let storage = ctx.child("active/complex/output").reserve_memory(output)?;
    let work = ctx.child("active/complex/solver").reserve_memory(solver)?;
    let provider = ctx
        .child("active/complex/provider")
        .reserve_memory(provider)?;
    let (values, _) = h::eigh(&work, ham.overlap)?;
    let scale = values.iter().fold(1_f64, |s, v| s.max(v.abs()));
    if values.iter().any(|&v| v < -1e-12 * scale) {
        return Err(invalid("positive semidefinite metric required"));
    }
    let metric = h::congruence(&work, ham.overlap, c)?;
    for j in 0..metric.cols() {
        for i in 0..metric.rows() {
            let z = metric.get(i, j) - C::real(f64::from(i == j));
            if z.re.hypot(z.im) > 1e-8 {
                return Err(invalid("metric-orthonormal frame required"));
            }
        }
    }
    let (effective, core_energy) = fold_core(&work, &provider, ham, c, &space.core)?;
    let active = columns(&work, c, &space.active)?;
    let one_body = h::congruence(&work, &effective, &active)?;
    let two_body = transform(&work, &provider, ham, &active)?;
    mean_field::validate_complex_integrals(&work, m, &two_body)?;
    let constant = ham.constant.as_hartree() + core_energy;
    if !constant.is_finite() {
        return Err(invalid("nonfinite scalar offset"));
    }
    ctx.check_cancelled()?;
    Ok(Projected {
        one_body,
        two_body,
        core_energy,
        constant: Energy::hartree(constant),
        electrons: space.electrons,
        _storage: storage,
    })
}
fn columns(ctx: &Ctx, c: &Matrix<C>, indices: &[usize]) -> Result<Matrix<C>> {
    let mut out = Matrix::zeros(c.rows(), indices.len());
    for (j, &old) in indices.iter().enumerate() {
        ctx.check_cancelled()?;
        for i in 0..c.rows() {
            out.set(i, j, c.get(i, old));
        }
    }
    Ok(out)
}
fn checked(ctx: &Ctx, a: &Matrix<C>, n: usize) -> Result<()> {
    if a.rows() != n {
        return Err(invalid("provider matrix dimension mismatch"));
    }
    h::validate(ctx, a)
}
fn fold_core(
    ctx: &Ctx,
    provider: &Ctx,
    ham: Hamiltonian<'_>,
    c: &Matrix<C>,
    core: &[usize],
) -> Result<(Matrix<C>, f64)> {
    if core.is_empty() {
        return Ok((ham.core.clone(), 0.));
    }
    let n = c.rows();
    let mut p = Matrix::zeros(n, n);
    for j in 0..n {
        ctx.check_cancelled()?;
        for i in 0..=j {
            let mut z = C::ZERO;
            for &o in core {
                z += (c.get(i, o) * c.get(j, o).conj()).scale(2.);
            }
            if i == j {
                z.im = 0.;
            }
            p.set(i, j, z);
            p.set(j, i, z.conj());
        }
    }
    h::validate(ctx, &p)?;
    let g = ham.interaction.build_g(provider, &p)?;
    checked(ctx, &g, n)?;
    let mut effective = Matrix::zeros(n, n);
    let mut energy = 0.;
    for j in 0..n {
        ctx.check_cancelled()?;
        for i in 0..n {
            effective.set(i, j, ham.core.get(i, j) + g.get(i, j));
            energy += (p.get(i, j) * (ham.core.get(j, i) + g.get(j, i).scale(0.5))).re;
        }
    }
    h::validate(ctx, &effective)?;
    if !energy.is_finite() {
        return Err(invalid("nonfinite core energy"));
    }
    Ok((effective, energy))
}
fn transform(ctx: &Ctx, provider: &Ctx, ham: Hamiltonian<'_>, c: &Matrix<C>) -> Result<Vec<C>> {
    let (n, m) = (c.rows(), c.cols());
    let mut out = vec![C::ZERO; m.pow(4)];
    let mut real = Matrix::zeros(n, n);
    let mut imag = Matrix::zeros(n, n);
    for r in 0..m {
        for s in r..m {
            for j in 0..n {
                ctx.check_cancelled()?;
                for i in 0..=j {
                    let a = c.get(i, s) * c.get(j, r).conj();
                    let b = c.get(i, r) * c.get(j, s).conj();
                    let mut x = (a + b).scale(0.5);
                    let mut y = (-C::I * (a - b)).scale(0.5);
                    if i == j {
                        x.im = 0.;
                        y.im = 0.;
                    }
                    real.set(i, j, x);
                    real.set(j, i, x.conj());
                    imag.set(i, j, y);
                    imag.set(j, i, y.conj());
                }
            }
            h::validate(ctx, &real)?;
            h::validate(ctx, &imag)?;
            let jr = ham.interaction.build_j(provider, &real)?;
            checked(ctx, &jr, n)?;
            let br = h::congruence(ctx, &jr, c)?;
            let bi = if r == s {
                Matrix::zeros(m, m)
            } else {
                let ji = ham.interaction.build_j(provider, &imag)?;
                checked(ctx, &ji, n)?;
                h::congruence(ctx, &ji, c)?
            };
            for p in 0..m {
                for q in 0..m {
                    out[((p * m + q) * m + r) * m + s] = br.get(p, q) + C::I * bi.get(p, q);
                    out[((p * m + q) * m + s) * m + r] = br.get(p, q) - C::I * bi.get(p, q);
                }
            }
        }
    }
    Ok(out)
}
