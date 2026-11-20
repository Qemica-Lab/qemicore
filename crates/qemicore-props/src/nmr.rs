//! NMR shielding tensors of a closed-shell reference, with London orbitals
//! (GIAO) or a common gauge origin.
//!
//! The shielding `σ_kl = ∂²E/∂B_k∂m_l` of nucleus `N` (field index first,
//! moment index second) is a diamagnetic expectation value plus a
//! paramagnetic term from the orbitals' first-order response to the field:
//!
//! ```text
//! σ^dia_kl  = ½ Σ_μν D_μν Δ^N_kl[μν]
//! σ^para_kl = 2 Σ_μν D^{B_k}_νμ P^N_l[μν],   D^{B_k} = 2 C U^k C_occᵀ
//! σ = α² (σ^dia + σ^para) × 10⁶ ppm
//! ```
//!
//! `D` is the total density, `Δ^N` the diamagnetic operator and `P^N` the
//! paramagnetic spin–orbit operator of [`qemicore_ints::magnetic`] in the
//! chosen gauge, and `U^k` (molecular orbitals × occupied) the imaginary part
//! of the first-order orbital coefficients. They solve the coupled-perturbed
//! equations for a purely imaginary perturbation (Hessian `A − B`):
//!
//! ```text
//! U_ij = −½ S^B_ij                                         (occupied block)
//! (ε_a − ε_i) U_ai + V(U)_ai = −(F^B_ai − ε_i S^B_ai)       (virtual block)
//! V(U) = Cᵀ [−½ c K(D¹)] C_occ,   D¹ = 2 C U C_occᵀ − (…)ᵀ
//! ```
//!
//! with `c` the exact-exchange fraction (one for Hartree–Fock). An imaginary
//! density has no real part, so it has no Coulomb response and — for LDA and
//! GGA functionals, which depend on the density alone — no
//! exchange-correlation kernel either: pure-functional Kohn–Sham shieldings
//! are uncoupled, and hybrids are coupled through their exact exchange
//! only. (PySCF's `pyscf/prop/nmr/rks.py` says the same thing in code: its
//! `solve_mo1` runs the coupled solve only when `is_hybrid_xc` holds.) The
//! perturbations are
//!
//! - **London orbitals** ([`Gauge::London`]): `F^B = h^B + J^B − ½ c K^B`,
//!   from [`qemicore_ints::magnetic::london_core_hamiltonian`] and
//!   [`qemicore_ints::magnetic::london_fock`], and `S^B` from
//!   [`qemicore_ints::magnetic::london_overlap`]. A Kohn–Sham reference adds
//!   `V^B`, the London derivative of its exchange-correlation matrix on the
//!   grid it was converged with
//!   ([`qemicore_dft::xc::XcIntegrator::london_potential`]; [`run_kohn_sham`]).
//!   The closed-shell first-order density and its gradient vanish, so only
//!   the London phases of the orbital products move. The result is
//!   independent of the gauge origin by construction; a test moves the
//!   molecule and checks.
//! - **A common origin** `O` ([`Gauge::Common`]): `F^B = −½ L_O`, `S^B = 0`.
//!   Origin-dependent in any finite basis.
//!
//! The equations, the occupied-block choice and the factors are those of
//! PySCF's `pyscf.prop.nmr.rhf` and `rks` (properties extension, read for this
//! module); the integrals and the solver are this engine's own.
//!
//! # The solver
//!
//! One preconditioned conjugate-gradient solve per field direction on the
//! virtual–occupied block, the preconditioner the orbital-energy differences.
//! `A − B` is symmetric and, at a stable closed-shell reference, positive
//! definite; a solve that stalls is refused. Uncoupled mode
//! ([`Settings::coupled`] false) drops `V` — PySCF's `cphf=False`, kept as a
//! check and as the exact answer for pure functionals.
//!
//! # What is not here
//!
//! - **GIAO Kohn–Sham without the functional.** [`run`] has no grid, so it
//!   refuses London orbitals with a Kohn–Sham reference by name and points at
//!   [`run_kohn_sham`]; common-origin Kohn–Sham needs no grid and runs in
//!   either.
//! - **Meta-GGA, range-separated and nonlocal-correlation functionals**: the
//!   current-density dependence of `τ`, the attenuated exchange and the VV10
//!   kernel are not representable in [`Hamiltonian`], and the London XC
//!   matrix refuses them by name.
//! - **Open shells** (UHF/ROHF shieldings), **fitted London integrals**
//!   (a fitted [`Repulsion`] is refused with London orbitals), relativistic
//!   and solvent corrections, and spin–spin couplings.
//! - **Chemical shifts**: `δ = σ_ref − σ` needs a reference compound's
//!   shielding at the same level, which is the caller's to compute.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
pub use qemicore_dft::xc::XcIntegrator;
use qemicore_ints::Repulsion;
pub use qemicore_ints::magnetic::Gauge;
use qemicore_ints::magnetic::{self};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use crate::spectroscopy::{FINE_STRUCTURE, Principal, PropertyBudget, principal};

/// Relative residual at which a response solve is converged.
pub const TOLERANCE: f64 = 1e-9;

/// Conjugate-gradient iterations allowed per field direction.
pub const MAX_ITERATIONS: usize = 200;

/// Parts per million per unit of `α² σ`.
pub const PPM: f64 = 1e6;

/// The electronic Hamiltonian of the reference, as the response sees it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Hamiltonian {
    /// Restricted Hartree–Fock: exact exchange, fraction one.
    HartreeFock,
    /// Restricted Kohn–Sham with an LDA or GGA functional and a global
    /// exact-exchange fraction (zero for a pure functional).
    KohnSham {
        /// The exact-exchange fraction `c`.
        exact_exchange: f64,
    },
}

/// The converged closed-shell reference.
#[derive(Debug, Clone, Copy)]
pub struct ClosedShell<'a> {
    /// Orbital coefficients, `n_basis × n_mo`, occupied columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Orbital energies, one per column.
    pub orbital_energies: &'a [f64],
    /// Doubly occupied orbital count.
    pub n_occupied: usize,
    /// The two-electron integrals the reference was built on.
    pub eri: &'a Repulsion,
    /// The Hamiltonian the reference was converged with.
    pub hamiltonian: Hamiltonian,
}

/// How to solve, and in which gauge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// London orbitals (the default) or a common origin.
    pub gauge: Gauge,
    /// Solve the coupled equations (the default); `false` drops the
    /// two-electron response.
    pub coupled: bool,
    /// Relative residual of the response solve.
    pub tolerance: f64,
    /// Iterations per field direction.
    pub max_iterations: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gauge: Gauge::London,
            coupled: true,
            tolerance: TOLERANCE,
            max_iterations: MAX_ITERATIONS,
        }
    }
}

/// The gauge a result was computed in.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GaugeRecord {
    /// London orbitals (GIAO).
    London,
    /// One common origin, in Bohr.
    Common {
        /// The origin.
        origin_bohr: [f64; 3],
    },
}

/// The shielding tensor of one nucleus, in ppm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NuclearShielding {
    /// Index into the molecule's atoms.
    pub atom: usize,
    /// `σ_kl`, field index `k` (row), nuclear-moment index `l` (column).
    pub tensor_ppm: [[f64; 3]; 3],
    /// The diamagnetic part.
    pub diamagnetic_ppm: [[f64; 3]; 3],
    /// The paramagnetic part.
    pub paramagnetic_ppm: [[f64; 3]; 3],
    /// Isotropic shielding, principal values and anisotropy.
    pub principal_ppm: Principal,
}

/// NMR shielding tensors of the requested nuclei.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shieldings {
    /// The gauge.
    pub gauge: GaugeRecord,
    /// Whether the response was coupled.
    pub coupled: bool,
    /// One entry per requested atom, in request order.
    pub nuclei: Vec<NuclearShielding>,
    /// Conjugate-gradient iterations per field direction (zero uncoupled).
    pub iterations: [usize; 3],
    /// Largest relative residual a solve finished on.
    pub residual: f64,
    /// Error budget, in ppm.
    pub errors: PropertyBudget,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// `Σ_ij a[j,i] b[i,j] = tr(a b)`.
fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            acc += a.get(j, i) * b.get(i, j);
        }
    }
    acc
}

fn scaled(m: &Matrix<f64>, factor: f64) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for j in 0..m.cols() {
        for i in 0..m.rows() {
            out.set(i, j, factor * m.get(i, j));
        }
    }
    out
}

fn columns(m: &Matrix<f64>, count: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), count);
    for j in 0..count {
        for i in 0..m.rows() {
            out.set(i, j, m.get(i, j));
        }
    }
    out
}

/// The orbitals, energies and the response kernel of one solve.
struct Problem<'a> {
    c: &'a Matrix<f64>,
    c_occ: Matrix<f64>,
    c_t: Matrix<f64>,
    energies: &'a [f64],
    n_occ: usize,
    eri: &'a Repulsion,
    exchange: f64,
}

impl Problem<'_> {
    fn n_mo(&self) -> usize {
        self.c.cols()
    }

    /// `V(x) = Cᵀ [−½ c K(D¹)] C_occ`, `D¹ = 2 C x C_occᵀ − transpose`.
    fn response(&self, ctx: &Ctx, x: &Matrix<f64>) -> Result<Matrix<f64>> {
        let half = self.c.matmul(x)?.matmul(&self.c_occ.transpose())?;
        let n = half.rows();
        let mut d1 = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                d1.set(i, j, 2.0 * (half.get(i, j) - half.get(j, i)));
            }
        }
        let k = self.eri.build_exchange_antisymmetric(ctx, &d1)?;
        let v = self.c_t.matmul(&k)?.matmul(&self.c_occ)?;
        Ok(scaled(&v, -0.5 * self.exchange))
    }

    /// `(Δε + V) u` on the virtual block, `u` stored as a full `n_mo × n_occ`
    /// matrix with a zero occupied block.
    fn hessian(&self, ctx: &Ctx, u: &Matrix<f64>) -> Result<Matrix<f64>> {
        let mut out = self.response(ctx, u)?;
        for i in 0..self.n_occ {
            for a in 0..self.n_mo() {
                if a < self.n_occ {
                    out.set(a, i, 0.0);
                } else {
                    let gap = self.energies[a] - self.energies[i];
                    out.set(a, i, out.get(a, i) + gap * u.get(a, i));
                }
            }
        }
        Ok(out)
    }
}

fn dot(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    crate::spectroscopy::contract(a, b)
}

/// Solve `(Δε + V) u = rhs` on the virtual block by preconditioned conjugate
/// gradients from the uncoupled guess; returns `(u, iterations, residual)`.
fn conjugate_gradient(
    ctx: &Ctx,
    problem: &Problem<'_>,
    rhs: &Matrix<f64>,
    settings: &Settings,
) -> Result<(Matrix<f64>, usize, f64)> {
    let (m, no) = (problem.n_mo(), problem.n_occ);
    let precondition = |r: &Matrix<f64>| {
        let mut z = Matrix::zeros(m, no);
        for i in 0..no {
            for a in no..m {
                z.set(
                    a,
                    i,
                    r.get(a, i) / (problem.energies[a] - problem.energies[i]),
                );
            }
        }
        z
    };
    let norm_b = dot(rhs, rhs).sqrt();
    let mut u = precondition(rhs);
    if norm_b == 0.0 {
        return Ok((u, 0, 0.0));
    }
    let au = problem.hessian(ctx, &u)?;
    let mut r = rhs.axpy(-1.0, &au)?;
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for iteration in 0..=settings.max_iterations {
        let residual = dot(&r, &r).sqrt() / norm_b;
        if residual <= settings.tolerance {
            return Ok((u, iteration, residual));
        }
        if iteration == settings.max_iterations {
            break;
        }
        ctx.check_cancelled()?;
        let ap = problem.hessian(ctx, &p)?;
        let curvature = dot(&p, &ap);
        if curvature.is_nan() || curvature <= 0.0 {
            return Err(QError::Numeric {
                operation: "nmr.response".into(),
                message: format!(
                    "the imaginary orbital Hessian has non-positive curvature {curvature:e}: \
                     the reference is not a stable closed-shell minimum"
                ),
            });
        }
        let step = rz / curvature;
        u = u.axpy(step, &p)?;
        r = r.axpy(-step, &ap)?;
        z = precondition(&r);
        let rz_next = dot(&r, &z);
        let beta = rz_next / rz;
        rz = rz_next;
        p = z.axpy(beta, &p)?;
    }
    Err(QError::Numeric {
        operation: "nmr.response".into(),
        message: format!(
            "the response solve did not reach a relative residual of {:e} in {} iterations",
            settings.tolerance, settings.max_iterations
        ),
    })
}

/// NMR shielding tensors of the atoms `atoms` for a closed-shell reference.
///
/// # Errors
/// [`QError::InvalidInput`] for an inconsistent reference (shapes, orbital
/// counts, non-finite values), an atom out of range or repeated, a
/// non-positive tolerance or an exact-exchange fraction outside `[0, 1]`;
/// [`QError::Unsupported`] for London orbitals with a Kohn–Sham reference
/// (which [`run_kohn_sham`] computes) or a fitted [`Repulsion`];
/// [`QError::Numeric`] for a response solve that stalls or meets negative
/// curvature; integral errors and cancellation.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &ClosedShell<'_>,
    atoms: &[usize],
    settings: &Settings,
) -> Result<Shieldings> {
    shieldings(ctx, mol, basis, reference, None, atoms, settings)
}

/// NMR shielding tensors of a closed-shell Kohn–Sham reference, with the
/// functional on the grid the reference was converged with — what London
/// orbitals need for the field derivative of the exchange-correlation
/// matrix. LDA and GGA functionals and global hybrids; with a common origin
/// the functional is only checked and the result is [`run`]'s.
///
/// # Errors
/// As [`run`], except that GIAO Kohn–Sham is computed;
/// [`QError::InvalidInput`] for a Hartree–Fock reference, an exact-exchange
/// fraction that is not the functional's, or a grid built on another basis;
/// [`QError::Unsupported`] for a meta-GGA, a range-separated hybrid or
/// nonlocal correlation, named, in either gauge.
pub fn run_kohn_sham(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &ClosedShell<'_>,
    functional: &XcIntegrator,
    atoms: &[usize],
    settings: &Settings,
) -> Result<Shieldings> {
    match reference.hamiltonian {
        Hamiltonian::HartreeFock => Err(invalid(
            "nmr.hamiltonian",
            "a Hartree-Fock reference has no functional; call nmr::run".into(),
        )),
        Hamiltonian::KohnSham { exact_exchange } => {
            // Before any integral, and before the fraction (a range-separated
            // hybrid's is NaN): a meta-GGA, a range-separated hybrid or
            // nonlocal correlation is refused by name.
            functional.admit_london()?;
            #[allow(clippy::float_cmp)] // The same number, carried two ways.
            if exact_exchange != functional.exact_exchange() {
                return Err(invalid(
                    "nmr.exact_exchange",
                    format!(
                        "{exact_exchange} is not the exact-exchange fraction {} of {}",
                        functional.exact_exchange(),
                        functional.name()
                    ),
                ));
            }
            shieldings(
                ctx,
                mol,
                basis,
                reference,
                Some(functional),
                atoms,
                settings,
            )
        }
    }
}

#[allow(clippy::too_many_lines)]
fn shieldings(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &ClosedShell<'_>,
    functional: Option<&XcIntegrator>,
    atoms: &[usize],
    settings: &Settings,
) -> Result<Shieldings> {
    ctx.check_cancelled()?;
    let n = basis.n_functions();
    let c = reference.coefficients;
    let (n_mo, n_occ) = (c.cols(), reference.n_occupied);
    if c.rows() != n || !c.all_finite() {
        return Err(invalid(
            "nmr.coefficients",
            format!(
                "must be finite with {n} rows; got {}x{}",
                c.rows(),
                c.cols()
            ),
        ));
    }
    if reference.orbital_energies.len() != n_mo
        || reference.orbital_energies.iter().any(|e| !e.is_finite())
    {
        return Err(invalid(
            "nmr.orbital_energies",
            format!("need {n_mo} finite energies, one per orbital"),
        ));
    }
    if n_occ == 0 || n_occ > n_mo {
        return Err(invalid(
            "nmr.n_occupied",
            format!("{n_occ} occupied orbitals out of {n_mo}"),
        ));
    }
    let gaps_positive = (0..n_occ).all(|i| {
        (n_occ..n_mo).all(|a| reference.orbital_energies[a] > reference.orbital_energies[i])
    });
    if !gaps_positive {
        return Err(invalid(
            "nmr.orbital_energies",
            "every virtual orbital must lie above every occupied one".into(),
        ));
    }
    if settings.tolerance.is_nan() || settings.tolerance <= 0.0 {
        return Err(invalid(
            "nmr.tolerance",
            format!("{} is not positive", settings.tolerance),
        ));
    }
    let exchange = match reference.hamiltonian {
        Hamiltonian::HartreeFock => 1.0,
        Hamiltonian::KohnSham { exact_exchange } => {
            if !(0.0..=1.0).contains(&exact_exchange) {
                return Err(invalid(
                    "nmr.exact_exchange",
                    format!("{exact_exchange} is outside [0, 1]"),
                ));
            }
            if matches!(settings.gauge, Gauge::London) && functional.is_none() {
                return Err(QError::Unsupported {
                    what: "GIAO shieldings for a Kohn-Sham reference without its functional".into(),
                    hint: Some(
                        "the London derivative of the exchange-correlation matrix needs the \
                         functional on its grid: call nmr::run_kohn_sham, or use a common \
                         gauge origin"
                            .into(),
                    ),
                });
            }
            exact_exchange
        }
    };
    if matches!(settings.gauge, Gauge::London) && reference.eri.is_fitted() {
        return Err(QError::Unsupported {
            what: "GIAO shieldings with density-fitted integrals".into(),
            hint: Some("the London two-electron derivative is exact four-centre only".into()),
        });
    }
    let mut seen = Vec::with_capacity(atoms.len());
    for &atom in atoms {
        if atom >= mol.atoms.len() || seen.contains(&atom) {
            return Err(invalid(
                "nmr.atoms",
                format!(
                    "atom {atom} is out of range for {} atoms or repeated",
                    mol.atoms.len()
                ),
            ));
        }
        seen.push(atom);
    }

    let c_occ = columns(c, n_occ);
    let density = {
        let d = c_occ.matmul(&c_occ.transpose())?;
        scaled(&d, 2.0)
    };
    // F^B and S^B in the AO basis, per field direction.
    let (fock_b, overlap_b): ([Matrix<f64>; 3], Option<[Matrix<f64>; 3]>) = match settings.gauge {
        Gauge::Common(origin) => {
            let l = magnetic::angular_momentum(ctx, basis, origin)?;
            (std::array::from_fn(|k| scaled(&l[k], -0.5)), None)
        }
        Gauge::London => {
            let h = magnetic::london_core_hamiltonian(ctx, mol, basis)?;
            let two = magnetic::london_fock(ctx, basis, &[&density])?;
            let mut f: [Matrix<f64>; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
            for k in 0..3 {
                f[k] = h[k]
                    .axpy(1.0, &two[0].coulomb[k])?
                    .axpy(-0.5 * exchange, &two[0].exchange[k])?;
            }
            if let Some(xc) = functional {
                // V^B from one spin's density, D/2.
                let vxc = xc.london_potential(ctx, basis, &scaled(&density, 0.5))?;
                for k in 0..3 {
                    f[k] = f[k].axpy(1.0, &vxc[k])?;
                }
            }
            (f, Some(magnetic::london_overlap(ctx, basis)?))
        }
    };

    let c_t = c.transpose();
    let problem = Problem {
        c,
        c_occ: c_occ.clone(),
        c_t: c_t.clone(),
        energies: reference.orbital_energies,
        n_occ,
        eri: reference.eri,
        exchange,
    };
    let energies = reference.orbital_energies;
    let mut iterations = [0; 3];
    let mut residual = 0.0_f64;
    let mut responses: Vec<Matrix<f64>> = Vec::with_capacity(3);
    for k in 0..3 {
        ctx.check_cancelled()?;
        let h_mo = c_t.matmul(&fock_b[k])?.matmul(&c_occ)?;
        let s_mo = match &overlap_b {
            Some(s) => c_t.matmul(&s[k])?.matmul(&c_occ)?,
            None => Matrix::zeros(n_mo, n_occ),
        };
        // The occupied block is fixed by the metric: U_ij = −½ S^B_ij.
        let mut fixed = Matrix::zeros(n_mo, n_occ);
        for i in 0..n_occ {
            for j in 0..n_occ {
                fixed.set(j, i, -0.5 * s_mo.get(j, i));
            }
        }
        // rhs = −(F^B − ε_i S^B) − V(U_occ) on the virtual block.
        let coupled = settings.coupled && exchange != 0.0;
        let fixed_response = if coupled {
            Some(problem.response(ctx, &fixed)?)
        } else {
            None
        };
        let mut rhs = Matrix::zeros(n_mo, n_occ);
        for (i, &e_i) in energies.iter().enumerate().take(n_occ) {
            for a in n_occ..n_mo {
                let mut value = -(h_mo.get(a, i) - e_i * s_mo.get(a, i));
                if let Some(v) = &fixed_response {
                    value -= v.get(a, i);
                }
                rhs.set(a, i, value);
            }
        }
        let virtual_block = if coupled {
            let (u, taken, res) = conjugate_gradient(ctx, &problem, &rhs, settings)?;
            iterations[k] = taken;
            residual = residual.max(res);
            u
        } else {
            let mut u = Matrix::zeros(n_mo, n_occ);
            for i in 0..n_occ {
                for a in n_occ..n_mo {
                    u.set(a, i, rhs.get(a, i) / (energies[a] - energies[i]));
                }
            }
            u
        };
        let u = virtual_block.axpy(1.0, &fixed)?;
        // D^{B_k} = 2 C U C_occᵀ.
        let d1 = c.matmul(&u)?.matmul(&c_occ.transpose())?;
        responses.push(scaled(&d1, 2.0));
    }

    let unit = FINE_STRUCTURE * FINE_STRUCTURE * PPM;
    let mut nuclei = Vec::with_capacity(atoms.len());
    let mut largest_para = 0.0_f64;
    for &atom in atoms {
        let p = &mol.atoms[atom].position;
        let at = [p.x, p.y, p.z];
        let pso = magnetic::paramagnetic_spin_orbit(ctx, basis, at)?;
        let dia_ops = magnetic::diamagnetic_shielding(ctx, basis, at, settings.gauge)?;
        let mut dia = [[0.0; 3]; 3];
        let mut para = [[0.0; 3]; 3];
        let mut total = [[0.0; 3]; 3];
        for k in 0..3 {
            for l in 0..3 {
                dia[k][l] =
                    unit * 0.5 * crate::spectroscopy::contract(&density, &dia_ops[3 * k + l]);
                para[k][l] = unit * 2.0 * trace_product(&responses[k], &pso[l]);
                total[k][l] = dia[k][l] + para[k][l];
                largest_para = largest_para.max(para[k][l].abs());
            }
        }
        nuclei.push(NuclearShielding {
            atom,
            tensor_ppm: total,
            diamagnetic_ppm: dia,
            paramagnetic_ppm: para,
            principal_ppm: principal(ctx, &total)?,
        });
    }

    let mut budget = Budget::new();
    if residual > 0.0 {
        let mut term = ErrorTerm::symmetric(
            TermKind::Numeric,
            residual * largest_para,
            ConfidenceBasis::Heuristic,
        );
        term.source = Some(
            "response residual times the largest paramagnetic element; a scale, not a bound".into(),
        );
        budget.push(term);
    }
    budget.omitted = vec![
        "basis-set incompleteness".into(),
        "electron correlation (method)".into(),
        "relativistic effects".into(),
        "rovibrational averaging and environment".into(),
    ];
    if matches!(settings.gauge, Gauge::Common(_)) {
        budget
            .omitted
            .push("gauge-origin dependence of a common-origin result".into());
    } else if functional.is_some() {
        budget
            .omitted
            .push("integration-grid error of the exchange-correlation terms".into());
    }
    Ok(Shieldings {
        gauge: match settings.gauge {
            Gauge::London => GaugeRecord::London,
            Gauge::Common(origin_bohr) => GaugeRecord::Common { origin_bohr },
        },
        coupled: settings.coupled,
        nuclei,
        iterations,
        residual,
        errors: PropertyBudget {
            unit: "ppm".into(),
            budget,
        },
    })
}
