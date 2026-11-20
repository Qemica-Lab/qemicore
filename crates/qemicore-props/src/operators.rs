//! Property operators in the active orbital basis.
//!
//! # What this is for
//!
//! A property of this crate is a trace of a density with a one-electron
//! matrix. On a quantum computer the density is not available: the state is,
//! and what can be had from it is the expectation value of an *observable*,
//! with a statistical error. Contracting a property from separately estimated
//! density-matrix elements loses the error bar, because the elements share
//! shots and their covariance is not kept. The honest route is to hand the
//! quantum stack the property **as an operator** and let it estimate that
//! operator as one observable. This module produces those operators; it
//! involves no state at all.
//!
//! # The contract, exactly
//!
//! Orbitals are columns of a coefficient matrix `C`, orthonormal in the AO
//! overlap, partitioned into a doubly occupied frozen core, the active
//! orbitals and discarded virtuals. An [`ActiveOperator`] holds two `m × m`
//! matrices over the `m` active orbitals and a constant, such that for any
//! state of the active space with spin one-particle matrices
//! `Dσ[p,q] = ⟨a†_qσ a_pσ⟩` (the convention of the classical stack's
//! active-space density and of the measurement layer)
//!
//! ```text
//! value = constant + Σ_pq ( alpha[p,q]·Dα[q,p] + beta[p,q]·Dβ[q,p] ).
//! ```
//!
//! Equivalently the property is the expectation value of
//! `constant + Σ_pq (alpha[p,q] a†_pα a_qα + beta[p,q] a†_pβ a_qβ)`. The
//! matrices are symmetric, so the operator is Hermitian. The identity behind
//! it: with the AO spin densities `Pσ = C_c C_cᵀ + C_a Dσ C_aᵀ` and a
//! symmetric AO matrix `A`,
//!
//! ```text
//! wα Tr(Pα A) + wβ Tr(Pβ A)
//!   = (wα + wβ) Σ_c (CᵀAC)_cc  +  Σ_pq (CᵀAC)_pq (wα Dα[q,p] + wβ Dβ[q,p]),
//! ```
//!
//! which is the frozen-core fold the active-space Hamiltonian gets for its
//! energy, applied to a one-electron operator: active block, plus the core's
//! expectation as a constant, plus whatever nuclear term the property has.
//! `constant` holds both; `frozen_core` repeats the core's share so it can be
//! reported apart. A spin-free property has `wα = wβ`; a spin density has
//! `wα = +1`, `wβ = −1`, and its frozen core contributes nothing.
//!
//! Every operator here is **linear in the density by construction**.
//!
//! # What is exported
//!
//! - [`electrons`] and [`spin_z`]: the trivial checks.
//! - [`dipole`] and [`quadrupole`]: the electric moments with their nuclear
//!   terms, about a stated origin that travels with the operator. The
//!   default origin is the centre of nuclear charge, as [`mod@crate::dipole`]
//!   and [`mod@crate::quadrupole`] report. The origin shift is part of the
//!   operator, `r − O`, so the operator is exact for every particle number;
//!   on a state with the molecule's electron count it equals the closed-form
//!   shift those modules apply.
//! - [`atomic`]: Mulliken and Löwdin populations, charges and spin
//!   populations per atom. Mulliken's `N_A = Σ_{μ∈A} (PS)_μμ` is the trace of
//!   `P` with `S Π_A`, which is not symmetric; its symmetric part
//!   `½(S Π_A + Π_A S)` has the same trace with every symmetric density and
//!   is what is transformed. Löwdin's matrix `S^½ Π_A S^½` is symmetric as it
//!   stands. The caveats of [`mod@crate::population`] apply unchanged: an
//!   atomic charge is a convention, and estimating it precisely does not make
//!   it an observable of nature.
//! - [`ActiveFrame::one_electron`]: the generic entry point, for any
//!   symmetric AO one-electron matrix — an electrostatic potential at a
//!   point, a field component, a moment of another rank.
//!
//! [`run`] builds a requested set, and [`mod@file`] writes it in the JSON
//! contract `qemicore.active-operators/1` that the measurement layer reads.
//!
//! # Forces are costed, not read out
//!
//! No force operator is exported. A Hellmann–Feynman force needs derivative
//! integrals and the **two**-particle matrix, so it is not a one-body
//! observable of this form; and in an atom-centred basis the true gradient
//! adds Pulay terms from the moving basis functions, which are not
//! Hellmann–Feynman terms at all. The measurement layer reports what
//! estimating one force would cost (`qemicore_estim::force_cost`); nothing in
//! the workspace reads a force off a quantum state, and this module does not
//! pretend to.
//!
//! # Limits
//!
//! Dense throughout: `nbf × nbf` AO matrices from the integral engine and
//! two `m × m` matrices per operator, at most [`MAX_ACTIVE_ORBITALS`] active
//! orbitals and [`MAX_OPERATORS`] operators in a set. One set of restricted
//! orbitals: the active-space Hamiltonian of the classical stack has one
//! spatial orbital set, and so do these operators. Real orbitals only.
//! Everything runs serially.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{DEBYE_ANGSTROM_PER_AU_QUADRUPOLE, DEBYE_PER_AU_DIPOLE};
use qemicore_common::{QError, Result};
use qemicore_ints::{Axis, IntegralEngine, OneElectronOperator, operator::MolecularOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::operator::OneBody;
use qemicore_tensor::workspace::Reservation;

pub mod file;

pub use file::{CONTRACTION, FCIDUMP_HASH_SCHEMA, ORBITAL_HASH_SCHEMA, SCHEMA, fcidump_hash};

/// Most active orbitals an operator set is built or read for.
pub const MAX_ACTIVE_ORBITALS: usize = 256;

/// Most operators one set holds.
pub const MAX_OPERATORS: usize = 4096;

/// Largest `|CᵀSC − 1|` over the core and active orbitals accepted as
/// orthonormal. Above it the orbitals are refused, never orthogonalised.
pub const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

/// Largest asymmetry of a supplied matrix, relative to its largest element,
/// accepted as rounding. Above it the matrix is refused, never symmetrised.
pub const SYMMETRY_TOLERANCE: f64 = 1e-9;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("props.operators.{field}"),
        message,
    }
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "props::operators".into(),
            message: "nonfinite operator arithmetic".into(),
        })
    }
}

/// Electrons of each spin in the active orbitals, frozen core excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sector {
    /// Active α electrons.
    pub alpha: usize,
    /// Active β electrons.
    pub beta: usize,
}

/// Orthonormal orbitals and their partition.
#[derive(Debug, Clone, Copy)]
pub struct Orbitals<'a> {
    /// Orbital coefficients, one orbital a column, `nbf` rows.
    pub coefficients: &'a Matrix<f64>,
    /// Columns that are doubly occupied in every state and folded into the
    /// constant.
    pub core: &'a [usize],
    /// Columns that are active, in the order the active-space Hamiltonian
    /// numbers them. Every other column is a discarded virtual.
    pub active: &'a [usize],
    /// Electrons in the active orbitals.
    pub sector: Sector,
}

/// How the two spin densities enter a property, and its state-independent
/// term: `value = constant + alpha·Tr(Pα A) + beta·Tr(Pβ A)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weights {
    /// Factor of the α density's trace.
    pub alpha: f64,
    /// Factor of the β density's trace.
    pub beta: f64,
    /// The term no electron contributes to: a nuclear moment, a nuclear
    /// charge.
    pub constant: f64,
}

impl Weights {
    /// An electron count: both spins with weight `+1`.
    #[must_use]
    pub const fn electrons() -> Self {
        Self {
            alpha: 1.0,
            beta: 1.0,
            constant: 0.0,
        }
    }

    /// A charge density: both spins with weight `−1` and a nuclear term.
    #[must_use]
    pub const fn charge(nuclear: f64) -> Self {
        Self {
            alpha: -1.0,
            beta: -1.0,
            constant: nuclear,
        }
    }

    /// A spin density: α with `+1`, β with `−1`.
    #[must_use]
    pub const fn spin() -> Self {
        Self {
            alpha: 1.0,
            beta: -1.0,
            constant: 0.0,
        }
    }

    /// The same weights times `factor`: a change of units.
    #[must_use]
    pub fn scaled(self, factor: f64) -> Self {
        Self {
            alpha: self.alpha * factor,
            beta: self.beta * factor,
            constant: self.constant * factor,
        }
    }
}

/// One property as an operator on the active space. See the module
/// documentation for the contraction.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveOperator {
    /// The property's name, unique within a set.
    pub name: String,
    /// The units of `constant` and of the value.
    pub units: String,
    /// The α block over the active orbitals, symmetric.
    pub alpha: Matrix<f64>,
    /// The β block; equal to `alpha` for a spin-free property.
    pub beta: Matrix<f64>,
    /// Everything the active electrons do not contribute: the frozen core's
    /// expectation plus the nuclear term.
    pub constant: f64,
    /// The frozen core's share of `constant`.
    pub frozen_core: f64,
    /// The origin a moment is taken about, in bohr; `None` for a property
    /// that has no origin.
    pub origin: Option<[f64; 3]>,
}

impl ActiveOperator {
    /// Number of active orbitals.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.alpha.rows()
    }

    /// `constant + Σ_pq (alpha[p,q]·Dα[q,p] + beta[p,q]·Dβ[q,p])` for spin
    /// one-particle matrices `Dσ[p,q] = ⟨a†_qσ a_pσ⟩` over the active
    /// orbitals.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for densities of another shape or with a
    /// nonfinite entry; [`QError::Numeric`] for a nonfinite result;
    /// [`QError::Cancelled`].
    pub fn expectation(&self, ctx: &Ctx, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> Result<f64> {
        let a = crate::expectation::density_matrix(ctx, alpha, &self.alpha)?;
        let b = crate::expectation::density_matrix(ctx, beta, &self.beta)?;
        finite(self.constant + a + b)
    }

    /// The same property in other units: every number times `factor`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a factor that is zero or not finite;
    /// [`QError::Numeric`] if a scaled entry overflows.
    pub fn scaled(&self, factor: f64, units: &str) -> Result<Self> {
        if !(factor.is_finite() && factor != 0.0) {
            return Err(invalid(
                "scale",
                format!("a unit factor must be finite and nonzero, not {factor}"),
            ));
        }
        let m = self.orbitals();
        let mut alpha = Matrix::zeros(m, m);
        let mut beta = Matrix::zeros(m, m);
        for p in 0..m {
            for q in 0..m {
                alpha.set(p, q, finite(self.alpha.get(p, q) * factor)?);
                beta.set(p, q, finite(self.beta.get(p, q) * factor)?);
            }
        }
        Ok(Self {
            name: self.name.clone(),
            units: units.into(),
            alpha,
            beta,
            constant: finite(self.constant * factor)?,
            frozen_core: finite(self.frozen_core * factor)?,
            origin: self.origin,
        })
    }
}

/// The orbitals of one active space, validated and held in the form the
/// operator transforms need.
#[derive(Debug, Clone)]
pub struct ActiveFrame {
    overlap: Matrix<f64>,
    /// Core columns of `C`, `nbf × n_core`.
    core: Matrix<f64>,
    /// Active columns of `C`, `nbf × m`.
    active: Matrix<f64>,
    /// `S` times the core columns.
    overlap_core: Matrix<f64>,
    /// `S` times the active columns.
    overlap_active: Matrix<f64>,
    sector: Sector,
    orbital_hash: String,
}

/// The selected columns of `coefficients`, in the order given.
fn columns(coefficients: &Matrix<f64>, which: &[usize]) -> Matrix<f64> {
    let rows = coefficients.rows();
    let mut out = Matrix::zeros(rows, which.len());
    for (slot, &k) in which.iter().enumerate() {
        for mu in 0..rows {
            out.set(mu, slot, coefficients.get(mu, k));
        }
    }
    out
}

/// `a · b` with a cancellation check a row.
fn product(ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<Matrix<f64>> {
    let (rows, inner, cols) = (a.rows(), a.cols(), b.cols());
    let mut out = Matrix::zeros(rows, cols);
    for i in 0..rows {
        ctx.check_cancelled()?;
        for j in 0..cols {
            let mut acc = 0.0;
            for k in 0..inner {
                acc += a.get(i, k) * b.get(k, j);
            }
            out.set(i, j, finite(acc)?);
        }
    }
    Ok(out)
}

/// `Σ_μ x[μ,p] · y[μ,q]` over the rows in `rows`.
fn column_dot(
    x: &Matrix<f64>,
    p: usize,
    y: &Matrix<f64>,
    q: usize,
    rows: impl Iterator<Item = usize>,
) -> f64 {
    rows.fold(0.0, |acc, mu| acc + x.get(mu, p) * y.get(mu, q))
}

fn check_symmetric(field: &str, matrix: &Matrix<f64>) -> Result<()> {
    let n = matrix.rows();
    let scale = matrix.max_abs();
    for i in 0..n {
        for j in 0..i {
            let defect = (matrix.get(i, j) - matrix.get(j, i)).abs();
            if defect > SYMMETRY_TOLERANCE * scale {
                return Err(invalid(
                    field,
                    format!(
                        "elements ({i},{j}) and ({j},{i}) differ by {defect:e}: the matrix is \
                         not symmetric, so it is not a Hermitian one-electron operator; it is \
                         refused, not symmetrised"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Check the core and active lists and the sector against the coefficient
/// columns; returns the core and active counts.
fn check_partition(orbitals: &Orbitals<'_>) -> Result<(usize, usize)> {
    let coefficients = orbitals.coefficients;
    let (nc, m) = (orbitals.core.len(), orbitals.active.len());
    if m == 0 {
        return Err(invalid("active", "there are no active orbitals".into()));
    }
    if m > MAX_ACTIVE_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("property operators over {m} active orbitals"),
            hint: Some(format!(
                "the dense operator set stops at {MAX_ACTIVE_ORBITALS} active orbitals"
            )),
        });
    }
    let mut seen = vec![false; coefficients.cols()];
    for &k in orbitals.core.iter().chain(orbitals.active) {
        if k >= coefficients.cols() {
            return Err(invalid(
                "partition",
                format!(
                    "orbital {k} is beyond the {} columns of the coefficients",
                    coefficients.cols()
                ),
            ));
        }
        if std::mem::replace(&mut seen[k], true) {
            return Err(invalid(
                "partition",
                format!("orbital {k} is named twice in the core and active lists"),
            ));
        }
    }
    let sector = orbitals.sector;
    if sector.alpha > m || sector.beta > m {
        return Err(invalid(
            "sector",
            format!(
                "{} alpha and {} beta electrons do not fit {m} active orbitals",
                sector.alpha, sector.beta
            ),
        ));
    }
    Ok((nc, m))
}

impl ActiveFrame {
    /// Validate the orbitals of `orbitals` against the overlap of `basis`
    /// on `mol`, and the partition against the molecule's electron count.
    ///
    /// # Errors
    /// As [`ActiveFrame::with_overlap`], the integral engine's failures, and
    /// [`QError::InvalidInput`] when twice the core plus the active electrons
    /// is not the molecule's electron count.
    pub fn new(
        ctx: &Ctx,
        engine: &dyn IntegralEngine,
        mol: &Molecule,
        basis: &BasisSet,
        orbitals: &Orbitals<'_>,
    ) -> Result<Self> {
        let representation = crate::moment_validation::basis(ctx, mol, basis)?;
        let overlap =
            MolecularOperator::new(representation, mol, engine, OneElectronOperator::Overlap)
                .matrix(ctx)?;
        let frame = Self::with_overlap(ctx, &overlap, orbitals)?;
        frame.check_electrons(mol)?;
        Ok(frame)
    }

    /// Validate the orbitals against a supplied AO overlap.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an empty or mis-shaped matrix, a
    /// nonfinite entry, an overlap that is not symmetric, an orbital index
    /// out of range or named twice, an empty active space, more active
    /// electrons of a spin than active orbitals, or orbitals that are not
    /// orthonormal to [`ORTHONORMALITY_TOLERANCE`]; [`QError::Unsupported`]
    /// above [`MAX_ACTIVE_ORBITALS`]; [`QError::MemoryExceeded`];
    /// [`QError::Cancelled`].
    pub fn with_overlap(ctx: &Ctx, overlap: &Matrix<f64>, orbitals: &Orbitals<'_>) -> Result<Self> {
        ctx.check_cancelled()?;
        let coefficients = orbitals.coefficients;
        let nbf = overlap.rows();
        if nbf == 0 || overlap.cols() != nbf {
            return Err(invalid(
                "overlap",
                format!(
                    "the overlap is {}x{}, not square and nonempty",
                    nbf,
                    overlap.cols()
                ),
            ));
        }
        if coefficients.rows() != nbf || coefficients.cols() == 0 {
            return Err(invalid(
                "coefficients",
                format!(
                    "the coefficients are {}x{} against {nbf} basis functions",
                    coefficients.rows(),
                    coefficients.cols()
                ),
            ));
        }
        if !overlap.all_finite() || !coefficients.all_finite() {
            return Err(invalid(
                "coefficients",
                "the overlap or the coefficients hold a nonfinite value".into(),
            ));
        }
        check_symmetric("overlap", overlap)?;
        let (nc, m) = check_partition(orbitals)?;
        let sector = orbitals.sector;
        // The overlap copy, the two column blocks and their images under S.
        let held = 8 * (nbf as u64) * (nbf as u64 + 2 * (nc + m) as u64);
        ctx.memory().check(held)?;
        let core = columns(coefficients, orbitals.core);
        let active = columns(coefficients, orbitals.active);
        let overlap_core = product(ctx, overlap, &core)?;
        let overlap_active = product(ctx, overlap, &active)?;

        // CᵀSC over the selected columns must be the identity.
        let blocks = [(&core, &overlap_core), (&active, &overlap_active)];
        let mut worst = 0.0f64;
        for (a, (left, _)) in blocks.iter().enumerate() {
            for (b, (_, right)) in blocks.iter().enumerate() {
                ctx.check_cancelled()?;
                for p in 0..left.cols() {
                    for q in 0..right.cols() {
                        let expected = if a == b && p == q { 1.0 } else { 0.0 };
                        let value = column_dot(left, p, right, q, 0..nbf);
                        worst = worst.max((value - expected).abs());
                    }
                }
            }
        }
        if worst.is_nan() || worst > ORTHONORMALITY_TOLERANCE {
            return Err(invalid(
                "coefficients",
                format!(
                    "the core and active orbitals miss orthonormality in the overlap by \
                     {worst:e}, above {ORTHONORMALITY_TOLERANCE:e}; they are refused, not \
                     orthogonalised"
                ),
            ));
        }
        let orbital_hash = file::orbital_hash(&core, &active)?;
        Ok(Self {
            overlap: overlap.clone(),
            core,
            active,
            overlap_core,
            overlap_active,
            sector,
            orbital_hash,
        })
    }

    /// Check the partition against the electron count of `mol`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when `2·n_core + N_α + N_β` is not the
    /// molecule's electron count.
    pub fn check_electrons(&self, mol: &Molecule) -> Result<()> {
        let expected = u64::from(mol.n_electrons()?);
        let held = 2 * self.core.cols() as u64 + (self.sector.alpha + self.sector.beta) as u64;
        if held != expected {
            return Err(invalid(
                "partition",
                format!(
                    "{} frozen core orbitals and {} + {} active electrons make {held} \
                     electrons, but the molecule has {expected}",
                    self.core.cols(),
                    self.sector.alpha,
                    self.sector.beta
                ),
            ));
        }
        Ok(())
    }

    /// Number of basis functions.
    #[must_use]
    pub fn functions(&self) -> usize {
        self.overlap.rows()
    }

    /// Number of active orbitals `m`.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.active.cols()
    }

    /// Number of frozen core orbitals.
    #[must_use]
    pub fn core_orbitals(&self) -> usize {
        self.core.cols()
    }

    /// Electrons in the active orbitals.
    #[must_use]
    pub const fn sector(&self) -> Sector {
        self.sector
    }

    /// The AO overlap the orbitals were validated in.
    #[must_use]
    pub const fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }

    /// Content hash of the core and active coefficient columns; see
    /// [`mod@file`].
    #[must_use]
    pub fn orbital_hash(&self) -> &str {
        &self.orbital_hash
    }

    /// The AO spin density `C_c C_cᵀ + C_a D C_aᵀ` of an active one-particle
    /// matrix `D[p,q] = ⟨a†_q a_p⟩`: what the property routines of this crate
    /// take, and so the reference an operator is checked against.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix of another shape or with a
    /// nonfinite entry; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn spin_density(&self, ctx: &Ctx, active: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (nbf, m) = (self.functions(), self.orbitals());
        if active.rows() != m || active.cols() != m || !active.all_finite() {
            return Err(invalid(
                "density",
                format!("an active one-particle matrix must be {m}x{m} and finite"),
            ));
        }
        ctx.memory().check(8 * (nbf as u64) * (nbf as u64))?;
        // (C_a D)[μ,q] = Σ_p C_a[μ,p] D[p,q], then (C_a D) C_aᵀ.
        let half = product(ctx, &self.active, active)?;
        let mut out = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            ctx.check_cancelled()?;
            for nu in 0..nbf {
                let mut acc = 0.0;
                for c in 0..self.core.cols() {
                    acc += self.core.get(mu, c) * self.core.get(nu, c);
                }
                for q in 0..m {
                    acc += half.get(mu, q) * self.active.get(nu, q);
                }
                out.set(mu, nu, finite(acc)?);
            }
        }
        Ok(out)
    }

    /// The property `weights.constant + wα Tr(Pα A) + wβ Tr(Pβ A)` of a
    /// symmetric AO one-electron matrix `A`, as an operator on the active
    /// space. This is the generic entry point: any matrix of one-electron
    /// integrals over the basis — a potential at a point, a field component,
    /// a moment — is exported through it.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix of the wrong shape, with a
    /// nonfinite entry or not symmetric to [`SYMMETRY_TOLERANCE`], an empty
    /// name, or nonfinite weights; [`QError::Numeric`] for nonfinite
    /// arithmetic; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn one_electron(
        &self,
        ctx: &Ctx,
        name: &str,
        units: &str,
        ao: &Matrix<f64>,
        weights: Weights,
    ) -> Result<ActiveOperator> {
        ctx.check_cancelled()?;
        let nbf = self.functions();
        if ao.rows() != nbf || ao.cols() != nbf {
            return Err(invalid(
                "matrix",
                format!(
                    "the one-electron matrix of {name:?} is {}x{}, not {nbf}x{nbf}",
                    ao.rows(),
                    ao.cols()
                ),
            ));
        }
        if !ao.all_finite() {
            return Err(invalid(
                "matrix",
                format!("the one-electron matrix of {name:?} holds a nonfinite value"),
            ));
        }
        check_symmetric("matrix", ao)?;
        let m = self.orbitals();
        // A·C over the core and active columns, held while the blocks form.
        let _scratch = Reservation::new(ctx, 8 * (nbf * (m + self.core.cols())) as u64)?;
        let image_active = product(ctx, ao, &self.active)?;
        let image_core = product(ctx, ao, &self.core)?;
        let mut frozen = 0.0;
        for c in 0..self.core.cols() {
            frozen += column_dot(&self.core, c, &image_core, c, 0..nbf);
        }
        let mut block = Matrix::zeros(m, m);
        for p in 0..m {
            ctx.check_cancelled()?;
            for q in p..m {
                let value = finite(column_dot(&self.active, p, &image_active, q, 0..nbf))?;
                block.set(p, q, value);
                block.set(q, p, value);
            }
        }
        assemble(ctx, name, units, weights, finite(frozen)?, &block, None)
    }
}

/// Weight a symmetric active block and its frozen-core trace into an
/// operator.
fn assemble(
    ctx: &Ctx,
    name: &str,
    units: &str,
    weights: Weights,
    frozen: f64,
    block: &Matrix<f64>,
    origin: Option<[f64; 3]>,
) -> Result<ActiveOperator> {
    if name.is_empty() {
        return Err(invalid("name", "an operator needs a name".into()));
    }
    if !(weights.alpha.is_finite() && weights.beta.is_finite() && weights.constant.is_finite()) {
        return Err(invalid(
            "weights",
            format!("the weights of {name:?} are not finite"),
        ));
    }
    let m = block.rows();
    // The two retained blocks.
    ctx.memory().check(16 * (m as u64) * (m as u64))?;
    let mut alpha = Matrix::zeros(m, m);
    let mut beta = Matrix::zeros(m, m);
    for p in 0..m {
        for q in 0..m {
            alpha.set(p, q, finite(weights.alpha * block.get(p, q))?);
            beta.set(p, q, finite(weights.beta * block.get(p, q))?);
        }
    }
    let frozen_core = finite((weights.alpha + weights.beta) * frozen)?;
    Ok(ActiveOperator {
        name: name.into(),
        units: units.into(),
        alpha,
        beta,
        constant: finite(weights.constant + frozen_core)?,
        frozen_core,
        origin,
    })
}

/// The total electron number: the identity on each spin, plus two per frozen
/// core orbital. The trivial check — its value on any state of the sector is
/// the molecule's electron count.
///
/// It is written in the orthonormal orbital basis, where the overlap is the
/// identity exactly; [`ORTHONORMALITY_TOLERANCE`] bounds how far that is from
/// `Tr(PS)` in the supplied coefficients.
///
/// # Errors
/// [`QError::MemoryExceeded`]; [`QError::Numeric`] cannot occur for a valid
/// frame and is propagated if it does.
pub fn electrons(ctx: &Ctx, frame: &ActiveFrame) -> Result<ActiveOperator> {
    assemble(
        ctx,
        "electrons",
        "electrons",
        Weights::electrons(),
        frame.core_orbitals() as f64,
        &Matrix::identity(frame.orbitals()),
        None,
    )
}

/// `S_z = ½(N_α − N_β)`: half the identity on α, minus half on β. The frozen
/// core is spin-paired and contributes nothing.
///
/// # Errors
/// As [`electrons`].
pub fn spin_z(ctx: &Ctx, frame: &ActiveFrame) -> Result<ActiveOperator> {
    assemble(
        ctx,
        "spin_z",
        "hbar",
        Weights::spin().scaled(0.5),
        frame.core_orbitals() as f64,
        &Matrix::identity(frame.orbitals()),
        None,
    )
}

/// Where a moment is taken about.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Origin {
    /// The centre of nuclear charge, `Σ Z_A R_A / Σ Z_A`: what
    /// [`mod@crate::dipole`] and [`mod@crate::quadrupole`] report about.
    #[default]
    NuclearCharge,
    /// A point, in bohr.
    Point([f64; 3]),
}

/// The units a moment operator is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MomentUnits {
    /// `e·a₀` for a dipole, `e·a₀²` for a quadrupole.
    #[default]
    Atomic,
    /// Debye for a dipole, Debye·ångström for a quadrupole.
    Debye,
}

const AXIS_NAMES: [&str; 3] = ["x", "y", "z"];

fn positions(ctx: &Ctx, mol: &Molecule) -> Result<Vec<(f64, [f64; 3])>> {
    let mut out = Vec::with_capacity(mol.len());
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        out.push((
            f64::from(atom.z),
            [atom.position.x, atom.position.y, atom.position.z],
        ));
    }
    Ok(out)
}

fn resolve_origin(nuclei: &[(f64, [f64; 3])], origin: Origin) -> Result<[f64; 3]> {
    match origin {
        Origin::Point(point) => {
            if point.iter().any(|c| !c.is_finite()) {
                return Err(invalid("origin", "the origin is not finite".into()));
            }
            Ok(point)
        }
        Origin::NuclearCharge => {
            let mut moment = [0.0; 3];
            let mut charge = 0.0;
            for (z, r) in nuclei {
                for k in 0..3 {
                    moment[k] += z * r[k];
                }
                charge += z;
            }
            // The same guard as the dipole module's: a molecule of ghost
            // centres has no centre of nuclear charge and gets the origin.
            Ok(moment.map(|c| c / charge.max(f64::MIN_POSITIVE)))
        }
    }
}

/// The frame's basis must be the one the integrals are evaluated in.
fn check_basis(frame: &ActiveFrame, functions: usize) -> Result<()> {
    if functions != frame.functions() {
        return Err(invalid(
            "basis",
            format!(
                "the basis has {functions} functions but the orbitals were validated in {}",
                frame.functions()
            ),
        ));
    }
    Ok(())
}

/// The three components of the electric dipole about `origin`,
/// `μ_k = Σ_A Z_A (R_A − O)_k − Σ_σ Tr(Pσ (r − O)_k)`, named `dipole_x`,
/// `dipole_y`, `dipole_z`.
///
/// The shift is in the operator — `(r − O)_k = r_k − O_k S` in the AO basis —
/// so the value is the dipole about `O` for whatever electron number the
/// state has. For a state with the molecule's electron count it equals
/// [`crate::dipole::dipole`], which shifts by the total charge in closed
/// form; for an ion it therefore depends on the origin by `−Q·ΔO`, and the
/// origin travels with the operator.
///
/// # Errors
/// The integral engine's failures; [`QError::InvalidInput`] for a nonfinite
/// origin, a basis of another size than the frame's, or a partition that
/// disagrees with the molecule's electron count; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn dipole(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    frame: &ActiveFrame,
    origin: Origin,
    units: MomentUnits,
) -> Result<Vec<ActiveOperator>> {
    let representation = crate::moment_validation::basis(ctx, mol, basis)?;
    check_basis(frame, representation.dimension())?;
    frame.check_electrons(mol)?;
    let nuclei = positions(ctx, mol)?;
    let origin = resolve_origin(&nuclei, origin)?;
    let (factor, label) = match units {
        MomentUnits::Atomic => (1.0, "e*bohr"),
        MomentUnits::Debye => (DEBYE_PER_AU_DIPOLE, "debye"),
    };
    let mut out = Vec::with_capacity(3);
    for axis in Axis::ALL {
        let k = axis.index();
        let position = MolecularOperator::new(
            representation,
            mol,
            engine,
            OneElectronOperator::Dipole(axis),
        )
        .matrix(ctx)?;
        // (r − O)_k = r_k − O_k S.
        let shifted = position.axpy(-origin[k], frame.overlap())?;
        let nuclear = nuclei
            .iter()
            .fold(0.0, |acc, (z, r)| acc + z * (r[k] - origin[k]));
        let mut operator = frame.one_electron(
            ctx,
            &format!("dipole_{}", AXIS_NAMES[k]),
            label,
            &shifted,
            Weights::charge(nuclear).scaled(factor),
        )?;
        operator.origin = Some(origin);
        out.push(operator);
    }
    Ok(out)
}

/// The six distinct components of the traceless (Buckingham) quadrupole
/// about `origin`, `Θ_kl = ½(3 M_kl − δ_kl tr M)` with
/// `M_kl = Σ_A Z_A (R_A−O)_k (R_A−O)_l − Σ_σ Tr(Pσ (r−O)_k (r−O)_l)`, named
/// `quadrupole_xx`, `_yy`, `_zz`, `_xy`, `_xz`, `_yz` in that order.
///
/// As for [`dipole`] the shift is in the operator, so on a state with the
/// molecule's electron count the value equals
/// [`crate::quadrupole::quadrupole`].
///
/// # Errors
/// As [`dipole`].
pub fn quadrupole(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    frame: &ActiveFrame,
    origin: Origin,
    units: MomentUnits,
) -> Result<Vec<ActiveOperator>> {
    let representation = crate::moment_validation::basis(ctx, mol, basis)?;
    check_basis(frame, representation.dimension())?;
    frame.check_electrons(mol)?;
    let nuclei = positions(ctx, mol)?;
    let origin = resolve_origin(&nuclei, origin)?;
    let (factor, label) = match units {
        MomentUnits::Atomic => (1.0, "e*bohr^2"),
        MomentUnits::Debye => (DEBYE_ANGSTROM_PER_AU_QUADRUPOLE, "debye*angstrom"),
    };
    let integrals = |operator: OneElectronOperator| -> Result<Matrix<f64>> {
        MolecularOperator::new(representation, mol, engine, operator).matrix(ctx)
    };
    let mut first = Vec::with_capacity(3);
    for axis in Axis::ALL {
        first.push(integrals(OneElectronOperator::Dipole(axis))?);
    }
    // (r−O)_k (r−O)_l = r_k r_l − O_k r_l − O_l r_k + O_k O_l S, and the
    // nuclear second moment about the same origin.
    let mut second: Vec<((usize, usize), Matrix<f64>, f64)> = Vec::with_capacity(6);
    for (a, b) in Axis::PAIRS {
        let (k, l) = (a.index(), b.index());
        let shifted = integrals(OneElectronOperator::SecondMoment(a, b))?
            .axpy(-origin[k], &first[l])?
            .axpy(-origin[l], &first[k])?
            .axpy(origin[k] * origin[l], frame.overlap())?;
        let nuclear = nuclei.iter().fold(0.0, |acc, (z, r)| {
            acc + z * (r[k] - origin[k]) * (r[l] - origin[l])
        });
        second.push(((k, l), shifted, nuclear));
    }
    let nbf = frame.functions();
    let mut trace = Matrix::zeros(nbf, nbf);
    let mut nuclear_trace = 0.0;
    for ((k, l), matrix, nuclear) in &second {
        if k == l {
            trace = trace.axpy(1.0, matrix)?;
            nuclear_trace += nuclear;
        }
    }
    let mut out = Vec::with_capacity(6);
    for ((k, l), matrix, nuclear) in &second {
        ctx.check_cancelled()?;
        // ½(3 M_kl − δ_kl tr M), for the integrals and for the nuclei alike.
        let mut traceless = Matrix::zeros(nbf, nbf).axpy(1.5, matrix)?;
        let mut constant = 1.5 * nuclear;
        if k == l {
            traceless = traceless.axpy(-0.5, &trace)?;
            constant -= 0.5 * nuclear_trace;
        }
        let mut operator = frame.one_electron(
            ctx,
            &format!("quadrupole_{}{}", AXIS_NAMES[*k], AXIS_NAMES[*l]),
            label,
            &traceless,
            Weights::charge(constant).scaled(factor),
        )?;
        operator.origin = Some(origin);
        out.push(operator);
    }
    Ok(out)
}

/// A population scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// `N_A = Σ_{μ∈A} (PS)_μμ`.
    Mulliken,
    /// `N_A = Σ_{μ∈A} (S^½ P S^½)_μμ`.
    Lowdin,
}

impl Scheme {
    /// The scheme's name, as [`crate::population::Populations::scheme`]
    /// spells it and as the operator names begin.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Mulliken => "mulliken",
            Self::Lowdin => "lowdin",
        }
    }
}

/// The atom each basis function is centred on.
fn owners(basis: &BasisSet, mol: &Molecule, functions: usize) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(functions);
    for shell in &basis.shells {
        if shell.atom >= mol.len() {
            return Err(invalid(
                "basis",
                format!(
                    "a shell is centred on atom {}, but the molecule has {} atoms",
                    shell.atom,
                    mol.len()
                ),
            ));
        }
        out.extend(std::iter::repeat_n(shell.atom, shell.size()));
    }
    if out.len() != functions {
        return Err(invalid(
            "basis",
            format!(
                "the shells hold {} functions against {functions} in the overlap",
                out.len()
            ),
        ));
    }
    Ok(out)
}

/// Per atom, in atom order, the population, the charge and the spin
/// population of `scheme` as three operators named
/// `{scheme}_population_{A}`, `{scheme}_charge_{A}` and `{scheme}_spin_{A}`
/// with `A` the zero-based atom index.
///
/// - population: `N_A`, both spins with weight `+1`, in electrons;
/// - charge: `Z_A − N_A`, in `e`;
/// - spin population: `N_A` of `Pα − Pβ`, in electrons — `alpha = +O`,
///   `beta = −O`, and no constant, since the frozen core is spin-paired.
///
/// With `G = S·C` (Mulliken) the active block is
/// `O^A_pq = ½ Σ_{μ∈A} (G_μp C_μq + C_μp G_μq)`, the transform of
/// `½(S Π_A + Π_A S)`; with `L = S^½·C` (Löwdin) it is
/// `Σ_{μ∈A} L_μp L_μq`.
///
/// # Errors
/// [`QError::InvalidInput`] for a basis of another size than the frame's, a
/// shell centred on an atom the molecule does not have, or a partition that
/// disagrees with the molecule's electron count; the failures of the
/// symmetric eigensolver for Löwdin's root; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn atomic(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    frame: &ActiveFrame,
    scheme: Scheme,
) -> Result<Vec<ActiveOperator>> {
    let representation = crate::moment_validation::basis(ctx, mol, basis)?;
    check_basis(frame, representation.dimension())?;
    frame.check_electrons(mol)?;
    let nbf = frame.functions();
    let owner = owners(basis, mol, nbf)?;
    let (nc, m) = (frame.core_orbitals(), frame.orbitals());
    ctx.memory()
        .check((mol.len() as u64).saturating_mul(3 * 16 * (m as u64) * (m as u64)))?;

    // The two factors of the pair form, for the core and the active columns.
    let roots;
    let (left_core, left_active) = match scheme {
        Scheme::Mulliken => (&frame.overlap_core, &frame.overlap_active),
        Scheme::Lowdin => {
            let _scratch = Reservation::new(ctx, 8 * (nbf * (nbf + nc + m)) as u64)?;
            let root = crate::population::sqrt_sym(ctx, frame.overlap())?;
            roots = (
                product(ctx, &root, &frame.core)?,
                product(ctx, &root, &frame.active)?,
            );
            (&roots.0, &roots.1)
        }
    };
    let (right_core, right_active) = match scheme {
        Scheme::Mulliken => (&frame.core, &frame.active),
        Scheme::Lowdin => (left_core, left_active),
    };

    let name = scheme.name();
    let mut out = Vec::with_capacity(3 * mol.len());
    for (atom, nucleus) in mol.atoms.iter().enumerate() {
        ctx.check_cancelled()?;
        let rows = || (0..nbf).filter(|&mu| owner[mu] == atom);
        let mut frozen = 0.0;
        for c in 0..nc {
            frozen += column_dot(left_core, c, right_core, c, rows());
        }
        let mut block = Matrix::zeros(m, m);
        for p in 0..m {
            for q in p..m {
                let value = 0.5
                    * (column_dot(left_active, p, right_active, q, rows())
                        + column_dot(right_active, p, left_active, q, rows()));
                block.set(p, q, finite(value)?);
                block.set(q, p, value);
            }
        }
        let frozen = finite(frozen)?;
        for (kind, units, weights) in [
            ("population", "electrons", Weights::electrons()),
            ("charge", "e", Weights::charge(f64::from(nucleus.z))),
            ("spin", "electrons", Weights::spin()),
        ] {
            out.push(assemble(
                ctx,
                &format!("{name}_{kind}_{atom}"),
                units,
                weights,
                frozen,
                &block,
                None,
            )?);
        }
    }
    Ok(out)
}

/// Which operators [`run`] builds.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "six independent switches, one per property family; no two exclude each other"
)]
pub struct Request {
    /// The electron number, `electrons`.
    pub electrons: bool,
    /// `S_z`, `spin_z`.
    pub spin_z: bool,
    /// The three dipole components.
    pub dipole: bool,
    /// The six components of the traceless quadrupole.
    pub quadrupole: bool,
    /// Mulliken populations, charges and spin populations per atom.
    pub mulliken: bool,
    /// Löwdin populations, charges and spin populations per atom.
    pub lowdin: bool,
    /// The origin of the moments.
    pub origin: Origin,
    /// The units of the moments.
    pub units: MomentUnits,
}

impl Default for Request {
    /// Everything except the quadrupole, about the centre of nuclear charge,
    /// in atomic units.
    fn default() -> Self {
        Self {
            electrons: true,
            spin_z: true,
            dipole: true,
            quadrupole: false,
            mulliken: true,
            lowdin: true,
            origin: Origin::NuclearCharge,
            units: MomentUnits::Atomic,
        }
    }
}

/// Property operators over one active space, with what identifies the
/// orbitals they are written in.
#[derive(Debug, Clone, PartialEq)]
pub struct OperatorSet {
    /// Number of active orbitals `m`.
    pub orbitals: usize,
    /// Number of frozen core orbitals folded into the constants.
    pub core_orbitals: usize,
    /// Electrons in the active orbitals.
    pub sector: Sector,
    /// Content hash of the core and active coefficient columns.
    pub orbital_hash: String,
    /// Content hash of the FCIDUMP text written from the same orbitals, when
    /// the caller supplied it ([`OperatorSet::with_fcidump`]).
    pub fcidump_hash: Option<String>,
    /// The operators, names unique.
    pub operators: Vec<ActiveOperator>,
}

impl OperatorSet {
    /// A set over `frame` holding `operators`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an empty list, an operator of another
    /// size than the frame's active space, or a repeated name;
    /// [`QError::Unsupported`] above [`MAX_OPERATORS`].
    pub fn new(frame: &ActiveFrame, operators: Vec<ActiveOperator>) -> Result<Self> {
        let set = Self {
            orbitals: frame.orbitals(),
            core_orbitals: frame.core_orbitals(),
            sector: frame.sector(),
            orbital_hash: frame.orbital_hash().into(),
            fcidump_hash: None,
            operators,
        };
        file::validate(&set)?;
        Ok(set)
    }

    /// Record the hash of the FCIDUMP `text` that was written from the same
    /// orbitals, so that a reader holding both files can tell whether they
    /// belong together.
    ///
    /// # Errors
    /// [`QError::Internal`] if the text cannot be hashed.
    pub fn with_fcidump(mut self, text: &str) -> Result<Self> {
        self.fcidump_hash = Some(fcidump_hash(text)?);
        Ok(self)
    }

    /// The operator called `name`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the operators the set does hold.
    pub fn get(&self, name: &str) -> Result<&ActiveOperator> {
        self.operators
            .iter()
            .find(|operator| operator.name == name)
            .ok_or_else(|| {
                let known: Vec<&str> = self.operators.iter().map(|o| o.name.as_str()).collect();
                invalid(
                    "name",
                    format!(
                        "there is no operator {name:?}; the set holds {}",
                        known.join(", ")
                    ),
                )
            })
    }

    /// The operators called `names`, in that order, as a set over the same
    /// orbitals.
    ///
    /// # Errors
    /// As [`OperatorSet::get`], and [`QError::InvalidInput`] for an empty
    /// list or a name given twice.
    pub fn select(&self, names: &[&str]) -> Result<Self> {
        let mut operators = Vec::with_capacity(names.len());
        for name in names {
            operators.push(self.get(name)?.clone());
        }
        let set = Self {
            operators,
            ..self.clone()
        };
        file::validate(&set)?;
        Ok(set)
    }

    /// The set as the JSON document of [`mod@file`].
    ///
    /// # Errors
    /// As [`file::write`].
    pub fn to_json(&self) -> Result<String> {
        file::write(self)
    }

    /// Read a set from the JSON document of [`mod@file`].
    ///
    /// # Errors
    /// As [`file::read`].
    pub fn from_json(text: &str) -> Result<Self> {
        file::read(text)
    }
}

/// Build the property operators `request` names for `mol` in `basis`, in the
/// active space of `orbitals`.
///
/// The operators come in a fixed order: `electrons`, `spin_z`, the dipole
/// components, the quadrupole components, then per atom the Mulliken
/// population, charge and spin population, then the same for Löwdin.
///
/// # Errors
/// The refusals of [`ActiveFrame::new`], [`dipole`], [`quadrupole`] and
/// [`atomic`]; [`QError::InvalidInput`] for a request that names nothing;
/// [`QError::Unsupported`] above [`MAX_OPERATORS`];
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: &Orbitals<'_>,
    request: &Request,
) -> Result<OperatorSet> {
    ctx.check_cancelled()?;
    let atoms = mol.len();
    let count = usize::from(request.electrons)
        + usize::from(request.spin_z)
        + 3 * usize::from(request.dipole)
        + 6 * usize::from(request.quadrupole)
        + 3 * atoms * (usize::from(request.mulliken) + usize::from(request.lowdin));
    if count == 0 {
        return Err(invalid(
            "request",
            "the request names no operator: there is nothing to export".into(),
        ));
    }
    if count > MAX_OPERATORS {
        return Err(QError::Unsupported {
            what: format!("{count} property operators in one set"),
            hint: Some(format!(
                "a set holds at most {MAX_OPERATORS}; request fewer schemes"
            )),
        });
    }
    let frame = ActiveFrame::new(ctx, engine, mol, basis, orbitals)?;
    let m = frame.orbitals() as u64;
    ctx.memory()
        .check((count as u64).saturating_mul(16 * m * m))?;

    let mut operators = Vec::with_capacity(count);
    if request.electrons {
        operators.push(electrons(ctx, &frame)?);
    }
    if request.spin_z {
        operators.push(spin_z(ctx, &frame)?);
    }
    if request.dipole {
        operators.extend(dipole(
            ctx,
            engine,
            mol,
            basis,
            &frame,
            request.origin,
            request.units,
        )?);
    }
    if request.quadrupole {
        operators.extend(quadrupole(
            ctx,
            engine,
            mol,
            basis,
            &frame,
            request.origin,
            request.units,
        )?);
    }
    for (wanted, scheme) in [
        (request.mulliken, Scheme::Mulliken),
        (request.lowdin, Scheme::Lowdin),
    ] {
        if wanted {
            operators.extend(atomic(ctx, mol, basis, &frame, scheme)?);
        }
    }
    OperatorSet::new(&frame, operators)
}
