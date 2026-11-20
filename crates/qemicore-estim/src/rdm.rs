//! One- and two-particle reduced density matrices of a qubit state.
//!
//! # Conventions
//!
//! Spin orbital `2p` is the α spin of spatial orbital `p`, `2p + 1` its β
//! spin, and spin orbital `j` is qubit `j` of the Jordan–Wigner register of
//! `qemicore_ops::jordan_wigner`.
//!
//! ```text
//! D[i,j]     = ⟨a†_j a_i⟩
//! Γ[i,j,k,l] = ⟨a†_i a†_k a_l a_j⟩
//! ```
//!
//! `D` is the convention of the classical stack's active-space density
//! (`qemicore_corr::casci`: `D[p,q] = ⟨a†_q a_p⟩` in each spin block). `Γ` is
//! ordered so that the pair `(i,j)` belongs to one electron and `(k,l)` to the
//! other, which is the order the chemists'-notation integrals `(pq|rs)` of
//! `jordan_wigner::hamiltonian` contract with:
//!
//! ```text
//! E = Σ_pq h_pq Σ_σ ⟨a†_pσ a_qσ⟩ + ½ Σ_pqrs (pq|rs) Σ_στ Γ[pσ,qσ,rτ,sτ]
//! ```
//!
//! Note the transposition between the two: `⟨a†_p a_q⟩` is `D[q,p]`. Both
//! matrices are complex for a complex state; `D` is Hermitian and
//! `Γ[j,i,l,k] = conj Γ[i,j,k,l]`, and `Γ` is antisymmetric under `i ↔ k` and
//! under `j ↔ l`.
//!
//! # How an element is computed, and why that way
//!
//! Each element is the expectation value of a product of Jordan–Wigner ladder
//! operators, expanded into Pauli strings: [`Operators::one_body`] and
//! [`Operators::two_body`] return that expansion, split into the Hermitian
//! part (whose expectation is the real part of the element) and the
//! anti-Hermitian part (the imaginary part). That list of strings is exactly
//! what a quantum computer measures, so the exact reference here and the
//! sampled estimators of this crate evaluate the same decomposition, one with
//! exact string expectations and the others with estimated ones.
//!
//! [`run`] evaluates every `D[i,j]` and every `Γ[i,j,k,l]` with `i < k`,
//! `j < l` independently and fills the rest by antisymmetry, which is an
//! operator identity. Hermiticity is *not* imposed, so the Hermiticity figure
//! in [`Checks`] is a measurement of the arithmetic and not a tautology.
//!
//! # Limits
//!
//! [`MAX_SPIN_ORBITALS`] spin orbitals. The two-particle matrix is dense,
//! `n⁴` complex numbers.

use std::collections::BTreeSet;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum, jordan_wigner};
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::observable::{Estimate, Observable};
use crate::readout::SpatialTwoRdm;

/// Largest register whose reduced density matrices are built: the dense
/// two-particle matrix is `16⁴` complex numbers, one mebibyte, and its Pauli
/// decomposition about 36 000 distinct strings.
pub const MAX_SPIN_ORBITALS: usize = 16;

/// Largest imaginary part of an energy contraction accepted as rounding.
pub const ENERGY_IMAGINARY_TOLERANCE: f64 = 1e-9;

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "rdm".into(),
        message,
    }
}

/// The Pauli decomposition of one matrix element: the element is
/// `⟨real⟩ + i⟨imaginary⟩`.
#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    /// The Hermitian part of the operator.
    pub real: Observable,
    /// The anti-Hermitian part divided by `i`.
    pub imaginary: Observable,
}

/// The Jordan–Wigner ladder operators of a register, built once.
#[derive(Debug, Clone)]
pub struct Operators {
    spin_orbitals: usize,
    create: Vec<PauliSum>,
    destroy: Vec<PauliSum>,
}

impl Operators {
    /// The ladder operators on `spin_orbitals` qubits.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for zero or an odd number of spin orbitals —
    /// they come in α/β pairs; [`QError::Unsupported`] above
    /// [`MAX_SPIN_ORBITALS`].
    pub fn new(spin_orbitals: usize) -> Result<Self> {
        if spin_orbitals == 0 || !spin_orbitals.is_multiple_of(2) {
            return Err(invalid(format!(
                "{spin_orbitals} spin orbitals: they come in α/β pairs, so the count is even \
                 and positive"
            )));
        }
        if spin_orbitals > MAX_SPIN_ORBITALS {
            return Err(QError::Unsupported {
                what: format!("reduced density matrices on {spin_orbitals} spin orbitals"),
                hint: Some(format!(
                    "this module stops at {MAX_SPIN_ORBITALS} spin orbitals, where the dense \
                     two-particle matrix is 65 536 complex numbers"
                )),
            });
        }
        let build = |creation: bool| -> Result<Vec<PauliSum>> {
            (0..spin_orbitals)
                .map(|j| jordan_wigner::ladder(spin_orbitals, j, creation))
                .collect()
        };
        Ok(Self {
            spin_orbitals,
            create: build(true)?,
            destroy: build(false)?,
        })
    }

    /// Number of spin orbitals.
    #[must_use]
    pub const fn spin_orbitals(&self) -> usize {
        self.spin_orbitals
    }

    fn check(&self, indices: &[usize]) -> Result<()> {
        if let Some(bad) = indices.iter().find(|&&i| i >= self.spin_orbitals) {
            return Err(invalid(format!(
                "spin orbital {bad} is outside a register of {}",
                self.spin_orbitals
            )));
        }
        Ok(())
    }

    /// The decomposition of `D[i,j] = ⟨a†_j a_i⟩`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an index outside the register.
    pub fn one_body(&self, i: usize, j: usize) -> Result<Element> {
        self.check(&[i, j])?;
        let (real, imaginary) = Observable::hermitian_parts(&self.create[j].mul(&self.destroy[i]))?;
        Ok(Element { real, imaginary })
    }

    /// The decomposition of `Γ[i,j,k,l] = ⟨a†_i a†_k a_l a_j⟩`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an index outside the register.
    pub fn two_body(&self, i: usize, j: usize, k: usize, l: usize) -> Result<Element> {
        self.check(&[i, j, k, l])?;
        let operator = self.create[i]
            .mul(&self.create[k])
            .mul(&self.destroy[l])
            .mul(&self.destroy[j]);
        let (real, imaginary) = Observable::hermitian_parts(&operator)?;
        Ok(Element { real, imaginary })
    }
}

/// The one-particle matrix over spin orbitals, `D[i,j] = ⟨a†_j a_i⟩`, stored
/// row-major at `i·n + j`.
#[derive(Debug, Clone, PartialEq)]
pub struct OneRdm {
    /// Number of spin orbitals `n`.
    pub spin_orbitals: usize,
    /// Real parts.
    pub re: Vec<f64>,
    /// Imaginary parts.
    pub im: Vec<f64>,
}

impl OneRdm {
    /// The zero matrix on `spin_orbitals` spin orbitals.
    #[must_use]
    pub fn zeros(spin_orbitals: usize) -> Self {
        Self {
            spin_orbitals,
            re: vec![0.0; spin_orbitals * spin_orbitals],
            im: vec![0.0; spin_orbitals * spin_orbitals],
        }
    }

    /// `D[i,j]`.
    ///
    /// # Panics
    /// If an index is outside the matrix.
    #[must_use]
    pub fn get(&self, i: usize, j: usize) -> Complex {
        let at = i * self.spin_orbitals + j;
        Complex::new(self.re[at], self.im[at])
    }

    fn set(&mut self, i: usize, j: usize, value: Complex) {
        let at = i * self.spin_orbitals + j;
        self.re[at] = value.re;
        self.im[at] = value.im;
    }

    fn well_formed(&self) -> Result<()> {
        let n = self.spin_orbitals;
        if n == 0 || !n.is_multiple_of(2) || self.re.len() != n * n || self.im.len() != n * n {
            return Err(invalid(format!(
                "a one-particle matrix on {n} spin orbitals with {} and {} entries is malformed",
                self.re.len(),
                self.im.len()
            )));
        }
        Ok(())
    }
}

/// The two-particle matrix over spin orbitals,
/// `Γ[i,j,k,l] = ⟨a†_i a†_k a_l a_j⟩`, stored row-major at
/// `((i·n + j)·n + k)·n + l`.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoRdm {
    /// Number of spin orbitals `n`.
    pub spin_orbitals: usize,
    /// Real parts.
    pub re: Vec<f64>,
    /// Imaginary parts.
    pub im: Vec<f64>,
}

impl TwoRdm {
    /// The zero matrix on `spin_orbitals` spin orbitals.
    #[must_use]
    pub fn zeros(spin_orbitals: usize) -> Self {
        let len = spin_orbitals.pow(4);
        Self {
            spin_orbitals,
            re: vec![0.0; len],
            im: vec![0.0; len],
        }
    }

    const fn at(&self, i: usize, j: usize, k: usize, l: usize) -> usize {
        let n = self.spin_orbitals;
        ((i * n + j) * n + k) * n + l
    }

    /// `Γ[i,j,k,l]`.
    ///
    /// # Panics
    /// If an index is outside the matrix.
    #[must_use]
    pub fn get(&self, i: usize, j: usize, k: usize, l: usize) -> Complex {
        let at = self.at(i, j, k, l);
        Complex::new(self.re[at], self.im[at])
    }

    /// Write `value` to `Γ[i,j,k,l]` and its three antisymmetry partners.
    fn set_antisymmetric(&mut self, [i, j, k, l]: [usize; 4], value: Complex) {
        for (a, b, c, d, sign) in [
            (i, j, k, l, 1.0),
            (k, j, i, l, -1.0),
            (i, l, k, j, -1.0),
            (k, l, i, j, 1.0),
        ] {
            let at = self.at(a, b, c, d);
            self.re[at] = sign * value.re;
            self.im[at] = sign * value.im;
        }
    }

    fn well_formed(&self, spin_orbitals: usize) -> Result<()> {
        let len = spin_orbitals.pow(4);
        if self.spin_orbitals != spin_orbitals || self.re.len() != len || self.im.len() != len {
            return Err(invalid(format!(
                "a two-particle matrix on {} spin orbitals with {} entries does not match a \
                 one-particle matrix on {spin_orbitals}",
                self.spin_orbitals,
                self.re.len()
            )));
        }
        Ok(())
    }
}

/// Particle number and spin, contracted from the matrices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Properties {
    /// `⟨N⟩ = Σ_i D[i,i]`.
    pub particles: f64,
    /// `⟨N_α⟩`, the trace over even spin orbitals.
    pub alpha: f64,
    /// `⟨N_β⟩`, the trace over odd spin orbitals.
    pub beta: f64,
    /// `⟨S_z⟩ = (⟨N_α⟩ − ⟨N_β⟩)/2`.
    pub sz: f64,
    /// `⟨S²⟩`, which needs the two-particle matrix.
    pub s_squared: Option<f64>,
}

/// Particle number, `S_z` and — given the two-particle matrix — `⟨S²⟩`.
///
/// With `S² = S₋S₊ + S_z + S_z²`, `S₊ = Σ_p a†_pα a_pβ`:
///
/// ```text
/// ⟨S₋S₊⟩ = N_β − Σ_pq Γ[pβ,qβ,qα,pα]
/// ⟨S_z²⟩ = ¼ (N + Σ_ij s_i s_j Γ[i,i,j,j]),   s = +1 for α, −1 for β
/// ```
///
/// # Errors
/// [`QError::InvalidInput`] for malformed or mismatched matrices.
pub fn properties(one: &OneRdm, two: Option<&TwoRdm>) -> Result<Properties> {
    one.well_formed()?;
    let n = one.spin_orbitals;
    let (mut alpha, mut beta) = (0.0, 0.0);
    for i in 0..n {
        if i % 2 == 0 {
            alpha += one.get(i, i).re;
        } else {
            beta += one.get(i, i).re;
        }
    }
    let particles = alpha + beta;
    let sz = 0.5 * (alpha - beta);
    let s_squared = match two {
        None => None,
        Some(two) => {
            two.well_formed(n)?;
            let mut lowering_raising = beta;
            for p in 0..n / 2 {
                for q in 0..n / 2 {
                    lowering_raising -= two.get(2 * p + 1, 2 * q + 1, 2 * q, 2 * p).re;
                }
            }
            let mut sz_squared = particles;
            for i in 0..n {
                for j in 0..n {
                    let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                    sz_squared += sign * two.get(i, i, j, j).re;
                }
            }
            Some(lowering_raising + sz + 0.25 * sz_squared)
        }
    };
    Ok(Properties {
        particles,
        alpha,
        beta,
        sz,
        s_squared,
    })
}

/// The electronic energy
/// `Σ_pq h_pq Σ_σ ⟨a†_pσ a_qσ⟩ + ½ Σ_pqrs (pq|rs) Σ_στ Γ[pσ,qσ,rτ,sτ]`.
///
/// `one_body` is `h` over spatial orbitals and `two_body` the flat `(pq|rs)`
/// in chemists' notation at `((p·m + q)·m + r)·m + s`, as
/// `jordan_wigner::hamiltonian` takes them. Nuclear repulsion and any
/// frozen-core constant are not included.
///
/// # Errors
/// [`QError::InvalidInput`] when the arrays disagree about the orbital count
/// or hold a non-finite value, and when the contraction has an imaginary
/// part above [`ENERGY_IMAGINARY_TOLERANCE`]: the integrals then do not
/// define a Hermitian operator, and its expectation is not an energy.
pub fn energy(one: &OneRdm, two: &TwoRdm, one_body: &Matrix<f64>, two_body: &[f64]) -> Result<f64> {
    one.well_formed()?;
    two.well_formed(one.spin_orbitals)?;
    let m = one.spin_orbitals / 2;
    if one_body.rows() != m || one_body.cols() != m || two_body.len() != m.pow(4) {
        return Err(invalid(format!(
            "integrals of shape {}x{} and {} entries do not describe {m} spatial orbitals",
            one_body.rows(),
            one_body.cols(),
            two_body.len()
        )));
    }
    if one_body
        .as_slice()
        .iter()
        .chain(two_body)
        .any(|v| !v.is_finite())
    {
        return Err(invalid("an integral is not finite".into()));
    }
    let mut total = Complex::ZERO;
    for p in 0..m {
        for q in 0..m {
            let h = one_body.get(p, q);
            for spin in 0..2 {
                total += one.get(2 * q + spin, 2 * p + spin).scale(h);
            }
        }
    }
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let v = 0.5 * two_body[((p * m + q) * m + r) * m + s];
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            total += two
                                .get(2 * p + sigma, 2 * q + sigma, 2 * r + tau, 2 * s + tau)
                                .scale(v);
                        }
                    }
                }
            }
        }
    }
    if total.im.abs() > ENERGY_IMAGINARY_TOLERANCE * (1.0 + total.re.abs()) {
        return Err(invalid(format!(
            "the energy contraction has imaginary part {:e}: the integrals do not define a \
             Hermitian operator",
            total.im
        )));
    }
    Ok(total.re)
}

/// Checks on the two-particle matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoChecks {
    /// `Σ_ik Γ[i,i,k,k] = ⟨N(N − 1)⟩`.
    pub trace: f64,
    /// Largest `|Γ[i,j,k,l] − conj Γ[j,i,l,k]|`.
    pub hermiticity: f64,
    /// Largest `|Γ[i,j,k,l] + Γ[k,j,i,l]|` or `|Γ[i,j,k,l] + Γ[i,l,k,j]|`.
    pub antisymmetry: f64,
    /// Largest `|Σ_k Γ[i,j,k,k] − (N − 1) D[j,i]|` with `N = tr D`. Zero for
    /// a particle-number eigenstate, where `Σ_k a†_i a†_k a_k a_j =
    /// a†_i a_j (N − 1)` acts as a number.
    pub partial_trace: f64,
    /// `⟨N²⟩ − ⟨N⟩² = tr Γ + N − N²`; zero for a number eigenstate.
    pub number_variance: f64,
    /// Smallest pair occupation `Γ[i,i,k,k]`, which is never negative.
    pub min_pair_occupation: f64,
}

/// Necessary conditions a pair of reduced density matrices must meet.
///
/// These are *necessary* N-representability conditions, not sufficient ones:
/// passing them does not certify that the matrices come from a state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Checks {
    /// `tr D = ⟨N⟩`.
    pub trace: f64,
    /// Largest `|D[i,j] − conj D[j,i]|`.
    pub hermiticity: f64,
    /// Smallest eigenvalue of the Hermitian part of `D`; at least 0.
    pub min_occupation: f64,
    /// Largest eigenvalue of the Hermitian part of `D`; at most 1.
    pub max_occupation: f64,
    /// The two-particle checks, when that matrix was supplied.
    pub two: Option<TwoChecks>,
}

impl Checks {
    /// The conditions violated by more than `tolerance`, in words.
    ///
    /// For an exact matrix a small tolerance is right. For an estimated one,
    /// violations of the order of the standard errors are expected: an
    /// unbiased estimate of an extreme point lies outside the set half the
    /// time.
    #[must_use]
    pub fn violations(&self, tolerance: f64) -> Vec<String> {
        let mut out = Vec::new();
        if self.hermiticity > tolerance {
            out.push(format!("D is not Hermitian by {:e}", self.hermiticity));
        }
        if self.min_occupation < -tolerance {
            out.push(format!("an occupation is {:e} < 0", self.min_occupation));
        }
        if self.max_occupation > 1.0 + tolerance {
            out.push(format!("an occupation is {:e} > 1", self.max_occupation));
        }
        if let Some(two) = &self.two {
            if two.hermiticity > tolerance {
                out.push(format!("Γ is not Hermitian by {:e}", two.hermiticity));
            }
            if two.antisymmetry > tolerance {
                out.push(format!("Γ is not antisymmetric by {:e}", two.antisymmetry));
            }
            if two.min_pair_occupation < -tolerance {
                out.push(format!(
                    "a pair occupation is {:e} < 0",
                    two.min_pair_occupation
                ));
            }
            if two.partial_trace > tolerance {
                out.push(format!(
                    "the partial trace of Γ misses (N − 1)·D by {:e} (expected when the state \
                     is not a particle-number eigenstate; its number variance is {:e})",
                    two.partial_trace, two.number_variance
                ));
            }
        }
        out
    }
}

fn two_checks(one: &OneRdm, two: &TwoRdm, trace: f64) -> TwoChecks {
    let n = one.spin_orbitals;
    let mut out = TwoChecks {
        trace: 0.0,
        hermiticity: 0.0,
        antisymmetry: 0.0,
        partial_trace: 0.0,
        number_variance: 0.0,
        min_pair_occupation: f64::INFINITY,
    };
    for i in 0..n {
        for j in 0..n {
            let mut partial = Complex::ZERO;
            for k in 0..n {
                partial += two.get(i, j, k, k);
                for l in 0..n {
                    let g = two.get(i, j, k, l);
                    out.hermiticity = out.hermiticity.max((g - two.get(j, i, l, k).conj()).abs());
                    out.antisymmetry = out
                        .antisymmetry
                        .max((g + two.get(k, j, i, l)).abs())
                        .max((g + two.get(i, l, k, j)).abs());
                }
            }
            if i == j {
                out.trace += partial.re;
            }
            let expected = one.get(j, i).scale(trace - 1.0);
            out.partial_trace = out.partial_trace.max((partial - expected).abs());
            if i != j {
                out.min_pair_occupation = out.min_pair_occupation.min(two.get(i, i, j, j).re);
            }
        }
    }
    out.number_variance = trace.mul_add(-trace, out.trace + trace);
    out
}

/// Evaluate the necessary conditions on `one` and, if given, `two`.
///
/// # Errors
/// [`QError::InvalidInput`] for malformed or mismatched matrices; the
/// refusals of the Hermitian eigensolver, including [`QError::Cancelled`].
pub fn checks(ctx: &Ctx, one: &OneRdm, two: Option<&TwoRdm>) -> Result<Checks> {
    one.well_formed()?;
    let n = one.spin_orbitals;
    let mut hermiticity: f64 = 0.0;
    let mut trace = 0.0;
    let mut symmetric = Matrix::<Complex>::square(n);
    for i in 0..n {
        trace += one.get(i, i).re;
        symmetric.set(i, i, Complex::real(one.get(i, i).re));
        for j in 0..i {
            let (a, b) = (one.get(i, j), one.get(j, i).conj());
            hermiticity = hermiticity.max((a - b).abs());
            let mean = (a + b).scale(0.5);
            symmetric.set(i, j, mean);
            symmetric.set(j, i, mean.conj());
        }
        hermiticity = hermiticity.max(one.get(i, i).im.abs());
    }
    let (occupations, _) = hermitian::eigh(ctx, &symmetric)?;
    let two = match two {
        None => None,
        Some(two) => {
            two.well_formed(n)?;
            Some(two_checks(one, two, trace))
        }
    };
    Ok(Checks {
        trace,
        hermiticity,
        min_occupation: occupations.first().copied().unwrap_or(0.0),
        max_occupation: occupations.last().copied().unwrap_or(0.0),
        two,
    })
}

/// What [`run`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Whether to build the two-particle matrix as well.
    pub two_body: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { two_body: true }
    }
}

/// The exact reduced density matrices of a state.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// `D[i,j] = ⟨a†_j a_i⟩`.
    pub one: OneRdm,
    /// `Γ[i,j,k,l] = ⟨a†_i a†_k a_l a_j⟩`, when requested.
    pub two: Option<TwoRdm>,
    /// Particle number and spin.
    pub properties: Properties,
    /// The necessary conditions, evaluated.
    pub checks: Checks,
    /// Distinct Pauli strings whose expectation values were needed.
    pub strings: usize,
}

/// Index pairs `(a, b)` with `a < b`, in lexicographic order.
fn ordered_pairs(n: usize) -> Vec<(usize, usize)> {
    (0..n)
        .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
        .collect()
}

/// Bytes [`run`] holds while it works: the decompositions (two observables of
/// up to sixteen terms an element) and the string table.
fn workspace_bytes(n: usize, two_body: bool) -> u64 {
    let pairs = n * (n - 1) / 2;
    let elements = n * n + if two_body { pairs * pairs } else { 0 };
    (elements as u64).saturating_mul(2 * 16 * 24 + 96)
}

fn evaluate(observable: &Observable, strings: &[PauliString], values: &[f64]) -> Result<f64> {
    let mut total = observable.constant();
    for (string, coefficient) in observable.terms() {
        let at = strings
            .binary_search(string)
            .map_err(|_| QError::Internal {
                location: "qemicore_estim::rdm".into(),
                message: "a decomposition string is missing from the table".into(),
            })?;
        total += coefficient * values[at];
    }
    Ok(total)
}

/// The exact one- and two-particle reduced density matrices of `state`, with
/// particle number, spin and the necessary N-representability conditions.
///
/// # Errors
/// [`QError::InvalidInput`] for a register that is empty or odd;
/// [`QError::Unsupported`] above [`MAX_SPIN_ORBITALS`];
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, state: &Statevector, options: &Options) -> Result<Output> {
    ctx.check_cancelled()?;
    let n = state.qubits();
    let operators = Operators::new(n)?;
    let _memory = Reservation::new(ctx, workspace_bytes(n, options.two_body))?;
    if options.two_body {
        ctx.memory().check(16 * (n as u64).pow(4))?;
    }

    let pairs = ordered_pairs(n);
    let mut elements = Vec::new();
    for i in 0..n {
        for j in 0..n {
            elements.push(operators.one_body(i, j)?);
        }
    }
    if options.two_body {
        for &(i, k) in &pairs {
            ctx.check_cancelled()?;
            for &(j, l) in &pairs {
                elements.push(operators.two_body(i, j, k, l)?);
            }
        }
    }

    let mut distinct = BTreeSet::new();
    for element in &elements {
        for (string, _) in element.real.terms().iter().chain(element.imaginary.terms()) {
            distinct.insert(*string);
        }
    }
    let strings: Vec<PauliString> = distinct.into_iter().collect();
    // Each expectation is a deterministic function of the state, so the
    // indexed collect is bitwise the same at every thread count.
    let values: Vec<Result<f64>> = strings
        .par_iter()
        .map(|string| {
            ctx.check_cancelled()?;
            state.expectation(string)
        })
        .collect();
    let values: Vec<f64> = values.into_iter().collect::<Result<_>>()?;

    let value = |element: &Element| -> Result<Complex> {
        Ok(Complex::new(
            evaluate(&element.real, &strings, &values)?,
            evaluate(&element.imaginary, &strings, &values)?,
        ))
    };
    let mut one = OneRdm::zeros(n);
    let mut cursor = elements.iter();
    for i in 0..n {
        for j in 0..n {
            if let Some(element) = cursor.next() {
                one.set(i, j, value(element)?);
            }
        }
    }
    let two = if options.two_body {
        let mut two = TwoRdm::zeros(n);
        for &(i, k) in &pairs {
            ctx.check_cancelled()?;
            for &(j, l) in &pairs {
                if let Some(element) = cursor.next() {
                    two.set_antisymmetric([i, j, k, l], value(element)?);
                }
            }
        }
        Some(two)
    } else {
        None
    };
    let properties = properties(&one, two.as_ref())?;
    let checks = checks(ctx, &one, two.as_ref())?;
    Ok(Output {
        one,
        two,
        properties,
        checks,
        strings: strings.len(),
    })
}

/// `N = Σ_j (1 − Z_j)/2` as an observable.
///
/// # Errors
/// As [`Operators::new`].
pub fn number_observable(spin_orbitals: usize) -> Result<Observable> {
    Operators::new(spin_orbitals)?;
    Observable::from_pauli_sum(&jordan_wigner::number(spin_orbitals)?)
}

/// `S_z = ½ Σ_p (n_pα − n_pβ)` as an observable.
///
/// # Errors
/// As [`Operators::new`].
pub fn sz_observable(spin_orbitals: usize) -> Result<Observable> {
    Operators::new(spin_orbitals)?;
    // n_j = (1 − Z_j)/2, so n_α − n_β = (Z_β − Z_α)/2.
    let terms: Vec<(PauliString, f64)> = (0..spin_orbitals)
        .map(|j| {
            let sign = if j % 2 == 0 { -0.25 } else { 0.25 };
            (PauliString::single(j, Pauli::Z), sign)
        })
        .collect();
    Observable::new(spin_orbitals, 0.0, &terms)
}

/// `S² = S₋S₊ + S_z + S_z²` as an observable.
///
/// # Errors
/// As [`Operators::new`].
pub fn spin_squared_observable(spin_orbitals: usize) -> Result<Observable> {
    let operators = Operators::new(spin_orbitals)?;
    let mut raising = PauliSum::new(spin_orbitals)?;
    let mut lowering = PauliSum::new(spin_orbitals)?;
    for p in 0..spin_orbitals / 2 {
        raising.add_sum(&operators.create[2 * p].mul(&operators.destroy[2 * p + 1]));
        lowering.add_sum(&operators.create[2 * p + 1].mul(&operators.destroy[2 * p]));
    }
    let sz = sz_observable(spin_orbitals)?.to_pauli_sum()?;
    let mut total = lowering.mul(&raising);
    total.add_sum(&sz);
    total.add_sum(&sz.mul(&sz));
    Observable::from_pauli_sum(&total)
}

/// Which elements an [`ObservableSet`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    /// The spin-orbital two-particle matrix.
    pub two_body: bool,
    /// The spin-summed spatial two-particle matrix
    /// `Γ_pqrs = Σ_στ Γ[pσ,qσ,rτ,sτ]`, each element as one observable so that
    /// its error bar carries the covariance of its four spin components.
    pub spatial_two_body: bool,
    /// Whether to measure imaginary parts. `false` asserts that the state has
    /// real amplitudes in the occupation basis, for which every imaginary
    /// part vanishes; the assertion is the caller's and is not checked.
    pub imaginary_parts: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    OneRe(usize, usize),
    OneIm(usize, usize),
    TwoRe([usize; 4]),
    TwoIm([usize; 4]),
    Spatial(usize),
}

/// The observables whose estimates assemble into reduced density matrices.
///
/// Symmetry is used to measure each independent component once: `D[i,j]` for
/// `i ≤ j`, and `Γ[i,j,k,l]` for `i < k`, `j < l` with the pair `(i,k)` not
/// after `(j,l)`. The remaining entries follow by Hermiticity and
/// antisymmetry.
#[derive(Debug, Clone)]
pub struct ObservableSet {
    spin_orbitals: usize,
    request: Request,
    observables: Vec<Observable>,
    slots: Vec<Slot>,
}

/// Estimated reduced density matrices with the standard error of every
/// component.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimated {
    /// The one-particle matrix.
    pub one: OneRdm,
    /// Standard errors of its real and imaginary parts, in the same layout.
    pub one_error: OneRdm,
    /// The two-particle matrix, when requested.
    pub two: Option<TwoRdm>,
    /// Standard errors of its real and imaginary parts.
    pub two_error: Option<TwoRdm>,
    /// The spin-summed spatial two-particle matrix with its standard errors,
    /// when requested.
    pub spatial_two: Option<SpatialTwoRdm>,
    /// Whether imaginary parts were assumed to vanish instead of measured.
    pub assumed_real: bool,
}

/// The images of spatial index `(p,q,r,s)` under exchange of the two
/// electrons and under Hermitian conjugation, as flat indices.
fn spatial_images(m: usize, [p, q, r, s]: [usize; 4]) -> [usize; 4] {
    let at = |a: usize, b: usize, c: usize, d: usize| ((a * m + b) * m + c) * m + d;
    [
        at(p, q, r, s),
        at(r, s, p, q),
        at(q, p, s, r),
        at(s, r, q, p),
    ]
}

impl ObservableSet {
    /// The observables for the requested matrices on `spin_orbitals` qubits.
    ///
    /// # Errors
    /// As [`Operators::new`].
    pub fn new(spin_orbitals: usize, request: &Request) -> Result<Self> {
        let operators = Operators::new(spin_orbitals)?;
        let n = spin_orbitals;
        let mut observables = Vec::new();
        let mut slots = Vec::new();
        for i in 0..n {
            for j in i..n {
                let element = operators.one_body(i, j)?;
                observables.push(element.real);
                slots.push(Slot::OneRe(i, j));
                if request.imaginary_parts && i != j {
                    observables.push(element.imaginary);
                    slots.push(Slot::OneIm(i, j));
                }
            }
        }
        if request.two_body {
            let pairs = ordered_pairs(n);
            for (a, &(i, k)) in pairs.iter().enumerate() {
                for &(j, l) in &pairs[a..] {
                    let element = operators.two_body(i, j, k, l)?;
                    observables.push(element.real);
                    slots.push(Slot::TwoRe([i, j, k, l]));
                    if request.imaginary_parts && (i, k) != (j, l) {
                        observables.push(element.imaginary);
                        slots.push(Slot::TwoIm([i, j, k, l]));
                    }
                }
            }
        }
        if request.spatial_two_body {
            let m = n / 2;
            for flat in 0..m.pow(4) {
                let index = [
                    flat / (m * m * m),
                    flat / (m * m) % m,
                    flat / m % m,
                    flat % m,
                ];
                if spatial_images(m, index).iter().any(|&image| image < flat) {
                    continue;
                }
                let [p, q, r, s] = index;
                let mut total = Observable::new(n, 0.0, &[])?;
                for sigma in 0..2 {
                    for tau in 0..2 {
                        let element = operators.two_body(
                            2 * p + sigma,
                            2 * q + sigma,
                            2 * r + tau,
                            2 * s + tau,
                        )?;
                        total = total.add_scaled(1.0, &element.real)?;
                    }
                }
                observables.push(total);
                slots.push(Slot::Spatial(flat));
            }
        }
        Ok(Self {
            spin_orbitals,
            request: *request,
            observables,
            slots,
        })
    }

    /// The observables, in the order [`ObservableSet::assemble`] expects
    /// their estimates.
    #[must_use]
    pub fn observables(&self) -> &[Observable] {
        &self.observables
    }

    /// Number of spin orbitals.
    #[must_use]
    pub const fn spin_orbitals(&self) -> usize {
        self.spin_orbitals
    }

    /// Lay the estimates out as matrices, filling the entries that symmetry
    /// determines. A symmetry partner carries the same standard error.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when `estimates` is not one per observable.
    pub fn assemble(&self, estimates: &[Estimate]) -> Result<Estimated> {
        if estimates.len() != self.observables.len() {
            return Err(invalid(format!(
                "{} estimates for {} observables",
                estimates.len(),
                self.observables.len()
            )));
        }
        let n = self.spin_orbitals;
        let m = n / 2;
        let mut one = OneRdm::zeros(n);
        let mut one_error = OneRdm::zeros(n);
        let mut two = self.request.two_body.then(|| TwoRdm::zeros(n));
        let mut two_error = self.request.two_body.then(|| TwoRdm::zeros(n));
        let mut spatial = self
            .request
            .spatial_two_body
            .then(|| SpatialTwoRdm::zeros(m));
        for (slot, estimate) in self.slots.iter().zip(estimates) {
            match *slot {
                Slot::OneRe(i, j) => {
                    for at in [i * n + j, j * n + i] {
                        one.re[at] = estimate.value;
                        one_error.re[at] = estimate.standard_error;
                    }
                }
                Slot::OneIm(i, j) => {
                    one.im[i * n + j] = estimate.value;
                    one.im[j * n + i] = -estimate.value;
                    one_error.im[i * n + j] = estimate.standard_error;
                    one_error.im[j * n + i] = estimate.standard_error;
                }
                Slot::TwoRe(index) | Slot::TwoIm(index) => {
                    let (Some(two), Some(two_error)) = (two.as_mut(), two_error.as_mut()) else {
                        continue;
                    };
                    let imaginary = matches!(slot, Slot::TwoIm(_));
                    fill_two(two, index, estimate.value, imaginary, false);
                    fill_two(two_error, index, estimate.standard_error, imaginary, true);
                }
                Slot::Spatial(flat) => {
                    let Some(spatial) = spatial.as_mut() else {
                        continue;
                    };
                    let index = [
                        flat / (m * m * m),
                        flat / (m * m) % m,
                        flat / m % m,
                        flat % m,
                    ];
                    for image in spatial_images(m, index) {
                        spatial.values[image] = estimate.value;
                        spatial.errors[image] = estimate.standard_error;
                    }
                }
            }
        }
        Ok(Estimated {
            one,
            one_error,
            two,
            two_error,
            spatial_two: spatial,
            assumed_real: !self.request.imaginary_parts,
        })
    }
}

/// Write one measured component of `Γ[i,j,k,l]` to all eight entries that
/// antisymmetry and Hermiticity tie to it. With `magnitude` the value is a
/// standard error and every sign is positive.
fn fill_two(
    two: &mut TwoRdm,
    [i, j, k, l]: [usize; 4],
    value: f64,
    imaginary: bool,
    magnitude: bool,
) {
    let antisymmetric = |index: [usize; 4]| {
        let [a, b, c, d] = index;
        [
            ([a, b, c, d], 1.0),
            ([c, b, a, d], -1.0),
            ([a, d, c, b], -1.0),
            ([c, d, a, b], 1.0),
        ]
    };
    // The conjugate block: Γ[j,i,l,k] = conj Γ[i,j,k,l].
    for (block, conjugate) in [([i, j, k, l], 1.0), ([j, i, l, k], -1.0)] {
        for ([a, b, c, d], sign) in antisymmetric(block) {
            let at = two.at(a, b, c, d);
            let signed = if magnitude {
                value
            } else if imaginary {
                sign * conjugate * value
            } else {
                sign * value
            };
            if imaginary {
                two.im[at] = signed;
            } else {
                two.re[at] = signed;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_operator_element_is_half_one_minus_z() {
        let operators = Operators::new(4).unwrap();
        let element = operators.one_body(2, 2).unwrap();
        assert!((element.real.constant() - 0.5).abs() < 1e-15);
        assert_eq!(
            element.real.terms(),
            &[(PauliString::single(2, Pauli::Z), -0.5)]
        );
        assert!(element.imaginary.terms().is_empty());
        // A hopping element: real part ¼(XZX + YZY)-like, two strings each.
        let hop = operators.one_body(0, 2).unwrap();
        assert_eq!(hop.real.terms().len(), 2);
        assert_eq!(hop.imaginary.terms().len(), 2);
        assert!(hop.imaginary.terms().iter().all(|(s, _)| s.y_count() == 1));
    }

    #[test]
    fn repeated_indices_give_the_zero_operator() {
        let operators = Operators::new(4).unwrap();
        let element = operators.two_body(1, 0, 1, 2).unwrap();
        assert!(element.real.terms().is_empty() && element.imaginary.terms().is_empty());
        assert!(operators.two_body(0, 1, 2, 4).is_err());
        assert!(operators.one_body(4, 0).is_err());
    }

    #[test]
    fn registers_that_cannot_hold_spin_pairs_are_refused() {
        assert!(matches!(
            Operators::new(0),
            Err(QError::InvalidInput { .. })
        ));
        assert!(matches!(
            Operators::new(3),
            Err(QError::InvalidInput { .. })
        ));
        assert!(matches!(
            Operators::new(MAX_SPIN_ORBITALS + 2),
            Err(QError::Unsupported { .. })
        ));
        assert!(Operators::new(MAX_SPIN_ORBITALS).is_ok());
    }

    #[test]
    fn spatial_images_close_under_the_symmetries() {
        let m = 3;
        for flat in 0..m * m * m * m {
            let index = [flat / 27, flat / 9 % 3, flat / 3 % 3, flat % 3];
            let images = spatial_images(m, index);
            assert_eq!(images[0], flat);
            for image in images {
                let back = [image / 27, image / 9 % 3, image / 3 % 3, image % 3];
                let mut again = spatial_images(m, back);
                let mut first = images;
                again.sort_unstable();
                first.sort_unstable();
                assert_eq!(again, first);
            }
        }
    }
}
