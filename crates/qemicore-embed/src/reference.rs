//! The determinant every embedding starts from — closed shell, or with
//! separate α and β orbitals for [`crate::udmet`] — and its checks.

use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

/// Largest deviation of `CᵀSC` from the identity that still counts as an
/// orthonormal orbital set.
pub(crate) const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

/// A closed-shell reference determinant, the Hamiltonian it lives in, and
/// where its basis functions sit.
///
/// Everything is in the atomic-orbital basis except the orbitals themselves.
/// The one-electron matrix is whatever the reference was converged with. The
/// determinant may be Hartree–Fock or Kohn–Sham; which of the two it is
/// matters to the method that reads it and is said there.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// Two-electron integrals `(μν|λσ)`, chemists' notation, flat `nbf⁴`,
    /// indexed `((μ·n + ν)·n + λ)·n + σ`.
    pub eri: &'a [f64],
    /// Orbital coefficients, `nbf × nmo`, orbitals in columns, occupied
    /// columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Occupied α orbitals: columns `..alpha`.
    pub alpha: usize,
    /// Occupied β orbitals. Equal to `alpha` for the closed shell every
    /// method here implements; anything else is refused by name.
    pub beta: usize,
    /// The atom each basis function is centred on, one entry per function;
    /// see [`crate::fragment::function_atoms`].
    pub function_atoms: &'a [usize],
    /// Atoms in the molecule; every entry of `function_atoms` is below it.
    pub atoms: usize,
    /// Nuclear repulsion energy, added once to every total energy.
    pub nuclear_repulsion: f64,
}

/// The sizes of a validated reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Shape {
    /// Atomic-orbital basis functions.
    pub(crate) nbf: usize,
    /// Molecular orbitals.
    pub(crate) nmo: usize,
    /// Doubly occupied orbitals.
    pub(crate) occupied: usize,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "embed.reference".into(),
        message,
    }
}

impl Reference<'_> {
    /// Decide everything the sizes and the matrices decide.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for an open-shell reference;
    /// [`QError::InvalidInput`] for arrays that disagree with one another,
    /// non-finite or asymmetric matrices, an atom map that does not cover the
    /// basis, no occupied orbital, or orbitals that are not orthonormal in the
    /// supplied overlap.
    pub(crate) fn validate(&self, method: &str) -> Result<Shape> {
        if self.alpha != self.beta {
            return Err(QError::Unsupported {
                what: format!(
                    "{method} on an open-shell reference: {} alpha and {} beta occupied orbitals",
                    self.alpha, self.beta
                ),
                hint: Some(
                    "only closed-shell determinants are embedded; an unrestricted or \
                     restricted-open-shell reference needs spin-resolved bath and projector \
                     constructions that are not implemented"
                        .into(),
                ),
            });
        }
        let nbf = self.coefficients.rows();
        let nmo = self.coefficients.cols();
        if nbf == 0 || nmo == 0 || nmo > nbf {
            return Err(invalid(format!(
                "{nmo} molecular orbitals over {nbf} basis functions"
            )));
        }
        for (name, matrix) in [
            ("core Hamiltonian", self.core_hamiltonian),
            ("overlap", self.overlap),
        ] {
            if matrix.rows() != nbf || matrix.cols() != nbf {
                return Err(invalid(format!(
                    "the {name} matrix is {}x{}, not {nbf}x{nbf}",
                    matrix.rows(),
                    matrix.cols()
                )));
            }
            if !matrix.all_finite() {
                return Err(invalid(format!(
                    "the {name} matrix has a non-finite element"
                )));
            }
            if !matrix.is_symmetric(1e-10 * matrix.max_abs().max(1.0)) {
                return Err(invalid(format!("the {name} matrix is not symmetric")));
            }
        }
        if !self.coefficients.all_finite() || !self.nuclear_repulsion.is_finite() {
            return Err(invalid(
                "the orbital coefficients or the nuclear repulsion are not finite".into(),
            ));
        }
        if nbf.checked_pow(4) != Some(self.eri.len()) {
            return Err(invalid(format!(
                "the integral array holds {} elements, not nbf^4 for {nbf} basis functions",
                self.eri.len()
            )));
        }
        if self.eri.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "the integral array has a non-finite element".into(),
            ));
        }
        if self.function_atoms.len() != nbf {
            return Err(invalid(format!(
                "the atom map names {} basis functions, the basis has {nbf}",
                self.function_atoms.len()
            )));
        }
        if let Some(&atom) = self.function_atoms.iter().find(|&&a| a >= self.atoms) {
            return Err(invalid(format!(
                "the atom map names atom {atom}, the molecule has {}",
                self.atoms
            )));
        }
        let occupied = self.alpha;
        if occupied == 0 || occupied > nmo {
            return Err(invalid(format!(
                "{occupied} occupied orbitals out of {nmo}"
            )));
        }
        let deviation = self.orthonormality_error()?;
        if deviation.is_nan() || deviation > ORTHONORMALITY_TOLERANCE {
            return Err(invalid(format!(
                "the orbitals are not orthonormal in the supplied overlap: CᵀSC differs from \
                 the identity by {deviation:.3e}, above {ORTHONORMALITY_TOLERANCE:e}"
            )));
        }
        Ok(Shape { nbf, nmo, occupied })
    }

    /// Largest deviation of `CᵀSC` from the identity.
    fn orthonormality_error(&self) -> Result<f64> {
        let sc = self.overlap.matmul(self.coefficients)?;
        let csc = self.coefficients.transpose().matmul(&sc)?;
        let mut worst = 0.0_f64;
        for p in 0..csc.rows() {
            for q in 0..csc.cols() {
                let target = if p == q { 1.0 } else { 0.0 };
                worst = worst.max((csc.get(p, q) - target).abs());
            }
        }
        Ok(worst)
    }

    /// The per-spin density of the occupied orbitals, `C_occ C_occᵀ`.
    pub(crate) fn density(&self, occupied: usize) -> Matrix<f64> {
        occupied_density(self.coefficients, occupied)
    }
}

/// `C_occ C_occᵀ` over the first `occupied` columns of `coefficients`.
fn occupied_density(coefficients: &Matrix<f64>, occupied: usize) -> Matrix<f64> {
    let nbf = coefficients.rows();
    let mut density = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..=mu {
            let mut acc = 0.0;
            for k in 0..occupied {
                acc += coefficients.get(mu, k) * coefficients.get(nu, k);
            }
            density.set(mu, nu, acc);
            density.set(nu, mu, acc);
        }
    }
    density
}

/// A single determinant with separate α and β orbitals — unrestricted
/// Hartree–Fock, or a closed shell passed through
/// [`UnrestrictedReference::from_restricted`] — the Hamiltonian it lives in,
/// and where its basis functions sit.
///
/// As [`Reference`], everything is in the atomic-orbital basis except the
/// orbitals. Either spin may hold more electrons than the other, and either
/// may hold none, but not both.
#[derive(Debug, Clone, Copy)]
pub struct UnrestrictedReference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// Two-electron integrals `(μν|λσ)`, chemists' notation, flat `nbf⁴`.
    pub eri: &'a [f64],
    /// α orbital coefficients, `nbf × nmo`, occupied columns first.
    pub alpha_coefficients: &'a Matrix<f64>,
    /// β orbital coefficients, the shape of the α ones.
    pub beta_coefficients: &'a Matrix<f64>,
    /// Occupied α orbitals: columns `..alpha` of the α coefficients.
    pub alpha: usize,
    /// Occupied β orbitals: columns `..beta` of the β coefficients.
    pub beta: usize,
    /// The atom each basis function is centred on.
    pub function_atoms: &'a [usize],
    /// Atoms in the molecule.
    pub atoms: usize,
    /// Nuclear repulsion energy, added once to every total energy.
    pub nuclear_repulsion: f64,
}

impl<'a> UnrestrictedReference<'a> {
    /// A closed-shell reference in the unrestricted form: both spins read
    /// the same orbitals and occupation.
    #[must_use]
    pub fn from_restricted(reference: &Reference<'a>) -> Self {
        Self {
            core_hamiltonian: reference.core_hamiltonian,
            overlap: reference.overlap,
            eri: reference.eri,
            alpha_coefficients: reference.coefficients,
            beta_coefficients: reference.coefficients,
            alpha: reference.alpha,
            beta: reference.beta,
            function_atoms: reference.function_atoms,
            atoms: reference.atoms,
            nuclear_repulsion: reference.nuclear_repulsion,
        }
    }

    /// Decide everything the sizes and the matrices decide: each spin's
    /// orbitals pass [`Reference`]'s checks, and the occupations fit.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for everything [`Reference`] refuses other
    /// than its occupation, β orbitals of another shape than the α ones, an
    /// occupation above the orbital count, or no electron at all.
    pub(crate) fn validate(&self) -> Result<[usize; 2]> {
        let nmo = self.alpha_coefficients.cols();
        if self.beta_coefficients.rows() != self.alpha_coefficients.rows()
            || self.beta_coefficients.cols() != nmo
        {
            return Err(invalid(format!(
                "the alpha orbitals are {}x{} and the beta orbitals {}x{}",
                self.alpha_coefficients.rows(),
                nmo,
                self.beta_coefficients.rows(),
                self.beta_coefficients.cols()
            )));
        }
        for coefficients in [self.alpha_coefficients, self.beta_coefficients] {
            // The whole orbital set as "occupied": every check of the
            // closed-shell reference but the occupation, which is decided
            // below per spin.
            Reference {
                core_hamiltonian: self.core_hamiltonian,
                overlap: self.overlap,
                eri: self.eri,
                coefficients,
                alpha: nmo,
                beta: nmo,
                function_atoms: self.function_atoms,
                atoms: self.atoms,
                nuclear_repulsion: self.nuclear_repulsion,
            }
            .validate("unrestricted embedding")?;
        }
        if self.alpha > nmo || self.beta > nmo || self.alpha + self.beta == 0 {
            return Err(invalid(format!(
                "{} alpha and {} beta occupied orbitals out of {nmo}",
                self.alpha, self.beta
            )));
        }
        Ok([self.alpha, self.beta])
    }

    /// The per-spin atomic-orbital densities `[P_α, P_β]`.
    pub(crate) fn densities(&self) -> [Matrix<f64>; 2] {
        [
            occupied_density(self.alpha_coefficients, self.alpha),
            occupied_density(self.beta_coefficients, self.beta),
        ]
    }
}
