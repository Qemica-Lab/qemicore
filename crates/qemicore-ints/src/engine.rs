//! The `IntegralEngine` trait.
//!
//! This is the FFI boundary *and* the swap point (libcint today, native later),
//! so getting the shape wrong means rewriting both backends. Three requirements
//! that a first-cut trait usually misses are built in from the start:
//!
//! 1. **Batched, not per-integral.** A `fn eri(i, j, k, l) -> f64` costs a
//!    virtual call per integral and is unusable at any real size. Evaluation is
//!    per shell pair / shell quartet, writing into a caller-provided buffer so
//!    the hot loop allocates nothing.
//! 2. **Screening is part of the trait.** Without it no Fock build is
//!    competitive, and it cannot be bolted on from outside because only the
//!    engine knows its own cost model.
//! 3. **Derivative order is a parameter.** HF/DFT analytic
//!    gradients need it, and adding a derivative argument later would be a
//!    breaking change to every backend.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;

/// Which one-electron operator to evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneElectronOperator {
    /// Overlap `⟨μ|ν⟩`.
    Overlap,
    /// Kinetic energy `⟨μ|-½∇²|ν⟩`.
    Kinetic,
    /// Nuclear attraction `⟨μ|Σ_A -Z_A/|r-R_A||ν⟩`.
    NuclearAttraction,
    /// One Cartesian component of the position, `⟨μ|r_k|ν⟩`, about the
    /// coordinate origin. The electronic dipole is `−Σ P_μν ⟨μ|r|ν⟩`; a
    /// consumer that wants another origin shifts by the total charge times the
    /// displacement, which is exact and needs no second integral.
    Dipole(Axis),
    /// `⟨μ|r_k r_l|ν⟩` about the coordinate origin: a second moment, the
    /// quadrupole's ingredient. Symmetric in the two axes.
    SecondMoment(Axis, Axis),
    /// `⟨μ|r_k r_l r_m|ν⟩` about the coordinate origin: a third moment, the
    /// octupole's ingredient. Symmetric under every permutation of the axes,
    /// so ten of the twenty-seven components are distinct — [`Axis::TRIPLES`].
    ThirdMoment(Axis, Axis, Axis),
    /// `⟨μ|r_i r_j r_k r_l|ν⟩` about the coordinate origin.
    /// The hexadecapole ingredient, symmetric in all four axes.
    FourthMoment(Axis, Axis, Axis, Axis),
    /// `⟨μ|x^a y^b z^c|ν⟩` about the coordinate origin, powers `[a,b,c]`.
    /// Total degree must not exceed [`MAX_CARTESIAN_MOMENT_RANK`]; degree zero
    /// is overlap. Native engines support values, not nuclear derivatives.
    CartesianMoment([u8; 3]),
}

/// Validated upper degree of the native Cartesian moment recurrence.
/// This bounds scratch and the tested floating-point projection domain; it is
/// not a mathematical limit on Gaussian moments.
pub const MAX_CARTESIAN_MOMENT_RANK: u8 = 12;

impl OneElectronOperator {
    pub(crate) fn validate(self) -> Result<()> {
        if let Self::CartesianMoment(powers) = self {
            let rank: u16 = powers.into_iter().map(u16::from).sum();
            if rank > u16::from(MAX_CARTESIAN_MOMENT_RANK) {
                return Err(qemicore_common::QError::InvalidInput {
                    field: "integrals.cartesian_moment.powers".into(),
                    message: format!("total degree must be at most {MAX_CARTESIAN_MOMENT_RANK}"),
                });
            }
        }
        Ok(())
    }
}

/// A Cartesian axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// `x`.
    X,
    /// `y`.
    Y,
    /// `z`.
    Z,
}

impl Axis {
    /// The three axes in order.
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];
    /// The fifteen distinct fourth-rank components, in lexicographic order.
    pub const QUADRUPLES: [(Self, Self, Self, Self); 15] = [
        (Self::X, Self::X, Self::X, Self::X),
        (Self::X, Self::X, Self::X, Self::Y),
        (Self::X, Self::X, Self::X, Self::Z),
        (Self::X, Self::X, Self::Y, Self::Y),
        (Self::X, Self::X, Self::Y, Self::Z),
        (Self::X, Self::X, Self::Z, Self::Z),
        (Self::X, Self::Y, Self::Y, Self::Y),
        (Self::X, Self::Y, Self::Y, Self::Z),
        (Self::X, Self::Y, Self::Z, Self::Z),
        (Self::X, Self::Z, Self::Z, Self::Z),
        (Self::Y, Self::Y, Self::Y, Self::Y),
        (Self::Y, Self::Y, Self::Y, Self::Z),
        (Self::Y, Self::Y, Self::Z, Self::Z),
        (Self::Y, Self::Z, Self::Z, Self::Z),
        (Self::Z, Self::Z, Self::Z, Self::Z),
    ];
    /// The ten distinct axis triples, in the order a symmetric third-rank
    /// tensor's independent components are usually listed: the three repeated
    /// axes first, then the mixed ones.
    pub const TRIPLES: [(Self, Self, Self); 10] = [
        (Self::X, Self::X, Self::X),
        (Self::Y, Self::Y, Self::Y),
        (Self::Z, Self::Z, Self::Z),
        (Self::X, Self::X, Self::Y),
        (Self::X, Self::X, Self::Z),
        (Self::X, Self::Y, Self::Y),
        (Self::Y, Self::Y, Self::Z),
        (Self::X, Self::Z, Self::Z),
        (Self::Y, Self::Z, Self::Z),
        (Self::X, Self::Y, Self::Z),
    ];
    /// The six distinct axis pairs, diagonal first: `xx yy zz xy xz yz`.
    pub const PAIRS: [(Self, Self); 6] = [
        (Self::X, Self::X),
        (Self::Y, Self::Y),
        (Self::Z, Self::Z),
        (Self::X, Self::Y),
        (Self::X, Self::Z),
        (Self::Y, Self::Z),
    ];

    /// `0`, `1` or `2`.
    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// Derivative order requested from an integral evaluation.
///
/// Present in the signature from the first commit even though only
/// [`Derivative::Value`] is implemented, because widening it later would break
/// every backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Derivative {
    /// The integral itself.
    #[default]
    Value,
    /// First derivatives with respect to nuclear coordinates.
    First,
}

/// Screening decision for a shell pair or quartet.
#[derive(Debug, Clone, Copy)]
pub struct Screening {
    /// Integrals whose Schwarz bound falls below this are treated as zero.
    pub threshold: f64,
}

impl Default for Screening {
    fn default() -> Self {
        // Tight enough that screening does not perturb a 1e-8 SCF convergence.
        Self { threshold: 1e-12 }
    }
}

/// Which kernel the native engine evaluates four-centre Coulomb integrals
/// with.
///
/// The choice is opt-in: [`EriKernel::Scalar`] is the default and is every
/// integral this crate produced before the choice existed, to the bit. The
/// two kernels evaluate the same integrals over the same primitive pairs and
/// screen with the same Schwarz bounds; they differ in summation order, so
/// their arrays agree to rounding (`1e-12` absolute or `1e-11` relative per
/// integral, held by the tests) and not to the bit. Select one through
/// [`crate::MdEngine::with_kernel`], [`crate::MdEngine::eri_packed_kernel`]
/// or [`crate::Direct::with_kernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EriKernel {
    /// The primitive-quartet-at-a-time McMurchie–Davidson kernel.
    #[default]
    Scalar,
    /// The matrix-form McMurchie–Davidson kernel: per-pair Hermite expansion
    /// matrices, Hermite integrals built for a run of primitive quartets at
    /// once over a batched Boys ladder, and matrix-product contractions.
    /// Coulomb values only.
    Matrix,
}

/// Evaluates molecular integrals over a basis.
///
/// Implementations must agree to within the tolerance stated in the validation
/// suite; the pure-Rust backend is the source of truth.
pub trait IntegralEngine: Send + Sync {
    /// Name recorded in provenance, e.g. `native-s` or `libcint`.
    fn name(&self) -> &'static str;

    /// Full one-electron matrix in the AO basis, column-major, `nbf x nbf`.
    ///
    /// # Errors
    /// Returns an error if the operator or derivative order is unsupported, or
    /// if the calculation is cancelled.
    fn one_electron(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        operator: OneElectronOperator,
        derivative: Derivative,
    ) -> Result<qemicore_tensor::dense::Matrix<f64>>;

    /// All two-electron repulsion integrals in chemists' notation `(μν|λσ)`,
    /// stored as a flat `nbf⁴` array indexed by
    /// `((μ·n + ν)·n + λ)·n + σ`.
    ///
    /// This dense form is a convenience for small systems. The
    /// production paths are integral-direct Fock builds and density fitting;
    /// the [`crate::two_electron`] contraction helper is
    /// written so both share one code path.
    ///
    /// # Errors
    /// Returns an error if the basis is unsupported, the allocation exceeds the
    /// memory budget, or the calculation is cancelled.
    fn eri_dense(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Vec<f64>>;

    /// The same integrals stored once per 8-fold symmetry class
    /// ([`crate::packed`]), or `None` when this engine has no packed path.
    ///
    /// An engine that returns `Some` promises that unpacking the result
    /// ([`crate::PackedEri::full`]) is bitwise its [`Self::eri_dense`] array,
    /// so a caller may switch storage without changing any integral. The
    /// default is `None`, which keeps every wrapping or test engine — one
    /// that overrides `eri_dense` to count, refuse or alter the integrals —
    /// on its own dense path instead of silently bypassing it.
    ///
    /// # Errors
    /// As [`Self::eri_dense`].
    fn eri_packed(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        derivative: Derivative,
    ) -> Result<Option<crate::packed::PackedEri>> {
        let _ = (ctx, basis, screening, derivative);
        Ok(None)
    }

    /// The handle an integral-direct Fock build over this engine's
    /// four-centre integrals goes through. The default is
    /// [`crate::Direct::new`], the handle every direct build had before an
    /// engine could choose; an engine with another four-centre kernel
    /// returns the handle that evaluates with it.
    ///
    /// # Errors
    /// As [`crate::Direct::new`].
    fn direct(&self, ctx: &Ctx, basis: &BasisSet, screening: Screening) -> Result<crate::Direct> {
        crate::Direct::new(ctx, basis, screening)
    }
}

/// Index into the flat ERI array.
#[must_use]
pub const fn eri_index(n: usize, i: usize, j: usize, k: usize, l: usize) -> usize {
    ((i * n + j) * n + k) * n + l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eri_index_is_row_major_over_four_indices() {
        assert_eq!(eri_index(2, 0, 0, 0, 0), 0);
        assert_eq!(eri_index(2, 0, 0, 0, 1), 1);
        assert_eq!(eri_index(2, 0, 0, 1, 0), 2);
        assert_eq!(eri_index(2, 1, 1, 1, 1), 15);
    }

    #[test]
    fn default_screening_is_tighter_than_scf_convergence() {
        assert!(Screening::default().threshold < 1e-8);
    }
}
