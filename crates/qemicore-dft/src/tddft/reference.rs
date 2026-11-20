//! The closed-shell reference an excitation calculation is built on.
//!
//! [`Reference`] is representation-independent: it takes an overlap, a Fock
//! matrix, orbitals, a two-electron contraction provider and an optional
//! exchange-correlation response kernel, and checks what it is given —
//! orthonormality in the metric and stationarity of the determinant — before
//! anything is solved. [`Molecular`] builds those inputs for an all-electron
//! molecular RHF/RKS result, rebuilding the Fock matrix from the determinant
//! itself (not from the SCF's last density iterate) the way the
//! coupled-perturbed response does.
//!
//! # Another one-electron Hamiltonian
//!
//! The excitation operators take the reference's orbital energies and its
//! two-electron interaction and nothing else, so a reference optimised with
//! a different one-electron Hamiltonian — the spin-free X2C-1e core of
//! [`qemicore_scf::x2c::Rhf`], recontracted into the original AO basis — is
//! described completely by that core: [`Determinant::with_core_hamiltonian`]
//! hands it over and [`Molecular::from_determinant`] builds the Fock matrix
//! `h + J − ½K` from it instead of `T + V`. Two-electron integrals, the
//! overlap and the position matrices stay the ordinary ones, as in the X2C
//! SCF itself (the two-electron and property picture changes are not
//! applied). The stationarity check of [`Reference::new`] is what certifies
//! that the core and the orbitals belong together: a nonrelativistic `T + V`
//! with X2C orbitals is refused, and the reverse.
//!
//! # Canonical orbitals
//!
//! The occupied and the virtual block of the Fock matrix are diagonalized
//! here and the orbitals rotated accordingly. For a converged SCF this is the
//! identity up to the SCF's own residual; doing it anyway makes `A − B` of a
//! pure functional exactly diagonal, and makes every result independent of
//! how the caller's orbitals were rotated within either block. Within a
//! degenerate shell the rotated orbitals are whatever the eigensolver
//! returns: amplitudes of single orbital pairs in such a shell are then not
//! unique, as they never are; energies, norms and intensities are.

use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::repulsion::Linearized;
use qemicore_ints::{Axis, Derivative, IntegralEngine, OneElectronOperator, Repulsion};
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::fock::{Density as FockDensity, FockContribution, FockResponse};
use qemicore_scf::rhf::RhfResult;
use qemicore_tensor::{dense::Matrix, linalg, mean_field::TwoElectron, workspace::Reservation};

use super::OutOfScope;
use crate::contribution::XcContribution;

/// Largest Frobenius norm of the virtual–occupied Fock block, relative to
/// `max(1, ‖F‖)`, for a determinant to count as converged. The value the
/// coupled-perturbed solvers use.
pub const STATIONARITY_TOLERANCE: f64 = 1e-6;

/// Largest element of `Cᵀ S C − 1` for orbitals to count as orthonormal.
pub const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("tddft.reference.{field}"),
        message: message.into(),
    }
}

/// What a [`Reference`] is built from.
#[derive(Clone, Copy)]
pub struct Input<'a> {
    /// AO overlap matrix.
    pub overlap: &'a Matrix<f64>,
    /// AO Fock (Kohn–Sham) matrix at the reference determinant, including the
    /// exchange-correlation potential and the retained fraction of exchange.
    pub fock: &'a Matrix<f64>,
    /// Real orbitals, functions by orbitals, occupied columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// The two-electron interaction: `J` and `K` of trial densities come from
    /// its `build_j`, `build_jk`, `build_exchange_general` and
    /// `build_exchange_antisymmetric`.
    pub interaction: &'a dyn TwoElectron<Value = f64>,
    /// The exchange-correlation response kernel, or `None` for Hartree–Fock.
    /// Its [`FockContribution::exact_exchange`] is the exchange fraction.
    pub kernel: Option<&'a dyn FockResponse>,
    /// AO position matrices `⟨μ|r_k|ν⟩`, `x`, `y`, `z`.
    pub dipoles: [&'a Matrix<f64>; 3],
}

/// A validated closed-shell reference in canonical orbitals.
///
/// Cloning copies the orbital matrices and shares the borrowed interaction,
/// kernel and environment: the way to solve the same reference with and
/// without an environment's response ([`Self::with_environment`]).
#[derive(Clone)]
pub struct Reference<'a> {
    interaction: &'a dyn TwoElectron<Value = f64>,
    kernel: Option<&'a dyn FockResponse>,
    environment: Option<&'a dyn FockResponse>,
    exact_exchange: f64,
    coefficients: Matrix<f64>,
    occupied: Matrix<f64>,
    virtuals: Matrix<f64>,
    energies: Vec<f64>,
    differences: Vec<f64>,
    half_density: Matrix<f64>,
    dipoles: [Vec<f64>; 3],
}

impl std::fmt::Debug for Reference<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reference")
            .field("occupied", &self.occupied.cols())
            .field("virtuals", &self.virtuals.cols())
            .field("exact_exchange", &self.exact_exchange)
            .field("kernel", &self.kernel.map(FockContribution::name))
            .field("environment", &self.environment.map(FockContribution::name))
            .finish_non_exhaustive()
    }
}

fn columns(matrix: &Matrix<f64>, range: std::ops::Range<usize>) -> Matrix<f64> {
    let mut out = Matrix::zeros(matrix.rows(), range.len());
    for (target, source) in range.enumerate() {
        for row in 0..matrix.rows() {
            out.set(row, target, matrix.get(row, source));
        }
    }
    out
}

/// Eigenvalues and the rotation that diagonalizes a nearly symmetric block.
fn diagonalize(ctx: &Ctx, block: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    let n = block.rows();
    let mut symmetric = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            symmetric.set(i, j, 0.5 * (block.get(i, j) + block.get(j, i)));
        }
    }
    linalg::eigh(ctx, &symmetric)
}

/// Bytes of AO-square scratch held while a reference is built.
fn construction_bytes(functions: usize) -> Result<u64> {
    (functions as u64)
        .checked_mul(functions as u64)
        .and_then(|n| n.checked_mul(16 * 8))
        .ok_or_else(|| invalid("workspace", "reference workspace overflow"))
}

/// Shape, symmetry, occupation, exchange fraction and orthonormality of an
/// [`Input`]; returns the exchange fraction.
fn validate(ctx: &Ctx, input: &Input<'_>) -> Result<f64> {
    ctx.check_cancelled()?;
    let n = input.overlap.rows();
    let orbitals = input.coefficients.cols();
    let square = |m: &Matrix<f64>| m.rows() == n && m.cols() == n && m.all_finite();
    if n == 0
        || !square(input.overlap)
        || !square(input.fock)
        || !input.dipoles.iter().all(|d| square(d))
        || input.coefficients.rows() != n
        || orbitals == 0
        || orbitals > n
        || !input.coefficients.all_finite()
    {
        return Err(invalid(
            "shape",
            "finite square AO matrices and a coefficient matrix on the same basis are required",
        ));
    }
    let symmetric = |m: &Matrix<f64>| m.is_symmetric(1e-10 * m.max_abs().max(1.0));
    if !symmetric(input.overlap)
        || !symmetric(input.fock)
        || !input.dipoles.iter().all(|d| symmetric(d))
    {
        return Err(invalid(
            "symmetry",
            "the overlap, Fock and position matrices must be symmetric",
        ));
    }
    if input.occupied == 0 || input.occupied >= orbitals {
        return Err(invalid(
            "occupied",
            format!(
                "{} occupied of {orbitals} orbitals leaves no occupied-virtual pair to excite",
                input.occupied
            ),
        ));
    }
    let exact_exchange = input.kernel.map_or(1.0, FockContribution::exact_exchange);
    if !exact_exchange.is_finite() || !(0.0..=1.0).contains(&exact_exchange) {
        return Err(invalid(
            "exact_exchange",
            "the exact-exchange fraction must be finite and in [0, 1]",
        ));
    }
    ctx.memory().check(construction_bytes(n)?)?;

    let transposed = input.coefficients.transpose();
    let metric = transposed
        .matmul(input.overlap)?
        .matmul(input.coefficients)?;
    let mut defect = 0.0_f64;
    for i in 0..orbitals {
        for j in 0..orbitals {
            let expected = if i == j { 1.0 } else { 0.0 };
            defect = defect.max((metric.get(i, j) - expected).abs());
        }
    }
    if defect > ORTHONORMALITY_TOLERANCE {
        return Err(invalid(
            "coefficients",
            format!("the orbitals are not orthonormal in the overlap (defect {defect:.3e})"),
        ));
    }
    ctx.check_cancelled()?;
    Ok(exact_exchange)
}

impl<'a> Reference<'a> {
    /// Validate the inputs and move to canonical orbitals.
    ///
    /// # Errors
    /// Refuses mismatched, nonfinite or nonsymmetric matrices, an occupation
    /// that leaves no occupied or no virtual orbital, an exchange fraction
    /// outside `[0, 1]`, orbitals that are not orthonormal in the overlap
    /// ([`ORTHONORMALITY_TOLERANCE`]) and a determinant that is not
    /// stationary ([`STATIONARITY_TOLERANCE`]) — a non-converged SCF, or a
    /// Fock matrix built with a different Hamiltonian from the orbitals'.
    /// Propagates memory admission and cancellation.
    pub fn new(ctx: &Ctx, input: Input<'a>) -> Result<Self> {
        let exact_exchange = validate(ctx, &input)?;
        let n = input.overlap.rows();
        let orbitals = input.coefficients.cols();

        let occupied = columns(input.coefficients, 0..input.occupied);
        let virtuals = columns(input.coefficients, input.occupied..orbitals);
        let fock_occupied = input.fock.matmul(&occupied)?;
        let mixing = virtuals.transpose().matmul(&fock_occupied)?;
        let scale = input.fock.norm().max(1.0);
        let gradient = mixing.norm();
        if !gradient.is_finite() || gradient > STATIONARITY_TOLERANCE * scale {
            return Err(invalid(
                "stationarity",
                format!(
                    "the reference is not a converged SCF solution of this Fock matrix: the \
                     virtual-occupied block has norm {gradient:.3e}, above \
                     {STATIONARITY_TOLERANCE:e} of the Fock norm"
                ),
            ));
        }

        let (occupied_energies, occupied_frame) =
            diagonalize(ctx, &occupied.transpose().matmul(&fock_occupied)?)?;
        let (virtual_energies, virtual_frame) = diagonalize(
            ctx,
            &virtuals
                .transpose()
                .matmul(&input.fock.matmul(&virtuals)?)?,
        )?;
        let occupied = occupied.matmul(&occupied_frame)?;
        let virtuals = virtuals.matmul(&virtual_frame)?;
        let (o, v) = (occupied.cols(), virtuals.cols());

        let mut coefficients = Matrix::zeros(n, orbitals);
        for row in 0..n {
            for i in 0..o {
                coefficients.set(row, i, occupied.get(row, i));
            }
            for a in 0..v {
                coefficients.set(row, o + a, virtuals.get(row, a));
            }
        }
        let mut differences = Vec::with_capacity(o * v);
        for epsilon_i in &occupied_energies {
            for epsilon_a in &virtual_energies {
                differences.push(epsilon_a - epsilon_i);
            }
        }
        let half_density = occupied.matmul(&occupied.transpose())?;
        let mut dipoles: [Vec<f64>; 3] = Default::default();
        for (block, ao) in dipoles.iter_mut().zip(input.dipoles) {
            *block = virtuals
                .transpose()
                .matmul(ao)?
                .matmul(&occupied)?
                .as_slice()
                .to_vec();
        }
        let mut energies = occupied_energies;
        energies.extend(virtual_energies);
        ctx.check_cancelled()?;
        Ok(Self {
            interaction: input.interaction,
            kernel: input.kernel,
            environment: None,
            exact_exchange,
            coefficients,
            occupied,
            virtuals,
            energies,
            differences,
            half_density,
            dipoles,
        })
    }

    /// Doubly occupied orbitals.
    #[must_use]
    pub fn occupied(&self) -> usize {
        self.occupied.cols()
    }

    /// Virtual orbitals.
    #[must_use]
    pub fn virtuals(&self) -> usize {
        self.virtuals.cols()
    }

    /// Occupied–virtual pairs: the dimension of every amplitude vector.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.differences.len()
    }

    /// AO basis functions.
    #[must_use]
    pub fn functions(&self) -> usize {
        self.coefficients.rows()
    }

    /// Electrons of the closed shell.
    #[must_use]
    pub fn electrons(&self) -> usize {
        2 * self.occupied()
    }

    /// The canonical orbitals the amplitudes refer to, occupied columns first.
    #[must_use]
    pub fn coefficients(&self) -> &Matrix<f64> {
        &self.coefficients
    }

    /// Canonical orbital energies, occupied first, ascending within each block.
    #[must_use]
    pub fn orbital_energies(&self) -> &[f64] {
        &self.energies
    }

    /// `ε_a − ε_i`, indexed `i * n_virtual + a`.
    #[must_use]
    pub fn differences(&self) -> &[f64] {
        &self.differences
    }

    /// The retained fraction of exact exchange.
    #[must_use]
    pub fn exact_exchange(&self) -> f64 {
        self.exact_exchange
    }

    /// Whether the reference is Hartree–Fock: no kernel and full exchange.
    #[must_use]
    pub fn is_hartree_fock(&self) -> bool {
        self.kernel.is_none()
    }

    /// Whether any exact exchange is kept, so that `A − B` is not diagonal.
    #[must_use]
    pub fn has_exchange(&self) -> bool {
        self.exact_exchange > 0.0
    }

    /// Whether every virtual orbital lies above every occupied one.
    #[must_use]
    pub fn is_aufbau(&self) -> bool {
        self.differences.iter().all(|d| *d > 0.0)
    }

    /// The occupied–virtual block of the position operator along `axis`
    /// (0, 1, 2), indexed as the amplitudes are.
    ///
    /// # Panics
    /// If `axis` is not 0, 1 or 2.
    #[must_use]
    pub fn position(&self, axis: usize) -> &[f64] {
        &self.dipoles[axis]
    }

    pub(crate) fn interaction(&self) -> &'a dyn TwoElectron<Value = f64> {
        self.interaction
    }

    pub(crate) fn kernel(&self) -> Option<&'a dyn FockResponse> {
        self.kernel
    }

    /// Add (or, with `None`, remove) an environment's linear response to the
    /// singlet `A + B`: `C_vᵀ δV_env(D, D) C_o`, the potential of the
    /// polarisation a trial transition density induces — a continuum's
    /// reaction field at the dielectric constant the caller chose. It sees
    /// the total density only, so it is never applied to triplets, whose
    /// total transition density is zero, nor to `A − B`, whose
    /// antisymmetric density has no charge distribution. Without one (the
    /// default) every product is what it was, bit for bit.
    ///
    /// The orbitals and the Fock matrix are not touched: a reference meant
    /// for an environment must already be the solution of its ground-state
    /// Fock matrix ([`Molecular::with_environment`]).
    #[must_use]
    pub fn with_environment(mut self, environment: Option<&'a dyn FockResponse>) -> Self {
        self.environment = environment;
        self
    }

    /// The environment's response kernel, if one was added.
    #[must_use]
    pub fn environment(&self) -> Option<&'a dyn FockResponse> {
        self.environment
    }

    /// The canonical occupied orbitals, functions by orbitals.
    #[must_use]
    pub fn occupied_orbitals(&self) -> &Matrix<f64> {
        &self.occupied
    }

    /// The canonical virtual orbitals, functions by orbitals.
    #[must_use]
    pub fn virtual_orbitals(&self) -> &Matrix<f64> {
        &self.virtuals
    }

    /// One spin's reference density, `C_o C_oᵀ`.
    pub(crate) fn half_density(&self) -> &Matrix<f64> {
        &self.half_density
    }

    /// `C_v κ C_oᵀ` for an amplitude vector `κ`.
    pub(crate) fn lift(&self, amplitudes: &[f64]) -> Result<Matrix<f64>> {
        if amplitudes.len() != self.dimension() {
            return Err(invalid(
                "amplitudes",
                "an amplitude vector must have one entry per occupied-virtual pair",
            ));
        }
        let block = Matrix::from_col_major(self.virtuals(), self.occupied(), amplitudes.to_vec())?;
        self.virtuals
            .matmul(&block)?
            .matmul(&self.occupied.transpose())
    }

    /// The virtual–occupied block `C_vᵀ M C_o` of an AO matrix.
    pub(crate) fn project(&self, ao: &Matrix<f64>) -> Result<Vec<f64>> {
        Ok(self
            .virtuals
            .transpose()
            .matmul(ao)?
            .matmul(&self.occupied)?
            .as_slice()
            .to_vec())
    }
}

/// The closed-shell determinant a [`Molecular`] is built around, and the
/// one-electron Hamiltonian it is stationary for.
#[derive(Debug, Clone, Copy)]
pub struct Determinant<'a> {
    /// Real orbitals, functions by orbitals, occupied columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// The AO one-electron Hamiltonian the orbitals were optimised with, in
    /// place of the `T + V` the settings describe; `None` keeps that one.
    pub core_hamiltonian: Option<&'a Matrix<f64>>,
}

impl<'a> Determinant<'a> {
    /// Replace the one-electron Hamiltonian: the whole of it, nuclear
    /// attraction included. Only a zero-field reference is accepted with an
    /// override ([`Molecular::from_determinant`]).
    #[must_use]
    pub fn with_core_hamiltonian(self, core: &'a Matrix<f64>) -> Self {
        Self {
            core_hamiltonian: Some(core),
            ..self
        }
    }
}

impl<'a> From<&'a RhfResult> for Determinant<'a> {
    fn from(scf: &'a RhfResult) -> Self {
        Self {
            coefficients: &scf.coefficients,
            occupied: scf.n_occupied,
            core_hamiltonian: None,
        }
    }
}

/// The spin-free X2C-1e RHF orbitals with the X2C core they were optimised
/// with ([`qemicore_ints::relativistic::x2c::MolecularHamiltonian::hcore`],
/// in the original contracted AO basis).
impl<'a> From<&'a qemicore_scf::x2c::Rhf<'_>> for Determinant<'a> {
    fn from(scf: &'a qemicore_scf::x2c::Rhf<'_>) -> Self {
        Self {
            coefficients: scf.coefficients(),
            occupied: scf.n_occupied(),
            core_hamiltonian: Some(&scf.hamiltonian.hcore),
        }
    }
}

/// The AO quantities of an all-electron molecular RHF/RKS result that a
/// [`Reference`] borrows: integrals, the Fock matrix of the determinant and
/// the position matrices.
pub struct Molecular<'a> {
    repulsion: Repulsion,
    overlap: Matrix<f64>,
    fock: Matrix<f64>,
    dipoles: [Matrix<f64>; 3],
    density: Matrix<f64>,
    xc: Option<&'a XcContribution>,
    _memory: Reservation<'a>,
}

impl std::fmt::Debug for Molecular<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Molecular")
            .field("functions", &self.overlap.rows())
            .field("functional", &self.xc.map(FockContribution::name))
            .finish_non_exhaustive()
    }
}

impl<'a> Molecular<'a> {
    /// Compute the integrals `settings` describes and rebuild the Fock matrix
    /// of `scf`'s determinant.
    ///
    /// `settings` and `xc` must be the ones the SCF ran with: the integral
    /// representation (dense, density-fitted or direct) is taken from
    /// `settings`, and `None` for `xc` is Hartree–Fock. A mismatch — another
    /// functional, another Hamiltonian, an SCF that did not converge — leaves
    /// a Fock matrix the orbitals are not stationary for, which
    /// [`Self::reference`] refuses.
    ///
    /// # Errors
    /// Refuses an open-shell molecule ([`OutOfScope::OpenShell`]) and an
    /// occupation that disagrees with the molecule's. Propagates integral,
    /// functional, memory and cancellation failures.
    pub fn new(
        ctx: &'a Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        engine: &dyn IntegralEngine,
        settings: ScfSettings,
        scf: &RhfResult,
        xc: Option<&'a XcContribution>,
    ) -> Result<Self> {
        Self::build(ctx, mol, basis, engine, settings, scf.into(), xc)
    }

    /// [`Self::new`] for any closed-shell determinant, with the one-electron
    /// Hamiltonian it carries ([`Determinant::core_hamiltonian`]) in place of
    /// `T + V` when it carries one — the spin-free X2C-1e reference of
    /// [`qemicore_scf::x2c::Rhf`] through `Determinant::from(&rhf)`. Without
    /// an override this is [`Self::new`], bit for bit.
    ///
    /// # Errors
    /// As [`Self::new`]; refuses an override that is not a finite symmetric
    /// matrix over the basis, and one combined with a nonzero
    /// `settings.electric_field` (the field term belongs to the replaced
    /// Hamiltonian and would be dropped).
    pub fn from_determinant(
        ctx: &'a Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        engine: &dyn IntegralEngine,
        settings: ScfSettings,
        determinant: Determinant<'_>,
        xc: Option<&'a XcContribution>,
    ) -> Result<Self> {
        Self::build(ctx, mol, basis, engine, settings, determinant, xc)
    }

    /// The Hartree–Fock reference of a converged spin-free X2C-1e RHF: its
    /// orbitals, its X2C core and the integral representation it ran with
    /// (dense, or direct when `x2c.settings.direct`), at the default
    /// screening. [`Self::reference_for`] with `Determinant::from(x2c)`
    /// validates it.
    ///
    /// # Errors
    /// As [`Self::from_determinant`].
    pub fn x2c(
        ctx: &'a Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        engine: &dyn IntegralEngine,
        x2c: &qemicore_scf::x2c::Rhf<'_>,
    ) -> Result<Self> {
        let settings = ScfSettings {
            fock: if x2c.settings.direct {
                qemicore_scf::driver::FockBuild::Direct
            } else {
                qemicore_scf::driver::FockBuild::Dense
            },
            ..ScfSettings::default()
        };
        Self::build(ctx, mol, basis, engine, settings, x2c.into(), None)
    }

    fn build(
        ctx: &'a Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        engine: &dyn IntegralEngine,
        settings: ScfSettings,
        determinant: Determinant<'_>,
        xc: Option<&'a XcContribution>,
    ) -> Result<Self> {
        if mol.multiplicity != 1 {
            return Err(OutOfScope::OpenShell.refusal());
        }
        let occupied = mol.n_occupied_closed_shell()?;
        if determinant.occupied != occupied || determinant.coefficients.cols() <= occupied {
            return Err(invalid(
                "occupied",
                "the SCF result does not describe this molecule's closed shell with at least one \
                 virtual orbital",
            ));
        }
        if let Some(core) = determinant.core_hamiltonian {
            check_core(core, basis.n_functions(), &settings)?;
        }
        let prepared = qemicore_scf::driver::prepare(ctx, mol, basis, engine, settings, occupied)?;
        let stored = match &prepared.eri {
            Repulsion::Dense(values) => values.len(),
            Repulsion::Packed(packed) => packed.values().len(),
            Repulsion::Fitted(fitted) => fitted.b.len(),
            Repulsion::FittedPacked(fitted) => fitted.b.len(),
            Repulsion::Direct(_) => 0,
        };
        let memory = Reservation::new(
            ctx,
            (stored as u64)
                .checked_mul(8)
                .ok_or_else(|| invalid("workspace", "integral storage overflow"))?,
        )?;
        let orbitals = columns(determinant.coefficients, 0..occupied);
        let half = orbitals.matmul(&orbitals.transpose())?;
        let density = half.axpy(1.0, &half)?;
        let exchange = xc.map_or(1.0, FockContribution::exact_exchange);
        let fock = {
            let interaction = prepared.eri.linearized(ctx, &[&density])?;
            let (coulomb, exchange_matrix) = interaction.build_jk(ctx, &density)?;
            let mut fock = determinant
                .core_hamiltonian
                .unwrap_or(&prepared.h_core)
                .axpy(1.0, &coulomb)?
                .axpy(-0.5 * exchange, &exchange_matrix)?;
            if let Some(xc) = xc {
                let potential =
                    FockContribution::evaluate(xc, ctx, &FockDensity::Restricted(&density))?
                        .fock
                        .ok_or_else(|| QError::Internal {
                            location: "tddft.reference".into(),
                            message: "the functional returned no potential".into(),
                        })?;
                fock = fock.axpy(1.0, potential.alpha())?;
            }
            fock
        };
        let mut dipoles = Vec::with_capacity(3);
        for axis in Axis::ALL {
            dipoles.push(engine.one_electron(
                ctx,
                mol,
                basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )?);
        }
        let dipoles: [Matrix<f64>; 3] = dipoles.try_into().map_err(|_| QError::Internal {
            location: "tddft.reference".into(),
            message: "three position matrices were expected".into(),
        })?;
        Ok(Self {
            repulsion: prepared.eri,
            overlap: prepared.overlap,
            fock,
            dipoles,
            density,
            xc,
            _memory: memory,
        })
    }

    /// Add a ground-state environment's Fock term, evaluated on the
    /// determinant's own density, to the Fock matrix the reference is
    /// validated against: the reaction field of an SCF run in a continuum,
    /// or external charges. Without this a solvated SCF's orbitals are not
    /// stationary for the rebuilt Fock matrix and [`Self::reference`]
    /// refuses them. A term that returns no Fock matrix (a continuum at
    /// `ε = 1`) leaves the Fock matrix untouched, bit for bit.
    ///
    /// # Errors
    /// Propagates the term's failures; refuses a Fock matrix of the wrong
    /// shape, a non-finite one, and one that differs between spins.
    pub fn with_environment(
        mut self,
        ctx: &Ctx,
        environment: &dyn FockContribution,
    ) -> Result<Self> {
        let evaluated = environment.evaluate(ctx, &FockDensity::Restricted(&self.density))?;
        if let Some(term) = evaluated.fock {
            let (alpha, beta) = (term.alpha(), term.beta());
            let n = self.fock.rows();
            let fits = |m: &Matrix<f64>| m.rows() == n && m.cols() == n && m.all_finite();
            if !fits(alpha) || !fits(beta) {
                return Err(invalid(
                    "environment",
                    format!(
                        "the environment {} returned a malformed or non-finite Fock term",
                        environment.name()
                    ),
                ));
            }
            if alpha.axpy(-1.0, beta)?.max_abs() != 0.0 {
                return Err(invalid(
                    "environment",
                    format!(
                        "the environment {} returned different alpha and beta Fock terms for a                          closed shell",
                        environment.name()
                    ),
                ));
            }
            self.fock = self.fock.axpy(1.0, alpha)?;
        }
        Ok(self)
    }

    /// The two-electron interaction with its screening frozen at the
    /// reference density, so that contractions of trial densities are linear.
    ///
    /// # Errors
    /// Propagates the provider's refusals and cancellation.
    pub fn interaction(&self, ctx: &Ctx) -> Result<Linearized<'_>> {
        self.repulsion.linearized(ctx, &[&self.density])
    }

    /// The Fock matrix of the determinant, in the AO basis.
    #[must_use]
    pub fn fock(&self) -> &Matrix<f64> {
        &self.fock
    }

    /// The AO overlap matrix.
    #[must_use]
    pub fn overlap(&self) -> &Matrix<f64> {
        &self.overlap
    }

    /// The validated reference for `scf`'s orbitals over `interaction`.
    ///
    /// # Errors
    /// As [`Reference::new`].
    pub fn reference<'r>(
        &'r self,
        ctx: &Ctx,
        scf: &'r RhfResult,
        interaction: &'r Linearized<'r>,
    ) -> Result<Reference<'r>> {
        self.validated(ctx, scf.into(), interaction)
    }

    /// The validated reference for any determinant's orbitals — those the
    /// Fock matrix was built from — over `interaction`. Its core
    /// Hamiltonian is not read again: [`Self::from_determinant`] already
    /// built the Fock matrix with it.
    ///
    /// # Errors
    /// As [`Reference::new`].
    pub fn reference_for<'r>(
        &'r self,
        ctx: &Ctx,
        determinant: Determinant<'r>,
        interaction: &'r Linearized<'r>,
    ) -> Result<Reference<'r>> {
        self.validated(ctx, determinant, interaction)
    }

    fn validated<'r>(
        &'r self,
        ctx: &Ctx,
        determinant: Determinant<'r>,
        interaction: &'r Linearized<'r>,
    ) -> Result<Reference<'r>> {
        Reference::new(
            ctx,
            Input {
                overlap: &self.overlap,
                fock: &self.fock,
                coefficients: determinant.coefficients,
                occupied: determinant.occupied,
                interaction,
                kernel: self.xc.map(|xc| xc as &dyn FockResponse),
                dipoles: [&self.dipoles[0], &self.dipoles[1], &self.dipoles[2]],
            },
        )
    }
}

/// A core Hamiltonian override: a finite symmetric matrix over the basis, at
/// zero field.
fn check_core(core: &Matrix<f64>, functions: usize, settings: &ScfSettings) -> Result<()> {
    if core.rows() != functions || core.cols() != functions || !core.all_finite() {
        return Err(invalid(
            "core_hamiltonian",
            format!(
                "the core Hamiltonian is {}x{} or not finite; a finite {functions}x{functions} \
                 AO matrix is required",
                core.rows(),
                core.cols()
            ),
        ));
    }
    if !core.is_symmetric(1e-10 * core.max_abs().max(1.0)) {
        return Err(invalid(
            "core_hamiltonian",
            "the core Hamiltonian must be symmetric",
        ));
    }
    if settings.electric_field.iter().any(|f| *f != 0.0) {
        return Err(invalid(
            "core_hamiltonian",
            "an external field is part of the core Hamiltonian it replaces; a replaced core \
             is accepted only at zero field",
        ));
    }
    Ok(())
}
