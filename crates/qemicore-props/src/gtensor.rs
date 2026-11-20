//! The EPR `g`-tensor of an open-shell molecule in the Breit–Pauli
//! treatment: the relativistic mass correction, the one-electron gauge
//! correction and the spin–orbit/orbital-Zeeman cross term.
//!
//! The `g`-tensor of a doublet-like state is `g = g_e 1 + Δg`,
//! `Δg = Δg_RMC + Δg_GC + Δg_SO/OZ`. [`run`] gives the first two from the
//! per-spin densities alone; [`full`] adds the third from the orbitals'
//! response and returns the tensor.
//!
//! # The spin–orbit-free terms
//!
//! ```text
//! Δg_RMC     = −(α²/S) Σ_μν T_μν P^s_νμ · 1
//! Δg_GC,kl   = (α²/4S) Σ_A w_A Σ_μν Δ^A_kl[μν] P^s_νμ
//! ```
//!
//! are expectation values over the spin density `P^s = P^α − P^β`: `T` the
//! kinetic-energy matrix, `Δ^A` the diamagnetic operator of
//! [`qemicore_ints::magnetic::diamagnetic_shielding`] at nucleus `A` (field
//! index `k` first) in the chosen gauge, `w_A` the charge weighting the
//! one-electron spin–orbit operator (the bare `Z_A` by default) and
//! `S = (multiplicity − 1)/2`. These are PySCF's `pyscf.prop.gtensor.uhf.dia`
//! with `qed_fac = 1`, `mb = False` and no two-electron gauge correction
//! (properties extension, read for this module): the one-electron gauge
//! correction is `(α²/4)/S/μ_B` times `Σ_A w_A tr[(a11 − 1 tr a11) P^s]`,
//! and `a11 − 1 tr a11 = ½ Δ` with `μ_B = ½`. PySCF's own default screens
//! `w_A` with Koseki's effective charges when it omits the two-electron term;
//! here the weights are the caller's choice and bare charges are the default.
//!
//! # The spin–orbit/orbital-Zeeman term
//!
//! `Δg_SO/OZ` is the dominant `g`-shift of almost every radical: a
//! second-order property, the response of each spin's orbitals to the
//! orbital Zeeman operator contracted with an effective one-electron
//! spin–orbit operator `h_SO = −i (α²/2) Σ_k Z_k s_k`. With `D¹σ_k` the
//! imaginary part of the first-order AO density of spin `σ` in field
//! direction `k` (antisymmetric; the private `response` module solves the
//! unrestricted equations for it, one independent solve per spin, since
//! an imaginary density has no Coulomb response),
//!
//! ```text
//! Δg_SO/OZ,kl = (α²/4) / (S μ_B) · tr[(D¹α_k − D¹β_k) Z_l]     (spin-free Z)
//! ```
//!
//! the spin–orbit operator entering through the spin density of the
//! response. This is PySCF's `pyscf.prop.gtensor.uhf.para` and
//! `make_para_soc2e` (read for this module, `qed_fac = 1`: the factor 2 of
//! the Breit–Pauli operator, not `g_e`), with `Z` per [`SpinOrbit`]:
//!
//! - [`SpinOrbit::OneElectron`]: `Z = Σ_C w_C P^C`, the one-electron
//!   operator weighted by [`Settings::charges`] (bare or supplied effective
//!   charges such as Koseki's) — PySCF's `para_soc2e = False`.
//! - [`SpinOrbit::MeanField`]: the spin–orbit mean field over the total
//!   density, `Z = Σ_C Z_C P^C − J + (3/2) K`, of
//!   [`qemicore_ints::relativistic::soc::mean_field`] — PySCF's `'SOMF'`.
//! - [`SpinOrbit::OneCentre`]: the same with only one-centre two-electron
//!   terms — PySCF's `'AMFI+SOMF'`.
//! - [`SpinOrbit::BreitPauli`]: the full two-electron Breit–Pauli operator,
//!   spin-same-orbit and spin-other-orbit, spin resolved — PySCF's default
//!   `'SSO+SOO'`. With `J_σ`, `K_σ` the same integrals over `P^σ`,
//!   `D¹ˢ = D¹α − D¹β` and `D¹ᵗ = D¹α + D¹β`, its two-electron part is
//!   `−tr[D¹ˢ_k (Jα + Jβ)_l] − 2 tr[D¹ᵗ_k (Jα − Jβ)_l] + 3 tr[D¹α_k Kα_l] − 3 tr[D¹β_k Kβ_l]`
//!   times the same prefactor.
//!
//! The two-electron variants use bare charges in their one-electron part
//! (the screening is explicit); [`Settings::charges`] still weights the gauge
//! correction. The response is that of `pyscf.prop.nmr.uhf.solve_mo1` with
//! the common-origin perturbation `F^B = −½ L_O` or the London-orbital
//! `F^B_σ = h^B + J^B[P] − c K^B[P^σ]` and `S^B`; uncoupled mode
//! ([`Settings::coupled`] false) is PySCF's `cphf = False`.
//!
//! # What is not here
//!
//! - The **two-electron gauge correction** `Δg_GC(2e)`, and with it the
//!   London-orbital field dependence of the two-electron spin–orbit
//!   operator: PySCF's `make_dia_gc2e` needs `(r₁₂/r₁₂³) r₁` integrals this
//!   engine does not evaluate. Named in every budget.
//! - **London-orbital Kohn–Sham** (no London derivative of the XC matrix):
//!   refused by name; common-origin Kohn–Sham is supported. For a Kohn–Sham
//!   reference the spin–orbit operators are the same Breit–Pauli ones over
//!   the Kohn–Sham density; PySCF's `uks` module instead scales their
//!   exchange part by the hybrid fraction and adds an exchange–correlation
//!   spin–orbit potential. No Kohn–Sham result is checked against a
//!   reference.
//! - **ROHF**: the unrestricted response needs stationary canonical UHF/UKS
//!   orbitals; Hartree–Fock orbitals that are not (ROHF orbitals passed as
//!   UHF) are refused by [`full`].
//! - **Picture change** and higher-order relativistic terms; **Koseki charges**
//!   are not tabulated here (supply them as [`Charges::Supplied`]); the
//!   `O(c⁻²)` correction from the field-dependent basis (PySCF `mb`).

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::magnetic::{self, Gauge};
use qemicore_ints::relativistic::soc::mean_field::{self, Approximation};
use qemicore_ints::{Axis, Derivative, IntegralEngine, OneElectronOperator, Repulsion};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use crate::nmr::GaugeRecord;
use crate::spectroscopy::{FINE_STRUCTURE, G_ELECTRON, PropertyBudget, contract, square};
use response::{Channel, Solver};

mod response;

/// Parts per thousand per unit of `Δg`.
pub const PPT: f64 = 1e3;

/// Relative residual at which a response solve is converged.
pub const TOLERANCE: f64 = 1e-9;

/// Conjugate-gradient iterations allowed per spin and field direction.
pub const MAX_ITERATIONS: usize = 200;

/// The charges weighting the one-electron gauge correction (and the
/// one-electron spin–orbit operator of [`SpinOrbit::OneElectron`]).
#[derive(Debug, Clone, PartialEq)]
pub enum Charges {
    /// The bare nuclear charges `Z_A`.
    Bare,
    /// One finite weight per atom, in atom order (e.g. effective charges).
    Supplied(Vec<f64>),
}

/// The spin–orbit operator of the spin–orbit/orbital-Zeeman cross term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinOrbit {
    /// Omit the term and name it in the budget ([`run`]'s only choice).
    Omitted,
    /// The one-electron Breit–Pauli operator over [`Settings::charges`].
    OneElectron,
    /// The spin–orbit mean field (SOMF) over the total density.
    MeanField,
    /// The one-centre (AMFI-style) mean field.
    OneCentre,
    /// The full spin-resolved two-electron Breit–Pauli operator (SSO + SOO).
    BreitPauli,
}

impl SpinOrbit {
    /// Name for provenance.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Omitted => "omitted",
            Self::OneElectron => "one_electron",
            Self::MeanField => "mean_field",
            Self::OneCentre => "one_centre",
            Self::BreitPauli => "breit_pauli",
        }
    }
}

/// The gauge, charges, spin–orbit operator and response controls.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Gauge of the orbital Zeeman response and the diamagnetic operator
    /// (London by default).
    pub gauge: Gauge,
    /// Weights of the gauge correction.
    pub charges: Charges,
    /// The spin–orbit term.
    pub spin_orbit: SpinOrbit,
    /// Solve the coupled response (the default); `false` drops the
    /// two-electron response.
    pub coupled: bool,
    /// Relative residual of each response solve.
    pub tolerance: f64,
    /// Iterations per spin and field direction.
    pub max_iterations: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            gauge: Gauge::London,
            charges: Charges::Bare,
            spin_orbit: SpinOrbit::Omitted,
            coupled: true,
            tolerance: TOLERANCE,
            max_iterations: MAX_ITERATIONS,
        }
    }
}

/// The spin–orbit-free part of the `g`-shift, in parts per thousand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GShift {
    /// The molecule's spin `S`.
    pub spin: f64,
    /// `Δg_RMC`, isotropic.
    pub relativistic_mass_ppt: f64,
    /// `Δg_GC(1e)`, field index `k` (row), spin index `l` (column).
    pub gauge_correction_ppt: [[f64; 3]; 3],
    /// `Δg_RMC 1 + Δg_GC`: not a `g`-shift until `Δg_SO/OZ` is added.
    pub partial_shift_ppt: [[f64; 3]; 3],
    /// Whether the diamagnetic operator used London orbitals.
    pub london: bool,
    /// Error budget, in ppt; names `Δg_SO/OZ` among its omissions.
    pub errors: PropertyBudget,
}

/// The spin–orbit-free terms and the charges they were weighted with.
struct SpinFree {
    spin: f64,
    relativistic_mass: f64,
    gauge_correction: [[f64; 3]; 3],
    weights: Vec<f64>,
}

fn spin_free(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density_alpha: &Matrix<f64>,
    density_beta: &Matrix<f64>,
    settings: &Settings,
) -> Result<SpinFree> {
    if mol.multiplicity <= 1 {
        return Err(QError::InvalidInput {
            field: "gtensor.multiplicity".into(),
            message: "a closed-shell molecule has no g-tensor".into(),
        });
    }
    let spin = f64::from(mol.multiplicity - 1) / 2.0;
    let n = basis.n_functions();
    square("gtensor.density_alpha", density_alpha, n)?;
    square("gtensor.density_beta", density_beta, n)?;
    let weights: Vec<f64> = match &settings.charges {
        Charges::Bare => mol.atoms.iter().map(|a| f64::from(a.z)).collect(),
        Charges::Supplied(w) => {
            if w.len() != mol.atoms.len() || w.iter().any(|v| !v.is_finite()) {
                return Err(QError::InvalidInput {
                    field: "gtensor.charges".into(),
                    message: format!(
                        "need {} finite weights, one per atom; got {}",
                        mol.atoms.len(),
                        w.len()
                    ),
                });
            }
            w.clone()
        }
    };
    let spin_density = density_alpha.axpy(-1.0, density_beta)?;
    let alpha2 = FINE_STRUCTURE * FINE_STRUCTURE;
    let kinetic = engine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::Kinetic,
        Derivative::Value,
    )?;
    let rmc = -alpha2 / spin * contract(&kinetic, &spin_density) * PPT;
    let mut gc = [[0.0; 3]; 3];
    for (atom, &w) in mol.atoms.iter().zip(&weights) {
        if w == 0.0 {
            continue;
        }
        let at = [atom.position.x, atom.position.y, atom.position.z];
        let ops = magnetic::diamagnetic_shielding(ctx, basis, at, settings.gauge)?;
        for (k, row) in gc.iter_mut().enumerate() {
            for (l, value) in row.iter_mut().enumerate() {
                *value +=
                    alpha2 / (4.0 * spin) * w * contract(&ops[3 * k + l], &spin_density) * PPT;
            }
        }
    }
    Ok(SpinFree {
        spin,
        relativistic_mass: rmc,
        gauge_correction: gc,
        weights,
    })
}

/// The spin–orbit-free `g`-shift terms from the per-spin AO densities.
///
/// # Errors
/// [`QError::Unsupported`] for any spin–orbit operator but
/// [`SpinOrbit::Omitted`] (it needs the orbitals: `full`);
/// [`QError::InvalidInput`] for a closed-shell molecule, a density of the
/// wrong shape or non-finite, or supplied charges of the wrong count or
/// non-finite; integral errors and cancellation.
pub fn run(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density_alpha: &Matrix<f64>,
    density_beta: &Matrix<f64>,
    settings: &Settings,
) -> Result<GShift> {
    ctx.check_cancelled()?;
    if settings.spin_orbit != SpinOrbit::Omitted {
        return Err(QError::Unsupported {
            what: "the spin-orbit/orbital-Zeeman g-shift (Delta g_SO/OZ) from densities alone"
                .into(),
            hint: Some(
                "it needs the orbitals' response to the field; gtensor::full takes the \
                 unrestricted orbitals and returns the whole g-tensor"
                    .into(),
            ),
        });
    }
    let free = spin_free(
        ctx,
        engine,
        mol,
        basis,
        density_alpha,
        density_beta,
        settings,
    )?;
    let mut partial = free.gauge_correction;
    for (k, row) in partial.iter_mut().enumerate() {
        row[k] += free.relativistic_mass;
    }
    let mut budget = Budget::new();
    budget.omitted = vec![
        "spin-orbit/orbital-Zeeman cross term Delta g_SO/OZ (dominant; needs the orbital \
         response, gtensor::full)"
            .into(),
        "two-electron gauge correction".into(),
        "basis-set incompleteness and electron correlation".into(),
    ];
    Ok(GShift {
        spin: free.spin,
        relativistic_mass_ppt: free.relativistic_mass,
        gauge_correction_ppt: free.gauge_correction,
        partial_shift_ppt: partial,
        london: matches!(settings.gauge, Gauge::London),
        errors: PropertyBudget {
            unit: "ppt".into(),
            budget,
        },
    })
}

/// Largest `|Cᵀ F C − diag ε|` element (Hartree) accepted in a Hartree–Fock
/// reference: the response equations assume stationary canonical orbitals.
pub const CANONICAL_TOLERANCE: f64 = 1e-4;

/// The Bohr magneton in atomic units.
const BOHR_MAGNETON: f64 = 0.5;

/// The electronic Hamiltonian of the reference, as the response sees it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Hamiltonian {
    /// Unrestricted Hartree–Fock: exact exchange, fraction one.
    HartreeFock,
    /// Unrestricted Kohn–Sham with an LDA or GGA functional and a global
    /// exact-exchange fraction (zero for a pure functional).
    KohnSham {
        /// The exact-exchange fraction `c`.
        exact_exchange: f64,
    },
}

/// A converged unrestricted determinant, alpha first.
#[derive(Debug, Clone, Copy)]
pub struct OpenShell<'a> {
    /// Orbital coefficients per spin, `n_basis × n_mo`, occupied columns
    /// first.
    pub coefficients: [&'a Matrix<f64>; 2],
    /// Orbital energies per spin, one per column.
    pub orbital_energies: [&'a [f64]; 2],
    /// Occupied orbitals per spin.
    pub n_occupied: [usize; 2],
    /// The two-electron integrals the reference was built on.
    pub eri: &'a Repulsion,
    /// The Hamiltonian the reference was converged with.
    pub hamiltonian: Hamiltonian,
}

/// The `g`-tensor of an open-shell molecule, shifts in parts per thousand.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GTensor {
    /// The molecule's spin `S`.
    pub spin: f64,
    /// The gauge of the orbital Zeeman response and the gauge correction.
    pub gauge: GaugeRecord,
    /// The spin–orbit operator's name.
    pub spin_orbit: String,
    /// Whether the response was coupled.
    pub coupled: bool,
    /// `Δg_RMC`, isotropic.
    pub relativistic_mass_ppt: f64,
    /// `Δg_GC(1e)`, field index `k` (row), spin index `l` (column).
    pub gauge_correction_ppt: [[f64; 3]; 3],
    /// The one-electron spin–orbit part of `Δg_SO/OZ`.
    pub spin_orbit_one_electron_ppt: [[f64; 3]; 3],
    /// The two-electron spin–orbit part of `Δg_SO/OZ` (zero for
    /// [`SpinOrbit::OneElectron`]).
    pub spin_orbit_two_electron_ppt: [[f64; 3]; 3],
    /// `Δg_SO/OZ`, the sum of the two.
    pub spin_orbit_ppt: [[f64; 3]; 3],
    /// `Δg = Δg_RMC 1 + Δg_GC(1e) + Δg_SO/OZ`.
    pub shift_ppt: [[f64; 3]; 3],
    /// `tr Δg / 3`.
    pub isotropic_shift_ppt: f64,
    /// `g = g_e 1 + Δg`, dimensionless.
    pub g: [[f64; 3]; 3],
    /// Principal shifts `√eig(g gᵀ) − g_e`, ascending, ppt.
    pub principal_shift_ppt: [f64; 3],
    /// Conjugate-gradient iterations per spin and field direction.
    pub iterations: [[usize; 3]; 2],
    /// Largest relative residual a response solve finished on.
    pub residual: f64,
    /// Error budget, in ppt.
    pub errors: PropertyBudget,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// `tr(a b) = Σ_ij a[i,j] b[j,i]`.
fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            acc += a.get(i, j) * b.get(j, i);
        }
    }
    acc
}

/// `fa a + fb b`, elementwise, for matrices of one shape.
fn combine(a: &Matrix<f64>, fa: f64, b: &Matrix<f64>, fb: f64) -> Matrix<f64> {
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out.set(i, j, fa * a.get(i, j) + fb * b.get(i, j));
        }
    }
    out
}

fn occupied_density(c: &Matrix<f64>, n_occ: usize) -> Matrix<f64> {
    let n = c.rows();
    let mut d = Matrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = 0.0;
            for i in 0..n_occ {
                acc += c.get(mu, i) * c.get(nu, i);
            }
            d.set(mu, nu, acc);
        }
    }
    d
}

/// The centre of electronic charge `tr(D r) / N` (Bohr) of a total AO
/// density `D` holding the molecule's `N` electrons: the natural common gauge
/// origin of an EPR calculation.
///
/// # Errors
/// [`QError::InvalidInput`] for a molecule without electrons or a density of
/// the wrong shape; integral errors.
pub fn electronic_charge_centre(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<[f64; 3]> {
    square("gtensor.density", density, basis.n_functions())?;
    let electrons = f64::from(mol.n_electrons()?);
    if electrons == 0.0 {
        return Err(invalid(
            "gtensor.density",
            "a molecule without electrons has no charge centre".into(),
        ));
    }
    let mut centre = [0.0; 3];
    for (value, axis) in centre.iter_mut().zip(Axis::ALL) {
        let r = engine.one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Dipole(axis),
            Derivative::Value,
        )?;
        *value = contract(&r, density) / electrons;
    }
    Ok(centre)
}

fn validate(
    mol: &Molecule,
    basis: &BasisSet,
    reference: &OpenShell<'_>,
    settings: &Settings,
) -> Result<f64> {
    let n = basis.n_functions();
    for s in 0..2 {
        let c = reference.coefficients[s];
        let (n_mo, n_occ) = (c.cols(), reference.n_occupied[s]);
        if c.rows() != n || !c.all_finite() || n_mo == 0 {
            return Err(invalid(
                "gtensor.coefficients",
                format!(
                    "spin {s}: must be finite with {n} rows; got {}x{}",
                    c.rows(),
                    c.cols()
                ),
            ));
        }
        let e = reference.orbital_energies[s];
        if e.len() != n_mo || e.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "gtensor.orbital_energies",
                format!("spin {s}: need {n_mo} finite energies, one per orbital"),
            ));
        }
        if n_occ > n_mo {
            return Err(invalid(
                "gtensor.n_occupied",
                format!("spin {s}: {n_occ} occupied orbitals out of {n_mo}"),
            ));
        }
        if !(0..n_occ).all(|i| (n_occ..n_mo).all(|a| e[a] > e[i])) {
            return Err(invalid(
                "gtensor.orbital_energies",
                format!("spin {s}: every virtual orbital must lie above every occupied one"),
            ));
        }
    }
    let [alpha, beta] = reference.n_occupied;
    let electrons = mol.n_electrons()? as usize;
    if alpha + beta != electrons || alpha < beta || alpha - beta + 1 != mol.multiplicity as usize {
        return Err(invalid(
            "gtensor.n_occupied",
            format!(
                "{alpha} alpha and {beta} beta orbitals do not hold {electrons} electrons with \
                 multiplicity {}",
                mol.multiplicity
            ),
        ));
    }
    if settings.tolerance.is_nan() || settings.tolerance <= 0.0 {
        return Err(invalid(
            "gtensor.tolerance",
            format!("{} is not positive", settings.tolerance),
        ));
    }
    let exchange = match reference.hamiltonian {
        Hamiltonian::HartreeFock => 1.0,
        Hamiltonian::KohnSham { exact_exchange } => {
            if !(0.0..=1.0).contains(&exact_exchange) {
                return Err(invalid(
                    "gtensor.exact_exchange",
                    format!("{exact_exchange} is outside [0, 1]"),
                ));
            }
            if matches!(settings.gauge, Gauge::London) {
                return Err(QError::Unsupported {
                    what: "a London-orbital (GIAO) g-tensor for a Kohn-Sham reference".into(),
                    hint: Some(
                        "the London derivative of the exchange-correlation matrix is not \
                         implemented; use a common gauge origin"
                            .into(),
                    ),
                });
            }
            exact_exchange
        }
    };
    if matches!(settings.gauge, Gauge::London) && reference.eri.is_fitted() {
        return Err(QError::Unsupported {
            what: "a London-orbital (GIAO) g-tensor with density-fitted integrals".into(),
            hint: Some("the London two-electron derivative is exact four-centre only".into()),
        });
    }
    Ok(exchange)
}

/// Refuse Hartree–Fock orbitals that are not the stationary canonical
/// orbitals of their own Fock matrices (ROHF orbitals passed as UHF, say).
fn check_canonical(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &OpenShell<'_>,
    densities: &[Matrix<f64>; 2],
) -> Result<()> {
    let kinetic = engine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::Kinetic,
        Derivative::Value,
    )?;
    let nuclear = engine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::NuclearAttraction,
        Derivative::Value,
    )?;
    let core = kinetic.axpy(1.0, &nuclear)?;
    let (ja, ka, jb, kb) = reference
        .eri
        .build_jk_pair(ctx, &densities[0], &densities[1])?;
    let coulomb = ja.axpy(1.0, &jb)?;
    for (s, k) in [ka, kb].iter().enumerate() {
        let fock = core.axpy(1.0, &coulomb)?.axpy(-1.0, k)?;
        let c = reference.coefficients[s];
        let mo = c.transpose().matmul(&fock)?.matmul(c)?;
        let e = reference.orbital_energies[s];
        let mut worst = 0.0_f64;
        for (p, &e_p) in e.iter().enumerate().take(mo.rows()) {
            for q in 0..mo.cols() {
                let target = if p == q { e_p } else { 0.0 };
                worst = worst.max((mo.get(p, q) - target).abs());
            }
        }
        if worst.is_nan() || worst > CANONICAL_TOLERANCE {
            return Err(invalid(
                "gtensor.reference",
                format!(
                    "spin {s}: the orbitals are not the canonical orbitals of their own UHF Fock \
                     matrix (largest |C^T F C - diag e| = {worst:.2e} E_h); a ROHF or \
                     non-stationary reference cannot be used with the unrestricted response"
                ),
            ));
        }
    }
    Ok(())
}

/// `Δg_SO/OZ` parts `(one-electron, two-electron)` before the prefactor,
/// from the per-spin first-order densities.
#[allow(clippy::type_complexity)]
fn spin_orbit_terms(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    weights: &[f64],
    operator: SpinOrbit,
    densities: &[Matrix<f64>; 2],
    first: &[[Matrix<f64>; 3]; 2],
) -> Result<([[f64; 3]; 3], [[f64; 3]; 3])> {
    let spin: [Matrix<f64>; 3] =
        std::array::from_fn(|x| combine(&first[0][x], 1.0, &first[1][x], -1.0));
    let mut one = [[0.0; 3]; 3];
    let mut two = [[0.0; 3]; 3];
    let fill = |out: &mut [[f64; 3]; 3], ops: &[Matrix<f64>; 3], d: &[Matrix<f64>; 3], f: f64| {
        for (x, row) in out.iter_mut().enumerate() {
            for (y, value) in row.iter_mut().enumerate() {
                *value += f * trace_product(&d[x], &ops[y]);
            }
        }
    };
    match operator {
        SpinOrbit::Omitted => {}
        SpinOrbit::OneElectron => {
            let sites: Vec<(f64, [f64; 3])> = mol
                .atoms
                .iter()
                .zip(weights)
                .map(|(a, &w)| (w, [a.position.x, a.position.y, a.position.z]))
                .collect();
            let z = magnetic::paramagnetic_spin_orbit_sum(ctx, basis, &sites)?;
            fill(&mut one, &z, &spin, 1.0);
        }
        SpinOrbit::MeanField | SpinOrbit::OneCentre => {
            let approximation = if operator == SpinOrbit::MeanField {
                Approximation::Full
            } else {
                Approximation::OneCentre
            };
            let total = densities[0].axpy(1.0, &densities[1])?;
            let field = mean_field::run(ctx, mol, basis, &total, approximation)?;
            fill(&mut one, &field.one_electron, &spin, 1.0);
            fill(&mut two, &field.coulomb, &spin, -1.0);
            fill(
                &mut two,
                &field.exchange,
                &spin,
                mean_field::EXCHANGE_WEIGHT,
            );
        }
        SpinOrbit::BreitPauli => {
            let a = mean_field::run(ctx, mol, basis, &densities[0], Approximation::Full)?;
            let b = mean_field::run(ctx, mol, basis, &densities[1], Approximation::Full)?;
            fill(&mut one, &a.one_electron, &spin, 1.0);
            let total: [Matrix<f64>; 3] =
                std::array::from_fn(|x| combine(&first[0][x], 1.0, &first[1][x], 1.0));
            let j_sum: [Matrix<f64>; 3] =
                std::array::from_fn(|y| combine(&a.coulomb[y], 1.0, &b.coulomb[y], 1.0));
            let j_diff: [Matrix<f64>; 3] =
                std::array::from_fn(|y| combine(&a.coulomb[y], 1.0, &b.coulomb[y], -1.0));
            // Spin-same-orbit, then twice the spin-other-orbit: both carry the
            // same spin-resolved exchange.
            fill(&mut two, &j_sum, &spin, -1.0);
            fill(&mut two, &j_diff, &total, -2.0);
            fill(&mut two, &a.exchange, &first[0], 3.0);
            fill(&mut two, &b.exchange, &first[1], -3.0);
        }
    }
    Ok((one, two))
}

/// The `g`-tensor: the spin–orbit-free terms of [`run`] and the
/// spin–orbit/orbital-Zeeman cross term from the response of `reference`.
///
/// # Errors
/// [`QError::InvalidInput`] for [`SpinOrbit::Omitted`] (use [`run`]),
/// a closed shell, an inconsistent reference (shapes, counts, non-finite
/// values, orbital ordering, or Hartree–Fock orbitals that are not canonical
/// to [`CANONICAL_TOLERANCE`]), a non-positive tolerance, an exact-exchange
/// fraction outside `[0, 1]`, or supplied charges of the wrong count;
/// [`QError::Unsupported`] for London orbitals with a Kohn–Sham reference or
/// fitted integrals; [`QError::Numeric`] for a response solve that stalls or
/// meets negative curvature; integral errors and cancellation.
#[allow(clippy::too_many_lines)]
pub fn full(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &OpenShell<'_>,
    settings: &Settings,
) -> Result<GTensor> {
    ctx.check_cancelled()?;
    if settings.spin_orbit == SpinOrbit::Omitted {
        return Err(invalid(
            "gtensor.spin_orbit",
            "the full g-tensor needs a spin-orbit operator; gtensor::run gives the \
             spin-orbit-free terms"
                .into(),
        ));
    }
    if mol.multiplicity <= 1 {
        return Err(invalid(
            "gtensor.multiplicity",
            "a closed-shell molecule has no g-tensor".into(),
        ));
    }
    let exchange = validate(mol, basis, reference, settings)?;
    let densities: [Matrix<f64>; 2] = std::array::from_fn(|s| {
        occupied_density(reference.coefficients[s], reference.n_occupied[s])
    });
    if reference.hamiltonian == Hamiltonian::HartreeFock {
        check_canonical(ctx, engine, mol, basis, reference, &densities)?;
    }
    let free = spin_free(
        ctx,
        engine,
        mol,
        basis,
        &densities[0],
        &densities[1],
        settings,
    )?;
    let spin = free.spin;
    let n = basis.n_functions();

    // F^B per spin and S^B, AO basis.
    let (fock_b, overlap_b): ([[Matrix<f64>; 3]; 2], Option<[Matrix<f64>; 3]>) =
        match settings.gauge {
            Gauge::Common(origin) => {
                let l = magnetic::angular_momentum(ctx, basis, origin)?;
                let f: [Matrix<f64>; 3] = std::array::from_fn(|k| {
                    let mut m = Matrix::zeros(n, n);
                    for i in 0..n {
                        for j in 0..n {
                            m.set(i, j, -0.5 * l[k].get(i, j));
                        }
                    }
                    m
                });
                ([f.clone(), f], None)
            }
            Gauge::London => {
                let h = magnetic::london_core_hamiltonian(ctx, mol, basis)?;
                let two = magnetic::london_fock(ctx, basis, &[&densities[0], &densities[1]])?;
                let mut f: [[Matrix<f64>; 3]; 2] =
                    std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
                for (s, spin_fock) in f.iter_mut().enumerate() {
                    for (k, m) in spin_fock.iter_mut().enumerate() {
                        *m = h[k]
                            .axpy(1.0, &two[0].coulomb[k])?
                            .axpy(1.0, &two[1].coulomb[k])?
                            .axpy(-exchange, &two[s].exchange[k])?;
                    }
                }
                (f, Some(magnetic::london_overlap(ctx, basis)?))
            }
        };
    let solver = Solver {
        eri: reference.eri,
        exchange,
        coupled: settings.coupled,
        tolerance: settings.tolerance,
        max_iterations: settings.max_iterations,
    };
    let mut iterations = [[0; 3]; 2];
    let mut residual = 0.0_f64;
    let mut first: [[Matrix<f64>; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n, n)));
    for s in 0..2 {
        let channel = Channel {
            coefficients: reference.coefficients[s],
            energies: reference.orbital_energies[s],
            occupied: reference.n_occupied[s],
        };
        let solved = response::solve(ctx, &channel, &solver, &fock_b[s], overlap_b.as_ref())?;
        iterations[s] = solved.iterations;
        residual = residual.max(solved.residual);
        first[s] = solved.densities;
    }

    let (one, two) = spin_orbit_terms(
        ctx,
        mol,
        basis,
        &free.weights,
        settings.spin_orbit,
        &densities,
        &first,
    )?;
    let alpha2 = FINE_STRUCTURE * FINE_STRUCTURE;
    let prefactor = alpha2 / (4.0 * spin * BOHR_MAGNETON) * PPT;
    let mut so_one = [[0.0; 3]; 3];
    let mut so_two = [[0.0; 3]; 3];
    let mut so = [[0.0; 3]; 3];
    let mut shift = [[0.0; 3]; 3];
    let mut g = [[0.0; 3]; 3];
    for k in 0..3 {
        for l in 0..3 {
            so_one[k][l] = prefactor * one[k][l];
            so_two[k][l] = prefactor * two[k][l];
            so[k][l] = so_one[k][l] + so_two[k][l];
            shift[k][l] = free.gauge_correction[k][l] + so[k][l];
            if k == l {
                shift[k][l] += free.relativistic_mass;
            }
            g[k][l] = shift[k][l] / PPT + if k == l { G_ELECTRON } else { 0.0 };
        }
    }
    let mut ggt = Matrix::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            ggt.set(i, j, (0..3).map(|k| g[i][k] * g[j][k]).sum());
        }
    }
    let (values, _) = qemicore_tensor::linalg::eigh(ctx, &ggt)?;
    let mut principal = [0.0; 3];
    for (p, v) in principal.iter_mut().zip(values.iter()) {
        *p = (v.max(0.0).sqrt() - G_ELECTRON) * PPT;
    }
    principal.sort_by(f64::total_cmp);

    let mut budget = Budget::new();
    if residual > 0.0 {
        let largest = so.iter().flatten().fold(0.0_f64, |a, b| a.max(b.abs()));
        let mut term = ErrorTerm::symmetric(
            TermKind::Numeric,
            residual * largest,
            ConfidenceBasis::Heuristic,
        );
        term.source = Some(
            "response residual times the largest spin-orbit/orbital-Zeeman element; a scale, \
             not a bound"
                .into(),
        );
        budget.push(term);
    }
    let mut omitted = vec![
        "two-electron gauge correction Delta g_GC(2e), including the London-orbital field \
         dependence of the two-electron spin-orbit operator"
            .to_string(),
    ];
    match settings.spin_orbit {
        SpinOrbit::OneElectron => omitted.push(
            "two-electron spin-orbit terms (one-electron operator only; screening only through \
             any supplied effective charges)"
                .into(),
        ),
        SpinOrbit::MeanField => {
            omitted.push("spin polarisation of the two-electron spin-orbit operator (SOMF)".into());
        }
        SpinOrbit::OneCentre => omitted.push(
            "multi-centre two-electron spin-orbit terms and their spin polarisation \
             (one-centre mean field)"
                .into(),
        ),
        SpinOrbit::BreitPauli | SpinOrbit::Omitted => {}
    }
    if matches!(settings.gauge, Gauge::Common(_)) {
        omitted.push("gauge-origin dependence of a common-origin result".into());
    }
    omitted.extend([
        "relativistic effects beyond the first-order Breit-Pauli terms (picture change, \
         higher-order spin-orbit)"
            .to_string(),
        "basis-set incompleteness and electron correlation".into(),
        "spin contamination of the unrestricted reference".into(),
    ]);
    budget.omitted = omitted;
    Ok(GTensor {
        spin,
        gauge: match settings.gauge {
            Gauge::London => GaugeRecord::London,
            Gauge::Common(origin_bohr) => GaugeRecord::Common { origin_bohr },
        },
        spin_orbit: settings.spin_orbit.name().into(),
        coupled: settings.coupled,
        relativistic_mass_ppt: free.relativistic_mass,
        gauge_correction_ppt: free.gauge_correction,
        spin_orbit_one_electron_ppt: so_one,
        spin_orbit_two_electron_ppt: so_two,
        spin_orbit_ppt: so,
        shift_ppt: shift,
        isotropic_shift_ppt: (shift[0][0] + shift[1][1] + shift[2][2]) / 3.0,
        g,
        principal_shift_ppt: principal,
        iterations,
        residual,
        errors: PropertyBudget {
            unit: "ppt".into(),
            budget,
        },
    })
}
