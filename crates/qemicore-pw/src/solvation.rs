//! A self-consistent continuum solvent around a plane-wave ground state: the
//! SCCS dielectric of Andreussi, Dabo and Marzari (2012), its cavitation and
//! pressure–volume terms, an optional linearised Poisson–Boltzmann
//! electrolyte, and the forces and stress of all of them.
//!
//! # What changes in the Kohn–Sham cycle
//!
//! Nothing but one more term of the energy as a functional of the density.
//! The vacuum electrostatics of the crate (Hartree, local pseudopotential,
//! Ewald) stays as it is; this module adds
//!
//! `E_solv[n] = E_el[n] + (α + γ) S[n] + β V[n]`,
//!
//! - `E_el`: the electrostatic energy of the solute charge `ρ = ρ_ion − n`
//!   in the dielectric `ε(n(r))` (and electrolyte, when present) minus its
//!   energy in vacuum, from [`poisson::solve`]. The ions are Gaussians of
//!   width [`Model::ion_spread`] carrying the valence charges, the
//!   representation of the paper ("Gaussians of fixed spread σ that do not
//!   depend on the atomic type", valid for `0.3 < σ < 1` Bohr); inside the
//!   cavity the medium is vacuum and the field outside a Gaussian is that of
//!   the point charge, so the result does not depend on `σ` while the
//!   Gaussians stay inside;
//! - `S`, `V`: the quantum surface and volume of [`dielectric`] (eqs. 63–65),
//!   with the paper's fitted `α + γ` and `β` (eq. 68).
//!
//! The potential the electrons feel gains `δE_solv/δn`:
//!
//! `v_solv = −ψ − (1/8π)(dε/dn)|∇φ|² − (1/8π)(dk²/dn) φ²
//!          + (α + γ)[f′(n)|∇n| − ∇·(f(n) ∇n/|∇n|)] + β dϑ/dn`,
//!
//! the reaction potential `ψ = φ − φ₀` (eq. 25), the dielectric term that
//! makes the functional variational (eq. 26), the electrolyte's analogue,
//! and the derivatives of the surface and volume. Every one is the exact
//! derivative of the grid expression of `E_solv`, so the energy the cycle
//! reports is the one whose position and strain derivatives
//! `forces` and `stress` return.
//!
//! The cavity is built from the total valence pseudo-density only: the
//! model core density is not part of it, so `ε` depends on the positions only
//! through the density and adds no force of its own beyond the Gaussian
//! ions moving in the reaction field (eq. 35 of the paper, in its
//! Hellmann–Feynman form).
//!
//! # Parameters
//!
//! [`Model::water`] is the paper's `fitg03+β` set (`ρ_min = 1e-4`,
//! `ρ_max = 5e-3` a.u., `α + γ = 50` dyn/cm, `β = −0.35` GPa, `Δ = 1e-4`
//! a.u.), with `ε₀ = 78.3` as tabulated for water in the Environ input
//! reference, which uses this set as its `water` default. It was fitted with
//! ultrasoft pseudopotentials whose valence density differs from the
//! norm-conserving PseudoDojo pseudo-density in the cores, not in the tails
//! the switch reads; how much that moves the fit is measured, not assumed
//! (see the card). [`Model::water_cation`] and [`Model::water_anion`] are the
//! charge-specific sets of Dupont, Andreussi and Marzari (2013), with values
//! as the Environ input reference tabulates them — the published remedy of
//! the SCCS family for the cation/anion asymmetry of a density-only cavity.
//!
//! # Electrolyte
//!
//! With [`Model::electrolyte`] the generalised Poisson equation becomes the
//! linearised Poisson–Boltzmann equation of a symmetric `z:z` salt at molar
//! concentration `c` and temperature `T`, `k² = 8π z² c / (k_B T)` in the
//! region the ions may enter, which is a second SCCS switch on the density
//! ([`Electrolyte::exclusion`], by default the dielectric's own):
//! `k²(r) = k_b² h(n)`, so that by default no ion enters where the medium
//! is not yet solvent.
//! The electrolyte neutralises a charged cell, so the uniform background is
//! no longer needed and the potential far from the solute in the bulk
//! electrolyte is zero — the reference a fixed-potential calculation needs
//! ([`crate::fixed_potential`]). The linearisation holds where `|zφ| ≪ k_B T`
//! far from the solute; at an electrode it has been found adequate within
//! about 2 V of the potential of zero charge (Mathew et al. 2019).
//!
//! # Options beyond the paper (all off by default)
//!
//! - [`Model::surface_floor`]: the quantum surface with `√(|∇n|² + η²) − η`
//!   in place of `|∇n|`. The exact surface's curvature term
//!   `∇·(f ∇n/|∇n|)` is singular wherever the density gradient vanishes
//!   inside the switching window — on the faces of a small cell — and stalls
//!   the cycle there; `η = 1e-6` electrons/Bohr⁴ removes the stall (a
//!   hydrogen atom in a 9 Bohr box: 14 cycles instead of a residual stuck at
//!   4e-5) and moves the energy by 3e-5 Hartree.
//! - [`Model::smoothing`]: the switches read `w * n`, the density convolved
//!   with a Gaussian, a nonlocal cavity in the spirit of CANDLE and
//!   VASPsol++. It averages the short-wavelength structure of a low-cutoff
//!   density out of the cavity, which is what stalls hydronium in an
//!   electrolyte and makes an aluminium atom diverge, at the price of a
//!   larger cavity than the presets were fitted for.
//! - [`Model::asymmetry`]: the CANDLE-type field-dependent shift of the
//!   dielectric thresholds (the `asymmetry` module), which shrinks the
//!   cavity of anion-like regions only.
//! - [`Electrolyte::response`]: the nonlinear and size-modified
//!   Poisson–Boltzmann electrolytes of the `nonlinear` module.
//! - [`Model::boundary`]: the isolated-boundary (point-countercharge)
//!   correction of a charged solute in a cubic box (the `boundary` module),
//!   reported by [`run`].
//! - [`Model::start`]: vacuum cycles until the density residual is small,
//!   then the continuum (Environ's `environ_thr`).
//!
//! # What is refused
//!
//! A slab with the dipole correction on: the sawtooth is derived for the
//! vacuum Poisson equation and is not the correction of a dielectric or of
//! an ionic countercharge (turn it off; with an electrolyte the countercharge
//! screens the slab's field, and with a dielectric alone the residual image
//! field is screened by `ε₀`). Non-collinear spin, linear response (DFPT),
//! and hybrid outer cycles are not refused — the last works because exact
//! exchange does not see the continuum — but only the semilocal paths are
//! tested. A charged cell without an electrolyte runs with the uniform
//! background inside the dielectric and a warning.

//!
//! # One continuum for both engines
//!
//! The operator is split so that the molecular (Gaussian-basis) engine can
//! reuse it unchanged, the "one density-based continuum for both engines"
//! of the solvation report:
//!
//! - [`dielectric::Switch`] is the whole density → `ε`, `ϑ`, surface-weight
//!   map and its derivatives, pointwise on `f64`;
//! - [`poisson::solve`] takes the solute charge, `ε` and `k²` on any grid
//!   through the [`poisson::FieldOps`] trait (gradient, its adjoint
//!   divergence, a Poisson inverse, a volume element) and returns the
//!   reaction potential, the energy with its certificate and the gradients
//!   the potential and stress need.
//!
//! A molecular implementation needs a uniform grid around the molecule, the
//! density and Gaussian (or exact Gaussian-basis) nuclear charges sampled on
//! it, and a `FieldOps` whose `inverse_laplacian` is an isolated-boundary
//! solve (a truncated-Coulomb kernel on a doubled box, for instance); the
//! potential `−ψ − (1/8π)ε′|∇φ|² + …` assembled exactly as in `evaluate`
//! then goes into its Fock matrix by quadrature on the same grid. The two
//! modules depend on nothing of this crate but the error type and the
//! deterministic reductions of `qemicore-tensor`, so they can move to a
//! shared crate when that engine is built; the parameters ([`Model`]) would
//! then be fitted once for both.

pub mod asymmetry;
pub mod boundary;
pub mod dielectric;
pub mod nonlinear;
pub mod poisson;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests2;

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{BOLTZMANN_HARTREE_PER_KELVIN, JOULES_PER_HARTREE, METRES_PER_BOHR},
};
use qemicore_tensor::reduce;

use crate::{
    basis::{Cell, DenseGrid, invalid, unsupported},
    forces::require_converged,
    scf::{Ground, total_density},
    system::{NO_SHELL, System, phase, structure_sum},
};
use dielectric::Switch;
use poisson::{Controls, FieldOps, Medium, Preconditioner, Solution};

/// One dyn/cm (mN/m) in Hartree/Bohr².
pub const HARTREE_PER_BOHR2_PER_DYN_CM: f64 =
    1e-3 * METRES_PER_BOHR * METRES_PER_BOHR / JOULES_PER_HARTREE;

/// One GPa in Hartree/Bohr³.
pub const HARTREE_PER_BOHR3_PER_GPA: f64 =
    1e9 * METRES_PER_BOHR * METRES_PER_BOHR * METRES_PER_BOHR / JOULES_PER_HARTREE;

/// The Avogadro constant (exact in the SI).
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// One mol/L in particles per Bohr³.
pub const PER_BOHR3_PER_MOLAR: f64 =
    AVOGADRO * 1e3 * METRES_PER_BOHR * METRES_PER_BOHR * METRES_PER_BOHR;

/// Default tolerance of the generalised Poisson solve: the bound on the
/// electrostatic solvation energy an iterate misses, in Hartree.
pub const DEFAULT_TOLERANCE: f64 = 1e-10;

/// Inside the self-consistent cycle a solve also stops once its error bound
/// has fallen by this factor from its warm start ([`poisson::Controls::relative`]).
pub const CYCLE_REDUCTION: f64 = 1e-5;

/// Default largest number of conjugate-gradient iterations per solve.
pub const DEFAULT_MAX_ITERATIONS: u32 = 400;

/// Default width of the Gaussian ionic charges, in Bohr (the Environ default
/// the documentation derives as "safe enough").
pub const DEFAULT_ION_SPREAD: f64 = 0.5;

/// Largest Fourier tail `exp(−|G_max|²σ²/4)` of the Gaussian ionic charges at
/// the edge of the density sphere accepted without a warning. At 20 Ha and
/// 0.5 Bohr it is 4.5e-5 and the energy of a charged water density moved by
/// 3e-6 Hartree between widths of 0.4 and 0.5 Bohr; at 4 Ha (0.14) by 0.036.
pub const GAUSSIAN_TAIL_LIMIT: f64 = 1e-3;

/// Finite-difference width `Δ` of the quantum surface, in electrons/Bohr³
/// ("Δ = 0.0001 a.u. was used throughout").
pub const DEFAULT_SURFACE_DELTA: f64 = 1e-4;

/// A symmetric `z:z` electrolyte in the linearised Poisson–Boltzmann model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Electrolyte {
    /// Molar concentration of each ion, in mol/L.
    pub concentration: f64,
    /// Magnitude of the charge of each ion, in elementary charges.
    pub valence: f64,
    /// Temperature in Kelvin.
    pub temperature: f64,
    /// `(ρ_min, ρ_max)` of the ions' own switch, in electrons/Bohr³: fully
    /// admitted at and below the first, excluded at and above the second.
    /// `None` uses the dielectric's thresholds, so that no ion enters where
    /// the medium is not yet solvent.
    pub exclusion: Option<(f64, f64)>,
    /// How the ions respond to the potential: linearised (the default),
    /// nonlinear, or nonlinear with a finite ion size ([`nonlinear`]).
    pub response: Response,
    /// Width in Bohr of the Gaussian the density is convolved with before
    /// the ions' switch reads it: a nonlocal ion cavity, as VASPsol++ builds
    /// its ionic cavity by convolution. Zero, the default, reads the
    /// dielectric's cavity density. The dielectric is not affected.
    pub smoothing: f64,
}

/// The response of the electrolyte's ions to the electrostatic potential.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Response {
    /// The linearised Poisson–Boltzmann equation, `k² = 8πz²c/k_BT`.
    Linear,
    /// The full Poisson–Boltzmann equation of point ions, solved by Newton
    /// steps with a line search.
    Nonlinear,
    /// The size-modified (lattice-gas) Poisson–Boltzmann equation, with
    /// the volume of one lattice site in Bohr³: the ion density saturates
    /// at its inverse.
    SizeModified {
        /// Volume of one ion site, Bohr³.
        site_volume: f64,
    },
}

impl Response {
    /// The size-modified response for ions of radius `radius` Bohr, one ion
    /// per sphere of that radius (`n_max = 3/(4πR³)`).
    #[must_use]
    pub fn ions_of_radius(radius: f64) -> Self {
        Self::SizeModified {
            site_volume: 4.0 / 3.0 * std::f64::consts::PI * radius * radius * radius,
        }
    }
}

impl Electrolyte {
    /// A 1:1 salt at `concentration` mol/L and 298.15 K, admitted on the
    /// dielectric's own switch (for [`Model::water`] that is also the Environ
    /// default of its electrolyte switch).
    #[must_use]
    pub fn monovalent(concentration: f64) -> Self {
        Self {
            concentration,
            valence: 1.0,
            temperature: 298.15,
            exclusion: None,
            response: Response::Linear,
            smoothing: 0.0,
        }
    }

    /// `βz`, in inverse Hartree per elementary charge.
    #[must_use]
    pub fn beta_z(&self) -> f64 {
        self.valence / (BOLTZMANN_HARTREE_PER_KELVIN * self.temperature)
    }

    /// The bulk packing fraction `θ = 2c/n_max` of the size-modified model;
    /// zero for point ions.
    #[must_use]
    pub fn packing(&self) -> f64 {
        match self.response {
            Response::Linear | Response::Nonlinear => 0.0,
            Response::SizeModified { site_volume } => {
                2.0 * self.concentration * PER_BOHR3_PER_MOLAR * site_volume
            }
        }
    }

    /// `k_b² = 8π z² c / (k_B T)` of the bulk electrolyte, in inverse Bohr²
    /// (Gaussian atomic units: `ε₀ k_b⁻²` is the square of the Debye length).
    #[must_use]
    pub fn bulk_screening(&self) -> f64 {
        8.0 * std::f64::consts::PI
            * self.valence
            * self.valence
            * self.concentration
            * PER_BOHR3_PER_MOLAR
            / (BOLTZMANN_HARTREE_PER_KELVIN * self.temperature)
    }

    /// The Debye length `√(ε₀/k_b²)` in a solvent of permittivity `ε₀`, in Bohr.
    #[must_use]
    pub fn debye_length(&self, permittivity: f64) -> f64 {
        (permittivity / self.bulk_screening()).sqrt()
    }

    /// The ions' switch: their own thresholds, or the dielectric's.
    fn switch(&self, dielectric: &Switch) -> Switch {
        let (rho_min, rho_max) = self
            .exclusion
            .unwrap_or((dielectric.rho_min, dielectric.rho_max));
        Switch {
            rho_min,
            rho_max,
            permittivity: 1.0,
        }
    }
}

/// The continuum: dielectric, non-electrostatic terms, electrolyte and the
/// controls of the solve. All quantities in Hartree atomic units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Model {
    /// Bulk static permittivity `ε₀`.
    pub permittivity: f64,
    /// Density at and below which the medium is bulk solvent, electrons/Bohr³.
    pub rho_min: f64,
    /// Density at and above which the medium is vacuum, electrons/Bohr³.
    pub rho_max: f64,
    /// `α + γ`, multiplying the quantum surface, in Hartree/Bohr².
    pub surface_tension: f64,
    /// `β`, multiplying the quantum volume, in Hartree/Bohr³.
    pub pressure: f64,
    /// Finite-difference width `Δ` of the quantum surface, electrons/Bohr³.
    pub surface_delta: f64,
    /// Width `σ` of the Gaussian ionic charges, in Bohr.
    pub ion_spread: f64,
    /// Tolerance of each generalised Poisson solve ([`poisson::Controls`]).
    pub tolerance: f64,
    /// Largest number of conjugate-gradient iterations per solve.
    pub max_iterations: u32,
    /// Preconditioner of the solve.
    pub preconditioner: Preconditioner,
    /// Mobile ions, or `None`.
    pub electrolyte: Option<Electrolyte>,
    /// Width `a` in Bohr of the normalised Gaussian the cavity density is
    /// convolved with before the switches read it, `c = w * n` (a nonlocal
    /// cavity as in CANDLE; VASPsol++ convolves its shape functions). It
    /// averages out the short-wavelength structure of a low-cutoff density
    /// near the thresholds, which is what stalls charged solutes, but it also
    /// raises an exponential tail `e^{−r/λ}` by `exp(a²/2λ²)` and so moves
    /// the cavity outward: the presets were fitted to the local density.
    /// Zero, the default, reads the local density.
    pub smoothing: f64,
    /// `η` in electrons/Bohr⁴ of the regularised gradient norm
    /// `√(|∇n|² + η²) − η` in the quantum surface; zero, the default, is the
    /// exact `|∇n|` of the paper.
    pub surface_floor: f64,
    /// A charge-asymmetric dielectric ([`Asymmetry`]), or `None`.
    pub asymmetry: Option<Asymmetry>,
    /// The boundary condition the reported energy refers to.
    pub boundary: Boundary,
    /// When the continuum enters the self-consistent cycle.
    pub start: Start,
}

/// The field-dependent shift of the dielectric thresholds (after CANDLE;
/// see the `asymmetry` module).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Asymmetry {
    /// `p` in elementary charges × Bohr per Hartree: positive raises the
    /// thresholds (shrinks the cavity) where the solute's field points
    /// outward, the anion-like regions, as water needs.
    pub sensitivity: f64,
    /// `D_max`: the largest shift of the log-thresholds.
    pub limit: f64,
    /// Width in Bohr of the Gaussian the density and the solute charge are
    /// smoothed with before the field is read.
    pub width: f64,
}

impl Asymmetry {
    /// CANDLE's water values: `p = 36.5`, `D_max = 3`, and the width of its
    /// Gaussian water density (1.0 Bohr from its eq. 4). The sensitivity was
    /// fitted with CANDLE's own cavity and is a starting point here, not a
    /// fit.
    #[must_use]
    pub fn candle_water() -> Self {
        Self {
            sensitivity: 36.5,
            limit: 3.0,
            width: CANDLE_WATER_WIDTH,
        }
    }
}

/// Width in Bohr of CANDLE's Gaussian model of the water electron density,
/// the root of its eq. 4 with `Z_val = 8`, `R_vdW = 1.385 Å` and
/// `n̄_c = 1.42e-3` (checked against the bisection in the tests).
pub const CANDLE_WATER_WIDTH: f64 = 0.994;

/// The boundary condition of the electrostatic solvation energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// The periodic cell as it is, with a uniform background for a charged
    /// cell (the default).
    Periodic,
    /// An isolated solute: [`run`] adds the point-countercharge correction of
    /// Andreussi and Marzari (2014) to the reported energy (cubic cells, no
    /// electrolyte). The self-consistent cycle and the forces stay periodic.
    Isolated,
}

/// When the continuum enters the self-consistent cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Start {
    /// From the first cycle (the default).
    Immediate,
    /// Vacuum cycles until the density residual falls below `residual`
    /// electrons, then the continuum, as Environ's `environ_thr`: the early
    /// densities, far from the solution, never shape a cavity.
    Delayed {
        /// Density residual `∫|ρ_out − ρ_in|` below which the continuum is
        /// switched on, electrons.
        residual: f64,
    },
}

impl Model {
    /// The `fitg03+β` water set of Andreussi, Dabo and Marzari (2012),
    /// Table 1, with `ε₀ = 78.3` (the Environ `water` default).
    #[must_use]
    pub fn water() -> Self {
        Self {
            permittivity: 78.3,
            rho_min: 1e-4,
            rho_max: 5e-3,
            surface_tension: 50.0 * HARTREE_PER_BOHR2_PER_DYN_CM,
            pressure: -0.35 * HARTREE_PER_BOHR3_PER_GPA,
            surface_delta: DEFAULT_SURFACE_DELTA,
            ion_spread: DEFAULT_ION_SPREAD,
            tolerance: DEFAULT_TOLERANCE,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            preconditioner: Preconditioner::Poisson,
            electrolyte: None,
            smoothing: 0.0,
            surface_floor: 0.0,
            asymmetry: None,
            boundary: Boundary::Periodic,
            start: Start::Immediate,
        }
    }

    /// The cation set of Dupont, Andreussi and Marzari (2013) for water, as
    /// tabulated in the Environ input reference (`water-cation`).
    #[must_use]
    pub fn water_cation() -> Self {
        Self {
            rho_min: 2e-4,
            rho_max: 3.5e-3,
            surface_tension: 5.0 * HARTREE_PER_BOHR2_PER_DYN_CM,
            pressure: 0.125 * HARTREE_PER_BOHR3_PER_GPA,
            ..Self::water()
        }
    }

    /// The anion set of Dupont, Andreussi and Marzari (2013) for water, as
    /// tabulated in the Environ input reference (`water-anion`).
    #[must_use]
    pub fn water_anion() -> Self {
        Self {
            rho_min: 2.4e-3,
            rho_max: 1.55e-2,
            surface_tension: 0.0,
            pressure: 0.45 * HARTREE_PER_BOHR3_PER_GPA,
            ..Self::water()
        }
    }

    /// The water dielectric with the non-electrostatic terms off: the
    /// electrostatic part of the model alone.
    #[must_use]
    pub fn electrostatic(permittivity: f64) -> Self {
        Self {
            permittivity,
            surface_tension: 0.0,
            pressure: 0.0,
            ..Self::water()
        }
    }

    /// The dielectric switch of this model.
    #[must_use]
    pub fn switch(&self) -> Switch {
        Switch {
            rho_min: self.rho_min,
            rho_max: self.rho_max,
            permittivity: self.permittivity,
        }
    }

    /// Refuse parameters outside their domain.
    ///
    /// # Errors
    /// `INVALID_INPUT` naming the first bad parameter.
    pub fn check(&self) -> Result<()> {
        let bad = |field: &str, message: &str| Err(invalid(field, message));
        if !self.switch().is_valid() {
            return bad(
                "solvation.dielectric",
                "need 0 < rho_min < rho_max, both finite, and a finite permittivity of at least one",
            );
        }
        if !(self.surface_tension.is_finite() && self.pressure.is_finite()) {
            return bad(
                "solvation.cavity",
                "the surface tension and pressure must be finite",
            );
        }
        if !(self.surface_delta > 0.0 && self.surface_delta < self.rho_min.max(1e-12) * 10.0) {
            return bad(
                "solvation.surface_delta",
                "the quantum-surface width must be positive and of the order of rho_min or smaller",
            );
        }
        if !(self.ion_spread > 0.0 && self.ion_spread.is_finite()) {
            return bad(
                "solvation.ion_spread",
                "the Gaussian ionic width must be positive",
            );
        }
        if !(self.tolerance > 0.0 && self.tolerance.is_finite()) || self.max_iterations == 0 {
            return bad(
                "solvation.tolerance",
                "the Poisson tolerance must be positive and at least one iteration allowed",
            );
        }
        let nonnegative = |x: f64| x >= 0.0 && x.is_finite();
        if !nonnegative(self.smoothing) || !nonnegative(self.surface_floor) {
            return bad(
                "solvation.smoothing",
                "the cavity smoothing width and the surface floor must be finite and nonnegative",
            );
        }
        if let Some(a) = &self.asymmetry
            && !(a.sensitivity.is_finite()
                && a.limit >= 0.0
                && a.limit.is_finite()
                && a.width > 0.0
                && a.width.is_finite())
        {
            return bad(
                "solvation.asymmetry",
                "need a finite sensitivity, a finite nonnegative limit and a positive width",
            );
        }
        if let Start::Delayed { residual } = self.start
            && !(residual > 0.0 && residual.is_finite())
        {
            return bad(
                "solvation.start",
                "the residual that switches the continuum on must be positive",
            );
        }
        if let Some(e) = &self.electrolyte {
            let response_ok = match e.response {
                Response::Linear | Response::Nonlinear => true,
                Response::SizeModified { site_volume } => {
                    site_volume > 0.0 && site_volume.is_finite() && e.packing() < 1.0
                }
            };
            if !(e.smoothing >= 0.0 && e.smoothing.is_finite()) {
                return bad(
                    "solvation.electrolyte.smoothing",
                    "the ion cavity's smoothing width must be finite and nonnegative",
                );
            }
            if !response_ok {
                return bad(
                    "solvation.electrolyte.response",
                    "the ion site volume must be positive and leave room for the bulk ions (2 c V_site < 1)",
                );
            }
            let ok = e.concentration > 0.0
                && e.concentration.is_finite()
                && e.valence > 0.0
                && e.valence.is_finite()
                && e.temperature > 0.0
                && e.temperature.is_finite()
                && e.switch(&self.switch()).is_valid();
            if !ok {
                return bad(
                    "solvation.electrolyte",
                    "need a positive concentration, valence and temperature, and 0 < rho_min < rho_max",
                );
            }
        }
        Ok(())
    }
}

/// The solvation terms of one density, in Hartree atomic units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// Electrostatic solvation energy `E_el` (dielectric plus electrolyte
    /// minus vacuum) of the iterate the solve returned.
    pub electrostatic: f64,
    /// `(α + γ) S`.
    pub cavitation: f64,
    /// `β V`.
    pub pressure_volume: f64,
    /// `electrostatic + cavitation + pressure_volume`: the term inside
    /// [`crate::scf::Energies::solvation`].
    pub total: f64,
    /// Quantum surface `S` in Bohr².
    pub surface: f64,
    /// Quantum volume `V` in Bohr³.
    pub volume: f64,
    /// What `electrostatic` may miss of the converged solve, in Hartree: a
    /// bound when `rigorous`, an estimate with an electrolyte.
    pub poisson_error: f64,
    /// Whether `poisson_error` is a bound.
    pub rigorous: bool,
    /// Conjugate-gradient iterations of the solve.
    pub iterations: u32,
    /// Charge carried by the electrolyte, `−(1/4π)∫k²φ`, in elementary
    /// charges; `None` without one. Equal to minus the solute charge once
    /// the cell is large enough to hold the double layer.
    pub electrolyte_charge: Option<f64>,
    /// Mean electrostatic potential energy of an electron, `−φ`, over the
    /// grid points where the medium is bulk solvent (`n ≤ ρ_min`), in
    /// Hartree; `None` when there are none. Far from every atom `−φ` is the
    /// crate's `V_ion + V_H − ψ` exactly (the pseudopotential and the
    /// Gaussian charges differ only near the nuclei), so `ε_F` minus this is
    /// the Fermi level against the solvent.
    pub solvent_potential: Option<f64>,
    /// Fraction of the Gaussian ionic charge that lies where the medium is
    /// solvent, `∫ρ_ion h(n) / ∫ρ_ion` with `h` the dielectric switch (zero
    /// in the solute, one in bulk solvent). The model assumes it is
    /// negligible; where it is not (a hydrogen's Gaussian reaching past a
    /// small cavity), the energy depends on [`Model::ion_spread`] and the
    /// cycle converges badly. Measured: 0.5 Bohr Gaussians on hydronium with
    /// the cation set changed the energy by 0.015 Hartree against 0.3 Bohr
    /// and stalled the cycle at a density residual of 6e-3.
    pub ion_overlap: f64,
    /// The isolated-boundary correction, with [`Boundary::Isolated`] and only
    /// in the report of [`run`]; `None` otherwise.
    pub isolated: Option<Isolated>,
}

/// The point-countercharge correction of a charged solute in a periodic
/// cell (see the `boundary` module), in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Isolated {
    /// What to add to [`Report::electrostatic`] (and [`Report::total`]) for
    /// the solvation energy of the isolated solute.
    pub correction: f64,
    /// Its leading term `(α₀q²/2L)(1/ε₀ − 1)`.
    pub monopole: f64,
    /// Polarisation charge outside the cell, in elementary charges: the
    /// dielectric transition is cut by the box when this is not small.
    pub lost_charge: f64,
}

/// What a run with a continuum carries in its [`System`]: the model and the
/// Gaussian ionic charge on the grid.
#[derive(Debug)]
pub(crate) struct Prepared {
    pub(crate) model: Model,
    /// The tolerance each solve inside the cycle uses: the model's, or a
    /// hundredth of the cycle's energy tolerance when that is tighter, so
    /// that the solve's error never decides convergence.
    tolerance: f64,
    /// The last reaction potential of the cycle, its next solve's start.
    /// Only the cycle reads it: reports, forces and stress start from zero,
    /// so each is a function of the ground state alone.
    start: std::sync::Mutex<Option<Vec<f64>>>,
    /// `Z_s exp(−|G|²σ²/4)` per species and shell.
    table: Vec<Vec<f64>>,
    /// The Gaussian ionic charge density on the grid, electrons/Bohr³ (positive).
    ions: Vec<f64>,
    /// Whether the continuum is in the cycle yet ([`Start`]).
    active: std::sync::atomic::AtomicBool,
}

impl Clone for Prepared {
    fn clone(&self) -> Self {
        Self {
            model: self.model,
            tolerance: self.tolerance,
            start: std::sync::Mutex::new(None),
            table: self.table.clone(),
            ions: self.ions.clone(),
            active: std::sync::atomic::AtomicBool::new(self.is_active()),
        }
    }
}

impl Prepared {
    fn is_active(&self) -> bool {
        self.active.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Whether the cycle may stop on this cycle's density residual: always
/// without a continuum or once it is active. A delayed continuum
/// ([`Start::Delayed`]) is switched on here, for the next cycle, when the
/// residual falls below its threshold; the cycle in which that happens and
/// every earlier one ran in vacuum and cannot be the last.
pub(crate) fn settled(system: &System, density_residual: f64) -> bool {
    let Some(prepared) = &system.solvent else {
        return true;
    };
    if prepared.is_active() {
        return true;
    }
    if let Start::Delayed { residual } = prepared.model.start
        && density_residual < residual
    {
        prepared
            .active
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
    false
}

/// Validate the model against the run and tabulate the ionic charge.
pub(crate) fn prepare(
    ctx: &Ctx,
    system: &System,
    model: &Model,
    energy_tolerance: f64,
) -> Result<Prepared> {
    model.check()?;
    let sigma2 = model.ion_spread * model.ion_spread;
    let table: Vec<Vec<f64>> = system
        .species
        .iter()
        .map(|s| {
            system
                .shells
                .iter()
                .map(|&g| s.z_valence * (-0.25 * g * g * sigma2).exp())
                .collect()
        })
        .collect();
    let ions = system.grid.to_real(
        ctx,
        &structure_sum(
            &system.grid,
            &system.cell,
            &system.sites,
            &system.shell_of,
            &table,
        ),
    )?;
    Ok(Prepared {
        model: *model,
        tolerance: model.tolerance.min(0.01 * energy_tolerance),
        start: std::sync::Mutex::new(None),
        table,
        ions,
        active: std::sync::atomic::AtomicBool::new(matches!(model.start, Start::Immediate)),
    })
}

/// Spectral gradient, divergence and Poisson inverse on the dense grid.
pub(crate) struct GridOps<'a> {
    ctx: &'a Ctx,
    grid: &'a DenseGrid,
    derivative: Vec<[f64; 3]>,
    laplacian: Vec<f64>,
    element: f64,
}

impl<'a> GridOps<'a> {
    pub(crate) fn new(ctx: &'a Ctx, cell: &Cell, grid: &'a DenseGrid) -> Self {
        let derivative: Vec<[f64; 3]> = (0..grid.len())
            .map(|index| grid.derivative(cell, index))
            .collect();
        let laplacian = derivative
            .iter()
            .map(|g| (g[0] * g[0] + g[1] * g[1]) + g[2] * g[2])
            .collect();
        Self {
            ctx,
            grid,
            derivative,
            laplacian,
            element: cell.volume() / grid.len() as f64,
        }
    }
}

impl FieldOps for GridOps<'_> {
    fn len(&self) -> usize {
        self.grid.len()
    }

    fn element(&self) -> f64 {
        self.element
    }

    fn gradient(&self, field: &[f64]) -> Result<[Vec<f64>; 3]> {
        let coefficients = self.grid.to_reciprocal(self.ctx, field)?;
        let mut out = [Vec::new(), Vec::new(), Vec::new()];
        for (axis, slot) in out.iter_mut().enumerate() {
            let scaled: Vec<[f64; 2]> = coefficients
                .iter()
                .zip(&self.derivative)
                .map(|(z, g)| [-g[axis] * z[1], g[axis] * z[0]])
                .collect();
            *slot = self.grid.to_real(self.ctx, &scaled)?;
        }
        Ok(out)
    }

    fn divergence(&self, field: &[Vec<f64>; 3]) -> Result<Vec<f64>> {
        let mut total = vec![[0.0, 0.0]; self.grid.len()];
        for (axis, component) in field.iter().enumerate() {
            let coefficients = self.grid.to_reciprocal(self.ctx, component)?;
            for ((t, z), g) in total.iter_mut().zip(&coefficients).zip(&self.derivative) {
                t[0] -= g[axis] * z[1];
                t[1] += g[axis] * z[0];
            }
        }
        self.grid.to_real(self.ctx, &total)
    }

    fn inverse_laplacian(&self, field: &[f64], screening: f64) -> Result<Vec<f64>> {
        let mut coefficients = self.grid.to_reciprocal(self.ctx, field)?;
        let shift = screening * screening;
        for (z, &g2) in coefficients.iter_mut().zip(&self.laplacian) {
            let m = g2 + shift;
            let factor = if m > 0.0 { 1.0 / m } else { 0.0 };
            z[0] *= factor;
            z[1] *= factor;
        }
        self.grid.to_real(self.ctx, &coefficients)
    }

    fn null_part(&self, field: &[f64]) -> Result<Vec<f64>> {
        let mut coefficients = self.grid.to_reciprocal(self.ctx, field)?;
        for (z, &g2) in coefficients.iter_mut().zip(&self.laplacian) {
            if g2 > 0.0 {
                *z = [0.0, 0.0];
            }
        }
        self.grid.to_real(self.ctx, &coefficients)
    }

    fn check_cancelled(&self) -> Result<()> {
        self.ctx.check_cancelled()
    }

    fn smooth(&self, field: &[f64], width: f64) -> Result<Vec<f64>> {
        let mut coefficients = self.grid.to_reciprocal(self.ctx, field)?;
        let a2 = 0.5 * width * width;
        for (z, &g2) in coefficients.iter_mut().zip(&self.laplacian) {
            let factor = (-a2 * g2).exp();
            z[0] *= factor;
            z[1] *= factor;
        }
        self.grid.to_real(self.ctx, &coefficients)
    }
}

/// The non-electrostatic part of one density.
struct Cavity {
    surface: f64,
    volume: f64,
    potential: Vec<f64>,
    /// `∇n` and `f(n)`, kept for the stress; empty when the surface term is off.
    gradient: [Vec<f64>; 3],
    weight: Vec<f64>,
    weight_slope: Vec<f64>,
    /// `√(|∇n|² + η²)`, the norm the surface integrand and its flux divide
    /// by; empty unless [`Model::surface_floor`] is set (it is then `|∇n|`).
    norm: Vec<f64>,
    solute: Vec<f64>,
    solute_slope: Vec<f64>,
}

fn cavity(ops: &GridOps<'_>, model: &Model, density: &[f64]) -> Result<Cavity> {
    let n = density.len();
    let switch = model.switch();
    let mut out = Cavity {
        surface: 0.0,
        volume: 0.0,
        potential: vec![0.0; n],
        gradient: [Vec::new(), Vec::new(), Vec::new()],
        weight: Vec::new(),
        weight_slope: Vec::new(),
        norm: Vec::new(),
        solute: Vec::new(),
        solute_slope: Vec::new(),
    };
    if model.pressure != 0.0 {
        let values: Vec<_> = density.iter().map(|&r| switch.solute(r)).collect();
        out.solute = values.iter().map(|v| v.value).collect();
        out.solute_slope = values.iter().map(|v| v.slope).collect();
        out.volume = ops.element() * reduce::sum(&out.solute);
        for (p, s) in out.potential.iter_mut().zip(&out.solute_slope) {
            *p += model.pressure * s;
        }
    }
    if model.surface_tension != 0.0 {
        let gradient = ops.gradient(density)?;
        let floor = model.surface_floor;
        let norms: Vec<f64> = (0..n)
            .map(|j| {
                let squared = (gradient[0][j] * gradient[0][j] + gradient[1][j] * gradient[1][j])
                    + gradient[2][j] * gradient[2][j];
                if floor > 0.0 {
                    (squared + floor * floor).sqrt()
                } else {
                    squared.sqrt()
                }
            })
            .collect();
        // The integrand's norm: |∇n|, or √(|∇n|² + η²) − η.
        let measure: Vec<f64> = if floor > 0.0 {
            norms.iter().map(|m| m - floor).collect()
        } else {
            Vec::new()
        };
        let measure = if floor > 0.0 { &measure } else { &norms };
        let values: Vec<_> = density
            .iter()
            .map(|&r| switch.surface_weight(r, model.surface_delta))
            .collect();
        let weight: Vec<f64> = values.iter().map(|v| v.value).collect();
        let weight_slope: Vec<f64> = values.iter().map(|v| v.slope).collect();
        let integrand: Vec<f64> = weight.iter().zip(measure).map(|(f, u)| f * u).collect();
        out.surface = ops.element() * reduce::sum(&integrand);
        let flux: [Vec<f64>; 3] = std::array::from_fn(|axis| {
            (0..n)
                .map(|j| {
                    if weight[j] == 0.0 || norms[j] == 0.0 {
                        0.0
                    } else {
                        weight[j] * gradient[axis][j] / norms[j]
                    }
                })
                .collect()
        });
        let divergence = ops.divergence(&flux)?;
        for j in 0..n {
            out.potential[j] +=
                model.surface_tension * (weight_slope[j] * measure[j] - divergence[j]);
        }
        out.gradient = gradient;
        out.weight = weight;
        out.weight_slope = weight_slope;
        if floor > 0.0 {
            out.norm = norms;
        }
    }
    Ok(out)
}

/// The field-dependent shift of the thresholds.
type ShiftField = asymmetry::Shift;

fn shift_of(
    ops: &GridOps<'_>,
    model: &Model,
    density: &[f64],
    ions: &[f64],
) -> Result<Option<ShiftField>> {
    model
        .asymmetry
        .map(|a| asymmetry::shift(ops, density, ions, a.sensitivity, a.limit, a.width))
        .transpose()
}

fn shift_values(shift: &ShiftField) -> &[f64] {
    &shift.value
}

/// `(∂E/∂n, ∂E/∂ρ_ion)` of the shift for `∂E/∂t = weight`.
fn shift_backward(
    ops: &GridOps<'_>,
    model: &Model,
    shift: &ShiftField,
    weight: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let a = model
        .asymmetry
        .ok_or_else(|| invalid("solvation.asymmetry", "no asymmetry"))?;
    asymmetry::backward(ops, shift, weight, a.sensitivity, a.width)
}

/// The nonlinear electrolyte's ions on the grid.
fn ions_of<'a>(electrolyte: &Electrolyte, admitted: &'a [f64]) -> nonlinear::Ions<'a> {
    nonlinear::Ions {
        admitted,
        bulk_screening: electrolyte.bulk_screening(),
        beta_z: electrolyte.beta_z(),
        packing: electrolyte.packing(),
    }
}

fn solve_nonlinear(
    ops: &GridOps<'_>,
    charge: &[f64],
    permittivity: &[f64],
    electrolyte: &Electrolyte,
    admitted: &[f64],
    controls: &Controls,
    start: Option<&[f64]>,
) -> Result<Solution> {
    nonlinear::solve(
        ops,
        charge,
        &Medium {
            permittivity,
            screening: None,
        },
        &ions_of(electrolyte, admitted),
        controls,
        start,
    )
}

/// `(U, U′)` of the nonlinear ions at the potential `phi`, per unit `h`.
fn ion_free_energy(electrolyte: &Electrolyte, phi: f64) -> (f64, f64) {
    let [u, du, _] = ions_of(electrolyte, &[]).free_energy(phi);
    (u, du)
}

/// Everything one density gives: the solve, the medium and the cavity.
struct State {
    solution: Solution,
    /// The density the switches read: the valence density, or its
    /// convolution with [`Model::smoothing`].
    cavity_density: Vec<f64>,
    permittivity: Vec<f64>,
    /// `∂ε/∂c` at fixed shift, `c` the cavity density.
    permittivity_slope: Vec<f64>,
    /// `(k², dk²/dc)` with a linear electrolyte; `(h, dh/dc)` with a
    /// nonlinear one.
    screening: Option<(Vec<f64>, Vec<f64>)>,
    /// The density the ions' switch reads when it has its own smoothing
    /// ([`Electrolyte::smoothing`]); `None` when it reads `cavity_density`.
    ion_density: Option<Vec<f64>>,
    /// With an electrolyte, `πQZσ²/Ω` and its density derivative
    /// `−πZσ²/Ω` (see [`background`]); zeros otherwise.
    background: (f64, f64),
    cavity: Cavity,
    /// The threshold shift of a charge-asymmetric dielectric.
    shift: Option<ShiftField>,
}

impl State {
    /// `φ = φ₀ + ψ` at grid point `j`.
    fn potential(&self, j: usize) -> f64 {
        self.solution.vacuum[j] + self.solution.reaction[j]
    }

    /// `|∇φ|²` at grid point `j`.
    fn field2(&self, j: usize) -> f64 {
        let s = &self.solution;
        let g = std::array::from_fn::<f64, 3, _>(|a| {
            s.vacuum_gradient[a][j] + s.reaction_gradient[a][j]
        });
        (g[0] * g[0] + g[1] * g[1]) + g[2] * g[2]
    }
}

/// Whether the model is the plain SCCS of the first round, whose arithmetic
/// the default path keeps bit for bit.
fn is_plain(model: &Model) -> bool {
    model.smoothing == 0.0
        && model.asymmetry.is_none()
        && model
            .electrolyte
            .is_none_or(|e| e.response == Response::Linear && e.smoothing == 0.0)
}

/// The uniform-background term of a charged cell whose countercharge is an
/// electrolyte.
///
/// The vacuum energy the solve subtracts is that of Gaussian ions in a
/// uniform background, while the crate's own vacuum energy (Hartree, local
/// pseudopotential, Ewald) is that of point ions in one. The two differ by
/// the Gaussians' self-energy and short-range overlaps, which the
/// electrolyte's energy contains equally and which cancel, and by one term
/// that only the background sees: for net charge `Q` and total ionic charge
/// `Z` the Gaussian jellium energy exceeds the point one by `πQZσ²/Ω` (the
/// `G = 0` remainder of the Ewald sum with splitting width `σ`). In a
/// dielectric without ions the background is there on both sides and the
/// term cancels; with an electrolyte the background is gone from the
/// solvated energy, so the term is added back. Without it the energy of a
/// charged cell would depend on `σ`.
fn background(system: &System, prepared: &Prepared, density: &[f64], element: f64) -> (f64, f64) {
    if prepared.model.electrolyte.is_none() {
        return (0.0, 0.0);
    }
    let ionic: f64 = system
        .sites
        .iter()
        .map(|s| system.species[s.species].z_valence)
        .sum();
    let electrons = element * reduce::sum(density);
    let sigma2 = prepared.model.ion_spread * prepared.model.ion_spread;
    let slope = -std::f64::consts::PI * ionic * sigma2 / system.cell.volume();
    (-slope * (ionic - electrons), slope)
}

#[allow(
    clippy::too_many_lines,
    reason = "the cavity, the medium, the electrolyte and the solve in turn"
)]
fn state(
    ops: &GridOps<'_>,
    system: &System,
    prepared: &Prepared,
    density: &[f64],
    in_cycle: bool,
) -> Result<State> {
    let model = &prepared.model;
    let switch = model.switch();
    let cavity_density = if model.smoothing > 0.0 {
        ops.smooth(density, model.smoothing)?
    } else {
        density.to_vec()
    };
    let shift = shift_of(ops, model, density, &prepared.ions)?;
    let (permittivity, permittivity_slope): (Vec<f64>, Vec<f64>) = match &shift {
        None => {
            let values: Vec<_> = cavity_density
                .iter()
                .map(|&r| switch.permittivity(r))
                .collect();
            (
                values.iter().map(|v| v.value).collect(),
                values.iter().map(|v| v.slope).collect(),
            )
        }
        Some(shift) => cavity_density
            .iter()
            .zip(shift_values(shift))
            .map(|(&r, &t)| {
                // ε(c e^{−t}): ∂ε/∂c = ε̂′ e^{−t}.
                let scale = (-t).exp();
                let v = switch.permittivity(r * scale);
                (v.value, v.slope * scale)
            })
            .unzip(),
    };
    let ion_density = match &model.electrolyte {
        Some(e) if e.smoothing > 0.0 => Some(ops.smooth(density, e.smoothing)?),
        _ => None,
    };
    let screening = model.electrolyte.map(|e| {
        let ions = e.switch(&switch);
        let values: Vec<_> = ion_density
            .as_ref()
            .unwrap_or(&cavity_density)
            .iter()
            .map(|&r| ions.switch(r))
            .collect();
        if e.response == Response::Linear {
            let bulk = e.bulk_screening();
            (
                values.iter().map(|v| bulk * v.value).collect::<Vec<f64>>(),
                values.iter().map(|v| bulk * v.slope).collect::<Vec<f64>>(),
            )
        } else {
            (
                values.iter().map(|v| v.value).collect::<Vec<f64>>(),
                values.iter().map(|v| v.slope).collect::<Vec<f64>>(),
            )
        }
    });
    let charge: Vec<f64> = prepared
        .ions
        .iter()
        .zip(density)
        .map(|(i, n)| i - n)
        .collect();
    let controls = Controls {
        tolerance: prepared.tolerance,
        relative: if in_cycle { CYCLE_REDUCTION } else { 0.0 },
        max_iterations: model.max_iterations,
        preconditioner: model.preconditioner,
    };
    let start = if in_cycle {
        prepared
            .start
            .lock()
            .map_err(|_| QError::Numeric {
                operation: "qemicore_pw::solvation::state".into(),
                message: "the warm-start cache was poisoned by a panic".into(),
            })?
            .clone()
    } else {
        None
    };
    let solution = match (&model.electrolyte, &screening) {
        (Some(e), Some((admitted, _))) if e.response != Response::Linear => solve_nonlinear(
            ops,
            &charge,
            &permittivity,
            e,
            admitted,
            &controls,
            start.as_deref(),
        )?,
        _ => {
            let medium = Medium {
                permittivity: &permittivity,
                screening: screening.as_ref().map(|(k, _)| k.as_slice()),
            };
            poisson::solve(ops, &charge, &medium, &controls, start.as_deref())?
        }
    };
    if in_cycle
        && solution.stopped
        && let Ok(mut slot) = prepared.start.lock()
    {
        *slot = Some(solution.reaction.clone());
    }
    if !solution.stopped {
        return Err(QError::Numeric {
            operation: "qemicore_pw::solvation::state".into(),
            message: format!(
                "the generalised Poisson solve stopped after {} iterations with an energy error of {:e} Hartree (tolerance {:e}); raise solvation.max_iterations or loosen solvation.tolerance",
                solution.iterations, solution.error, prepared.tolerance
            ),
        });
    }
    let cavity = cavity(ops, model, &cavity_density)?;
    Ok(State {
        solution,
        cavity_density,
        permittivity,
        permittivity_slope,
        screening,
        ion_density,
        background: background(system, prepared, density, ops.element()),
        cavity,
        shift,
    })
}

fn report(state: &State, prepared: &Prepared, element: f64) -> Report {
    let model = &prepared.model;
    let s = &state.solution;
    let switch = model.switch();
    let density = &state.cavity_density;
    let overlap: Vec<f64> = prepared
        .ions
        .iter()
        .zip(density)
        .map(|(i, &n)| i * switch.switch(n).value)
        .collect();
    let ion_overlap = reduce::sum(&overlap) / reduce::sum(&prepared.ions);
    let cavitation = model.surface_tension * state.cavity.surface;
    let pressure_volume = model.pressure * state.cavity.volume;
    let electrolyte_charge = match (&model.electrolyte, &state.screening) {
        (Some(e), Some((h, _))) if e.response != Response::Linear => {
            let charge: Vec<f64> = (0..density.len())
                .map(|j| {
                    if h[j] == 0.0 {
                        0.0
                    } else {
                        h[j] * ion_free_energy(e, state.potential(j)).1
                    }
                })
                .collect();
            Some(-element * reduce::sum(&charge))
        }
        _ => state.screening.as_ref().map(|(k2, _)| {
            let charge: Vec<f64> = (0..density.len())
                .map(|j| k2[j] * (s.vacuum[j] + s.reaction[j]))
                .collect();
            -element * reduce::sum(&charge) / (4.0 * std::f64::consts::PI)
        }),
    };
    let bulk: Vec<f64> = (0..density.len())
        .filter(|&j| density[j] <= model.rho_min)
        .map(|j| -(s.vacuum[j] + s.reaction[j]))
        .collect();
    let electrostatic = s.energy + state.background.0;
    Report {
        electrostatic,
        cavitation,
        pressure_volume,
        total: electrostatic + cavitation + pressure_volume,
        surface: state.cavity.surface,
        volume: state.cavity.volume,
        poisson_error: s.error,
        rigorous: s.rigorous,
        iterations: s.iterations,
        electrolyte_charge,
        solvent_potential: (!bulk.is_empty()).then(|| reduce::sum(&bulk) / bulk.len() as f64),
        ion_overlap,
        isolated: None,
    }
}

/// The potential and terms of one density inside the cycle.
#[derive(Debug, Clone)]
pub(crate) struct Evaluation {
    /// `δE_solv/δn` on the grid, the same for both spins.
    pub(crate) potential: Vec<f64>,
    pub(crate) report: Report,
}

/// The pointwise sensitivity `∂E_solv/∂c` to the cavity density, the
/// threshold-shift sensitivity `∂E/∂t`, and the electrolyte part on its own.
struct Sensitivity {
    /// `∂E/∂c`, `c` the cavity density.
    cavity: Vec<f64>,
    /// `∂E/∂c_ion` when the ions read their own smoothed density; their
    /// part is in `cavity` otherwise.
    ions: Option<Vec<f64>>,
    /// `∂E/∂t` of the threshold shift.
    shift: Option<Vec<f64>>,
}

fn sensitivities(state: &State, model: &Model) -> Sensitivity {
    let eighth = 1.0 / (8.0 * std::f64::consts::PI);
    let n = state.cavity_density.len();
    let mut cavity = Vec::with_capacity(n);
    let mut ions = state.ion_density.as_ref().map(|_| Vec::with_capacity(n));
    let mut shift = state.shift.as_ref().map(|_| Vec::with_capacity(n));
    for j in 0..n {
        let field = eighth * state.field2(j);
        let mut g = -field * state.permittivity_slope[j];
        if let (Some(e), Some((k, slope))) = (&model.electrolyte, &state.screening) {
            let phi = state.potential(j);
            let part = if e.response == Response::Linear {
                -eighth * slope[j] * phi * phi
            } else if k[j] != 0.0 || slope[j] != 0.0 {
                -slope[j] * ion_free_energy(e, phi).0
            } else {
                0.0
            };
            match &mut ions {
                Some(ions) => ions.push(part),
                None => g += part,
            }
        }
        g += state.cavity.potential[j];
        cavity.push(g);
        if let Some(t) = &mut shift {
            // ε(c e^{−t}): ∂ε/∂t = −c ∂ε/∂c, so ∂E/∂t = (1/8π)|∇φ|² c ∂ε/∂c.
            t.push(field * state.cavity_density[j] * state.permittivity_slope[j]);
        }
    }
    Sensitivity {
        cavity,
        ions,
        shift,
    }
}

/// `∂E_solv/∂n` and the extra potential `χ = ∂E/∂ρ_ion` the ions feel
/// beyond the reaction potential (nonzero only with an asymmetric cavity).
fn derivatives(
    ops: &GridOps<'_>,
    state: &State,
    model: &Model,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    let Sensitivity {
        cavity,
        ions,
        shift,
    } = sensitivities(state, model);
    let mut potential = if model.smoothing > 0.0 {
        ops.smooth(&cavity, model.smoothing)?
    } else {
        cavity
    };
    if let (Some(ions), Some(e)) = (&ions, &model.electrolyte) {
        for (p, x) in potential.iter_mut().zip(ops.smooth(ions, e.smoothing)?) {
            *p += x;
        }
    }
    let mut ionic = None;
    if let (Some(field), Some(weight)) = (&state.shift, &shift) {
        let (density, chi) = shift_backward(ops, model, field, weight)?;
        for (p, d) in potential.iter_mut().zip(&density) {
            *p += d;
        }
        ionic = Some(chi);
    }
    for (j, p) in potential.iter_mut().enumerate() {
        *p += state.background.1 - state.solution.reaction[j];
    }
    Ok((potential, ionic))
}

/// `E_solv` and `δE_solv/δn` for the total valence density `density`, or
/// `None` when the run has no continuum or a delayed one is not yet on.
pub(crate) fn evaluate(ctx: &Ctx, system: &System, density: &[f64]) -> Result<Option<Evaluation>> {
    let Some(prepared) = &system.solvent else {
        return Ok(None);
    };
    if !prepared.is_active() {
        return Ok(None);
    }
    let ops = GridOps::new(ctx, &system.cell, &system.grid);
    let state = state(&ops, system, prepared, density, true)?;
    let potential = if is_plain(&prepared.model) {
        let s = &state.solution;
        let eighth = 1.0 / (8.0 * std::f64::consts::PI);
        (0..density.len())
            .map(|j| {
                let g = std::array::from_fn::<f64, 3, _>(|a| {
                    s.vacuum_gradient[a][j] + s.reaction_gradient[a][j]
                });
                let field2 = (g[0] * g[0] + g[1] * g[1]) + g[2] * g[2];
                let mut v = -s.reaction[j] - eighth * state.permittivity_slope[j] * field2;
                if let Some((_, slope)) = &state.screening {
                    let phi = s.vacuum[j] + s.reaction[j];
                    v -= eighth * slope[j] * phi * phi;
                }
                (v + state.background.1) + state.cavity.potential[j]
            })
            .collect()
    } else {
        derivatives(&ops, &state, &prepared.model)?.0
    };
    Ok(Some(Evaluation {
        potential,
        report: report(&state, prepared, ops.element()),
    }))
}

fn prepared_of(ground: &Ground) -> Result<&Prepared> {
    ground.system.solvent.as_ref().ok_or_else(|| {
        invalid(
            "pw.solvation",
            "this ground state was computed without a continuum solvent",
        )
    })
}

/// The solvation terms of a converged ground state with a continuum,
/// re-evaluated at its density, with the isolated-boundary correction when
/// the model asks for it.
///
/// # Errors
/// Refuses an unconverged ground state and one computed without a
/// continuum; propagates a Poisson solve that does not converge, transform
/// memory errors and cancellation.
pub fn run(ctx: &Ctx, ground: &Ground) -> Result<Report> {
    ctx.check_cancelled()?;
    require_converged(ground, "solvation reports")?;
    let prepared = prepared_of(ground)?;
    let system = &ground.system;
    let density = total_density(&ground.density);
    let ops = GridOps::new(ctx, &system.cell, &system.grid);
    let state = state(&ops, system, prepared, &density, false)?;
    let mut out = report(&state, prepared, ops.element());
    if prepared.model.boundary == Boundary::Isolated {
        out.isolated = Some(isolated(&ops, system, prepared, &density, &state)?);
    }
    Ok(out)
}

/// The point-countercharge correction of [`Boundary::Isolated`].
fn isolated(
    ops: &GridOps<'_>,
    system: &System,
    prepared: &Prepared,
    density: &[f64],
    state: &State,
) -> Result<Isolated> {
    let side = cubic_side(&system.cell).ok_or_else(|| {
        unsupported(
            "the isolated-boundary correction in a non-cubic cell",
            "the point-countercharge expansion is derived for a cubic cell",
        )
    })?;
    // The centre of the ionic charge, its sites unwrapped around the first.
    let first = system.sites.first().map_or([0.0; 3], |s| s.fractional);
    let mut weight = 0.0;
    let mut centre = [0.0; 3];
    for site in &system.sites {
        let z = system.species[site.species].z_valence;
        for a in 0..3 {
            let d = site.fractional[a] - first[a];
            centre[a] += z * (first[a] + d - d.round());
        }
        weight += z;
    }
    let centre = centre.map(|c| c / weight * side);
    let dims = system.grid.dims();
    let mut displacement = Vec::with_capacity(system.grid.len());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let f = [i, j, k];
                displacement.push(std::array::from_fn(|a| {
                    let d = f[a] as f64 / dims[a] as f64 * side - centre[a];
                    d - side * (d / side).round()
                }));
            }
        }
    }
    let charge: Vec<f64> = prepared
        .ions
        .iter()
        .zip(density)
        .map(|(i, n)| i - n)
        .collect();
    let model = &prepared.model;
    let correction = boundary::correction(
        ops,
        &boundary::Frame { side, displacement },
        &charge,
        &state.permittivity,
        model.permittivity,
        state.solution.energy,
        prepared.tolerance.min(1e-12),
        model.max_iterations.saturating_mul(4),
    )?;
    Ok(Isolated {
        correction: correction.energy,
        monopole: correction.monopole,
        lost_charge: correction.lost_charge,
    })
}

/// The side of a cubic cell with axes along x, y, z, or `None`.
fn cubic_side(cell: &Cell) -> Option<f64> {
    let v = cell.lattice().vectors_bohr();
    let side = v[0][0];
    let tolerance = 1e-9 * side.abs();
    let cubic = (0..3).all(|i| {
        (0..3).all(|a| {
            let expected = if i == a { side } else { 0.0 };
            (v[i][a] - expected).abs() <= tolerance
        })
    });
    (cubic && side > 0.0).then_some(side)
}

/// The force of the reaction field on the Gaussian ions,
/// `F_a = −∂/∂τ_a ∫ρ_a ψ`, for a ground state with a continuum, in
/// Hartree/Bohr in site order; zeros without one. With a charge-asymmetric
/// cavity the ions also feel `χ`, the potential through which they shift
/// the thresholds.
pub(crate) fn forces(ctx: &Ctx, ground: &Ground) -> Result<Vec<[f64; 3]>> {
    forces_at(ctx, &ground.system, &total_density(&ground.density))
}

/// [`forces`] at a given total valence density: the explicit position
/// derivative of `E_solv` at fixed density.
pub(crate) fn forces_at(ctx: &Ctx, system: &System, density: &[f64]) -> Result<Vec<[f64; 3]>> {
    let Some(prepared) = &system.solvent else {
        return Ok(vec![[0.0; 3]; system.sites.len()]);
    };
    let ops = GridOps::new(ctx, &system.cell, &system.grid);
    let state = state(&ops, system, prepared, density, false)?;
    let acting = if state.shift.is_some() {
        let (_, chi) = derivatives(&ops, &state, &prepared.model)?;
        let mut total = state.solution.reaction.clone();
        if let Some(chi) = chi {
            for (t, c) in total.iter_mut().zip(&chi) {
                *t += c;
            }
        }
        total
    } else {
        state.solution.reaction.clone()
    };
    let reaction = system.grid.to_reciprocal(ctx, &acting)?;
    let grid = &system.grid;
    Ok(system
        .sites
        .iter()
        .map(|site| {
            let mut force = [0.0; 3];
            for (index, value) in reaction.iter().enumerate() {
                let shell = system.shell_of[index];
                if shell == NO_SHELL || shell == 0 {
                    continue;
                }
                let n = grid.frequency()[index];
                let (s, c) = phase(n, site.fractional).sin_cos();
                let weight =
                    prepared.table[site.species][shell as usize] * (value[0] * s + value[1] * c);
                let g = system.cell.reciprocal(n.map(f64::from));
                for axis in 0..3 {
                    force[axis] += g[axis] * weight;
                }
            }
            force
        })
        .collect())
}

/// The strain derivative `(1/Ω) ∂E_solv/∂ε_αβ` of a ground state with a
/// continuum at fixed grid values of the wavefunction coefficients (so the
/// density's grid values scale as `1/Ω`), fixed fractional positions and a
/// fixed integer basis, in Hartree/Bohr³; zeros without one.
///
/// Derived here; no published expression was found. The electrostatic part
/// follows from the envelope theorem: `E_el` is the maximum over `φ` of a
/// functional whose explicit strain dependence is the volume element, the
/// metric in `∇` (`∂_α → ∂_α − ε_αβ ∂_β`), the density in `ε(n)` and
/// `k²(n)`, and the form factor of the Gaussian ions; the same for the
/// vacuum term it subtracts. With `N` grid points:
///
/// `σ_el = T_ion[ψ]/Ω − (1/8πN) Σ_j {δ_αβ[(ε − nε′)|∇φ|² − |∇φ₀|² + (k² − nk²′)φ²]
///          − 2(ε ∂_αφ ∂_βφ − ∂_αφ₀ ∂_βφ₀)}`,
///
/// `T_ion[ψ] = −Σ_{G≠0} Re{ψ(G)* Σ_a e^{−iG·τ_a} t_a′(|G|)} G_αG_β/|G|`
/// with `t_a = Z_a exp(−|G|²σ²/4)`. The surface and volume give
///
/// `σ_cav = (1/N) Σ_j {(α + γ)[−δ_αβ n f′|∇n| − f ∂_αn ∂_βn/|∇n|] + β δ_αβ (ϑ − nϑ′)}`.
///
/// With a nonlinear electrolyte `(k² − nk²′)φ²/8π` becomes `(h − nh′)U(φ)`.
/// With a smoothed cavity `n` in these terms is the cavity density
/// `c = w * n`, whose grid values also scale as `1/Ω`, and the kernel
/// `w(|G|) = exp(−|G|²a²/2)` adds
/// `Σ_G Re{g(G)* n(G)} a² w(|G|) G_αG_β`, `g = ∂E/∂c` pointwise. A
/// charge-asymmetric cavity has no stress here (refused).
pub(crate) fn stress(ctx: &Ctx, ground: &Ground) -> Result<[[f64; 3]; 3]> {
    stress_at(ctx, &ground.system, &total_density(&ground.density))
}

/// [`stress`] at a given total valence density: the explicit strain
/// derivative of `E_solv` with the density's grid values scaling as `1/Ω`.
#[allow(
    clippy::too_many_lines,
    reason = "the ion, dielectric, electrolyte, surface and volume terms in turn"
)]
pub(crate) fn stress_at(ctx: &Ctx, system: &System, density: &[f64]) -> Result<[[f64; 3]; 3]> {
    let Some(prepared) = &system.solvent else {
        return Ok([[0.0; 3]; 3]);
    };
    let model = &prepared.model;
    if model.asymmetry.is_some() {
        return Err(unsupported(
            "the stress of a charge-asymmetric continuum cavity",
            "its strain derivative is not derived; use the symmetric cavity for cell relaxations",
        ));
    }
    let ops = GridOps::new(ctx, &system.cell, &system.grid);
    let state = state(&ops, system, prepared, density, false)?;
    let s = &state.solution;
    let c = &state.cavity_density;
    let n = density.len();
    let volume = system.cell.volume();
    let eighth = 1.0 / (8.0 * std::f64::consts::PI);
    let mut tensor = [[0.0; 3]; 3];
    // Gaussian ions: the radial slope of their form factor.
    let sigma2 = model.ion_spread * model.ion_spread;
    let reaction = system.grid.to_reciprocal(ctx, &s.reaction)?;
    let grid = &system.grid;
    for (index, value) in reaction.iter().enumerate() {
        let shell = system.shell_of[index];
        if shell == NO_SHELL || shell == 0 {
            continue;
        }
        let modulus = system.shells[shell as usize];
        let nvec = grid.frequency()[index];
        let mut sum = 0.0;
        for site in &system.sites {
            let (sn, cs) = phase(nvec, site.fractional).sin_cos();
            let slope = -0.5 * modulus * sigma2 * prepared.table[site.species][shell as usize];
            sum += slope * (value[0] * cs - value[1] * sn);
        }
        let g = system.cell.reciprocal(nvec.map(f64::from));
        let scale = -sum / (modulus * volume);
        for a in 0..3 {
            for b in 0..3 {
                tensor[a][b] += scale * g[a] * g[b];
            }
        }
    }
    let nonlinear = model.electrolyte.filter(|e| e.response != Response::Linear);
    // Gradient terms of the dielectric, electrolyte, surface and volume.
    let mut diagonal = Vec::with_capacity(n);
    let mut directional = [[0.0; 3]; 3].map(|row: [f64; 3]| row.map(|_| Vec::with_capacity(n)));
    for j in 0..n {
        let g: [f64; 3] =
            std::array::from_fn(|a| s.vacuum_gradient[a][j] + s.reaction_gradient[a][j]);
        let g0: [f64; 3] = std::array::from_fn(|a| s.vacuum_gradient[a][j]);
        let field2 = (g[0] * g[0] + g[1] * g[1]) + g[2] * g[2];
        let vacuum2 = (g0[0] * g0[0] + g0[1] * g0[1]) + g0[2] * g0[2];
        let e = state.permittivity[j];
        let mut d = -eighth * ((e - c[j] * state.permittivity_slope[j]) * field2 - vacuum2);
        if let Some((k2, slope)) = &state.screening {
            let phi = s.vacuum[j] + s.reaction[j];
            let ci = state.ion_density.as_ref().map_or(c[j], |x| x[j]);
            match &nonlinear {
                None => d -= eighth * (k2[j] - ci * slope[j]) * phi * phi,
                Some(electrolyte) => {
                    if k2[j] != 0.0 || slope[j] != 0.0 {
                        d -= (k2[j] - ci * slope[j]) * ion_free_energy(electrolyte, phi).0;
                    }
                }
            }
        }
        let mut norm = 0.0;
        if model.surface_tension != 0.0 {
            let u: [f64; 3] = std::array::from_fn(|a| state.cavity.gradient[a][j]);
            norm = ((u[0] * u[0] + u[1] * u[1]) + u[2] * u[2]).sqrt();
            let (measure, divisor) = if state.cavity.norm.is_empty() {
                (norm, norm)
            } else {
                let m = state.cavity.norm[j];
                (m - model.surface_floor, m)
            };
            d -= model.surface_tension * c[j] * state.cavity.weight_slope[j] * measure;
            if !state.cavity.norm.is_empty() {
                // √(|∇c|² + η²) − η is not homogeneous in c: the volume
                // element's f·measure and the 1/Ω scaling's −f|∇c|²/m no
                // longer cancel.
                d += model.surface_tension
                    * state.cavity.weight[j]
                    * (measure - norm * norm / divisor);
            }
            norm = divisor;
        }
        if model.pressure != 0.0 {
            d += model.pressure * (state.cavity.solute[j] - c[j] * state.cavity.solute_slope[j]);
        }
        diagonal.push(d);
        for a in 0..3 {
            for b in 0..3 {
                let mut x = 2.0 * eighth * (e * g[a] * g[b] - g0[a] * g0[b]);
                if model.surface_tension != 0.0 && norm > 0.0 && state.cavity.weight[j] != 0.0 {
                    x -= model.surface_tension
                        * state.cavity.weight[j]
                        * state.cavity.gradient[a][j]
                        * state.cavity.gradient[b][j]
                        / norm;
                }
                directional[a][b].push(x);
            }
        }
    }
    let points = n as f64;
    // πQZσ²/Ω at fixed Q: only the volume moves.
    let trace = reduce::sum(&diagonal) / points - state.background.0 / volume;
    for a in 0..3 {
        tensor[a][a] += trace;
        for b in 0..3 {
            tensor[a][b] += reduce::sum(&directional[a][b]) / points;
        }
    }
    // The smoothing kernels' metric: Σ_G Re{g(G)* n(G)} a² w G_αG_β for each.
    let sensitivity = sensitivities(&state, model);
    let kernels = [
        (model.smoothing, Some(&sensitivity.cavity)),
        (
            model.electrolyte.map_or(0.0, |e| e.smoothing),
            sensitivity.ions.as_ref(),
        ),
    ];
    let mut n_coefficients = None;
    for (width, weight) in kernels {
        let Some(weight) = weight.filter(|_| width > 0.0) else {
            continue;
        };
        if n_coefficients.is_none() {
            n_coefficients = Some(system.grid.to_reciprocal(ctx, density)?);
        }
        let n_coefficients = n_coefficients.as_ref().unwrap_or_else(|| unreachable!());
        let g_coefficients = system.grid.to_reciprocal(ctx, weight)?;
        let a2 = width * width;
        let mut kernel = [[0.0; 3]; 3];
        for index in 0..grid.len() {
            let k = grid.derivative(&system.cell, index);
            let k2 = (k[0] * k[0] + k[1] * k[1]) + k[2] * k[2];
            if k2 == 0.0 {
                continue;
            }
            let (gz, nz) = (g_coefficients[index], n_coefficients[index]);
            let power = (gz[0] * nz[0] + gz[1] * nz[1]) * a2 * (-0.5 * a2 * k2).exp();
            for a in 0..3 {
                for b in 0..3 {
                    kernel[a][b] += power * k[a] * k[b];
                }
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                tensor[a][b] += kernel[a][b];
            }
        }
    }
    Ok(tensor)
}

/// Refuse combinations the continuum is not derived for, and return the
/// warnings of the ones it runs with a caveat.
pub(crate) fn check(
    system: &System,
    model: &Model,
    noncollinear: bool,
    dipole_correction: bool,
    charge: f64,
) -> Result<Vec<String>> {
    model.check()?;
    if noncollinear {
        return Err(unsupported(
            "a continuum solvent with non-collinear spin",
            "the continuum is wired into the collinear cycle scf::run only",
        ));
    }
    if system.slab.is_some() && dipole_correction {
        return Err(unsupported(
            "a continuum solvent on a slab with the dipole correction",
            "the sawtooth corrects the vacuum Poisson equation, not the dielectric or an ionic countercharge; set dipole_correction to false (an electrolyte screens the slab's field, a dielectric alone screens the image field by the bulk permittivity)",
        ));
    }
    if model.boundary == Boundary::Isolated {
        if model.electrolyte.is_some() {
            return Err(unsupported(
                "the isolated-boundary correction with an electrolyte",
                "the electrolyte neutralises the cell and screens the images itself; use the periodic boundary",
            ));
        }
        if system.slab.is_some() || cubic_side(&system.cell).is_none() {
            return Err(unsupported(
                "the isolated-boundary correction outside a cubic cell",
                "the point-countercharge expansion is derived for a molecule in a cubic box",
            ));
        }
    }
    let mut warnings = Vec::new();
    // The Gaussian charges' Fourier tail at the edge of the density sphere,
    // exp(−|G_max|²σ²/4) with |G_max|²/2 = 4 × cutoff × grid factor.
    let tail =
        (-2.0 * system.cutoff * system.grid_factor * model.ion_spread * model.ion_spread).exp();
    if tail > GAUSSIAN_TAIL_LIMIT {
        warnings.push(format!(
            "the Gaussian ionic charges of width {} Bohr are truncated at this cutoff (Fourier tail {tail:.1e} at the edge of the density sphere): they ring into the solvent and the solvation energy depends on their width; raise the cutoff or widen them",
            model.ion_spread
        ));
    }
    if charge != 0.0 && model.electrolyte.is_none() && model.boundary == Boundary::Periodic {
        warnings.push(format!(
            "a cell of charge {charge} in a dielectric without an electrolyte is neutralised by a uniform background inside the solvent; its energy carries a finite-size error of order (1 - 1/eps) q^2 2.84/(2L) that is not corrected (0.15 Hartree for a monovalent ion in a 9 Bohr cube); the isolated boundary (cubic box) reports the point-countercharge correction"
        ));
    }
    Ok(warnings)
}
