//! The SCCS continuum of the plane-wave engine for a Gaussian-basis
//! molecule: the same density switch, evaluated on the all-electron density
//! sampled on a uniform box, with a free-space generalised Poisson solve, as
//! a Fock contribution for the SCF drivers.
//!
//! # The free energy
//!
//! As in `qemicore_pw::solvation` (Andreussi, Dabo and Marzari 2012),
//!
//! `G_solv[ρ] = E_el[ρ] + γ S[ρ] + β V[ρ]`,
//!
//! with `ε(ρ)` the switch of [`super::dielectric`] on the electron density
//! `ρ`, `E_el` the electrostatic energy of the solute charge
//! `ρ_nuc − ρ` in that dielectric less its vacuum energy, `S` and `V` the
//! quantum surface and volume of the same switch, `γ` the surface tension
//! (`α + γ` of the paper) and `β` the pressure. [`Parameters::water`] is the
//! paper's `fitg03+β` set with `ε₀ = 78.3`, the numbers of
//! `qemicore_pw::solvation::Model::water`: one parameter set, two engines.
//!
//! # What the grid sees, and what it does not
//!
//! Only smooth quantities go on the box. The density and its gradient are
//! evaluated pointwise from the basis (exact at each point); the switch is
//! flat wherever the density exceeds `ρ_max`, so the sharp core density never
//! enters a sum. The vacuum potential `φ₀` and its gradient are needed only
//! where the dielectric varies or density reaches the solvent, and are
//! computed there exactly, nuclei and electrons, from the batched potential
//! integrals of `qemicore_ints::site_potential` — not from a grid Poisson
//! solve of a density with nuclear cusps. The source of the solve is
//!
//! `b = ε′(ρ) ∇ρ·∇φ₀ + 4π(ε − 1) ρ s(ρ)`
//!
//! with the exact gradient of `ε` at each point, and `s` a switch that drops
//! the electron tail below [`TAIL_DENSITY`] smoothly. (The grid gradient of
//! the grid values of `ε` or `√ε` instead is far less accurate: on a Gaussian
//! ion in a spherical density cavity, 9e-2 against 9e-3 relative error at a
//! spacing of 0.4 Bohr with a fourth-order stencil, and nonsense near nuclei
//! with a spectral gradient that rings off the under-resolved layer.)
//!
//! # The Fock contribution
//!
//! `F_μν = ∂G_el/∂P_μν + γ ∂S/∂P_μν + β ∂V/∂P_μν` is the exact derivative of
//! the energy the grid computes. The electrostatic energy is the stationary
//! value of `F(ψ) = (1/8π)[⟨b, φ₀⟩ + 2⟨ψ, b⟩ − ⟨ψ, Aψ⟩]`, so its density
//! derivative is `∂F/∂P` at fixed `ψ` (envelope theorem): through `ρ` and
//! `∇ρ` at each point (a scalar and a vector potential contracted with
//! `χ_μχ_ν` and `∇(χ_μχ_ν)` on the grid), through `√ε` in `A`, and through
//! `φ₀` and `∇φ₀` at each support point — potential integrals at the points
//! and their derivatives with respect to the points, summed with their
//! weights into one matrix (`site_potential::weighted_field_matrix`). The
//! continuum form of that derivative,
//! `−ψ − (1/8π)ε′|∇φ|²` contracted with `χ_μχ_ν`, is not used: on a grid that
//! resolves the switching layer coarsely it is not the derivative of the
//! grid energy (for water in STO-3G at 0.5 Bohr it has the wrong sign along
//! a test direction), and the SCF would then not be stationary. The surface
//! term's divergence is applied to the basis-function products directly,
//! `γ ∫ f (∇ρ/|∇ρ|)·∇(χ_μχ_ν)`. The same matrix serves both spins.
//!
//! # Grids and convergence
//!
//! The switching layer near `ρ_min` is thin (`ε` climbs from about 10 to
//! `ε₀` within half a Bohr), so the grid quadrature of the energy has an
//! egg-box error: water in water (RHF/6-31G*) gives −8.50, −8.19, −8.72,
//! −8.68 and −8.67 kcal/mol at 0.4, 0.35, 0.3, 0.25 and 0.2 Bohr, so the
//! default is 0.25. Two choices keep the SCF converging (12 to 16 DIIS
//! iterations to a residual of 1e-6 at every one of those spacings). The
//! electron tail's source is switched off smoothly ([`TAIL_DENSITY`]): with
//! a hard density cutoff, grid points crossing it made the energy
//! discontinuous and the SCF settled into a two-cycle. And the solve is
//! tight ([`DEFAULT_TOLERANCE`]), because its residual enters the Fock
//! matrix to first order: at 1e-10 Hartree the SCF stalled near a DIIS
//! residual of 3e-6.
//!
//! # Exact limits
//!
//! With `ε₀ = 1` and no surface or volume term the contribution returns zero
//! energy and no Fock matrix, so the SCF reproduces the gas phase to the bit.
//! With `ε₀ = 1` and a surface or volume term only those are evaluated.

use std::sync::{Arc, Mutex};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{JOULES_PER_HARTREE, METRES_PER_BOHR};
use qemicore_common::{QError, Result};
use qemicore_ints::site_potential::{self, Kernel};
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::reduce;
use rayon::prelude::*;

use super::dielectric::Switch;
use super::free_space::{self, Controls, Grid, Medium};
use super::orbitals::{AtPoint, Orbitals};

/// One dyn/cm (mN/m) in Hartree/Bohr².
pub const HARTREE_PER_BOHR2_PER_DYN_CM: f64 =
    1e-3 * METRES_PER_BOHR * METRES_PER_BOHR / JOULES_PER_HARTREE;

/// One GPa in Hartree/Bohr³.
pub const HARTREE_PER_BOHR3_PER_GPA: f64 =
    1e9 * METRES_PER_BOHR * METRES_PER_BOHR * METRES_PER_BOHR / JOULES_PER_HARTREE;

/// Default spacing of the box, in Bohr.
pub const DEFAULT_SPACING: f64 = 0.25;

/// Default margin between the outermost nucleus and the faces of the box,
/// in Bohr: the dielectric must be bulk solvent on the faces.
pub const DEFAULT_MARGIN: f64 = 7.0;

/// Default tolerance of each solve, in Hartree: the solve's residual enters
/// the Fock matrix to first order, and the SCF stalls near a DIIS residual
/// of 3e-6 at 1e-10.
pub const DEFAULT_TOLERANCE: f64 = 1e-13;

/// Default largest number of iterations of each solve.
pub const DEFAULT_MAX_ITERATIONS: u32 = 300;

/// Inside the SCF a warm-started solve also stops once its error estimate
/// has fallen by this factor from its start.
pub const CYCLE_REDUCTION: f64 = 1e-4;

/// The electron tail in the bulk solvent polarises it through the source
/// `4π(ε − 1)ρ` of the solve; that source is multiplied by a switch of the
/// density from one at `TAIL_DENSITY` down to zero at a tenth of it (the
/// SCCS switch's shape), so the far tail, whose potential the solve would
/// otherwise need at every grid point, is treated as inside the cavity
/// without a discontinuity the SCF could see. The charge so dropped is of
/// order 1e-4 electrons for water.
pub const TAIL_DENSITY: f64 = 1e-7;

/// Finite-difference width `Δ` of the quantum surface, electrons/Bohr³.
pub const DEFAULT_SURFACE_DELTA: f64 = 1e-4;

/// The parameters both engines share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameters {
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
}

impl Parameters {
    /// The `fitg03+β` water set of Andreussi, Dabo and Marzari (2012),
    /// Table 1, with `ε₀ = 78.3`: the plane-wave engine's `Model::water`.
    #[must_use]
    pub fn water() -> Self {
        Self {
            permittivity: 78.3,
            rho_min: 1e-4,
            rho_max: 5e-3,
            surface_tension: 50.0 * HARTREE_PER_BOHR2_PER_DYN_CM,
            pressure: -0.35 * HARTREE_PER_BOHR3_PER_GPA,
            surface_delta: DEFAULT_SURFACE_DELTA,
        }
    }

    /// The water dielectric with the non-electrostatic terms off.
    #[must_use]
    pub fn electrostatic(permittivity: f64) -> Self {
        Self {
            permittivity,
            surface_tension: 0.0,
            pressure: 0.0,
            ..Self::water()
        }
    }

    /// The dielectric switch.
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
        if !self.switch().is_valid() {
            return Err(invalid(
                "solvation.dielectric",
                "need 0 < rho_min < rho_max, both finite, and a finite permittivity of at least one",
            ));
        }
        if !(self.surface_tension.is_finite() && self.pressure.is_finite()) {
            return Err(invalid(
                "solvation.cavity",
                "the surface tension and pressure must be finite",
            ));
        }
        if !(self.surface_delta > 0.0 && self.surface_delta < 10.0 * self.rho_min) {
            return Err(invalid(
                "solvation.surface_delta",
                "the quantum-surface width must be positive and of the order of rho_min or smaller",
            ));
        }
        Ok(())
    }

    #[allow(
        clippy::float_cmp,
        reason = "exactly one is the vacuum identity, not a value near it"
    )]
    fn vacuum(&self) -> bool {
        self.permittivity == 1.0
    }

    fn inert(&self) -> bool {
        self.vacuum() && self.surface_tension == 0.0 && self.pressure == 0.0
    }
}

/// Everything that is not a model parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The continuum.
    pub parameters: Parameters,
    /// Grid spacing in Bohr.
    pub spacing: f64,
    /// Margin between the outermost nucleus and the faces, in Bohr.
    pub margin: f64,
    /// Tolerance of each solve, in Hartree.
    pub tolerance: f64,
    /// Largest number of iterations of each solve.
    pub max_iterations: u32,
    /// Inside the SCF a warm-started solve also stops once its error
    /// estimate has fallen by this factor from its start (zero to always
    /// solve to `tolerance`).
    pub cycle_reduction: f64,
}

impl Settings {
    /// The water model on the default grid.
    #[must_use]
    pub fn water() -> Self {
        Self::new(Parameters::water())
    }

    /// `parameters` on the default grid.
    #[must_use]
    pub fn new(parameters: Parameters) -> Self {
        Self {
            parameters,
            spacing: DEFAULT_SPACING,
            margin: DEFAULT_MARGIN,
            tolerance: DEFAULT_TOLERANCE,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            cycle_reduction: CYCLE_REDUCTION,
        }
    }
}

/// The decomposition of the continuum term for one density.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// `E_el`, Hartree.
    pub electrostatic: f64,
    /// `γ S`, Hartree.
    pub cavitation: f64,
    /// `β V`, Hartree.
    pub pressure_volume: f64,
    /// The sum, the term the SCF energy contains.
    pub total: f64,
    /// Quantum surface `S`, Bohr².
    pub surface: f64,
    /// Quantum volume `V`, Bohr³.
    pub volume: f64,
    /// Estimate of what `electrostatic` misses of the converged solve.
    pub poisson_error: f64,
    /// Iterations of the solve.
    pub iterations: u32,
    /// Whether the solve reached its tolerance.
    pub converged: bool,
    /// The polarisation charge the reaction potential decays as.
    pub polarisation_charge: f64,
    /// The solute's net charge.
    pub solute_charge: f64,
    /// Electrons on the grid where the medium is solvent, `∫(1 − 1/ε... )`:
    /// precisely `∫ρ (1 − ϑ)`, the electron count outside the cavity.
    pub outlying_electrons: f64,
    /// Largest electron density on the faces of the box: the margin is
    /// adequate while this is well below `ρ_min`.
    pub face_density: f64,
    /// Points where the vacuum potential was evaluated.
    pub sites: usize,
    /// Grid points.
    pub points: usize,
}

/// The density continuum of one molecule in one basis, ready to be handed
/// to the SCF drivers.
#[derive(Debug)]
pub struct Continuum {
    mol: Molecule,
    basis: BasisSet,
    grid: Arc<Grid>,
    orbitals: Arc<Orbitals>,
    settings: Settings,
    warm: Mutex<Option<Vec<f64>>>,
}

/// `d²h/dρ²` of the switch, zero outside its window: the energy's density
/// derivative needs it because `b` holds `dε/dρ`.
fn switch_curvature(switch: &Switch, rho: f64) -> f64 {
    if rho >= switch.rho_max || rho <= switch.rho_min {
        return 0.0;
    }
    let width = switch.rho_max.ln() - switch.rho_min.ln();
    let theta = std::f64::consts::TAU * (switch.rho_max.ln() - rho.ln()) / width;
    (std::f64::consts::TAU * theta.sin() / width + (1.0 - theta.cos())) / (width * rho * rho)
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// Prepare the continuum of `mol` in `basis`: build the box around the
/// nuclei and its free-space Coulomb kernel. Nothing here depends on the
/// density.
///
/// # Errors
/// `INVALID_INPUT` for parameters or grid settings outside their domain;
/// memory and cancellation errors of the kernel transforms.
pub fn run(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, settings: Settings) -> Result<Continuum> {
    let ctx = ctx.child("sccs");
    settings.parameters.check()?;
    if !(settings.tolerance > 0.0 && settings.tolerance.is_finite()) || settings.max_iterations == 0
    {
        return Err(invalid(
            "solvation.tolerance",
            "the Poisson tolerance must be positive and at least one iteration allowed",
        ));
    }
    let nuclei: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    let grid = Grid::around(&ctx, &nuclei, settings.margin, settings.spacing)?;
    Ok(Continuum {
        mol: mol.clone(),
        basis: basis.clone(),
        grid: Arc::new(grid),
        orbitals: Arc::new(Orbitals::new(basis)),
        settings,
        warm: Mutex::new(None),
    })
}

/// The density and its gradient on the box.
struct Sampled {
    rho: Vec<f64>,
    gradient: Vec<[f64; 3]>,
}

/// Pointwise functions of the switch on the box.
struct Pointwise {
    eps: Vec<f64>,
    eps_slope: Vec<f64>,
    eps_second: Vec<f64>,
    tail: Vec<f64>,
    tail_slope: Vec<f64>,
    w: Vec<f64>,
    solute: Vec<f64>,
    solute_slope: Vec<f64>,
    surface: Vec<f64>,
    surface_slope: Vec<f64>,
}

/// Points processed per parallel task of the grid sweeps. A performance
/// constant: every per-point result is independent of it, and the Fock
/// matrix's partial sums are folded in chunk order.
const CHUNK: usize = 2048;

/// Chunks of grid points whose partial Fock matrices are alive at once in
/// [`Continuum::grid_matrix`]. A memory constant: the partials are folded in
/// chunk order whatever their grouping.
pub const GRID_WAVE: usize = 32;

impl Continuum {
    /// The same molecule, basis and box with other parameters.
    #[must_use]
    pub fn with_parameters(&self, parameters: Parameters) -> Self {
        Self {
            mol: self.mol.clone(),
            basis: self.basis.clone(),
            grid: Arc::clone(&self.grid),
            orbitals: Arc::clone(&self.orbitals),
            settings: Settings {
                parameters,
                ..self.settings
            },
            warm: Mutex::new(None),
        }
    }

    /// The settings.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The box.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// The decomposition for the spin-summed density `density`, from a cold
    /// solve to the full tolerance.
    ///
    /// # Errors
    /// As [`FockContribution::evaluate`].
    pub fn report(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Report> {
        Ok(self.assemble(ctx, density, None, false)?.0)
    }

    #[allow(
        clippy::needless_range_loop,
        reason = "parallel index sets over the nonzero functions of a point"
    )]
    fn sample(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Sampled> {
        let n = self.grid.len();
        let nbf = self.orbitals.functions();
        if density.rows() != nbf || density.cols() != nbf {
            return Err(QError::Numeric {
                operation: "sccs".into(),
                message: format!(
                    "the density is {}x{}, not {nbf}x{nbf}",
                    density.rows(),
                    density.cols()
                ),
            });
        }
        let starts: Vec<usize> = (0..n).step_by(CHUNK).collect();
        let parts: Vec<(Vec<f64>, Vec<[f64; 3]>)> = starts
            .par_iter()
            .map(|&start| -> Result<_> {
                ctx.check_cancelled()?;
                let end = (start + CHUNK).min(n);
                let mut at = AtPoint::default();
                let mut rho = Vec::with_capacity(end - start);
                let mut gradient = Vec::with_capacity(end - start);
                let mut pv = Vec::new();
                for j in start..end {
                    self.orbitals.at(self.grid.point(j), &mut at);
                    let m = at.index.len();
                    // (Pχ)_q over the nonzero functions.
                    pv.clear();
                    pv.resize(m, 0.0);
                    for (a, &mu) in at.index.iter().enumerate() {
                        let mut acc = 0.0;
                        for (b, &nu) in at.index.iter().enumerate() {
                            acc += density.get(mu, nu) * at.value[b];
                        }
                        pv[a] = acc;
                    }
                    let mut r = 0.0;
                    let mut g = [0.0; 3];
                    for a in 0..m {
                        r += pv[a] * at.value[a];
                        for x in 0..3 {
                            g[x] += 2.0 * pv[a] * at.gradient[a][x];
                        }
                    }
                    rho.push(r);
                    gradient.push(g);
                }
                Ok((rho, gradient))
            })
            .collect::<Result<_>>()?;
        let mut out = Sampled {
            rho: Vec::with_capacity(n),
            gradient: Vec::with_capacity(n),
        };
        for (r, g) in parts {
            out.rho.extend(r);
            out.gradient.extend(g);
        }
        Ok(out)
    }

    fn pointwise(&self, sampled: &Sampled) -> Pointwise {
        let p = &self.settings.parameters;
        let switch = p.switch();
        let tail = Switch {
            rho_min: 0.1 * TAIL_DENSITY,
            rho_max: TAIL_DENSITY,
            permittivity: 1.0,
        };
        let log = p.permittivity.ln();
        let n = sampled.rho.len();
        let mut out = Pointwise {
            eps: Vec::with_capacity(n),
            eps_slope: Vec::with_capacity(n),
            eps_second: Vec::with_capacity(n),
            tail: Vec::with_capacity(n),
            tail_slope: Vec::with_capacity(n),
            w: Vec::with_capacity(n),
            solute: Vec::with_capacity(n),
            solute_slope: Vec::with_capacity(n),
            surface: Vec::with_capacity(n),
            surface_slope: Vec::with_capacity(n),
        };
        for j in 0..n {
            let rho = sampled.rho[j];
            let e = switch.permittivity(rho);
            let w = e.value.sqrt();
            let theta = switch.solute(rho);
            let f = switch.surface_weight(rho, p.surface_delta);
            out.eps.push(e.value);
            out.eps_slope.push(e.slope);
            let t = tail.switch(rho);
            out.tail.push(1.0 - t.value);
            out.tail_slope.push(-t.slope);
            // ε = exp(h ln ε₀): ε″ = ln ε₀ ε (h″ + ln ε₀ h′²).
            let h = switch.switch(rho);
            out.eps_second
                .push(log * e.value * (switch_curvature(&switch, rho) + log * h.slope * h.slope));
            out.w.push(w);
            out.solute.push(theta.value);
            out.solute_slope.push(theta.slope);
            out.surface.push(f.value);
            out.surface_slope.push(f.slope);
        }
        out
    }

    fn nuclear_potential(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
        let mut value = 0.0;
        let mut gradient = [0.0; 3];
        for atom in &self.mol.atoms {
            let d = [
                p[0] - atom.position.x,
                p[1] - atom.position.y,
                p[2] - atom.position.z,
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let r = r2.sqrt();
            let z = f64::from(atom.z);
            value += z / r;
            for a in 0..3 {
                gradient[a] -= z * d[a] / (r2 * r);
            }
        }
        (value, gradient)
    }

    /// The full evaluation: energy decomposition, the Fock matrix when asked,
    /// and the converged source.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        reason = "sample, medium, vacuum potential, solve and Fock assembly in sequence, over parallel grid arrays"
    )]
    fn assemble(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        start: Option<&[f64]>,
        want_fock: bool,
    ) -> Result<(Report, Option<Matrix<f64>>, Vec<f64>)> {
        ctx.check_cancelled()?;
        let p = &self.settings.parameters;
        let grid = &*self.grid;
        let n = grid.len();
        let dv = grid.element();
        let sampled = self.sample(ctx, density)?;
        let pw = self.pointwise(&sampled);

        let gnorm: Vec<f64> = sampled
            .gradient
            .iter()
            .map(|g| (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt())
            .collect();
        let surface_terms: Vec<f64> = (0..n).map(|j| pw.surface[j] * gnorm[j]).collect();
        let surface = dv * reduce::sum(&surface_terms);
        let volume = dv * reduce::sum(&pw.solute);
        let outside: Vec<f64> = (0..n)
            .map(|j| sampled.rho[j] * (1.0 - pw.solute[j]))
            .collect();
        let outlying_electrons = dv * reduce::sum(&outside);
        let face_density = (0..n)
            .filter(|&j| grid.on_face(j))
            .map(|j| sampled.rho[j])
            .fold(0.0, f64::max);
        let solute_charge = f64::from(self.mol.charge);

        // Points where b ≠ 0 (the vacuum potential is needed) and, among
        // them, where ε varies (its gradient is needed too).
        let shell: Vec<usize> = (0..n).filter(|&j| pw.eps_slope[j] != 0.0).collect();
        let support: Vec<usize> = (0..n)
            .filter(|&j| pw.eps_slope[j] != 0.0 || (pw.eps[j] > 1.0 && pw.tail[j] > 0.0))
            .collect();

        let mut electrostatic = 0.0;
        let mut poisson_error = 0.0;
        let mut iterations = 0;
        let mut converged = true;
        let mut polarisation_charge = 0.0;
        let mut source = vec![0.0; n];
        let mut solution = None;
        let mut vacuum_gradient: Vec<[f64; 3]> = Vec::new();
        let mut vacuum = Vec::new();
        let mut rhs = Vec::new();
        if !p.vacuum() {
            // The shell's sites want the potential and its gradient, the
            // rest of the support the potential alone: one pass over each,
            // the shell's taking both from the same tables.
            let shell_points: Vec<[f64; 3]> = shell.iter().map(|&j| grid.point(j)).collect();
            let (shell_electrons, electron_field) = site_potential::potentials_and_fields(
                ctx,
                &self.basis,
                density,
                &shell_points,
                Kernel::Point,
            )?;
            let rest: Vec<usize> = support
                .iter()
                .copied()
                .filter(|&j| pw.eps_slope[j] == 0.0)
                .collect();
            let rest_points: Vec<[f64; 3]> = rest.iter().map(|&j| grid.point(j)).collect();
            let rest_electrons =
                site_potential::potentials(ctx, &self.basis, density, &rest_points, Kernel::Point)?;
            vacuum = vec![0.0; n];
            vacuum_gradient = vec![[0.0; 3]; n];
            for (k, &j) in shell.iter().enumerate() {
                let (value, nuclear) = self.nuclear_potential(shell_points[k]);
                vacuum[j] = value - shell_electrons[k];
                for a in 0..3 {
                    vacuum_gradient[j][a] = nuclear[a] - electron_field[k][a];
                }
            }
            for (k, &j) in rest.iter().enumerate() {
                vacuum[j] = self.nuclear_potential(rest_points[k]).0 - rest_electrons[k];
            }
            let four_pi = 4.0 * std::f64::consts::PI;
            rhs = vec![0.0; n];
            for &j in &support {
                let g = sampled.gradient[j];
                let v = vacuum_gradient[j];
                let dot = g[0] * v[0] + g[1] * v[1] + g[2] * v[2];
                // The solute charge here is −ρ: b = ε′∇ρ·∇φ₀ + 4π(ε − 1)ρ.
                rhs[j] = pw.eps_slope[j] * dot
                    + four_pi * (pw.eps[j] - 1.0) * sampled.rho[j] * pw.tail[j];
            }
            let controls = Controls {
                tolerance: self.settings.tolerance,
                relative: if start.is_some() {
                    self.settings.cycle_reduction
                } else {
                    0.0
                },
                max_iterations: self.settings.max_iterations,
            };
            let medium = Medium {
                permittivity: &pw.eps,
            };
            let s = free_space::solve(ctx, grid, &medium, &rhs, &vacuum, &controls, start)?;
            if !s.stopped {
                return Err(QError::Numeric {
                    operation: "sccs".into(),
                    message: format!(
                        "the generalised Poisson solve did not reach its target in {} iterations (estimate {:e} Hartree, tolerance {:e})",
                        s.iterations, s.error, self.settings.tolerance
                    ),
                });
            }
            electrostatic = s.energy;
            poisson_error = s.error;
            iterations = s.iterations;
            converged = s.converged;
            polarisation_charge = s.polarisation;
            source.clone_from(&s.source);
            solution = Some(s);
        }
        let cavitation = p.surface_tension * surface;
        let pressure_volume = p.pressure * volume;
        let report = Report {
            electrostatic,
            cavitation,
            pressure_volume,
            total: electrostatic + cavitation + pressure_volume,
            surface,
            volume,
            poisson_error,
            iterations,
            converged,
            polarisation_charge,
            solute_charge,
            outlying_electrons,
            face_density,
            sites: support.len(),
            points: n,
        };
        if !want_fock {
            return Ok((report, None, source));
        }

        // The Fock matrix is the exact derivative of the grid energy. The
        // electrostatic energy is the stationary value of
        // F(ψ) = (1/8π)[⟨b, φ₀⟩ + 2⟨ψ, b⟩ − ⟨ψ, A ψ⟩], so at the solution
        // its density derivative is ∂F/∂P at fixed ψ, through b and φ₀ at
        // every support point and through √ε in A. The continuum form of
        // that derivative, −ψ − (1/8π)ε′|∇φ|², is not used: on a grid that
        // resolves the switching layer only coarsely it differs from the
        // derivative of the energy the grid computes (by a factor of eight
        // for water at 0.5 Bohr), and the SCF would then not be stationary.
        let mut scalar = vec![0.0; n];
        let mut vector = vec![[0.0; 3]; n];
        // The sites whose potential integrals the Fock matrix sums, apart
        // from those that also carry a field vector: the second kind builds
        // its Hermite tables one order taller.
        let mut point_sites: Vec<[f64; 3]> = Vec::new();
        let mut point_weights: Vec<f64> = Vec::new();
        let mut field_sites: Vec<[f64; 3]> = Vec::new();
        let mut field_weights: Vec<f64> = Vec::new();
        let mut field_vectors: Vec<[f64; 3]> = Vec::new();
        if let Some(s) = &solution {
            let eighth = 1.0 / (8.0 * std::f64::consts::PI);
            let four_pi = 4.0 * std::f64::consts::PI;
            let q = grid.periodic_laplacian(ctx, &pw.w)?;
            let u_psi: Vec<f64> = (0..n).map(|j| s.potential[j] * s.reaction[j]).collect();
            let lap_u_psi = grid.periodic_laplacian(ctx, &u_psi)?;
            // Through √ε in A: ∂⟨ψ, Aψ⟩/∂w_j = 8πψ_j t_j + ψ_j² q_j + (∇²(uψ))_j
            // per unit volume, times w′ = ε′/2w.
            for &j in &shell {
                let psi = s.reaction[j];
                let d_w = 2.0 * four_pi * psi * s.source[j] + psi * psi * q[j] + lap_u_psi[j];
                scalar[j] -= eighth * d_w * pw.eps_slope[j] / (2.0 * pw.w[j]);
            }
            // Through b_j = ε′(∇ρ·∇φ₀) + 4π(ε − 1)ρ, weighted by (φ₀ + 2ψ)/8π.
            for &j in &support {
                let c = eighth * (vacuum[j] + 2.0 * s.reaction[j]);
                let g = sampled.gradient[j];
                let v = vacuum_gradient[j];
                let dot = g[0] * v[0] + g[1] * v[1] + g[2] * v[2];
                let rho = sampled.rho[j];
                scalar[j] += c
                    * (pw.eps_second[j] * dot
                        + four_pi
                            * ((pw.eps_slope[j] * rho + pw.eps[j] - 1.0) * pw.tail[j]
                                + (pw.eps[j] - 1.0) * rho * pw.tail_slope[j]));
                // Through ∇φ₀_j = ∇φ_nuc − ∇_C Tr(P A_j): the derivative of
                // the site integrals along the weight vector.
                let mut along = [0.0; 3];
                if pw.eps_slope[j] != 0.0 {
                    for a in 0..3 {
                        vector[j][a] += c * pw.eps_slope[j] * v[a];
                    }
                    along = g.map(|x| -(c * pw.eps_slope[j] * x * dv));
                }
                // Through φ₀_j = φ_nuc − Tr(P A_j) in ⟨b, φ₀⟩.
                let through_potential = -eighth * rhs[j] * dv;
                if along.iter().any(|x| *x != 0.0) {
                    field_sites.push(grid.point(j));
                    field_weights.push(through_potential);
                    field_vectors.push(along);
                } else if through_potential != 0.0 {
                    point_sites.push(grid.point(j));
                    point_weights.push(through_potential);
                }
            }
        }
        if p.surface_tension != 0.0 || p.pressure != 0.0 {
            for j in 0..n {
                scalar[j] += p.surface_tension * pw.surface_slope[j] * gnorm[j]
                    + p.pressure * pw.solute_slope[j];
                if pw.surface[j] != 0.0 && gnorm[j] > 0.0 {
                    let scale = p.surface_tension * pw.surface[j] / gnorm[j];
                    for a in 0..3 {
                        vector[j][a] += scale * sampled.gradient[j][a];
                    }
                }
            }
        }
        let mut fock = self.grid_matrix(ctx, &scalar, &vector)?;
        if !point_sites.is_empty() {
            let sites = site_potential::weighted_matrix(
                ctx,
                &self.basis,
                &point_sites,
                Kernel::Point,
                &point_weights,
            )?;
            fock = fock.axpy(1.0, &sites)?;
        }
        if !field_sites.is_empty() {
            let sites = site_potential::weighted_field_matrix(
                ctx,
                &self.basis,
                &field_sites,
                Kernel::Point,
                &field_weights,
                &field_vectors,
            )?;
            fock = fock.axpy(1.0, &sites)?;
        }
        Ok((report, Some(fock), source))
    }

    /// `Σ_j dV [v_j χ_μχ_ν + g_j·∇(χ_μχ_ν)]` over the grid.
    fn grid_matrix(&self, ctx: &Ctx, scalar: &[f64], vector: &[[f64; 3]]) -> Result<Matrix<f64>> {
        let grid = &*self.grid;
        let n = grid.len();
        let nbf = self.orbitals.functions();
        let dv = grid.element();
        let active: Vec<usize> = (0..n)
            .filter(|&j| scalar[j] != 0.0 || vector[j].iter().any(|x| *x != 0.0))
            .collect();
        // A wave of chunks at a time, each chunk's partial matrix folded in
        // chunk order: the sum is the one a single fold over every chunk
        // gives, and a wave's partials are all that is alive. (Every chunk's
        // partial was held to the end: 513 matrices for caffeine's box, a
        // quarter of a gigabyte in def2-SVP and sixteen times that in a
        // basis four times the size.)
        let mut sum = vec![0.0; nbf * nbf];
        for wave in active.chunks(CHUNK * GRID_WAVE) {
            let parts: Vec<Vec<f64>> = wave
                .par_chunks(CHUNK)
                .map(|chunk| -> Result<Vec<f64>> {
                    ctx.check_cancelled()?;
                    let mut acc = vec![0.0; nbf * nbf];
                    let mut at = AtPoint::default();
                    for &j in chunk {
                        self.orbitals.at(grid.point(j), &mut at);
                        let v = scalar[j] * dv;
                        let g = vector[j].map(|x| x * dv);
                        let m = at.index.len();
                        for a in 0..m {
                            let mu = at.index[a];
                            let va = at.value[a];
                            let ga = at.gradient[a];
                            for b in 0..=a {
                                let nu = at.index[b];
                                let vb = at.value[b];
                                let gb = at.gradient[b];
                                let mut x = v * va * vb;
                                for c in 0..3 {
                                    x += g[c] * (va * gb[c] + vb * ga[c]);
                                }
                                acc[mu * nbf + nu] += x;
                            }
                        }
                    }
                    Ok(acc)
                })
                .collect::<Result<_>>()?;
            for part in parts {
                for (s, x) in sum.iter_mut().zip(part) {
                    *s += x;
                }
            }
        }
        let mut out = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..=mu {
                // The lower triangle in AO order: a ≥ b within a point's list
                // means μ ≥ ν, since the list is in AO order.
                let x = sum[mu * nbf + nu];
                out.set(mu, nu, x);
                out.set(nu, mu, x);
            }
        }
        Ok(out)
    }
}

impl FockContribution for Continuum {
    fn name(&self) -> &'static str {
        "sccs"
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        ctx.check_cancelled()?;
        if self.settings.parameters.inert() {
            return Ok(Evaluated {
                energy: 0.0,
                fock: None,
            });
        }
        let total = density.total()?;
        let start = self
            .warm
            .lock()
            .map_err(|_| QError::Numeric {
                operation: "sccs".into(),
                message: "the warm-start lock is poisoned".into(),
            })?
            .clone();
        let (report, fock, source) = self.assemble(ctx, &total, start.as_deref(), true)?;
        if let Ok(mut warm) = self.warm.lock() {
            *warm = Some(source);
        }
        Ok(Evaluated {
            energy: report.total,
            fock: fock.map(Contribution::Restricted),
        })
    }
}
