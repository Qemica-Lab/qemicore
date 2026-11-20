//! Multiconfiguration pair-density functional theory: the energy of a
//! multiconfigurational wavefunction with its exchange and correlation taken
//! from a functional of the density and the on-top pair density.
//!
//! ```text
//! E_PDFT = V_nn + Σ h_μν D_μν + ½ Σ D_μν J_μν[D] + E_ot[ρ, Π]
//! ρ(r)   = Σ_pq D_pq φ_p(r) φ_q(r)
//! Π(r)   = ½ Σ_pqrs Γ_pqrs φ_p(r) φ_q(r) φ_r(r) φ_s(r)
//! ```
//!
//! `D` and `Γ` are the spin-summed one- and two-particle densities of the
//! wavefunction — a closed core times an active state — and nothing else of
//! it is read: no orbital energies, no CI vector, no spin densities. The
//! kinetic, nuclear-attraction and classical Coulomb energies are the
//! wavefunction's own; everything else of the two-electron energy is replaced
//! by the on-top functional, which is why no correlation is counted twice.
//!
//! # Where this lives
//!
//! Here, below the correlation layer, and deliberately so: the module takes
//! the two densities as plain arrays in the convention
//! `qemicore_corr::casscf::two_particle_density` documents, so it names no
//! wavefunction type and the correlation crate needs no new edge to reach
//! it. Whoever holds a CASCI or CASSCF result hands over its orbitals, its
//! partition and the two arrays.
//!
//! # The on-top functional
//!
//! A *translated* functional (Li Manni et al. 2014) is an ordinary
//! spin-polarised Kohn–Sham functional evaluated at effective spin densities
//! made from `ρ` and `Π`. For one Slater determinant `Π = ρ_α ρ_β`, so the
//! spin polarisation is `ζ = √(1 − R)` with `R = 4Π/ρ²`; the translation
//! takes that relation as the definition of `ζ` for any wavefunction:
//!
//! ```text
//! ζ_t = √(1 − R)  for R ≤ 1,   0  for R > 1
//! ρ̃_α = ½ρ(1 + ζ_t),  ρ̃_β = ½ρ(1 − ζ_t),  ∇ρ̃_σ = ½∇ρ(1 ± ζ_t)
//! ```
//!
//! `R > 1` — more on-top pair density than an unpolarised determinant of the
//! same density has — does occur for correlated wavefunctions, and the
//! published scheme treats such a point as unpolarised. The *fully
//! translated* variant (Carlson, Truhlar, Gagliardi 2015) also carries `∇Π`
//! into the effective gradients, `∇ρ̃_σ = ½∇ρ(1 ± ζ) ± ½ρ∇ζ`, and replaces
//! the square root on `R0 ≤ R ≤ R1` by a quintic that reaches zero at `R1`
//! with two continuous derivatives ([`FT_R0`], [`FT_R1`], [`FT_A`], [`FT_B`],
//! [`FT_C`]), so that `∇ζ` stays finite where the square root's slope
//! diverges.
//!
//! One guard is this module's own. `Π ≥ 0` for every wavefunction, but a
//! quadrature of four basis-function values can return `−1e-20`, and then
//! `ζ > 1` and a spin density is negative. `R` is clamped at zero.
//!
//! A translated functional of a closed-shell determinant is its parent
//! exactly (`R = 1` everywhere, to rounding); a fully translated one is not
//! (`ζ_ft(1) ≈ 0.132`), which is a property of the published definition.
//!
//! # Hybrid
//!
//! [`hybrid`] is `λ E_MC + (1 − λ) E_PDFT` (Pandharkar et al. 2020), with
//! `λ = ¼` under the name tPBE0 ([`TPBE0_LAMBDA`]). It is arithmetic on two
//! energies and is exact at both ends: `λ = 1` returns the wavefunction
//! energy's bits and `λ = 0` the pair-density energy's.
//!
//! # The quadrature
//!
//! The active part of `Π` is a quartic form in the active orbital values. It
//! is folded once into a symmetric matrix over orbital pairs `t ≤ u`,
//! `G_{tu,vw}`, so that at a point `Π_a = ½ pᵀ G p` and `∇Π_a = (∇p)ᵀ G p`
//! with `p_{tu} = φ_t φ_u`: `[m(m+1)/2]²` multiply-adds per point, a quarter
//! of the unfolded `m⁴`, after `n_bf (c + m)` for the orbital values. The
//! core enters in closed form,
//!
//! ```text
//! ρ = ρ_c + ρ_a,    Π = ¼ρ_c² + ½ρ_c ρ_a + Π_a
//! ```
//!
//! so the cost does not grow with a power of the core.
//!
//! Points are taken in slabs of [`SLAB`]: the basis is sampled on one slab,
//! the slab's points are evaluated by parallel tasks that each write their
//! own slots, and the three integrals are folded serially in point order
//! when every slab is done. No sum is formed across tasks, so the result
//! does not depend on the thread count. The basis table of one slab is what
//! is alive at a time, not the table of the grid.
//!
//! # What the grid has to resolve
//!
//! A translated integrand is less smooth than its parent's. `ζ_t` has a
//! square-root edge at `R = 1`, so the energy density has a kink on the
//! surfaces where the on-top ratio crosses one; the quadrature still
//! converges, at a few microhartree on the default grid for the small
//! molecules of the tests. A fully translated gradient functional is harder:
//! the `½ρ∇ζ` term is of the size of `∇ρ` itself just below `R1` and is gone
//! above it, and where `R` changes quickly — a stretched bond, an open-shell
//! singlet — that window is a shell hundredths of a Bohr thick. Measured
//! scatter between grids there is 1e-5 to 1e-4 Eh, in this code and in the
//! reference implementation alike; ground states near equilibrium are not
//! affected. The angular rule is a product rule about z, so a linear
//! molecule lying on z, whose surfaces of constant `R` are cones about the
//! same axis, is the worst case for both effects.
//!
//! # What is not here
//!
//! Energies only: no on-top potential, hence no orbital optimisation of the
//! pair-density energy, no nuclear gradient and no response. No
//! multi-state treatment: a state-averaged reference is handled one state at
//! a time, each with its own densities in the shared orbitals, and the
//! states are not allowed to interact through the functional (no CMS-PDFT,
//! XMS-PDFT or L-PDFT). No meta-GGA, hybrid, range-separated or nonlocal
//! parent functional.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::basis_eval::{self, BasisValues};
use crate::functional::lda::Svwn;
use crate::functional::mixture::Mixture;
use crate::functional::pbe::Pbe;
use crate::functional::{DENSITY_CUTOFF, Density, Functional};
use crate::grid::MolecularGrid;

/// The wavefunction fraction of tPBE0 (Pandharkar et al. 2020).
pub const TPBE0_LAMBDA: f64 = 0.25;

/// Below this on-top ratio a fully translated functional uses `√(1 − R)`.
pub const FT_R0: f64 = 0.9;

/// Above this on-top ratio a fully translated functional is unpolarised.
pub const FT_R1: f64 = 1.15;

/// Quintic coefficient of the fully translated `ζ` on `[R0, R1]`.
///
/// With [`FT_B`] and [`FT_C`], the unique `A x⁵ + B x⁴ + C x³`, `x = R − R1`,
/// that meets `√(1 − R)` at `R0` in value, slope and curvature; the tests
/// solve those three conditions and recover the printed digits.
pub const FT_A: f64 = -475.606_560_09;

/// Quartic coefficient of the fully translated `ζ` on `[R0, R1]`.
pub const FT_B: f64 = -379.473_319_22;

/// Cubic coefficient of the fully translated `ζ` on `[R0, R1]`.
pub const FT_C: f64 = -85.381_496_82;

/// Grid points sampled and evaluated together.
///
/// The basis table of one slab is the largest thing alive during the
/// quadrature: `32 n_bf` bytes per point with gradients, 13 MB at a hundred
/// functions. The slab size is not observable in the result — every point's
/// arithmetic is its own.
pub const SLAB: usize = 4096;

/// Points per parallel task within a slab.
const POINT_CHUNK: usize = 256;

/// Largest asymmetry of the active one-particle density that is taken as
/// rounding, relative to its largest element.
pub const DENSITY_SYMMETRY_TOLERANCE: f64 = 1e-8;

/// Largest defect of the partial trace `Σ_v Γ_tuvv = (N − 1) D_tu` that is
/// accepted, relative to the largest element of `D`.
///
/// The trace ties the two arrays to each other and to this module's index
/// convention: a two-particle density in another ordering, or one of another
/// state than the one-particle density, fails it by order one.
pub const TRACE_TOLERANCE: f64 = 1e-6;

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "mcpdft".into(),
        message: message.into(),
    }
}

fn numeric(message: impl Into<String>) -> QError {
    QError::Numeric {
        operation: "mcpdft".into(),
        message: message.into(),
    }
}

/// How `ρ` and `Π` become effective spin densities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Translation {
    /// Li Manni et al. 2014: no dependence on `∇Π`.
    Translated,
    /// Carlson, Truhlar, Gagliardi 2015: `∇Π` enters the effective gradients
    /// and `ζ` is smoothed to zero on `[R0, R1]`.
    FullyTranslated,
}

/// Density, on-top pair density and their gradients at one point.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OnTopPoint {
    /// Total density `ρ`.
    pub rho: f64,
    /// `∇ρ`.
    pub grad_rho: [f64; 3],
    /// On-top pair density `Π`.
    pub pi: f64,
    /// `∇Π`. Read by a fully translated functional only.
    pub grad_pi: [f64; 3],
}

/// A Kohn–Sham functional of the density, translated into a functional of
/// the density and the on-top pair density.
pub struct OnTopFunctional {
    parent: Box<dyn Functional>,
    parent_name: &'static str,
    translation: Translation,
    name: String,
}

impl std::fmt::Debug for OnTopFunctional {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnTopFunctional")
            .field("name", &self.name)
            .field("parent", &self.parent_name)
            .field("translation", &self.translation)
            .finish()
    }
}

/// The parent functionals [`OnTopFunctional::named`] knows, by lower-case
/// name without the translation prefix, each with the name it is recorded
/// under.
fn parent(name: &str) -> Result<Option<(Box<dyn Functional>, &'static str)>> {
    Ok(Some(match name {
        "svwn" => (Box::new(Svwn), "SVWN"),
        "pbe" => (Box::new(Pbe), "PBE"),
        // B88 exchange with LYP correlation, each at full weight.
        "blyp" => (
            Box::new(Mixture::new("BLYP", 0.0, &[(1.0, "b88"), (1.0, "lyp")])?),
            "BLYP",
        ),
        _ => return Ok(None),
    }))
}

/// The names [`OnTopFunctional::named`] accepts, for its refusal message.
pub const FUNCTIONALS: &[&str] = &["tSVWN", "tPBE", "tBLYP", "ftSVWN", "ftPBE", "ftBLYP"];

impl OnTopFunctional {
    /// Translate `parent`.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for a parent with exact exchange, a
    /// range-separated or nonlocal part, or a dependence on the
    /// kinetic-energy density: the translation is defined for a functional of
    /// the spin densities and their gradients alone, and a fraction of the
    /// wavefunction's own energy is [`hybrid`], not a hybrid parent.
    pub fn new(parent: Box<dyn Functional>, translation: Translation) -> Result<Self> {
        let label = parent.name();
        Self::labelled(parent, label, translation)
    }

    fn labelled(
        parent: Box<dyn Functional>,
        label: &'static str,
        translation: Translation,
    ) -> Result<Self> {
        let consumer = "the on-top translation";
        crate::functional::composite::refuse(parent.as_ref(), consumer)?;
        crate::functional::kinetic::refuse(parent.as_ref(), consumer)?;
        if parent.exact_exchange() != 0.0 {
            return Err(QError::Unsupported {
                what: format!(
                    "{consumer} of the hybrid functional {label} ({} exact exchange)",
                    parent.exact_exchange()
                ),
                hint: Some(
                    "translate the pure functional and mix in the wavefunction energy with \
                     qemicore_dft::mcpdft::hybrid (tPBE0 is tPBE with lambda 0.25)"
                        .into(),
                ),
            });
        }
        let prefix = match translation {
            Translation::Translated => "t",
            Translation::FullyTranslated => "ft",
        };
        Ok(Self {
            parent,
            parent_name: label,
            translation,
            name: format!("{prefix}{label}"),
        })
    }

    /// The functional of a published name: `tPBE`, `tBLYP`, `tSVWN` (Slater
    /// exchange with VWN5 correlation) and their fully translated `ft`
    /// counterparts, in any letter case.
    ///
    /// `tLDA` is not a name here. Programs disagree on the local functional
    /// under it — Slater exchange alone, or with one of several VWN
    /// correlation fits — and the differences are tens of millihartree, so
    /// the name is refused and the hint says what this crate has.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for any other name, the hybrid names
    /// included — [`Method::named`] takes those.
    pub fn named(name: &str) -> Result<Self> {
        let lower = name.trim().to_ascii_lowercase();
        let (translation, rest) = if let Some(rest) = lower.strip_prefix("ft") {
            (Translation::FullyTranslated, rest)
        } else if let Some(rest) = lower.strip_prefix('t') {
            (Translation::Translated, rest)
        } else {
            (Translation::Translated, "")
        };
        if rest == "lda" {
            return Err(QError::Unsupported {
                what: format!("the on-top functional {name:?}"),
                hint: Some(
                    "the local functional under tLDA differs between programs; this crate's is                      tSVWN (ftSVWN): Slater exchange with VWN5 correlation"
                        .into(),
                ),
            });
        }
        let Some((parent, label)) = parent(rest)? else {
            return Err(QError::Unsupported {
                what: format!("the on-top functional {name:?}"),
                hint: Some(format!(
                    "available on-top functionals are {}; any other pure LDA or GGA can be \
                     translated with OnTopFunctional::new",
                    FUNCTIONALS.join(", ")
                )),
            });
        };
        Self::labelled(parent, label, translation)
    }

    /// Name for provenance: the parent's with `t` or `ft` in front.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The parent functional's name.
    #[must_use]
    pub fn parent_name(&self) -> &'static str {
        self.parent_name
    }

    /// Which translation this is.
    #[must_use]
    pub fn translation(&self) -> Translation {
        self.translation
    }

    /// Whether `∇ρ` (and, fully translated, `∇Π`) is read.
    #[must_use]
    pub fn needs_gradient(&self) -> bool {
        self.parent.needs_gradient()
    }

    /// The effective spin densities and gradient invariants at one point.
    ///
    /// `ρ` must be positive; the quadrature does not call this below
    /// [`DENSITY_CUTOFF`].
    #[must_use]
    pub fn translate(&self, point: &OnTopPoint) -> Density {
        let rho = point.rho;
        // Π ≥ 0 for every wavefunction; a negative value is quadrature
        // rounding and would make ζ exceed one.
        let ratio = (4.0 * point.pi / (rho * rho)).max(0.0);
        let dot = |a: [f64; 3], b: [f64; 3]| a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]));
        match self.translation {
            Translation::Translated => {
                let zeta = if ratio < 1.0 {
                    (1.0 - ratio).sqrt()
                } else {
                    0.0
                };
                let (up, down) = (0.5 * (1.0 + zeta), 0.5 * (1.0 - zeta));
                let sigma = dot(point.grad_rho, point.grad_rho);
                Density {
                    rho_alpha: up * rho,
                    rho_beta: down * rho,
                    sigma_aa: up * up * sigma,
                    sigma_ab: up * down * sigma,
                    sigma_bb: down * down * sigma,
                }
            }
            Translation::FullyTranslated => {
                let (zeta, slope) = fully_translated_zeta(ratio);
                let (up, down) = (0.5 * (1.0 + zeta), 0.5 * (1.0 - zeta));
                // ∇R = 4∇Π/ρ² − 8Π∇ρ/ρ³, and ½ρ∇ζ = ½ρ ζ'(R) ∇R.
                let inverse = 1.0 / (rho * rho);
                let scale = 0.5 * rho * slope;
                let mut alpha = [0.0; 3];
                let mut beta = [0.0; 3];
                for axis in 0..3 {
                    let grad_ratio = 4.0 * inverse * point.grad_pi[axis]
                        - 8.0 * point.pi * inverse / rho * point.grad_rho[axis];
                    let shift = scale * grad_ratio;
                    alpha[axis] = up.mul_add(point.grad_rho[axis], shift);
                    beta[axis] = down.mul_add(point.grad_rho[axis], -shift);
                }
                Density {
                    rho_alpha: up * rho,
                    rho_beta: down * rho,
                    sigma_aa: dot(alpha, alpha),
                    sigma_ab: dot(alpha, beta),
                    sigma_bb: dot(beta, beta),
                }
            }
        }
    }

    /// The on-top energy density at one point, energy per unit volume.
    #[must_use]
    pub fn energy_density(&self, point: &OnTopPoint) -> f64 {
        self.parent.evaluate(&self.translate(point)).e
    }
}

/// The fully translated `ζ(R)` and its derivative `dζ/dR`, for `R ≥ 0`.
#[must_use]
pub fn fully_translated_zeta(ratio: f64) -> (f64, f64) {
    if ratio < FT_R0 {
        let zeta = (1.0 - ratio).sqrt();
        (zeta, -0.5 / zeta)
    } else if ratio <= FT_R1 {
        let x = ratio - FT_R1;
        let zeta = x * x * x * FT_A.mul_add(x, FT_B).mul_add(x, FT_C);
        let slope = x * x * (5.0 * FT_A).mul_add(x, 4.0 * FT_B).mul_add(x, 3.0 * FT_C);
        (zeta, slope)
    } else {
        (0.0, 0.0)
    }
}

/// An on-top functional and the fraction of the wavefunction's own energy
/// mixed with it: what a name such as `tPBE0` denotes.
#[derive(Debug)]
pub struct Method {
    /// The on-top functional.
    pub functional: OnTopFunctional,
    /// `λ` of [`hybrid`]: zero for plain MC-PDFT.
    pub lambda: f64,
}

impl Method {
    /// The method of a published name: an on-top functional name
    /// ([`OnTopFunctional::named`]) with `λ = 0`, or the same name with a
    /// trailing `0` for `λ = ¼` (`tPBE0`, and by the same rule `tBLYP0`,
    /// `ftPBE0`, …; only tPBE0 is a published definition).
    ///
    /// # Errors
    /// As [`OnTopFunctional::named`].
    pub fn named(name: &str) -> Result<Self> {
        let trimmed = name.trim();
        if let Some(pure) = trimmed.strip_suffix('0') {
            return Ok(Self {
                functional: OnTopFunctional::named(pure).map_err(|_| QError::Unsupported {
                    what: format!("the hybrid pair-density method {name:?}"),
                    hint: Some(format!(
                        "a hybrid is an on-top functional name followed by 0 (lambda 0.25), \
                         e.g. tPBE0; on-top functionals are {}",
                        FUNCTIONALS.join(", ")
                    )),
                })?,
                lambda: TPBE0_LAMBDA,
            });
        }
        Ok(Self {
            functional: OnTopFunctional::named(trimmed)?,
            lambda: 0.0,
        })
    }

    /// The same functional with another wavefunction fraction.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] unless `0 ≤ λ ≤ 1`.
    pub fn with_lambda(mut self, lambda: f64) -> Result<Self> {
        check_lambda(lambda)?;
        self.lambda = lambda;
        Ok(self)
    }

    /// `λ E_MC + (1 − λ) E_PDFT` with this method's `λ`.
    ///
    /// # Errors
    /// As [`hybrid`].
    pub fn energy(&self, wavefunction_energy: f64, pair_density_energy: f64) -> Result<f64> {
        hybrid(self.lambda, wavefunction_energy, pair_density_energy)
    }
}

fn check_lambda(lambda: f64) -> Result<()> {
    if lambda.is_finite() && (0.0..=1.0).contains(&lambda) {
        Ok(())
    } else {
        Err(QError::InvalidInput {
            field: "mcpdft.lambda".into(),
            message: format!("the wavefunction fraction must lie in [0, 1]; got {lambda}"),
        })
    }
}

/// Hybrid MC-PDFT: `λ E_MC + (1 − λ) E_PDFT`.
///
/// Both energies are totals of the same state in the same orbitals. `λ = 1`
/// returns `wavefunction_energy` bit for bit and `λ = 0`
/// `pair_density_energy`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] unless `0 ≤ λ ≤ 1` and both energies are
/// finite.
pub fn hybrid(lambda: f64, wavefunction_energy: f64, pair_density_energy: f64) -> Result<f64> {
    check_lambda(lambda)?;
    if !(wavefunction_energy.is_finite() && pair_density_energy.is_finite()) {
        return Err(invalid("hybrid energies must be finite"));
    }
    Ok(lambda.mul_add(wavefunction_energy, (1.0 - lambda) * pair_density_energy))
}

/// A closed core times an active state, by its orbitals and its densities.
#[derive(Debug, Clone, Copy)]
pub struct Wavefunction<'a> {
    /// Orbitals, `nbf × nmo`, in columns.
    pub coefficients: &'a Matrix<f64>,
    /// Doubly occupied columns.
    pub core: &'a [usize],
    /// Active columns, in the order the densities are indexed.
    pub active: &'a [usize],
    /// Spin-summed active one-particle density `D[t,u]`, flat `m²`.
    pub one: &'a [f64],
    /// Spin-summed active two-particle density, flat `m⁴`, indexed
    /// `((t·m + u)·m + v)·m + w`, with
    /// `Γ[t,u,v,w] = Σ_στ ⟨a†_tσ a†_vτ a_wτ a_uσ⟩`: the tensor for which the
    /// two-electron energy is `½ Σ (tu|vw) Γ_tuvw`.
    pub two: &'a [f64],
}

/// The validated wavefunction in the form the quadrature reads.
struct Prepared {
    /// Core then active columns of the coefficients, each `nbf` long.
    orbitals: Vec<f64>,
    nbf: usize,
    core: usize,
    active: usize,
    /// `D` folded over pairs `t ≤ u`: `ρ_a = Σ_T one[T] p_T`.
    one: Vec<f64>,
    /// `Γ` folded over pairs and symmetrised, `npair × npair`.
    two: Vec<f64>,
}

fn pairs(active: usize) -> usize {
    active * (active + 1) / 2
}

/// Check a wavefunction's shapes, its orbital indices and the consistency of
/// its two densities.
fn validate(wavefunction: &Wavefunction<'_>) -> Result<()> {
    let c = wavefunction.coefficients;
    let (nbf, nmo) = (c.rows(), c.cols());
    let m = wavefunction.active.len();
    if nbf == 0 || !c.all_finite() {
        return Err(invalid("orbital coefficients must be non-empty and finite"));
    }
    let mut seen = vec![false; nmo];
    for &column in wavefunction.core.iter().chain(wavefunction.active) {
        if column >= nmo {
            return Err(invalid(format!(
                "orbital {column} is named but the coefficients have {nmo} columns"
            )));
        }
        if std::mem::replace(&mut seen[column], true) {
            return Err(invalid(format!("orbital {column} is named twice")));
        }
    }
    let m2 = m * m;
    let m4 = m2
        .checked_mul(m2)
        .ok_or_else(|| invalid("active two-particle density size overflow"))?;
    if wavefunction.one.len() != m2 || wavefunction.two.len() != m4 {
        return Err(invalid(format!(
            "{m} active orbitals need densities of {m2} and {m4} elements; got {} and {}",
            wavefunction.one.len(),
            wavefunction.two.len()
        )));
    }
    if wavefunction
        .one
        .iter()
        .chain(wavefunction.two)
        .any(|x| !x.is_finite())
    {
        return Err(invalid("densities must be finite"));
    }
    let d = wavefunction.one;
    let g = wavefunction.two;
    let scale = d.iter().fold(0.0_f64, |a, x| a.max(x.abs())).max(1.0);
    let mut electrons = 0.0;
    for t in 0..m {
        electrons += d[t * m + t];
        for u in 0..t {
            if (d[t * m + u] - d[u * m + t]).abs() > DENSITY_SYMMETRY_TOLERANCE * scale {
                return Err(invalid(format!(
                    "the active one-particle density is not symmetric at ({t}, {u})"
                )));
            }
        }
    }
    for t in 0..m {
        for u in 0..m {
            let mut trace = 0.0;
            for v in 0..m {
                trace += g[((t * m + u) * m + v) * m + v];
            }
            let want = (electrons - 1.0) * d[t * m + u];
            if (trace - want).abs() > TRACE_TOLERANCE * scale {
                return Err(invalid(format!(
                    "the two-particle density does not trace to the one-particle density \
                         at ({t}, {u}): {trace:.10} against (N - 1) D = {want:.10}; the arrays \
                         are of different states or the index convention is not \
                         a†_t a†_v a_w a_u"
                )));
            }
        }
    }
    Ok(())
}

/// The active densities folded over orbital pairs `t ≤ u`: the vector `d`
/// with `ρ_a = d·p` and the symmetric matrix `G` with `Π_a = ½ pᵀ G p`.
fn fold(m: usize, d: &[f64], g: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let npair = pairs(m);
    let mut one = Vec::with_capacity(npair);
    for t in 0..m {
        for u in t..m {
            one.push(if t == u {
                d[t * m + t]
            } else {
                d[t * m + u] + d[u * m + t]
            });
        }
    }
    // G[T,V] = Σ over the orderings of each pair of Γ, then symmetrised
    // in (T, V): ½ pᵀ G p is ½ Σ Γ φφφφ exactly, whatever part of Γ is
    // antisymmetric under either exchange.
    let orderings = |t: usize, u: usize| -> ([(usize, usize); 2], usize) {
        ([(t, u), (u, t)], if t == u { 1 } else { 2 })
    };
    let mut folded = vec![0.0; npair * npair];
    let mut row = 0;
    for t in 0..m {
        for u in t..m {
            let (left, n_left) = orderings(t, u);
            let mut col = 0;
            for v in 0..m {
                for w in v..m {
                    let (right, n_right) = orderings(v, w);
                    let mut sum = 0.0;
                    for &(a, b) in &left[..n_left] {
                        for &(x, y) in &right[..n_right] {
                            sum += g[((a * m + b) * m + x) * m + y];
                        }
                    }
                    folded[row * npair + col] = sum;
                    col += 1;
                }
            }
            row += 1;
        }
    }
    let mut two = vec![0.0; npair * npair];
    for a in 0..npair {
        for b in 0..npair {
            two[a * npair + b] = 0.5 * (folded[a * npair + b] + folded[b * npair + a]);
        }
    }
    (one, two)
}

impl Prepared {
    fn new(ctx: &Ctx, wavefunction: &Wavefunction<'_>) -> Result<Self> {
        ctx.check_cancelled()?;
        validate(wavefunction)?;
        let c = wavefunction.coefficients;
        let nbf = c.rows();
        let m = wavefunction.active.len();
        let n_core = wavefunction.core.len();
        let (one, two) = fold(m, wavefunction.one, wavefunction.two);

        let mut orbitals = Vec::with_capacity((n_core + m) * nbf);
        for &column in wavefunction.core.iter().chain(wavefunction.active) {
            orbitals.extend_from_slice(c.column(column));
        }
        Ok(Self {
            orbitals,
            nbf,
            core: n_core,
            active: m,
            one,
            two,
        })
    }

    fn occupied(&self) -> usize {
        self.core + self.active
    }
}

/// The total one-particle density in the atomic-orbital basis,
/// `2 C_c C_cᵀ + C_a D C_aᵀ`: what the one-electron and Coulomb energies of
/// [`classical`] are taken with.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for orbital indices out of range or
/// repeated, densities of the wrong length or not finite, and an asymmetric
/// one-particle density; propagates cancellation.
pub fn density(ctx: &Ctx, wavefunction: &Wavefunction<'_>) -> Result<Matrix<f64>> {
    let prepared = Prepared::new(ctx, wavefunction)?;
    let (nbf, m) = (prepared.nbf, prepared.active);
    let d = wavefunction.one;
    let column = |k: usize| &prepared.orbitals[k * nbf..(k + 1) * nbf];
    let mut out = Matrix::zeros(nbf, nbf);
    // C_a D, one active column at a time, then its product with C_aᵀ.
    let mut half = vec![0.0; nbf];
    for nu in 0..nbf {
        ctx.check_cancelled()?;
        let mut sum_core = vec![0.0; nbf];
        for k in 0..prepared.core {
            let weight = 2.0 * column(k)[nu];
            for (slot, value) in sum_core.iter_mut().zip(column(k)) {
                *slot += weight * value;
            }
        }
        half.fill(0.0);
        for u in 0..m {
            let cu = column(prepared.core + u)[nu];
            for t in 0..m {
                let weight = 0.5 * (d[t * m + u] + d[u * m + t]) * cu;
                for (slot, value) in half.iter_mut().zip(column(prepared.core + t)) {
                    *slot += weight * value;
                }
            }
        }
        for mu in 0..nbf {
            out.set(mu, nu, sum_core[mu] + half[mu]);
        }
    }
    // The two triangles are the same sum in a different order; make them the
    // same bits, so a Coulomb builder that requires symmetry is satisfied.
    for mu in 0..nbf {
        for nu in 0..mu {
            let mean = 0.5 * (out.get(mu, nu) + out.get(nu, mu));
            out.set(mu, nu, mean);
            out.set(nu, mu, mean);
        }
    }
    Ok(out)
}

/// The part of the pair-density energy that is the wavefunction's own.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Classical {
    /// The constant supplied as nuclear repulsion.
    pub nuclear: f64,
    /// `Σ h_μν D_μν`.
    pub one_electron: f64,
    /// `½ Σ D_μν J_μν`.
    pub coulomb: f64,
}

impl Classical {
    /// The three terms summed.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.nuclear + self.one_electron + self.coulomb
    }
}

/// `V_nn + Σ h D + ½ Σ D J` from the density of [`density`] and its Coulomb
/// matrix, for a caller that builds `J` its own way.
///
/// `core_hamiltonian` is whatever one-electron operator the wavefunction was
/// computed with — field, effective core potential or scalar-relativistic
/// correction included.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for matrices that are not square, of one
/// size and finite, or a nuclear repulsion that is not finite.
pub fn classical(
    core_hamiltonian: &Matrix<f64>,
    nuclear_repulsion: f64,
    density: &Matrix<f64>,
    coulomb: &Matrix<f64>,
) -> Result<Classical> {
    let n = density.rows();
    for matrix in [core_hamiltonian, density, coulomb] {
        if matrix.rows() != n || matrix.cols() != n || !matrix.all_finite() {
            return Err(invalid(
                "the core Hamiltonian, density and Coulomb matrix must be finite and square \
                 in one basis",
            ));
        }
    }
    if !nuclear_repulsion.is_finite() {
        return Err(invalid("the nuclear repulsion must be finite"));
    }
    let contract = |a: &Matrix<f64>| {
        a.as_slice()
            .iter()
            .zip(density.as_slice())
            .fold(0.0, |sum, (x, y)| x.mul_add(*y, sum))
    };
    Ok(Classical {
        nuclear: nuclear_repulsion,
        one_electron: contract(core_hamiltonian),
        coulomb: 0.5 * contract(coulomb),
    })
}

/// The on-top energy and the two integrals that say how good the grid is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnTop {
    /// `E_ot[ρ, Π]`.
    pub energy: f64,
    /// `∫ρ`: the electron count as the grid sees it.
    pub electrons: f64,
    /// `∫Π`: the number of electron pairs, `N(N − 1)/2`, weighted by how
    /// often the two are at one point — not an integer, and not a
    /// normalisation; recorded because it is the second input.
    pub on_top_integral: f64,
    /// Grid points.
    pub points: usize,
}

/// Bytes [`on_top`] holds at most on `points` grid points: its own
/// reservation and the basis table of one slab with the sampler's scratch.
///
/// # Errors
/// As [`basis_eval::workspace_bytes`], and refuses checked size overflow.
pub fn workspace_bytes(
    ctx: &Ctx,
    basis: &BasisSet,
    points: usize,
    core: usize,
    active: usize,
    gradients: bool,
) -> Result<u64> {
    let sampling = basis_eval::workspace_bytes(ctx, basis, points.min(SLAB), gradients)?;
    own_bytes(basis.n_functions(), points, core, active)?
        .checked_add(sampling)
        .ok_or_else(overflow)
}

fn overflow() -> QError {
    QError::InvalidInput {
        field: "mcpdft.workspace".into(),
        message: "pair-density quadrature workspace size overflow".into(),
    }
}

/// What [`on_top`] reserves: the orbital columns, the folded densities, three
/// numbers per point, and the scratch of every task a slab can run at once.
fn own_bytes(nbf: usize, points: usize, core: usize, active: usize) -> Result<u64> {
    let npair = pairs(active);
    let occupied = core.checked_add(active).ok_or_else(overflow)?;
    let words = (|| {
        let orbitals = occupied.checked_mul(nbf)?;
        let folded = npair
            .checked_mul(npair)?
            .checked_mul(2)?
            .checked_add(npair)?;
        let results = points.checked_mul(3)?;
        // Per task: orbital values and three gradients, pair products and
        // their three gradients, and G p.
        let task = occupied
            .checked_mul(4)?
            .checked_add(npair.checked_mul(5)?)?;
        let tasks = SLAB.div_ceil(POINT_CHUNK).checked_mul(task)?;
        orbitals
            .checked_add(folded)?
            .checked_add(results)?
            .checked_add(tasks)
    })()
    .ok_or_else(overflow)?;
    words
        .checked_mul(std::mem::size_of::<f64>())
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(overflow)
}

/// Per-task buffers of the point loop, each fully overwritten before it is
/// read.
struct Scratch {
    phi: Vec<f64>,
    grad_phi: Vec<f64>,
    pair: Vec<f64>,
    grad_pair: Vec<f64>,
    folded: Vec<f64>,
}

impl Scratch {
    fn new(prepared: &Prepared) -> Self {
        let npair = pairs(prepared.active);
        Self {
            phi: vec![0.0; prepared.occupied()],
            grad_phi: vec![0.0; prepared.occupied() * 3],
            pair: vec![0.0; npair],
            grad_pair: vec![0.0; npair * 3],
            folded: vec![0.0; npair],
        }
    }
}

/// `ρ`, `Π` and, when sampled, their gradients at point `p` of `table`.
fn sample(prepared: &Prepared, table: &BasisValues, p: usize, scratch: &mut Scratch) -> OnTopPoint {
    let nbf = prepared.nbf;
    let (n_core, m) = (prepared.core, prepared.active);
    let chi = table.row(p);
    let grad_chi = table.gradients_at(p);
    for (k, column) in prepared.orbitals.chunks_exact(nbf).enumerate() {
        let mut value = 0.0;
        for (c, x) in column.iter().zip(chi) {
            value = c.mul_add(*x, value);
        }
        scratch.phi[k] = value;
        if let Some(grad_chi) = grad_chi {
            let mut grad = [0.0; 3];
            for (c, g) in column.iter().zip(grad_chi.chunks_exact(3)) {
                for axis in 0..3 {
                    grad[axis] = c.mul_add(g[axis], grad[axis]);
                }
            }
            scratch.grad_phi[k * 3..k * 3 + 3].copy_from_slice(&grad);
        }
    }
    let gradients = grad_chi.is_some();

    // The closed core: ρ_c = 2 Σ φ_i², ∇ρ_c = 4 Σ φ_i ∇φ_i.
    let mut rho_core = 0.0;
    let mut grad_core = [0.0; 3];
    for k in 0..n_core {
        let value = scratch.phi[k];
        rho_core = (2.0 * value).mul_add(value, rho_core);
        if gradients {
            for (axis, slot) in grad_core.iter_mut().enumerate() {
                *slot = (4.0 * value).mul_add(scratch.grad_phi[k * 3 + axis], *slot);
            }
        }
    }

    // Pair products of the active orbitals and their gradients.
    let active_phi = &scratch.phi[n_core..];
    let active_grad = &scratch.grad_phi[n_core * 3..];
    let mut index = 0;
    for t in 0..m {
        for u in t..m {
            scratch.pair[index] = active_phi[t] * active_phi[u];
            if gradients {
                for axis in 0..3 {
                    scratch.grad_pair[index * 3 + axis] = active_grad[t * 3 + axis]
                        .mul_add(active_phi[u], active_phi[t] * active_grad[u * 3 + axis]);
                }
            }
            index += 1;
        }
    }
    let npair = index;

    // ρ_a = d·p, and G p, from which Π_a = ½ p·Gp and ∇Π_a = ∇p·Gp.
    let mut rho_active = 0.0;
    let mut pi_active = 0.0;
    for (row, (d, p_row)) in prepared.one.iter().zip(&scratch.pair).enumerate() {
        rho_active = d.mul_add(*p_row, rho_active);
        let mut sum = 0.0;
        for (g, p_col) in prepared.two[row * npair..(row + 1) * npair]
            .iter()
            .zip(&scratch.pair)
        {
            sum = g.mul_add(*p_col, sum);
        }
        scratch.folded[row] = sum;
        pi_active = (0.5 * sum).mul_add(*p_row, pi_active);
    }
    let mut grad_active = [0.0; 3];
    let mut grad_pi_active = [0.0; 3];
    if gradients {
        for row in 0..npair {
            for axis in 0..3 {
                let dp = scratch.grad_pair[row * 3 + axis];
                grad_active[axis] = prepared.one[row].mul_add(dp, grad_active[axis]);
                grad_pi_active[axis] = scratch.folded[row].mul_add(dp, grad_pi_active[axis]);
            }
        }
    }

    // Π = ¼ρ_c² + ½ρ_c ρ_a + Π_a.
    let mut point = OnTopPoint {
        rho: rho_core + rho_active,
        pi: (0.5 * rho_core).mul_add(rho_active, 0.25 * rho_core * rho_core) + pi_active,
        ..OnTopPoint::default()
    };
    if gradients {
        for axis in 0..3 {
            point.grad_rho[axis] = grad_core[axis] + grad_active[axis];
            point.grad_pi[axis] = (0.5 * rho_core).mul_add(
                grad_active[axis],
                (0.5 * (rho_core + rho_active)).mul_add(grad_core[axis], grad_pi_active[axis]),
            );
        }
    }
    point
}

/// `E_ot[ρ, Π]` of `wavefunction` by quadrature on `grid`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] as [`density`] does, for a two-particle
/// density that does not trace to the one-particle density within
/// [`TRACE_TOLERANCE`], and for a basis that is not the one the orbitals are
/// expanded in; [`QError::MemoryExceeded`] when the reservation or a slab's
/// basis table does not fit the budget ([`workspace_bytes`]);
/// [`QError::Numeric`] for a non-finite point value; and
/// [`QError::Cancelled`] per slab and per task.
pub fn on_top(
    ctx: &Ctx,
    functional: &OnTopFunctional,
    wavefunction: &Wavefunction<'_>,
    basis: &BasisSet,
    grid: &MolecularGrid,
) -> Result<OnTop> {
    let nbf = basis.n_functions();
    if wavefunction.coefficients.rows() != nbf {
        return Err(invalid(format!(
            "the orbitals have {} rows but the basis has {nbf} functions",
            wavefunction.coefficients.rows()
        )));
    }
    let points = grid.len();
    let _reserved = Reservation::new(
        ctx,
        own_bytes(
            nbf,
            points,
            wavefunction.core.len(),
            wavefunction.active.len(),
        )?,
    )?;
    let prepared = Prepared::new(ctx, wavefunction)?;
    let gradients = functional.needs_gradient();

    // Per point: w e, w ρ, w Π. One slot per point, written by one task.
    let mut terms = vec![[0.0_f64; 3]; points];
    for (slab, out) in terms.chunks_mut(SLAB).enumerate() {
        ctx.check_cancelled()?;
        let start = slab * SLAB;
        let range = start..start + out.len();
        let table = basis_eval::evaluate(ctx, basis, &grid.points[range.clone()], gradients)?;
        let weights = &grid.weights[range];
        out.par_chunks_mut(POINT_CHUNK).enumerate().try_for_each(
            |(chunk, slots)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = Scratch::new(&prepared);
                for (offset, slot) in slots.iter_mut().enumerate() {
                    let p = chunk * POINT_CHUNK + offset;
                    let point = sample(&prepared, &table, p, &mut scratch);
                    let weight = weights[p];
                    let energy = if point.rho < DENSITY_CUTOFF {
                        0.0
                    } else {
                        functional.energy_density(&point)
                    };
                    *slot = [weight * energy, weight * point.rho, weight * point.pi];
                    if slot.iter().any(|x| !x.is_finite()) {
                        return Err(numeric(format!(
                            "non-finite on-top integrand at grid point {} (rho {:e}, Pi {:e})",
                            start + p,
                            point.rho,
                            point.pi
                        )));
                    }
                }
                Ok(())
            },
        )?;
    }

    // Folded serially in point order: the arithmetic of a single loop.
    let mut sums = [0.0_f64; 3];
    for term in &terms {
        for (sum, value) in sums.iter_mut().zip(term) {
            *sum += value;
        }
    }
    Ok(OnTop {
        energy: sums[0],
        electrons: sums[1],
        on_top_integral: sums[2],
        points,
    })
}

/// The Hamiltonian the wavefunction was computed with, as far as the
/// classical energy needs it.
#[derive(Debug, Clone, Copy)]
pub struct Hamiltonian<'a> {
    /// One-electron operator, `nbf × nbf`, with any field, effective core
    /// potential or scalar-relativistic correction already in it.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Nuclear repulsion, or whatever constant completes the total energy.
    pub nuclear_repulsion: f64,
}

/// A pair-density energy and its parts.
#[derive(Debug, Clone, PartialEq)]
pub struct PdftEnergy {
    /// `E_PDFT`: the classical terms plus the on-top energy.
    pub total: f64,
    /// Nuclear repulsion, one-electron and Coulomb energies.
    pub classical: Classical,
    /// The on-top energy and the grid's two integrals.
    pub on_top: OnTop,
    /// The on-top functional's name.
    pub functional: String,
}

impl PdftEnergy {
    /// The energy from its two halves, for a caller that built the Coulomb
    /// matrix itself ([`classical`], [`on_top`]).
    #[must_use]
    pub fn assemble(classical: Classical, on_top: OnTop, functional: &OnTopFunctional) -> Self {
        Self {
            total: classical.total() + on_top.energy,
            classical,
            on_top,
            functional: functional.name().to_owned(),
        }
    }
}

/// The MC-PDFT energy of `wavefunction`: its nuclear, one-electron and
/// classical Coulomb energy, plus the on-top functional of its density and
/// on-top pair density on `grid`.
///
/// `eri` is the two-electron interaction the wavefunction was computed with;
/// one Coulomb matrix of the total density is asked of it.
///
/// # Errors
/// Everything [`density`], [`classical`] and [`on_top`] return, and whatever
/// the interaction's Coulomb build does.
pub fn run<E: TwoElectron<Value = f64> + ?Sized>(
    ctx: &Ctx,
    hamiltonian: &Hamiltonian<'_>,
    eri: &E,
    wavefunction: &Wavefunction<'_>,
    functional: &OnTopFunctional,
    basis: &BasisSet,
    grid: &MolecularGrid,
) -> Result<PdftEnergy> {
    let total_density = density(ctx, wavefunction)?;
    let coulomb = eri.build_j(ctx, &total_density)?;
    let classical = classical(
        hamiltonian.core_hamiltonian,
        hamiltonian.nuclear_repulsion,
        &total_density,
        &coulomb,
    )?;
    let on_top = on_top(ctx, functional, wavefunction, basis, grid)?;
    Ok(PdftEnergy::assemble(classical, on_top, functional))
}

#[cfg(test)]
mod tests;
