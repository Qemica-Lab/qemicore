//! Norm-conserving pseudopotential data turned into reciprocal-space form factors.
//!
//! # What is read
//!
//! A verified `.qpp` document (`qemicore_pbc::pseudo`): the radial mesh `PP_R`
//! with its integration factors `PP_RAB`, the local potential `PP_LOCAL` in
//! Hartree, the projectors `PP_BETA.i` stored as `r β_i(r)` with their angular
//! momenta, the coupling matrix `PP_DIJ` in Hartree, the optional model core
//! density `PP_NLCC` (a true three-dimensional density), the atomic valence
//! density `PP_RHOATOM` (stored as `4π r² ρ`) and the pseudo-atomic orbitals
//! `PP_CHI.i` (stored as `r χ`).
//!
//! # Radial quadrature
//!
//! Every transform is the composite Simpson rule in the mesh index, weighted by
//! `PP_RAB`: the 1/3 rule throughout for an odd point count, and the 1/3 rule
//! closed by one 3/8 panel over the last four points for an even one. No
//! interpolation table is built: a form factor is integrated directly at each
//! wavevector that asks for it. The spherical Bessel functions enter as
//! `φ_l(x) = j_l(x)/x^l`, an even entire function evaluated by its power series
//! below `x = 2` and by the closed trigonometric forms above.
//!
//! # The transforms
//!
//! With `u(r) = r V_loc(r) + Z erf(r)` (short-ranged, because the tabulated
//! potential tends to `−Z/r`):
//!
//! - local, `G > 0`: `ṽ(G) = 4π ∫ u(r) r φ_0(Gr) dr − 4π Z exp(−G²/4)/G²`;
//! - local, `G = 0`: `α = 4π [∫ u(r) r dr + Z/4]`, the non-Coulomb part of the
//!   potential integrated over space — the "alpha Z" term;
//! - projector: `g_i(q) = ∫ r (rβ_i) r^l φ_l(qr) dr`, so that
//!   `⟨q|β_i Y_lm⟩ = (4π/√Ω) (−i)^l R_lm(q) g_i(q)` with `R_lm` the real solid
//!   harmonic (`R_lm(q) = q^l Y_lm(q̂)`);
//! - core and atomic densities: `ρ̃(G) = 4π ∫ r² ρ(r) φ_0(Gr) dr`.
//! - model core kinetic-energy density: the same transform of
//!   `t(r) = ρ_core'(r)² / (8 ρ_core(r))`, the von Weizsäcker kinetic-energy
//!   density of the tabulated core density, with the radial derivative taken
//!   by central differences in the mesh index divided by `PP_RAB` (five
//!   points in the interior, three next to the ends, zero at the two end
//!   points) and `t = 0` where the core density is below
//!   [`CORE_KINETIC_FLOOR`]. See [`crate::kinetic`] for what it is used for.
//!
//! The form factors here are volume-independent; the caller divides by `Ω`.
//! Derivatives with respect to the wavevector, which the stress tensor needs,
//! use `φ_l'(x) = −x φ_{l+1}(x)`.
//!
//! # Fully relativistic data
//!
//! A fully relativistic file (`relativistic="full"`, `has_so="T"`) labels each
//! projector with its total angular momentum `j = l ± 1/2` (`PP_RELBETA.i`,
//! attribute `jjj`), and its nonlocal operator is
//! `Σ_{l,j} Σ_{ij} |β_i⟩ D_ij P_{lj} ⟨β_j|`, with `P_{lj}` the projector on
//! total angular momentum `j` inside `l ⊗ ½` — what Dal Corso and Mosca Conte
//! write with spin-angle functions. On the real harmonics times spin,
//!
//! `P_{l,l+½} = ((l+1) + L·σ)/(2l+1)`, `P_{l,l−½} = (l − L·σ)/(2l+1)`,
//!
//! because `L·σ` is `l` on `j = l + ½` and `−(l+1)` on `j = l − ½`. The
//! operator therefore splits exactly into a spin-independent part, whose
//! coupling is [`Species::coupling`] = `w_j D_ij` with `w = (l+1)/(2l+1)` for
//! `j = l + ½` and `l/(2l+1)` for `j = l − ½` (half the spin trace of `P_{lj}`),
//! and a spin–orbit part `Σ |β_i⟩ s_j D_ij L·σ ⟨β_j|` with
//! `s = ±1/(2l+1)` ([`Species::spin_orbit_coupling`]). Every scalar consumer
//! of this crate (the collinear cycle, forces, stress, linear response) sees
//! the first part only: the exact `j`-average of the fully relativistic
//! operator, which is not the scalar-relativistic potential of the companion
//! table but its counterpart generated from the Dirac equation. Only
//! [`crate::noncollinear`] with spin–orbit coupling adds the second.

use std::f64::consts::PI;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::element;
use qemicore_pbc::pseudo::{Document, library};
use qemicore_tensor::special::erfc;

use crate::basis::{invalid, unsupported};

/// Highest projector angular momentum this crate evaluates.
pub const MAX_L: usize = 2;

/// Core densities below this, in electrons/Bohr³, carry no model core
/// kinetic-energy density.
pub const CORE_KINETIC_FLOOR: f64 = 1e-12;

/// One Kleinman–Bylander/ONCV projector channel.
#[derive(Debug, Clone)]
pub struct Projector {
    /// Angular momentum.
    pub l: usize,
    two_j: Option<usize>,
    values: Vec<f64>,
}

impl Projector {
    /// Total angular momentum `j = l ± ½` of a fully relativistic channel;
    /// `None` for scalar-relativistic data.
    #[must_use]
    pub fn j(&self) -> Option<f64> {
        self.two_j.map(half)
    }
}

fn half(two_j: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)] // Twice an angular momentum, at most 13.
    let twice = two_j as f64;
    0.5 * twice
}

/// `(w_j, s_j)`: the spin-independent weight and the `L·σ` coefficient of the
/// projector on `j = l ± ½` (module documentation), from `l` and `2j`.
fn j_weights(l: usize, two_j: usize) -> (f64, f64) {
    let upper = two_j > 2 * l;
    #[allow(clippy::cast_precision_loss)] // l ≤ 2.
    let (l, size) = (l as f64, (2 * l + 1) as f64);
    if upper {
        ((l + 1.0) / size, 1.0 / size)
    } else {
        (l / size, -1.0 / size)
    }
}

/// One pseudo-atomic orbital of the generating configuration.
#[derive(Debug, Clone)]
pub struct Orbital {
    /// Angular momentum.
    pub l: usize,
    /// Label from the source file, e.g. `3P`.
    pub label: String,
    /// Occupation in the generating configuration.
    pub occupation: f64,
    /// Eigenvalue of the pseudo-atom in Hartree, from the source's Rydberg attribute.
    pub energy: f64,
    two_j: Option<usize>,
    values: Vec<f64>,
}

impl Orbital {
    /// Total angular momentum of a fully relativistic pseudo-orbital
    /// (`PP_RELWFC.i`, attribute `jchi`); `None` for scalar-relativistic data.
    #[must_use]
    pub fn j(&self) -> Option<f64> {
        self.two_j.map(half)
    }
}

/// A pseudopotential ready for reciprocal-space evaluation.
#[derive(Debug, Clone)]
pub struct Species {
    /// Element symbol.
    pub symbol: String,
    /// Valence charge the pseudopotential represents.
    pub z_valence: f64,
    /// Functional the pseudopotential was generated with, as its header states.
    pub functional: String,
    /// Low, normal and high kinetic-cutoff hints of the source, in Hartree.
    pub cutoff_hints: Option<[f64; 3]>,
    /// Total energy of the generating pseudo-atom in Hartree, as the source states.
    pub atom_energy: Option<f64>,
    r: Vec<f64>,
    weights: Vec<f64>,
    local_short: Vec<f64>,
    projectors: Vec<Projector>,
    coupling: Vec<f64>,
    orbit_coupling: Option<Vec<f64>>,
    core: Option<Vec<f64>>,
    core_kinetic: Option<Vec<f64>>,
    atom: Vec<f64>,
    orbitals: Vec<Orbital>,
}

/// Which bundled pseudopotential set an element takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Collection {
    /// PseudoDojo v0.4 PBE standard, scalar-relativistic ([`library::COLLECTION`]).
    #[default]
    Standard,
    /// The `n = 2` shell in valence ([`library::SEMICORE_COLLECTION`]).
    Semicore,
    /// The standard input with a refitted model core ([`library::REFIT_COLLECTION`]).
    Refit,
}

impl Collection {
    /// The bundled collection identifier.
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            Self::Standard => library::COLLECTION,
            Self::Semicore => library::SEMICORE_COLLECTION,
            Self::Refit => library::REFIT_COLLECTION,
        }
    }

    /// The elements the set carries.
    #[must_use]
    pub fn symbols(self) -> &'static [&'static str] {
        match self {
            Self::Standard => &library::SYMBOLS,
            Self::Semicore => &library::SEMICORE_SYMBOLS,
            Self::Refit => &library::REFIT_SYMBOLS,
        }
    }
}

/// The bundled set chosen for each element H–Ar; [`Collection::Standard`]
/// for every element unless chosen otherwise. `Copy`, so it travels inside
/// the run settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pseudopotentials {
    by_element: [Collection; library::SYMBOLS.len()],
}

impl Pseudopotentials {
    /// The standard set for every element.
    #[must_use]
    pub fn standard() -> Self {
        Self::default()
    }

    /// The same table with element `z` taking `collection`.
    ///
    /// # Errors
    /// Refuses an element outside H–Ar or outside the chosen set.
    pub fn with(mut self, z: u32, collection: Collection) -> Result<Self> {
        let symbol = element::symbol(z)?;
        if !collection.symbols().contains(&symbol) {
            return Err(unsupported(
                format!("the {} pseudopotential of {symbol}", collection.id()),
                &format!("that set carries {}", collection.symbols().join(", ")),
            ));
        }
        self.by_element[z as usize - 1] = collection;
        Ok(self)
    }

    /// The set element `z` takes ([`Collection::Standard`] outside H–Ar).
    #[must_use]
    pub fn get(&self, z: u32) -> Collection {
        self.by_element
            .get((z as usize).wrapping_sub(1))
            .copied()
            .unwrap_or_default()
    }

    /// Whether every element takes the standard set.
    #[must_use]
    pub fn is_standard(&self) -> bool {
        self.by_element.iter().all(|&c| c == Collection::Standard)
    }

    /// The elements taking a set other than the standard one, as
    /// `(atomic number, set)` in atomic-number order.
    #[must_use]
    pub fn chosen(&self) -> Vec<(u32, Collection)> {
        (1..)
            .zip(self.by_element)
            .filter(|&(_, c)| c != Collection::Standard)
            .collect()
    }
}

/// `f'(r)² / (8 f(r))` on the radial mesh: the von Weizsäcker kinetic-energy
/// density of a spherical density `f`.
fn weizsaecker(f: &[f64], rab: &[f64]) -> Vec<f64> {
    let n = f.len();
    (0..n)
        .map(|i| {
            if i == 0 || i + 1 == n || f[i] < CORE_KINETIC_FLOOR {
                return 0.0;
            }
            let by_index = if i >= 2 && i + 2 < n {
                (8.0 * (f[i + 1] - f[i - 1]) - (f[i + 2] - f[i - 2])) / 12.0
            } else {
                0.5 * (f[i + 1] - f[i - 1])
            };
            let slope = by_index / rab[i];
            slope * slope / (8.0 * f[i])
        })
        .collect()
}

fn flag(document: &Document, key: &str) -> bool {
    document
        .payload
        .header
        .get(key)
        .is_some_and(|v| matches!(v.trim(), "T" | "t" | ".true." | ".TRUE." | "true"))
}

fn header<'a>(document: &'a Document, key: &str) -> Result<&'a str> {
    document
        .payload
        .header
        .get(key)
        .map(|v| v.trim())
        .ok_or_else(|| invalid("pseudo", format!("missing header attribute {key}")))
}

fn array<'a>(document: &'a Document, key: &str, len: usize) -> Result<&'a [f64]> {
    let array = document
        .payload
        .arrays
        .get(key)
        .ok_or_else(|| invalid("pseudo", format!("missing array {key}")))?;
    if array.values.len() != len {
        return Err(invalid(
            "pseudo",
            format!("{key} does not span the radial mesh"),
        ));
    }
    Ok(&array.values)
}

fn attribute(document: &Document, key: &str, name: &str) -> Result<String> {
    document
        .payload
        .arrays
        .get(key)
        .and_then(|a| a.attributes.get(name))
        .map(|v| v.trim().to_owned())
        .ok_or_else(|| invalid("pseudo", format!("{key} lacks attribute {name}")))
}

/// `2j` of a fully relativistic label: `l ± ½`, positive.
fn label_two_j(
    document: &Document,
    key: &str,
    angular: &str,
    total: &str,
    l: usize,
) -> Result<usize> {
    let stated: usize = attribute(document, key, angular)?
        .parse()
        .map_err(|_| invalid("pseudo", format!("{key} {angular} is not an integer")))?;
    let twice = 2.0 * number(&attribute(document, key, total)?, total)?;
    #[allow(clippy::cast_precision_loss)] // l ≤ 6.
    let (up, down) = ((2 * l + 1) as f64, (2 * l) as f64 - 1.0);
    if stated != l || !(twice > 0.0 && ((twice - up).abs() < 1e-9 || (twice - down).abs() < 1e-9)) {
        return Err(invalid(
            "pseudo",
            format!("{key} must label angular momentum {l} with j = l ± 1/2"),
        ));
    }
    Ok(if twice > down + 1.0 {
        2 * l + 1
    } else {
        2 * l - 1
    })
}

fn number(text: &str, what: &str) -> Result<f64> {
    text.replace(['D', 'd'], "E")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid("pseudo", format!("{what} is not a finite number")))
}

/// Simpson weights in the mesh index for `n ≥ 5` points.
fn simpson(n: usize) -> Vec<f64> {
    let mut w = vec![0.0; n];
    let last = if n % 2 == 1 { n - 1 } else { n - 4 };
    for (i, weight) in w.iter_mut().enumerate().take(last + 1) {
        *weight = if i == 0 || i == last {
            1.0 / 3.0
        } else if i % 2 == 1 {
            4.0 / 3.0
        } else {
            2.0 / 3.0
        };
    }
    if n.is_multiple_of(2) {
        for (offset, weight) in [3.0 / 8.0, 9.0 / 8.0, 9.0 / 8.0, 3.0 / 8.0]
            .into_iter()
            .enumerate()
        {
            w[n - 4 + offset] += weight;
        }
    }
    w
}

/// `j_l(x)/x^l` for `l ≤ 3`.
#[must_use]
pub fn phi(l: usize, x: f64) -> f64 {
    debug_assert!(l <= 3);
    if x < 2.0 {
        let mut double_factorial = 1.0;
        for odd in (3..=2 * l + 1).step_by(2) {
            double_factorial *= odd as f64;
        }
        let half = -0.5 * x * x;
        let mut term = 1.0 / double_factorial;
        let mut total = term;
        for k in 1..=18 {
            term *= half / (k as f64 * (2 * l + 2 * k + 1) as f64);
            total += term;
        }
        return total;
    }
    let (s, c) = x.sin_cos();
    let inverse = 1.0 / x;
    let j = match l {
        0 => s * inverse,
        1 => (s * inverse - c) * inverse,
        2 => ((3.0 * inverse * inverse - 1.0) * s - 3.0 * c * inverse) * inverse,
        _ => {
            let i2 = inverse * inverse;
            ((15.0 * i2 * inverse - 6.0 * inverse) * s - (15.0 * i2 - 1.0) * c) * inverse
        }
    };
    j * inverse.powi(i32::try_from(l).unwrap_or(0))
}

impl Species {
    /// Load the bundled pseudopotential of an element by atomic number.
    ///
    /// # Errors
    /// Refuses an element outside the bundled H–Ar set, and everything
    /// [`Self::from_document`] refuses.
    pub fn bundled(ctx: &Ctx, z: u32) -> Result<Self> {
        let symbol = element::symbol(z)?;
        if !library::SYMBOLS.contains(&symbol) {
            return Err(unsupported(
                format!("no bundled norm-conserving pseudopotential for {symbol}"),
                "the embedded PseudoDojo 0.4 PBE scalar-relativistic set covers H to Ar",
            ));
        }
        let loaded = library::load(ctx, library::COLLECTION, symbol)?;
        Self::from_document(loaded.document())
    }

    /// Load the bundled fully relativistic pseudopotential of an element (the
    /// PseudoDojo 0.4 PBE fully relativistic standard set), whose projectors
    /// carry `j` and whose spin–orbit part [`crate::noncollinear`] applies.
    ///
    /// # Errors
    /// As [`Self::bundled`].
    pub fn bundled_relativistic(ctx: &Ctx, z: u32) -> Result<Self> {
        let symbol = element::symbol(z)?;
        if !library::SYMBOLS.contains(&symbol) {
            return Err(unsupported(
                format!("no bundled fully relativistic pseudopotential for {symbol}"),
                "the embedded PseudoDojo 0.4 PBE fully relativistic set covers H to Ar",
            ));
        }
        let loaded = library::load(ctx, library::FR_COLLECTION, symbol)?;
        Self::from_document(loaded.document())
    }

    /// Load the bundled semicore pseudopotential of an element: PseudoDojo's
    /// semicore input with the `n = 2` shell in valence, for aluminium,
    /// silicon, phosphorus, sulphur and chlorine
    /// ([`library::SEMICORE_COLLECTION`]). It removes the frozen-core error of
    /// the standard potential at roughly twice its cutoff and several times
    /// its band count, so it is passed explicitly, through
    /// [`crate::scf::run_with_species`].
    ///
    /// # Errors
    /// Refuses an element outside the semicore set, and everything
    /// [`Self::from_document`] refuses.
    pub fn bundled_semicore(ctx: &Ctx, z: u32) -> Result<Self> {
        let symbol = element::symbol(z)?;
        let loaded = library::load(ctx, library::SEMICORE_COLLECTION, symbol)?;
        Self::from_document(loaded.document())
    }

    /// Load the bundled refitted-model-core pseudopotential of an element:
    /// PseudoDojo's standard input with only the Teter model-core parameters
    /// changed, fitted to the semicore potential's equation of state
    /// ([`library::REFIT_COLLECTION`], aluminium only). Same cutoff and band
    /// count as [`Self::bundled`]; passed explicitly, through
    /// [`crate::scf::run_with_species`].
    ///
    /// # Errors
    /// Refuses an element outside the refitted set, and everything
    /// [`Self::from_document`] refuses.
    pub fn bundled_refit(ctx: &Ctx, z: u32) -> Result<Self> {
        let symbol = element::symbol(z)?;
        let loaded = library::load(ctx, library::REFIT_COLLECTION, symbol)?;
        Self::from_document(loaded.document())
    }

    /// Load the bundled pseudopotential of element `z` from `collection`.
    ///
    /// # Errors
    /// As [`Self::bundled`], [`Self::bundled_semicore`] and
    /// [`Self::bundled_refit`].
    pub fn selected(ctx: &Ctx, z: u32, collection: Collection) -> Result<Self> {
        match collection {
            Collection::Standard => Self::bundled(ctx, z),
            Collection::Semicore => Self::bundled_semicore(ctx, z),
            Collection::Refit => Self::bundled_refit(ctx, z),
        }
    }

    /// Interpret a verified document.
    ///
    /// # Errors
    /// Refuses PAW, ultrasoft and Coulomb-only data, a pseudo type other than
    /// `NC`, `has_so` without `relativistic="full"` (or the reverse),
    /// projectors with `l > 2`, a fully relativistic projector or orbital
    /// without a `j = l ± ½` label, a coupling matrix that is not symmetric or
    /// that couples different `l` (or, fully relativistic, different `j`), and
    /// a mesh this quadrature cannot integrate (fewer than five points, a
    /// non-increasing radius or a non-positive integration factor).
    #[allow(clippy::too_many_lines)] // One pass over the document: every refusal beside the field it guards.
    pub fn from_document(document: &Document) -> Result<Self> {
        let relativistic = flag(document, "has_so");
        if relativistic != (header(document, "relativistic")? == "full") {
            return Err(unsupported(
                "a pseudopotential whose has_so flag and relativistic attribute disagree",
                "spin–orbit (j-labelled) projectors are read from fully relativistic files only (relativistic=\"full\", has_so=\"T\"); a scalar-relativistic file carries none",
            ));
        }
        for (key, what) in [
            ("is_paw", "projector-augmented-wave datasets"),
            ("is_ultrasoft", "ultrasoft pseudopotentials"),
            ("is_coulomb", "bare Coulomb potentials"),
        ] {
            if flag(document, key) {
                return Err(unsupported(
                    what,
                    "qemicore-pw evaluates norm-conserving pseudopotentials only, scalar-relativistic or fully relativistic",
                ));
            }
        }
        if header(document, "pseudo_type")? != "NC" {
            return Err(unsupported(
                format!("pseudo_type {}", header(document, "pseudo_type")?),
                "only norm-conserving (NC) pseudopotentials are evaluated",
            ));
        }
        let symbol = header(document, "element")?.to_owned();
        let z_valence = number(header(document, "z_valence")?, "z_valence")?;
        if z_valence <= 0.0 {
            return Err(invalid("pseudo", "z_valence must be positive"));
        }
        let r = document
            .payload
            .arrays
            .get("PP_R")
            .ok_or_else(|| invalid("pseudo", "missing array PP_R"))?
            .values
            .clone();
        let n = r.len();
        let rab = array(document, "PP_RAB", n)?;
        if n < 5
            || r[0] < 0.0
            || r.windows(2).any(|w| w[1] <= w[0])
            || rab.iter().any(|&x| x <= 0.0)
        {
            return Err(invalid(
                "pseudo",
                "the radial mesh must have at least five increasing points with positive integration factors",
            ));
        }
        let weights: Vec<f64> = simpson(n).iter().zip(rab).map(|(w, d)| w * d).collect();
        let local = array(document, "PP_LOCAL", n)?;
        let local_short: Vec<f64> = r
            .iter()
            .zip(local)
            .map(|(&x, &v)| x * v + z_valence * (1.0 - erfc(x)))
            .collect();
        let count: usize = header(document, "number_of_proj")?
            .parse()
            .map_err(|_| invalid("pseudo", "number_of_proj is not an integer"))?;
        let mut projectors = Vec::with_capacity(count);
        for index in 1..=count {
            let key = format!("PP_BETA.{index}");
            let l: usize = attribute(document, &key, "angular_momentum")?
                .parse()
                .map_err(|_| invalid("pseudo", "projector angular momentum is not an integer"))?;
            if l > MAX_L {
                return Err(unsupported(
                    format!("projectors with l = {l}"),
                    "qemicore-pw evaluates s, p and d projectors",
                ));
            }
            let two_j = if relativistic {
                Some(label_two_j(
                    document,
                    &format!("PP_RELBETA.{index}"),
                    "lll",
                    "jjj",
                    l,
                )?)
            } else {
                None
            };
            projectors.push(Projector {
                l,
                two_j,
                values: array(document, &key, n)?.to_vec(),
            });
        }
        let raw = if count == 0 {
            Vec::new()
        } else {
            array(document, "PP_DIJ", count * count)?.to_vec()
        };
        for i in 0..count {
            for j in 0..count {
                let d = raw[i * count + j];
                if (d - raw[j * count + i]).abs() > 1e-10 * d.abs().max(1.0) {
                    return Err(invalid("pseudo", "PP_DIJ is not symmetric"));
                }
                if d != 0.0 && projectors[i].l != projectors[j].l {
                    return Err(unsupported(
                        "a coupling matrix between different angular momenta",
                        "the separable operator here is diagonal in l",
                    ));
                }
                if d != 0.0 && projectors[i].two_j != projectors[j].two_j {
                    return Err(unsupported(
                        "a fully relativistic coupling matrix between different j",
                        "the operator here is block diagonal in j = l ± 1/2",
                    ));
                }
            }
        }
        // Spin-independent part w_j D_ij and L·σ coefficient s_j D_ij of a
        // fully relativistic operator (module documentation); D itself otherwise.
        let (coupling, orbit_coupling) = if relativistic {
            let mut scalar = raw.clone();
            let mut orbit = raw;
            for i in 0..count {
                let p = &projectors[i];
                let (w, s) = j_weights(p.l, p.two_j.unwrap_or(1));
                for j in 0..count {
                    scalar[i * count + j] *= w;
                    orbit[i * count + j] *= s;
                }
            }
            (scalar, Some(orbit))
        } else {
            (raw, None)
        };
        let core = if flag(document, "core_correction") {
            Some(array(document, "PP_NLCC", n)?.to_vec())
        } else {
            None
        };
        let core_kinetic = core.as_deref().map(|core| weizsaecker(core, rab));
        let atom = array(document, "PP_RHOATOM", n)?.to_vec();
        let wfc: usize = header(document, "number_of_wfc")?
            .parse()
            .map_err(|_| invalid("pseudo", "number_of_wfc is not an integer"))?;
        let mut orbitals = Vec::with_capacity(wfc);
        for index in 1..=wfc {
            let key = format!("PP_CHI.{index}");
            let l: usize = attribute(document, &key, "l")?
                .parse()
                .map_err(|_| invalid("pseudo", "orbital l is not an integer"))?;
            let two_j = if relativistic {
                Some(label_two_j(
                    document,
                    &format!("PP_RELWFC.{index}"),
                    "lchi",
                    "jchi",
                    l,
                )?)
            } else {
                None
            };
            orbitals.push(Orbital {
                l,
                two_j,
                label: attribute(document, &key, "label")?,
                occupation: number(&attribute(document, &key, "occupation")?, "occupation")?,
                energy: 0.5
                    * number(
                        &attribute(document, &key, "pseudo_energy")?,
                        "pseudo_energy",
                    )?,
                values: array(document, &key, n)?.to_vec(),
            });
        }
        let atom_energy = document
            .payload
            .header
            .get("total_psenergy")
            .and_then(|v| number(v.trim(), "total_psenergy").ok())
            .map(|rydberg| 0.5 * rydberg);
        Ok(Self {
            symbol,
            z_valence,
            functional: header(document, "functional")?.to_owned(),
            cutoff_hints: document
                .payload
                .provenance
                .validation
                .as_ref()
                .map(|v| v.cutoff_hints_ha),
            atom_energy,
            r,
            weights,
            local_short,
            projectors,
            coupling,
            orbit_coupling,
            core,
            core_kinetic,
            atom,
            orbitals,
        })
    }

    /// The projector channels, in file order.
    #[must_use]
    pub fn projectors(&self) -> &[Projector] {
        &self.projectors
    }

    /// Coupling `D_ij` in Hartree between projector channels `i` and `j`; for
    /// fully relativistic data the spin-independent part `w_j D_ij` (module
    /// documentation), the exact `j`-average of the operator.
    #[must_use]
    pub fn coupling(&self, i: usize, j: usize) -> f64 {
        self.coupling[i * self.projectors.len() + j]
    }

    /// The `L·σ` coefficient `s_j D_ij` in Hartree between projector channels
    /// `i` and `j` of fully relativistic data; zero for scalar-relativistic
    /// data.
    #[must_use]
    pub fn spin_orbit_coupling(&self, i: usize, j: usize) -> f64 {
        self.orbit_coupling
            .as_ref()
            .map_or(0.0, |c| c[i * self.projectors.len() + j])
    }

    /// Whether the data is fully relativistic: projectors labelled by `j`, and
    /// a spin–orbit part [`crate::noncollinear`] can apply.
    #[must_use]
    pub fn fully_relativistic(&self) -> bool {
        self.orbit_coupling.is_some()
    }

    /// Whether the file carries a nonlinear core correction.
    #[must_use]
    pub fn has_core(&self) -> bool {
        self.core.is_some()
    }

    /// Pseudo-atomic orbitals of the generating configuration.
    #[must_use]
    pub fn orbitals(&self) -> &[Orbital] {
        &self.orbitals
    }

    fn radial(&self, f: &[f64], power: i32, l: usize, q: f64) -> f64 {
        let mut total = 0.0;
        for ((&r, &w), &value) in self.r.iter().zip(&self.weights).zip(f) {
            total += w * value * r.powi(power) * phi(l, q * r);
        }
        total
    }

    /// `ṽ(G)` in Hartree·Bohr³ for `G > 0`.
    #[must_use]
    pub fn local_form(&self, g: f64) -> f64 {
        4.0 * PI * self.radial(&self.local_short, 1, 0, g)
            - 4.0 * PI * self.z_valence * (-0.25 * g * g).exp() / (g * g)
    }

    /// `dṽ/dG` for `G > 0`.
    #[must_use]
    pub fn local_form_derivative(&self, g: f64) -> f64 {
        -4.0 * PI * g * self.radial(&self.local_short, 3, 1, g)
            + 4.0 * PI * self.z_valence * (-0.25 * g * g).exp() * (0.5 / g + 2.0 / (g * g * g))
    }

    /// The `G = 0` limit of the non-Coulomb local potential, `α`, in Hartree·Bohr³.
    #[must_use]
    pub fn alpha(&self) -> f64 {
        4.0 * PI * (self.radial(&self.local_short, 1, 0, 0.0) + 0.25 * self.z_valence)
    }

    /// `g_i(q) = F_i(q)/q^l` for projector channel `i`.
    #[must_use]
    pub fn projector_form(&self, i: usize, q: f64) -> f64 {
        let p = &self.projectors[i];
        self.radial(&p.values, i32::try_from(p.l).unwrap_or(0) + 1, p.l, q)
    }

    /// `dg_i/dq`.
    #[must_use]
    pub fn projector_form_derivative(&self, i: usize, q: f64) -> f64 {
        let p = &self.projectors[i];
        -q * self.radial(&p.values, i32::try_from(p.l).unwrap_or(0) + 3, p.l + 1, q)
    }

    /// `ρ̃_core(G)` in electrons; zero without a core correction.
    #[must_use]
    pub fn core_form(&self, g: f64) -> f64 {
        self.core
            .as_ref()
            .map_or(0.0, |core| 4.0 * PI * self.radial(core, 2, 0, g))
    }

    /// `dρ̃_core/dG`.
    #[must_use]
    pub fn core_form_derivative(&self, g: f64) -> f64 {
        self.core
            .as_ref()
            .map_or(0.0, |core| -4.0 * PI * g * self.radial(core, 4, 1, g))
    }

    /// `t̃_core(G)` in Hartree: the transform of the von Weizsäcker
    /// kinetic-energy density of the model core density; zero without a core
    /// correction.
    #[must_use]
    pub fn core_kinetic_form(&self, g: f64) -> f64 {
        self.core_kinetic
            .as_ref()
            .map_or(0.0, |t| 4.0 * PI * self.radial(t, 2, 0, g))
    }

    /// `dt̃_core/dG`.
    #[must_use]
    pub fn core_kinetic_form_derivative(&self, g: f64) -> f64 {
        self.core_kinetic
            .as_ref()
            .map_or(0.0, |t| -4.0 * PI * g * self.radial(t, 4, 1, g))
    }

    /// `ρ̃_atom(G)` in electrons: the transform of the atomic valence density.
    #[must_use]
    pub fn atom_form(&self, g: f64) -> f64 {
        self.radial(&self.atom, 0, 0, g)
    }

    /// `∫ r χ_i(r) r^{l+1} φ_l(qr) dr` for pseudo-atomic orbital `i`, the
    /// radial factor of its plane-wave projection.
    #[must_use]
    pub fn orbital_form(&self, i: usize, q: f64) -> f64 {
        let o = &self.orbitals[i];
        self.radial(&o.values, i32::try_from(o.l).unwrap_or(0) + 1, o.l, q)
    }

    /// Radial mesh in Bohr.
    #[must_use]
    pub fn mesh(&self) -> &[f64] {
        &self.r
    }

    /// Quadrature weights (Simpson × `PP_RAB`) on the radial mesh.
    #[must_use]
    pub fn quadrature(&self) -> &[f64] {
        &self.weights
    }

    /// Samples `r β_i(r)` of projector channel `i`.
    #[must_use]
    pub fn projector_samples(&self, i: usize) -> &[f64] {
        &self.projectors[i].values
    }
}

/// Real solid harmonics `R_lm(q) = q^l Y_lm(q̂)` for `l ≤ 2`, in the fixed order
/// `m = 0..2l` used for the projector index, with their Cartesian gradients.
#[must_use]
pub fn solid_harmonics(l: usize, q: [f64; 3]) -> Vec<(f64, [f64; 3])> {
    let [x, y, z] = q;
    match l {
        0 => vec![(0.5 / PI.sqrt(), [0.0; 3])],
        1 => {
            let c = (3.0 / (4.0 * PI)).sqrt();
            vec![
                (c * x, [c, 0.0, 0.0]),
                (c * y, [0.0, c, 0.0]),
                (c * z, [0.0, 0.0, c]),
            ]
        }
        _ => {
            let a = (15.0 / (4.0 * PI)).sqrt();
            let b = (5.0 / (16.0 * PI)).sqrt();
            let c = (15.0 / (16.0 * PI)).sqrt();
            vec![
                (a * x * y, [a * y, a * x, 0.0]),
                (a * y * z, [0.0, a * z, a * y]),
                (
                    b * (2.0 * z * z - x * x - y * y),
                    [-2.0 * b * x, -2.0 * b * y, 4.0 * b * z],
                ),
                (a * x * z, [a * z, 0.0, a * x]),
                (c * (x * x - y * y), [2.0 * c * x, -2.0 * c * y, 0.0]),
            ]
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::needless_range_loop,
        reason = "tests compare exact values and index small fixed tables"
    )]
    use super::*;

    #[test]
    fn phi_series_and_closed_forms_agree_and_obey_the_bessel_recurrence() {
        for l in 0..=3 {
            // Either branch at the switch point.
            let below = phi(l, 2.0 - 1e-12);
            let above = phi(l, 2.0 + 1e-12);
            assert!(
                (below - above).abs() < 1e-11 * below.abs().max(1e-3),
                "l={l}"
            );
        }
        // j_{l+1}(x) = (2l+1) j_l(x)/x − j_{l−1}(x), written for φ.
        for &x in &[0.05, 0.7, 1.9, 2.3, 9.0, 31.0_f64] {
            for l in 1..=2 {
                let lhs = phi(l + 1, x) * x.powi(l as i32 + 1);
                let rhs = (2 * l + 1) as f64 * phi(l, x) * x.powi(l as i32 - 1)
                    - phi(l - 1, x) * x.powi(l as i32 - 1);
                assert!((lhs - rhs).abs() < 1e-12, "l={l} x={x}: {lhs} vs {rhs}");
            }
            assert!((phi(0, x) - x.sin() / x).abs() < 1e-15);
        }
    }

    #[test]
    fn simpson_weights_integrate_cubics_exactly_for_either_parity() {
        for n in [5_usize, 6, 11, 12, 37, 38] {
            let w = simpson(n);
            let h = 1.0 / (n - 1) as f64;
            let integral: f64 = (0..n)
                .map(|i| {
                    let x = i as f64 * h;
                    w[i] * h * (x * x * x - 2.0 * x + 1.0)
                })
                .sum();
            assert!((integral - 0.25).abs() < 1e-14, "n={n}: {integral}");
        }
    }

    #[test]
    fn solid_harmonics_satisfy_the_addition_theorem_and_their_gradients() {
        let a = [0.3, -1.1, 0.7];
        let b = [-0.9, 0.2, 1.4];
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let cosine = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (norm(a) * norm(b));
        let legendre = [1.0, cosine, 0.5 * (3.0 * cosine * cosine - 1.0)];
        for l in 0..=2 {
            let ya = solid_harmonics(l, a);
            let yb = solid_harmonics(l, b);
            assert_eq!(ya.len(), 2 * l + 1);
            let sum: f64 = ya.iter().zip(&yb).map(|(p, q)| p.0 * q.0).sum();
            let expected =
                (2 * l + 1) as f64 / (4.0 * PI) * legendre[l] * (norm(a) * norm(b)).powi(l as i32);
            assert!((sum - expected).abs() < 1e-13, "l={l}");
            for m in 0..ya.len() {
                for axis in 0..3 {
                    let mut plus = a;
                    let mut minus = a;
                    plus[axis] += 1e-5;
                    minus[axis] -= 1e-5;
                    let numeric =
                        (solid_harmonics(l, plus)[m].0 - solid_harmonics(l, minus)[m].0) / 2e-5;
                    assert!((numeric - ya[m].1[axis]).abs() < 1e-9);
                }
            }
        }
    }
}
