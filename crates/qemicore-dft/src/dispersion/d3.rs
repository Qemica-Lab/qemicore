//! DFT-D3 with Becke–Johnson (rational) damping: energy and nuclear gradient.
//!
//! ```text
//! E = E⁽²⁾ + E⁽³⁾
//! E⁽²⁾ = −Σ_{A<B} C₆ᴬᴮ [ s₆ / (r⁶ + R₀⁶) + s₈ Q / (r⁸ + R₀⁸) ]
//! Q = C₈ᴬᴮ/C₆ᴬᴮ = 3 qᴬ qᴮ,   qᴬ = √(½ · ⟨r⁴⟩/⟨r²⟩ᴬ · √Zᴬ)
//! R₀ = a₁ √Q + a₂
//! CNᴬ = Σ_{B≠A} 1 / (1 + exp(−k₁ (Rᴬ_cov + Rᴮ_cov) / r_AB + k₁)),   k₁ = 16
//! C₆ᴬᴮ = Σ_{ab} Lᴬ_a Lᴮ_b C₆ʳᵉᶠ(A_a, B_b),
//! Lᴬ_a = exp(−k₃ (CNᴬ − CNᴬ_a)²) / Σ_c exp(−k₃ (CNᴬ − CNᴬ_c)²),   k₃ = 4
//! E⁽³⁾ = Σ_{A<B<C} s₉ √(C₆ᴬᴮ C₆ᴬᶜ C₆ᴮᶜ) (3 cos α cos β cos γ + 1) / (r_AB r_AC r_BC)³
//!        × 1 / (1 + 6 (R̄₀ / r̄)^(alp+2)),
//! R̄₀³ = Π (4/3 R_vdW),   r̄³ = r_AB r_AC r_BC
//! ```
//!
//! in Hartree atomic units, `R_cov` being 4/3 of the Pyykkö–Atsumi covalent
//! radius. This is the model of Grimme, Antony, Ehrlich and Krieg (2010) with
//! the rational damping of Grimme, Ehrlich and Goerigk (2011), in the form
//! the simple-dftd3 library evaluates it for a finite system: every
//! constant here (`k₁ = 16`, `k₃ = 4`, the `4/3` on the three-body radii and
//! the `alp + 2` exponent, the real-space cutoffs of 40, 60 and 40 Bohr,
//! the treatment of a reference weight that underflows) was read from that
//! library's v1.6.0 sources, and the tests reproduce its own tabulated
//! energies and gradient to a relative `4e-7`. Radii tabulated in Ångström
//! are converted with CODATA 2018 here and in mctc-lib v0.6.1, which derives
//! its factor from the CODATA 2018 constants (`src/mctc/io/convert.f90`
//! lines 26–35); the two agree to `3e-12`. The residual against simple-dftd3's
//! older reference files behaves like a length rescaling by `2.2e-7` and its
//! cause was not established; the same conversion reproduces dftd4's newer
//! reference files to `4e-14` (see [`super::d4`]). The data come from
//! `data/dispersion/` through [`super::data`].
//!
//! # The three-body term is off unless asked for
//!
//! The Becke–Johnson rows of the curated functionals were fitted as two-body
//! corrections. simple-dftd3 is of two minds: the `[default.parameter] d3.bj`
//! row of its `parameters.toml`, which its Python interface reads, has
//! `s9 = 1`, while its Fortran parameter type and command line default to
//! `s9 = 0`. This module does not switch the Axilrod–Teller–Muto term on. [`Parameters::for_functional`] gives `s9 = 0`, and
//! [`Parameters::with_three_body`] takes the upstream default `s9` from the
//! vendored file. A caller comparing against an upstream default run must
//! therefore ask for it.
//!
//! # Rows and explicit parameters
//!
//! [`Parameters::for_functional`] resolves the six curated rows and the
//! names of [`EXTENDED`] (more functionals, and double hybrids with their
//! own `s6`). [`DampingOverride`] carries explicit `s6`, `s8`, `a1`, `a2`
//! and `s9`; [`Parameters::resolve`] combines the two, so a functional
//! without a row can be corrected and a row can be adjusted. The energy,
//! the gradient and the Hessian all take the resulting [`Parameters`], so
//! an override reaches each of them.
//!
//! # Cutoffs and continuity
//!
//! Pairs beyond the cutoffs are dropped outright, as upstream does with its
//! default zero-width switching. For molecules smaller than the cutoffs this
//! changes nothing; beyond them the energy has jumps of order `C₆/r⁶` at
//! 60 Bohr (`1e-10` to `1e-9` Hartree for a first-row pair), and the
//! gradient does not see them.
//!
//! # Cost, and the ceiling
//!
//! Serial: `O(N²)` for the coordination numbers, `C₆` and two-body terms and
//! `O(N³)` for the three-body term, with `O(N²)` storage for the `C₆` matrix
//! and its derivative. There is no thread parallelism, so the result is the
//! same bits on any thread count. [`MAX_ATOMS`] is the enforced ceiling;
//! [`workspace_bytes`] is admitted against the context's memory budget
//! before anything is allocated.

use super::data::{self, MAX_REFERENCES, Reference};
use qemicore_common::{QError, Result, ctx::Ctx, units::BOHR_PER_ANGSTROM};
use qemicore_mol::Atom;
use qemicore_tensor::workspace::Reservation;

/// The most atoms one call accepts.
pub const MAX_ATOMS: usize = 1000;

/// Steepness of the coordination-number counting function
/// (`default_kcn`, simple-dftd3 `src/dftd3/ncoord.f90`).
const KCN: f64 = 16.0;

/// Width of the Gaussian reference weights (`wf_default`,
/// simple-dftd3 `src/dftd3/model.f90`).
const WEIGHT: f64 = 4.0;

/// Scale on the three-body van der Waals radii (`rs9`,
/// simple-dftd3 `src/dftd3/damping/rational.f90`).
const RS9: f64 = 4.0 / 3.0;

/// Scale from the tabulated covalent radius to the D3 one
/// (`covalent_rad_d3`, dftd4 `src/dftd4/data/covrad.f90`).
const COVALENT_SCALE: f64 = 4.0 / 3.0;

/// Pairs closer than this (Bohr) are refused as coincident atoms.
const COINCIDENT: f64 = 1e-6;

/// Real-space cutoffs in Bohr.
///
/// The defaults are simple-dftd3's (`cn_default`, `disp2_default`,
/// `disp3_default` in `src/dftd3/cutoff.f90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cutoffs {
    /// Coordination-number pairs.
    pub coordination: f64,
    /// Two-body dispersion pairs.
    pub two_body: f64,
    /// Every pair of a three-body triple.
    pub three_body: f64,
}

impl Default for Cutoffs {
    fn default() -> Self {
        Self {
            coordination: 40.0,
            two_body: 60.0,
            three_body: 40.0,
        }
    }
}

/// Becke–Johnson damping parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Parameters {
    /// What the row is, for provenance: an upstream key or `"custom"`.
    pub label: String,
    /// `C₆` scale.
    pub s6: f64,
    /// `C₈` scale.
    pub s8: f64,
    /// Rational damping `a1` (dimensionless).
    pub a1: f64,
    /// Rational damping `a2` (Bohr).
    pub a2: f64,
    /// Three-body scale; zero switches the term off.
    pub s9: f64,
    /// The zero-damping exponent; the three-body damping uses `alp + 2`.
    pub alp: f64,
}

/// The curated functional names this module accepts, upper-cased, with the
/// upstream key each maps to. `B3LYP-VWN5` is the crate's own B3LYP;
/// simple-dftd3 uses one D3(BJ) row for every B3LYP variant. `HF` is
/// Hartree–Fock, which Grimme, Ehrlich and Goerigk (2011) fitted a row for
/// alongside the functionals (simple-dftd3 `[parameter.hf]`).
const CURATED: [(&str, &str); 9] = [
    ("PBE", "pbe"),
    ("PBE0", "pbe0"),
    ("B3LYP", "b3lyp"),
    ("B3LYP-VWN5", "b3lyp"),
    ("B3LYP-G", "b3lyp"),
    ("B3LYPG", "b3lyp"),
    ("BLYP", "blyp"),
    ("SCAN", "scan"),
    ("HF", "hf"),
];

/// What a refusal of an unlisted name says has a curated row, for D3(BJ)
/// and D4 alike: both curated tables carry the same six methods. The
/// refusal goes on to list the model's extended rows.
pub const ROWS_HINT: &str = "vendored rows exist for PBE, PBE0, B3LYP, BLYP, SCAN and \
    Hartree-Fock (HF); a local functional such as SVWN has no published D3(BJ) or D4 row. \
    Pass custom Parameters otherwise";

/// The names resolved through the extended D3(BJ) table
/// (`data/dispersion/d3bj-parameters-extended.txt`), upper-cased with `ω`
/// written `W`, with the upstream key each maps to.
///
/// `WB97X-D3BJ`, `WB97M-D3BJ` and `B97M-D3BJ` are the D3(BJ) refits of the
/// VV10 functionals — their semilocal part with VV10 removed — and are only
/// reachable under those names: a bare `wB97X` is ambiguous between the
/// 2008 functional and the ωB97X-V reparametrisation and is refused. A
/// double-hybrid row belongs to one definition of the functional
/// ([`crate::functional::double_hybrid`]): `DSD-BLYP` and `DSD-PBEP86` are
/// the 2013 forms of Kozuch and Martin, `REVDSD-*`/`REVDOD-*` the D3(BJ)
/// refits of Santra, Sylvetsky and Martin (2019), which differ from their
/// D4 refits in every mixing coefficient.
pub const EXTENDED: [(&str, &str); 21] = [
    ("BP86", "bp"),
    ("REVPBE", "revpbe"),
    ("REVPBE0", "revpbe0"),
    ("REVPBE38", "revpbe38"),
    ("TPSS", "tpss"),
    ("TPSSH", "tpssh"),
    ("TPSS0", "tpss0"),
    ("R2SCAN", "r2scan"),
    ("R2SCANH", "r2scanh"),
    ("R2SCAN0", "r2scan0"),
    ("R2SCAN50", "r2scan50"),
    ("WB97X-D3BJ", "wb97x"),
    ("WB97M-D3BJ", "wb97m"),
    ("B97M-D3BJ", "b97m"),
    ("B2PLYP", "b2plyp"),
    ("DSD-BLYP", "dsdblyp_2013"),
    ("DSD-PBEP86", "dsdpbep86"),
    ("REVDSD-BLYP", "revdsdblyp"),
    ("REVDSD-PBEP86", "revdsdpbep86"),
    ("REVDOD-BLYP", "revdodblyp"),
    ("REVDOD-PBEP86", "revdodpbep86"),
];

/// A functional name as the row lookups compare it: trimmed, upper-cased,
/// `ω` written `W` and `D3(BJ)` written `D3BJ`.
pub(super) fn normalised(name: &str) -> String {
    name.trim()
        .to_uppercase()
        .replace('Ω', "W")
        .replace("D3(BJ)", "D3BJ")
}

/// The functionals whose own nonlocal (VV10) correlation rules out an added
/// dispersion correction, besides ωB97M-V, which each lookup names itself.
pub(super) const CARRIES_VV10: [(&str, &str); 2] = [("WB97X-V", "wB97X-V"), ("B97M-V", "B97M-V")];

/// The key of `upper` in an extended name table. A name may carry the
/// model's own suffix (`REVDSD-PBEP86-D3BJ` for D3(BJ), `REVDSD-PBEP86-D4`
/// for D4); the other model's suffix never resolves, because for the
/// refitted double hybrids it names a different functional.
pub(super) fn extended_key(
    table: &[(&'static str, &'static str)],
    upper: &str,
    suffix: &str,
) -> Option<&'static str> {
    let find = |n: &str| table.iter().find(|(name, _)| *name == n).map(|(_, k)| *k);
    find(upper).or_else(|| upper.strip_suffix(suffix).and_then(find))
}

/// The refusal of a name with no row, naming what does have one.
pub(super) fn no_row(model: &str, name: &str, table: &[(&str, &str)]) -> QError {
    let names: Vec<&str> = table.iter().map(|(n, _)| *n).collect();
    QError::Unsupported {
        what: format!("{model} parameters for functional `{name}`"),
        hint: Some(format!(
            "{ROWS_HINT}. Further vendored {model} rows: {}. A DampingOverride with s6, s8, a1 \
             and a2 serves any other functional",
            names.join(", ")
        )),
    }
}

/// Explicit damping parameters, given in place of a vendored row or on top
/// of one.
///
/// Every field is optional. With `s6`, `s8`, `a1` and `a2` all given the
/// override is complete and needs no row: [`Parameters::resolve`] (D3(BJ))
/// and [`super::d4::resolve_parameters`] (D4) build the parameters from it
/// alone, so a functional without a vendored row can be corrected. With
/// fewer, the given values replace those of the functional's row, which
/// must exist. `s9` scales the three-body term; left out, it is the row's
/// (or, for a complete override, the model's default: `0` for D3(BJ), the
/// vendored `1` for D4). The zero-damping exponent `alp` is part of the
/// model and is not overridable here.
///
/// Units as [`Parameters`]: `a2` in Bohr, the rest dimensionless.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DampingOverride {
    /// `C₆` scale.
    pub s6: Option<f64>,
    /// `C₈` scale.
    pub s8: Option<f64>,
    /// Rational damping `a1` (dimensionless).
    pub a1: Option<f64>,
    /// Rational damping `a2` (Bohr).
    pub a2: Option<f64>,
    /// Three-body scale; zero switches the term off.
    pub s9: Option<f64>,
}

impl DampingOverride {
    /// A complete override: all four two-body parameters and `s9`.
    #[must_use]
    pub const fn complete(s6: f64, s8: f64, a1: f64, a2: f64, s9: f64) -> Self {
        Self {
            s6: Some(s6),
            s8: Some(s8),
            a1: Some(a1),
            a2: Some(a2),
            s9: Some(s9),
        }
    }

    /// Whether nothing is overridden.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.s6.is_none()
            && self.s8.is_none()
            && self.a1.is_none()
            && self.a2.is_none()
            && self.s9.is_none()
    }

    /// Whether `s6`, `s8`, `a1` and `a2` are all given, so that no vendored
    /// row is needed.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.s6.is_some() && self.s8.is_some() && self.a1.is_some() && self.a2.is_some()
    }

    fn fields(&self) -> [(&'static str, Option<f64>); 5] {
        [
            ("s6", self.s6),
            ("s8", self.s8),
            ("a1", self.a1),
            ("a2", self.a2),
            ("s9", self.s9),
        ]
    }

    /// The given values laid over `base`. An empty override returns `base`
    /// unchanged, label included; otherwise the label gains `+override`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a value that is not finite.
    pub fn apply(&self, mut base: Parameters) -> Result<Parameters> {
        self.check("d3")?;
        if self.is_empty() {
            return Ok(base);
        }
        base.label = format!("{}+override", base.label);
        base.s6 = self.s6.unwrap_or(base.s6);
        base.s8 = self.s8.unwrap_or(base.s8);
        base.a1 = self.a1.unwrap_or(base.a1);
        base.a2 = self.a2.unwrap_or(base.a2);
        base.s9 = self.s9.unwrap_or(base.s9);
        Ok(base)
    }

    fn check(&self, model: &str) -> Result<()> {
        for (name, value) in self.fields() {
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(QError::InvalidInput {
                    field: format!("dispersion.{model}.damping.{name}"),
                    message: "must be finite".into(),
                });
            }
        }
        Ok(())
    }

    /// The parameters of a request that may name a functional, override
    /// damping values, or both; shared by D3(BJ) and D4.
    ///
    /// `default_s9` and `alp` are the model's; `lookup` is its row lookup.
    pub(super) fn resolve(
        &self,
        model: &str,
        functional: Option<&str>,
        lookup: fn(&str) -> Result<Parameters>,
        default_s9: f64,
        alp: f64,
    ) -> Result<Parameters> {
        self.check(model)?;
        if let (Some(s6), Some(s8), Some(a1), Some(a2)) = (self.s6, self.s8, self.a1, self.a2) {
            return Ok(Parameters {
                label: "custom".into(),
                s6,
                s8,
                a1,
                a2,
                s9: self.s9.unwrap_or(default_s9),
                alp,
            });
        }
        let missing: Vec<&str> = self
            .fields()
            .iter()
            .take(4)
            .filter(|(_, v)| v.is_none())
            .map(|(n, _)| *n)
            .collect();
        let Some(functional) = functional else {
            return Err(QError::InvalidInput {
                field: format!("dispersion.{model}.damping"),
                message: format!(
                    "no functional row is named, so s6, s8, a1 and a2 must all be given; \
                     missing {}",
                    missing.join(", ")
                ),
            });
        };
        let base = match lookup(functional) {
            Err(QError::Unsupported { what, hint }) if !self.is_empty() => {
                return Err(QError::Unsupported {
                    what,
                    hint: Some(format!(
                        "the override leaves {} to a vendored row and there is none: {}",
                        missing.join(", "),
                        hint.unwrap_or_default()
                    )),
                });
            }
            other => other?,
        };
        self.apply(base)
    }
}

impl Parameters {
    /// The D3(BJ) parameters of a request: the vendored row of `functional`
    /// ([`Parameters::for_functional`], two-body), the explicit `damping`
    /// values, or the row with some values replaced. See [`DampingOverride`].
    ///
    /// With an empty override this is `for_functional` exactly. A complete
    /// override ignores `functional` (the label is `custom`) and has
    /// `s9 = 0` unless it says otherwise, as the vendored rows do.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite value, or for an incomplete
    /// override without a functional; [`QError::Unsupported`] when the
    /// functional has no row and the override does not supply `s6`, `s8`,
    /// `a1` and `a2`; [`QError::Internal`] if the embedded table is damaged.
    pub fn resolve(functional: Option<&str>, damping: &DampingOverride) -> Result<Self> {
        let alp = data::bj_table()?.alp;
        damping.resolve("d3", functional, Self::for_functional, 0.0, alp)
    }

    /// The vendored D3(BJ) row of a functional, two-body only.
    ///
    /// Accepts the curated `PBE`, `PBE0`, `B3LYP` (or the crate's
    /// `B3LYP-VWN5`, `B3LYP-G`), `BLYP`, `SCAN` and `HF` (Hartree–Fock) and
    /// the names of [`EXTENDED`], case-insensitively, each optionally
    /// followed by `-D3BJ` or `-D3(BJ)`. A double-hybrid row carries its own
    /// `s6`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for ωB97M-V, ωB97X-V and B97M-V, which already
    /// carry nonlocal correlation (VV10) and have no D3(BJ) row — the
    /// upstream `wb97m` row belongs to ωB97M-D3(BJ), a different functional,
    /// reachable as `WB97M-D3BJ` — and for any other name.
    /// [`QError::Internal`] if the embedded table is damaged.
    pub fn for_functional(name: &str) -> Result<Self> {
        let upper = normalised(name);
        if upper == "WB97M-V" || upper == "ΩB97M-V" {
            return Err(QError::Unsupported {
                what: "D3(BJ) for wB97M-V".into(),
                hint: Some(
                    "wB97M-V includes VV10 nonlocal correlation; adding D3 would count dispersion twice"
                        .into(),
                ),
            });
        }
        if let Some((_, shown)) = CARRIES_VV10.iter().find(|(n, _)| *n == upper) {
            return Err(QError::Unsupported {
                what: format!("D3(BJ) for {shown}"),
                hint: Some(format!(
                    "{shown} includes VV10 nonlocal correlation; adding D3 would count dispersion twice"
                )),
            });
        }
        let curated = |n: &str| CURATED.iter().find(|(c, _)| *c == n).map(|(_, k)| *k);
        let Some(key) = curated(&upper).or_else(|| upper.strip_suffix("-D3BJ").and_then(curated))
        else {
            let Some(key) = extended_key(&EXTENDED, &upper, "-D3BJ") else {
                return Err(no_row("D3(BJ)", name, &EXTENDED));
            };
            let table = data::bj_extended_table()?;
            let row = table.row(key).ok_or_else(|| QError::Internal {
                location: "qemicore_dft::dispersion::d3".into(),
                message: format!("vendored extended D3(BJ) table lacks the `{key}` row"),
            })?;
            return Ok(Self {
                label: key.to_owned(),
                s6: row.s6.unwrap_or(table.s6),
                s8: row.s8,
                a1: row.a1,
                a2: row.a2,
                s9: 0.0,
                alp: table.alp,
            });
        };
        let table = data::bj_table()?;
        let row = table
            .rows
            .iter()
            .find(|r| r.key == key)
            .ok_or_else(|| QError::Internal {
                location: "qemicore_dft::dispersion::d3".into(),
                message: format!("vendored D3(BJ) table lacks the `{key}` row"),
            })?;
        Ok(Self {
            label: key.to_owned(),
            s6: table.s6,
            s8: row.s8,
            a1: row.a1,
            a2: row.a2,
            s9: 0.0,
            alp: table.alp,
        })
    }

    /// The same row with the three-body term at the upstream default `s9`.
    ///
    /// # Errors
    /// [`QError::Internal`] if the embedded table is damaged.
    pub fn with_three_body(mut self) -> Result<Self> {
        self.s9 = data::bj_table()?.s9;
        Ok(self)
    }

    pub(super) fn validate(&self) -> Result<()> {
        let fields = [
            ("s6", self.s6),
            ("s8", self.s8),
            ("a1", self.a1),
            ("a2", self.a2),
            ("s9", self.s9),
            ("alp", self.alp),
        ];
        for (name, value) in fields {
            if !value.is_finite() {
                return Err(invalid(&format!("parameters.{name}"), "must be finite"));
            }
        }
        if self.alp <= 0.0 {
            return Err(invalid("parameters.alp", "must be positive"));
        }
        Ok(())
    }
}

/// What to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Derivatives {
    /// Energy only.
    Energy,
    /// Energy and the analytic nuclear gradient.
    Gradient,
}

/// A D3(BJ) result.
#[derive(Debug, Clone, PartialEq)]
pub struct Dispersion {
    /// Total dispersion energy, Hartree.
    pub energy: f64,
    /// The two-body part, Hartree.
    pub two_body: f64,
    /// The three-body part, Hartree (exactly zero when `s9 = 0`).
    pub three_body: f64,
    /// The coordination number of each atom.
    pub coordination_numbers: Vec<f64>,
    /// `∂E/∂R` per atom in Hartree/Bohr, when requested.
    pub gradient: Option<Vec<[f64; 3]>>,
    /// Atomic partial charges the model used (D4's EEQ charges); `None` for
    /// D3, which has none.
    pub charges: Option<Vec<f64>>,
}

impl Dispersion {
    /// The corrected total energy: `scf_energy + energy`, one addition.
    ///
    /// Dispersion is density-independent and has no Fock contribution, so
    /// the corrected energy of a converged SCF is exactly this sum.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite SCF energy.
    pub fn add_to_energy(&self, scf_energy: f64) -> Result<f64> {
        if !scf_energy.is_finite() {
            return Err(invalid("scf_energy", "must be finite"));
        }
        Ok(scf_energy + self.energy)
    }

    /// The corrected gradient: the SCF gradient plus this one, component by
    /// component.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when no gradient was computed, the atom
    /// counts differ, or an SCF component is not finite.
    pub fn add_to_gradient(&self, scf_gradient: &[[f64; 3]]) -> Result<Vec<[f64; 3]>> {
        let Some(own) = &self.gradient else {
            return Err(invalid(
                "dispersion.gradient",
                "the dispersion was computed without its gradient",
            ));
        };
        if own.len() != scf_gradient.len() {
            return Err(invalid(
                "scf_gradient",
                &format!(
                    "{} atoms against the dispersion's {}",
                    scf_gradient.len(),
                    own.len()
                ),
            ));
        }
        if scf_gradient.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("scf_gradient", "must be finite"));
        }
        Ok(own
            .iter()
            .zip(scf_gradient)
            .map(|(d, s)| [s[0] + d[0], s[1] + d[1], s[2] + d[2]])
            .collect())
    }
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("dispersion.d3.{field}"),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "dispersion.d3".into(),
        message: message.into(),
    }
}

/// Bytes the call holds beyond its inputs: the `C₆` matrix, its derivative
/// with respect to the coordination numbers when the gradient is requested,
/// and per-atom vectors.
///
/// # Errors
/// [`QError::InvalidInput`] for zero atoms or more than [`MAX_ATOMS`].
pub fn workspace_bytes(atoms: usize, derivatives: Derivatives) -> Result<u64> {
    if atoms == 0 || atoms > MAX_ATOMS {
        return Err(invalid(
            "atoms",
            &format!("{atoms} atoms; the D3 ceiling is 1..={MAX_ATOMS}"),
        ));
    }
    let n = atoms as u64;
    let matrices: u64 = match derivatives {
        Derivatives::Energy => 1,
        Derivatives::Gradient => 2,
    };
    // Per atom: position, species data (3), CN, dE/dCN, weights and their
    // derivatives (2 × MAX_REFERENCES), gradient (3).
    let per_atom = 3 + 3 + 1 + 1 + 2 * MAX_REFERENCES as u64 + 3;
    Ok(8 * (matrices * n * n + per_atom * n))
}

/// Per-atom data resolved from the table.
pub(super) struct Species {
    pub(super) z: usize,
    /// D3 covalent radius, Bohr.
    pub(super) rcov: f64,
    /// `√(½ ⟨r⁴⟩/⟨r²⟩ √Z)`.
    pub(super) q: f64,
}

pub(super) fn validate(
    ctx: &Ctx,
    atoms: &[Atom],
    parameters: &Parameters,
    cutoffs: Cutoffs,
    supported: fn(u32) -> Result<()>,
) -> Result<()> {
    parameters.validate()?;
    for (name, value) in [
        ("cutoffs.coordination", cutoffs.coordination),
        ("cutoffs.two_body", cutoffs.two_body),
        ("cutoffs.three_body", cutoffs.three_body),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(name, "must be positive and finite"));
        }
    }
    for (i, atom) in atoms.iter().enumerate() {
        supported(atom.z)?;
        let p = &atom.position;
        if ![p.x, p.y, p.z].iter().all(|c| c.is_finite()) {
            return Err(invalid(
                "atoms",
                &format!("atom {i} has a non-finite coordinate"),
            ));
        }
    }
    for i in 0..atoms.len() {
        ctx.check_cancelled()?;
        for j in 0..i {
            if distance2(atoms, i, j).sqrt() < COINCIDENT {
                return Err(invalid(
                    "atoms",
                    &format!("atoms {j} and {i} coincide (closer than {COINCIDENT} Bohr)"),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn difference(atoms: &[Atom], i: usize, j: usize) -> [f64; 3] {
    let a = &atoms[i].position;
    let b = &atoms[j].position;
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

pub(super) fn distance2(atoms: &[Atom], i: usize, j: usize) -> f64 {
    let d = difference(atoms, i, j);
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// The D3(BJ) dispersion energy, and its gradient when asked, of a set of
/// atoms at fixed positions (Bohr).
///
/// Charge and spin play no part in D3, so this takes the atoms alone; a
/// workflow passes `&molecule.atoms`.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty set, more than [`MAX_ATOMS`] atoms,
/// non-finite coordinates or parameters, non-positive cutoffs or coincident
/// atoms; [`QError::Unsupported`] for an element outside H–Pu;
/// [`QError::MemoryExceeded`] when [`workspace_bytes`] does not fit the
/// budget; [`QError::Cancelled`]; [`QError::Numeric`] for a non-finite
/// result.
pub fn run(
    ctx: &Ctx,
    atoms: &[Atom],
    parameters: &Parameters,
    cutoffs: Cutoffs,
    derivatives: Derivatives,
) -> Result<Dispersion> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(atoms.len(), derivatives)?;
    ctx.memory().check(bytes)?;
    let _memory = Reservation::new(ctx, bytes)?;
    validate(ctx, atoms, parameters, cutoffs, data::supported)?;
    let reference = data::reference()?;
    let n = atoms.len();
    let gradient_wanted = derivatives == Derivatives::Gradient;

    let mut species = Vec::with_capacity(n);
    for atom in atoms {
        let element = reference.element(atom.z)?;
        species.push(Species {
            z: atom.z as usize,
            rcov: COVALENT_SCALE * element.covalent_radius_angstrom * BOHR_PER_ANGSTROM,
            q: (0.5 * element.r4_over_r2 * f64::from(atom.z).sqrt()).sqrt(),
        });
    }

    let cn = coordination_numbers(ctx, atoms, &species, cutoffs.coordination)?;
    let (weights, weight_derivatives) = reference_weights(reference, &species, &cn);
    let (c6, dc6) = pair_c6(
        ctx,
        reference,
        &species,
        &weights,
        &weight_derivatives,
        gradient_wanted,
    )?;

    let mut gradient = vec![[0.0_f64; 3]; if gradient_wanted { n } else { 0 }];
    let mut de_dcn = vec![0.0_f64; n];
    let two_body = two_body(
        ctx,
        atoms,
        &species,
        parameters,
        cutoffs.two_body,
        &c6,
        &dc6,
        gradient_wanted.then_some((&mut gradient, &mut de_dcn)),
        None,
    )?;
    let three_body = if parameters.s9 == 0.0 {
        0.0
    } else {
        let exponent = (parameters.alp + 2.0) / 3.0;
        let r0 = |i: usize, j: usize| -> Result<f64> {
            Ok(RS9 * reference.vdw_radius_angstrom(atoms[i].z, atoms[j].z)? * BOHR_PER_ANGSTROM)
        };
        three_body(
            ctx,
            atoms,
            parameters.s9,
            exponent,
            &r0,
            cutoffs.three_body,
            &c6,
            &dc6,
            gradient_wanted.then_some((&mut gradient, &mut de_dcn)),
        )?
    };
    if gradient_wanted {
        add_coordination_gradient(
            ctx,
            atoms,
            &species,
            cutoffs.coordination,
            &de_dcn,
            &mut gradient,
        )?;
    }
    let energy = two_body + three_body;
    if !energy.is_finite() || gradient.iter().flatten().any(|g| !g.is_finite()) {
        return Err(numeric("non-finite dispersion energy or gradient"));
    }
    ctx.check_cancelled()?;
    Ok(Dispersion {
        energy,
        two_body,
        three_body,
        coordination_numbers: cn,
        gradient: gradient_wanted.then_some(gradient),
        charges: None,
    })
}

/// The D3(BJ) nuclear Hessian at `atoms`: central differences of [`run`]'s
/// analytic gradient with step `step` Bohr ([`super::hessian::STEP`] is the
/// default), the same cutoffs and parameters.
///
/// # Errors
/// As [`run`] and [`super::hessian::finite_difference`].
pub fn hessian(
    ctx: &Ctx,
    atoms: &[Atom],
    parameters: &Parameters,
    cutoffs: Cutoffs,
    step: f64,
) -> Result<super::hessian::Hessian> {
    super::hessian::finite_difference(ctx, atoms, step, |c, displaced| {
        run(c, displaced, parameters, cutoffs, Derivatives::Gradient)?
            .gradient
            .ok_or_else(|| numeric("the gradient was requested and not returned"))
    })
}

/// The counting function and its derivative with respect to `r`.
fn count(rc: f64, r: f64) -> (f64, f64) {
    let e = (-KCN * (rc / r - 1.0)).exp();
    let f = 1.0 / (1.0 + e);
    (f, -KCN * rc / (r * r) * e * f * f)
}

fn coordination_numbers(
    ctx: &Ctx,
    atoms: &[Atom],
    species: &[Species],
    cutoff: f64,
) -> Result<Vec<f64>> {
    let cutoff2 = cutoff * cutoff;
    let mut cn = vec![0.0; atoms.len()];
    for i in 0..atoms.len() {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r2 = distance2(atoms, i, j);
            if r2 > cutoff2 {
                continue;
            }
            let (f, _) = count(species[i].rcov + species[j].rcov, r2.sqrt());
            cn[i] += f;
            cn[j] += f;
        }
    }
    Ok(cn)
}

type Weights = Vec<[f64; MAX_REFERENCES]>;

/// Gaussian reference weights and their CN derivatives, with simple-dftd3's
/// rule for a weight that is not finite (all Gaussians underflowed, far above
/// every reference CN): the reference(s) of largest CN take weight one and the
/// derivative is zero.
fn reference_weights(reference: &Reference, species: &[Species], cn: &[f64]) -> (Weights, Weights) {
    let mut w = vec![[0.0; MAX_REFERENCES]; species.len()];
    let mut dw = vec![[0.0; MAX_REFERENCES]; species.len()];
    for (i, s) in species.iter().enumerate() {
        let refs = reference.elements_cn(s.z);
        let mut gauss = [0.0; MAX_REFERENCES];
        let mut norm = 0.0;
        let mut dnorm = 0.0;
        for (a, &cn_ref) in refs.iter().enumerate() {
            let g = (-WEIGHT * (cn[i] - cn_ref).powi(2)).exp();
            gauss[a] = g;
            norm += g;
            dnorm += 2.0 * WEIGHT * (cn_ref - cn[i]) * g;
        }
        let norm = 1.0 / norm;
        let max_ref = refs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (a, &cn_ref) in refs.iter().enumerate() {
            let g = gauss[a];
            let mut value = g * norm;
            if !value.is_finite() {
                // Upstream's `maxval(...) == cn(iref)`: exact equality with the
                // largest tabulated value is the rule being reproduced.
                #[allow(clippy::float_cmp)]
                let largest = cn_ref == max_ref;
                value = if largest { 1.0 } else { 0.0 };
            }
            w[i][a] = value;
            let mut derivative =
                2.0 * WEIGHT * (cn_ref - cn[i]) * g * norm - g * dnorm * norm * norm;
            if !derivative.is_finite() {
                derivative = 0.0;
            }
            dw[i][a] = derivative;
        }
    }
    (w, dw)
}

/// Pair `C₆` (row-major `n × n`) and, when asked, `∂C₆ᵢⱼ/∂CNᵢ` at `[i·n + j]`.
fn pair_c6(
    ctx: &Ctx,
    reference: &Reference,
    species: &[Species],
    w: &Weights,
    dw: &Weights,
    derivatives: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = species.len();
    let mut c6 = vec![0.0; n * n];
    let mut dc6 = vec![0.0; if derivatives { n * n } else { 0 }];
    for i in 0..n {
        ctx.check_cancelled()?;
        let ni = reference.elements_cn(species[i].z).len();
        for j in 0..=i {
            let nj = reference.elements_cn(species[j].z).len();
            let (mut value, mut di, mut dj) = (0.0, 0.0, 0.0);
            for a in 0..ni {
                for b in 0..nj {
                    let r = reference.c6_unchecked(species[i].z, a, species[j].z, b);
                    value += w[i][a] * w[j][b] * r;
                    di += dw[i][a] * w[j][b] * r;
                    dj += w[i][a] * dw[j][b] * r;
                }
            }
            c6[i * n + j] = value;
            c6[j * n + i] = value;
            if derivatives {
                dc6[i * n + j] = di;
                dc6[j * n + i] = dj;
            }
        }
    }
    Ok((c6, dc6))
}

pub(super) type Accumulators<'a> = Option<(&'a mut Vec<[f64; 3]>, &'a mut Vec<f64>)>;

/// The two-body Becke–Johnson sum; with `charge`, also `∂E/∂q` through
/// `∂C₆/∂q` (D4).
#[allow(clippy::too_many_arguments)]
pub(super) fn two_body(
    ctx: &Ctx,
    atoms: &[Atom],
    species: &[Species],
    p: &Parameters,
    cutoff: f64,
    c6: &[f64],
    dc6: &[f64],
    mut accumulate: Accumulators<'_>,
    mut charge: Option<(&[f64], &mut [f64])>,
) -> Result<f64> {
    let n = atoms.len();
    let cutoff2 = cutoff * cutoff;
    let mut energy = 0.0;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r2 = distance2(atoms, i, j);
            if r2 > cutoff2 {
                continue;
            }
            let rrij = 3.0 * species[i].q * species[j].q;
            let r0 = p.a1 * rrij.sqrt() + p.a2;
            let r0_2 = r0 * r0;
            let r0_6 = r0_2 * r0_2 * r0_2;
            let r0_8 = r0_6 * r0_2;
            let r4 = r2 * r2;
            let t6 = 1.0 / (r4 * r2 + r0_6);
            let t8 = 1.0 / (r4 * r4 + r0_8);
            let c = c6[i * n + j];
            let damped = p.s6 * t6 + p.s8 * rrij * t8;
            energy -= c * damped;
            if let Some((gradient, de_dcn)) = accumulate.as_mut() {
                // (1/r) d/dr of t6 and t8.
                let d6 = -6.0 * r4 * t6 * t6;
                let d8 = -8.0 * r4 * r2 * t8 * t8;
                let scale = -c * (p.s6 * d6 + p.s8 * rrij * d8);
                let v = difference(atoms, i, j);
                for k in 0..3 {
                    gradient[i][k] += scale * v[k];
                    gradient[j][k] -= scale * v[k];
                }
                de_dcn[i] -= dc6[i * n + j] * damped;
                de_dcn[j] -= dc6[j * n + i] * damped;
                if let Some((dc6dq, de_dq)) = charge.as_mut() {
                    de_dq[i] -= dc6dq[i * n + j] * damped;
                    de_dq[j] -= dc6dq[j * n + i] * damped;
                }
            }
        }
    }
    Ok(energy)
}

/// The Axilrod–Teller–Muto sum with zero damping on the geometric mean of
/// the pair radii `r0(i, j)` (Bohr), raised to `exponent` on the ratio of
/// products of three radii and three distances.
#[allow(clippy::too_many_arguments)]
pub(super) fn three_body(
    ctx: &Ctx,
    atoms: &[Atom],
    s9: f64,
    exponent: f64,
    r0: &dyn Fn(usize, usize) -> Result<f64>,
    cutoff: f64,
    c6: &[f64],
    dc6: &[f64],
    mut accumulate: Accumulators<'_>,
) -> Result<f64> {
    let n = atoms.len();
    let cutoff2 = cutoff * cutoff;
    let mut energy = 0.0;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let a = distance2(atoms, i, j);
            if a > cutoff2 {
                continue;
            }
            let r0_ij = r0(i, j)?;
            for k in 0..j {
                let b = distance2(atoms, i, k);
                let c = distance2(atoms, j, k);
                if b > cutoff2 || c > cutoff2 {
                    continue;
                }
                let (c6_ij, c6_ik, c6_jk) = (c6[i * n + j], c6[i * n + k], c6[j * n + k]);
                let strength = s9 * (c6_ij * c6_ik * c6_jk).sqrt();
                let r0_prod = r0_ij * r0(i, k)? * r0(j, k)?;
                let rr = a * b * c;
                let r1 = rr.sqrt();
                let r3 = rr * r1;
                let r5 = r3 * rr;
                let g = 6.0 * (r0_prod / r1).powf(exponent);
                let f = 1.0 / (1.0 + g);
                let (u, v, w) = (a + c - b, a - c + b, -a + c + b);
                let angular = 0.375 * u * v * w / r5 + 1.0 / r3;
                let term = strength * angular * f;
                energy += term;
                if let Some((gradient, de_dcn)) = accumulate.as_mut() {
                    // Derivatives with respect to the three squared distances.
                    let dp = [
                        v * w + u * w - u * v,
                        -v * w + u * w + u * v,
                        v * w - u * w + u * v,
                    ];
                    let d2 = [a, b, c];
                    let mut d_term = [0.0; 3];
                    for m in 0..3 {
                        let d_angular = 0.375 * dp[m] / r5
                            - 0.9375 * u * v * w / (r5 * d2[m])
                            - 1.5 / (r3 * d2[m]);
                        let d_damping = f * f * g * exponent / (2.0 * d2[m]);
                        d_term[m] = strength * (d_angular * f + angular * d_damping);
                    }
                    let vij = difference(atoms, i, j);
                    let vik = difference(atoms, i, k);
                    let vjk = difference(atoms, j, k);
                    for x in 0..3 {
                        let gij = 2.0 * d_term[0] * vij[x];
                        let gik = 2.0 * d_term[1] * vik[x];
                        let gjk = 2.0 * d_term[2] * vjk[x];
                        gradient[i][x] += gij + gik;
                        gradient[j][x] += gjk - gij;
                        gradient[k][x] -= gik + gjk;
                    }
                    // ∂term/∂C₆ = term / (2 C₆) for each of the three pairs.
                    let (h_ij, h_ik, h_jk) =
                        (0.5 * term / c6_ij, 0.5 * term / c6_ik, 0.5 * term / c6_jk);
                    de_dcn[i] += h_ij * dc6[i * n + j] + h_ik * dc6[i * n + k];
                    de_dcn[j] += h_ij * dc6[j * n + i] + h_jk * dc6[j * n + k];
                    de_dcn[k] += h_ik * dc6[k * n + i] + h_jk * dc6[k * n + j];
                }
            }
        }
    }
    Ok(energy)
}

fn add_coordination_gradient(
    ctx: &Ctx,
    atoms: &[Atom],
    species: &[Species],
    cutoff: f64,
    de_dcn: &[f64],
    gradient: &mut [[f64; 3]],
) -> Result<()> {
    let cutoff2 = cutoff * cutoff;
    for i in 0..atoms.len() {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r2 = distance2(atoms, i, j);
            if r2 > cutoff2 {
                continue;
            }
            let r = r2.sqrt();
            let (_, df) = count(species[i].rcov + species[j].rcov, r);
            let scale = (de_dcn[i] + de_dcn[j]) * df / r;
            let v = difference(atoms, i, j);
            for k in 0..3 {
                gradient[i][k] += scale * v[k];
                gradient[j][k] -= scale * v[k];
            }
        }
    }
    Ok(())
}
