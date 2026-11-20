//! DFT-D4 with Becke–Johnson damping and the three-body term: energy and
//! analytic nuclear gradient.
//!
//! ```text
//! E = −Σ_{A<B} C₆ᴬᴮ [ s₆/(r⁶ + R₀⁶) + s₈ Q/(r⁸ + R₀⁸) ] + E⁽³⁾,   Q = 3 qᴬ qᴮ,  R₀ = a₁√Q + a₂
//! C₆ᴬᴮ = Σ_{ab} Wᴬ_a Wᴮ_b C₆(A_a, B_b),   C₆(A_a, B_b) = (3/π) ∫ αᴬ_a(iω) αᴮ_b(iω) dω
//! Wᴬ_a = ζ(qᴬ) · Σ_g e^{−6g (CNᴬ − CNᴬ_a)²} / Σ_{c,g} e^{−6g (CNᴬ − CNᴬ_c)²}
//! ζ = exp(3 [1 − exp(2 ηᴬ (1 − (z + q_ref)/(z + q)))]),   z = Z_eff
//! CNᴬ = Σ_B k₄ e^{−(|ENᴬ − ENᴮ| + k₅)²/k₆} · ½ erfc(7.5 (r − R_cov)/R_cov)
//! E⁽³⁾ = Σ_{A<B<C} s₉ √(C₆ᴬᴮ C₆ᴬᶜ C₆ᴮᶜ)|_{q=0} (3 cos cos cos + 1)/(r r r)³ · 1/(1 + 6 (R̄₀/r̄)^{alp})
//! ```
//!
//! in Hartree atomic units, with `q` the EEQ charges of [`super::eeq`], the
//! reference polarizabilities rebuilt from the vendored dftd4 tables
//! (each reference's polarizability minus `hcount` scaled hydride
//! polarizabilities, charge-scaled), and the integral done by the 23-point
//! trapezoid of dftd4. The three-body term uses charge-free `C₆`, the
//! Becke–Johnson radii and the exponent `alp/3` per distance product. Every
//! constant and rule (`ga = 3`, `gc = 2`, `wf = 6`, the count of Gaussians
//! per reference, `k₄`, `k₅`, `k₆`, the 30/60/40 Bohr cutoffs, the weight
//! fallback) was read from dftd4 v4.3.0 and mctc-lib v0.6.1.
//!
//! The gradient includes the charge response exactly: the derivative of the
//! energy with respect to the charges is contracted with the charge
//! derivatives through one adjoint solve of the EEQ system, so no
//! derivative of the charges is approximated or dropped.
//!
//! # The three-body term is on by default
//!
//! Unlike D3(BJ), the D4 damping rows were fitted with the three-body term:
//! the vendored `d4.bj-eeq-atm` rows and dftd4's Fortran parameter type both
//! carry `s9 = 1`. [`parameters_for_functional`] therefore sets it;
//! [`Parameters::two_body_only`] removes it. [`resolve_parameters`] takes
//! explicit damping values ([`DampingOverride`]) in place of a row or on
//! top of one.
//!
//! # Cost, and the ceiling
//!
//! Serial. `O(N³)` for the dense EEQ solve and the three-body term, `O(N²)`
//! storage for the bordered EEQ matrix and the `C₆` matrices. [`MAX_ATOMS`]
//! is the enforced ceiling and [`workspace_bytes`] is admitted against the
//! memory budget first.

use super::d3::{
    self, Cutoffs, DampingOverride, Derivatives, Dispersion, Parameters, Species, difference,
    distance2,
};
use super::data::{self, D4_FREQUENCIES, D4Tables, MAX_REFERENCES};
use super::eeq::{self, Charges, erf_count};
use qemicore_common::{QError, Result, ctx::Ctx, units::BOHR_PER_ANGSTROM};
use qemicore_mol::Atom;
use qemicore_tensor::workspace::Reservation;

/// The most atoms one call accepts.
pub const MAX_ATOMS: usize = 1000;

/// Charge-scaling height (`ga_default`, dftd4 `src/dftd4/model/d4.f90`).
const GA: f64 = 3.0;
/// Charge-scaling steepness (`gc_default`, same file).
const GC: f64 = 2.0;
/// Gaussian weighting factor (`wf_default`, same file).
const WF: f64 = 6.0;
/// Steepness of the D4 coordination number (`default_kcn`, dftd4 `ncoord.f90`).
const KCN: f64 = 7.5;
/// Electronegativity factor constants (mctc-lib `ncoord/erf/dftd4.f90`).
const K4: f64 = 4.10451;
const K5: f64 = 19.08857;
const K6: f64 = 2.0 * 11.28174 * 11.28174;
/// Scale from the tabulated covalent radius to the D3 one.
const COVALENT_SCALE: f64 = 4.0 / 3.0;
/// The 23 imaginary frequencies of the polarizabilities (`trapzd`, dftd4
/// `model/utils.f90`).
const FREQUENCIES: [f64; D4_FREQUENCIES] = [
    0.000_001, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0,
    2.5, 3.0, 4.0, 5.0, 7.5, 10.0,
];

/// The default D4 cutoffs (`cn_default`, `disp2_default`, `disp3_default`
/// in dftd4 `src/dftd4/cutoff.f90`): 30, 60 and 40 Bohr.
pub fn default_cutoffs() -> Cutoffs {
    Cutoffs {
        coordination: 30.0,
        two_body: 60.0,
        three_body: 40.0,
    }
}

/// The curated names, upper-cased, and the vendored key each maps to.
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

/// The names resolved through the extended D4 table
/// (`data/dispersion/d4bj-parameters-extended.txt`), normalised as the D3
/// lookup does, with the upstream key each maps to.
///
/// `WB97X-D4`, `WB97M-D4` and `B97M-D4` are the D4 refits of the VV10
/// functionals (Najibi and Goerigk 2020) — their semilocal part with VV10
/// removed — and are only reachable under those names. `REVDSD-BLYP`,
/// `REVDSD-PBEP86` and `REVDOD-PBEP86` are the D4 refits of Santra,
/// Sylvetsky and Martin (2019), whose mixing coefficients differ from
/// their D3(BJ) refits ([`crate::functional::double_hybrid`]); `DSD-BLYP`
/// and `DSD-PBEP86` are the fits of Caldeweyher et al. (2019).
pub const EXTENDED: [(&str, &str); 20] = [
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
    ("WB97X-D4", "wb97x"),
    ("WB97M-D4", "wb97m"),
    ("B97M-D4", "b97m"),
    ("B2PLYP", "b2plyp"),
    ("DSD-BLYP", "dsdblyp"),
    ("DSD-PBEP86", "dsdpbep86"),
    ("REVDSD-BLYP", "revdsdblyp"),
    ("REVDSD-PBEP86", "revdsdpbep86"),
    ("REVDOD-PBEP86", "revdodpbep86"),
];

/// The D4 parameters of a request: the vendored row of `functional`
/// ([`parameters_for_functional`], three-body term on), the explicit
/// `damping` values, or the row with some values replaced. See
/// [`DampingOverride`].
///
/// With an empty override this is `parameters_for_functional` exactly. A
/// complete override ignores `functional` (the label is `custom`) and has
/// the vendored default `s9 = 1` unless it says otherwise.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite value, or for an incomplete
/// override without a functional; [`QError::Unsupported`] when the
/// functional has no row and the override does not supply `s6`, `s8`, `a1`
/// and `a2`; [`QError::Internal`] if the embedded table is damaged.
pub fn resolve_parameters(
    functional: Option<&str>,
    damping: &DampingOverride,
) -> Result<Parameters> {
    let table = data::d4_bj_table()?;
    damping.resolve(
        "d4",
        functional,
        parameters_for_functional,
        table.s9,
        table.alp,
    )
}

/// The D4 nuclear Hessian at `atoms`: central differences of [`run`]'s
/// analytic gradient (the EEQ charge response included) with step `step`
/// Bohr ([`super::hessian::STEP`] is the default).
///
/// # Errors
/// As [`run`] and [`super::hessian::finite_difference`].
pub fn hessian(
    ctx: &Ctx,
    atoms: &[Atom],
    total_charge: i32,
    parameters: &Parameters,
    cutoffs: Cutoffs,
    step: f64,
) -> Result<super::hessian::Hessian> {
    super::hessian::finite_difference(ctx, atoms, step, |c, displaced| {
        run(
            c,
            displaced,
            total_charge,
            parameters,
            cutoffs,
            Derivatives::Gradient,
        )?
        .gradient
        .ok_or_else(|| QError::Numeric {
            operation: "dispersion.d4".into(),
            message: "the gradient was requested and not returned".into(),
        })
    })
}

/// The vendored D4 row of a functional, with the three-body term at the
/// file's default (`s9 = 1`) and `alp = 16`.
///
/// Accepts the curated names and those of [`EXTENDED`], case-insensitively,
/// each optionally followed by `-D4`. A double-hybrid row carries its own
/// `s6`.
///
/// # Errors
/// [`QError::Unsupported`] for ωB97M-V, ωB97X-V and B97M-V (they carry
/// VV10; the vendored `wb97m` row is ωB97M-D4, another functional,
/// reachable as `WB97M-D4`) and any other name; [`QError::Internal`] if
/// the embedded table is damaged.
pub fn parameters_for_functional(name: &str) -> Result<Parameters> {
    let upper = d3::normalised(name);
    if upper == "WB97M-V" || upper == "ΩB97M-V" {
        return Err(QError::Unsupported {
            what: "D4 for wB97M-V".into(),
            hint: Some(
                "wB97M-V includes VV10 nonlocal correlation; adding D4 would count dispersion twice"
                    .into(),
            ),
        });
    }
    if let Some((_, shown)) = d3::CARRIES_VV10.iter().find(|(n, _)| *n == upper) {
        return Err(QError::Unsupported {
            what: format!("D4 for {shown}"),
            hint: Some(format!(
                "{shown} includes VV10 nonlocal correlation; adding D4 would count dispersion twice"
            )),
        });
    }
    let curated = |n: &str| CURATED.iter().find(|(c, _)| *c == n).map(|(_, k)| *k);
    let Some(key) = curated(&upper).or_else(|| upper.strip_suffix("-D4").and_then(curated)) else {
        let Some(key) = d3::extended_key(&EXTENDED, &upper, "-D4") else {
            return Err(d3::no_row("D4", name, &EXTENDED));
        };
        let table = data::d4_bj_extended_table()?;
        let row = table.row(key).ok_or_else(|| QError::Internal {
            location: "qemicore_dft::dispersion::d4".into(),
            message: format!("vendored extended D4 table lacks the `{key}` row"),
        })?;
        return Ok(Parameters {
            label: format!("{key}-d4"),
            s6: row.s6.unwrap_or(table.s6),
            s8: row.s8,
            a1: row.a1,
            a2: row.a2,
            s9: table.s9,
            alp: table.alp,
        });
    };
    let table = data::d4_bj_table()?;
    let row = table
        .rows
        .iter()
        .find(|r| r.key == key)
        .ok_or_else(|| QError::Internal {
            location: "qemicore_dft::dispersion::d4".into(),
            message: format!("vendored D4 table lacks the `{key}` row"),
        })?;
    Ok(Parameters {
        label: format!("{key}-d4"),
        s6: table.s6,
        s8: row.s8,
        a1: row.a1,
        a2: row.a2,
        s9: table.s9,
        alp: table.alp,
    })
}

impl Parameters {
    /// The same row without the three-body term.
    #[must_use]
    pub fn two_body_only(mut self) -> Self {
        self.s9 = 0.0;
        self
    }
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("dispersion.d4.{field}"),
        message: message.into(),
    }
}

/// Bytes held beyond the inputs: the bordered EEQ matrix and its factors,
/// the `C₆` matrices with and without charges and, with the gradient, their
/// derivatives, plus per-atom vectors.
///
/// # Errors
/// [`QError::InvalidInput`] for zero atoms or more than [`MAX_ATOMS`].
pub fn workspace_bytes(atoms: usize, derivatives: Derivatives) -> Result<u64> {
    if atoms == 0 || atoms > MAX_ATOMS {
        return Err(invalid(
            "atoms",
            &format!("{atoms} atoms; the D4 ceiling is 1..={MAX_ATOMS}"),
        ));
    }
    let n = atoms as u64;
    let matrices: u64 = match derivatives {
        Derivatives::Energy => 3,
        Derivatives::Gradient => 6,
    };
    let per_atom = 32 + 3 * MAX_REFERENCES as u64;
    Ok(8 * (2 * (n + 1) * (n + 1) + matrices * n * n + per_atom * n))
}

/// Per-element model data: reference polarizabilities, reference CNs and
/// charges, Gaussian counts.
struct ElementModel {
    z: u32,
    covcn: Vec<f64>,
    qref: Vec<f64>,
    ngw: Vec<u32>,
    alpha: Vec<[f64; D4_FREQUENCIES]>,
    zeff: f64,
    hardness: f64,
    en: f64,
}

fn zeta(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    if qmod < 0.0 {
        a.exp()
    } else {
        (a * (1.0 - (c * (1.0 - qref / qmod)).exp())).exp()
    }
}

fn dzeta(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    if qmod < 0.0 {
        0.0
    } else {
        -a * c * (c * (1.0 - qref / qmod)).exp() * zeta(a, c, qref, qmod) * qref / (qmod * qmod)
    }
}

fn trapezoid_weights() -> [f64; D4_FREQUENCIES] {
    let f = FREQUENCIES;
    let last = D4_FREQUENCIES - 1;
    let mut w = [0.0; D4_FREQUENCIES];
    w[0] = 0.5 * (f[1] - f[0]);
    for k in 1..last {
        w[k] = 0.5 * ((f[k] - f[k - 1]) + (f[k + 1] - f[k]));
    }
    w[last] = 0.5 * (f[last] - f[last - 1]);
    w
}

fn element_model(tables: &D4Tables, z: u32) -> Result<ElementModel> {
    let e = tables.element(z)?;
    let mut alpha = Vec::with_capacity(e.references.len());
    for r in &e.references {
        let mut a = [0.0; D4_FREQUENCIES];
        if r.sys != 0 {
            let sys = u32::try_from(r.sys).map_err(|_| QError::Internal {
                location: "qemicore_dft::dispersion::d4".into(),
                message: "secondary index out of range".into(),
            })?;
            let secondary = tables.element(sys)?;
            let (sscale, sec) = tables.secondary(r.sys).ok_or_else(|| QError::Internal {
                location: "qemicore_dft::dispersion::d4".into(),
                message: format!("secondary system {} has no data", r.sys),
            })?;
            let iz = secondary.zeff;
            let scale = sscale * zeta(GA, secondary.hardness * GC, iz, r.h + iz);
            for k in 0..D4_FREQUENCIES {
                a[k] = (r.ascale * (r.alpha[k] - r.hcount * scale * sec[k])).max(0.0);
            }
        }
        alpha.push(a);
    }
    // Gaussians per reference: the number of references sharing its rounded
    // CN, n(n + 1)/2, the first bin starting at one (`set_refgw`).
    let mut bins = [0_u32; 20];
    bins[0] = 1;
    // `min(nint(cn), 19)`, with nint rounding half away from zero as
    // `f64::round` does.
    let bin = |cn: f64| -> usize {
        (1..20_usize)
            .rev()
            .find(|&k| cn.round() >= k as f64)
            .unwrap_or(0)
    };
    for r in &e.references {
        bins[bin(r.cn)] += 1;
    }
    let ngw = e
        .references
        .iter()
        .map(|r| {
            let c = bins[bin(r.cn)];
            c * (c + 1) / 2
        })
        .collect();
    Ok(ElementModel {
        z,
        covcn: e.references.iter().map(|r| r.covcn).collect(),
        qref: e.references.iter().map(|r| r.q).collect(),
        ngw,
        alpha,
        zeff: e.zeff,
        hardness: e.hardness,
        en: e.en,
    })
}

/// Weights, `∂W/∂CN` and `∂W/∂q` for each atom, as dftd4's
/// `weight_references`.
fn weights(
    models: &[ElementModel],
    kind: &[usize],
    cn: &[f64],
    q: &[f64],
) -> (
    Vec<[f64; MAX_REFERENCES]>,
    Vec<[f64; MAX_REFERENCES]>,
    Vec<[f64; MAX_REFERENCES]>,
) {
    let n = cn.len();
    let mut w = vec![[0.0; MAX_REFERENCES]; n];
    let mut dcn = vec![[0.0; MAX_REFERENCES]; n];
    let mut dq = vec![[0.0; MAX_REFERENCES]; n];
    let eps_norm = f64::MIN_POSITIVE.sqrt();
    for i in 0..n {
        let m = &models[kind[i]];
        let gi = m.hardness * GC;
        let zi = m.zeff;
        let mut norm = 0.0;
        let mut dnorm = 0.0;
        for (a, &cnref) in m.covcn.iter().enumerate() {
            for g in 1..=m.ngw[a] {
                let wf = f64::from(g) * WF;
                let gw = (-wf * (cn[i] - cnref).powi(2)).exp();
                norm += gw;
                dnorm += 2.0 * wf * (cnref - cn[i]) * gw;
            }
        }
        let norm = if norm.abs() > eps_norm {
            1.0 / norm
        } else {
            0.0
        };
        let max_cn = m.covcn.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (a, &cnref) in m.covcn.iter().enumerate() {
            let mut expw = 0.0;
            let mut expd = 0.0;
            for g in 1..=m.ngw[a] {
                let wf = f64::from(g) * WF;
                let gw = (-wf * (cn[i] - cnref).powi(2)).exp();
                expw += gw;
                expd += 2.0 * wf * (cnref - cn[i]) * gw;
            }
            let mut gwk = expw * norm;
            if !gwk.is_finite() || norm == 0.0 {
                gwk = if (max_cn - cnref).abs() < 1e-12 {
                    1.0
                } else {
                    0.0
                };
            }
            let z = zeta(GA, gi, m.qref[a] + zi, q[i] + zi);
            w[i][a] = gwk * z;
            dq[i][a] = gwk * dzeta(GA, gi, m.qref[a] + zi, q[i] + zi);
            let mut dgwk = norm * (expd - expw * dnorm * norm);
            if !dgwk.is_finite() || norm == 0.0 {
                dgwk = 0.0;
            }
            dcn[i][a] = dgwk * z;
        }
    }
    (w, dcn, dq)
}

/// Pair `C₆` and, when asked, `∂C₆ᵢⱼ/∂X_i` at `[i·n + j]` for the two
/// weight derivatives given.
fn pair_c6(
    ctx: &Ctx,
    reference: &[Vec<f64>],
    nspecies: usize,
    models: &[ElementModel],
    kind: &[usize],
    w: &[[f64; MAX_REFERENCES]],
    derivatives: Option<(&[[f64; MAX_REFERENCES]], &[[f64; MAX_REFERENCES]])>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = kind.len();
    let mut c6 = vec![0.0; n * n];
    let size = if derivatives.is_some() { n * n } else { 0 };
    let mut d1 = vec![0.0; size];
    let mut d2 = vec![0.0; size];
    for i in 0..n {
        ctx.check_cancelled()?;
        let (si, ni) = (kind[i], models[kind[i]].covcn.len());
        for j in 0..=i {
            let (sj, nj) = (kind[j], models[kind[j]].covcn.len());
            let block = &reference[si * nspecies + sj];
            let (mut v, mut a1i, mut a1j, mut a2i, mut a2j) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for a in 0..ni {
                for b in 0..nj {
                    let r = block[a * nj + b];
                    v += w[i][a] * w[j][b] * r;
                    if let Some((x, y)) = derivatives {
                        a1i += x[i][a] * w[j][b] * r;
                        a1j += w[i][a] * x[j][b] * r;
                        a2i += y[i][a] * w[j][b] * r;
                        a2j += w[i][a] * y[j][b] * r;
                    }
                }
            }
            c6[i * n + j] = v;
            c6[j * n + i] = v;
            if derivatives.is_some() {
                d1[i * n + j] = a1i;
                d1[j * n + i] = a1j;
                d2[i * n + j] = a2i;
                d2[j * n + i] = a2j;
            }
        }
    }
    Ok((c6, d1, d2))
}

fn en_factor(a: &ElementModel, b: &ElementModel) -> f64 {
    K4 * (-((a.en - b.en).abs() + K5).powi(2) / K6).exp()
}

/// The EEQ charges of a set of atoms with a total charge, with the capped
/// coordination numbers and the EEQ energy — the charge model of D4 on its
/// own, for inspection and validation.
///
/// # Errors
/// As [`run`], without the parameter checks.
pub fn eeq_charges(ctx: &Ctx, atoms: &[Atom], total_charge: i32) -> Result<Charges> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(atoms.len(), Derivatives::Energy)?;
    ctx.memory().check(bytes)?;
    let _memory = Reservation::new(ctx, bytes)?;
    d3::validate(
        ctx,
        atoms,
        &probe_parameters(),
        default_cutoffs(),
        data::supported_d4,
    )?;
    let tables = data::d4_tables()?;
    let (species, eeq) = species_of(tables, atoms)?;
    let solution = eeq::solve(ctx, atoms, f64::from(total_charge), &species, &eeq)?;
    Ok(Charges {
        energy: solution.energy(),
        charges: solution.q,
        coordination_numbers: solution.cn,
    })
}

fn species_of(tables: &D4Tables, atoms: &[Atom]) -> Result<(Vec<Species>, Vec<data::EeqElement>)> {
    let mut species = Vec::with_capacity(atoms.len());
    let mut eeq = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let e = tables.element(atom.z)?;
        species.push(Species {
            z: atom.z as usize,
            rcov: COVALENT_SCALE * e.covalent_radius_angstrom * BOHR_PER_ANGSTROM,
            q: (0.5 * e.r4_over_r2 * f64::from(atom.z).sqrt()).sqrt(),
        });
        eeq.push(tables.eeq(atom.z)?);
    }
    Ok((species, eeq))
}

/// Everything the energy needs before the damping: per-element models,
/// reference C6, coordination numbers and charges.
struct Prepared {
    species: Vec<Species>,
    eeq_parameters: Vec<data::EeqElement>,
    models: Vec<ElementModel>,
    kind: Vec<usize>,
    reference: Vec<Vec<f64>>,
    cn: Vec<f64>,
    solution: eeq::Solution,
}

fn prepare(ctx: &Ctx, atoms: &[Atom], total_charge: i32, cn_cutoff: f64) -> Result<Prepared> {
    let tables = data::d4_tables()?;
    let n = atoms.len();
    let (species, eeq_parameters) = species_of(tables, atoms)?;
    let mut models: Vec<ElementModel> = Vec::new();
    let mut kind = Vec::with_capacity(n);
    for atom in atoms {
        let index = if let Some(k) = models.iter().position(|m| m.z == atom.z) {
            k
        } else {
            models.push(element_model(tables, atom.z)?);
            models.len() - 1
        };
        kind.push(index);
    }
    let weights_t = trapezoid_weights();
    let ns = models.len();
    let mut reference = vec![Vec::new(); ns * ns];
    for a in 0..ns {
        for b in 0..ns {
            let (ma, mb) = (&models[a], &models[b]);
            let mut block = Vec::with_capacity(ma.alpha.len() * mb.alpha.len());
            for x in &ma.alpha {
                for y in &mb.alpha {
                    let integral: f64 = (0..D4_FREQUENCIES)
                        .map(|k| weights_t[k] * x[k] * y[k])
                        .sum();
                    block.push(3.0 / std::f64::consts::PI * integral);
                }
            }
            reference[a * ns + b] = block;
        }
    }
    let cut_cn2 = cn_cutoff * cn_cutoff;
    let mut cn = vec![0.0; n];
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let r2 = distance2(atoms, i, j);
            if r2 > cut_cn2 {
                continue;
            }
            let den = en_factor(&models[kind[i]], &models[kind[j]]);
            let (f, _) = erf_count(KCN, species[i].rcov + species[j].rcov, r2.sqrt());
            cn[i] += den * f;
            cn[j] += den * f;
        }
    }
    let solution = eeq::solve(
        ctx,
        atoms,
        f64::from(total_charge),
        &species,
        &eeq_parameters,
    )?;
    Ok(Prepared {
        species,
        eeq_parameters,
        models,
        kind,
        reference,
        cn,
        solution,
    })
}

/// D4's intermediate quantities for one structure.
#[derive(Debug, Clone, PartialEq)]
pub struct Properties {
    /// The D4 coordination numbers.
    pub coordination_numbers: Vec<f64>,
    /// The EEQ charges.
    pub charges: Vec<f64>,
    /// The charge-scaled pair `C₆`, row-major `n × n`, Hartree·Bohr⁶.
    pub c6: Vec<f64>,
}

/// The coordination numbers, charges and pair `C₆` the D4 energy is built
/// from, with the default 30 Bohr coordination cutoff.
///
/// # Errors
/// As [`run`], without the parameter checks.
pub fn properties(ctx: &Ctx, atoms: &[Atom], total_charge: i32) -> Result<Properties> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(atoms.len(), Derivatives::Energy)?;
    ctx.memory().check(bytes)?;
    let _memory = Reservation::new(ctx, bytes)?;
    d3::validate(
        ctx,
        atoms,
        &probe_parameters(),
        default_cutoffs(),
        data::supported_d4,
    )?;
    let p = prepare(ctx, atoms, total_charge, default_cutoffs().coordination)?;
    let (w, _, _) = weights(&p.models, &p.kind, &p.cn, &p.solution.q);
    let (c6, _, _) = pair_c6(
        ctx,
        &p.reference,
        p.models.len(),
        &p.models,
        &p.kind,
        &w,
        None,
    )?;
    Ok(Properties {
        coordination_numbers: p.cn,
        charges: p.solution.q,
        c6,
    })
}

/// Placeholder damping for the entry points that never reach the damping;
/// it only has to pass the parameter checks.
fn probe_parameters() -> Parameters {
    Parameters {
        label: "probe".into(),
        s6: 1.0,
        s8: 0.0,
        a1: 0.0,
        a2: 1.0,
        s9: 0.0,
        alp: 16.0,
    }
}

/// The D4 dispersion energy, and its gradient when asked, of a set of atoms
/// (Bohr) carrying a total charge (which enters through the EEQ charges).
///
/// # Errors
/// [`QError::InvalidInput`] for an empty set, more than [`MAX_ATOMS`] atoms,
/// non-finite coordinates or parameters, non-positive cutoffs or coincident
/// atoms; [`QError::Unsupported`] for an element outside H–Rn;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`]; [`QError::Numeric`] for
/// a singular EEQ system or a non-finite result.
#[allow(clippy::too_many_lines)] // One pipeline: CN, charges, weights, C6, terms, chain rule.
pub fn run(
    ctx: &Ctx,
    atoms: &[Atom],
    total_charge: i32,
    parameters: &Parameters,
    cutoffs: Cutoffs,
    derivatives: Derivatives,
) -> Result<Dispersion> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(atoms.len(), derivatives)?;
    ctx.memory().check(bytes)?;
    let _memory = Reservation::new(ctx, bytes)?;
    d3::validate(ctx, atoms, parameters, cutoffs, data::supported_d4)?;
    let n = atoms.len();
    let gradient_wanted = derivatives == Derivatives::Gradient;
    let Prepared {
        species,
        eeq_parameters,
        models,
        kind,
        reference,
        cn,
        solution,
    } = prepare(ctx, atoms, total_charge, cutoffs.coordination)?;
    let ns = models.len();
    let cut_cn2 = cutoffs.coordination * cutoffs.coordination;

    let mut gradient = vec![[0.0_f64; 3]; if gradient_wanted { n } else { 0 }];
    let mut de_dcn = vec![0.0; n];
    let mut de_dq = vec![0.0; n];

    let (w, wdcn, wdq) = weights(&models, &kind, &cn, &solution.q);
    let (c6, dc6dcn, dc6dq) = pair_c6(
        ctx,
        &reference,
        ns,
        &models,
        &kind,
        &w,
        gradient_wanted.then_some((wdcn.as_slice(), wdq.as_slice())),
    )?;
    let two_body = d3::two_body(
        ctx,
        atoms,
        &species,
        parameters,
        cutoffs.two_body,
        &c6,
        &dc6dcn,
        gradient_wanted.then_some((&mut gradient, &mut de_dcn)),
        gradient_wanted.then_some((dc6dq.as_slice(), de_dq.as_mut_slice())),
    )?;
    if gradient_wanted {
        eeq::add_charge_gradient(
            ctx,
            atoms,
            &species,
            &eeq_parameters,
            &solution,
            &de_dq,
            &mut gradient,
        )?;
    }

    let three_body = if parameters.s9 == 0.0 {
        0.0
    } else {
        let zero = vec![0.0; n];
        let (w0, w0dcn, w0dq) = weights(&models, &kind, &cn, &zero);
        let (c60, dc60dcn, _) = pair_c6(
            ctx,
            &reference,
            ns,
            &models,
            &kind,
            &w0,
            gradient_wanted.then_some((w0dcn.as_slice(), w0dq.as_slice())),
        )?;
        let r0 = |i: usize, j: usize| -> Result<f64> {
            Ok(parameters.a1 * (3.0 * species[i].q * species[j].q).sqrt() + parameters.a2)
        };
        d3::three_body(
            ctx,
            atoms,
            parameters.s9,
            parameters.alp / 3.0,
            &r0,
            cutoffs.three_body,
            &c60,
            &dc60dcn,
            gradient_wanted.then_some((&mut gradient, &mut de_dcn)),
        )?
    };

    if gradient_wanted {
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..i {
                let r2 = distance2(atoms, i, j);
                if r2 > cut_cn2 {
                    continue;
                }
                let r = r2.sqrt();
                let den = en_factor(&models[kind[i]], &models[kind[j]]);
                let (_, df) = erf_count(KCN, species[i].rcov + species[j].rcov, r);
                let scale = (de_dcn[i] + de_dcn[j]) * den * df / r;
                let v = difference(atoms, i, j);
                for k in 0..3 {
                    gradient[i][k] += scale * v[k];
                    gradient[j][k] -= scale * v[k];
                }
            }
        }
    }
    let energy = two_body + three_body;
    if !energy.is_finite() || gradient.iter().flatten().any(|g| !g.is_finite()) {
        return Err(QError::Numeric {
            operation: "dispersion.d4".into(),
            message: "non-finite dispersion energy or gradient".into(),
        });
    }
    ctx.check_cancelled()?;
    Ok(Dispersion {
        energy,
        two_body,
        three_body,
        coordination_numbers: cn,
        gradient: gradient_wanted.then_some(gradient),
        charges: Some(solution.q),
    })
}
