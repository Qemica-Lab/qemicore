//! Closed-shell MP2-F12 with fixed amplitudes. **Research track**, not a
//! deliverable: the orbital-basis MP2 energy plus an explicitly correlated
//! pair correction and the CABS singles correction.
//!
//! # What is computed
//!
//! Conventional MP2 converges with the orbital basis as `X⁻³` because a
//! product of orbitals cannot reproduce the cusp of the wavefunction at
//! `r₁₂ = 0`. MP2-F12 adds to every occupied pair a term
//! `f(r₁₂) Q₁₂ |kl⟩` that can, with `f = −e^{−γr₁₂}/γ` the Slater-type
//! geminal represented by its Gaussian fit `g` ([`qemicore_ints::f12`]).
//! With the amplitudes of that term fixed by the first-order cusp conditions
//! (Ten-no's "SP" ansatz: ½ for singlet and ¼ for triplet pairs, which in the
//! spin-free closed-shell form are `t⟨ij|ij⟩ = 3/8`, `t⟨ij|ji⟩ = 1/8` and
//! `t⟨ii|ii⟩ = ½`) the pair correction is a closed expression in a few
//! intermediates. In chemists' notation `(mi|·|nj) = ⟨mn|·|ij⟩`, with `p, q`
//! over orbital-basis MOs, `k, l` occupied, `a, b` virtual, `c` over the
//! complementary auxiliary basis and `P, Q, R` over all of the RI space:
//!
//! ```text
//! Q₁₂ = 1 − P₁P₂ − O₁C₂ − C₁O₂                       (strong orthogonality, ansatz 3)
//! V = (mi|g/r₁₂|nj) − Σ_pq (mp|g|nq)(pi|qj) − Σ_lc (ml|g|nc)(li|cj) − Σ_cl (mc|g|nl)(ci|lj)
//! X = (mi|g²|nj)    − the same three sums with g in place of 1/r₁₂
//! B = (mi|(∇₁g)²|nj) + ½ sym ⟨mn|g² (ĥ+Ĵ)|ij⟩ − ⟨g K̂ g⟩ − ⟨g O F̂ g⟩ + ...   (RI)
//! C(k,l,a,b) = Σ_c ⟨kl|g|ac⟩ f_bc + ⟨kl|g|cb⟩ f_ac
//!
//! E_F12 = Σ [4Ṽ − 2Ṽ̄]·t + Σ [2(tB̃) − (tB̃)̄]·t − Σ (ε_m+ε_n)[2(tX) − (tX)̄]·t
//! Ṽ = V − Σ_ab C (ia|jb)/Δ_ij^ab,   B̃ = B − Σ_ab C C/Δ_mn^ab
//! ```
//!
//! (the bar exchanges `m` and `n`). `B` is approximation C: the kinetic
//! energy enters through the double commutator, `g T g = ½(g²T + Tg²) +
//! ½[g,[T,g]]` with `½[g,[T₁+T₂,g]] = (∇₁g)²`, and every other occurrence of
//! the Fock operator — the `g²(ĥ+Ĵ)` term, where `ĥ` is the full one-electron
//! operator *including* the kinetic energy, and the projector terms with
//! `F̂ = ĥ + Ĵ − K̂` — is resolved in the RI space. The coupling `C` to the
//! conventional doubles through the virtual-CABS Fock block makes this
//! "3C(FIX)"; [`Mp2F12Result::ebc_coupling`] reports it, and `f12 −
//! ebc_coupling` is "3*C(FIX)", which assumes the extended Brillouin
//! condition.
//!
//! The terms of `V`, `X` and `B` were read from PySCF's
//! `pyscf/mp/mp2f12_slow.py` ("MP2-F12 (In testing)"), whose term structure
//! this follows one for one, and checked against Psi4's
//! `psi4/src/psi4/f12/f12_intermediates.cc` (`form_B`, `form_C`) and
//! `mp2.cc` (`V_Tilde`, `B_Tilde`), from which the coupling `C` is taken.
//! The two differ in one place, and this module follows Psi4 there:
//! `mp2f12_slow` builds its Fock operators for `B` without the kinetic
//! energy (`hPQ = h + J − T`, `fPQ = hPQ − K`), which the derivation above
//! does not allow — the kinetic energy is in `(∇₁g)²` only through the
//! commutator part of `g T g` — and which gives helium in cc-pVDZ a
//! *positive* pair correction of +7.5 mEh at `γ = 1` that swings to −3.6 mEh
//! at `γ = 1.4`. With the kinetic energy kept, the 3*C correction is −12.0 and
//! −11.9 mEh at the two exponents (3C: −10.6 and −10.1). The fixture of `tests/mp2_f12.rs` runs
//! the PySCF module with that one change and reproduces 3*C(FIX) here.
//!
//! # The RI space and the CABS
//!
//! The resolution of the identity runs over the union of the orbital basis
//! (OBS) and an auxiliary basis. A dedicated OptRI/CABS basis is not
//! vendored, so the auxiliary set is whatever the caller passes —
//! `cc-pVXZ-RIFIT` in the tests — and the complementary auxiliary basis
//! (CABS) is its part orthogonal to the OBS: `S_aa − S_ao S_oo⁻¹ S_oa`
//! diagonalised, eigenvalues below [`Mp2F12Settings::cabs_threshold`]
//! dropped. A RIFIT set was fitted to expand orbital products for the Coulomb
//! metric, not to complete the one-particle space, so the RI error here is
//! larger than with an OptRI set and is budgeted as such. When nothing of the
//! auxiliary basis survives the projection the run is refused.
//!
//! # CABS singles
//!
//! The Fock operator couples occupied orbitals to the CABS. Its second-order
//! effect, with the virtual-plus-CABS block of the Fock matrix diagonalised
//! (semicanonical), is `E_S = 2 Σ_iA |f_iA|² / (ε_i − ε_A)`. It corrects the
//! Hartree–Fock energy's basis-set error, not the correlation energy's, and
//! is reported separately and included in [`Mp2F12Result::correlation`].
//!
//! # What is not here
//!
//! * Open-shell references, frozen core, and any F12 method beyond MP2
//!   (CCSD(T)-F12 and relatives): refused by name.
//! * Approximation B (exchange commutators), optimised (non-fixed)
//!   amplitudes, the geminal-basis relaxation of the conventional doubles
//!   beyond the coupling `C`, and the exact Slater geminal: the geminal is the
//!   STG-6G fit.
//! * Density fitting of any of the integrals: every array is dense and
//!   in-core, which bounds this to tiny molecules.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::f12::{self, Geminal, Operator};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use crate::mp2::{self, Mp2Result, Mp2Settings};

/// Settings for an MP2-F12 calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mp2F12Settings {
    /// Exponent `γ` of the Slater-type geminal `−e^{−γr₁₂}/γ`, inverse Bohr.
    pub gamma: f64,
    /// Eigenvalue of the projected auxiliary overlap below which a CABS
    /// direction is dropped as linearly dependent on the OBS.
    pub cabs_threshold: f64,
    /// Core orbitals to exclude; anything but `None` or `Some(0)` is refused.
    pub frozen_core: Option<usize>,
}

// Written out so the card can bind each default to a literal (see
// `Mp2Settings`'s note in mp2.rs).
#[allow(clippy::derivable_impls)]
impl Default for Mp2F12Settings {
    fn default() -> Self {
        Self {
            gamma: 1.0,           // PySCF mp2f12_slow's example value; not basis-tuned
            cabs_threshold: 1e-8, // PySCF find_cabs's lindep default
            frozen_core: None,    // all-electron; frozen core is refused
        }
    }
}

/// The reference an MP2-F12 run is taken over: a converged closed-shell RHF
/// in the orbital basis.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// The molecule, for the nuclear attraction over the RI basis.
    pub molecule: &'a Molecule,
    /// The orbital basis the reference was converged in.
    pub basis: &'a BasisSet,
    /// MO coefficients, `nbf × nmo`.
    pub coefficients: &'a Matrix<f64>,
    /// Canonical orbital energies.
    pub orbital_energies: &'a [f64],
    /// Doubly occupied orbitals.
    pub occupied: usize,
}

/// What the complementary auxiliary basis came out as.
#[derive(Debug, Clone, PartialEq)]
pub struct CabsInfo {
    /// Name of the auxiliary basis joined to the OBS.
    pub auxiliary: String,
    /// Orbital-basis functions.
    pub obs_functions: usize,
    /// Functions of the RI space (OBS plus auxiliary).
    pub ri_functions: usize,
    /// CABS orbitals retained.
    pub retained: usize,
    /// Smallest retained eigenvalue of the projected auxiliary overlap.
    pub smallest_retained: f64,
    /// The threshold that was applied.
    pub threshold: f64,
}

/// What an MP2-F12 calculation produced. Energies in Hartree.
#[derive(Debug, Clone)]
pub struct Mp2F12Result {
    /// Conventional MP2 in the orbital basis.
    pub mp2: Mp2Result,
    /// The explicitly correlated pair correction, fixed amplitudes,
    /// approximation 3C: including [`Self::ebc_coupling`].
    pub f12: f64,
    /// The part of [`Self::f12`] from the coupling to the conventional
    /// doubles through the virtual-CABS Fock block; `f12 − ebc_coupling` is
    /// approximation 3*C, which assumes the extended Brillouin condition.
    pub ebc_coupling: f64,
    /// The CABS singles correction.
    pub cabs_singles: f64,
    /// `mp2.correlation + f12 + cabs_singles`.
    pub correlation: f64,
    /// The geminal exponent used.
    pub gamma: f64,
    /// Largest `|g(r) − f(r)|` of the Gaussian fit, from
    /// [`Geminal::slater_deviation`].
    pub geminal_deviation: f64,
    /// The CABS.
    pub cabs: CabsInfo,
    /// Error budget: MP2's method term, the remaining basis error, the
    /// RI/CABS incompleteness and the geminal fit.
    pub budget: Budget,
}

/// Row-major dense matrix: the coefficient blocks the transformations use.
#[derive(Debug, Clone)]
pub(crate) struct Coef {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<f64>,
}

impl Coef {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    pub(crate) fn from_matrix(m: &Matrix<f64>, cols: std::ops::Range<usize>) -> Self {
        let mut out = Self::zeros(m.rows(), cols.len());
        for i in 0..m.rows() {
            for (k, j) in cols.clone().enumerate() {
                out.data[i * out.cols + k] = m.get(i, j);
            }
        }
        out
    }
    pub(crate) fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }
    pub(crate) fn set(&mut self, i: usize, j: usize, value: f64) {
        self.data[i * self.cols + j] = value;
    }
    /// `selfᵀ · a · self` for a square row-major `a`.
    pub(crate) fn sandwich(&self, a: &Coef) -> Coef {
        let (n, m) = (self.rows, self.cols);
        let mut half = Coef::zeros(n, m);
        for i in 0..n {
            for k in 0..n {
                let aik = a.at(i, k);
                if aik == 0.0 {
                    continue;
                }
                for j in 0..m {
                    half.data[i * m + j] += aik * self.at(k, j);
                }
            }
        }
        let mut out = Coef::zeros(m, m);
        for i in 0..n {
            for p in 0..m {
                let c = self.at(i, p);
                if c == 0.0 {
                    continue;
                }
                for q in 0..m {
                    out.data[p * m + q] += c * half.at(i, q);
                }
            }
        }
        out
    }
}

/// A dense four-index array, row-major.
#[derive(Debug, Clone)]
pub(crate) struct T4 {
    pub(crate) d: [usize; 4],
    pub(crate) v: Vec<f64>,
}

impl T4 {
    fn zeros(d: [usize; 4]) -> Self {
        Self {
            d,
            v: vec![0.0; d.iter().product()],
        }
    }
    fn index(&self, a: usize, b: usize, c: usize, e: usize) -> usize {
        ((a * self.d[1] + b) * self.d[2] + c) * self.d[3] + e
    }
    fn at(&self, a: usize, b: usize, c: usize, e: usize) -> f64 {
        self.v[self.index(a, b, c, e)]
    }
    fn add(&mut self, a: usize, b: usize, c: usize, e: usize, value: f64) {
        let i = self.index(a, b, c, e);
        self.v[i] += value;
    }

    /// Contract axis `axis` with `c` (`d[axis] × m`): `out[.., p, ..] =
    /// Σ_a c[a, p] self[.., a, ..]`.
    fn contract(&self, axis: usize, c: &Coef) -> T4 {
        debug_assert_eq!(self.d[axis], c.rows);
        let pre: usize = self.d[..axis].iter().product();
        let post: usize = self.d[axis + 1..].iter().product();
        let mut d = self.d;
        d[axis] = c.cols;
        let mut out = T4::zeros(d);
        for x in 0..pre {
            for a in 0..c.rows {
                let from = &self.v[(x * c.rows + a) * post..(x * c.rows + a + 1) * post];
                for p in 0..c.cols {
                    let w = c.at(a, p);
                    if w == 0.0 {
                        continue;
                    }
                    let to = &mut out.v[(x * c.cols + p) * post..(x * c.cols + p + 1) * post];
                    for (t, f) in to.iter_mut().zip(from) {
                        *t += w * f;
                    }
                }
            }
        }
        out
    }

    pub(crate) fn transform(ctx: &Ctx, ao: Vec<f64>, d: [usize; 4], c: [&Coef; 4]) -> Result<T4> {
        let mut t = T4 { d, v: ao };
        for (axis, coef) in c.iter().enumerate().rev() {
            ctx.check_cancelled()?;
            t = t.contract(axis, coef);
        }
        Ok(t)
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The checks on the reference and settings; returns `nmo`.
fn check(reference: &Reference<'_>, settings: &Mp2F12Settings) -> Result<usize> {
    if reference.molecule.multiplicity != 1 {
        return Err(QError::Unsupported {
            what: "open-shell MP2-F12".into(),
            hint: Some(
                "MP2-F12 here is closed shell only (a restricted reference with multiplicity 1)"
                    .into(),
            ),
        });
    }
    if matches!(settings.frozen_core, Some(n) if n > 0) {
        return Err(QError::Unsupported {
            what: "frozen-core MP2-F12".into(),
            hint: Some("MP2-F12 correlates every occupied orbital; omit frozen_core".into()),
        });
    }
    if !(settings.cabs_threshold.is_finite() && settings.cabs_threshold > 0.0) {
        return Err(invalid(
            "method.f12.cabs_threshold",
            format!(
                "must be finite and positive; got {}",
                settings.cabs_threshold
            ),
        ));
    }
    let nbf = reference.basis.n_functions();
    let nmo = reference.coefficients.cols();
    if reference.coefficients.rows() != nbf
        || reference.orbital_energies.len() != nmo
        || reference.occupied == 0
        || reference.occupied >= nmo
    {
        return Err(invalid(
            "reference",
            format!(
                "coefficients {}x{}, {} orbital energies and {} occupied orbitals do not form a \
                 closed-shell reference with a virtual space over {nbf} basis functions",
                reference.coefficients.rows(),
                nmo,
                reference.orbital_energies.len(),
                reference.occupied
            ),
        ));
    }
    Ok(nmo)
}

/// The CABS in the RI basis: `(N × ncabs` coefficients, smallest kept
/// eigenvalue`)`.
pub(crate) fn cabs(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    n: usize,
    threshold: f64,
) -> Result<(Coef, f64)> {
    let total = overlap.rows();
    let na = total - n;
    let block = |rows: std::ops::Range<usize>, cols: std::ops::Range<usize>| {
        let mut out = Matrix::zeros(rows.len(), cols.len());
        for (i, r) in rows.clone().enumerate() {
            for (j, c) in cols.clone().enumerate() {
                out.set(i, j, overlap.get(r, c));
            }
        }
        out
    };
    // S_oo⁻¹ S_oa through the eigenvectors of S_oo (positive definite).
    let (w, u) = eigh(ctx, &block(0..n, 0..n))?;
    if w[0] <= 0.0 {
        return Err(QError::Numeric {
            operation: "mp2_f12::cabs".into(),
            message: format!(
                "the orbital-basis overlap is not positive definite ({:e})",
                w[0]
            ),
        });
    }
    let s_oa = block(0..n, n..total);
    let mut solve = Matrix::<f64>::zeros(n, na); // S_oo⁻¹ S_oa
    for (k, &wk) in w.iter().enumerate() {
        for a in 0..na {
            let mut proj = 0.0;
            for i in 0..n {
                proj += u.get(i, k) * s_oa.get(i, a);
            }
            proj /= wk;
            for i in 0..n {
                solve.set(i, a, solve.get(i, a) + u.get(i, k) * proj);
            }
        }
    }
    let mut projected = block(n..total, n..total);
    for a in 0..na {
        for b in 0..na {
            let mut s = 0.0;
            for i in 0..n {
                s += s_oa.get(i, a) * solve.get(i, b);
            }
            projected.set(a, b, projected.get(a, b) - s);
        }
    }
    // Symmetrise the rounding away before the solver checks symmetry.
    for a in 0..na {
        for b in 0..a {
            let mean = 0.5 * (projected.get(a, b) + projected.get(b, a));
            projected.set(a, b, mean);
            projected.set(b, a, mean);
        }
    }
    let (values, vectors) = eigh(ctx, &projected)?;
    let kept: Vec<usize> = (0..na).filter(|&k| values[k] > threshold).collect();
    if kept.is_empty() {
        return Err(QError::Unsupported {
            what: "MP2-F12 without a complementary auxiliary basis".into(),
            hint: Some(format!(
                "no direction of the auxiliary basis survives projection out of the orbital \
                 basis at threshold {threshold:e}; a proper CABS cannot be built"
            )),
        });
    }
    let smallest = kept
        .iter()
        .map(|&k| values[k])
        .fold(f64::INFINITY, f64::min);
    let mut out = Coef::zeros(total, kept.len());
    for (col, &k) in kept.iter().enumerate() {
        let scale = 1.0 / values[k].sqrt();
        for a in 0..na {
            let c2 = vectors.get(a, k) * scale;
            out.set(n + a, col, c2);
            for i in 0..n {
                out.set(i, col, out.at(i, col) - solve.get(i, a) * c2);
            }
        }
    }
    Ok((out, smallest))
}

/// Closed-shell MP2-F12/3C(FIX) (fixed SP amplitudes, approximation C for
/// `B`, coupling to the conventional doubles) with CABS singles.
///
/// # Errors
/// Refuses open-shell molecules, frozen core, an inconsistent reference, a
/// reference whose occupied Fock block (rebuilt here) is not diagonal with
/// the given orbital energies, and an auxiliary basis that adds nothing to
/// the orbital basis; propagates integral, memory and cancellation failures.
#[allow(
    clippy::too_many_lines,
    reason = "the intermediates are read against one another and against the module equations"
)]
pub fn run(
    ctx: &Ctx,
    reference: Reference<'_>,
    auxiliary: &BasisSet,
    settings: Mp2F12Settings,
) -> Result<Mp2F12Result> {
    let ctx = ctx.child("corr/mp2_f12");
    let nmo = check(&reference, &settings)?;
    let geminal = Geminal::slater(settings.gamma)?;
    let obs = reference.basis;
    let n = obs.n_functions();
    let o = reference.occupied;
    let union = BasisSet {
        shells: obs
            .shells
            .iter()
            .chain(&auxiliary.shells)
            .cloned()
            .collect(),
        name: format!("{} + {}", obs.name, auxiliary.name),
    };
    let total = union.n_functions();

    // One-electron operators over the RI basis, and the CABS.
    let engine = MdEngine::new();
    let one = |operator| {
        engine.one_electron(
            &ctx,
            reference.molecule,
            &union,
            operator,
            Derivative::Value,
        )
    };
    let overlap = one(OneElectronOperator::Overlap)?;
    let kinetic = one(OneElectronOperator::Kinetic)?;
    let nuclear = one(OneElectronOperator::NuclearAttraction)?;
    let (cabs, smallest) = cabs(&ctx, &overlap, n, settings.cabs_threshold)?;
    let ncabs = cabs.cols;
    let np = nmo + ncabs;

    // RI orbitals: the OBS MOs then the CABS, over the RI basis.
    let mut ri = Coef::zeros(total, np);
    for i in 0..n {
        for p in 0..nmo {
            ri.set(i, p, reference.coefficients.get(i, p));
        }
    }
    for i in 0..total {
        for c in 0..ncabs {
            ri.set(i, nmo + c, cabs.at(i, c));
        }
    }
    let mo = Coef::from_matrix(reference.coefficients, 0..nmo);
    let occ = Coef::from_matrix(reference.coefficients, 0..o);

    // Fock operator over the RI basis from the occupied density.
    let mut density = Coef::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut d = 0.0;
            for i in 0..o {
                d += occ.at(mu, i) * occ.at(nu, i);
            }
            density.set(mu, nu, 2.0 * d);
        }
    }
    let uoou = f12::run(&ctx, Operator::Coulomb, [&union, obs, obs, &union])?;
    let uuoo = f12::run(&ctx, Operator::Coulomb, [&union, &union, obs, obs])?;
    let mut coulomb = Coef::zeros(total, total);
    let mut exchange = Coef::zeros(total, total);
    for p in 0..total {
        for q in 0..total {
            let (mut j, mut k) = (0.0, 0.0);
            for mu in 0..n {
                for nu in 0..n {
                    let d = density.at(mu, nu);
                    j += uuoo[((p * total + q) * n + mu) * n + nu] * d;
                    k += uoou[((p * n + mu) * n + nu) * total + q] * d;
                }
            }
            coulomb.set(p, q, j);
            exchange.set(p, q, 0.5 * k);
        }
    }
    drop(uuoo);
    let ao = |m: &Matrix<f64>| {
        let mut out = Coef::zeros(total, total);
        for p in 0..total {
            for q in 0..total {
                out.set(p, q, m.get(p, q));
            }
        }
        out
    };
    let (t_ao, v_ao) = (ao(&kinetic), ao(&nuclear));
    let mut core_coulomb = Coef::zeros(total, total); // h + J = T + V_ne + J
    for (h, ((t, v), j)) in core_coulomb
        .data
        .iter_mut()
        .zip(t_ao.data.iter().zip(&v_ao.data).zip(&coulomb.data))
    {
        *h = t + v + j;
    }
    let core_coulomb = ri.sandwich(&core_coulomb);
    let k_ri = ri.sandwich(&exchange);
    let mut fock = core_coulomb.clone(); // F = h + J − K
    for (f, k) in fock.data.iter_mut().zip(&k_ri.data) {
        *f -= k;
    }

    // The reference must be canonical RHF in the OBS: the occupied block of
    // the rebuilt Fock matrix is diagonal with the given energies.
    for i in 0..o {
        for j in 0..o {
            let f = fock.at(i, j);
            let expected = if i == j {
                reference.orbital_energies[i]
            } else {
                0.0
            };
            if (f - expected).abs() > 1e-6 {
                return Err(invalid(
                    "reference",
                    format!(
                        "the occupied Fock block rebuilt over the orbital basis has F[{i},{j}] = \
                         {f:.8}, not {expected:.8}: the reference is not a converged canonical \
                         RHF in this basis"
                    ),
                ));
            }
        }
    }

    // Conventional MP2 in the OBS, from the (oo|oo) block of the Coulomb array.
    let mut eri = vec![0.0; n * n * n * n];
    for mu in 0..n {
        for nu in 0..n {
            for la in 0..n {
                for si in 0..n {
                    eri[((mu * n + nu) * n + la) * n + si] =
                        uoou[((mu * n + nu) * n + la) * total + si];
                }
            }
        }
    }
    let mp2 = mp2::run(
        &ctx,
        &eri,
        reference.coefficients,
        reference.orbital_energies,
        o,
        Mp2Settings::default(),
    )?;
    drop(eri);

    // (P i|q j) over RI orbitals P, OBS MOs q.
    let mut uooo = vec![0.0; total * n * n * n];
    for p in 0..total {
        for mu in 0..n {
            for nu in 0..n {
                for si in 0..n {
                    uooo[((p * n + mu) * n + nu) * n + si] =
                        uoou[((p * n + mu) * n + nu) * total + si];
                }
            }
        }
    }
    drop(uoou);
    let w = T4::transform(&ctx, uooo, [total, n, n, n], [&ri, &occ, &mo, &occ])?;
    let v_piqj = |p: usize, i: usize, q: usize, j: usize| w.at(p, i, q, j);

    // Geminal integrals.
    let r = T4::transform(
        &ctx,
        f12::run(
            &ctx,
            Operator::Geminal(&geminal),
            [obs, &union, obs, &union],
        )?,
        [n, total, n, total],
        [&occ, &ri, &occ, &ri],
    )?; // r(m,P,n,Q) = (mP|g|nQ)
    let z = T4::transform(
        &ctx,
        f12::run(
            &ctx,
            Operator::GeminalSquared(&geminal),
            [&union, obs, obs, obs],
        )?,
        [total, n, n, n],
        [&ri, &occ, &occ, &occ],
    )?; // z(P,a,b,c) = (Pa|g²|bc)
    let y = T4::transform(
        &ctx,
        f12::run(&ctx, Operator::GeminalCoulomb(&geminal), [obs; 4])?,
        [n; 4],
        [&occ; 4],
    )?;
    let tau = T4::transform(
        &ctx,
        f12::run(&ctx, Operator::GeminalGradientSquared(&geminal), [obs; 4])?,
        [n; 4],
        [&occ; 4],
    )?;
    ctx.check_cancelled()?;

    let oooo = [o; 4];
    let cabs_range = nmo..np;
    let virtuals = o..nmo;

    // V and X.
    let mut v = T4::zeros(oooo);
    let mut x = T4::zeros(oooo);
    for m in 0..o {
        for i in 0..o {
            for nn in 0..o {
                for j in 0..o {
                    let (mut sv, mut sx) = (y.at(m, i, nn, j), z.at(m, i, nn, j));
                    for p in 0..nmo {
                        for q in 0..nmo {
                            let g = r.at(m, p, nn, q);
                            sv -= g * v_piqj(p, i, q, j);
                            sx -= g * r.at(i, p, j, q);
                        }
                    }
                    for l in 0..o {
                        for c in cabs_range.clone() {
                            let g = r.at(m, l, nn, c);
                            sv -= g * v_piqj(c, j, l, i); // (li|cj) = (cj|li)
                            sx -= g * r.at(l, i, j, c);
                            let g = r.at(m, c, nn, l);
                            sv -= g * v_piqj(c, i, l, j);
                            sx -= g * r.at(i, c, l, j);
                        }
                    }
                    v.add(m, i, nn, j, sv);
                    x.add(m, i, nn, j, sx);
                }
            }
        }
    }

    // B, term by term (module documentation); every Fock operator includes
    // the kinetic energy.
    let mut b = T4::zeros(oooo);
    // ½ [Σ_P (mi|g²|Pj) (h+J)_nP + transpose], h = T + V_ne.
    let mut hz = T4::zeros(oooo);
    for m in 0..o {
        for i in 0..o {
            for nn in 0..o {
                for j in 0..o {
                    let mut s = 0.0;
                    for p in 0..np {
                        s += z.at(p, j, m, i) * core_coulomb.at(nn, p);
                    }
                    hz.add(m, i, nn, j, s);
                }
            }
        }
    }
    // Σ_P r(m,P,n,Q) K_PR, then contracted with r(i,R,j,Q).
    let mut rk = T4::zeros([o, np, o, np]);
    for m in 0..o {
        for nn in 0..o {
            for q in 0..np {
                for p in 0..np {
                    let g = r.at(m, p, nn, q);
                    if g == 0.0 {
                        continue;
                    }
                    for rr in 0..np {
                        rk.add(m, rr, nn, q, g * k_ri.at(p, rr));
                    }
                }
            }
        }
    }
    // Σ_P r(m,P,n,k) F_PQ, contracted with r(i,Q,k,j).
    let mut rf = T4::zeros([o, np, o, o]);
    for m in 0..o {
        for nn in 0..o {
            for k in 0..o {
                for p in 0..np {
                    let g = r.at(m, p, nn, k);
                    for q in 0..np {
                        let idx = rf.index(m, q, nn, k);
                        rf.v[idx] += g * fock.at(p, q);
                    }
                }
            }
        }
    }
    let mut tmp1 = T4::zeros(oooo);
    ctx.check_cancelled()?;
    for m in 0..o {
        for i in 0..o {
            for nn in 0..o {
                for j in 0..o {
                    let mut s = 0.5 * (hz.at(m, i, nn, j) + hz.at(i, m, j, nn));
                    for rr in 0..np {
                        for q in 0..np {
                            s -= rk.at(m, rr, nn, q) * r.at(i, rr, j, q);
                        }
                    }
                    for q in 0..np {
                        for k in 0..o {
                            s -= rf.at(m, q, nn, k) * r.at(i, q, k, j);
                        }
                    }
                    for c in cabs_range.clone() {
                        for l in 0..o {
                            let mut a = 0.0;
                            for k in 0..o {
                                a += r.at(m, k, nn, c) * fock.at(k, l);
                            }
                            s += a * r.at(l, i, j, c);
                        }
                    }
                    for a in virtuals.clone() {
                        for q in 0..nmo {
                            let mut t = 0.0;
                            for p in 0..nmo {
                                t += r.at(m, p, nn, a) * fock.at(p, q);
                            }
                            s -= t * r.at(i, q, j, a);
                        }
                    }
                    let mut u = 0.0;
                    for c in cabs_range.clone() {
                        for p in 0..np {
                            let mut t = 0.0;
                            for k in 0..o {
                                t += r.at(m, k, nn, c) * fock.at(k, p);
                            }
                            u += t * r.at(i, p, j, c);
                        }
                    }
                    for bb in virtuals.clone() {
                        for p in 0..nmo {
                            let mut t = 0.0;
                            for c in cabs_range.clone() {
                                t += r.at(m, c, nn, bb) * fock.at(c, p);
                            }
                            u += t * r.at(i, p, j, bb);
                        }
                    }
                    tmp1.add(m, i, nn, j, u);
                    b.add(m, i, nn, j, s);
                }
            }
        }
    }
    let mut bsym = T4::zeros(oooo);
    for m in 0..o {
        for i in 0..o {
            for nn in 0..o {
                for j in 0..o {
                    let one = b.at(m, i, nn, j) - tmp1.at(m, i, nn, j) - tmp1.at(i, m, j, nn);
                    let other = b.at(nn, j, m, i) - tmp1.at(nn, j, m, i) - tmp1.at(j, nn, i, m);
                    bsym.add(m, i, nn, j, one + other + tau.at(m, i, nn, j));
                }
            }
        }
    }

    // Fixed amplitudes t(m,i,n,j) = t⟨mn|ij⟩ of the SP ansatz.
    let amplitude = |m: usize, i: usize, nn: usize, j: usize| {
        if m == i && nn == j && m == nn {
            0.5
        } else if m == i && nn == j {
            0.375
        } else if m == j && nn == i {
            0.125
        } else {
            0.0
        }
    };
    let contract = |a: &T4, m: usize, i: usize, nn: usize, j: usize| {
        let mut s = 0.0;
        for k in 0..o {
            for l in 0..o {
                let t = amplitude(m, k, nn, l);
                if t != 0.0 {
                    s += t * a.at(k, i, l, j);
                }
            }
        }
        s
    };
    let eps = reference.orbital_energies;

    // Coupling to the conventional doubles through the virtual-CABS Fock
    // block (approximation 3C; dropping it is 3*C, the extended Brillouin
    // condition): C(k,l,a,b) = Σ_c ⟨kl|g|ac⟩ f_bc + ⟨kl|g|cb⟩ f_ac.
    let nvir = nmo - o;
    let mut coupling = T4::zeros([o, o, nvir, nvir]);
    for k in 0..o {
        for l in 0..o {
            for a in 0..nvir {
                for bb in 0..nvir {
                    let mut s = 0.0;
                    for c in cabs_range.clone() {
                        s += r.at(k, o + a, l, c) * fock.at(o + bb, c)
                            + r.at(k, c, l, o + bb) * fock.at(o + a, c);
                    }
                    coupling.add(k, l, a, bb, s);
                }
            }
        }
    }
    let gap = |i: usize, j: usize, a: usize, bb: usize| eps[o + a] + eps[o + bb] - eps[i] - eps[j];
    // V − Σ_ab C(m,n,a,b) (ia|jb) / Δ_ij^ab.
    let mut v_coupled = v.clone();
    for m in 0..o {
        for i in 0..o {
            for nn in 0..o {
                for j in 0..o {
                    let mut s = 0.0;
                    for a in 0..nvir {
                        for bb in 0..nvir {
                            s += coupling.at(m, nn, a, bb) * v_piqj(o + a, i, o + bb, j)
                                / gap(i, j, a, bb);
                        }
                    }
                    v_coupled.add(m, i, nn, j, -s);
                }
            }
        }
    }
    // Σ_ab C(k,l,a,b) C(i,j,a,b) / Δ_mn^ab, for the pair (m, n).
    let cc = |m: usize, nn: usize, k: usize, l: usize, i: usize, j: usize| {
        let mut s = 0.0;
        for a in 0..nvir {
            for bb in 0..nvir {
                s += coupling.at(k, l, a, bb) * coupling.at(i, j, a, bb) / gap(m, nn, a, bb);
            }
        }
        s
    };

    let mut fixed = 0.0; // 3*C: no coupling
    let mut f12_energy = 0.0; // 3C
    for m in 0..o {
        for i in 0..o {
            for nn in 0..o {
                for j in 0..o {
                    let (t, t_bar) = (amplitude(m, i, nn, j), amplitude(nn, i, m, j));
                    if t == 0.0 && t_bar == 0.0 {
                        continue;
                    }
                    let tb = contract(&bsym, m, i, nn, j);
                    let tx = contract(&x, m, i, nn, j);
                    let mut tcc = 0.0;
                    for k in 0..o {
                        for l in 0..o {
                            let tk = amplitude(m, k, nn, l);
                            if tk != 0.0 {
                                tcc += tk * cc(m, nn, k, l, i, j);
                            }
                        }
                    }
                    let common = 2.0 * tb * t
                        - tb * t_bar
                        - (eps[m] + eps[nn]) * (2.0 * tx * t - tx * t_bar);
                    let vv = v.at(m, i, nn, j);
                    let vc = v_coupled.at(m, i, nn, j);
                    fixed += 4.0 * vv * t - 2.0 * vv * t_bar + common;
                    f12_energy +=
                        4.0 * vc * t - 2.0 * vc * t_bar + common - (2.0 * tcc * t - tcc * t_bar);
                }
            }
        }
    }
    let ebc_coupling = f12_energy - fixed;

    // CABS singles: semicanonical virtual + CABS block of the full Fock.
    let nv = np - o;
    let mut fvv = Matrix::zeros(nv, nv);
    for a in 0..nv {
        for c in 0..nv {
            let mean = 0.5 * (fock.at(o + a, o + c) + fock.at(o + c, o + a));
            fvv.set(a, c, mean);
        }
    }
    let (eps_v, u_v) = eigh(&ctx, &fvv)?;
    let mut cabs_singles = 0.0;
    for (i, &ei) in eps.iter().enumerate().take(o) {
        for (a, &ea) in eps_v.iter().enumerate() {
            let mut f = 0.0;
            for c in 0..nv {
                f += fock.at(i, o + c) * u_v.get(c, a);
            }
            let denominator = ei - ea;
            if denominator.is_nan() || denominator >= 0.0 {
                return Err(QError::Numeric {
                    operation: "mp2_f12::cabs_singles".into(),
                    message: format!(
                        "a semicanonical virtual or CABS level {ea:.6} lies at or below occupied \
                         level {ei:.6}"
                    ),
                });
            }
            cabs_singles += 2.0 * f * f / denominator;
        }
    }

    let correlation = mp2.correlation + f12_energy + cabs_singles;
    let geminal_deviation = geminal.slater_deviation().unwrap_or(0.0);
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        source: Some("MP2 method error, as for conventional MP2: half the correlation".into()),
        ..ErrorTerm::symmetric(
            TermKind::Method,
            0.5 * (mp2.correlation + f12_energy).abs(),
            ConfidenceBasis::Heuristic,
        )
    });
    budget.push(ErrorTerm {
        source: Some(
            "remaining orbital-basis incompleteness of fixed-amplitude MP2-F12: a quarter of \
             the F12 correction (heuristic, not calibrated)"
                .into(),
        ),
        ..ErrorTerm::symmetric(
            TermKind::Basis,
            0.25 * f12_energy.abs(),
            ConfidenceBasis::Heuristic,
        )
    });
    budget.push(ErrorTerm {
        source: Some(format!(
            "RI/CABS incompleteness: the RI space is OBS + {} ({ncabs} CABS orbitals), not an \
             OptRI CABS; a tenth of the F12 and CABS-singles corrections (heuristic)",
            auxiliary.name
        )),
        ..ErrorTerm::symmetric(
            TermKind::Factorization,
            0.1 * (f12_energy.abs() + cabs_singles.abs()),
            ConfidenceBasis::Heuristic,
        )
    });
    budget.push(ErrorTerm {
        source: Some(format!(
            "geminal-fit error: STG-6G misses -exp(-gamma r)/gamma by up to {geminal_deviation:.2e} \
             (relative {:.2e} at coalescence), applied to the F12 correction (heuristic)",
            geminal_deviation * settings.gamma
        )),
        ..ErrorTerm::symmetric(
            TermKind::Numeric,
            geminal_deviation * settings.gamma * f12_energy.abs(),
            ConfidenceBasis::Heuristic,
        )
    });

    Ok(Mp2F12Result {
        mp2,
        f12: f12_energy,
        ebc_coupling,
        cabs_singles,
        correlation,
        gamma: settings.gamma,
        geminal_deviation,
        cabs: CabsInfo {
            auxiliary: auxiliary.name.clone(),
            obs_functions: n,
            ri_functions: total,
            retained: ncabs,
            smallest_retained: smallest,
            threshold: settings.cabs_threshold,
        },
        budget,
    })
}
