//! Angular projections of one contracted shell onto the real harmonics about
//! an ECP centre, `A_{μ,lm}(r) = ∫ dΩ Y_lm(Ω) φ_μ(C + rΩ)`, analytic in angle.
//!
//! With `S = A − C` (AO centre relative to the ECP centre), `d = |S|`,
//!
//! ```text
//! φ(C+rΩ) = Σ_p c_p (rΩ−S)^{ijk} e^{−α_p(r²+d²)} e^{2α_p r S·Ω}
//! e^{k·Ω} = 4π Σ_λ i_λ(|k|) Σ_μ Y_λμ(k̂) Y_λμ(Ω)              (plane-wave expansion)
//! A_lm(r) = Σ_p c_p Σ_{n,λ} r^n e^{−α_p(r−d)²} ĩ_λ(2α_p d r) M[lm][n][λ]
//! M[lm][n][λ] = Σ_{abc, a+b+c=n} binom·(−S)^{ijk−abc} · 4π Σ_μ Y_λμ(Ŝ) ∫Y_lm Y_λμ Ω^{abc}
//! ```
//!
//! (McMurchie and Davidson 1981; the same angular reduction as Flores-Moreno
//! et al. 2006 and Shaw and Hill 2017, here contracted before the radial
//! sum.) `M` depends on geometry only, so it is formed once per shell and
//! site; each radial node then costs one Gaussian and `λ_max+1` scaled Bessel
//! values per primitive. On the ECP centre (`d = 0`) only `λ = 0` survives
//! and `M` reduces to `∫ Y_lm Ω^{ijk} dΩ`, with no `Ŝ` to form.

use super::angular::{self, LM_COUNT, deg, monomial, monomial_index, monomials};
use super::bessel::{self, ORDER_MAX};
use qemicore_basis::Shell;
use qemicore_tensor::dual::Real;

/// Binomial coefficient for the small degrees used here.
fn binomial(n: usize, k: usize) -> f64 {
    let mut value = 1.0;
    for i in 0..k {
        value = value * (n - i) as f64 / (i + 1) as f64;
    }
    value
}

/// One shell's geometry-fixed angular tensor about one ECP centre.
#[derive(Debug)]
pub(super) struct Projector<'a, R> {
    pub(super) shell: &'a Shell,
    /// AO offset of the shell in the basis.
    pub(super) offset: usize,
    /// AO count (pure or Cartesian).
    pub(super) size: usize,
    /// Whether the shell sits on the ECP centre.
    pub(super) on_centre: bool,
    /// `|S|` as a scalar (value channel decides the grid; derivative flows).
    pub(super) distance: R,
    /// Radial window outside which every projection is negligible, in Bohr.
    pub(super) window: (f64, f64),
    /// Projector components evaluated: `(l_max+1)²` of the site.
    pub(super) lm: usize,
    lambda: usize,
    ncart: usize,
    l: usize,
    norms: Vec<f64>,
    transform: Vec<f64>,
    /// `[comp][lm][n][λ]`, flattened.
    tensor: Vec<R>,
}

impl<'a, R: Real> Projector<'a, R> {
    /// Build the tensor. `s` is the AO centre minus the ECP centre; `lproj`
    /// the site's highest projector l; `reach` the ECP radial reach used to
    /// size the negligibility window; `negligible` is `−ln ε`.
    pub(super) fn new(
        shell: &'a Shell,
        offset: usize,
        s: [R; 3],
        lproj: usize,
        reach: f64,
        negligible: f64,
    ) -> Self {
        let l = shell.l as usize;
        let comps = monomials(l);
        let ncart = comps.len();
        let lm = (lproj + 1) * (lproj + 1);
        let d2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
        let on_centre = d2.value() == 0.0;
        let distance = if on_centre { R::ZERO } else { d2.sqrt() };
        let lambda = if on_centre { 0 } else { lproj + l };
        let stride_n = lambda + 1;
        let stride_lm = (l + 1) * stride_n;
        let stride_comp = lm * stride_lm;
        let mut tensor = vec![R::ZERO; ncart * stride_comp];
        let norms: Vec<f64> = comps
            .iter()
            .map(|&[i, j, k]| shell.component_norm(deg(i), deg(j), deg(k)))
            .collect();
        let layout = Layout {
            power: stride_n,
            harmonic: stride_lm,
            component: stride_comp,
        };
        if on_centre {
            for (c, &p) in comps.iter().enumerate() {
                let index = monomial_index(p);
                for lp in 0..=lproj {
                    let single = angular::single(lp, l);
                    for m in 0..=2 * lp {
                        let value = single[m * ncart + index];
                        tensor[c * stride_comp + (lp * lp + m) * stride_lm + l * stride_n] =
                            R::from_f64(value);
                    }
                }
            }
        } else {
            let unit = s.map(|v| v / distance);
            let harmonic = harmonics_at(unit, lambda);
            off_centre(&mut tensor, &comps, s, &harmonic, lproj, layout);
        }
        let window = window(shell, distance.value(), reach, negligible, on_centre);
        Self {
            shell,
            offset,
            size: shell.size(),
            on_centre,
            distance,
            window,
            lm,
            lambda,
            ncart,
            l,
            norms,
            transform: shell.transform(),
            tensor,
        }
    }

    /// Projections at radius `r` into `out[row * lm + (l²+m)]`, rows in the
    /// shell's AO order (pure rows after the transform). No radial measure.
    pub(super) fn evaluate(&self, r: f64, out: &mut [R], cart: &mut Vec<R>) {
        let stride_n = self.lambda + 1;
        let stride_lm = (self.l + 1) * stride_n;
        let stride_comp = self.lm * stride_lm;
        // W[λ] = Σ_p c_p e^{−α_p (r−d)²} ĩ_λ(2 α_p d r)
        let mut w = [R::ZERO; ORDER_MAX + 2];
        let mut bes = [R::ZERO; ORDER_MAX + 2];
        let radius = R::from_f64(r);
        for (&alpha, &c) in self.shell.exponents.iter().zip(&self.shell.coefficients) {
            let a = R::from_f64(alpha);
            let delta = radius - self.distance;
            let envelope = R::from_f64(c) * (-(a * delta * delta)).exp();
            if self.on_centre {
                w[0] += envelope;
            } else {
                bessel::scaled(
                    R::from_f64(2.0) * a * self.distance * radius,
                    self.lambda,
                    &mut bes,
                );
                for (slot, &b) in w.iter_mut().zip(&bes).take(self.lambda + 1) {
                    *slot += envelope * b;
                }
            }
        }
        let mut rn = [R::ONE; angular::SHELL_L_MAX + 1];
        for n in 1..=self.l {
            rn[n] = rn[n - 1] * radius;
        }
        // Cartesian projections, then the shell transform.
        cart.clear();
        cart.resize(self.ncart * self.lm, R::ZERO);
        for c in 0..self.ncart {
            for lm in 0..self.lm {
                let base = c * stride_comp + lm * stride_lm;
                let mut acc = R::ZERO;
                for (n, &power) in rn.iter().enumerate().take(self.l + 1) {
                    let row = &self.tensor[base + n * stride_n..base + n * stride_n + stride_n];
                    let mut inner = R::ZERO;
                    for (&m, &wl) in row.iter().zip(&w) {
                        inner += m * wl;
                    }
                    acc += power * inner;
                }
                cart[c * self.lm + lm] = R::from_f64(self.norms[c]) * acc;
            }
        }
        for row in 0..self.size {
            for lm in 0..self.lm {
                let mut acc = R::ZERO;
                for c in 0..self.ncart {
                    let t = self.transform[c * self.size + row];
                    if t != 0.0 {
                        acc += R::from_f64(t) * cart[c * self.lm + lm];
                    }
                }
                out[row * self.lm + lm] = acc;
            }
        }
    }

    /// On-centre angular coefficients `[row][lm]` (no radial factor), for the
    /// exact one-centre integrals. Only meaningful when `on_centre`.
    pub(super) fn angular_rows(&self) -> Vec<f64> {
        let stride_n = self.lambda + 1;
        let stride_lm = (self.l + 1) * stride_n;
        let stride_comp = self.lm * stride_lm;
        let mut out = vec![0.0; self.size * self.lm];
        for row in 0..self.size {
            for lm in 0..self.lm {
                let mut acc = 0.0;
                for c in 0..self.ncart {
                    acc += self.transform[c * self.size + row]
                        * self.norms[c]
                        * self.tensor[c * stride_comp + lm * stride_lm + self.l * stride_n].value();
                }
                out[row * self.lm + lm] = acc;
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Layout {
    /// Stride of one radial power `n`.
    power: usize,
    /// Stride of one projector component `lm`.
    harmonic: usize,
    /// Stride of one Cartesian component.
    component: usize,
}

/// `Y_λμ(Ŝ)` for every `λ ≤ lambda`.
fn harmonics_at<R: Real>(unit: [R; 3], lambda: usize) -> Vec<Vec<R>> {
    (0..=lambda)
        .map(|degree| {
            let powers: Vec<R> = monomials(degree)
                .iter()
                .map(|&p| monomial(unit, p))
                .collect();
            angular::harmonics(degree)
                .iter()
                .map(|row| {
                    let mut acc = R::ZERO;
                    for (&coefficient, &power) in row.iter().zip(&powers) {
                        if coefficient != 0.0 {
                            acc += R::from_f64(coefficient) * power;
                        }
                    }
                    acc
                })
                .collect()
        })
        .collect()
}

/// `M[comp][lm][n][λ] = Σ_{abc} binom·(−S)^{ijk−abc} · 4π Σ_μ Y_λμ(Ŝ) ∫Y_lm Y_λμ Ω^{abc}`.
fn off_centre<R: Real>(
    tensor: &mut [R],
    comps: &[[usize; 3]],
    s: [R; 3],
    harmonic: &[Vec<R>],
    lproj: usize,
    layout: Layout,
) {
    let lambda = harmonic.len() - 1;
    let four_pi = R::from_f64(4.0 * std::f64::consts::PI);
    let minus: [R; 3] = s.map(|v| -v);
    for (c, &[i, j, k]) in comps.iter().enumerate() {
        for a in 0..=i {
            for b in 0..=j {
                for cc in 0..=k {
                    // A zero factor is not skipped: (−S_x)^1 at S_x = 0 still
                    // carries a tangent.
                    let factor = R::from_f64(binomial(i, a) * binomial(j, b) * binomial(k, cc))
                        * monomial(minus, [i - a, j - b, k - cc])
                        * four_pi;
                    let n = a + b + cc;
                    let index = monomial_index([a, b, cc]);
                    for lp in 0..=lproj {
                        for (degree, row) in
                            harmonic.iter().enumerate().take((lp + n).min(lambda) + 1)
                        {
                            if !(lp + degree + n).is_multiple_of(2) {
                                continue;
                            }
                            let table = angular::triple(lp, degree, n);
                            for m in 0..=2 * lp {
                                let mut q = R::ZERO;
                                for (mu, &y) in row.iter().enumerate() {
                                    let t = table.get(m, mu, index);
                                    if t != 0.0 {
                                        q += y * R::from_f64(t);
                                    }
                                }
                                let slot = c * layout.component
                                    + (lp * lp + m) * layout.harmonic
                                    + n * layout.power
                                    + degree;
                                tensor[slot] += factor * q;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Radial interval outside which `|A_lm(r)|` is below `e^{−negligible}`
/// relative to unit-scale contributions, with a generous polynomial allowance.
fn window(
    shell: &Shell,
    distance: f64,
    reach: f64,
    negligible: f64,
    on_centre: bool,
) -> (f64, f64) {
    let l = f64::from(shell.l);
    let polynomial =
        (4.0 * std::f64::consts::PI * 4.0).ln() + 2.0 * l * (1.0 + distance + reach).ln();
    let mut half: f64 = 0.0;
    for (&alpha, &c) in shell.exponents.iter().zip(&shell.coefficients) {
        let log = negligible + (c.abs().max(1.0)).ln() + polynomial;
        half = half.max((log / alpha).sqrt());
    }
    if on_centre {
        (0.0, half)
    } else {
        ((distance - half).max(0.0), distance + half)
    }
}

/// Largest projector component count, for buffer sizing.
pub(super) const MAX_LM: usize = LM_COUNT;
