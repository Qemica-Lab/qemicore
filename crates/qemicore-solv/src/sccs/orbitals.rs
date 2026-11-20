//! Basis-function values and gradients at grid points.
//!
//! The density-based continuum reads the electron density and its gradient
//! at the points of a uniform box, and returns potentials on
//! the same points as Fock matrices. The evaluator of `qemicore-dft` is above
//! this crate, so this is a small one of its own: contracted Cartesian
//! Gaussians in the basis crate's canonical order and normalisation
//! ([`qemicore_basis::ordering::cartesian_components`],
//! [`qemicore_basis::Shell::component_norm`]), transformed to real solid
//! harmonics by [`qemicore_basis::Shell::transform`] for pure shells. A test
//! holds the values equal to `qemicore_ints::magnetic::values_at`.
//!
//! A shell is skipped at a point beyond its radius: the distance at which
//! the largest of `|c_p| r^l exp(−α_p r²)` over its primitives falls below
//! [`NEGLIGIBLE`].

use qemicore_basis::BasisSet;
use qemicore_basis::ordering::cartesian_components;

/// Magnitude below which a shell's functions are treated as zero.
pub(crate) const NEGLIGIBLE: f64 = 1e-14;

#[derive(Debug, Clone)]
struct ShellData {
    centre: [f64; 3],
    powers: Vec<(u32, u32, u32)>,
    norms: Vec<f64>,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
    /// `cart × size` transform, `None` for a Cartesian shell.
    transform: Option<Vec<f64>>,
    offset: usize,
    size: usize,
    radius2: f64,
}

/// The basis, prepared for evaluation at points.
#[derive(Debug, Clone)]
pub(crate) struct Orbitals {
    shells: Vec<ShellData>,
    functions: usize,
}

/// The nonzero functions at one point: their indices, values and gradients,
/// in AO order.
#[derive(Debug, Clone, Default)]
pub(crate) struct AtPoint {
    pub(crate) index: Vec<usize>,
    pub(crate) value: Vec<f64>,
    pub(crate) gradient: Vec<[f64; 3]>,
}

impl AtPoint {
    fn clear(&mut self) {
        self.index.clear();
        self.value.clear();
        self.gradient.clear();
    }
}

fn power(x: f64, n: i64) -> f64 {
    if n < 0 {
        0.0
    } else {
        (0..n).fold(1.0, |acc, _| acc * x)
    }
}

/// `x^n` and the derivative of `xⁿ exp(−αx²)` with the Gaussian factor
/// removed: `X0 = xⁿ`, `X1 = n xⁿ⁻¹ − 2αxⁿ⁺¹`.
fn factors(x: f64, n: u32, alpha: f64) -> [f64; 2] {
    let m = i64::from(n);
    [
        power(x, m),
        f64::from(n) * power(x, m - 1) - 2.0 * alpha * power(x, m + 1),
    ]
}

impl Orbitals {
    pub(crate) fn new(basis: &BasisSet) -> Self {
        let offsets = basis.shell_offsets();
        let shells = basis
            .shells
            .iter()
            .zip(offsets)
            .map(|(shell, offset)| {
                let powers = cartesian_components(shell.l);
                let norms = powers
                    .iter()
                    .map(|&(i, j, k)| shell.component_norm(i, j, k))
                    .collect();
                // The radius beyond which every primitive is negligible.
                let mut radius: f64 = 0.0;
                for (&a, &c) in shell.exponents.iter().zip(&shell.coefficients) {
                    let mut r: f64 = 0.0;
                    let l = i32::try_from(shell.l).unwrap_or(i32::MAX);
                    loop {
                        r += 0.05;
                        let bound = c.abs() * r.powi(l).max(1.0) * (-a * r * r).exp();
                        if bound < NEGLIGIBLE || r > 200.0 {
                            break;
                        }
                    }
                    radius = radius.max(r);
                }
                ShellData {
                    centre: [shell.center.x, shell.center.y, shell.center.z],
                    powers,
                    norms,
                    exponents: shell.exponents.clone(),
                    coefficients: shell.coefficients.clone(),
                    transform: shell.pure.then(|| shell.transform()),
                    offset,
                    size: shell.size(),
                    radius2: radius * radius,
                }
            })
            .collect();
        Self {
            shells,
            functions: basis.n_functions(),
        }
    }

    pub(crate) fn functions(&self) -> usize {
        self.functions
    }

    /// The nonzero functions at `p`, with their gradients.
    pub(crate) fn at(&self, p: [f64; 3], out: &mut AtPoint) {
        out.clear();
        let mut cart_v = Vec::new();
        let mut cart_g: Vec<[f64; 3]> = Vec::new();
        for shell in &self.shells {
            let d = [
                p[0] - shell.centre[0],
                p[1] - shell.centre[1],
                p[2] - shell.centre[2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 > shell.radius2 {
                continue;
            }
            let nc = shell.powers.len();
            cart_v.clear();
            cart_v.resize(nc, 0.0);
            cart_g.clear();
            cart_g.resize(nc, [0.0; 3]);
            for (&alpha, &coefficient) in shell.exponents.iter().zip(&shell.coefficients) {
                let e = coefficient * (-alpha * r2).exp();
                if e == 0.0 {
                    continue;
                }
                for (c, &(i, j, k)) in shell.powers.iter().enumerate() {
                    let fx = factors(d[0], i, alpha);
                    let fy = factors(d[1], j, alpha);
                    let fz = factors(d[2], k, alpha);
                    let scale = e * shell.norms[c];
                    cart_v[c] += scale * fx[0] * fy[0] * fz[0];
                    cart_g[c][0] += scale * fx[1] * fy[0] * fz[0];
                    cart_g[c][1] += scale * fx[0] * fy[1] * fz[0];
                    cart_g[c][2] += scale * fx[0] * fy[0] * fz[1];
                }
            }
            match &shell.transform {
                None => {
                    for c in 0..nc {
                        out.index.push(shell.offset + c);
                        out.value.push(cart_v[c]);
                        out.gradient.push(cart_g[c]);
                    }
                }
                Some(t) => {
                    let to = shell.size;
                    for q in 0..to {
                        let mut v = 0.0;
                        let mut g = [0.0; 3];
                        for a in 0..nc {
                            let w = t[a * to + q];
                            v += w * cart_v[a];
                            for x in 0..3 {
                                g[x] += w * cart_g[a][x];
                            }
                        }
                        out.index.push(shell.offset + q);
                        out.value.push(v);
                        out.gradient.push(g);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;
    use qemicore_mol::{Atom, Molecule, Point};

    fn basis(name: &str) -> BasisSet {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.2217)).unwrap(),
                Atom::new("H", Point::bohr(0.0, 1.4309, -0.8867)).unwrap(),
                Atom::new("H", Point::bohr(0.0, -1.4309, -0.8867)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        BasisSet::build(name, &mol).unwrap()
    }

    #[test]
    fn values_match_the_engine_and_derivatives_match_differences() {
        let ctx = Ctx::new();
        for name in ["6-31g*", "cc-pvdz"] {
            let basis = basis(name);
            let orbitals = Orbitals::new(&basis);
            let n = orbitals.functions();
            let mut at = AtPoint::default();
            let dense = |p: [f64; 3], at: &mut AtPoint| {
                orbitals.at(p, at);
                let mut v = vec![0.0; n];
                let mut g = vec![[0.0; 3]; n];
                for (q, &i) in at.index.iter().enumerate() {
                    v[i] = at.value[q];
                    g[i] = at.gradient[q];
                }
                (v, g)
            };
            for p in [[0.3, -0.4, 0.9], [1.1, 0.7, -1.3], [-0.2, 2.0, 0.4]] {
                let reference = qemicore_ints::magnetic::values_at(&ctx, &basis, p).unwrap();
                let (v, g) = dense(p, &mut at);
                let h = 1e-4;
                for mu in 0..n {
                    assert!((v[mu] - reference[mu]).abs() < 1e-12, "{name} {mu}");
                    for a in 0..3 {
                        let mut plus = p;
                        plus[a] += h;
                        let mut minus = p;
                        minus[a] -= h;
                        let (vp, ..) = dense(plus, &mut at);
                        let (vm, ..) = dense(minus, &mut at);
                        let numeric = (vp[mu] - vm[mu]) / (2.0 * h);
                        assert!((g[mu][a] - numeric).abs() < 1e-6, "{name} {mu} {a}");
                    }
                }
            }
        }
    }
}
