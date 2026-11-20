//! Contracted Gaussian shells.
//!
//! Normalization is applied once, here, at construction: primitives are
//! normalized individually and the contraction is then scaled so the contracted
//! function has unit self-overlap. Doing it anywhere else — or twice — produces
//! integrals that are wrong by a smooth factor, which looks like a bad basis
//! rather than a bug.

use qemicore_common::{QError, Result};
use qemicore_mol::Point;
use serde::{Deserialize, Serialize};

/// A contracted Gaussian shell centred on one atom.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shell {
    /// Angular momentum: 0 = s, 1 = p, 2 = d.
    pub l: u32,
    /// Primitive exponents, in Bohr^-2.
    pub exponents: Vec<f64>,
    /// Contraction coefficients, already including primitive normalization and
    /// the contracted-function scaling.
    pub coefficients: Vec<f64>,
    /// Centre, in Bohr.
    pub center: Point,
    /// Index of the atom this shell belongs to.
    pub atom: usize,
    /// Whether this shell's functions are the `2l+1` real solid harmonics
    /// rather than the `(l+1)(l+2)/2` Cartesian monomials.
    ///
    /// `#[serde(default)]` because it arrived after the type: a `Shell`
    /// serialized before this field existed was Cartesian, and `false` is what
    /// that means. Without the attribute, replaying any recorded job would fail
    /// to deserialize.
    ///
    /// It is a property of the *basis set*, recorded in the `.qbas` file and
    /// carried here — never inferred. See [`crate::format::Harmonic`].
    #[serde(default)]
    pub pure: bool,
}

impl Shell {
    /// Build a shell from raw basis-set-library data and normalize it.
    ///
    /// `raw_coefficients` are the library values, which are defined against
    /// *normalized* primitives — the convention used by the Basis Set Exchange
    /// and by every published STO-3G/def2 table.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] on a length mismatch, an empty
    /// contraction, or a non-positive exponent. (An earlier phase also refused
    /// `l > 0`; the general-angular-momentum engine removed that bound, and
    /// this doc outlived it — the audit caught the stale claim.)
    pub fn new(
        l: u32,
        exponents: Vec<f64>,
        raw_coefficients: &[f64],
        center: Point,
        atom: usize,
    ) -> Result<Self> {
        if exponents.len() != raw_coefficients.len() {
            return Err(QError::InvalidInput {
                field: "basis.shell".into(),
                message: format!(
                    "{} exponents but {} coefficients",
                    exponents.len(),
                    raw_coefficients.len()
                ),
            });
        }
        if exponents.is_empty() {
            return Err(QError::InvalidInput {
                field: "basis.shell".into(),
                message: "shell has no primitives".into(),
            });
        }
        if let Some(bad) = exponents.iter().find(|e| **e <= 0.0) {
            return Err(QError::InvalidInput {
                field: "basis.shell".into(),
                message: format!("exponent {bad} must be positive"),
            });
        }
        // Step 1: fold each primitive's normalization into its coefficient.
        //
        // Library coefficients are defined against primitives normalized in the
        // (l,0,0) sense, which is the Basis Set Exchange convention and the one
        // every published table uses:
        //     N_l(a) = (2a/pi)^(3/4) * sqrt( (4a)^l / (2l-1)!! )
        // For l = 0 this reduces to (2a/pi)^(3/4), matching the s-only path.
        let lf = f64::from(l);
        let mut coefficients: Vec<f64> = exponents
            .iter()
            .zip(raw_coefficients)
            .map(|(&a, &c)| {
                c * (2.0 * a / std::f64::consts::PI).powf(0.75)
                    * ((4.0 * a).powf(lf / 2.0) / double_factorial_odd(l).sqrt())
            })
            .collect();

        // Step 2: scale so the contracted (l,0,0) function has unit self-overlap.
        // <g_i|g_j> for that component = (2l-1)!! / (2(a_i+a_j))^l * (pi/(a_i+a_j))^(3/2).
        let mut norm_sq = 0.0;
        for i in 0..exponents.len() {
            for j in 0..exponents.len() {
                let p = exponents[i] + exponents[j];
                norm_sq += coefficients[i] * coefficients[j] * double_factorial_odd(l)
                    / (2.0 * p).powf(lf)
                    * (std::f64::consts::PI / p).powf(1.5);
            }
        }
        if norm_sq <= 0.0 {
            return Err(QError::InvalidInput {
                field: "basis.shell".into(),
                message: "contraction has non-positive norm".into(),
            });
        }
        let scale = 1.0 / norm_sq.sqrt();
        for c in &mut coefficients {
            *c *= scale;
        }

        Ok(Self {
            l,
            exponents,
            coefficients,
            center,
            atom,
            pure: false,
        })
    }

    /// A shell whose functions are the `2l+1` real solid harmonics.
    ///
    /// Same data and same normalization as [`Shell::new`] — the exponents and
    /// contraction coefficients of a basis set do not depend on which angular
    /// functions it is defined against, which is exactly what makes running the
    /// wrong convention invisible in the data and why the file has to say.
    ///
    /// A separate constructor rather than a sixth positional argument: nine call
    /// sites reading `Shell::new(2, exps, coeffs, pos, idx, true)` would say
    /// nothing about what `true` meant.
    ///
    /// # Errors
    /// As [`Shell::new`].
    pub fn new_pure(
        l: u32,
        exponents: Vec<f64>,
        raw_coefficients: &[f64],
        center: Point,
        atom: usize,
    ) -> Result<Self> {
        Ok(Self {
            pure: true,
            ..Self::new(l, exponents, raw_coefficients, center, atom)?
        })
    }

    /// Number of basis functions this shell contributes to the AO index.
    ///
    /// `2l+1` for a pure shell, `(l+1)(l+2)/2` for a Cartesian one. **This is
    /// the choke point**: [`crate::BasisSet::n_functions`] and
    /// [`crate::BasisSet::shell_offsets`] are defined solely in terms of it, and
    /// every `nbf` in the SCF and DFT stacks flows from those two.
    ///
    /// Which is also why it is dangerous. Integral kernels build **Cartesian**
    /// blocks and use this as the block stride when scattering. If this returns
    /// the pure count while a kernel still produces a Cartesian block, the
    /// scatter reads the wrong elements of that block *entirely in bounds* — for
    /// four `d` shells the largest index reached is 624 against a block of
    /// `6⁴ = 1296` — so nothing panics, the matrices stay symmetric, the SCF
    /// converges, and the numbers are wrong. Every kernel must transform its
    /// block before it scatters; see [`Shell::cart_size`].
    #[must_use]
    pub fn size(&self) -> usize {
        if self.pure {
            crate::ordering::pure_size(self.l)
        } else {
            self.cart_size()
        }
    }

    /// Number of Cartesian components, which is the dimension the integral
    /// kernels actually work in regardless of [`Shell::pure`].
    ///
    /// Scratch sizing and block strides *inside* a kernel want this; anything
    /// indexing the AO dimension wants [`Shell::size`].
    #[must_use]
    pub fn cart_size(&self) -> usize {
        crate::ordering::cartesian_size(self.l)
    }

    /// The `cart_size × size` transformation onto this shell's functions.
    ///
    /// The identity for a Cartesian shell, so a caller can apply it
    /// unconditionally — but [`Shell::pure`] is public precisely so the hot
    /// paths can skip the work instead.
    #[must_use]
    pub fn transform(&self) -> Vec<f64> {
        if self.pure {
            crate::ordering::cart_to_pure(self.l)
        } else {
            let n = self.cart_size();
            let mut identity = vec![0.0; n * n];
            for a in 0..n {
                identity[a * n + a] = 1.0;
            }
            identity
        }
    }

    /// Number of primitives.
    #[must_use]
    pub fn n_primitives(&self) -> usize {
        self.exponents.len()
    }

    /// Extra factor for the Cartesian component `x^i y^j z^k` of this shell.
    ///
    /// The contraction is normalized for `(l,0,0)` (see [`Shell::new`]), and the
    /// other components of the same shell differ in self-overlap by
    /// `(2i-1)!!(2j-1)!!(2k-1)!! / (2l-1)!!`. This returns the square root of the
    /// reciprocal, so every Cartesian function ends up normalized.
    ///
    /// It is `1` for s and p, and first bites at d — where `d_xy` picks up the
    /// familiar `sqrt(3)` relative to `d_xx`. Forgetting it produces a basis
    /// that looks fine for H and C-H systems and is quietly wrong the moment a
    /// d function appears.
    #[must_use]
    pub fn component_norm(&self, i: u32, j: u32, k: u32) -> f64 {
        debug_assert_eq!(i + j + k, self.l, "component does not belong to this shell");
        (double_factorial_odd(self.l)
            / (double_factorial_odd(i) * double_factorial_odd(j) * double_factorial_odd(k)))
        .sqrt()
    }
}

/// `(2n-1)!!` as a float, with `(-1)!! = 1`.
///
/// Grows fast but stays exact in `f64` well past any angular momentum a basis
/// set uses: `(2*20-1)!! ~ 8e21`, and `l = 6` (i functions) needs only `10395`.
#[must_use]
pub fn double_factorial_odd(n: u32) -> f64 {
    let mut acc = 1.0;
    let mut k = 2 * i64::from(n);
    while k >= 3 {
        acc *= (k - 1) as f64;
        k -= 2;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// STO-3G hydrogen 1s.
    fn h_1s() -> Shell {
        Shell::new(
            0,
            vec![3.425_250_91, 0.623_913_73, 0.168_855_40],
            &[0.154_328_97, 0.535_328_14, 0.444_634_54],
            Point::bohr(0.0, 0.0, 0.0),
            0,
        )
        .expect("h 1s")
    }

    /// The whole point of the two-step normalization: self-overlap must be 1.
    #[test]
    fn contracted_shell_has_unit_self_overlap() {
        let s = h_1s();
        let mut overlap = 0.0;
        for i in 0..s.n_primitives() {
            for j in 0..s.n_primitives() {
                let p = s.exponents[i] + s.exponents[j];
                overlap +=
                    s.coefficients[i] * s.coefficients[j] * (std::f64::consts::PI / p).powf(1.5);
            }
        }
        assert!((overlap - 1.0).abs() < 1e-12, "self-overlap = {overlap}");
    }

    #[test]
    fn s_shell_holds_one_function() {
        assert_eq!(h_1s().size(), 1);
    }

    #[test]
    fn mismatched_lengths_are_rejected() {
        let err = Shell::new(0, vec![1.0, 2.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0)
            .expect_err("must reject");
        assert_eq!(err.code(), "INVALID_INPUT");
    }

    #[test]
    fn negative_exponent_is_rejected() {
        let err = Shell::new(0, vec![-1.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0)
            .expect_err("must reject");
        assert_eq!(err.code(), "INVALID_INPUT");
    }

    #[test]
    fn double_factorial_matches_the_definition() {
        // (-1)!! = 1, 1!! = 1, 3!! = 3, 5!! = 15, 7!! = 105, 9!! = 945, 11!! = 10395
        for (n, want) in [
            (0, 1.0),
            (1, 1.0),
            (2, 3.0),
            (3, 15.0),
            (4, 105.0),
            (5, 945.0),
            (6, 10395.0),
        ] {
            assert!(
                (double_factorial_odd(n) - want).abs() < 1e-9,
                "(2*{n}-1)!! = {}, expected {want}",
                double_factorial_odd(n)
            );
        }
    }

    /// Every Cartesian component of every shell must have unit self-overlap once
    /// `component_norm` is applied. This is the property that makes the overlap
    /// matrix come out with ones on the diagonal, and it is where a
    /// general-`l` normalization goes wrong if it goes wrong at all.
    #[test]
    fn all_cartesian_components_normalize_to_unity() {
        for l in 0..=4_u32 {
            let shell = Shell::new(
                l,
                vec![1.7, 0.6, 0.19],
                &[0.15, 0.53, 0.44],
                Point::bohr(0.0, 0.0, 0.0),
                0,
            )
            .unwrap_or_else(|e| panic!("l = {l}: {e}"));

            for (i, j, k) in crate::ordering::cartesian_components(l) {
                // <g|g> for x^i y^j z^k over a contraction, in closed form.
                let mut overlap = 0.0;
                for a in 0..shell.n_primitives() {
                    for b in 0..shell.n_primitives() {
                        let p = shell.exponents[a] + shell.exponents[b];
                        overlap += shell.coefficients[a]
                            * shell.coefficients[b]
                            * double_factorial_odd(i)
                            * double_factorial_odd(j)
                            * double_factorial_odd(k)
                            / (2.0 * p).powi(i32::try_from(l).expect("small l"))
                            * (std::f64::consts::PI / p).powf(1.5);
                    }
                }
                let n = shell.component_norm(i, j, k);
                assert!(
                    (n * n * overlap - 1.0).abs() < 1e-12,
                    "l={l} component ({i},{j},{k}): normalized self-overlap = {}",
                    n * n * overlap
                );
            }
        }
    }

    /// The classic d-shell factor: `d_xy` carries `sqrt(3)` relative to `d_xx`.
    /// Getting this wrong is invisible until a d function appears.
    #[test]
    fn d_shell_has_the_expected_sqrt_three() {
        let d = Shell::new(2, vec![1.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).expect("d shell");
        assert!((d.component_norm(2, 0, 0) - 1.0).abs() < 1e-12);
        assert!((d.component_norm(1, 1, 0) - 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn shell_sizes_follow_angular_momentum() {
        for (l, size) in [(0, 1), (1, 3), (2, 6), (3, 10)] {
            let shell =
                Shell::new(l, vec![1.0], &[1.0], Point::bohr(0.0, 0.0, 0.0), 0).expect("shell");
            assert_eq!(shell.size(), size, "l = {l}");
        }
    }
}
