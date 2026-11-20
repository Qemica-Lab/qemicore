//! Radial quadrature for atom-centred grids.
//!
//! The integrand is `f(r) r²` on `[0, ∞)`, and what makes it hard is that it is
//! sharply peaked near the nucleus and has a long exponential tail. A uniform
//! rule wastes points on both ends.
//!
//! Mura–Knowles maps `[0, 1)` onto `[0, ∞)` with `r = −R ln(1 − x³)`. The cube
//! clusters points near the nucleus where the density varies fastest, and the
//! logarithm stretches the tail so the exponential decay is resolved by a
//! handful of nodes. `x` comes from the Gauss–Legendre rule, so the accuracy of
//! the underlying quadrature is inherited rather than re-derived.

use super::quadrature::gauss_legendre_on;

/// Radial scale for most elements, in Bohr.
const DEFAULT_SCALE: f64 = 5.0;

/// Radial scale for the alkali and alkaline-earth metals, whose valence density
/// reaches much further out.
const DIFFUSE_SCALE: f64 = 7.0;

/// Radii and weights for `∫₀^∞ f(r) r² dr ≈ Σ wᵢ f(rᵢ)`.
///
/// The `r²` Jacobian is folded into the weights, so callers integrate `f`
/// directly and cannot forget it.
#[derive(Debug, Clone)]
pub struct RadialGrid {
    /// Radii, in Bohr, ascending.
    pub radii: Vec<f64>,
    /// Weights, with `r²` and the mapping Jacobian included.
    pub weights: Vec<f64>,
}

impl RadialGrid {
    /// An `n`-point Mura–Knowles grid for the given nuclear charge.
    #[must_use]
    pub fn mura_knowles(n: usize, z: u32) -> Self {
        let scale = radial_scale(z);
        // The Gauss rule runs on the open interval; `x = 1` maps to infinity and
        // `x = 0` to the nucleus, and Gauss–Legendre never lands on either.
        let (nodes, weights) = gauss_legendre_on(n, 0.0, 1.0);

        let mut radii = Vec::with_capacity(n);
        let mut out = Vec::with_capacity(n);
        for (x, w) in nodes.iter().zip(weights.iter()) {
            let cube = x * x * x;
            let r = -scale * (1.0 - cube).ln();
            // dr/dx = 3 R x² / (1 − x³).
            let jacobian = 3.0 * scale * x * x / (1.0 - cube);
            radii.push(r);
            out.push(w * r * r * jacobian);
        }
        Self {
            radii,
            weights: out,
        }
    }

    /// An `n`-point Mura–Knowles grid on uniform nodes for the given nuclear
    /// charge: the radial rule of [`super::GridScheme::Lebedev`].
    ///
    /// The same map as [`RadialGrid::mura_knowles`], `r = −R ln(1 − x³)` with
    /// the same scales, but with `x` at the `n` midpoints `(i + ½)/n` of
    /// `(0, 1)` and the weight `1/n` — the rule Mura and Knowles' map was
    /// designed for (theirs has the nodes `i/(n + 1)`; this is the midpoint
    /// form PySCF's `radi.mura_knowles` uses, with PySCF's 5.2 Bohr scale
    /// replaced by the published 5.0). The transformed integrand and all its
    /// derivatives vanish at both ends, which is when an equally spaced rule
    /// converges faster than any power of `n`; a Gauss–Legendre rule on the
    /// same map does not have that property and spends its nodes clustering
    /// at ends where the map has already clustered them.
    ///
    /// Measured on PySCF's functionals at a fixed converged PBE/cc-pVTZ
    /// density, on unpruned 590-point shells against 500 shells, error in
    /// the exchange-correlation energy in Eh (water / N₂ / H₂S / LiF):
    ///
    /// | shells | PBE, Gauss nodes | PBE, uniform | r²SCAN, Gauss nodes | r²SCAN, uniform |
    /// |---|---|---|---|---|
    /// | 60 | 1e-6 / 2e-6 / 2e-5 / 5e-6 | 2e-8 / 5e-7 / 4e-7 / 3e-6 | 3e-4 / 8e-5 / 4e-4 / 2e-4 | 4e-6 / 4e-5 / 9e-5 / 8e-6 |
    /// | 75 | 1e-7 / 4e-7 / 1e-6 / 6e-6 | 3e-8 / 2e-7 / 1e-8 / 1e-6 | 4e-5 / 1e-4 / 3e-5 / 4e-5 | 7e-7 / 5e-7 / 3e-6 / 4e-7 |
    /// | 90 | 6e-8 / 2e-7 / 2e-8 / 2e-6 | 3e-8 / 1e-7 / 5e-9 / 5e-7 | 3e-5 / 5e-5 / 2e-4 / 7e-7 | 6e-7 / 5e-6 / 4e-6 / 1e-6 |
    /// | 150 | 3e-8 / 1e-7 / 1e-10 / 5e-7 | 3e-8 / 1e-7 / 9e-11 / 5e-7 | 3e-7 / 4e-6 / 4e-6 / 1e-6 | 1e-8 / 8e-7 / 5e-7 / 5e-7 |
    ///
    /// SCAN on the same grids stays between 6e-6 and 1e-4 Eh at 150 uniform
    /// shells and between 2e-6 and 5e-5 at 200 (Gauss nodes: 1e-5 to 7e-4 and
    /// 3e-5 to 2e-4): its radial convergence is the functional's own, and no
    /// radial rule tried removes it. The Treutler–Ahlrichs M4 map on
    /// Chebyshev nodes was measured beside these, with `ξ = 1` and with the
    /// published per-element `ξ`, and was no better than the uniform rule for
    /// any functional (r²SCAN at 90 shells: 4e-6 / 1e-5 / 9e-6).
    #[must_use]
    pub fn mura_knowles_uniform(n: usize, z: u32) -> Self {
        let scale = radial_scale(z);
        let count = n as f64;
        let mut radii = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let x = (i as f64 + 0.5) / count;
            let cube = x * x * x;
            let r = -scale * (1.0 - cube).ln();
            // dr/dx = 3 R x² / (1 − x³), on nodes of weight 1/n.
            let jacobian = 3.0 * scale * x * x / (1.0 - cube);
            radii.push(r);
            weights.push(r * r * jacobian / count);
        }
        Self { radii, weights }
    }

    /// Number of radial shells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.radii.len()
    }

    /// Whether the grid has no shells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.radii.is_empty()
    }
}

/// Mura–Knowles radial scale, in Bohr.
///
/// Groups 1 and 2 through the fourth row (Li, Be, Na, Mg, K, Ca) take
/// [`DIFFUSE_SCALE`], every other element [`DEFAULT_SCALE`], as Mura and
/// Knowles chose them. Reviewed for the fourth
/// row when the grid reached krypton (2026-10-20): K and Ca were already in
/// the diffuse list; the 3d metals and Ga–Kr take the default, because their
/// valence shells are no more diffuse than the third row's and the cube in
/// the mapping already clusters points at the tighter 1s–3p cores. PySCF's
/// `mura_knowles` keeps the same two groups with 7 and 5.2. The presets do not
/// raise the radial count for heavier rows as some codes do; the fourth-row
/// fixtures state the agreement this gives.
///
/// Rb–La and Hf–Rn (2026-10-26, valence atoms under the def2 ECP) take the
/// default, Rb, Sr, Cs and Ba included, as in PySCF (whose diffuse list also
/// stops at Ca). The group rule was tried and measured instead: on PySCF's
/// PBE, evaluated on this grid's own points and weights, the medium preset's
/// error against a converged (level 9 / (300, 974)) reference is −1.0e-6
/// (Rb), −5.9e-7 (CsH) and +3.4e-6 Eh (SrH) at scale 5 against −5.1e-6,
/// +7.3e-6 and +3.5e-6 Eh at scale 7, and both scales agree to 1.3e-8 Eh on
/// the fine preset. An ECP alkali's pseudo-valence density has no core to
/// stretch the tail against, so the wider map only thins the valence region.
fn radial_scale(z: u32) -> f64 {
    match z {
        3 | 4 | 11 | 12 | 19 | 20 => DIFFUSE_SCALE,
        _ => DEFAULT_SCALE,
    }
}

/// Radial shells of an atom of element `z` on a grid whose setting is
/// `radial`.
///
/// Hydrogen and helium take five sixths of the setting, rounded up; every
/// other element takes the setting.
///
/// # Why five sixths, and why no more for the heavier rows
///
/// A first form of the Lebedev scheme gave hydrogen two thirds of the
/// setting and each row after the second 5, 15, 20 and 25 shells more, the
/// proportions of PySCF's `gen_grid.RAD_GRIDS`. Both were measured against
/// the product grid they replace, whose every atom has the setting's count
/// (`examples/grid_study.rs`, `levels`; the MC-PDFT comparison is
/// `qemicore-corr`'s `tests/mcpdft.rs` on the same grids):
///
/// - Two thirds is too few where hydrogen is the molecule. The on-top energy
///   of H₂ (tPBE on a (2, 2) CASSCF, cc-pVDZ) stood 9.5e-6, 5.0e-7 and
///   2.6e-7 Eh from a (250, 77) grid on the coarse, medium and fine levels,
///   against 5.7e-6, 6.6e-8 and 5.7e-8 on the product grid; with five sixths
///   it stands at 2.3e-6, 3.3e-8 and 5.4e-8, and with the full count at
///   4.1e-6, 4.6e-8 and 2.6e-8, no better for a fifth more points. Water's
///   and methanol's energies do not tell the three apart.
/// - Five sixths for the second row as well is too few: water's
///   self-consistent SVWN and B3LYP energies on the medium level then stand
///   8.7e-7 and 7.7e-7 Eh from the limit where the product grid has 7.1e-7
///   and 4.5e-7, and the largest gradient component 1.5e-5 Eh/Bohr against
///   5e-6. With the full count they stand at 4e-8 and 5e-8.
/// - The rows after the second need no more than the setting to stay inside
///   the product grid's error: hydrogen sulfide on the medium level, sulfur
///   at sixty shells, has PBE and B3LYP at 1.2e-6 and 8.6e-7 Eh against
///   1.4e-5 and 2.8e-6, and five more shells change neither the size of
///   those nor the gradient's (7.6e-6 and 8.9e-6 Eh/Bohr against 5.8e-5).
///   The extra shells were cost with nothing measured behind them.
#[must_use]
pub fn shells(radial: usize, z: u32) -> usize {
    match z {
        0..=2 => radial.saturating_mul(5).div_ceil(6),
        _ => radial,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integrate(grid: &RadialGrid, f: impl Fn(f64) -> f64) -> f64 {
        grid.radii
            .iter()
            .zip(grid.weights.iter())
            .map(|(r, w)| w * f(*r))
            .sum()
    }

    /// `∫₀^∞ e^{-ar} r² dr = 2/a³`: the shape of a 1s density, and the case the
    /// mapping is designed for.
    ///
    /// The tolerances are measured rather than hoped for, because the rule is
    /// not uniformly accurate across decay rates. At 80 points:
    ///
    /// | `a` | relative error |
    /// |---|---|
    /// | 0.5 | 1.4e-7 |
    /// | 1   | 6.5e-14 |
    /// | 2   | 2.2e-16 |
    /// | 6   | 3.7e-16 |
    ///
    /// The diffuse end is the hard one: `a = 0.5` puts appreciable density past
    /// 30 Bohr, where the logarithmic mapping has stretched the nodes far apart.
    /// It still converges — 6.4e-9 by 160 points — but a grid sized for tight
    /// core densities is not automatically converged for diffuse valence ones,
    /// and that is worth stating rather than papering over with one loose bound.
    #[test]
    fn an_exponential_integrates_to_its_closed_form() {
        for (a, tolerance) in [(0.5_f64, 1e-6), (1.0, 1e-12), (2.0, 1e-14), (6.0, 1e-14)] {
            let grid = RadialGrid::mura_knowles(80, 1);
            let got = integrate(&grid, |r| (-a * r).exp());
            let want = 2.0 / (a * a * a);
            let error = (got - want).abs() / want;
            assert!(
                error < tolerance,
                "a={a}: got {got:.12}, want {want:.12}, relative error {error:e}"
            );
        }
    }

    /// The diffuse case must keep converging, not merely be within a loose
    /// bound. Without this the tolerance above would hide a rule that had
    /// stalled.
    #[test]
    fn the_diffuse_case_keeps_converging() {
        let want = 2.0 / 0.125;
        let mut previous = f64::INFINITY;
        for n in [40usize, 80, 160] {
            let grid = RadialGrid::mura_knowles(n, 1);
            let error = (integrate(&grid, |r| (-0.5 * r).exp()) - want).abs() / want;
            assert!(
                error < previous * 0.2,
                "n={n}: error {error:e} is not a clear improvement on {previous:e}"
            );
            previous = error;
        }
        assert!(previous < 1e-8, "160 points still gives {previous:e}");
    }

    /// `∫₀^∞ e^{-ar²} r² dr = √π / (4 a^{3/2})`: the shape of a Gaussian basis
    /// function, which is what actually gets integrated.
    #[test]
    fn a_gaussian_integrates_to_its_closed_form() {
        for a in [0.1_f64, 1.0, 30.0] {
            let grid = RadialGrid::mura_knowles(80, 1);
            let got = integrate(&grid, |r| (-a * r * r).exp());
            let want = std::f64::consts::PI.sqrt() / (4.0 * a.powf(1.5));
            let error = (got - want).abs() / want;
            assert!(
                error < 1e-8,
                "a={a}: got {got:.12}, want {want:.12}, rel {error:e}"
            );
        }
    }

    /// Accuracy must improve as points are added. A grid that had stopped
    /// converging would still pass a single-size tolerance check.
    #[test]
    fn accuracy_improves_with_more_points() {
        let want = 2.0;
        let mut previous = f64::INFINITY;
        for n in [20, 40, 80] {
            let grid = RadialGrid::mura_knowles(n, 1);
            let error = (integrate(&grid, |r| (-r).exp()) - want).abs();
            assert!(
                error < previous,
                "n={n}: error {error:e} did not improve on {previous:e}"
            );
            previous = error;
        }
    }

    /// The uniform rule against the same closed forms, at the shell counts
    /// the named levels give a second-row atom.
    ///
    /// Relative errors, measured:
    ///
    /// | shells | `e^{-r/2}` | `e^{-r}` | `e^{-6r}` | `e^{-r²}` | `e^{-30r²}` | `e^{-10⁴r²}` |
    /// |---|---|---|---|---|---|---|
    /// | 35 | 5.8e-3 | 1.3e-5 | 7e-15 | 2e-12 | 7e-12 | 2.4e-3 |
    /// | 60 | 1.9e-3 | 1.0e-6 | < 1e-15 | < 1e-15 | < 1e-15 | 4.3e-7 |
    /// | 90 | 8.3e-4 | 1.5e-7 | < 1e-15 | < 1e-15 | < 1e-15 | 1.2e-11 |
    ///
    /// The first two columns are the tail and nothing else: the outermost
    /// shell of sixty sits at 18.5 Bohr (`−5 ln(1 − x³)` at
    /// `x = 1 − 1/120`), and `e^{-r} r²` still has a part in a million of
    /// its integral beyond. The Gauss nodes of [`RadialGrid::mura_knowles`]
    /// reach 33 Bohr at the same count, which is why that rule gives 6.5e-14
    /// for `e^{-r}` at 80 shells. A density decays as `e^{-2√(2I) r}`, so
    /// `e^{-r}` is an ionisation energy of an eighth of a Hartree: a neutral
    /// molecule's density is far inside that, an alkali atom takes the
    /// longer scale, and the tail of an anion in a diffuse basis is the case
    /// to check on a finer level. Inside the tail the rule is exact to
    /// rounding by sixty shells where the Gauss nodes needed more.
    #[test]
    fn the_uniform_rule_integrates_exponentials_and_gaussians() {
        let exponential = |a: f64| 2.0 / (a * a * a);
        let gaussian = |a: f64| std::f64::consts::PI.sqrt() / (4.0 * a.powf(1.5));
        for (n, tolerances) in [
            (35_usize, [1e-2, 3e-5, 1e-13, 1e-11, 3e-11, 5e-3]),
            (60, [4e-3, 2e-6, 1e-14, 1e-14, 1e-14, 1e-6]),
            (90, [2e-3, 3e-7, 1e-14, 1e-14, 1e-14, 3e-11]),
        ] {
            let grid = RadialGrid::mura_knowles_uniform(n, 8);
            let errors = [
                (integrate(&grid, |r| (-0.5 * r).exp()) / exponential(0.5) - 1.0).abs(),
                (integrate(&grid, |r| (-r).exp()) / exponential(1.0) - 1.0).abs(),
                (integrate(&grid, |r| (-6.0 * r).exp()) / exponential(6.0) - 1.0).abs(),
                (integrate(&grid, |r| (-r * r).exp()) / gaussian(1.0) - 1.0).abs(),
                (integrate(&grid, |r| (-30.0 * r * r).exp()) / gaussian(30.0) - 1.0).abs(),
                (integrate(&grid, |r| (-1e4 * r * r).exp()) / gaussian(1e4) - 1.0).abs(),
            ];
            println!("{n}: {errors:?}");
            for (error, tolerance) in errors.iter().zip(tolerances) {
                assert!(error < &tolerance, "{n} shells: {errors:?}");
            }
        }
    }

    /// Ascending positive radii and positive weights, the diffuse scale
    /// reaching further, as for the Gauss nodes.
    #[test]
    fn the_uniform_rule_is_ascending_and_positive() {
        for z in [1, 8, 11, 26] {
            let grid = RadialGrid::mura_knowles_uniform(60, z);
            assert_eq!(grid.len(), 60);
            assert!(grid.radii[0] > 0.0);
            assert!(grid.radii.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(grid.weights.iter().all(|w| *w > 0.0));
        }
        let far = |z| {
            *RadialGrid::mura_knowles_uniform(60, z)
                .radii
                .last()
                .expect("shell")
        };
        assert!((far(8) - 5.0 * (1.0 - (1.0 - 1.0 / 120.0_f64).powi(3)).ln().abs()).abs() < 1e-12);
        assert!((far(11) / far(8) - 1.4).abs() < 1e-12);
    }

    /// Five sixths of the setting for hydrogen and helium, rounded up, and
    /// the setting for every other element.
    #[test]
    fn hydrogen_and_helium_take_five_sixths_of_the_setting() {
        for (radial, light) in [
            (35_usize, 30_usize),
            (60, 50),
            (75, 63),
            (90, 75),
            (1, 1),
            (6, 5),
            (7, 6),
        ] {
            assert_eq!(shells(radial, 1), light, "radial {radial}");
            assert_eq!(shells(radial, 2), light, "radial {radial}");
            for z in [3_u32, 6, 10, 11, 16, 26, 36, 53, 79, 86] {
                assert_eq!(shells(radial, z), radial, "radial {radial}, Z {z}");
            }
        }
        assert_eq!(shells(usize::MAX, 1), usize::MAX.div_ceil(6));
        assert_eq!(shells(usize::MAX, 26), usize::MAX);
    }

    #[test]
    fn radii_are_positive_and_ascending() {
        let grid = RadialGrid::mura_knowles(40, 6);
        assert!(grid.radii[0] > 0.0);
        for pair in grid.radii.windows(2) {
            assert!(pair[0] < pair[1], "radii are not ascending");
        }
        assert!(grid.weights.iter().all(|w| *w > 0.0), "negative weight");
    }

    /// Alkali metals get the wider scale, which must actually reach further.
    #[test]
    fn diffuse_elements_get_a_longer_tail() {
        let carbon = RadialGrid::mura_knowles(40, 6);
        let sodium = RadialGrid::mura_knowles(40, 11);
        let far = |g: &RadialGrid| g.radii[g.len() - 1];
        assert!(
            far(&sodium) > far(&carbon),
            "sodium's grid ({}) does not reach past carbon's ({})",
            far(&sodium),
            far(&carbon)
        );
    }
}
