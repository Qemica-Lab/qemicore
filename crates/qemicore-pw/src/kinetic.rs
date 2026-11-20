//! The kinetic-energy density on the grid, for functionals that read it.
//!
//! A meta-GGA takes, beside the spin densities and their gradients, the
//! positive orbital kinetic-energy density of each spin,
//!
//! `τ_s(r) = ½ Σ_{k,n} w_k f_{nks} |∇ψ_{nks}(r)|²`,
//!
//! in Hartree/Bohr³. With `ψ(r) = Ω^{-1/2} Σ_G c_G exp(i(k+G)·r)` the three
//! components of `∇ψ` are three more inverse transforms per band, of
//! `(k+G)_α c_G`; the factor `i` drops out of the modulus. Like the density,
//! `τ` is accumulated per k point and spin as an indexed result and folded in
//! order, and on a mesh reduced by the space group it is symmetrised with the
//! density: it is a scalar field and takes the same operation.
//!
//! The derivative `v_τ = ∂e/∂τ` is not part of a local potential. It enters the
//! Hamiltonian as `−½ ∇·(v_τ ∇ψ)` ([`crate::hamiltonian::apply`]; Neumann,
//! Nobes and Handy's generalised Kohn–Sham operator, the form Sun and
//! co-workers use in plane waves), which is the derivative of the grid sum
//! `E_xc = (Ω/N) Σ_j e(r_j)` with respect to the plane-wave coefficients: with
//! `τ` on the grid as above, `∂E_xc/∂c_G* = w f (H_τ c)_G` to rounding. Forces,
//! stress and the two energy expressions of [`crate::scf`] follow from that
//! one statement.
//!
//! # The core
//!
//! With a nonlinear core correction the functional is evaluated on
//! `ρ_valence + ρ_core`. A meta-GGA measures `τ` against the von Weizsäcker
//! bound of that same density, `τ_W = |∇ρ|²/8ρ`, so it needs a core
//! kinetic-energy density consistent with the core density. The published
//! treatments all read one from the pseudopotential data: Sun and co-workers
//! evaluate the plane-wave part of the functional on `τ̃ + τ̃_c` with `τ̃_c`
//! from pseudised core states (their Eqs. 13 and 14), and Bartók and Yates
//! pseudise the core orbitals' kinetic-energy density "in a similar fashion
//! to NLCC of the charge density". The norm-conserving implementation of Yao
//! and Kanai has no core correction at all (as Bartók and Yates describe it).
//! The `.qpp` files here carry a core *density* only, so none of those can be
//! reproduced, and a run on such a species is refused unless the caller picks
//! one of two stand-ins ([`CoreKinetic`]); neither is a published scheme and
//! the result says so.
//!
//! - [`CoreKinetic::Weizsaecker`] adds `τ_core(r) = Σ_a t_a(|r − R_a|)`,
//!   `t_a = ρ_core,a'² / 8ρ_core,a`: the von Weizsäcker kinetic-energy density
//!   of each atom's model core density, superposed. `|∇ρ|²/ρ` is jointly
//!   convex and homogeneous of degree one, hence subadditive, so
//!   `τ_valence + τ_core ≥ τ_W[ρ_valence] + Σ_a τ_W[ρ_core,a] ≥ τ_W[ρ_valence + ρ_core]`:
//!   the functional's variable `α = (τ − τ_W)/τ_unif` stays non-negative, in
//!   the continuum (on the grid both core fields are truncated Fourier series
//!   and the bound holds to that truncation). It is exact for a core that is
//!   one orbital shape outside the radius where the model core was smoothed
//!   (the `1s²` cores of B to F), and a lower bound to the true core
//!   kinetic-energy density otherwise (Al to Ar). It moves rigidly with its
//!   atom, so its force and stress terms are the form-factor sums of the core
//!   density with `t̃_a` for `ρ̃_core,a` and the spin average of `v_τ` for
//!   that of `v_xc`.
//! - [`CoreKinetic::ValenceOnly`] adds nothing: `τ` is the valence orbitals'
//!   alone while the density includes the core. `α` is then too low wherever
//!   the core density matters, and nothing keeps it from going negative,
//!   outside the domain SCAN is defined on (the functional layer evaluates
//!   its `α < 1` branch there as written); Sun and co-workers describe the
//!   same violation arising from independent constructions of the partial
//!   core density and its kinetic-energy density. For silicon it does not
//!   happen — the model core of the bundled file is shallow, and the lowest
//!   `α` on the grid at 18 Ha was measured at 0.14, against 0.16 with the
//!   model above. It is here so the sensitivity of a result to the core
//!   model can be measured, not as a recommendation.
//!
//! The two differ by what the choice is worth. Measured for diamond-structure
//! silicon at 18 Ha on a 4×4×4 mesh (2026-10-14, an optimised build, outside
//! the test suite), from a cubic fit to five lattice constants:
//!
//! | | a₀ (Å) | B (GPa) | indirect gap (eV) |
//! |---|---|---|---|
//! | PBE | 5.480 | 89 | 0.60 |
//! | SCAN, `Weizsaecker` | 5.458 | 94 | 0.71 |
//! | SCAN, `ValenceOnly` | 5.477 | 94 | 0.73 |
//!
//! The total energy per cell differs by 88 mHa between the two models and the
//! lattice constant by 0.018 Å. A SCAN lattice constant of 5.424 Å is
//! tabulated by Bartók and Yates (their Table III, quoting the supplementary
//! material of the SCAN letter): with the bundled PBE pseudopotentials SCAN
//! here recovers about half of the published contraction from PBE with the
//! first model and a tenth with the second. That gap is the uncontrolled
//! approximation the two acknowledgements name, at its measured size for one
//! crystal; it is not an error bar.
//!
//! # The starting point
//!
//! No atomic kinetic-energy density is tabulated, so the first trial is
//! `τ_s = τ_W[ρ_s] + τ_unif[ρ_s]` of the starting valence density, with
//! `τ_unif[ρ_s] = (3/10)(6π²)^{2/3} ρ_s^{5/3}` per spin: `α = 1` everywhere,
//! the slowly-varying limit, where a meta-GGA built on the uniform gas is at
//! its smoothest. It chooses the first trial and nothing else; afterwards the
//! trial `τ` is mixed with the density.
//!
//! # The grid and the cutoff
//!
//! The exchange–correlation energy is a sum over the FFT grid of a nonlinear
//! function of the fields, and SCAN's switching function makes that function
//! stiff near `α = 1` (its documentation in `qemicore-dft` records the
//! molecular price: 350 radial shells against 60). The plane-wave analogue is
//! the density grid, sized from [`crate::scf::Settings::density_grid_factor`]
//! times `4 × cutoff`, and the cutoff itself, which refines that grid as it
//! grows. Both were measured (2026-10-14, an optimised build, outside the
//! test suite; 2×2×2 Γ-centred meshes; `E` the energy per cell in Hartree at
//! the first lattice constant and `ΔE` its difference from the second; W and
//! V are the two core models).
//!
//! Silicon, `a = 10.26` and `10.60` Bohr, 18 Ha, against the grid factor:
//!
//! | factor | grid | `E` PBE | `E` SCAN W | `E` SCAN V | `ΔE` PBE | `ΔE` SCAN W | `ΔE` SCAN V |
//! |---|---|---|---|---|---|---|---|
//! | 1 | 30³ | −8.36833273 | −8.34822693 | −8.43594712 | 0.00440406 | 0.00331109 | 0.00421530 |
//! | 1.5 | 36³ | −8.36833273 | −8.34832841 | −8.43594805 | 0.00440406 | 0.00317943 | 0.00421237 |
//! | 2 | 45³ | −8.36833273 | −8.34825694 | −8.43594720 | 0.00440406 | 0.00325830 | 0.00421328 |
//! | 3 | 50³ | −8.36833273 | −8.34824394 | −8.43594714 | 0.00440406 | 0.00322995 | 0.00421346 |
//!
//! PBE does not move in the eighth decimal: its density is band-limited and
//! the default grid holds it. SCAN with no core kinetic-energy density moves
//! by `1e-6` Hartree in `E` and `3e-6` in `ΔE`. SCAN with the von Weizsäcker
//! core model moves by `1e-4` in both, and not monotonically: `ΔE` is within
//! `8e-5`, `5e-5` and `3e-5` of its factor-3 value at factors 1, 1.5 and 2 —
//! the signature of narrow features, as in the molecular case. The model
//! puts more of the charge the functional sees near `α = 1` (an eighth of it
//! within 0.1, against a seventeenth without the model), where the switching
//! function is stiffest. The core form factors are not the cause: both have
//! decayed to `1e-8` of their value at two thirds of the radius of the
//! default density sphere.
//!
//! Rock-salt lithium hydride, `a = 7.6` and `7.9` Bohr, 37 Ha, where neither
//! element has a core correction and no core model is involved:
//!
//! | factor | grid | `E` PBE | `E` SCAN | `ΔE` PBE | `ΔE` SCAN |
//! |---|---|---|---|---|---|
//! | 1 | 32³ | −7.79205734 | −7.81949110 | 0.00190695 | 0.00174673 |
//! | 1.5 | 40³ | −7.79205735 | −7.81950054 | 0.00190693 | 0.00174588 |
//! | 2 | 45³ | −7.79205735 | −7.81951906 | 0.00190693 | 0.00172595 |
//! | 3 | 54³ | −7.79205735 | −7.81952111 | 0.00190693 | 0.00173651 |
//!
//! PBE again moves by `1e-8`. SCAN moves by `3e-5` in `E` and `2e-5` in `ΔE`,
//! again not monotonically: the sensitivity belongs to the functional, and its
//! size to the system.
//!
//! Silicon at factor 1, against the cutoff (the bundled file's hints
//! for silicon are 14, 18 and 24 Ha, for PBE):
//!
//! | cutoff | grid | `E` PBE | `E` SCAN W | `E` SCAN V | `ΔE` PBE | `ΔE` SCAN W | `ΔE` SCAN V |
//! |---|---|---|---|---|---|---|---|
//! | 12 | 25³ | −8.36801172 | −8.34781775 | −8.43558988 | 0.00441348 | 0.00332460 | 0.00421783 |
//! | 18 | 30³ | −8.36833273 | −8.34822693 | −8.43594712 | 0.00440406 | 0.00331109 | 0.00421530 |
//! | 24 | 36³ | −8.36835406 | −8.34843638 | −8.43601626 | 0.00440384 | 0.00325063 | 0.00421218 |
//! | 36 | 45³ | −8.36836376 | −8.34847531 | −8.43608945 | 0.00440278 | 0.00326130 | 0.00420062 |
//! | 48 | 48³ | −8.36837336 | −8.34862177 | −8.43614014 | 0.00440225 | 0.00319859 | 0.00419497 |
//!
//! Lithium hydride at factor 1 (hints 33, 37 and 41 Ha for lithium):
//!
//! | cutoff | grid | `E` PBE | `E` SCAN | `ΔE` PBE | `ΔE` SCAN |
//! |---|---|---|---|---|---|
//! | 28 | 27³ | −7.79032554 | −7.81759495 | 0.00181946 | 0.00165081 |
//! | 37 | 32³ | −7.79205734 | −7.81949110 | 0.00190695 | 0.00174673 |
//! | 50 | 40³ | −7.79207221 | −7.81953346 | 0.00190556 | 0.00173939 |
//! | 65 | 45³ | −7.79208169 | −7.81957074 | 0.00190527 | 0.00172176 |
//!
//! For silicon, from the normal hint to 48 Ha the PBE energy falls by `4e-5`
//! Hartree and its `ΔE` by `2e-6`; SCAN without the core model by `2e-4` and
//! `2e-5`, five and ten times as much, steadily, although the grid table
//! shows it is not the grid; SCAN with the core model by `4e-4` and `1e-4`,
//! erratically. A
//! functional that reads `|∇ψ|²` weights the short wavelengths of the
//! orbitals more than one that reads the density, so a cutoff chosen for PBE
//! is a coarser basis for SCAN: at the normal hint about 2.6 meV per atom
//! from the 48 Ha value, against PBE's 0.5. Lithium hydride shows the same
//! from its normal hint to 65 Ha: `2e-5` and `2e-6` for PBE, `8e-5` and
//! `2e-5` for SCAN. The ladder of [`crate::ladder`] measures exactly this,
//! and the hints of the bundled files must not be read as converged for a
//! meta-GGA.
//!
//! [`MINIMUM_GRID_FACTOR`] is the smallest factor a functional of `τ` is run
//! at. It is one, the grid of the density cutoff, and that is a statement
//! about the measurement, not a guarantee. The molecular floor is the first
//! grid at which every measured entry is below `1e-5` Hartree; here no factor
//! up to three does that for lithium hydride or for silicon with the core
//! model, the scatter falls slowly and not monotonically, and a factor of
//! three already costs five times the grid points — a floor would promise
//! what it does not deliver. What the default grid leaves is the scatter in
//! the tables: in an energy difference per cell, `3e-6` Hartree for silicon
//! without the core model, `2e-5` for lithium hydride and `1e-4` (about
//! 1 meV per atom) for silicon with it, against PBE's `1e-8`. A run with a
//! functional that declares a stiff integrand (`Functional::minimum_grid`)
//! carries a warning that says so, and `density_grid_factor` is there to
//! measure it.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, fft::Direction};

use crate::{
    basis::{Cell, DenseGrid, Sphere},
    hamiltonian::KBlock,
    system::System,
    xc,
};

/// What stands for the core's kinetic-energy density when a functional of `τ`
/// is evaluated on a density that includes a model core density. See the
/// module documentation; neither choice is a published scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreKinetic {
    /// The von Weizsäcker kinetic-energy density of each atom's model core
    /// density, superposed.
    Weizsaecker,
    /// Nothing: the valence orbitals' `τ` against the full density.
    ValenceOnly,
}

/// Smallest [`crate::scf::Settings::density_grid_factor`] at which a
/// functional of the kinetic-energy density is run.
pub const MINIMUM_GRID_FACTOR: f64 = 1.0;

/// The omitted error term of a functional of `τ` run on pseudopotentials
/// generated with another functional.
pub const FUNCTIONAL_MISMATCH_OMISSION: &str = "meta-GGA on pseudopotentials generated with another functional: an uncontrolled approximation, not estimated";

/// The omitted error term of a stand-in for the core kinetic-energy density.
pub const CORE_KINETIC_OMISSION: &str = "core kinetic-energy density not in the pseudopotential data: a model stands in for it, not estimated";

/// Densities below this, in electrons/Bohr³, start with no kinetic-energy
/// density.
const START_FLOOR: f64 = 1e-12;

/// Add `½ factor Σ_α |F⁻¹[(k+G)_α c_G]|²` of one band to `tau`: its
/// kinetic-energy density when `factor` is the band's weight times `N²/Ω`.
pub(crate) fn accumulate(
    ctx: &Ctx,
    grid: &DenseGrid,
    sphere: &Sphere,
    band: &[Complex],
    factor: f64,
    tau: &mut [f64],
) -> Result<()> {
    for axis in 0..3 {
        let mut field = vec![[0.0, 0.0]; grid.len()];
        for ((c, &index), q) in band.iter().zip(sphere.grid_index()).zip(sphere.q()) {
            field[index] = c.scale(q[axis]).to_pair();
        }
        let real = grid.transform(ctx, &field, Direction::Inverse)?;
        for (t, z) in tau.iter_mut().zip(&real) {
            *t += 0.5 * factor * (z[0] * z[0] + z[1] * z[1]);
        }
    }
    Ok(())
}

/// The first trial kinetic-energy densities for valence spin densities `rho`
/// (one channel: the total density; two: up and down), in the same layout:
/// `τ_W + τ_unif` of each, which is `α = 1` everywhere.
pub(crate) fn start(
    ctx: &Ctx,
    cell: &Cell,
    grid: &DenseGrid,
    rho: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    // One channel holds both spins: τ[ρ] = 2 τ_s[ρ/2].
    let (copies, share) = if rho.len() == 2 {
        (1.0, 1.0)
    } else {
        (2.0, 0.5)
    };
    let fermi = 0.3 * (6.0 * std::f64::consts::PI * std::f64::consts::PI).powf(2.0 / 3.0);
    rho.iter()
        .map(|channel| {
            let gradient = xc::gradient(ctx, cell, grid, channel)?;
            Ok((0..grid.len())
                .map(|j| {
                    let spin = share * channel[j];
                    if spin < START_FLOOR {
                        return 0.0;
                    }
                    let slope = [gradient[0][j], gradient[1][j], gradient[2][j]].map(|g| share * g);
                    let squared = (slope[0] * slope[0] + slope[1] * slope[1]) + slope[2] * slope[2];
                    copies * (squared / (8.0 * spin) + fermi * spin.cbrt().powi(5))
                })
                .collect())
        })
        .collect()
}

/// `−(1/N) Σ_j v_τ(r_j) t_αβ(r_j)` for the bands of one k point and spin, with
/// `t_αβ = Σ w f Re[∂_αψ* ∂_βψ]` and `weights` holding `w f` times the spin
/// degeneracy: the part of the stress that comes from the strain dependence
/// of the gradient directions inside `τ`. It is a stress as it stands; the
/// `1/Ω` of `|ψ|²` is included.
pub(crate) fn potential_stress(
    ctx: &Ctx,
    system: &System,
    block: &KBlock,
    vectors: &[Vec<Complex>],
    weights: &[f64],
    potential: &[f64],
) -> Result<[[f64; 3]; 3]> {
    let grid = &system.grid;
    let sphere = block.sphere();
    let count = grid.len() as f64;
    let mut tensor = [[0.0; 3]; 3];
    for (band, &weight) in vectors.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        ctx.check_cancelled()?;
        let mut components = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut field = vec![[0.0, 0.0]; grid.len()];
            for ((c, &index), q) in band.iter().zip(sphere.grid_index()).zip(sphere.q()) {
                field[index] = c.scale(q[axis]).to_pair();
            }
            components.push(grid.transform(ctx, &field, Direction::Inverse)?);
        }
        // |∂ψ|² per volume is N²/Ω times the transform's modulus; one 1/N
        // belongs to the grid average.
        let factor = weight * count / system.cell.volume();
        for a in 0..3 {
            for b in a..3 {
                let mut total = 0.0;
                for ((x, y), &v) in components[a].iter().zip(&components[b]).zip(potential) {
                    total += v * (x[0] * y[0] + x[1] * y[1]);
                }
                tensor[a][b] -= factor * total;
                if a != b {
                    tensor[b][a] -= factor * total;
                }
            }
        }
    }
    Ok(tensor)
}

#[cfg(test)]
mod tests;
