//! Analytic Hartree–Fock nuclear gradients.
//!
//! The assembly. The derivative integrals are computed and validated in
//! `qemicore-ints`; what happens here is the Hartree–Fock energy expression,
//! differentiated:
//!
//! ```text
//! dE/dR = Σ_μν P_μν ∂h_μν/∂R
//!       + Σ_μνλσ Γ_μνλσ ∂(μν|λσ)/∂R
//!       − Σ_μν W_μν ∂S_μν/∂R
//!       + ∂E_nuc/∂R
//! ```
//!
//! # The overlap term is why this is not just "differentiate everything"
//!
//! The first, second and fourth terms are what a naive reading gives: every
//! piece of the energy expression, differentiated. The third is not, and it is
//! the one an implementation omits.
//!
//! The molecular orbitals are constrained to stay orthonormal as the nuclei
//! move, `CᵀSC = 1`. Because the basis functions travel with their atoms, `S`
//! changes under displacement, so `C` must change too — and the energy depends
//! on `C`. The variational principle kills the *direct* dependence (the energy is
//! stationary with respect to orbital rotations, which is why no `∂C/∂R` appears
//! anywhere), but not the part enforcing the constraint. What survives is
//! `−Σ W_μν ∂S_μν/∂R`, with `W` the **energy-weighted** density
//! `W = 2 Σ_occ ε_i C_μi C_νi`.
//!
//! Without it the gradient is wrong by an amount comparable to the gradient
//! itself, and it is smooth, finite and plausible — a geometry optimization
//! using it converges, to the wrong structure.
//!
//! # Restricted and unrestricted, as two entry points
//!
//! `Γ` and `W` above are the restricted forms. [`gradient_unrestricted`] is the
//! open-shell one: exchange couples each spin only to itself, and the
//! energy-weighted density sums the two channels without the closed shell's
//! factor of two.
//!
//! They are separate functions taking [`RhfResult`] and [`UhfResult`] rather
//! than one function branching on a flag, so passing the wrong density is a type
//! error rather than a gradient that looks entirely reasonable and is wrong.
//!
//! [`restricted_open`] adds the shared-orbital ROHF assembly. Its Pulay weight
//! includes physical spin-Fock cross blocks, not effective orbital energies;
//! neither of the canonical-energy formulas below is a substitute for it.
//!
//! # A density-fitted reference
//!
//! A reference converged on fitted integrals (`RhfResult::fitting`) minimised
//! the fitted two-electron energy, and its gradient takes the two-electron
//! term of that energy ([`qemicore_ints::df_gradient`]): three-centre and
//! metric derivatives contracted with the fit, not the exact four-centre
//! derivatives contracted with the fitted density. Until 2026-11-22 it took
//! the latter, which is not the derivative of the energy the SCF reported
//! (2e-5 Eh/bohr on water in def2-SVP). [`two_electron_term`] is the one
//! place the choice is made, for Hartree–Fock here and for the Kohn–Sham
//! assembly in the job layer.
//!
//! DFT is still absent from both: the exchange-correlation term needs the
//! derivative of the atom-centred *grid weights* as well as of the basis, and
//! `numerical.rs` documents at length what happens when a grid is held fixed
//! while a nucleus moves.

use crate::driver::FittingInfo;
use crate::rhf::RhfResult;
use crate::uhf::UhfResult;
use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::gradient::{OneElectron, one_electron, two_electron, two_electron_unrestricted};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Native shared-orbital ROHF gradients with physical spin-Fock multipliers.
pub mod restricted_open;

/// The energy-weighted density, `W = 2 Σ_occ ε_i C_μi C_νi`.
///
/// The factor of two matches the closed-shell density `P = 2 Σ_occ C Cᵀ`: both
/// count two electrons per occupied spatial orbital, and mixing the conventions
/// would put a factor of two on one term of the gradient and not the others.
#[must_use]
pub fn energy_weighted_density(result: &RhfResult) -> Matrix<f64> {
    let nbf = result.coefficients.rows();
    let mut w = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            // Summed in orbital order, so the matrix is a function of the
            // inputs alone rather than of how the work was scheduled.
            let mut acc = 0.0;
            for i in 0..result.n_occupied {
                acc += result.orbital_energies[i]
                    * result.coefficients.get(mu, i)
                    * result.coefficients.get(nu, i);
            }
            w.set(mu, nu, 2.0 * acc);
        }
    }
    w
}

/// The two-electron term of the gradient for the integrals the reference
/// converged on: the exact four-centre derivatives, or — for a
/// density-fitted reference — the derivative of the fitted energy over the
/// auxiliary set it was fitted with.
///
/// `alpha` and `beta` are the spin densities (a closed shell hands half its
/// total density twice) and `exact_exchange` the fraction of Hartree–Fock
/// exchange. With `fitting` absent this is
/// [`qemicore_ints::gradient::two_electron_scaled`], call for call.
///
/// # Errors
/// As the integral layer's two gradients, and as the auxiliary set's
/// construction.
pub fn two_electron_term(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    exact_exchange: f64,
    fitting: Option<&FittingInfo>,
) -> Result<Vec<[f64; 3]>> {
    two_electron_term_with(ctx, mol, basis, alpha, beta, exact_exchange, fitting, None)
}

/// [`two_electron_term`], on the fit the reference kept when it kept one
/// (`ScfSettings::keep_fit`, `RhfResult::fit`): the fitted tensor its Fock
/// builds read and the fitting metric's inverse root. With it the gradient
/// evaluates no three-centre integral and diagonalises no metric a second
/// time; without it, or for an exact reference, this is
/// [`two_electron_term`] call for call.
///
/// # Errors
/// As [`two_electron_term`].
#[allow(
    clippy::too_many_arguments,
    reason = "the reference's densities and what it was converged on"
)]
pub fn two_electron_term_with(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    exact_exchange: f64,
    fitting: Option<&FittingInfo>,
    fit: Option<&qemicore_ints::df::FitFactors>,
) -> Result<Vec<[f64; 3]>> {
    match fitting {
        None => {
            qemicore_ints::gradient::two_electron_scaled(ctx, basis, alpha, beta, exact_exchange)
        }
        Some(info) => {
            // The set the SCF fitted over, built as the SCF built it.
            let auxiliary = qemicore_ints::autoaux::fitting_basis(ctx, mol, basis, info.auxiliary)?;
            match fit {
                Some(factors) => qemicore_ints::df_gradient::two_electron_from_fit(
                    ctx,
                    basis,
                    &auxiliary,
                    factors,
                    alpha,
                    beta,
                    exact_exchange,
                ),
                None => qemicore_ints::df_gradient::two_electron(
                    ctx,
                    basis,
                    &auxiliary,
                    alpha,
                    beta,
                    exact_exchange,
                ),
            }
        }
    }
}

/// Half a closed shell's total density: one spin's.
fn half(density: &Matrix<f64>) -> Matrix<f64> {
    let mut out = Matrix::zeros(density.rows(), density.cols());
    for mu in 0..density.rows() {
        for nu in 0..density.cols() {
            out.set(mu, nu, 0.5 * density.get(mu, nu));
        }
    }
    out
}

/// Analytic nuclear gradient of a converged closed-shell Hartree–Fock energy.
///
/// Returns `dE/dR` per atom in Hartree per Bohr, in the molecule's atom order —
/// the same shape and units [`crate::grad::numerical::numerical_gradient`] produces, so
/// the two are directly comparable and a test does exactly that.
///
/// # Errors
/// Propagates from the integral layer, and returns [`qemicore_common::QError`]
/// variants for a non-conforming density or a cancelled run.
pub fn gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    result: &RhfResult,
) -> Result<Vec<[f64; 3]>> {
    let stage = ctx.stage("gradient/analytic");
    let scoped = stage.ctx();

    let w = energy_weighted_density(result);

    // The one-electron Hamiltonian is T + V, so its derivative is the sum of
    // theirs. Kept as two calls rather than one fused loop because the nuclear
    // term carries the Hellmann-Feynman contribution and the kinetic does not,
    // and a single call would have to explain that difference internally.
    let kinetic = one_electron(scoped, mol, basis, OneElectron::Kinetic, &result.density)?;
    let nuclear = one_electron(
        scoped,
        mol,
        basis,
        OneElectron::NuclearAttraction,
        &result.density,
    )?;
    let overlap = one_electron(scoped, mol, basis, OneElectron::Overlap, &w)?;
    let coulomb = match result.fitting.as_ref() {
        // The exact path, as it always was.
        None => two_electron(scoped, basis, &result.density)?,
        fitted => {
            let spin = half(&result.density);
            two_electron_term_with(
                scoped,
                mol,
                basis,
                &spin,
                &spin,
                1.0,
                fitted,
                result.fit.as_deref(),
            )?
        }
    };
    let repulsion = mol.nuclear_repulsion_gradient()?;

    let mut out = vec![[0.0; 3]; mol.len()];
    for atom in 0..mol.len() {
        for axis in 0..3 {
            out[atom][axis] = kinetic[atom][axis]
                + nuclear[atom][axis]
                // Minus: the orthonormality constraint, not another energy term.
                - overlap[atom][axis]
                // A valid custom basis need not have functions on the last atom.
                + coulomb.get(atom).map_or(0.0, |g| g[axis])
                + repulsion[atom][axis];
        }
    }
    Ok(out)
}

/// The unrestricted energy-weighted density, `W = Σ_σ Σ_occ ε_i C_μi C_νi`.
///
/// No factor of two, unlike [`energy_weighted_density`]: each spin channel is
/// summed on its own, matching the unrestricted density convention where
/// `P = Σ_occ C Cᵀ` counts one electron per occupied spin orbital. Mixing the
/// two conventions would scale the overlap term and nothing else, which is the
/// error that leaves a gradient wrong only where the basis moves.
#[must_use]
pub fn energy_weighted_density_unrestricted(result: &UhfResult) -> Matrix<f64> {
    let nbf = result.alpha.coefficients.rows();
    let mut w = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut acc = 0.0;
            for channel in [&result.alpha, &result.beta] {
                for i in 0..channel.n_occupied {
                    acc += channel.orbital_energies[i]
                        * channel.coefficients.get(mu, i)
                        * channel.coefficients.get(nu, i);
                }
            }
            w.set(mu, nu, acc);
        }
    }
    w
}

/// Analytic nuclear gradient of a converged **unrestricted** Hartree–Fock energy.
///
/// The same four terms as [`gradient`], with the total density driving the
/// one-electron and Coulomb parts and the two spin densities driving exchange.
///
/// # Errors
/// Propagates from the integral layer.
pub fn gradient_unrestricted(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    result: &UhfResult,
) -> Result<Vec<[f64; 3]>> {
    let stage = ctx.stage("gradient/analytic");
    let scoped = stage.ctx();

    // The one-electron terms see the *total* density: an electron of either
    // spin feels the same kinetic operator and the same nuclei.
    let mut total = Matrix::zeros(basis.n_functions(), basis.n_functions());
    for mu in 0..total.rows() {
        for nu in 0..total.cols() {
            total.set(
                mu,
                nu,
                result.alpha.density.get(mu, nu) + result.beta.density.get(mu, nu),
            );
        }
    }
    let w = energy_weighted_density_unrestricted(result);

    let kinetic = one_electron(scoped, mol, basis, OneElectron::Kinetic, &total)?;
    let nuclear = one_electron(scoped, mol, basis, OneElectron::NuclearAttraction, &total)?;
    let overlap = one_electron(scoped, mol, basis, OneElectron::Overlap, &w)?;
    let coulomb = match result.fitting.as_ref() {
        None => {
            two_electron_unrestricted(scoped, basis, &result.alpha.density, &result.beta.density)?
        }
        fitted => two_electron_term(
            scoped,
            mol,
            basis,
            &result.alpha.density,
            &result.beta.density,
            1.0,
            fitted,
        )?,
    };
    let repulsion = mol.nuclear_repulsion_gradient()?;

    let mut out = vec![[0.0; 3]; mol.len()];
    for atom in 0..mol.len() {
        for axis in 0..3 {
            out[atom][axis] = kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                + coulomb.get(atom).map_or(0.0, |g| g[axis])
                + repulsion[atom][axis];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScfSettings;
    use qemicore_ints::{IntegralEngine, MdEngine};
    use qemicore_mol::io::Format;

    /// **The analytic gradient equals the numerical one.**
    ///
    /// The test the whole feature exists to pass, and the one every earlier
    /// slice was building toward. `numerical.rs` chose its step size from a
    /// measured convergence table specifically so this comparison would have
    /// headroom: `h = 1e-3` gives roughly `3e-7` Ha/bohr of truncation error,
    /// against the `1e-6` gate here.
    ///
    /// Nothing about the analytic path shares code with the numerical one — it
    /// differentiates the integrals, the other displaces the geometry and
    /// reconverges the SCF — so agreement is two independent routes to the same
    /// vector rather than one implementation checked against itself.
    #[test]
    fn the_analytic_gradient_matches_the_numerical_one() {
        let ctx = Ctx::new();
        for (label, geometry, basis_name) in [
            ("H2/STO-3G", "2\n\nH 0 0 0\nH 0 0 0.74\n", "STO-3G"),
            (
                "water/STO-3G",
                "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
                "STO-3G",
            ),
            (
                // A basis with p functions on hydrogen and d on oxygen would be
                // better still; 6-31G is what exists and already exercises
                // multiple shells per atom.
                "water/6-31G",
                "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
                "6-31G",
            ),
        ] {
            let mol = qemicore_mol::io::parse(geometry, Format::Xyz, 0, 1).expect("mol");
            let basis = BasisSet::build(basis_name, &mol).expect("basis");
            let converged = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default())
                .expect("scf");

            let analytic = gradient(&ctx, &mol, &basis, &converged).expect("analytic");

            // The energy closure rebuilds the basis at every displacement,
            // which is the whole reason `numerical` takes a closure — leaving
            // the functions behind would differentiate a different quantity.
            let numerical = crate::grad::numerical::numerical_gradient(
                &ctx,
                &mol,
                crate::grad::numerical::DEFAULT_STEP,
                &|ctx: &Ctx, displaced: &Molecule| {
                    let basis = BasisSet::build(basis_name, displaced)?;
                    Ok(
                        crate::rhf::run(ctx, displaced, &basis, &MdEngine, ScfSettings::default())?
                            .energy_total,
                    )
                },
            )
            .expect("numerical");

            for (atom, (a, n)) in analytic.iter().zip(&numerical.components).enumerate() {
                for axis in 0..3 {
                    assert!(
                        (a[axis] - n[axis]).abs() < 1e-6,
                        "{label} atom {atom} axis {axis}: analytic {:.9} vs numerical \
                         {:.9}, difference {:.3e}",
                        a[axis],
                        n[axis],
                        a[axis] - n[axis]
                    );
                }
            }
        }
    }

    /// The gradient sums to zero: no net force on an isolated molecule.
    ///
    /// Newton's third law as a test. It holds for *any* translationally
    /// invariant energy, so it catches a term attributed to the wrong atom —
    /// which is the failure mode of the assembly specifically, as opposed to of
    /// the kernels underneath it.
    #[test]
    fn the_gradient_has_no_net_force() {
        let ctx = Ctx::new();
        let mol = qemicore_mol::io::parse(
            "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
            Format::Xyz,
            0,
            1,
        )
        .expect("mol");
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        let converged =
            crate::rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).expect("scf");
        let analytic = gradient(&ctx, &mol, &basis, &converged).expect("gradient");

        for axis in 0..3 {
            let total: f64 = analytic.iter().map(|g| g[axis]).sum();
            assert!(
                total.abs() < 1e-9,
                "axis {axis}: the forces sum to {total:.3e}, so the molecule would \
                 accelerate itself"
            );
        }
    }

    /// **Each gradient term, against a finite difference of its own energy
    /// piece.**
    ///
    /// The total gradient agreeing with the total numerical one is the headline
    /// test; this is the one that makes a failure *diagnosable*, and it is what
    /// found the bug this module shipped with.
    ///
    /// The trick is to hold the density fixed. Each term of the energy is then a
    /// pure function of geometry, so its finite difference is exactly what the
    /// corresponding analytic term should produce — no SCF reconvergence, no
    /// orbital response, nothing else moving. A wrong total tells you the
    /// gradient is wrong; this tells you which of five terms it is.
    ///
    /// When it first ran, the kinetic and overlap terms came out at exactly half
    /// their finite differences and the two-electron term at exactly a quarter.
    /// Those clean integer ratios are what identified the error immediately: only
    /// the first centre of each pair and quartet was being credited, when every
    /// centre must be. A total-only comparison would have shown one wrong number
    /// and no idea where it came from.
    #[test]
    fn every_gradient_term_matches_its_own_finite_difference() {
        const H: f64 = 1e-5;
        let ctx = Ctx::new();
        let mol =
            qemicore_mol::io::parse("2\n\nH 0 0 0\nH 0 0 0.74\n", Format::Xyz, 0, 1).expect("mol");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let converged =
            crate::rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).expect("scf");
        let density = &converged.density;
        let w = energy_weighted_density(&converged);

        let moved = |delta: f64| {
            let mut atoms = mol.atoms.clone();
            atoms[0].position.z += delta;
            Molecule::new(atoms, 0, 1).expect("displaced")
        };

        // The four integral-bearing energy terms, at a fixed density.
        let pieces = |m: &Molecule| -> [f64; 4] {
            let b = BasisSet::build("STO-3G", m).expect("basis");
            let engine = MdEngine;
            let value = qemicore_ints::Derivative::Value;
            let one = |op| {
                engine
                    .one_electron(&ctx, m, &b, op, value)
                    .expect("one-electron")
            };
            let t = one(qemicore_ints::OneElectronOperator::Kinetic);
            let v = one(qemicore_ints::OneElectronOperator::NuclearAttraction);
            let s = one(qemicore_ints::OneElectronOperator::Overlap);
            let eri = engine
                .eri_dense(&ctx, &b, qemicore_ints::Screening::default(), value)
                .expect("eri");

            let n = b.n_functions();
            let mut out = [0.0; 4];
            for mu in 0..n {
                for nu in 0..n {
                    out[0] += density.get(mu, nu) * t.get(mu, nu);
                    out[1] += density.get(mu, nu) * v.get(mu, nu);
                    out[2] += w.get(mu, nu) * s.get(mu, nu);
                }
            }
            for mu in 0..n {
                for nu in 0..n {
                    for lambda in 0..n {
                        for sigma in 0..n {
                            let coulomb =
                                eri[qemicore_ints::engine::eri_index(n, mu, nu, lambda, sigma)];
                            let exchange =
                                eri[qemicore_ints::engine::eri_index(n, mu, lambda, nu, sigma)];
                            out[3] += 0.5
                                * density.get(mu, nu)
                                * density.get(lambda, sigma)
                                * (coulomb - 0.5 * exchange);
                        }
                    }
                }
            }
            out
        };

        let plus = pieces(&moved(H));
        let minus = pieces(&moved(-H));
        let difference = |k: usize| (plus[k] - minus[k]) / (2.0 * H);

        let one = |op, weight: &Matrix<f64>| {
            one_electron(&ctx, &mol, &basis, op, weight).expect("gradient term")
        };
        let terms: [(&str, f64, f64); 5] = [
            (
                "kinetic",
                one(OneElectron::Kinetic, density)[0][2],
                difference(0),
            ),
            (
                "nuclear attraction",
                one(OneElectron::NuclearAttraction, density)[0][2],
                difference(1),
            ),
            (
                "overlap",
                one(OneElectron::Overlap, &w)[0][2],
                difference(2),
            ),
            (
                "two-electron",
                two_electron(&ctx, &basis, density).expect("two-electron")[0][2],
                difference(3),
            ),
            (
                "nuclear repulsion",
                { mol.nuclear_repulsion_gradient().expect("repulsion")[0][2] },
                {
                    let energy = |m: &Molecule| m.nuclear_repulsion().expect("repulsion");
                    (energy(&moved(H)) - energy(&moved(-H))) / (2.0 * H)
                },
            ),
        ];

        for (name, analytic, numerical) in terms {
            assert!(
                (analytic - numerical).abs() < 1e-6,
                "{name}: analytic {analytic:.9} vs finite difference {numerical:.9}, \
                 ratio {:.4}",
                analytic / numerical
            );
        }
    }

    /// **The unrestricted analytic gradient matches the numerical one.**
    ///
    /// The same comparison the restricted path passes, on genuinely open-shell
    /// systems. Exchange couples each spin only to itself, so a doublet — where
    /// the two channels differ — is the case that distinguishes the unrestricted
    /// factor from the restricted one. A closed-shell singlet run through this
    /// path would agree with either factor and prove nothing.
    #[test]
    fn the_unrestricted_analytic_gradient_matches_the_numerical_one() {
        let ctx = Ctx::new();
        for (label, geometry, mult, basis_name) in [
            (
                "HeH+ doublet/STO-3G",
                "2\n\nHe 0 0 0\nH 0 0 1.5\n",
                2,
                "STO-3G",
            ),
            ("Li/6-31G", "1\n\nLi 0 0 0\n", 2, "6-31G"),
            (
                "CH2 triplet/STO-3G",
                "3\n\nC 0 0 0\nH 0 0.99 0.60\nH 0 -0.99 0.60\n",
                3,
                "STO-3G",
            ),
        ] {
            let mol = qemicore_mol::io::parse(geometry, Format::Xyz, 0, mult).expect("mol");
            let basis = BasisSet::build(basis_name, &mol).expect("basis");
            let converged = crate::uhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default())
                .expect("scf");

            let analytic = gradient_unrestricted(&ctx, &mol, &basis, &converged).expect("analytic");
            let numerical = crate::grad::numerical::numerical_gradient(
                &ctx,
                &mol,
                crate::grad::numerical::DEFAULT_STEP,
                &|ctx: &Ctx, displaced: &Molecule| {
                    let basis = BasisSet::build(basis_name, displaced)?;
                    Ok(
                        crate::uhf::run(ctx, displaced, &basis, &MdEngine, ScfSettings::default())?
                            .energy_total,
                    )
                },
            )
            .expect("numerical");

            for (atom, (a, n)) in analytic.iter().zip(&numerical.components).enumerate() {
                for axis in 0..3 {
                    assert!(
                        (a[axis] - n[axis]).abs() < 1e-6,
                        "{label} atom {atom} axis {axis}: analytic {:.9} vs numerical \
                         {:.9}, difference {:.3e}",
                        a[axis],
                        n[axis],
                        a[axis] - n[axis]
                    );
                }
            }
        }
    }

    /// A closed-shell system gives the same gradient through either path.
    ///
    /// UHF on a singlet converges to the RHF solution, so the two assemblies
    /// must agree — which is what says the unrestricted factor reduces to the
    /// restricted one rather than merely resembling it. The spin channels are
    /// equal here, so this checks the *reduction*, where the open-shell test
    /// above checks the general case.
    #[test]
    fn the_two_assemblies_agree_on_a_closed_shell() {
        let ctx = Ctx::new();
        let mol =
            qemicore_mol::io::parse("2\n\nH 0 0 0\nH 0 0 0.74\n", Format::Xyz, 0, 1).expect("mol");
        let basis = BasisSet::build("6-31G", &mol).expect("basis");

        let restricted =
            crate::rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).expect("rhf");
        let unrestricted =
            crate::uhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).expect("uhf");

        let a = gradient(&ctx, &mol, &basis, &restricted).expect("restricted");
        let b = gradient_unrestricted(&ctx, &mol, &basis, &unrestricted).expect("unrestricted");

        for (atom, (ga, gb)) in a.iter().zip(&b).enumerate() {
            for axis in 0..3 {
                assert!(
                    (ga[axis] - gb[axis]).abs() < 1e-9,
                    "atom {atom} axis {axis}: restricted {:.12} vs unrestricted {:.12}",
                    ga[axis],
                    gb[axis]
                );
            }
        }
    }

    /// `W` is symmetric, and scales with the orbital energies it weights.
    ///
    /// A cheap structural check on the piece with no independent oracle: `W` is
    /// a sum of outer products of real vectors, so asymmetry means an index was
    /// transposed somewhere.
    #[test]
    fn the_energy_weighted_density_is_symmetric() {
        let ctx = Ctx::new();
        let mol =
            qemicore_mol::io::parse("2\n\nH 0 0 0\nH 0 0 0.74\n", Format::Xyz, 0, 1).expect("mol");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let result =
            crate::rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).expect("scf");

        let w = energy_weighted_density(&result);
        for mu in 0..w.rows() {
            for nu in 0..w.cols() {
                assert!(
                    (w.get(mu, nu) - w.get(nu, mu)).abs() < 1e-14,
                    "W is not symmetric at ({mu},{nu})"
                );
            }
        }
        // Occupied orbital energies are negative for a bound system, so `W` has
        // a negative trace — the sign that says this weights energies rather
        // than occupations.
        let trace: f64 = (0..w.rows()).map(|i| w.get(i, i)).sum();
        assert!(trace < 0.0, "trace {trace} should be negative");
    }
}
