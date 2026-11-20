//! Native stationary scalar-X2C HF/KS nuclear gradients, including decoupling.
//! No displaced SCF calculations and no nonrelativistic-gradient substitution.
use super::{Rhf, Rohf, Uhf};
use qemicore_basis::{BasisSet, contraction::decontract};
use qemicore_common::{
    QError, Result,
    ctx::{Ctx, Detail},
};
use qemicore_ints::{
    autodiff::stationary::{self, Weights},
    relativistic::x2c::{MAX_AOS, MolecularHamiltonian, response::Molecular},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

/// Versioned gradient convention; includes one-electron decoupling response.
pub const CONVENTION: &str = "sf-x2c-1e-stationary-hf-gradient/1";
/// Native KS derivative with XC on the untransformed two-component AO density.
pub const KS_CONVENTION: &str = "sf-x2c-1e-stationary-ks-ao-density-gradient/1";
/// Peak gradient admission, excluding the supplied live converged reference.
pub const WORKSPACE_BYTES: u64 = 48 << 20;

/// Validate the native supplied-core derivative domain without building integrals.
pub use qemicore_ints::autodiff::stationary::validate as validate_domain;

/// Complete Cartesian energy gradient from one supplied native HF/KS state.
#[derive(Debug, Clone, PartialEq)]
pub struct Gradient {
    /// Cartesian `dE/dR`, Ha/Bohr, in atom order.
    pub components: Vec<[f64; 3]>,
    /// Maximum difference between reconstructed and reference energies, Ha.
    /// This checks the stationary functional, not physical accuracy.
    pub energy_consistency: f64,
    /// Maximum scaled differentiated primitive metric residual.
    pub metric_residual: f64,
}

/// Analytic nuclear gradient of the supplied point/Gaussian SF-X2C-1e RHF state.
///
/// Uses the stationary Lagrangian with both decoupling and Pulay response.
/// All ordinary ERI derivatives are unscreened native dual contractions.
/// Exponents/contractions/nuclear RMS radii are fixed. The state must lie on a
/// smooth stationary branch; convergence is not ground-state/stability proof.
/// No spin-orbit or two-electron picture-change correction is added.
///
/// # Errors
/// Requires the native 32-atom/AO s/p/d derivative domain and an unchanged
/// molecule, basis and Hamiltonian. Refuses energy reconstruction discrepancy
/// above 1e-7 Ha, numerical response failure, cancellation or memory exhaustion.
pub fn rhf(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, state: &Rhf<'_>) -> Result<Gradient> {
    ctx.check_cancelled()?;
    let occupation = mol.occupation()?;
    if occupation.alpha != state.n_occupied() || occupation.beta != state.n_occupied() {
        return Err(invalid("molecular occupation must match the RHF reference"));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _work = Reservation::new(ctx, 1 << 20)?;
    let alpha = state.density().axpy(-0.5, state.density())?;
    let weighted = crate::grad::analytic::energy_weighted_density(&state.state);
    evaluate(
        ctx,
        mol,
        basis,
        &state.hamiltonian,
        state.energy_total(),
        &Weights {
            alpha: &alpha,
            beta: &alpha,
            weighted: &weighted,
        },
    )
}

/// Analytic nuclear gradient of a supplied native collinear X2C-UHF state.
///
/// Uses separate alpha/beta exchange weights and their actual SCF orbital
/// energies for the Pulay multiplier. Inherits the conventions of [`rhf`].
///
/// # Errors
/// Inherits [`rhf`] domain, numerical, identity, cancellation and memory guards.
pub fn uhf(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, state: &Uhf<'_>) -> Result<Gradient> {
    ctx.check_cancelled()?;
    let occupation = mol.occupation()?;
    if occupation.alpha != state.alpha().n_occupied || occupation.beta != state.beta().n_occupied {
        return Err(invalid("molecular occupation must match the UHF reference"));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _work = Reservation::new(ctx, 1 << 20)?;
    let a = state.alpha();
    let b = state.beta();
    let weighted = spin_weighted(a).axpy(1., &spin_weighted(b))?;
    evaluate(
        ctx,
        mol,
        basis,
        &state.hamiltonian,
        state.energy_total(),
        &Weights {
            alpha: &a.density,
            beta: &b.density,
            weighted: &weighted,
        },
    )
}

fn spin_weighted(spin: &crate::uhf::SpinChannel) -> Matrix<f64> {
    let n = spin.coefficients.rows();
    let mut w = Matrix::square(n);
    for mu in 0..n {
        for nu in 0..n {
            let mut sum = 0.;
            for i in 0..spin.n_occupied {
                sum += spin.orbital_energies[i]
                    * spin.coefficients.get(mu, i)
                    * spin.coefficients.get(nu, i);
            }
            w.set(mu, nu, sum);
        }
    }
    w
}

/// A supplied contribution's value and explicit fixed-density nuclear response.
/// Both must refer to the exact contribution that produced the KS reference.
#[derive(Debug, Clone, Copy)]
pub struct Contribution<'a> {
    /// Non-HF contribution energy, Ha.
    pub energy: f64,
    /// Explicit nuclear derivatives including any quadrature response, Ha/Bohr.
    pub gradient: &'a [[f64; 3]],
}

/// Stationary contributed-X2C gradient with a caller-supplied nuclear response.
///
/// Uses actual KS orbital energies in the Pulay multiplier, ordinary Coulomb
/// and the reference's scaled exact exchange. The supplied contribution must
/// match the SCF functional and include all explicit basis/grid terms. Energy
/// reconstruction checks its value but cannot prove an arbitrary callback's
/// derivatives. The native DFT wrapper preserves the actual functional object
/// and grid throughout SCF and response. No additional SCF solve is performed.
///
/// # Errors
/// Inherits [`rhf`] guards; additionally refuses invalid exchange fractions,
/// mismatched occupation, malformed or nonfinite contribution data.
pub fn contributed(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &super::ks::KohnSham<'_>,
    contribution: Contribution<'_>,
) -> Result<Gradient> {
    ctx.check_cancelled()?;
    let occupation = mol.occupation()?;
    if occupation.alpha != state.alpha().n_occupied || occupation.beta != state.beta().n_occupied {
        return Err(invalid("molecular occupation must match the KS reference"));
    }
    if !(0. ..=1.).contains(&state.exact_exchange)
        || !contribution.energy.is_finite()
        || contribution.gradient.len() != mol.len()
        || contribution
            .gradient
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
    {
        return Err(invalid(
            "requires matching finite contribution data and exchange in [0,1]",
        ));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _work = Reservation::new(ctx, 1 << 20)?;
    let weighted = spin_weighted(state.alpha()).axpy(1., &spin_weighted(state.beta()))?;
    evaluate_with_contribution(
        ctx,
        mol,
        basis,
        &state.hamiltonian,
        state.energy_total(),
        &Weights {
            alpha: &state.alpha().density,
            beta: &state.beta().density,
            weighted: &weighted,
        },
        state.exact_exchange,
        Some(contribution),
    )
}

/// Analytic nuclear gradient of a native shared-orbital X2C-ROHF state.
///
/// Rebuilds the physical spin Fock matrices once, without another SCF solve.
/// The Pulay multiplier is `C sym(Fa_mo na + Fb_mo nb) C^T`, not the
/// convention-dependent effective orbital energies. This retains closed/open
/// off-diagonal multipliers and is invariant to rotations within equally
/// occupied spaces. Both native ROHF diagonal conventions are supported.
/// Inherits the nuclear, integral and fixed-contraction conventions of [`rhf`].
///
/// # Errors
/// Inherits [`rhf`] guards and the same 48 MiB additional admission. Refuses a
/// scaled antisymmetric physical orbital multiplier above 1e-7; a symmetric
/// multiplier alone does not certify stability or the lowest-energy root.
pub fn rohf(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, state: &Rohf<'_>) -> Result<Gradient> {
    ctx.check_cancelled()?;
    stationary::validate(mol, basis)?;
    let occupation = mol.occupation()?;
    if occupation.alpha != state.occupation().alpha || occupation.beta != state.occupation().beta {
        return Err(invalid(
            "molecular occupation must match the ROHF reference",
        ));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _work = Reservation::new(ctx, 1 << 20)?;
    verify_basis(ctx, basis, &state.hamiltonian)?;
    let weighted = rohf_weighted(ctx, mol, basis, state)?;
    evaluate(
        ctx,
        mol,
        basis,
        &state.hamiltonian,
        state.energy_total(),
        &Weights {
            alpha: state.density_alpha(),
            beta: state.density_beta(),
            weighted: &weighted,
        },
    )
}

fn rohf_weighted(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &Rohf<'_>,
) -> Result<Matrix<f64>> {
    // At 32 AOs the dense ERIs occupy at most 8 MiB. Reserve them plus
    // matrices/shell scratch here; integral-builder admission is additional.
    // All preparation storage is dropped before decoupling response begins.
    let _scratch = Reservation::new(ctx, 16 << 20)?;
    state.settings.validate()?;
    let prep = crate::driver::prepare_x2c(
        ctx,
        mol,
        basis,
        super::scf_settings(state.settings),
        state.occupation().alpha,
        &state.hamiltonian,
    )?;
    let (ja, ka, jb, kb) =
        prep.eri
            .build_jk_pair(ctx, state.density_alpha(), state.density_beta())?;
    let common = prep.h_core.axpy(1., &ja)?.axpy(1., &jb)?;
    let fa = common.axpy(-1., &ka)?;
    let fb = common.axpy(-1., &kb)?;
    shared_multiplier(&fa, &fb, state.coefficients(), state.occupation())
}

fn shared_multiplier(
    fa: &Matrix<f64>,
    fb: &Matrix<f64>,
    c: &Matrix<f64>,
    occupation: qemicore_mol::Occupation,
) -> Result<Matrix<f64>> {
    let a = c.transpose().matmul(fa)?.matmul(c)?;
    let b = c.transpose().matmul(fb)?.matmul(c)?;
    let n = c.cols();
    let mut multiplier = Matrix::square(n);
    for i in 0..n {
        for j in 0..n {
            multiplier.set(
                i,
                j,
                if j < occupation.alpha {
                    a.get(i, j)
                } else {
                    0.
                } + if j < occupation.beta { b.get(i, j) } else { 0. },
            );
        }
    }
    // Orbital variation gives dE/dC = 2 (Fa C na + Fb C nb).
    // Stationarity under shared rotations makes C^T(dE/dC)/2 symmetric;
    // metric transport then contributes minus this multiplier contracted S'.
    let anti = multiplier.axpy(-1., &multiplier.transpose())?;
    let residual = anti.norm() / (1. + multiplier.norm());
    if !residual.is_finite() || residual > 1e-7 {
        return Err(QError::Numeric {
            operation: "X2C ROHF gradient stationarity".into(),
            message: format!(
                "physical shared-orbital multiplier residual {residual:e} exceeds 1e-7"
            ),
        });
    }
    let symmetric = multiplier.axpy(1., &multiplier.transpose())?;
    let symmetric = symmetric.axpy(-0.5, &symmetric)?;
    let w = c.matmul(&symmetric)?.matmul(&c.transpose())?;
    // Preserve exact AO symmetry for the stationary dual contraction.
    let sum = w.axpy(1., &w.transpose())?;
    sum.axpy(-0.5, &sum)
}

fn evaluate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    h: &MolecularHamiltonian<'_>,
    energy: f64,
    weights: &Weights<'_>,
) -> Result<Gradient> {
    evaluate_with_contribution(ctx, mol, basis, h, energy, weights, 1., None)
}

fn evaluate_with_contribution(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    h: &MolecularHamiltonian<'_>,
    energy: f64,
    weights: &Weights<'_>,
    exact_exchange: f64,
    contribution: Option<Contribution<'_>>,
) -> Result<Gradient> {
    let stage = ctx.stage("x2c_gradient");
    stage.check_cancelled()?;
    stationary::validate(mol, basis)?;
    verify_basis(&stage, basis, h)?;
    let reference = Molecular::new(&stage, mol, h)?;
    let mut result = Gradient {
        components: vec![[0.; 3]; mol.len()],
        energy_consistency: 0.,
        metric_residual: 0.,
    };
    let mut direction = vec![[0.; 3]; mol.len()];
    let mut trace = 0.;
    for i in 0..h.overlap.rows() {
        for j in 0..h.overlap.cols() {
            trace += weights.weighted.get(i, j) * h.overlap.get(j, i);
        }
    }
    for atom in 0..mol.len() {
        for axis in 0..3 {
            stage.check_cancelled()?;
            direction[atom][axis] = 1.;
            let terms = reference.directional(&stage, &direction)?;
            let positions: Vec<_> = mol
                .atoms
                .iter()
                .zip(&direction)
                .map(|(atom, seed)| {
                    let p = [atom.position.x, atom.position.y, atom.position.z];
                    std::array::from_fn(|d| Dual {
                        value: p[d],
                        derivative: seed[d],
                    })
                })
                .collect();
            let mut lagrangian = stationary::hybrid_lagrangian(
                &stage,
                mol,
                basis,
                weights,
                &terms.hcore,
                terms.nuclear,
                &positions,
                exact_exchange,
            )?;
            if let Some(extra) = &contribution {
                lagrangian.value += extra.energy;
                lagrangian.derivative += extra.gradient[atom][axis];
            }
            if !lagrangian.derivative.is_finite() {
                return Err(invalid("nonfinite contributed stationary gradient"));
            }
            let difference = (lagrangian.value + trace - energy).abs();
            if !difference.is_finite() || difference > 1e-7 {
                return Err(QError::Numeric {
                    operation: if contribution.is_some() {
                        "X2C stationary KS gradient"
                    } else {
                        "X2C stationary HF gradient"
                    }
                    .into(),
                    message: format!(
                        "reference energy reconstruction differs by {difference:e} Ha (limit 1e-7)"
                    ),
                });
            }
            result.energy_consistency = result.energy_consistency.max(difference);
            result.metric_residual = result.metric_residual.max(terms.metric_residual);
            result.components[atom][axis] = lagrangian.derivative;
            direction[atom][axis] = 0.;
            stage.partial(
                Some((3 * atom + axis + 1) as u64),
                None,
                Some((3 * atom + axis + 1) as f64 / (3 * mol.len()) as f64),
                Detail::GradientComponent {
                    atom,
                    axis,
                    value: lagrangian.derivative,
                },
            );
        }
    }
    stage.check_cancelled()?;
    Ok(result)
}

fn verify_basis(ctx: &Ctx, basis: &BasisSet, h: &MolecularHamiltonian<'_>) -> Result<()> {
    let expanded = decontract(ctx, basis, MAX_AOS)?;
    if expanded.basis().shells != h.expansion.basis().shells
        || expanded.transformation() != h.expansion.transformation()
    {
        return Err(invalid(
            "gradient basis must match the native X2C reference contractions and ordering",
        ));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "x2c.gradient".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
