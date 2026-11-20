//! Native forward-mode integral contractions for bounded HF/hybrid derivatives.
//!
//! This is a small-system reference path, not the production gradient driver.
//! It evaluates every ordered shell quartet without screening, and streams the
//! contraction without an AO four-index tensor. The ordinary native value
//! kernels are instantiated at `Dual`, or at `HyperDual` in [`second`]; no
//! analytic derivative blocks are used. The weights remain fixed here: the
//! SCF response layer supplies relaxation when constructing an energy Hessian.
//! [`fitted`] contracts the three- and two-centre integrals of a density-fitted
//! Hamiltonian instead, against fit coefficients that are fixed as well.

use crate::backend::native::mcmurchie_davidson as md;
use crate::relativistic::ecp::LocalDirectionalTerms;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::dual::{Dual, Real};
use qemicore_tensor::reduce::sum_real;
use qemicore_tensor::workspace::Reservation;

pub mod fitted;
pub mod moments;
pub mod position;
pub mod response;
pub mod second;
pub mod stationary;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "autodiff.reference".into(),
        message: message.into(),
    }
}

/// Validate the deliberately bounded proof domain before any kernel allocation.
///
/// # Errors
/// Refuses more than 32 atoms/AOs, angular momentum above d, more than 12 primitives
/// per shell, malformed shells, and basis centres not attached to their atoms.
/// Also refuses exponent/coordinate products outside the finite native range.
/// These are reference-path limits, not limits of the native value engine.
pub fn validate(mol: &Molecule, basis: &BasisSet) -> Result<()> {
    validate_basis(mol, basis)?;
    // The ordinary all-electron path requires distinct point nuclei.
    mol.nuclear_repulsion()?;
    Ok(())
}

fn validate_basis(mol: &Molecule, basis: &BasisSet) -> Result<()> {
    if mol.is_empty() || mol.len() > 32 || basis.shells.is_empty() || basis.shells.len() > 32 {
        return Err(invalid(
            "the AD proof requires 1..=32 atoms and 1..=32 shells",
        ));
    }
    for shell in &basis.shells {
        if shell.l > 2 || shell.exponents.is_empty() || shell.exponents.len() > 12 {
            return Err(invalid(
                "the AD proof supports s/p/d shells with 1..=12 primitives",
            ));
        }
        if shell.exponents.len() != shell.coefficients.len()
            || shell.exponents.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || shell.coefficients.iter().any(|x| !x.is_finite())
            || mol
                .atoms
                .get(shell.atom)
                .is_none_or(|a| a.position != shell.center)
        {
            return Err(invalid(
                "invalid shell data or basis/molecule centre mismatch",
            ));
        }
    }
    if basis.n_functions() > 32 {
        return Err(invalid("the unscreened AD proof is limited to 32 AOs"));
    }
    if mol.atoms.iter().any(|a| {
        [a.position.x, a.position.y, a.position.z]
            .iter()
            .any(|x| !x.is_finite())
    }) {
        return Err(invalid("nuclear coordinates must be finite"));
    }
    validate_range(mol, basis)
}

// Shared with the auxiliary admission of [`fitted`], whose shells pass through
// the same primitive-pair products and Boys arguments.
fn validate_range(mol: &Molecule, basis: &BasisSet) -> Result<()> {
    let (mut min_alpha, mut max_alpha) = (f64::INFINITY, 0.0_f64);
    for &alpha in basis.shells.iter().flat_map(|s| &s.exponents) {
        min_alpha = min_alpha.min(alpha);
        max_alpha = max_alpha.max(alpha);
    }
    let max_coordinate = mol
        .atoms
        .iter()
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    let coordinate_bound = 16.0 * max_coordinate * max_coordinate;
    // Prevent overflow/underflow in primitive-pair products and Boys arguments
    // before entering kernels that require finite nonnegative arguments.
    if !(min_alpha * min_alpha).is_normal()
        || ![
            coordinate_bound,
            16.0 * max_alpha * max_alpha,
            4.0 * max_alpha * max_coordinate,
            8.0 * max_alpha * coordinate_bound,
        ]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(invalid(
            "exponent/coordinate products exceed the native AD range",
        ));
    }
    Ok(())
}

/// Evaluate `L = E_nuc + P:h + Γ:ERI − W:S` and its directional derivative.
///
/// `Γ_μνλσ = P_μν P_λσ/2 − P_μλ P_νσ/4`. Density `P` and energy-weighted
/// density `W` are constants here. At a stationary RHF reference, the tangent
/// of this constrained Lagrangian is the total energy derivative, including
/// Pulay response. **Its value is not the RHF energy:** add `W:S` back to recover
/// that value. Stationarity and the Hamiltonian used to obtain `P,W` are the
/// caller's responsibility; arbitrary weights merely define a contraction.
///
/// `direction` seeds a dimensionless Cartesian displacement per atom. The
/// derivative is in Ha/Bohr. Exponents, coefficients and basis topology are
/// fixed; both basis centres and attraction centres move with the nuclei.
///
/// # Errors
/// As [`validate`], plus malformed/nonfinite weights or seeds, cancellation,
/// and memory admission failure. A conservative 16 MiB kernel workspace is
/// reserved for the bounded s/p/d, 12-primitive domain before evaluation.
pub fn rhf_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Dual> {
    contract(
        ctx,
        mol,
        basis,
        Densities::Restricted(density),
        weighted_density,
        direction,
        None,
    )
}

/// Contract `E_ion + P:(T+V_model) + Γ:ERI − W:S` and its derivative.
///
/// Uses supplied complete attraction/ion values and directional derivatives
/// instead of all-electron nuclear terms; kinetic, ERI and overlap derivatives
/// still use the native dual kernels. There is no subtractive cancellation of
/// an all-electron Hamiltonian. Weights are held fixed. This is a contraction,
/// not an SCF solve: the caller must provide stationary weights and model
/// terms for the SAME geometry, direction, basis and accepted quadrature mesh
/// before interpreting the tangent as an energy derivative. Core/occupation
/// metadata are not used to reconstruct or certify those weights here.
///
/// # Errors
/// Inherits [`rhf_lagrangian`] validation and 16 MiB workspace admission.
/// Model matrices must be finite, symmetric and nbf by nbf; ion values and
/// tangents must be finite. Nonfinite computed contractions return `NUMERIC`.
pub fn rhf_model_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
    direction: &[[f64; 3]],
    model: &LocalDirectionalTerms,
) -> Result<Dual> {
    contract(
        ctx,
        mol,
        basis,
        Densities::Restricted(density),
        weighted_density,
        direction,
        Some(model),
    )
}

/// Contract a fixed-spin-density model HF Lagrangian and its first derivative.
///
/// Uses `P = Pa + Pb` and same-spin exchange only:
/// `Gamma_abcd = P_ab P_cd / 2 - (Pa_ac Pa_bd + Pb_ac Pb_bd) / 2`.
/// The returned value is `E_ion + P:(T+V_model) + Gamma:ERI - W:S`,
/// not the energy. `W` is the total physical Pulay multiplier, held fixed
/// together with both spin densities. They need not be stationary or idempotent.
/// A UHF or shared-orbital ROHF caller must supply its own consistent multiplier,
/// model/mesh identity and stationarity checks before interpreting the tangent
/// as an energy derivative. Core/occupation metadata do not certify the weights.
///
/// Streams the native unscreened dual kernels without an ERI derivative tensor,
/// finite differences, SCF solve or all-electron attraction subtraction.
/// Complete model attraction and effective-ion values/tangents enter once.
///
/// # Errors
/// Inherits [`rhf_model_lagrangian`] domain, model, seed and cancellation guards,
/// checking both spin weights independently. The conservative 16 MiB workspace
/// also covers the bounded total-density matrix, allocated only after admission.
/// Nonfinite summed density or computed contractions return `NUMERIC`.
pub fn uhf_model_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    weighted_density: &Matrix<f64>,
    direction: &[[f64; 3]],
    model: &LocalDirectionalTerms,
) -> Result<Dual> {
    contract(
        ctx,
        mol,
        basis,
        Densities::Unrestricted(densities, 1.0),
        weighted_density,
        direction,
        Some(model),
    )
}

/// Contract a supplied-model Coulomb/scaled-exchange Lagrangian, excluding XC.
///
/// Uses `P = Pa + Pb` and
/// `Gamma_abcd = P_ab P_cd / 2 - a (Pa_ac Pa_bd + Pb_ac Pb_bd) / 2`,
/// where `a = exact_exchange`. Complete model attraction and effective-ion
/// values/tangents replace the all-electron attraction/repulsion exactly once;
/// kinetic, ERI and Pulay terms retain the native unscreened dual kernels.
/// The full-exchange limit preserves [`uhf_model_lagrangian`] arithmetic.
/// Zero exchange skips the unused spin products, not the Coulomb interaction.
///
/// This is a fixed-weight contraction, not an SCF solve or complete KS gradient.
/// Its value is the integral-only Lagrangian: add `W:S` and the actual XC energy
/// to reconstruct a KS energy. Add the same functional's explicit fixed-density
/// XC basis/grid derivative to the tangent. The caller must supply the complete
/// stationary KS Pulay multiplier and certify model, mesh, geometry, direction
/// and density consistency. No functional, core density or correction is inferred.
///
/// # Errors
/// Inherits [`uhf_model_lagrangian`] validation, cancellation and 16 MiB scratch
/// admission. Additionally requires finite `exact_exchange` in `[0,1]`.
pub fn hybrid_model_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    weights: &stationary::Weights<'_>,
    direction: &[[f64; 3]],
    model: &LocalDirectionalTerms,
    exact_exchange: f64,
) -> Result<Dual> {
    ctx.check_cancelled()?;
    if !(0.0..=1.0).contains(&exact_exchange) {
        return Err(invalid("model exact exchange must be finite in [0,1]"));
    }
    contract(
        ctx,
        mol,
        basis,
        Densities::Unrestricted([weights.alpha, weights.beta], exact_exchange),
        weights.weighted,
        direction,
        Some(model),
    )
}

#[derive(Clone, Copy)]
enum Densities<'a> {
    Restricted(&'a Matrix<f64>),
    Unrestricted([&'a Matrix<f64>; 2], f64),
}

#[allow(clippy::too_many_lines)]
fn contract(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: Densities<'_>,
    weighted_density: &Matrix<f64>,
    direction: &[[f64; 3]],
    model: Option<&LocalDirectionalTerms>,
) -> Result<Dual> {
    ctx.check_cancelled()?;
    validate(mol, basis)?;
    match densities {
        Densities::Restricted(p) => validate_weights(basis, p, weighted_density)?,
        Densities::Unrestricted(spins, _) => {
            for p in spins {
                validate_weights(basis, p, weighted_density)?;
            }
        }
    }
    let nbf = basis.n_functions();
    if let Some(model) = model {
        for matrix in [&model.hamiltonian.attraction, &model.attraction_derivative] {
            if matrix.rows() != nbf || matrix.cols() != nbf || !matrix.all_finite() {
                return Err(invalid(
                    "model attraction values/tangents must be finite nbf by nbf matrices",
                ));
            }
            for i in 0..nbf {
                for j in 0..i {
                    if (matrix.get(i, j) - matrix.get(j, i)).abs() > 1e-12 {
                        return Err(invalid(
                            "model attraction values/tangents must be symmetric",
                        ));
                    }
                }
            }
        }
        if !model.hamiltonian.nuclear_repulsion.is_finite()
            || !model.nuclear_repulsion_derivative.is_finite()
        {
            return Err(invalid("model ion values/tangents must be finite"));
        }
    }
    if direction.len() != mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("one finite Cartesian seed is required per atom"));
    }
    // At l<=2, at most 2*144 primitive-pair E tables, a 9^4 R table,
    // ket intermediates and four pure transforms coexist: comfortably <16 MiB.
    // Buffers below are streamed per quartet; no nbf^4 allocation is made.
    let _workspace = Reservation::new(ctx, 16 << 20)?;
    // At most 32*32 f64s; included in the conservative kernel quote above.
    let total;
    let density = match densities {
        Densities::Restricted(p) => p,
        Densities::Unrestricted([a, b], _) => {
            total = a.axpy(1., b)?;
            &total
        }
    };
    if !density.all_finite() {
        return Err(QError::Numeric {
            operation: "model spin-density sum".into(),
            message: "nonfinite total density from finite spin weights".into(),
        });
    }
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .zip(direction)
        .map(|(atom, seed)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            [0, 1, 2].map(|d| Dual {
                value: p[d],
                derivative: seed[d],
            })
        })
        .collect();
    let model_values = model.map(|model| {
        let mut attraction = Matrix::square(nbf);
        for a in 0..nbf {
            for b in 0..nbf {
                attraction.set(
                    a,
                    b,
                    Dual {
                        value: model.hamiltonian.attraction.get(a, b),
                        derivative: model.attraction_derivative.get(a, b),
                    },
                );
            }
        }
        (
            Dual {
                value: model.hamiltonian.nuclear_repulsion,
                derivative: model.nuclear_repulsion_derivative,
            },
            attraction,
        )
    });
    let overrides = model_values.as_ref().map(|(ion, v)| (*ion, v));
    let value = match densities {
        Densities::Restricted(_) => evaluate(
            ctx,
            mol,
            basis,
            density,
            weighted_density,
            &positions,
            overrides,
        ),
        Densities::Unrestricted([pa, pb], exact_exchange) => evaluate_contracted(
            ctx,
            mol,
            basis,
            density,
            weighted_density,
            &positions,
            overrides,
            |[a, b, c, d]| {
                let coulomb = 0.5 * density.get(a, b) * density.get(c, d);
                if exact_exchange == 0.0 {
                    coulomb
                } else {
                    coulomb
                        - (0.5 * exact_exchange)
                            * (pa.get(a, c) * pa.get(b, d) + pb.get(a, c) * pb.get(b, d))
                }
            },
        ),
    }?;
    if !value.value.is_finite() || !value.derivative.is_finite() {
        if model.is_some() {
            return Err(QError::Numeric {
                operation: match densities {
                    Densities::Restricted(_) => "model RHF AD contraction",
                    Densities::Unrestricted(_, _) => "model spin-resolved AD contraction",
                }
                .into(),
                message: "nonfinite contraction value or derivative".into(),
            });
        }
        return Err(invalid("nonfinite AD contraction"));
    }
    Ok(value)
}

fn validate_weights(
    basis: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
) -> Result<()> {
    let nbf = basis.n_functions();
    for matrix in [density, weighted_density] {
        if matrix.rows() != nbf || matrix.cols() != nbf {
            return Err(invalid("density and weighted density must be nbf by nbf"));
        }
        for i in 0..nbf {
            for j in 0..nbf {
                if !matrix.get(i, j).is_finite()
                    || (matrix.get(i, j) - matrix.get(j, i)).abs() > 1e-12
                {
                    return Err(invalid("weights must be finite symmetric matrices"));
                }
            }
        }
    }
    Ok(())
}

fn evaluate<R: Real>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
    positions: &[[R; 3]],
    model: Option<(R, &Matrix<R>)>,
) -> Result<R> {
    evaluate_contracted(
        ctx,
        mol,
        basis,
        density,
        weighted_density,
        positions,
        model,
        |[a, b, c, d]| {
            0.5 * density.get(a, b) * density.get(c, d)
                - 0.25 * density.get(a, c) * density.get(b, d)
        },
    )
}

// Shared shell traversal; keep the RHF coefficient arithmetic and accumulation
// order unchanged while admitting spin-resolved two-particle weights.
// The integral kernels beneath have no error channel, so a scalar nested
// deeper than the Boys ladder is certified to is refused here, by name.
fn evaluate_contracted<R: Real>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
    positions: &[[R; 3]],
    model: Option<(R, &Matrix<R>)>,
    gamma: impl Fn([usize; 4]) -> f64,
) -> Result<R> {
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    let nuclei: Vec<_> = mol
        .atoms
        .iter()
        .zip(positions)
        .map(|(a, &p)| (f64::from(a.z), p))
        .collect();
    let mut value = R::from_f64(0.0);
    if let Some((ion, _)) = model {
        value = ion;
    } else {
        for (i, &(zi, pi)) in nuclei.iter().enumerate() {
            for &(zj, pj) in &nuclei[..i] {
                let r = [0, 1, 2].map(|d| pi[d] - pj[d]);
                value += R::from_f64(zi * zj) / (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            }
        }
    }
    let offsets = basis.shell_offsets();
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            let (s, t) = md::overlap_kinetic_at(si, sj, positions[si.atom], positions[sj.atom]);
            let v = if let Some((_, attraction)) = model {
                let mut block = Vec::with_capacity(si.size() * sj.size());
                for mu in 0..si.size() {
                    for nu in 0..sj.size() {
                        let (a, b) = (offsets[i] + mu, offsets[j] + nu);
                        block.push(attraction.get(a, b));
                    }
                }
                block
            } else {
                md::nuclear_at(si, sj, positions[si.atom], positions[sj.atom], &nuclei)
            };
            let mut terms = Vec::with_capacity(s.len());
            for mu in 0..si.size() {
                for nu in 0..sj.size() {
                    let k = mu * sj.size() + nu;
                    let (a, b) = (offsets[i] + mu, offsets[j] + nu);
                    terms.push(
                        R::from_f64(density.get(a, b)) * (t[k] + v[k])
                            - R::from_f64(weighted_density.get(a, b)) * s[k],
                    );
                }
            }
            value += sum_real(&terms);
            for (k, sk) in basis.shells.iter().enumerate() {
                for (l, sl) in basis.shells.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let shells = [si, sj, sk, sl];
                    let eri = md::eri_at(shells, shells.map(|s| positions[s.atom]));
                    terms.clear();
                    for mu in 0..si.size() {
                        for nu in 0..sj.size() {
                            for la in 0..sk.size() {
                                for sig in 0..sl.size() {
                                    let (a, b, c, d) = (
                                        offsets[i] + mu,
                                        offsets[j] + nu,
                                        offsets[k] + la,
                                        offsets[l] + sig,
                                    );
                                    let slot =
                                        ((mu * sj.size() + nu) * sk.size() + la) * sl.size() + sig;
                                    terms.push(R::from_f64(gamma([a, b, c, d])) * eri[slot]);
                                }
                            }
                        }
                    }
                    value += sum_real(&terms);
                }
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(value)
}

#[cfg(test)]
mod spin_model_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relativistic::ecp;
    use qemicore_mol::io::{Format, parse};

    fn fixture() -> (Molecule, BasisSet) {
        let mol = parse("2\n\nH 0 0 0\nH 0.2 0.1 0.74\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        (mol, basis)
    }

    #[test]
    fn model_contraction_recovers_all_electron_values_and_tangents() {
        let (mol, basis) = fixture();
        let p = Matrix::from_col_major(2, 2, vec![1.0, 0.2, 0.2, 0.7]).unwrap();
        let w = Matrix::from_col_major(2, 2, vec![0.4, 0.1, 0.1, 0.2]).unwrap();
        let direction = [[0.2, -0.1, 0.3], [-0.3, 0.2, 0.1]];
        let ctx = Ctx::new();
        let model = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
        let got = rhf_model_lagrangian(&ctx, &mol, &basis, &p, &w, &direction, &model).unwrap();
        let want = rhf_lagrangian(&ctx, &mol, &basis, &p, &w, &direction).unwrap();
        assert!((got.value - want.value).abs() < 1e-12);
        assert!((got.derivative - want.derivative).abs() < 1e-12);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_contraction_uses_supplied_ion_terms_without_physical_charge_addition() {
        let (mol, basis) = fixture();
        let ctx = Ctx::new();
        let direction = [[0.0; 3]; 2];
        let mut model = ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
        model.hamiltonian.nuclear_repulsion = 3.25;
        model.nuclear_repulsion_derivative = -0.125;
        let zero = Matrix::zeros(2, 2);
        let got =
            rhf_model_lagrangian(&ctx, &mol, &basis, &zero, &zero, &direction, &model).unwrap();
        assert_eq!(got.value.to_bits(), 3.25_f64.to_bits());
        assert_eq!(got.derivative.to_bits(), (-0.125_f64).to_bits());
    }

    #[test]
    fn model_contraction_refuses_malformed_overrides_and_unsafe_kernel_ranges() {
        let (mol, basis) = fixture();
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let direction = [[0.0; 3]; 2];
        let zero = Matrix::zeros(2, 2);
        for case in 0..5 {
            let mut model =
                ecp::local_directional_terms(&ctx, &mol, &basis, &[], &direction).unwrap();
            match case {
                0 => model.hamiltonian.attraction.set(0, 0, f64::NAN),
                1 => model.attraction_derivative = Matrix::zeros(1, 1),
                2 => model.attraction_derivative.set(0, 1, 1.0),
                3 => model.nuclear_repulsion_derivative = f64::INFINITY,
                _ => model.hamiltonian.nuclear_repulsion = f64::NAN,
            }
            assert_eq!(
                rhf_model_lagrangian(&ctx, &mol, &basis, &zero, &zero, &direction, &model)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        for alpha in [1e300, 1e-300] {
            let mut bad = basis.clone();
            bad.shells[0].exponents[0] = alpha;
            assert_eq!(
                rhf_lagrangian(&ctx, &mol, &bad, &zero, &zero, &direction)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
    }

    /// The contraction's integral kernels have no error channel, so the
    /// contraction itself returns the refusal for a scalar nested one level
    /// above the Boys certificate, by name, before any integral is formed.
    #[test]
    fn the_contraction_refuses_a_third_order_scalar_by_name() {
        use qemicore_tensor::dual::HyperDual;
        type Third = Dual<HyperDual>;
        assert_eq!(
            <Third as Real>::ORDER,
            crate::boys::BOYS_CERTIFICATE.order() + 1
        );
        let (mol, basis) = fixture();
        let p = Matrix::from_col_major(2, 2, vec![1.0, 0.2, 0.2, 0.7]).unwrap();
        let w = Matrix::from_col_major(2, 2, vec![0.4, 0.1, 0.1, 0.2]).unwrap();
        let ctx = Ctx::new();
        let positions: Vec<[Third; 3]> = mol
            .atoms
            .iter()
            .map(|atom| {
                [atom.position.x, atom.position.y, atom.position.z].map(|x| Dual {
                    value: HyperDual::directions(x, 1., 1.),
                    derivative: HyperDual::directions(1., 0., 0.),
                })
            })
            .collect();
        let refusals = [
            evaluate(&ctx, &mol, &basis, &p, &w, &positions, None).unwrap_err(),
            evaluate_contracted(&ctx, &mol, &basis, &p, &w, &positions, None, |_| 0.25)
                .unwrap_err(),
        ];
        for refused in refusals {
            assert_eq!(refused.code(), "UNSUPPORTED");
            let text = refused.to_string();
            assert!(
                text.contains("qemicore_ints::boys::boys_ladder_real_into"),
                "{text}"
            );
            assert!(text.contains("through derivative order 2"), "{text}");
        }
        // The certified depth is unaffected.
        let second: Vec<[HyperDual; 3]> = positions.iter().map(|p| p.map(|x| x.value)).collect();
        assert!(evaluate(&ctx, &mol, &basis, &p, &w, &second, None).is_ok());
    }
}
