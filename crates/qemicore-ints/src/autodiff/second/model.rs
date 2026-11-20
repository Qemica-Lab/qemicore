//! Fixed-weight mixed contractions of complete supplied attraction/ion terms.
use super::super::{
    Densities, evaluate, evaluate_contracted, invalid, stationary, validate_weights,
};
use crate::relativistic::ecp::mixed;
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::HyperDual, workspace::Reservation};

/// Kernel scratch plus bounded model (32² hyper-duals), spin and position buffers.
/// Caller-owned inputs, including the supplied operator bundle, are excluded.
pub const MODEL_WORKSPACE_BYTES: u64 = super::WORKSPACE_BYTES + (64 << 10);

/// Contract `E_ion + P:(T+V_model) + Gamma:ERI - W:S` in four scalar channels.
///
/// `Gamma_abcd = P_ab P_cd/2 - P_ac P_bd/4`. The complete supplied attraction
/// and ion terms replace all-electron terms exactly once, without subtraction.
/// Directions are affine Cartesian displacements; first channels are Ha/Bohr
/// and the mixed channel is Ha/Bohr². All weights are fixed, so this is NOT a
/// relaxed SCF Hessian. The value is a Lagrangian, not an energy (add `W:S`).
/// The caller must certify matching geometry, directions, basis, model and
/// accepted quadrature mesh, and separately supply density/Pulay response.
/// Core/occupation metadata neither reconstruct nor certify the supplied weights.
/// No finite differences, SCF solve or derivative ERI tensor is used.
///
/// # Errors
/// Inherits the bounded AD domain: 32 atoms/shells/AOs, s/p/d, 12 primitives.
/// Requires finite symmetric nbf by nbf weights and all four model matrices,
/// finite ion channels, and two seeds with finite components in [-1,1] per atom.
/// Refuses cancellation, insufficient [`MODEL_WORKSPACE_BYTES`] scratch and
/// nonfinite contractions (`NUMERIC`). Inputs remain caller-owned.
pub fn rhf_model_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    weighted_density: &Matrix<f64>,
    directions: [&[[f64; 3]]; 2],
    model: &mixed::Terms,
) -> Result<HyperDual> {
    contract(
        ctx,
        mol,
        basis,
        Densities::Restricted(density),
        weighted_density,
        directions,
        model,
    )
}

/// Mixed supplied-model HF contraction with separate unit-occupation spins.
///
/// Uses `P=Pa+Pb` and same-spin exchange only. `W` is the total physical Pulay
/// multiplier (also for shared-orbital ROHF), not inferred orbital energies.
/// All weights remain fixed and need not be stationary or idempotent.
///
/// # Errors
/// As [`rhf_model_lagrangian`], checking both spin densities independently.
pub fn uhf_model_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    weighted_density: &Matrix<f64>,
    directions: [&[[f64; 3]]; 2],
    model: &mixed::Terms,
) -> Result<HyperDual> {
    contract(
        ctx,
        mol,
        basis,
        Densities::Unrestricted(densities, 1.),
        weighted_density,
        directions,
        model,
    )
}

/// Mixed supplied-model Coulomb/scaled-exchange contraction, excluding XC.
///
/// `Gamma_abcd = P_ab P_cd/2 - a_x (Pa_ac Pa_bd + Pb_ac Pb_bd)/2`.
/// Full exchange preserves UHF arithmetic; zero skips unused exchange products.
/// This is not a KS energy/Hessian: explicit XC energy, basis/grid derivatives
/// and relaxed spin-density/Pulay response must come from the same functional,
/// mesh and reference. Neither a functional nor a core correction is inferred.
///
/// # Errors
/// As [`uhf_model_lagrangian`], with finite fixed `exact_exchange` in `[0,1]`.
pub fn hybrid_model_lagrangian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    weights: &stationary::Weights<'_>,
    directions: [&[[f64; 3]]; 2],
    model: &mixed::Terms,
    exact_exchange: f64,
) -> Result<HyperDual> {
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
        directions,
        model,
    )
}

fn scalar(value: f64, first: [f64; 2], mixed: f64) -> HyperDual {
    let mut out = HyperDual::directions(value, first[0], first[1]);
    out.derivative.derivative = mixed;
    out
}

fn numeric() -> QError {
    QError::Numeric {
        operation: "mixed model AD contraction".into(),
        message: "nonfinite total spin density or contraction channel".into(),
    }
}

fn validate_model(basis: &BasisSet, model: &mixed::Terms) -> Result<[f64; 4]> {
    for matrix in [
        &model.hamiltonian.attraction,
        &model.attraction_first[0],
        &model.attraction_first[1],
        &model.attraction_mixed,
    ] {
        validate_weights(basis, matrix, matrix)?;
    }
    let ion_channels = [
        model.hamiltonian.nuclear_repulsion,
        model.nuclear_repulsion_first[0],
        model.nuclear_repulsion_first[1],
        model.nuclear_repulsion_mixed,
    ];
    if ion_channels.iter().any(|v| !v.is_finite()) {
        return Err(invalid("model ion channels must be finite"));
    }
    Ok(ion_channels)
}

fn contract(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: Densities<'_>,
    weighted: &Matrix<f64>,
    directions: [&[[f64; 3]]; 2],
    model: &mixed::Terms,
) -> Result<HyperDual> {
    ctx.check_cancelled()?;
    super::validate(mol, basis)?;
    mixed::validate_directions(mol, directions)?;
    match densities {
        Densities::Restricted(p) => validate_weights(basis, p, weighted)?,
        Densities::Unrestricted(spins, _) => {
            for p in spins {
                validate_weights(basis, p, weighted)?;
            }
        }
    }
    let ion_channels = validate_model(basis, model)?;
    let _memory = Reservation::new(ctx, MODEL_WORKSPACE_BYTES)?;
    let total;
    let density = match densities {
        Densities::Restricted(p) => p,
        Densities::Unrestricted([pa, pb], _) => {
            total = pa.axpy(1., pb)?;
            &total
        }
    };
    if !density.all_finite() {
        return Err(numeric());
    }
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            [0, 1, 2].map(|d| HyperDual::directions(p[d], directions[0][i][d], directions[1][i][d]))
        })
        .collect();
    let n = basis.n_functions();
    let mut attraction = Matrix::square(n);
    for a in 0..n {
        for b in 0..n {
            attraction.set(
                a,
                b,
                scalar(
                    model.hamiltonian.attraction.get(a, b),
                    model.attraction_first.each_ref().map(|m| m.get(a, b)),
                    model.attraction_mixed.get(a, b),
                ),
            );
        }
    }
    let overrides = Some((
        scalar(
            ion_channels[0],
            [ion_channels[1], ion_channels[2]],
            ion_channels[3],
        ),
        &attraction,
    ));
    let value = match densities {
        Densities::Restricted(_) => {
            evaluate(ctx, mol, basis, density, weighted, &positions, overrides)
        }
        Densities::Unrestricted([pa, pb], exchange) => evaluate_contracted(
            ctx,
            mol,
            basis,
            density,
            weighted,
            &positions,
            overrides,
            |[a, b, c, d]| {
                let coulomb = 0.5 * density.get(a, b) * density.get(c, d);
                if exchange == 0. {
                    coulomb
                } else {
                    coulomb
                        - (0.5 * exchange)
                            * (pa.get(a, c) * pa.get(b, d) + pb.get(a, c) * pb.get(b, d))
                }
            },
        ),
    }?;
    if [
        value.value.value,
        value.value.derivative,
        value.derivative.value,
        value.derivative.derivative,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(numeric());
    }
    Ok(value)
}
