//! Original active-space density contraction using the local fermion algebra.
//! No external implementation, data or orbital-occupation approximation.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, dense::Matrix, dual::Real, workspace::Reservation};

use super::{Reference, Sector, determinants, dimension, invalid, ladder, numeric};

/// Real one-particle density of the supplied active-space wavefunction.
///
/// Each block has `D[p,q] = <Psi|a†[q,spin] a[p,spin]|Psi>` in the supplied
/// orthonormal active orbitals. Traces are the active alpha/beta counts, up to
/// the accepted normalization error. Frozen-core occupancy is not included.
/// The sum of both blocks is the spin-summed spatial density. This is not an AO
/// density, an independently verified ground state or a total-spin certificate.
#[derive(Debug, Clone)]
pub struct OneParticleDensity {
    /// Alpha block, with occupations in [0, 1] for an exactly normalized state.
    pub alpha: Matrix<f64>,
    /// Beta block, with occupations in [0, 1] for an exactly normalized state.
    pub beta: Matrix<f64>,
}

/// Shape-only admission for density contraction and its returned matrices.
///
/// Reserves 64 bytes per determinant, 32 per spatial-matrix entry and 4096
/// metadata bytes, rounded upward to a MiB. Caller-owned reference arrays and
/// earlier outputs are additional; the reservation is released on return.
///
/// # Errors
/// Propagates the bounded CI sector restrictions and rejects size overflow.
pub fn density_workspace_bytes(orbitals: usize, sector: Sector) -> Result<u64> {
    let d = u64::try_from(dimension(orbitals, sector)?)
        .map_err(|_| invalid("density dimension overflow"))?;
    let n = u64::try_from(orbitals).map_err(|_| invalid("density orbital count overflow"))?;
    d.checked_mul(64)
        .and_then(|bytes| bytes.checked_add(32 * n * n))
        .and_then(|bytes| bytes.checked_add(4096 + (1 << 20) - 1))
        .map(|bytes| (bytes >> 20) << 20)
        .ok_or_else(|| invalid("density workspace byte count overflow"))
}

pub(super) fn one_particle_density(
    ctx: &Ctx,
    orbitals: usize,
    sector: Sector,
    reference: &Reference,
) -> Result<OneParticleDensity> {
    ctx.check_cancelled()?;
    let d = dimension(orbitals, sector)?;
    if reference.determinants.len() != d || reference.coefficients.len() != d {
        return Err(invalid(
            "density reference does not have the complete sector shape",
        ));
    }
    let _memory = Reservation::new(ctx, density_workspace_bytes(orbitals, sector)?)?;
    if reference.determinants != determinants(orbitals, sector, d) {
        return Err(invalid(
            "density determinant list does not match the declared sector",
        ));
    }
    let mut norm = 0.0;
    for &coefficient in &reference.coefficients {
        ctx.check_cancelled()?;
        if !coefficient.is_finite() {
            return Err(invalid("density amplitudes must be finite"));
        }
        norm += coefficient * coefficient;
    }
    if !norm.is_finite() || (norm - 1.0).abs() > 1e-10 {
        return Err(invalid(
            "density amplitudes must have unit squared norm within 1e-10",
        ));
    }
    let [alpha, beta] = contract(
        ctx,
        orbitals,
        &reference.determinants,
        &reference.coefficients,
    )?;
    ctx.check_cancelled()?;
    Ok(OneParticleDensity { alpha, beta })
}

fn contract<R: Real + SampleScalar>(
    ctx: &Ctx,
    orbitals: usize,
    states: &[u64],
    coefficients: &[R],
) -> Result<[Matrix<R>; 2]> {
    let mut blocks = [Matrix::<R>::square(orbitals), Matrix::<R>::square(orbitals)];
    for (column, &state) in states.iter().enumerate() {
        ctx.check_cancelled()?;
        for (spin, block) in blocks.iter_mut().enumerate() {
            for p in 0..orbitals {
                ctx.check_cancelled()?;
                let Some((annihilated, sign_p)) = ladder(state, 2 * p + spin, false) else {
                    continue;
                };
                for q in 0..orbitals {
                    let Some((created, sign_q)) = ladder(annihilated, 2 * q + spin, true) else {
                        continue;
                    };
                    let row = states
                        .binary_search(&created)
                        .map_err(|_| numeric("density operator left the declared sector"))?;
                    let value = block.get(p, q)
                        + (coefficients[row] * coefficients[column]) * R::from_f64(sign_p * sign_q);
                    if !value.is_finite() {
                        return Err(numeric("nonfinite density contraction"));
                    }
                    block.set(p, q, value);
                }
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn quadratic_density_kernel_preserves_amplitude_tangents_and_refuses_poison() {
        let ctx = Ctx::new();
        let states = [3, 6, 9, 12];
        let values = [0.6, 0.8, 0.0, 0.0];
        let tangents = [-0.8, 0.6, 0.0, 0.0];
        let amplitudes: Vec<_> = values
            .iter()
            .zip(tangents)
            .map(|(&value, derivative)| Dual { value, derivative })
            .collect();
        let expected = contract(&ctx, 2, &states, &values).unwrap();
        let actual = contract(&ctx, 2, &states, &amplitudes).unwrap();
        for spin in 0..2 {
            let derivatives = if spin == 0 {
                [-0.96, 0.28, 0.28, 0.96]
            } else {
                [0.0; 4]
            };
            for ((&value, reference), tangent) in actual[spin]
                .as_slice()
                .iter()
                .zip(expected[spin].as_slice())
                .zip(derivatives)
            {
                assert_eq!(value.value.to_bits(), reference.to_bits());
                assert!((value.derivative - tangent).abs() < 1e-14);
            }
        }
        let mut poison = amplitudes;
        poison[0].derivative = f64::INFINITY;
        assert_eq!(
            contract(&ctx, 2, &states, &poison).unwrap_err().code(),
            "NUMERIC"
        );
    }
}
