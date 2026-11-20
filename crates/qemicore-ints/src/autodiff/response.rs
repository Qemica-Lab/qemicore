//! Native explicit AO derivatives for molecular RHF and UHF response.
//!
//! Ordered shell quartets are streamed directly into J' and K' at fixed AO
//! density, without allocating a four-index derivative tensor. These are the
//! existing value kernels at Dual, not differences or analytic derivative blocks.

use super::{invalid, md, validate};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, Real},
    workspace::Reservation,
};

pub mod model;
pub mod supplied;
pub mod unrestricted;

/// Retained matrices and metadata for the bounded (at most 32 AO) proof domain.
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Conservative kernel scratch, as in the original native AD contraction.
pub const WORKSPACE_BYTES: u64 = 16 << 20;

/// Explicit native values and tangents with AO density held fixed.
#[derive(Debug)]
pub struct Terms<'a> {
    /// AO overlap S.
    pub overlap: Matrix<f64>,
    /// S', per Bohr of the seeded nuclear displacement.
    pub overlap_derivative: Matrix<f64>,
    /// Complete core Hamiltonian (ordinary T + V or the supplied core).
    pub core: Matrix<f64>,
    /// h', including motion of basis and attraction centers.
    pub core_derivative: Matrix<f64>,
    /// F = h + J(P) - K(P)/2, unscreened.
    pub fock: Matrix<f64>,
    /// Explicit Fock derivative h' + G'(P); excludes G(P').
    pub fock_derivative: Matrix<f64>,
    /// Nuclear repulsion value (Ha) and directional derivative (Ha/Bohr).
    pub nuclear: Dual,
    _memory: Reservation<'a>,
}

/// Assemble the explicit molecular perturbation for a supplied AO density.
///
/// The density is a constant, not a dual variable. Each dimensionless Cartesian
/// seed moves both its atom's basis functions and its nuclear attraction center;
/// exponents/contractions/topology remain fixed. Values and tangents are
/// unscreened. Opposite matrix triangles are averaged only after checking their
/// agreement to 1e-10 times the matrix scale (at least one), in fixed order.
///
/// # Errors
/// Inherits [`super::validate`] proof limits (32 atoms/AOs, s/p/d, at most 12
/// primitives per shell), and rejects malformed/nonfinite nonsymmetric density
/// or seeds, cancellation, nonfinite results and insufficient memory. Output
/// memory stays charged until drop; scratch is released before return.
pub fn assemble<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    direction: &[[f64; 3]],
) -> Result<Terms<'a>> {
    let raw = assemble_channels::<1>(
        ctx,
        mol,
        basis,
        &[density],
        direction,
        None,
        |g, eri, size, offset| digest(&mut g[0], density, eri, size, offset),
    )?;
    let [fock] = raw.fock;
    let [fock_derivative] = raw.fock_derivative;
    Ok(Terms {
        overlap: raw.overlap,
        overlap_derivative: raw.overlap_derivative,
        core: raw.core,
        core_derivative: raw.core_derivative,
        fock,
        fock_derivative,
        nuclear: raw.nuclear,
        _memory: raw.memory,
    })
}

struct ChannelTerms<'a, const N: usize> {
    overlap: Matrix<f64>,
    overlap_derivative: Matrix<f64>,
    core: Matrix<f64>,
    core_derivative: Matrix<f64>,
    fock: [Matrix<f64>; N],
    fock_derivative: [Matrix<f64>; N],
    nuclear: Dual,
    memory: Reservation<'a>,
}

#[allow(
    clippy::too_many_lines,
    reason = "single admitted native shell traversal"
)]
fn assemble_channels<'a, const N: usize>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: &[&Matrix<f64>],
    direction: &[[f64; 3]],
    model: Option<&crate::relativistic::ecp::LocalDirectionalTerms>,
    digest: impl Fn(&mut [Matrix<Dual>; N], &[Dual], [usize; 4], [usize; 4]),
) -> Result<ChannelTerms<'a, N>> {
    ctx.check_cancelled()?;
    validate(mol, basis)?;
    if let Some(model) = model {
        self::model::validate(basis, model)?;
        if direction.iter().flatten().any(|x| x.abs() > 1.) {
            return Err(invalid("model response seed components must be in [-1,1]"));
        }
    }
    let n = basis.n_functions();
    for density in densities {
        if density.rows() != n || density.cols() != n || !density.all_finite() {
            return Err(invalid("a finite nbf by nbf density is required"));
        }
        for i in 0..n {
            for j in 0..i {
                if (density.get(i, j) - density.get(j, i)).abs() > 1e-12 {
                    return Err(invalid("density must be symmetric"));
                }
            }
        }
    }
    if direction.len() != mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid(
            "one finite Cartesian direction is required per atom",
        ));
    }
    let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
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
    let nuclei: Vec<_> = mol
        .atoms
        .iter()
        .zip(&positions)
        .map(|(a, &p)| (f64::from(a.z), p))
        .collect();
    let mut nuclear = Dual::constant(0.);
    if let Some(model) = model {
        nuclear = Dual {
            value: model.hamiltonian.nuclear_repulsion,
            derivative: model.nuclear_repulsion_derivative,
        };
    } else {
        for (i, &(zi, pi)) in nuclei.iter().enumerate() {
            for &(zj, pj) in &nuclei[..i] {
                let r = [0, 1, 2].map(|d| pi[d] - pj[d]);
                nuclear +=
                    Dual::constant(zi * zj) / (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            }
        }
    }
    let offsets = basis.shell_offsets();
    let mut overlap = Matrix::<Dual>::zeros(n, n);
    let mut core = Matrix::<Dual>::zeros(n, n);
    let mut g = std::array::from_fn(|_| Matrix::<Dual>::zeros(n, n));
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            let (s, t) = md::overlap_kinetic_at(si, sj, positions[si.atom], positions[sj.atom]);
            let v = if let Some(model) = model {
                let mut block = Vec::with_capacity(si.size() * sj.size());
                for mu in 0..si.size() {
                    for nu in 0..sj.size() {
                        let (a, b) = (offsets[i] + mu, offsets[j] + nu);
                        block.push(Dual {
                            value: model.hamiltonian.attraction.get(a, b),
                            derivative: model.attraction_derivative.get(a, b),
                        });
                    }
                }
                block
            } else {
                md::nuclear_at(si, sj, positions[si.atom], positions[sj.atom], &nuclei)
            };
            for mu in 0..si.size() {
                for nu in 0..sj.size() {
                    let slot = mu * sj.size() + nu;
                    overlap.set(offsets[i] + mu, offsets[j] + nu, s[slot]);
                    core.set(offsets[i] + mu, offsets[j] + nu, t[slot] + v[slot]);
                }
            }
            for (k, sk) in basis.shells.iter().enumerate() {
                for (l, sl) in basis.shells.iter().enumerate() {
                    ctx.check_cancelled()?;
                    let shells = [si, sj, sk, sl];
                    let eri = md::eri_at(shells, shells.map(|s| positions[s.atom]));
                    digest(
                        &mut g,
                        &eri,
                        shells.map(qemicore_basis::Shell::size),
                        [offsets[i], offsets[j], offsets[k], offsets[l]],
                    );
                }
            }
        }
    }
    let mut fock = std::array::from_fn(|_| Matrix::zeros(n, n));
    let mut fock_derivative = std::array::from_fn(|_| Matrix::zeros(n, n));
    for (spin, g) in g.into_iter().enumerate() {
        let mut channel = Matrix::<Dual>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                channel.set(i, j, core.get(i, j) + g.get(i, j));
            }
        }
        (fock[spin], fock_derivative[spin]) = split(&channel)?;
    }
    let (overlap, overlap_derivative) = split(&overlap)?;
    let (core, core_derivative) = split(&core)?;
    ctx.check_cancelled()?;
    if !nuclear.value.is_finite() || !nuclear.derivative.is_finite() {
        return Err(invalid("nonfinite nuclear value or derivative"));
    }
    Ok(ChannelTerms {
        overlap,
        overlap_derivative,
        core,
        core_derivative,
        fock,
        fock_derivative,
        nuclear,
        memory,
    })
}

fn digest<R: Real>(
    g: &mut Matrix<R>,
    density: &Matrix<f64>,
    eri: &[R],
    size: [usize; 4],
    offset: [usize; 4],
) {
    for mu in 0..size[0] {
        for nu in 0..size[1] {
            for la in 0..size[2] {
                for sig in 0..size[3] {
                    let [a, b, c, d] = [
                        offset[0] + mu,
                        offset[1] + nu,
                        offset[2] + la,
                        offset[3] + sig,
                    ];
                    let value = eri[((mu * size[1] + nu) * size[2] + la) * size[3] + sig];
                    g.set(a, b, g.get(a, b) + R::from_f64(density.get(c, d)) * value);
                    g.set(
                        a,
                        c,
                        g.get(a, c) - R::from_f64(0.5 * density.get(b, d)) * value,
                    );
                }
            }
        }
    }
}

fn split(m: &Matrix<Dual>) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let mut value = Matrix::zeros(m.rows(), m.cols());
    let mut derivative = Matrix::zeros(m.rows(), m.cols());
    let scale = m.as_slice().iter().fold([1.0_f64; 2], |s, x| {
        [s[0].max(x.value.abs()), s[1].max(x.derivative.abs())]
    });
    for i in 0..m.rows() {
        for j in 0..=i {
            let (a, b) = (m.get(i, j), m.get(j, i));
            if [a.value, b.value, a.derivative, b.derivative]
                .iter()
                .any(|x| !x.is_finite())
                || (a.value - b.value).abs() > 1e-10 * scale[0]
                || (a.derivative - b.derivative).abs() > 1e-10 * scale[1]
            {
                return Err(invalid("nonfinite or asymmetric native response terms"));
            }
            let v = 0.5 * a.value + 0.5 * b.value;
            let d = 0.5 * a.derivative + 0.5 * b.derivative;
            value.set(i, j, v);
            value.set(j, i, v);
            derivative.set(i, j, d);
            derivative.set(j, i, d);
        }
    }
    Ok((value, derivative))
}

#[cfg(test)]
mod tests;
