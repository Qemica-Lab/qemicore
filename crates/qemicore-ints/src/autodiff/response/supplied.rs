//! Native HF/hybrid explicit response with a complete caller-supplied dual core.
//! No ordinary attraction or point-nuclear interaction is evaluated here.
use super::{ChannelTerms, Terms, digest, invalid, md, split, unrestricted};
pub use super::{OUTPUT_BYTES, WORKSPACE_BYTES};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{basis::SampleScalar, dense::Matrix, dual::Dual, workspace::Reservation};

/// Assemble `F = h + J(P) - K(P)/2` and its explicit nuclear derivative.
///
/// The complete supplied core/nuclear pair scalar includes all model response.
/// Only native overlap and ordinary unscreened ERIs are differentiated here;
/// density, exponents and contractions are fixed. The caller must ensure the
/// supplied scalars belong to this geometry, basis and direction. Coincident
/// centres are allowed when the supplied physical nuclear model permits them.
/// This is not an SCF solve or a relaxed response.
///
/// # Errors
/// Requires the stationary 32-atom/AO, s/p/d, 12-primitive domain, a finite
/// symmetric density/core, finite nuclear channels and one finite seed per atom.
/// Retains 1 MiB and reserves 16 MiB scratch, excluding inputs. Numeric failure,
/// cancellation or admission failure returns no partial result.
pub fn assemble_rhf<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    direction: &[[f64; 3]],
    core: &Matrix<Dual>,
    nuclear: Dual,
) -> Result<Terms<'a>> {
    let raw = assemble_channels(
        ctx,
        mol,
        basis,
        &[density],
        direction,
        core,
        nuclear,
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

/// Assemble both `F_s = h + J(Pa+Pb) - K(Ps)` and their explicit derivatives.
///
/// Inherits [`assemble_rhf`]'s complete-core provenance, fixed-density domain,
/// unscreened traversal and 1 MiB retained/16 MiB scratch admission. Both spin
/// densities have one electron per occupied orbital and are validated. No XC,
/// ordinary attraction, point pair energy or relaxed density is added.
///
/// # Errors
/// As [`assemble_rhf`], including finite symmetric checks on both densities.
pub fn assemble_uhf<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    direction: &[[f64; 3]],
    core: &Matrix<Dual>,
    nuclear: Dual,
) -> Result<unrestricted::Terms<'a>> {
    assemble_hybrid(ctx, mol, basis, densities, direction, core, nuclear, 1.)
}

/// Assemble `F_s = h + J(Pa+Pb) - a_x K(Ps)` with a fixed exchange fraction.
/// No semilocal XC is included. Complete core/nuclear provenance, domain,
/// ownership and screening conventions are those of [`assemble_uhf`].
///
/// # Errors
/// As [`assemble_uhf`]; additionally requires finite `exact_exchange` in `[0,1]`.
pub fn assemble_hybrid<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: [&Matrix<f64>; 2],
    direction: &[[f64; 3]],
    core: &Matrix<Dual>,
    nuclear: Dual,
    exact_exchange: f64,
) -> Result<unrestricted::Terms<'a>> {
    ctx.check_cancelled()?;
    if !(0.0..=1.0).contains(&exact_exchange) {
        return Err(invalid("exact exchange must be finite and in [0,1]"));
    }
    let raw = assemble_channels(
        ctx,
        mol,
        basis,
        &densities,
        direction,
        core,
        nuclear,
        |g, eri, size, offset| {
            unrestricted::digest(g, densities, eri, size, offset, exact_exchange);
        },
    )?;
    Ok(unrestricted::pack(raw, exact_exchange))
}

fn assemble_channels<'a, const N: usize>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    densities: &[&Matrix<f64>],
    direction: &[[f64; 3]],
    core: &Matrix<Dual>,
    nuclear: Dual,
    digest: impl Fn(&mut [Matrix<Dual>; N], &[Dual], [usize; 4], [usize; 4]),
) -> Result<ChannelTerms<'a, N>> {
    ctx.check_cancelled()?;
    super::super::stationary::validate(mol, basis)?;
    for density in densities {
        super::super::validate_weights(basis, density, density)?;
    }
    let n = basis.n_functions();
    if core.rows() != n
        || core.cols() != n
        || !nuclear.is_finite()
        || direction.len() != mol.len()
        || direction.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "supplied core/nuclei/seeds must be finite and match the basis/molecule",
        ));
    }
    let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let (core_value, core_derivative) = split(core)?;
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .zip(direction)
        .map(|(atom, seed)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            std::array::from_fn(|d| Dual {
                value: p[d],
                derivative: seed[d],
            })
        })
        .collect();
    let offsets = basis.shell_offsets();
    let mut overlap = Matrix::<Dual>::square(n);
    let mut g = std::array::from_fn(|_| Matrix::<Dual>::square(n));
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            let (s, _) = md::overlap_kinetic_at(si, sj, positions[si.atom], positions[sj.atom]);
            for mu in 0..si.size() {
                for nu in 0..sj.size() {
                    overlap.set(offsets[i] + mu, offsets[j] + nu, s[mu * sj.size() + nu]);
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
    let mut fock = std::array::from_fn(|_| Matrix::square(n));
    let mut fock_derivative = std::array::from_fn(|_| Matrix::square(n));
    for (spin, mut g) in g.into_iter().enumerate() {
        for i in 0..n {
            for j in 0..n {
                g.set(i, j, core.get(i, j) + g.get(i, j));
            }
        }
        (fock[spin], fock_derivative[spin]) = split(&g)?;
    }
    let (overlap, overlap_derivative) = split(&overlap)?;
    ctx.check_cancelled()?;
    Ok(ChannelTerms {
        overlap,
        overlap_derivative,
        core: core_value,
        core_derivative,
        fock,
        fock_derivative,
        nuclear,
        memory,
    })
}
