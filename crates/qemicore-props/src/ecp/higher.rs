//! Octupole and hexadecapole of a paired valence density and its effective ions.
//!
//! The same model as [`super::moments`], two ranks up. The electrons are the
//! explicit valence electrons of the pair, described by pseudo-orbitals; the
//! nuclei are effective point ions of charge Z minus the replaced core. The
//! replaced electrons contribute nothing of their own: a frozen spherical core
//! has the exterior field of a point charge at its nucleus, which is what the
//! effective ion charge already is, and the isotropic terms such a core adds to
//! a raw moment are exactly what the traceless Buckingham form removes. No
//! core density is reconstructed, the core does not polarize, and no effective
//! property-operator correction restores the nodal structure the
//! pseudo-orbitals lack near the nucleus. These are moments of the valence
//! model, not all-electron moments.
use crate::{Hexadecapole, Octupole};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{Axis, MdEngine, OneElectronOperator, operator::MolecularOperator};
use qemicore_tensor::{dense::Matrix, operator::OneBody};

/// Traceless third moment of the valence model, not a relaxed response.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValenceOctupole {
    /// Effective-ion minus valence-electron Buckingham octupole.
    pub octupole: Octupole,
    /// Actual Tr(PS), checked against the paired valence count, never rescaled.
    pub electron_count: f64,
}

/// Traceless fourth moment of the valence model, not a relaxed response.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValenceHexadecapole {
    /// Effective-ion minus valence-electron Buckingham hexadecapole.
    pub hexadecapole: Hexadecapole,
    /// Actual Tr(PS), checked against the paired valence count, never rescaled.
    pub electron_count: f64,
}

/// Compute the Buckingham octupole from a finite symmetric spin-summed density.
///
/// Uses the physical nuclear-charge centre, not the effective-ion charge
/// centre, as [`super::moments`] does; the value depends on that origin unless
/// the charge, dipole and quadrupole of the model all vanish. Gaussian and
/// ionic coordinates are shifted before integral evaluation, so the ten native
/// third-moment matrices are taken about the reporting origin directly and
/// dropped one at a time under complete parent-funded admission. The tensor is
/// formed by the same function as `crate::octupole`. No SCF is invoked, and
/// no density provenance, representability or physical accuracy is inferred
/// from the electron-count check.
///
/// # Errors
/// Refuses mismatched/nonfinite/asymmetric density, incorrect valence count,
/// nonfinite integral/report arithmetic, insufficient memory or cancellation.
pub fn octupole(ctx: &Ctx, pair: &PairedBasis, density: &Matrix<f64>) -> Result<ValenceOctupole> {
    let components = Axis::TRIPLES.map(|(a, b, c)| [a, b, c]);
    let raw = contract(ctx, pair, density, &components, |[a, b, c]| {
        OneElectronOperator::ThirdMoment(a, b, c)
    })?;
    let mut sorted = [[[0.; 3]; 3]; 3];
    for (axes, value) in components.iter().zip(&raw.values) {
        let mut slot = axes.map(Axis::index);
        slot.sort_unstable();
        sorted[slot[0]][slot[1]][slot[2]] = *value;
    }
    // One evaluated component per unordered triple, copied to its permutations.
    let moment: [[[f64; 3]; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                let mut slot = [i, j, k];
                slot.sort_unstable();
                sorted[slot[0]][slot[1]][slot[2]]
            })
        })
    });
    let octupole = Octupole {
        traceless_au: crate::octupole::traceless(&moment),
        origin: raw.origin,
    };
    crate::moment_validation::finite(
        ctx,
        FIELD,
        raw.origin
            .into_iter()
            .chain([raw.electron_count])
            .chain(octupole.traceless_au.into_iter().flatten().flatten())
            .chain(
                octupole
                    .debye_angstrom_squared()
                    .into_iter()
                    .flatten()
                    .flatten(),
            ),
    )?;
    Ok(ValenceOctupole {
        octupole,
        electron_count: raw.electron_count,
    })
}

/// Compute the Buckingham hexadecapole from a finite symmetric spin-summed density.
///
/// As [`octupole`], with the fifteen native fourth-moment matrices and the
/// tensor of `crate::hexadecapole`. The value depends on the origin unless
/// every lower moment of the model vanishes.
///
/// # Errors
/// Refuses mismatched/nonfinite/asymmetric density, incorrect valence count,
/// nonfinite integral/report arithmetic, insufficient memory or cancellation.
pub fn hexadecapole(
    ctx: &Ctx,
    pair: &PairedBasis,
    density: &Matrix<f64>,
) -> Result<ValenceHexadecapole> {
    let components = Axis::QUADRUPLES.map(|(a, b, c, d)| [a, b, c, d]);
    let raw = contract(ctx, pair, density, &components, |[a, b, c, d]| {
        OneElectronOperator::FourthMoment(a, b, c, d)
    })?;
    let mut sorted = [[[[0.; 3]; 3]; 3]; 3];
    for (axes, value) in components.iter().zip(&raw.values) {
        let mut slot = axes.map(Axis::index);
        slot.sort_unstable();
        sorted[slot[0]][slot[1]][slot[2]][slot[3]] = *value;
    }
    let hexadecapole = Hexadecapole {
        traceless_au: crate::hexadecapole::traceless(&crate::hexadecapole::symmetric(&sorted)),
        origin: raw.origin,
    };
    crate::moment_validation::finite(
        ctx,
        FIELD,
        raw.origin
            .into_iter()
            .chain([raw.electron_count])
            .chain(
                hexadecapole
                    .traceless_au
                    .into_iter()
                    .flatten()
                    .flatten()
                    .flatten(),
            )
            .chain(
                hexadecapole
                    .debye_angstrom_cubed()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .flatten(),
            ),
    )?;
    Ok(ValenceHexadecapole {
        hexadecapole,
        electron_count: raw.electron_count,
    })
}

const FIELD: &str = "props.ecp.higher_moments";

/// Effective-ion minus valence-electron raw moments about the reporting origin.
struct Raw {
    values: Vec<f64>,
    origin: [f64; 3],
    electron_count: f64,
}

/// Contract the requested moment operators of one rank with the density.
fn contract<const RANK: usize>(
    ctx: &Ctx,
    pair: &PairedBasis,
    density: &Matrix<f64>,
    components: &[[Axis; RANK]],
    operator: impl Fn([Axis; RANK]) -> OneElectronOperator,
) -> Result<Raw> {
    ctx.check_cancelled()?;
    let bytes = super::workspace_bytes(ctx, pair)?;
    let n = pair.basis().n_functions();
    if density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-12 * density.max_abs().max(1.))
    {
        return Err(super::invalid(
            "requires a matching finite symmetric valence density",
        ));
    }
    let work = ctx.child("ecp-moments").reserve_memory(bytes)?;
    let raw = {
        let _stage = work.stage("expectation");
        work.check_cancelled()?;
        evaluate(&work, pair, density, components, operator)?
    };
    work.check_cancelled()?;
    Ok(raw)
}

fn evaluate<const RANK: usize>(
    ctx: &Ctx,
    pair: &PairedBasis,
    density: &Matrix<f64>,
    components: &[[Axis; RANK]],
    operator: impl Fn([Axis; RANK]) -> OneElectronOperator,
) -> Result<Raw> {
    let (origin, mol, basis) = super::centred(pair)?;
    let representation = crate::moment_validation::basis(ctx, &mol, &basis)?;
    let expectation = |operator| -> Result<f64> {
        let matrix =
            MolecularOperator::new(representation, &mol, &MdEngine, operator).matrix(ctx)?;
        crate::expectation::density_matrix(ctx, density, &matrix)
    };
    let electron_count = expectation(OneElectronOperator::Overlap)?;
    let expected = (pair.occupation().alpha + pair.occupation().beta) as f64;
    if (electron_count - expected).abs() > super::ELECTRON_TOLERANCE * expected.max(1.) {
        return Err(super::invalid(
            "density/metric electron count disagrees with paired valence occupation",
        ));
    }
    let mut values = Vec::with_capacity(components.len());
    for axes in components {
        // The ions of the model: Z minus the replaced core, at the nuclei.
        let mut value = 0.;
        for (atom, potential) in mol.atoms.iter().zip(pair.potentials()) {
            let r = [atom.position.x, atom.position.y, atom.position.z];
            let mut term = f64::from(potential.local().effective_charge());
            for axis in axes {
                term *= r[axis.index()];
            }
            value += term;
        }
        values.push(value - expectation(operator(*axes))?);
    }
    Ok(Raw {
        values,
        origin,
        electron_count,
    })
}
