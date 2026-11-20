//! Traceless scalar electric octupoles and hexadecapoles at the nuclear charge centre.
//!
//! Both are picture-changed exactly as the dipole and quadrupole of this
//! module are: the third and fourth moments of the electrons are traces of the
//! supplied two-component density with the operators of
//! [`picture_change::higher_moment`], which lift the full multiplicative
//! moment through the large and the restricted-kinetic-balance small
//! component. They are fixed-decoupling expectations. The origin is the same
//! nuclear charge centre, and the traceless tensors are formed by the same
//! Buckingham functions as [`crate::octupole`] and [`crate::hexadecapole`], so
//! that lifts taken to the nonrelativistic limit give the ordinary moments.
use super::{WORKSPACE_BYTES, charge_centre};
use crate::{Hexadecapole, Octupole};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Axis,
    relativistic::x2c::{MolecularHamiltonian, picture_change},
};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Same-decoupling octupole expectation, without a physical error certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OctupoleExpectation {
    /// Buckingham tensor in atomic units and its origin in Bohr.
    pub octupole: Octupole,
    /// Trace of the supplied spin-summed density with the two-component metric.
    pub electron_count: f64,
}

/// Same-decoupling hexadecapole expectation, without a physical error certificate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HexadecapoleExpectation {
    /// Buckingham tensor in atomic units and its origin in Bohr.
    pub hexadecapole: Hexadecapole,
    /// Trace of the supplied spin-summed density with the two-component metric.
    pub electron_count: f64,
}

/// Contract scalar picture-changed third moments with the supplied density.
///
/// Uses the nuclear charge centre and Buckingham's
/// `Ω_klm = [5 T_klm - (δ_lm W_k + δ_km W_l + δ_kl W_m)]/2`, `W_a = Σ_d T_dda`,
/// with `T` the nuclear minus electronic third moment about that centre. A
/// spherical finite nuclear charge adds `σ²(δ_kl R_m + δ_km R_l + δ_lm R_k)`
/// to its own third moment, which this traceless form removes exactly; its
/// effect on the electronic lifts remains. The value depends on the origin
/// unless the charge, dipole and quadrupole all vanish. The density must
/// belong to this molecule and retained Hamiltonian. Shape, finite arithmetic
/// and electron number are checked, not representability, provenance or
/// physical basis accuracy. No SCF or external engine is invoked.
///
/// # Errors
/// Inherits native higher-moment limits and refuses malformed density,
/// incorrect electron count, nonfinite arithmetic, cancellation or insufficient
/// memory. Peak additional allowance is [`WORKSPACE_BYTES`]; the result retains
/// no lease. This is not a relaxed field-gradient response, a derivative of
/// field-dependent decoupling or a spin-orbit/two-electron property.
pub fn octupole(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
) -> Result<OctupoleExpectation> {
    let state = admit(ctx, mol, h, density)?;
    let mut sorted = [[[0.; 3]; 3]; 3];
    for (a, b, c) in Axis::TRIPLES {
        let mut slot = [a.index(), b.index(), c.index()];
        slot.sort_unstable();
        sorted[slot[0]][slot[1]][slot[2]] =
            component(ctx, mol, h, density, state.origin, &[a, b, c])?;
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
    let traceless_au = crate::octupole::traceless(&moment);
    let octupole = Octupole {
        traceless_au,
        origin: state.origin,
    };
    if traceless_au
        .iter()
        .flatten()
        .flatten()
        .chain(octupole.debye_angstrom_squared().iter().flatten().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite picture-changed octupole"));
    }
    ctx.check_cancelled()?;
    Ok(OctupoleExpectation {
        octupole,
        electron_count: state.electrons,
    })
}

/// Contract scalar picture-changed fourth moments with the supplied density.
///
/// Uses the nuclear charge centre and the Buckingham tensor of
/// `crate::hexadecapole`, `Φ = [35 M - 5(δW pairs) + (δδ pairs) U]/8`, with
/// `M` the nuclear minus electronic fourth moment about that centre. As for
/// the octupole, spherical finite nuclear widths cancel from the traceless
/// tensor, the value depends on the origin unless every lower moment vanishes,
/// and nothing about the density beyond shape, finiteness and electron number
/// is checked. No SCF or external engine is invoked.
///
/// # Errors
/// As [`octupole`]: native higher-moment limits, malformed density, incorrect
/// electron count, nonfinite arithmetic, cancellation or insufficient memory.
/// Not a relaxed field-gradient response or spin-orbit/two-electron property.
pub fn hexadecapole(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
) -> Result<HexadecapoleExpectation> {
    let state = admit(ctx, mol, h, density)?;
    let mut sorted = [[[[0.; 3]; 3]; 3]; 3];
    for (a, b, c, d) in Axis::QUADRUPLES {
        let mut slot = [a.index(), b.index(), c.index(), d.index()];
        slot.sort_unstable();
        sorted[slot[0]][slot[1]][slot[2]][slot[3]] =
            component(ctx, mol, h, density, state.origin, &[a, b, c, d])?;
    }
    let traceless_au = crate::hexadecapole::traceless(&crate::hexadecapole::symmetric(&sorted));
    let hexadecapole = Hexadecapole {
        traceless_au,
        origin: state.origin,
    };
    if traceless_au
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .chain(
            hexadecapole
                .debye_angstrom_cubed()
                .iter()
                .flatten()
                .flatten()
                .flatten(),
        )
        .any(|v| !v.is_finite())
    {
        return Err(invalid("nonfinite picture-changed hexadecapole"));
    }
    ctx.check_cancelled()?;
    Ok(HexadecapoleExpectation {
        hexadecapole,
        electron_count: state.electrons,
    })
}

/// The checked density, its electron number and the reporting origin, with the
/// contraction allowance held for as long as components are evaluated.
struct Admitted<'ctx> {
    origin: [f64; 3],
    electrons: f64,
    _work: Reservation<'ctx>,
}

fn admit<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
) -> Result<Admitted<'ctx>> {
    ctx.check_cancelled()?;
    let n = h.overlap.rows();
    if density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-12 * density.max_abs().max(1.))
    {
        return Err(invalid(
            "requires a matching finite symmetric spin-summed density",
        ));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let work = Reservation::new(ctx, 1024 * 1024)?;
    let electrons = crate::expectation::density_matrix(ctx, density, &h.overlap)?;
    let expected = f64::from(mol.n_electrons()?);
    if (electrons - expected).abs() > 1e-7 * expected.max(1.) {
        return Err(invalid(
            "density/metric electron count disagrees with the molecule",
        ));
    }
    Ok(Admitted {
        origin: charge_centre(mol)?,
        electrons,
        _work: work,
    })
}

/// Nuclear minus electronic moment `Σ_A Z_A Π_a (R_A-O)_a - Tr(P f)` for one
/// component, with `f` the picture-changed operator about the same origin.
fn component(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
    origin: [f64; 3],
    axes: &[Axis],
) -> Result<f64> {
    let mut value = 0.;
    for atom in &mol.atoms {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        let mut term = f64::from(atom.z);
        for axis in axes {
            term *= r[axis.index()] - origin[axis.index()];
        }
        value += term;
    }
    let operator = picture_change::higher_moment(
        ctx,
        mol,
        h,
        Point::bohr(origin[0], origin[1], origin[2]),
        axes,
    )?;
    Ok(value - crate::expectation::density_matrix(ctx, density, &operator.matrix)?)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "x2c.higher_moments".into(),
        message: message.into(),
    }
}
