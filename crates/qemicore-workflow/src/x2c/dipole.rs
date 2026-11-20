//! Explicit fixed-decoupling property provenance and structural cache guards.
use super::Input;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        result::{CalcResult, DipoleBlock},
        x2c::X2cDipole,
    },
};
use qemicore_ints::relativistic::x2c::{MolecularHamiltonian, picture_change::CONVENTION};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

const INTERPRETATION: &str = "fixed-decoupling-expectation";

pub(super) fn record(
    ctx: &Ctx,
    input: &Input<'_>,
    h: &MolecularHamiltonian<'_>,
    alpha: &Matrix<f64>,
    beta: Option<&Matrix<f64>>,
    result: &mut CalcResult,
) -> Result<()> {
    if !input.dipole {
        return Ok(());
    }
    let stage = ctx.stage("x2c_dipole");
    stage.check_cancelled()?;
    // Original X2C SCF spaces are <=32 AOs; this small spin sum is covered by
    // the live workflow reservation, not hidden in the native operator budget.
    let total = beta.map(|b| alpha.axpy(1., b)).transpose()?;
    let got = qemicore_props::x2c::dipole(&stage, &input.mol, h, total.as_ref().unwrap_or(alpha))?;
    let dipole = got.dipole;
    result
        .x2c
        .as_mut()
        .expect("X2C solver recorded its Hamiltonian")
        .dipole = Some(X2cDipole {
        convention: CONVENTION.into(),
        interpretation: INTERPRETATION.into(),
        electron_count: got.electron_count,
        moment: DipoleBlock {
            au: dipole.au,
            debye: dipole.debye(),
            magnitude_debye: dipole.magnitude_debye(),
            origin_bohr: dipole.origin,
        },
    });
    Ok(())
}

pub(super) struct Expected {
    origin: [f64; 3],
    electrons: f64,
}
pub(super) fn expected(mol: &Molecule) -> Result<Expected> {
    Ok(Expected {
        origin: qemicore_props::x2c::charge_centre(mol)?,
        electrons: f64::from(mol.n_electrons()?),
    })
}

pub(super) fn valid_result(result: &CalcResult, expected: Option<&Expected>) -> bool {
    let got = result.x2c.as_ref().and_then(|x| x.dipole.as_ref());
    let Some(expected) = expected else {
        return got.is_none();
    };
    let Some(got) = got else {
        return false;
    };
    let dipole = qemicore_props::Dipole {
        au: got.moment.au,
        origin: got.moment.origin_bohr,
    };
    got.convention == CONVENTION
        && got.interpretation == INTERPRETATION
        && got.electron_count.is_finite()
        && (got.electron_count - expected.electrons).abs() <= 1e-7 * expected.electrons.max(1.)
        && dipole.au.iter().all(|v| v.is_finite())
        && dipole.origin.map(f64::to_bits) == expected.origin.map(f64::to_bits)
        && got.moment.debye.map(f64::to_bits) == dipole.debye().map(f64::to_bits)
        && got.moment.magnitude_debye.is_finite()
        && got.moment.magnitude_debye.to_bits() == dipole.magnitude_debye().to_bits()
}
