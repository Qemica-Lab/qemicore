//! Fixed-decoupling quadrupole provenance and structural cache freshness.
use super::Input;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        result::{CalcResult, QuadrupoleBlock},
        x2c::X2cQuadrupole,
    },
};
use qemicore_ints::relativistic::x2c::{
    MolecularHamiltonian, picture_change::SECOND_MOMENT_CONVENTION,
};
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
    if !input.quadrupole {
        return Ok(());
    }
    let stage = ctx.stage("x2c_quadrupole");
    stage.check_cancelled()?;
    // The <=32-AO spin sum is covered by the caller's live workflow reservation.
    let total = beta.map(|b| alpha.axpy(1., b)).transpose()?;
    let got =
        qemicore_props::x2c::quadrupole(&stage, &input.mol, h, total.as_ref().unwrap_or(alpha))?;
    let moment = got.quadrupole;
    result
        .x2c
        .as_mut()
        .expect("X2C solver recorded its Hamiltonian")
        .quadrupole = Some(X2cQuadrupole {
        convention: SECOND_MOMENT_CONVENTION.into(),
        interpretation: INTERPRETATION.into(),
        electron_count: got.electron_count,
        moment: QuadrupoleBlock {
            au: moment.traceless_au,
            debye_angstrom: moment.debye_angstrom(),
            origin_bohr: moment.origin,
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
    let got = result.x2c.as_ref().and_then(|x| x.quadrupole.as_ref());
    let Some(expected) = expected else {
        return got.is_none();
    };
    let Some(got) = got else {
        return false;
    };
    let moment = qemicore_props::Quadrupole {
        traceless_au: got.moment.au,
        origin: got.moment.origin_bohr,
    };
    let tensor = moment.traceless_au;
    let scale = tensor
        .iter()
        .flatten()
        .fold(1_f64, |scale, x| scale.max(x.abs()));
    let trace = tensor[0][0] + tensor[1][1] + tensor[2][2];
    got.convention == SECOND_MOMENT_CONVENTION
        && got.interpretation == INTERPRETATION
        && got.electron_count.is_finite()
        && (got.electron_count - expected.electrons).abs() <= 1e-7 * expected.electrons.max(1.)
        && tensor.iter().flatten().all(|x| x.is_finite())
        && trace.is_finite()
        && trace.abs() <= 1e-12 * scale
        && (0..3).all(|i| (0..3).all(|j| tensor[i][j].to_bits() == tensor[j][i].to_bits()))
        && moment.origin.map(f64::to_bits) == expected.origin.map(f64::to_bits)
        && got.moment.debye_angstrom.map(|row| row.map(f64::to_bits))
            == moment.debye_angstrom().map(|row| row.map(f64::to_bits))
        && got
            .moment
            .debye_angstrom
            .iter()
            .flatten()
            .all(|x| x.is_finite())
}
