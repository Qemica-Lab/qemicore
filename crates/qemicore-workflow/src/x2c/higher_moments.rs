//! Fixed-decoupling octupole and hexadecapole provenance and cache freshness.
//!
//! Both ranks are picture-changed like the dipole and quadrupole beside them:
//! the electronic moment is the trace of the two-component density with the
//! lifted third or fourth moment about the nuclear charge centre. Each is an
//! explicit request and only the requested rank is published.
use super::Input;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, HexadecapoleBlock, OctupoleBlock},
        x2c::{X2cHexadecapole, X2cOctupole},
    },
};
use qemicore_ints::relativistic::x2c::{
    MolecularHamiltonian, picture_change::HIGHER_MOMENT_CONVENTION,
};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

const INTERPRETATION: &str = "fixed-decoupling-expectation";
/// Largest pair trace of a published tensor, relative to its largest entry or
/// one: rounding of the Buckingham projection, not a physical tolerance.
const TRACE: f64 = 1e-9;

const OCTUPOLE_RATIONALE: &str = "; scalar RKB picture-changed Buckingham octupole at the nuclear charge centre, the full third moment lifted through both components as a fixed-decoupling expectation rather than a relaxed field-gradient response; origin-dependent unless every lower moment vanishes; no octupole accuracy certificate";
const HEXADECAPOLE_RATIONALE: &str = "; scalar RKB picture-changed Buckingham hexadecapole at the nuclear charge centre, the full fourth moment lifted through both components as a fixed-decoupling expectation rather than a relaxed field-gradient response; origin-dependent unless every lower moment vanishes; no hexadecapole accuracy certificate";

/// What the capabilities document says about the two higher ranks.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "requests": ["task.prop = octupole", "task.prop = hexadecapole"],
        "results": ["x2c.octupole", "x2c.hexadecapole"],
        "published": "the requested rank only",
        "convention": HIGHER_MOMENT_CONVENTION,
        "picture_change": "the full multiplicative third or fourth moment lifted through both the large and the RKB small component, as for the dipole and quadrupole",
        "tensors": "Buckingham traceless octupole and hexadecapole, the ordinary props.octupole and props.hexadecapole definitions",
        "units": ["e Bohr^3", "Debye angstrom^2", "e Bohr^4", "Debye angstrom^3"],
        "origin": "centre of nuclear charge",
        "origin_dependence": "origin-dependent unless every lower moment vanishes",
        "interpretation": INTERPRETATION,
        "additional_memory_bytes": qemicore_props::x2c::WORKSPACE_BYTES,
        "relaxed_field_gradient_response": false,
        "field_relaxed_refusal": "engine.response and engine.field are refused by name on these jobs",
        "two_electron_picture_change": false,
        "exports": false,
        "stability_analysis": false,
        "additional_scf_solves": 0,
        "accuracy_certified": false
    })
}

/// The one higher rank a job may ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rank {
    /// `task.prop = "octupole"`.
    Octupole,
    /// `task.prop = "hexadecapole"`.
    Hexadecapole,
}

impl Rank {
    /// The rank a job asks for, in any letter case; `None` for every other task.
    pub(super) fn of(spec: &JobSpec) -> Option<Self> {
        if spec.task.prop.eq_ignore_ascii_case("octupole") {
            Some(Self::Octupole)
        } else if spec.task.prop.eq_ignore_ascii_case("hexadecapole") {
            Some(Self::Hexadecapole)
        } else {
            None
        }
    }

    /// What the plan says about the requested rank.
    pub(super) fn rationale(self) -> &'static str {
        match self {
            Self::Octupole => OCTUPOLE_RATIONALE,
            Self::Hexadecapole => HEXADECAPOLE_RATIONALE,
        }
    }
}

/// Refuse the field-relaxed variant by its own name: what is published is an
/// expectation value with the decoupling of the field-free Hamiltonian. Both
/// controls that would ask for it are named, the response route and the
/// finite-field step.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if Rank::of(spec).is_none() {
        return Ok(());
    }
    for (field, set) in [
        ("x2c.engine.response", spec.engine.response.is_some()),
        ("x2c.engine.field", spec.engine.field.is_some()),
    ] {
        if set {
            return Err(QError::InvalidInput {
                field: field.into(),
                message: "X2C octupole and hexadecapole jobs publish fixed-decoupling expectation values; a field-relaxed moment, field-gradient response or derivative of field-dependent decoupling is not implemented".into(),
            });
        }
    }
    Ok(())
}

pub(super) fn record(
    ctx: &Ctx,
    input: &Input<'_>,
    h: &MolecularHamiltonian<'_>,
    alpha: &Matrix<f64>,
    beta: Option<&Matrix<f64>>,
    result: &mut CalcResult,
) -> Result<()> {
    let Some(rank) = input.higher_moment else {
        return Ok(());
    };
    let stage = ctx.stage(match rank {
        Rank::Octupole => "x2c_octupole",
        Rank::Hexadecapole => "x2c_hexadecapole",
    });
    stage.check_cancelled()?;
    // The <=32-AO spin sum is covered by the caller's live workflow reservation.
    let total = beta.map(|b| alpha.axpy(1., b)).transpose()?;
    let density = total.as_ref().unwrap_or(alpha);
    let output = result
        .x2c
        .as_mut()
        .expect("X2C solver recorded its Hamiltonian");
    if rank == Rank::Octupole {
        let got = qemicore_props::x2c::octupole(&stage, &input.mol, h, density)?;
        let moment = got.octupole;
        output.octupole = Some(X2cOctupole {
            convention: HIGHER_MOMENT_CONVENTION.into(),
            interpretation: INTERPRETATION.into(),
            electron_count: got.electron_count,
            moment: OctupoleBlock {
                au: moment.traceless_au,
                debye_angstrom_squared: moment.debye_angstrom_squared(),
                origin_bohr: moment.origin,
            },
        });
    } else {
        let got = qemicore_props::x2c::hexadecapole(&stage, &input.mol, h, density)?;
        let moment = got.hexadecapole;
        output.hexadecapole = Some(X2cHexadecapole {
            convention: HIGHER_MOMENT_CONVENTION.into(),
            interpretation: INTERPRETATION.into(),
            electron_count: got.electron_count,
            moment: HexadecapoleBlock {
                au: moment.traceless_au,
                debye_angstrom_cubed: moment.debye_angstrom_cubed(),
                origin_bohr: moment.origin,
            },
        });
    }
    Ok(())
}

pub(super) struct Expected {
    rank: Rank,
    origin: [f64; 3],
    electrons: f64,
}

pub(super) fn expected(rank: Rank, mol: &Molecule) -> Result<Expected> {
    Ok(Expected {
        rank,
        origin: qemicore_props::x2c::charge_centre(mol)?,
        electrons: f64::from(mol.n_electrons()?),
    })
}

/// Structural freshness of a cached result: exactly the requested rank is
/// present and well formed, and no other.
pub(super) fn valid_result(result: &CalcResult, expected: Option<&Expected>) -> bool {
    let wanted = |rank| expected.filter(|e| e.rank == rank);
    valid_octupole(result, wanted(Rank::Octupole))
        && valid_hexadecapole(result, wanted(Rank::Hexadecapole))
}

fn common(convention: &str, interpretation: &str, electrons: f64, expected: &Expected) -> bool {
    convention == HIGHER_MOMENT_CONVENTION
        && interpretation == INTERPRETATION
        && electrons.is_finite()
        && (electrons - expected.electrons).abs() <= 1e-7 * expected.electrons.max(1.)
}

/// Structural freshness of a cached octupole: its labels, electron number,
/// origin, full permutation symmetry, vanishing pair traces and unit copy.
fn valid_octupole(result: &CalcResult, expected: Option<&Expected>) -> bool {
    let got = result.x2c.as_ref().and_then(|x| x.octupole.as_ref());
    let Some(expected) = expected else {
        return got.is_none();
    };
    let Some(got) = got else {
        return false;
    };
    let moment = qemicore_props::Octupole {
        traceless_au: got.moment.au,
        origin: got.moment.origin_bohr,
    };
    let t = moment.traceless_au;
    let scale = t
        .iter()
        .flatten()
        .flatten()
        .fold(1_f64, |scale, x| scale.max(x.abs()));
    common(
        &got.convention,
        &got.interpretation,
        got.electron_count,
        expected,
    ) && t.iter().flatten().flatten().all(|x| x.is_finite())
        && (0..3).all(|i| {
            (0..3).all(|j| {
                (0..3).all(|k| {
                    let mut s = [i, j, k];
                    s.sort_unstable();
                    t[i][j][k].to_bits() == t[s[0]][s[1]][s[2]].to_bits()
                })
            })
        })
        && (0..3).all(|m| (t[0][0][m] + t[1][1][m] + t[2][2][m]).abs() <= TRACE * scale)
        && moment.origin.map(f64::to_bits) == expected.origin.map(f64::to_bits)
        && got
            .moment
            .debye_angstrom_squared
            .iter()
            .flatten()
            .flatten()
            .map(|x| x.to_bits())
            .eq(moment
                .debye_angstrom_squared()
                .iter()
                .flatten()
                .flatten()
                .map(|x| x.to_bits()))
        && got
            .moment
            .debye_angstrom_squared
            .iter()
            .flatten()
            .flatten()
            .all(|x| x.is_finite())
}

/// Structural freshness of a cached hexadecapole, as for the octupole.
fn valid_hexadecapole(result: &CalcResult, expected: Option<&Expected>) -> bool {
    let got = result.x2c.as_ref().and_then(|x| x.hexadecapole.as_ref());
    let Some(expected) = expected else {
        return got.is_none();
    };
    let Some(got) = got else {
        return false;
    };
    let moment = qemicore_props::Hexadecapole {
        traceless_au: got.moment.au,
        origin: got.moment.origin_bohr,
    };
    let t = moment.traceless_au;
    let scale = t
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .fold(1_f64, |scale, x| scale.max(x.abs()));
    common(
        &got.convention,
        &got.interpretation,
        got.electron_count,
        expected,
    ) && t
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .all(|x| x.is_finite())
        && (0..3).all(|i| {
            (0..3).all(|j| {
                (0..3).all(|k| {
                    (0..3).all(|l| {
                        let mut s = [i, j, k, l];
                        s.sort_unstable();
                        t[i][j][k][l].to_bits() == t[s[0]][s[1]][s[2]][s[3]].to_bits()
                    })
                })
            })
        })
        && (0..3).all(|k| {
            (0..3).all(|l| (t[0][0][k][l] + t[1][1][k][l] + t[2][2][k][l]).abs() <= TRACE * scale)
        })
        && moment.origin.map(f64::to_bits) == expected.origin.map(f64::to_bits)
        && got
            .moment
            .debye_angstrom_cubed
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .map(|x| x.to_bits())
            .eq(moment
                .debye_angstrom_cubed()
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .map(|x| x.to_bits()))
        && got
            .moment
            .debye_angstrom_cubed
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .all(|x| x.is_finite())
}
