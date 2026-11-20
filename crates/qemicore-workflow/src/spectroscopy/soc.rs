//! `task.prop = "soc"`: the spin-free states and the operator handed to
//! [`qemicore_props::soc::run`], and its result copied into the schema.
//!
//! The glue is the library's own validation test's (`soc_states.rs`): TDA
//! (CIS on Hartree–Fock) singlets and triplets of the closed-shell
//! reference, with the operator in the reference's orbitals; or the lowest
//! CASCI roots of the `M_S = 0` sector in the canonical window, with the
//! operator in the active orbitals and the frozen core contributing nothing
//! to a one-electron spin–orbit element.
//!
//! On a spin-free X2C reference (`method.method = "X2C-RHF"`) the same
//! states are built over the X2C core: TDA through
//! [`tddft::Molecular::x2c`] and the X2C determinant, CASCI with the X2C
//! core Hamiltonian handed to the active-space builder — the chain
//! `qemicore-props/tests/soc_x2c_states.rs` holds to PySCF.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::schema::spectroscopy::{
    PhosphorescenceInfo, PropertyBudgetInfo, SocElementInfo, SocLevelInfo, SocMixedInfo,
    SocPairInfo, SocResult, SocSublevelInfo,
};
use qemicore_common::units::HARTREE_PER_EV;
use qemicore_common::{QError, Result};
use qemicore_corr::active;
use qemicore_corr::casci::{self, Sector};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::tddft::{self, Determinant, tda};
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_props::soc::ao_operator;
use qemicore_props::soc::{
    self as interaction, Configuration, Coupling, Excitation, Input, Settings, States as Spinfree,
    Tda,
};
use qemicore_scf::ScfSettings;
use qemicore_scf::rhf::RhfResult;
use qemicore_scf::x2c;
use qemicore_tensor::dense::Matrix;

use super::{Operator, SocControls, States};

/// Residual norm, in Hartree, to which the TDA states are converged: the
/// library's validation runs at this tolerance, and the state interaction
/// requires orthonormal amplitudes.
pub(crate) const TDA_TOLERANCE: f64 = 1e-9;

/// The closed-shell reference the states are built on.
#[derive(Clone, Copy)]
#[allow(
    clippy::large_enum_variant,
    reason = "a short-lived Copy borrow of the reference; boxing would cost the Copy"
)]
pub(crate) enum Scf<'a> {
    /// A nonrelativistic RHF or RKS reference, with the SCF settings and the
    /// exchange-correlation term it converged with.
    Plain {
        settings: ScfSettings,
        scf: &'a RhfResult,
        xc: Option<&'a XcContribution>,
    },
    /// The spin-free X2C-1e RHF: the states are built over its X2C core.
    X2c(&'a x2c::Rhf<'a>),
}

impl Scf<'_> {
    fn density(&self) -> &Matrix<f64> {
        match self {
            Self::Plain { scf, .. } => &scf.density,
            Self::X2c(rhf) => rhf.density(),
        }
    }

    fn coefficients(&self) -> &Matrix<f64> {
        match self {
            Self::Plain { scf, .. } => &scf.coefficients,
            Self::X2c(rhf) => rhf.coefficients(),
        }
    }

    fn n_occupied(&self) -> usize {
        match self {
            Self::Plain { scf, .. } => scf.n_occupied,
            Self::X2c(rhf) => rhf.n_occupied(),
        }
    }
}

/// What the spin-free X2C states leave untransformed.
const X2C_STATES_OMISSION: &str = "spin-free X2C states: the one-electron core is X2C-1e \
    decoupled, but the two-electron interaction that builds the states and the position \
    operator of the oscillator strengths stay untransformed (no two-electron or dipole picture \
    change)";

/// A Breit-Pauli operator between spin-free X2C states.
const MIXED_PICTURE_OMISSION: &str = "picture consistency: a Breit-Pauli (untransformed) \
    spin-orbit operator between spin-free X2C states; task.soc.operator = \"x2c_somf\", \
    \"x2c_amfi\" or \"x2c_one_electron\" is the picture-changed partner";

/// What the state interaction leaves out, by operator: the states', then
/// the operator's own ([`Operator::approximations`]).
fn omitted(operator: Operator, x2c_states: bool) -> Vec<String> {
    let mut out = vec![
        "states outside the spin-free state space: the coupling is quasi-degenerate perturbation \
         theory over the states asked for"
            .to_owned(),
        "the error of the spin-free states themselves (TDA or CASCI)".to_owned(),
    ];
    if x2c_states {
        out.push(X2C_STATES_OMISSION.to_owned());
        if !operator.is_x2c() {
            out.push(MIXED_PICTURE_OMISSION.to_owned());
        }
    } else if operator.is_x2c() {
        out.push(
            "spin-free X2C states: the X2C operator is evaluated between the nonrelativistic \
             states (an operator comparison at fixed states)"
                .to_owned(),
        );
    }
    out.extend(operator.approximations().into_iter().map(str::to_owned));
    out
}

fn columns(m: &Matrix<f64>, which: &[usize]) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), which.len());
    for (t, &s) in which.iter().enumerate() {
        for r in 0..m.rows() {
            out.set(r, t, m.get(r, s));
        }
    }
    out
}

fn excitations(set: &tddft::Excitations) -> Vec<Excitation<'_>> {
    set.states
        .iter()
        .map(|s| Excitation {
            energy: s.energy,
            amplitudes: &s.x,
        })
        .collect()
}

/// Couple the states the controls name.
///
/// # Errors
/// Every error of the states' solvers, of the operator's integrals and of
/// the state interaction; cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "the reference and the request; one arm per kind of state"
)]
pub(crate) fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    scf: Scf<'_>,
    controls: &SocControls,
) -> Result<SocResult> {
    let built = ao_operator::build(ctx, mol, basis, scf.density(), controls.operator)?;
    let z = built.spatial;
    let positions = crate::excitations::position_integrals(ctx, engine, mol, basis)?;
    let settings_soc = Settings {
        temperature: controls.temperature,
    };
    let (coupling, active_space) = match controls.states {
        States::Tda { singlets, triplets } => {
            let molecular = match scf {
                Scf::Plain { settings, scf, xc } => {
                    tddft::Molecular::new(ctx, mol, basis, engine, settings, scf, xc)?
                }
                Scf::X2c(rhf) => tddft::Molecular::x2c(ctx, mol, basis, engine, rhf)?,
            };
            let linear = molecular.interaction(ctx)?;
            let reference = match scf {
                Scf::Plain { scf, .. } => molecular.reference(ctx, scf, &linear)?,
                Scf::X2c(rhf) => molecular.reference_for(ctx, Determinant::from(rhf), &linear)?,
            };
            let solve = |spin, roots: u32| -> Result<Option<tddft::Excitations>> {
                if roots == 0 {
                    return Ok(None);
                }
                let request = tddft::Settings {
                    roots: roots as usize,
                    spin,
                    tolerance: TDA_TOLERANCE,
                    ..tddft::Settings::default()
                };
                if reference.is_hartree_fock() {
                    tda::cis(ctx, &reference, request).map(Some)
                } else {
                    tda::run(ctx, &reference, request).map(Some)
                }
            };
            let singlet = solve(tddft::Spin::Singlet, singlets)?;
            let triplet = solve(tddft::Spin::Triplet, triplets)?;
            let orbitals = reference.coefficients();
            let zm = interaction::to_orbitals(ctx, &z, orbitals)?;
            let rm = interaction::to_orbitals(ctx, &positions, orbitals)?;
            let coupling = interaction::run(
                ctx,
                &Input {
                    operator: interaction::Operator {
                        spatial: [&zm[0], &zm[1], &zm[2]],
                        position: [&rm[0], &rm[1], &rm[2]],
                    },
                    states: Spinfree::Tda(Tda {
                        occupied: reference.occupied(),
                        virtuals: reference.virtuals(),
                        singlets: singlet.as_ref().map(excitations).unwrap_or_default(),
                        triplets: triplet.as_ref().map(excitations).unwrap_or_default(),
                    }),
                },
                settings_soc,
            )?;
            (coupling, None)
        }
        States::Casci {
            roots,
            electrons,
            orbitals,
        } => {
            let one = |op| engine.one_electron(ctx, mol, basis, op, Derivative::Value);
            let nonrelativistic;
            let core = match scf {
                Scf::Plain { .. } => {
                    nonrelativistic = one(OneElectronOperator::Kinetic)?
                        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction)?)?;
                    &nonrelativistic
                }
                Scf::X2c(rhf) => &rhf.hamiltonian.hcore,
            };
            let eri = engine.eri_dense(ctx, basis, Screening::default(), Derivative::Value)?;
            let coefficients = scf.coefficients();
            let space = active::window(
                scf.n_occupied(),
                coefficients.cols(),
                electrons as usize,
                orbitals as usize,
            )?;
            let (h, _) = active::hamiltonian_symmetric(ctx, core, &eri, coefficients, &space)?;
            let half = electrons as usize / 2;
            let states = casci::roots(
                ctx,
                &h,
                Sector {
                    alpha: half,
                    beta: half,
                },
                roots as usize,
            )?;
            let active_orbitals = columns(coefficients, &space.active);
            let za = interaction::to_orbitals(ctx, &z, &active_orbitals)?;
            let ra = interaction::to_orbitals(ctx, &positions, &active_orbitals)?;
            let coupling = interaction::run(
                ctx,
                &Input {
                    operator: interaction::Operator {
                        spatial: [&za[0], &za[1], &za[2]],
                        position: [&ra[0], &ra[1], &ra[2]],
                    },
                    states: Spinfree::Determinants {
                        orbitals: space.active.len(),
                        states: states
                            .iter()
                            .map(|r| Configuration {
                                energy: r.energy,
                                determinants: &r.determinants,
                                coefficients: &r.coefficients,
                            })
                            .collect(),
                    },
                },
                settings_soc,
            )?;
            (coupling, Some([electrons, orbitals]))
        }
    };
    block(&coupling, controls, active_space, built.picture_change)
}

/// The schema's copy of a coupling.
fn block(
    coupling: &Coupling,
    controls: &SocControls,
    active_space: Option<[u32; 2]>,
    picture_change: Option<f64>,
) -> Result<SocResult> {
    let label = |level: usize| -> Result<String> {
        coupling
            .levels
            .get(level)
            .map(|l| l.label.clone())
            .ok_or_else(|| QError::Internal {
                location: "spectroscopy::soc".into(),
                message: format!("level {level} is not among the coupled states"),
            })
    };
    let mut pairs = Vec::with_capacity(coupling.pairs.len());
    for pair in &coupling.pairs {
        pairs.push(SocPairInfo {
            bra: label(pair.bra)?,
            ket: label(pair.ket)?,
            root_sum_square_cm: pair.root_sum_square,
            wigner_eckart_residual_cm: pair.wigner_eckart_residual,
            elements: pair
                .elements
                .iter()
                .map(|e| SocElementInfo {
                    bra_twice_m: e.bra_twice_m,
                    ket_twice_m: e.ket_twice_m,
                    re_cm: e.value.re,
                    im_cm: e.value.im,
                })
                .collect(),
        });
    }
    let mut mixed = Vec::with_capacity(coupling.mixed.len());
    for state in &coupling.mixed {
        mixed.push(SocMixedInfo {
            energy_hartree: state.energy,
            dominant: label(state.dominant)?,
            weights: state.weights.clone(),
            oscillator_strength: state.oscillator_strength,
            emission_rate_per_s: state.emission_rate,
        });
    }
    let phosphorescence = match &coupling.phosphorescence {
        None => None,
        Some(p) => Some(PhosphorescenceInfo {
            triplet: label(p.triplet)?,
            sublevels: p
                .sublevels
                .iter()
                .map(|s| SocSublevelInfo {
                    mixed: s.mixed,
                    weight: s.weight,
                    splitting_cm: s.splitting,
                    rate_per_s: s.rate,
                })
                .collect(),
            temperature_k: p.temperature,
            thermal_rate_per_s: p.thermal_rate,
            radiative_lifetime_s: p
                .radiative_lifetime
                .is_finite()
                .then_some(p.radiative_lifetime),
        }),
    };
    let mut budget = Budget::new();
    budget.omitted = omitted(controls.operator, controls.x2c);
    Ok(SocResult {
        states: match controls.states {
            States::Tda { .. } => "tda",
            States::Casci { .. } => "casci",
        }
        .into(),
        operator: controls.operator.name().into(),
        picture_change,
        active_space,
        convention: coupling.convention.into(),
        levels: coupling
            .levels
            .iter()
            .map(|l| SocLevelInfo {
                label: l.label.clone(),
                multiplicity: l.multiplicity,
                energy_hartree: l.energy,
                energy_ev: l.energy / HARTREE_PER_EV,
            })
            .collect(),
        pairs,
        mixed,
        phosphorescence,
        hermiticity_error: coupling.hermiticity_error,
        errors: PropertyBudgetInfo {
            unit: "cm^-1".into(),
            budget,
        },
    })
}
