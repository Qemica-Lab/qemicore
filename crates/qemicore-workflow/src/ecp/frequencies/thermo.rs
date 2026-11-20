//! The ECP routes' opt-in RRHO thermochemistry on their own valence modes
//! (the LANL2DZ pairs' analytic and the def2 pairs' differenced Hessians).
//!
//! Everything numerical is shared: the request rule, the condition resolver,
//! the kernel, the published block and the refusal of a mode that is not
//! strictly positive are [`crate::x2c::frequencies::thermo`], which is itself
//! the ordinary route's thermochemistry and not a copy of it. This module adds
//! what is specific to a paired model:
//!
//! * the masses are the physical atomic masses of the frequency plan, never the
//!   effective ion charges: the most-abundant-isotope table of
//!   [`qemicore_mol::element::mass`], which reaches radon and so covers iron
//!   and every def2 ECP centre, unless `engine.thermo.masses_u` supplies them;
//! * the electronic term is the spin multiplicity of the valence reference
//!   alone, which for a transition-metal centre with low-lying states is the
//!   dominant error of the entropy and is stated as an omission, not hidden.

use crate::x2c::frequencies::thermo::{self as shared, Route};
use qemicore_common::{
    Result,
    ctx::Ctx,
    error::Warning,
    schema::{
        job::{JobSpec, ThermoSpec},
        x2c::frequency::{Thermochemistry, ThermochemistryPlan},
    },
};
use qemicore_mol::Molecule;

pub(crate) const ROUTE: Route = Route {
    name: "ecp",
    method: "native-paired-ecp-rrho-thermochemistry/1",
    warning: "ECP_THERMO_ACCURACY_UNCALIBRATED",
    refused: "ECP_THERMO_REFUSED",
    omission: OMISSION,
};
pub(crate) const OMISSION: &str = "ECP thermochemistry is the ordinary rigid-rotor/harmonic-oscillator ideal-gas correction evaluated on this frozen-core valence model's own harmonic wavenumbers, input geometry and physical atomic masses, never effective ion charges. The electronic partition function is the valence reference's spin multiplicity alone: no low-lying or spin-orbit-split electronic level, which a transition-metal centre usually has, and no nuclear-spin statistics enter. Anharmonicity, hindered rotors and conformers are absent, and no frequency scale is chosen or calibrated here. A nonstationary geometry is warned separately and is not a thermodynamic state. Every uncertified error of the ECP frequencies carries through; the energy budget does not bound these corrections and no physical thermochemical accuracy is claimed.";
pub(in crate::ecp) const RATIONALE: &str = "; opt-in ordinary rigid-rotor/harmonic-oscillator thermochemistry on the valence model's own harmonic modes and physical masses, electronic term from the reference multiplicity only, refused when a vibrational wavenumber is not strictly positive; no anharmonic, hindered-rotor or physical thermochemical accuracy claim";

/// A paired frequency job that named a thermochemical condition.
pub(in crate::ecp) fn requested(spec: &JobSpec) -> bool {
    shared::requested(spec)
}

pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    shared::validate(&ROUTE, spec)
}

/// The canonical `engine.thermo` of a paired harmonic job: materialized
/// conditions when thermochemistry was asked for, otherwise the block only if
/// it carries explicit masses, exactly as before this option existed.
pub(super) fn controls(spec: &JobSpec) -> Result<Option<ThermoSpec>> {
    Ok(match shared::canonical(spec)? {
        Some(conditions) => Some(conditions),
        None => spec
            .engine
            .thermo
            .clone()
            .filter(|thermo| thermo.masses_u.is_some()),
    })
}

pub(super) fn plan(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    masses_u: &[f64],
) -> Result<Option<ThermochemistryPlan>> {
    shared::plan(&ROUTE, ctx, spec, mol, masses_u)
}

pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    masses_u: &[f64],
    plan: &ThermochemistryPlan,
    wavenumbers: &[f64],
    warnings: &mut Vec<Warning>,
) -> Result<Option<Thermochemistry>> {
    shared::run(
        &ROUTE,
        ctx,
        spec,
        mol,
        masses_u,
        plan,
        wavenumbers,
        warnings,
    )
}
