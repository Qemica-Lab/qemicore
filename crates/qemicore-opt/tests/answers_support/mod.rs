//! Shared fixtures for the `answers_*` integration tests: SI constants typed
//! here, independently of `qemicore_common::units`, and hand-built records.
#![allow(dead_code)]

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_mol::symmetry::MolecularGroup;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::answers::{StandardState, State};
use qemicore_opt::thermo::{self, Conditions};
use qemicore_uq::propagate::Source;

/// Boltzmann constant, J/K. Exact in the 2019 SI.
pub(crate) const KB: f64 = 1.380_649e-23;
/// Planck constant, J·s. Exact.
pub(crate) const PLANCK: f64 = 6.626_070_15e-34;
/// Avogadro constant, per mole. Exact.
pub(crate) const NA: f64 = 6.022_140_76e23;
/// Speed of light, m/s. Exact.
pub(crate) const LIGHT: f64 = 299_792_458.0;
/// Elementary charge, C. Exact.
pub(crate) const CHARGE: f64 = 1.602_176_634e-19;
/// Atomic mass constant, kg (CODATA 2018).
pub(crate) const AMU: f64 = 1.660_539_066_60e-27;
/// Hartree, J (CODATA 2018).
pub(crate) const HARTREE_J: f64 = 4.359_744_722_207_1e-18;
/// Bohr radius, m (CODATA 2018).
pub(crate) const BOHR_M: f64 = 5.291_772_109_03e-11;
/// Thermochemical calorie, J. Exact by definition.
pub(crate) const CAL: f64 = 4.184;
/// Molar gas constant, J/(mol·K).
pub(crate) const R: f64 = KB * NA;
/// One standard atmosphere, Pa. Exact by definition.
pub(crate) const ATM: f64 = 101_325.0;
/// One bar, Pa.
pub(crate) const BAR: f64 = 100_000.0;

/// Hartree per kcal/mol, from the SI constants above.
pub(crate) fn kcal() -> f64 {
    1000.0 * CAL / (HARTREE_J * NA)
}

/// `RT` in kcal/mol.
pub(crate) fn rt_kcal(temperature: f64) -> f64 {
    R * temperature / (1000.0 * CAL)
}

/// A record whose free energy is `gibbs_kcal` and whose enthalpy is
/// `enthalpy_kcal` (kcal/mol, relative to zero electronic energy), with the
/// entropy those imply — consistent by construction.
pub(crate) fn record(
    label: &str,
    temperature: f64,
    standard_state: StandardState,
    enthalpy_kcal: f64,
    gibbs_kcal: f64,
) -> State {
    let (enthalpy, gibbs) = (enthalpy_kcal * kcal(), gibbs_kcal * kcal());
    State {
        label: label.to_owned(),
        temperature,
        standard_state,
        electronic_energy: 0.0,
        zero_point_energy: 0.0,
        enthalpy_correction: enthalpy,
        gibbs_correction: gibbs,
        entropy: (enthalpy - gibbs) / temperature,
        rotational_symmetry_number: 1,
        sources: Vec::new(),
        omitted: Vec::new(),
    }
}

/// A symmetric error source of `kcal_per_mol` under `id`.
pub(crate) fn source(
    id: &str,
    kind: TermKind,
    kcal_per_mol: f64,
    basis: ConfidenceBasis,
) -> Source {
    Source::from_term(
        id,
        &ErrorTerm::symmetric(kind, kcal_per_mol * kcal(), basis),
    )
}

/// `state` with one more error source on its free energy.
pub(crate) fn with_source(mut state: State, source: Source) -> State {
    state.sources.push(source);
    state
}

/// H–H distance of the model H₂, Bohr.
pub(crate) const R_H2: f64 = 1.401;
/// Each H–H distance of the model collinear H₃ saddle, Bohr.
pub(crate) const R_H3: f64 = 1.757;
/// Model harmonic wavenumber of H₂, cm⁻¹.
pub(crate) const NU_H2: f64 = 4401.2;
/// Model wavenumbers of the H₃ saddle, cm⁻¹: the reaction coordinate
/// (imaginary, so negative), the degenerate bend, the symmetric stretch.
pub(crate) const NU_H3: [f64; 4] = [-1506.0, 909.0, 909.0, 2058.0];
/// Model electronic energies, Hartree: a 9.7 kcal/mol classical barrier.
pub(crate) const E_H: f64 = -0.5;
pub(crate) const E_H2: f64 = -1.1745;
pub(crate) const E_H3: f64 = -1.6591;

/// The three species of a **synthetic** H + H₂ → H₃‡ model, with
/// thermochemistry from the crate's own `thermo::run` at `temperature` and
/// `pressure`. The geometries, frequencies and energies above are typed in,
/// of the right size for this reaction, and are not a computed surface.
pub(crate) fn hydrogen_exchange(
    ctx: &Ctx,
    temperature: f64,
    pressure: f64,
) -> (State, State, State) {
    let atom = |z: f64| Atom::new("H", Point::bohr(0.0, 0.0, z)).unwrap();
    let conditions = Conditions {
        temperature,
        pressure,
        ..Conditions::default()
    };
    let build = |label: &str,
                 atoms: Vec<Atom>,
                 multiplicity: u32,
                 group: MolecularGroup,
                 wavenumbers: &[f64],
                 energy: f64| {
        let molecule = Molecule::new(atoms, 0, multiplicity).unwrap();
        let record =
            thermo::run(ctx, &molecule, group, wavenumbers, multiplicity, conditions).unwrap();
        State::from_thermochemistry(label, energy, &record, Vec::new())
    };
    (
        build("H", vec![atom(0.0)], 2, MolecularGroup::Kh, &[], E_H),
        build(
            "H2",
            vec![atom(0.0), atom(R_H2)],
            1,
            MolecularGroup::DInfH,
            &[NU_H2],
            E_H2,
        ),
        build(
            "H3",
            vec![atom(-R_H3), atom(0.0), atom(R_H3)],
            2,
            MolecularGroup::DInfH,
            &NU_H3,
            E_H3,
        ),
    )
}
