//! The `gaussian_bloch` block and the budget of a Gaussian periodic result,
//! from what the engine returned and nothing else.

use qemicore_common::Result;
use qemicore_common::schema::{
    cell::{
        GaussianBlochChannel, GaussianBlochEnergies, GaussianBlochFigure, GaussianBlochFiniteSize,
        GaussianBlochFit, GaussianBlochForces, GaussianBlochKPoint, GaussianBlochMeshEnergy,
        GaussianBlochMp2, GaussianBlochPairStorage, GaussianBlochQuadrature,
        GaussianBlochReferenceGrid, GaussianBlochResult, GaussianBlochSmearing, GaussianBlochSpin,
    },
    error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind},
    result::{Mp2VariantInfo, SpinComponentsInfo},
};
use qemicore_corr::mp2::Mp2Variant;
use qemicore_gbloch::{
    KPoints, Occupations,
    finite_size::{self as mesh_law, MeshEnergy},
    occupations::Smeared,
    rhf::RhfResult,
    rks::{Quadrature, RksResult},
    uhf::{Channel, UhfResult},
    uks::UksResult,
};

use super::{Correlation, Level, Resolved};

/// What `energy.total` of a Gaussian periodic result is.
pub(crate) const REPORTED: &str = "energy.total is the energy per unit cell of the crystal: the self-consistent energy, plus the MP2 correlation energy per cell for GTO-MP2; with smeared occupations it is the free energy F = E - sigma S the cycle minimises (gaussian_bloch.smearing), and gaussian_bloch.energies.total is the internal energy E. The nuclear energy is the Ewald energy of the nuclei in a uniform background, whose zero-wavevector term cancels against the electronic ones for the neutral cell.";

/// Why a smeared result reports the free energy.
pub(crate) const FREE_ENERGY_BECAUSE: &str = "with smearing the cycle minimises the free energy F = E - sigma S, which is stationary in the occupations and whose derivative with respect to the width is -S; the internal energy and the sigma -> 0 estimate are beside it, as on the plane-wave route";

/// What the rigorous figure covers.
pub(crate) const BOUND_STATEMENT: &str = "Bounds the real- and reciprocal-space truncation of the Ewald sum of the nuclei, in exact arithmetic. It says nothing of the electronic lattice sums, the fit or floating-point error.";

/// What the estimated figure covers.
pub(crate) const ESTIMATE_STATEMENT: &str = "Estimates the effect of the lattice-sum truncations on the energy per cell: the orbital pairs, the short-range and reciprocal sums of the fit and the measured asymmetry of its metric, and for Kohn-Sham the basis values on the grid. An estimate, not a bound; it excludes the auxiliary-basis error, which no fit can state.";

/// How the MP2 correlation integrals were fitted, as every MP2 block says.
pub(crate) const MP2_FITTING: &str = "The correlation integrals are fitted over the cell's own auxiliary set, the JK set that fits the mean field: the energy is the density-fitted MP2 energy for that set. A set fitted for Coulomb and exchange is not fitted for these integrals, and the fitting error of the correlation energy is not estimated.";

/// How the correlation integrals of a job with a second fit were fitted.
pub(crate) fn correlation_fitting(set: &str) -> String {
    format!(
        "The correlation integrals are fitted over {set}, a correlation-fitting set, in a second fit of the same cell and mesh; the mean field keeps its own fit. The fitting error of the correlation energy is not estimated."
    )
}

/// What a two-mesh extrapolation assumes, as every such result says.
pub(crate) const FINITE_SIZE_NOTE: &str = "Linear in 1/N_k through two meshes that fold to supercells of one shape: the leading finite-size term of exact exchange after the Madelung correction and of the second-order energy. Two points fix the two unknowns of that law and leave nothing to test it with, so the uncertainty is the size of the step taken beyond the finer mesh, the self-consistent and the correlation steps added in magnitude: a heuristic, not a bound. Terms beyond the leading one are not removed. A coarse mesh too small for the law — the zone centre alone in a small cell — gives a large step, and the extrapolated energy can then lie further from the limit than the finer mesh's own; the step says so (measured: H2 in a 6 Bohr cube, Hartree-Fock, from 1x1x1 and 2x2x2 the step is 1.7e-2 Hartree and the result 1.2e-2 from the limit, where from 2x2x2 and 3x3x3 they are 1.1e-3 and 6.5e-4).";

/// What the variant block of a periodic result says of the method error.
pub(crate) const VARIANT_METHOD_ERROR: &str = "not estimated for a periodic cell; the coefficients and strengths of the named variants were fitted for molecules, and no periodic calibration exists in this build";

/// What a budget of every Gaussian periodic result omits.
pub(crate) const AUXILIARY_OMISSION: &str =
    "auxiliary-basis error of the density fit: no fit can state it";
/// What a budget omits about the mesh.
pub(crate) const MESH_OMISSION: &str = "finite k-mesh: not estimated by a single run";
/// What a budget omits about the orbital basis.
pub(crate) const BASIS_OMISSION: &str =
    "orbital basis-set incompleteness: not estimated for a crystal";
/// What a budget omits about the method.
pub(crate) const METHOD_OMISSION: &str = "the method's own error (Hartree-Fock's missing correlation, the functional's error, MP2's truncation at second order): not estimated for a periodic cell";

/// A self-consistent state of either kind, as the report reads it.
#[derive(Clone, Copy)]
pub(crate) enum State<'a> {
    /// One set of doubly occupied bands.
    Restricted(&'a RhfResult),
    /// One set of bands per spin channel.
    Unrestricted(&'a UhfResult),
}

/// Reads a member both state types carry under one name.
macro_rules! member {
    ($self:ident . $field:ident) => {
        match $self {
            State::Restricted(s) => &s.$field,
            State::Unrestricted(s) => &s.$field,
        }
    };
}

impl<'a> State<'a> {
    pub(crate) fn converged(self) -> bool {
        *member!(self.converged)
    }
    pub(crate) fn iterations(self) -> usize {
        member!(self.history).len()
    }
    pub(crate) fn residual(self) -> f64 {
        *member!(self.residual)
    }
    /// The internal energy per cell.
    pub(crate) fn energy_total(self) -> f64 {
        *member!(self.energy_total)
    }
    pub(crate) fn nuclear_repulsion(self) -> f64 {
        *member!(self.energy_nuclear_repulsion)
    }
    pub(crate) fn nuclear_repulsion_bound(self) -> Option<f64> {
        *member!(self.nuclear_repulsion_bound)
    }
    pub(crate) fn energy_estimate(self) -> f64 {
        *member!(self.energy_estimate)
    }
    pub(crate) fn electrons(self) -> f64 {
        *member!(self.electrons)
    }
    pub(crate) fn overlap_dropped(self) -> &'a [usize] {
        match self {
            State::Restricted(s) => &s.overlap_dropped,
            State::Unrestricted(s) => &s.overlap_dropped,
        }
    }
    pub(crate) fn auxiliary_retained(self) -> &'a [usize] {
        match self {
            State::Restricted(s) => &s.auxiliary_retained,
            State::Unrestricted(s) => &s.auxiliary_retained,
        }
    }
    pub(crate) fn auxiliary_functions(self) -> usize {
        *member!(self.auxiliary_functions)
    }
    pub(crate) fn smearing(self) -> Option<&'a Smeared> {
        match self {
            State::Restricted(s) => s.smearing.as_ref(),
            State::Unrestricted(s) => s.smearing.as_ref(),
        }
    }
    /// `energy.total` of the result before any correlation: the free energy
    /// under smearing, the internal energy otherwise.
    pub(crate) fn reported(self) -> f64 {
        self.smearing()
            .map_or_else(|| self.energy_total(), |smeared| smeared.energy_free)
    }
    fn basis_functions(self) -> usize {
        let coefficients = match self {
            State::Restricted(s) => s.coefficients.first(),
            State::Unrestricted(s) => s.alpha.coefficients.first(),
        };
        coefficients.map_or(0, qemicore_gbloch::CMatrix::rows)
    }
    fn energies(self, xc: Option<f64>) -> GaussianBlochEnergies {
        GaussianBlochEnergies {
            kinetic: *member!(self.energy_kinetic),
            nuclear_attraction: *member!(self.energy_nuclear_attraction),
            coulomb: *member!(self.energy_coulomb),
            exchange: *member!(self.energy_exchange),
            xc,
            nuclear_repulsion: self.nuclear_repulsion(),
            total: self.energy_total(),
        }
    }
}

/// A Kohn–Sham result of either kind.
#[derive(Clone, Copy)]
pub(crate) enum Ks<'a> {
    /// Restricted.
    Restricted(&'a RksResult),
    /// Unrestricted.
    Unrestricted(&'a UksResult),
}

/// Reads a member both Kohn–Sham result types carry under one name.
macro_rules! ks_member {
    ($self:ident . $field:ident) => {
        match $self {
            Ks::Restricted(s) => &s.$field,
            Ks::Unrestricted(s) => &s.$field,
        }
    };
}

impl<'a> Ks<'a> {
    fn functional(self) -> &'static str {
        ks_member!(self.functional)
    }
    fn exchange_fraction(self) -> f64 {
        *ks_member!(self.exchange_fraction)
    }
    fn energy_xc(self) -> f64 {
        *ks_member!(self.energy_xc)
    }
    fn value_tail(self) -> f64 {
        *ks_member!(self.value_tail)
    }
    fn quadrature(self) -> Option<Quadrature> {
        *ks_member!(self.quadrature)
    }
    fn budget(self) -> &'a Budget {
        match self {
            Ks::Restricted(k) => &k.budget,
            Ks::Unrestricted(k) => &k.budget,
        }
    }
}

/// The lattice-sum estimate of a state, as the engine composes it: for a
/// Kohn–Sham state with the tail of the basis values on the grid.
pub(crate) fn lattice_estimate(state: State<'_>, ks: Option<Ks<'_>>) -> f64 {
    match ks {
        Some(ks) => state.energy_estimate() + 2.0 * state.electrons() * ks.value_tail(),
        None => state.energy_estimate(),
    }
}

/// The highest band at or below and the lowest band above `level`.
fn edges_about(energies: &[Vec<f64>], level: f64) -> (f64, f64) {
    energies
        .iter()
        .flatten()
        .fold((f64::NEG_INFINITY, f64::INFINITY), |(below, above), &e| {
            if e <= level {
                (below.max(e), above)
            } else {
                (below, above.min(e))
            }
        })
}

/// The highest filled and the lowest empty band when `occupied` bands are
/// filled at every k-point.
fn edges_filled(energies: &[Vec<f64>], occupied: usize) -> (f64, f64) {
    let homo = energies
        .iter()
        .filter_map(|e| occupied.checked_sub(1).and_then(|i| e.get(i)))
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let lumo = energies
        .iter()
        .filter_map(|e| e.get(occupied))
        .fold(f64::INFINITY, |m, &v| m.min(v));
    (homo, lumo)
}

/// The band edges of a set of bands: about its Fermi level under smearing,
/// at the filled count otherwise.
fn edges(energies: &[Vec<f64>], occupied: Option<usize>, fermi: Option<f64>) -> (f64, f64) {
    match (fermi, occupied) {
        (Some(level), _) => edges_about(energies, level),
        (None, Some(occupied)) => edges_filled(energies, occupied),
        (None, None) => (f64::NEG_INFINITY, f64::INFINITY),
    }
}

fn channel(channel: &Channel, eigenvalues: bool) -> GaussianBlochChannel {
    GaussianBlochChannel {
        electrons: channel.electrons,
        occupied_bands: channel.occupied,
        gap_ha: channel.gap.is_finite().then_some(channel.gap),
        eigenvalues_ha: eigenvalues.then(|| channel.orbital_energies.clone()),
    }
}

fn smearing_block(smeared: &Smeared, internal: f64, eigenvalues: bool) -> GaussianBlochSmearing {
    GaussianBlochSmearing {
        kind: match smeared.scheme {
            Occupations::FermiDirac { .. } => "fermi_dirac",
            Occupations::Gaussian { .. } | Occupations::Fixed => "gaussian",
            Occupations::MethfesselPaxton { .. } => "methfessel_paxton",
            Occupations::Cold { .. } => "cold",
        }
        .into(),
        order: match smeared.scheme {
            Occupations::MethfesselPaxton { order, .. } => Some(order),
            _ => None,
        },
        width_ha: smeared.scheme.width().unwrap_or(0.0),
        fermi_levels_ha: smeared.fermi_levels.clone(),
        entropy: smeared.entropy,
        entropy_energy_ha: smeared.entropy_energy,
        energy_internal_ha: internal,
        energy_free_ha: smeared.energy_free,
        energy_zero_width_ha: smeared.energy_zero_width,
        reported: "free".into(),
        reported_because: FREE_ENERGY_BECAUSE.into(),
        occupations: eigenvalues.then(|| smeared.occupations.clone()),
    }
}

/// The block of a result.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)] // A k-point count far below 2^52; one line per member.
pub(crate) fn block(
    resolved: &Resolved,
    kpoints: &KPoints,
    state: State<'_>,
    ks: Option<Ks<'_>>,
    mp2: Option<&Correlation>,
) -> GaussianBlochResult {
    let smeared = state.smearing();
    let fermi = |channel: usize| smeared.and_then(|s| s.fermi_levels.get(channel).copied());
    let (occupied, (homo, lumo), restricted_bands, spin) = match state {
        State::Restricted(s) => (
            s.occupied,
            edges(&s.orbital_energies, Some(s.occupied), fermi(0)),
            Some(&s.orbital_energies),
            None,
        ),
        State::Unrestricted(s) => {
            // One level for both channels when the moment is free.
            let beta_level = fermi(1).or_else(|| fermi(0));
            let (a_homo, a_lumo) = edges(&s.alpha.orbital_energies, s.alpha.occupied, fermi(0));
            let (b_homo, b_lumo) = edges(&s.beta.orbital_energies, s.beta.occupied, beta_level);
            let spin = resolved.spin.map(|asked| GaussianBlochSpin {
                unpaired: asked.unpaired,
                fixed_moment: asked.fixed_moment,
                moment: s.moment,
                alpha: channel(&s.alpha, resolved.eigenvalues),
                beta: channel(&s.beta, resolved.eigenvalues),
                initial_moments: resolved.initial_moments.clone(),
                site_moments: s.site_moments.clone(),
                spin_contamination: s.spin_contamination,
                s_squared: s.s_squared,
            });
            (
                s.beta.occupied.unwrap_or(0),
                (a_homo.max(b_homo), a_lumo.min(b_lumo)),
                None,
                spin,
            )
        }
    };
    let gap = lumo - homo;
    let weight = 1.0 / kpoints.len() as f64;
    let overlap_dropped = state.overlap_dropped();
    GaussianBlochResult {
        method: resolved.level.label().to_owned(),
        functional: ks.map(|k| k.functional().to_owned()),
        exchange_fraction: ks.map(Ks::exchange_fraction),
        exchange_contraction: (resolved.settings.exchange_contraction
            == qemicore_gbloch::ExchangeContraction::Orbitals)
            .then(|| super::resolve::EXCHANGE_CONTRACTIONS[1].0.to_owned()),
        pair_storage: pair_storage(resolved, kpoints, state),
        // Filled by the caller, which holds the fit.
        fit: None,
        basis: resolved.basis.to_owned(),
        auxiliary: resolved.auxiliary.to_owned(),
        basis_functions: state.basis_functions(),
        auxiliary_functions: state.auxiliary_functions(),
        divisions: kpoints.divisions(),
        electrons: state.electrons(),
        occupied_bands: occupied,
        converged: state.converged(),
        iterations: state.iterations(),
        residual: state.residual(),
        energies: state.energies(ks.map(Ks::energy_xc)),
        reported: REPORTED.to_owned(),
        madelung_ha: *member!(state.madelung),
        valence_maximum_ha: homo.is_finite().then_some(homo),
        conduction_minimum_ha: lumo.is_finite().then_some(lumo),
        gap_ha: gap.is_finite().then_some(gap),
        kpoints: kpoints
            .fractional()
            .iter()
            .enumerate()
            .map(|(k, fractional)| GaussianBlochKPoint {
                fractional: *fractional,
                weight,
                overlap_dropped: overlap_dropped.get(k).copied().unwrap_or(0),
                eigenvalues_ha: restricted_bands
                    .filter(|_| resolved.eigenvalues)
                    .map(|bands| bands.get(k).cloned().unwrap_or_default()),
            })
            .collect(),
        auxiliary_retained: state.auxiliary_retained().to_vec(),
        nuclear_ewald_bound: state
            .nuclear_repulsion_bound()
            .map(|value| GaussianBlochFigure {
                kind: "rigorous_bound".into(),
                value_ha: value,
                statement: BOUND_STATEMENT.into(),
            }),
        lattice_sum_estimate: GaussianBlochFigure {
            kind: "estimate".into(),
            value_ha: lattice_estimate(state, ks),
            statement: ESTIMATE_STATEMENT.into(),
        },
        quadrature: ks.and_then(|k| {
            resolved.ks.map(|settings| {
                let (points, reach, electrons, imaginary) = match k {
                    Ks::Restricted(r) => (
                        r.grid_points,
                        r.grid_reach,
                        r.electrons_on_grid,
                        r.density_imaginary,
                    ),
                    Ks::Unrestricted(u) => (
                        u.grid_points,
                        u.grid_reach,
                        u.electrons_on_grid,
                        u.density_imaginary,
                    ),
                };
                GaussianBlochQuadrature {
                    radial: u32::try_from(settings.grid.radial).unwrap_or(u32::MAX),
                    angular_degree: settings.grid.angular_degree,
                    points,
                    reach_bohr: reach,
                    electrons,
                    density_imaginary: imaginary,
                    value_tail: k.value_tail(),
                    reference: k.quadrature().zip(settings.reference_grid).map(
                        |(measured, grid)| GaussianBlochReferenceGrid {
                            radial: u32::try_from(grid.radial).unwrap_or(u32::MAX),
                            angular_degree: grid.angular_degree,
                            points: measured.points,
                            energy_change_ha: measured.energy_change,
                            electrons: measured.electrons,
                        },
                    ),
                }
            })
        }),
        mp2: mp2.map(mp2_block),
        smearing: smeared.map(|s| smearing_block(s, state.energy_total(), resolved.eigenvalues)),
        spin,
        forces: None,
        finite_size: None,
        fragment_correction: mp2
            .and_then(|correlation| correlation.fragment.as_ref())
            .zip(resolved.fragment.as_ref())
            .map(|(outcome, controls)| fragment_block(controls, outcome)),
    }
}

/// What the composite of a fragment correction is and is not, as every
/// block says it.
pub(crate) const FRAGMENT_STATEMENT: &str = "E/cell = E_HF + E_MP2(k-mesh) + sum over the fragments of [E_x(high level) - E_x(MP2)], both fragment energies from the same clusters of the Born-von Karman supercell the mesh folds to. Toy scale: the supercell's two-electron integrals are held dense (at most 64 functions). The fragment term carries no finite-size correction: it is that of this mesh's supercell, and only the MP2 term is the periodic code's. The fragments are in Loewdin (symmetrically orthogonalised) orbitals of the supercell. The Madelung constant is added to every two-electron integral as xi S(x)S, this implementation's own statement of the probe-charge treatment, under which the periodic Fock matrix is the Hartree-Fock one of the folded Hamiltonian; that identity is measured on every run (fock_defect_ha) and no external reference exists for the construction.";

/// The energies of a job with a fragment correction: the job's answer is
/// the composite — the k-point MP2 energy with the fragments'
/// coupled-cluster-less-MP2 difference added. Untouched for every other job.
pub(crate) fn composite_energy(
    energy: &mut qemicore_common::schema::result::Energies,
    correlation: Option<&Correlation>,
) {
    if let Some(fragment) = correlation.and_then(|c| c.fragment.as_ref()) {
        energy.total = fragment.composite.energy_total;
        energy.correlation = Some(fragment.composite.correlation_energy);
    }
}

/// What a budget leaves unestimated of a fragment correction.
pub(crate) const FRAGMENT_OMISSION: &str = "fragment correction: the finite-size error of the fragment term (it is that of this mesh's supercell and is not extrapolated), the truncation of the clusters at the bath thresholds, and the fragment partition's own error are not estimated";

/// The `fragment_correction` member of the block: every term of the
/// composite per primitive cell, the clusters and what the bridge measured.
fn fragment_block(
    controls: &super::resolve::FragmentControls,
    outcome: &super::FragmentOutcome,
) -> qemicore_common::schema::cell::GaussianBlochFragmentCorrection {
    use qemicore_common::schema::cell::{GaussianBlochFragment, GaussianBlochFragmentCorrection};
    let (correction, composite) = (&outcome.correction, &outcome.composite);
    GaussianBlochFragmentCorrection {
        solver: super::resolve::FRAGMENT_SOLVERS
            .iter()
            .find(|(_, solver)| *solver == controls.solver)
            .map_or(super::resolve::FRAGMENT_SOLVERS[0].0, |(name, _)| name)
            .to_owned(),
        bath_threshold: controls.bath_threshold,
        bno_threshold: correction.bno_threshold,
        reference_ha: composite.reference_energy,
        periodic_mp2_ha: composite.periodic_mp2,
        fragment_high_ha: composite.fragment_high,
        fragment_triples_ha: correction.triples,
        fragment_mp2_ha: composite.fragment_mp2,
        correction_ha: composite.correction,
        correlation_ha: composite.correlation_energy,
        total_ha: composite.energy_total,
        fragments: correction
            .fragments
            .iter()
            .map(|fragment| GaussianBlochFragment {
                atoms: fragment.high.atoms.iter().map(|atom| atom + 1).collect(),
                orbitals: fragment.high.orbitals,
                cluster_occupied: fragment.high.cluster_occupied,
                cluster_virtual: fragment.high.cluster_virtual,
                frozen_occupied: fragment.high.frozen_occupied,
                discarded_virtual: fragment.high.discarded_virtual,
                high_ha: fragment.high.correlation_energy,
                mp2_ha: fragment.mp2.correlation_energy,
                correction_ha: fragment.correction,
            })
            .collect(),
        supercell_cells: outcome.cells,
        supercell_functions: outcome.functions,
        full_bath: correction.full_bath,
        fock_defect_ha: correction.fock_defect,
        gap_ha: correction.gap,
        madelung_ha: correction.madelung,
        statement: FRAGMENT_STATEMENT.to_owned(),
    }
}

/// What a range-separated fit bounds, as the block says it.
pub(crate) const FIT_BOUND: &str = "A continuum-limit bound on what the two cutoffs leave out of one fitted integral between a pair density and an auxiliary function of unit integrated magnitude, at the slowest decay the scheme allows; it is not a bound on the energy, the terms inside the real-space cutoff are still cut one by one on an estimate (lattice_sum_estimate), and the auxiliary-basis error is in neither.";

/// The `fit` member of the block: the cutoffs a range-separated fit summed
/// to and the engine's bound at them.
pub(crate) fn fit_block(separation: &qemicore_gbloch::fitting::Separation) -> GaussianBlochFit {
    GaussianBlochFit {
        scheme: super::resolve::FIT_SCHEMES[1].to_owned(),
        omega: separation.omega,
        real_space_cutoff_bohr: separation.real_space_cutoff,
        plane_wave_cutoff: separation.plane_wave_cutoff,
        compact_primitives: separation.compact_primitives,
        diffuse_primitives: separation.diffuse_primitives,
        short_range_bound_ha: separation.bound.short_range,
        long_range_bound_ha: separation.bound.long_range,
        bound_ha: separation.bound.total(),
        statement: FIT_BOUND.to_owned(),
    }
}

/// The `pair_storage` member of the block: what a fit that keeps one tensor
/// per set of related k-pairs kept, from the engine's own counts. Absent for
/// the default storage.
fn pair_storage(
    resolved: &Resolved,
    kpoints: &KPoints,
    state: State<'_>,
) -> Option<GaussianBlochPairStorage> {
    use qemicore_gbloch::{PairStorage, fitting};
    let storage = resolved.settings.pair_storage;
    if storage != PairStorage::Unique {
        return None;
    }
    let pairs = super::fit_pairs(resolved);
    let (naux, nbf) = (state.auxiliary_functions(), state.basis_functions());
    Some(GaussianBlochPairStorage {
        storage: super::resolve::PAIR_STORAGES[1].0.to_owned(),
        pairs: match pairs {
            fitting::Pairs::All => "every pair",
            fitting::Pairs::Diagonal => "the diagonal pairs",
        }
        .to_owned(),
        pairs_held: pairs.count(kpoints.len()),
        stored_pairs: fitting::stored_pairs(kpoints, pairs, storage).ok()?,
        tensor_bytes: fitting::stored_bytes(kpoints, pairs, storage, naux, nbf).ok()?,
        every_pair_bytes: fitting::formal_bytes_for(pairs, kpoints.len(), naux, nbf).ok()?,
    })
}

/// The `mp2` member of the block: the variant's energy, the components the
/// engine returned before any coefficient, and what the job asked for.
fn mp2_block(correlation: &Correlation) -> GaussianBlochMp2 {
    let m = &correlation.result;
    let variant = correlation.variant;
    let info = (variant != Mp2Variant::Plain).then(|| {
        let (opposite, same) = variant.spin_scaling();
        let (kappa, sigma) = match variant {
            Mp2Variant::Kappa { kappa } => (Some(kappa), None),
            Mp2Variant::SigmaSquared { sigma } => (None, Some(sigma)),
            _ => (None, None),
        };
        Mp2VariantInfo {
            name: variant.name().to_owned(),
            opposite_spin_coefficient: opposite,
            same_spin_coefficient: same,
            kappa,
            sigma,
            conventional: m.unregularised.map(|c| SpinComponentsInfo {
                same_spin: c.same_spin,
                opposite_spin: c.opposite_spin,
            }),
            method_error: VARIANT_METHOD_ERROR.to_owned(),
        }
    });
    GaussianBlochMp2 {
        correlation_ha: correlation.energy,
        total_ha: correlation.total,
        occupied: m.occupied,
        virtuals: m.virtuals,
        fitting: correlation.fit.as_ref().map_or_else(
            || MP2_FITTING.to_owned(),
            |(set, _, _)| correlation_fitting(set),
        ),
        same_spin_ha: Some(m.same_spin),
        opposite_spin_ha: Some(m.opposite_spin),
        variant: info,
        frozen_bands: (m.frozen > 0).then_some(m.frozen),
        correlation_auxiliary: correlation
            .fit
            .as_ref()
            .map(|(set, _, _)| (*set).to_owned()),
        correlation_auxiliary_retained: correlation
            .fit
            .as_ref()
            .map(|(_, _, retained)| retained.clone()),
    }
}

/// One run of a two-mesh extrapolation: the energies a single-mesh job
/// reports as `energy.scf` and `energy.correlation`.
pub(crate) fn mesh_energy(
    kpoints: &KPoints,
    state: State<'_>,
    correlation: Option<&Correlation>,
) -> GaussianBlochMeshEnergy {
    let scf = state.reported();
    let correlation = correlation.map(|c| c.energy);
    GaussianBlochMeshEnergy {
        divisions: kpoints.divisions(),
        kpoints: kpoints.len(),
        scf_ha: scf,
        correlation_ha: correlation,
        total_ha: scf + correlation.unwrap_or(0.0),
        iterations: state.iterations(),
        residual: state.residual(),
    }
}

/// The extrapolation of two runs: `finite_size::run` on the
/// self-consistent energies and, for MP2, on the correlation energies.
///
/// # Errors
/// Whatever `finite_size::run` refuses.
pub(crate) fn finite_size(
    coarse: GaussianBlochMeshEnergy,
    fine: GaussianBlochMeshEnergy,
) -> Result<GaussianBlochFiniteSize> {
    let through = |coarse_energy: f64, fine_energy: f64| {
        mesh_law::run(
            MeshEnergy {
                divisions: coarse.divisions,
                energy: coarse_energy,
            },
            MeshEnergy {
                divisions: fine.divisions,
                energy: fine_energy,
            },
        )
    };
    let scf = through(coarse.scf_ha, fine.scf_ha)?;
    let correlation = coarse
        .correlation_ha
        .zip(fine.correlation_ha)
        .map(|(c, f)| through(c, f))
        .transpose()?;
    Ok(GaussianBlochFiniteSize {
        coarse,
        fine,
        scf_ha: scf.limit,
        scf_step_ha: scf.step,
        correlation_ha: correlation.map(|c| c.limit),
        correlation_step_ha: correlation.map(|c| c.step),
        total_ha: scf.limit + correlation.map_or(0.0, |c| c.limit),
        uncertainty_ha: scf.uncertainty + correlation.map_or(0.0, |c| c.uncertainty),
        evidence: "heuristic".into(),
        note: FINITE_SIZE_NOTE.into(),
    })
}

/// What a forces block says it is.
pub(crate) const FORCES_STATEMENT: &str = "Finite differences of converged energies (qemicore_gbloch::forces), not analytic forces: every Cartesian coordinate of every atom of the cell is displaced, with its periodic images, and the whole calculation rebuilt. With Richardson extrapolation each component carries the estimate |D(h) - D(2h)|/3, valid while the expansion in h holds; without it no error is estimated. Truncation thresholds that change between stencil points add noise of order threshold/2h, measured by the net force, which translational invariance makes zero for the exact energy.";

/// The forces block of a gradient job.
pub(crate) fn forces_block(found: &qemicore_gbloch::forces::ForcesResult) -> GaussianBlochForces {
    use qemicore_gbloch::forces::Differentiated;
    GaussianBlochForces {
        method: "finite-difference".into(),
        differentiated: match found.differentiated {
            Differentiated::Energy => "energy",
            Differentiated::FreeEnergy => "free_energy",
        }
        .into(),
        energy_ha: found.energy,
        forces: found.forces.clone(),
        central: found.central.clone(),
        error_estimate: found.error_estimate.clone(),
        net_force: found.net_force,
        step_bohr: found.stencil.step,
        richardson: found.stencil.richardson,
        evaluations: found.evaluations,
        worst_residual: found.worst_residual,
        statement: FORCES_STATEMENT.into(),
    }
}

/// The budget of a result: the engine's own terms (the Kohn–Sham budget, or
/// for Hartree–Fock and MP2 the same lattice-sum estimate the engine
/// composes), the rigorous Ewald bound of the nuclear energy, and what no
/// term covers, named as omitted. A two-mesh extrapolation adds its step as
/// a heuristic term, in place of the omission that says the mesh error was
/// not estimated.
pub(crate) fn budget(
    level: Level,
    state: State<'_>,
    ks: Option<Ks<'_>>,
    correlation: Option<&Correlation>,
    extrapolated: Option<&GaussianBlochFiniteSize>,
) -> Budget {
    let mut out = if let Some(result) = ks {
        result.budget().clone()
    } else {
        let estimate = state.energy_estimate();
        let mut fresh = Budget::new();
        fresh.push(ErrorTerm {
            source: Some(format!(
                "estimate, not a bound: lattice-sum truncations of the one-electron \
                 matrices and the fit ({estimate:.1e} Hartree per cell)"
            )),
            ..ErrorTerm::symmetric(TermKind::Numeric, estimate, ConfidenceBasis::Heuristic)
        });
        fresh.omitted.push(AUXILIARY_OMISSION.into());
        fresh.omitted.push(MESH_OMISSION.into());
        if let Some(smeared) = state.smearing() {
            fresh.omitted.push(smearing_omission(smeared));
        }
        fresh
    };
    if let Some(bound) = state.nuclear_repulsion_bound() {
        out.push(ErrorTerm {
            source: Some(
                "rigorous bound: Ewald real- and reciprocal-space truncation of the nuclear \
                 energy in exact arithmetic, excluding floating-point error"
                    .into(),
            ),
            ..ErrorTerm::symmetric(TermKind::Numeric, bound, ConfidenceBasis::Bound)
        });
    }
    if let Some(found) = extrapolated {
        out.omitted.retain(|omission| omission != MESH_OMISSION);
        let (c, f) = (found.coarse.divisions, found.fine.divisions);
        out.push(ErrorTerm {
            source: Some(format!(
                "heuristic, not a bound: the step of the 1/N_k extrapolation beyond the finer \
                 of the {}x{}x{} and {}x{}x{} meshes ({:.1e} Hartree per cell); two points \
                 cannot test the law they are extrapolated on",
                c[0], c[1], c[2], f[0], f[1], f[2], found.uncertainty_ha
            )),
            ..ErrorTerm::symmetric(
                TermKind::Numeric,
                found.uncertainty_ha,
                ConfidenceBasis::Heuristic,
            )
        });
    }
    out.omitted.push(BASIS_OMISSION.into());
    out.omitted.push(METHOD_OMISSION.into());
    if level == Level::Mp2 {
        out.omitted
            .push(correlation.and_then(|c| c.fit.as_ref()).map_or_else(
                || MP2_FITTING.to_owned(),
                |(set, _, _)| correlation_fitting(set),
            ));
    }
    if correlation.is_some_and(|c| c.fragment.is_some()) {
        out.omitted.push(FRAGMENT_OMISSION.into());
    }
    out
}

/// What a Hartree–Fock budget omits under smearing, in the words the
/// engine's Kohn–Sham budget uses.
fn smearing_omission(smeared: &Smeared) -> String {
    format!(
        "smearing: the state is that of {} occupations of width {:e} Hartree; the zero-width \
         estimate is reported beside the energy and its error is not bounded",
        smeared.scheme.name(),
        smeared.scheme.width().unwrap_or(0.0)
    )
}
