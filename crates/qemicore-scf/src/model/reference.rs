use super::Settings;
use qemicore_common::schema::error_term::Budget;
use qemicore_ints::relativistic::semilocal::analytic;
use qemicore_mol::Occupation;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Native valence UHF model reference, not an all-electron SCF result.
/// Retained admission is released when this non-cloneable reference is dropped.
///
/// ```compile_fail
/// fn ordinary(state: &qemicore_scf::model::Uhf<'_>) {
///     let _: &qemicore_scf::uhf::UhfResult = state;
/// }
/// ```
#[derive(Debug)]
pub struct Uhf<'ctx> {
    pub(super) state: crate::uhf::UhfResult,
    pub(super) model: analytic::Terms,
    pub(super) settings: Settings,
    pub(super) _memory: Reservation<'ctx>,
}

/// Native shared-orbital valence model reference, not an all-electron result.
/// Its effective Fock eigenvalues are convention-dependent, not ionization energies.
///
/// ```compile_fail
/// fn ordinary(state: &qemicore_scf::model::Rohf<'_>) {
///     let _: &qemicore_scf::rohf::RohfResult = state;
/// }
/// ```
#[derive(Debug)]
pub struct Rohf<'ctx> {
    pub(super) state: crate::rohf::RohfResult,
    pub(super) model: analytic::Terms,
    pub(super) settings: Settings,
    pub(super) convention: crate::rohf::Convention,
    pub(super) initial_orbitals_hash: Option<String>,
    pub(super) _memory: Reservation<'ctx>,
}

// Both families retain the same complete model and expose only read-only data.
macro_rules! common_accessors {
    ($kind:ident) => {
        impl $kind<'_> {
            /// Total energy including effective-charge ion repulsion, in Ha.
            #[must_use]
            pub fn energy_total(&self) -> f64 {
                self.state.energy_total
            }
            /// Valence electronic energy, in Ha.
            #[must_use]
            pub fn energy_electronic(&self) -> f64 {
                self.state.energy_electronic
            }
            /// Effective-charge ion repulsion, not physical-Z repulsion, in Ha.
            #[must_use]
            pub fn energy_ion(&self) -> f64 {
                self.state.energy_nuclear
            }
            /// Complete attraction, effective charges, removed core and radial reports.
            #[must_use]
            pub fn model(&self) -> &analytic::Terms {
                &self.model
            }
            /// Native controls used for this reference.
            #[must_use]
            pub fn settings(&self) -> Settings {
                self.settings
            }
            /// Valence spin occupations after removal of complete model cores.
            #[must_use]
            pub fn occupation(&self) -> Occupation {
                self.model.hamiltonian.occupation
            }
            /// Completed SCF iterations.
            #[must_use]
            pub fn iterations(&self) -> u32 {
                self.state.iterations
            }
            /// Stationarity residual, not an energy-error bound.
            #[must_use]
            pub fn residual(&self) -> f64 {
                self.state.residual
            }
            /// Incomplete heuristic budget with explicit omitted errors.
            #[must_use]
            pub fn budget(&self) -> &Budget {
                &self.state.budget
            }
        }
    };
}
common_accessors!(Uhf);
common_accessors!(Rohf);

impl Uhf<'_> {
    /// Alpha valence spin channel, one electron per occupied orbital.
    #[must_use]
    pub fn alpha(&self) -> &crate::uhf::SpinChannel {
        &self.state.alpha
    }
    /// Beta valence spin channel; zero beta occupation is supported.
    #[must_use]
    pub fn beta(&self) -> &crate::uhf::SpinChannel {
        &self.state.beta
    }
    /// Determinant S² diagnostic for the valence collinear model.
    #[must_use]
    pub fn s_squared(&self) -> f64 {
        self.state.s_squared
    }
    /// Requested pure-spin S(S+1), not a measurement.
    #[must_use]
    pub fn s_squared_exact(&self) -> f64 {
        self.state.s_squared_exact
    }
    /// Excess determinant S² above the requested pure-spin value.
    #[must_use]
    pub fn spin_contamination(&self) -> f64 {
        self.state.spin_contamination()
    }
}

impl Rohf<'_> {
    /// Fingerprint of an explicitly supplied initial orbital frame, if any.
    /// This identifies a guess, not a tracked root or a stability certificate.
    /// Ordinary core-guess references return `None`.
    #[must_use]
    pub fn initial_orbitals_hash(&self) -> Option<&str> {
        self.initial_orbitals_hash.as_deref()
    }

    /// One shared set of spatial orbitals in the supplied AO basis.
    #[must_use]
    pub fn coefficients(&self) -> &Matrix<f64> {
        &self.state.coefficients
    }
    /// Alpha valence density, one electron per occupied orbital.
    #[must_use]
    pub fn density_alpha(&self) -> &Matrix<f64> {
        &self.state.density_alpha
    }
    /// Beta valence density; zero beta occupation is supported.
    #[must_use]
    pub fn density_beta(&self) -> &Matrix<f64> {
        &self.state.density_beta
    }
    /// Convention-dependent effective-Fock eigenvalues, in Ha.
    #[must_use]
    pub fn effective_orbital_energies(&self) -> &[f64] {
        &self.state.orbital_energies
    }
    /// Diagonal-block convention used in the shared-orbital iteration.
    #[must_use]
    pub fn convention(&self) -> crate::rohf::Convention {
        self.convention
    }
    /// Exact spin identity of the collinear shared-orbital determinant.
    #[must_use]
    pub fn s_squared(&self) -> f64 {
        self.state.s_squared()
    }
}
