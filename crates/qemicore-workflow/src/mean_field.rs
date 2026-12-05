//! Mean-field jobs that run on something other than the native Fock build
//! or the ordinary quadrature: the `SCAN` and `wB97M-V` functionals,
//! seminumerical exchange, and density-weighted screening of a direct build.
//!
//! The methods live in [`qemicore_dft::functional::scan`],
//! [`qemicore_dft::range_separated`], [`qemicore_dft::cosx`] and
//! [`qemicore_scf::provider::screened`], each with its own card. This module
//! is the job layer's side of them, in the shape [`crate::coupled_cluster`]
//! gives its family: which requests name one, which of those this build
//! runs, and how a converged state becomes what a result carries.
//!
//! # What runs
//!
//! - `method.functional = "SCAN"`: a meta-GGA through the ordinary molecular
//!   Kohn–Sham path — energies, and gradients and optimisations on them. Its
//!   quadrature has a floor (`scan::MINIMUM_RADIAL` radial shells, degree
//!   `scan::MINIMUM_ANGULAR_DEGREE`) below which the functional's own
//!   integrator refuses, and no named grid level reaches it.
//! - `method.functional = "r2SCAN"`, `"r2SCANh"`, `"r2SCAN0"` or
//!   `"r2SCAN50"` ([`R2SCAN_FAMILY`]): r²SCAN and its global hybrids with
//!   10, 25 and 50 per cent exact exchange, routed exactly as SCAN is —
//!   the same properties, the same refusals — with the family's own floor
//!   ([`qemicore_dft::functional::r2scan::MINIMUM_RADIAL`] shells at degree
//!   [`qemicore_dft::functional::r2scan::MINIMUM_ANGULAR_DEGREE`]).
//! - `method.functional = "wB97M-V"`: a range-separated hybrid with VV10
//!   nonlocal correlation, as a single-point energy through
//!   [`range_separated::run_molecular`].
//! - `method.functional = "wB97X-V"`: the range-separated hybrid GGA with
//!   VV10, routed exactly as ωB97M-V is, with its own constants in
//!   `method.range_separated`.
//! - `method.functional = "wB97X-D4"`: ωB97X-V's exchange and correlation
//!   with the VV10 term replaced by DFT-D4 (Najibi and Goerigk 2020 — *not*
//!   the 2008 ωB97X with D4 added, which is what PySCF's `wb97x-d4` runs):
//!   the same driver with no nonlocal term, and D4 with the `wb97x` row
//!   added after it. The name carries the model: `method.dispersion`
//!   resolves to `"d4"` and is written back, and any other model is
//!   refused ([`crate::dispersion`]).
//! - `method.functional = "B97M-D4"`: B97M-V's meta-GGA with VV10 replaced
//!   by D4 (the `b97m` row), through the ordinary Kohn–Sham path as SCAN
//!   runs — energies, gradients and optimisations — on its own floor
//!   ([`b97m_v::MINIMUM_RADIAL`] shells at degree
//!   [`b97m_v::MINIMUM_ANGULAR_DEGREE`]).
//! - `method.functional = "B97M-V"`: the meta-GGA with VV10 and no exact
//!   exchange, as a single-point energy: the semilocal quadrature and the
//!   nonlocal double sum are one Fock contribution
//!   ([`NonlocalXcContribution`]) to the native restricted and unrestricted
//!   drivers, on whatever `engine.fock` builds the Coulomb matrix with.
//!
//! The uniform-gas correlation of ωB97X-V and ωB97X-D4 is PW92 with the
//! constants the 1992 paper prints (libxc's `LDA_C_PW`), following libxc's
//! `HYB_GGA_XC_WB97X_V`; the paper does not say which set its authors used
//! (an unverified convention, stated in the functional's own module).
//!
//! An open shell on the range-separated driver can need 80 to 150
//! iterations (measured on radicals in the method's own tests, for
//! ωB97M-V and ωB97X-V alike). The job layer does not change
//! `engine.max_iterations` for one functional: a run that exhausts it
//! fails with the ordinary `SCF_NO_CONV`, and the remedy is to raise the
//! limit or set `engine.second_order.mode = "always"`.
//! - `engine.exchange = "seminumerical"`: the chain-of-spheres exchange of
//!   [`cosx::run_molecular`] for a Hartree–Fock or hybrid Kohn–Sham
//!   single-point energy, beside whatever `engine.fock` builds the Coulomb
//!   matrix with (`"df"` is the RIJCOSX combination).
//! - `engine.cosx` beside `engine.exchange = "seminumerical"`: the RI-J +
//!   COSX route of [`provider::rijcosx`] — a fitted Coulomb matrix (the
//!   stored tensor, or the split build with `engine.coulomb = "split"`)
//!   beside the seminumerical exchange of
//!   [`qemicore_ints::seminumerical_k`], with a choice of kernel and a grid
//!   schedule: the iterations on one native exchange grid level and the
//!   reported energy with the exchange of a finer one. A single-point energy
//!   by Hartree–Fock or a global hybrid, restricted or (stored Coulomb half
//!   only) unrestricted. Without the block the member is the job it was.
//! - `engine.screening = "density"`: the integral-direct build screened
//!   against the density blocks it reads
//!   ([`qemicore_scf::provider::screened`]), for a Hartree–Fock or Kohn–Sham
//!   single-point energy with `engine.fock = "direct"`.
//!
//! # Grids are resolved, then hashed
//!
//! A job that names a functional with a floor and no `engine.grid` gets the
//! functional's floor, raised to the default grid wherever the default is
//! finer, written into the canonical document like every other resolved
//! default — so the run id records the grid that ran. A grid the job *does*
//! name is never raised: one below the floor is refused, naming the floor and
//! the spelling that reaches it. That is the house rule for defaults
//! ([`crate::settings`]: resolve, then hash) applied to a default that depends
//! on the functional; refusing a job for a grid it never named would have
//! made every named level and the absence of one a refusal alike.
//!
//! # What is refused, and where
//!
//! Everything else, by name, in `validate_request`, which every entry point
//! of the crate calls before it routes the job. The three routes that run on
//! a supplied interaction compute a single-point energy: their states are not
//! ones a derivative or response consumer accepts, so a gradient, an
//! optimisation, a frequency, a response property, an excitation, an
//! environment or a correlated method is refused rather than answered from
//! some other calculation. The density analyses and exports of the converged
//! state — bond orders, charges, multipoles, cubes, molden, fchk — need only
//! its density matrix and orbitals, and run as on the native route. `SCAN`
//! has no response kernel, so every property that needs one is refused for
//! it by name.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::schema::job::{
    GridSpec, JobSpec, NonlocalCorrelationSpec, RangeSeparatedSpec,
};
use qemicore_common::schema::result::{
    DensityScreeningInfo, MeanFieldInfo, NonlocalCorrelationInfo, QuadratureGrid,
    RangeSeparationInfo, RijcosxInfo, RijcosxSchedule, SeminumericalExchangeInfo, SplitCoulombInfo,
};
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::cosx;
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b97m_v::{self, B97mD4, B97mV};
use qemicore_dft::functional::r2scan::{R2scan, R2scan0, R2scan50, R2scanh};
use qemicore_dft::functional::scan::Scan;
use qemicore_dft::functional::wb97m_v::Wb97mV;
use qemicore_dft::functional::wb97x_v::{Wb97xD4, Wb97xV};
use qemicore_dft::grid::GridSettings;
use qemicore_dft::nonlocal_xc::NonlocalXcContribution;
use qemicore_dft::range_separated;
use qemicore_ints::rij::split::{self, SplitRij};
use qemicore_ints::screening::{DEFAULT_THRESHOLD, DensityScreening};
use qemicore_ints::{IntegralEngine, MdEngine, Repulsion};
use qemicore_mol::Molecule;
use qemicore_scf::driver::{FITTING_ERROR_PER_ATOM, FittingInfo, FockBuild, ScfSettings};
use qemicore_scf::finite_basis;
use qemicore_scf::fock::FockContribution;
use qemicore_scf::provider;
use qemicore_scf::soscf::SecondOrderMode;
use qemicore_scf::{rhf, uhf};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::TwoElectron;

/// The canonical spelling of the SCAN functional.
pub const SCAN: &str = "SCAN";

/// The canonical spellings of the r²SCAN family: r²SCAN and its global
/// hybrids with 10, 25 and 50 per cent exact exchange.
pub const R2SCAN_FAMILY: [&str; 4] = ["r2SCAN", "r2SCANh", "r2SCAN0", "r2SCAN50"];

/// The canonical spelling of the ωB97M-V functional: its own name.
pub const WB97M_V: &str = "wB97M-V";

/// The spellings of ωB97M-V a job may use, compared case-insensitively; each
/// is written back as [`WB97M_V`].
pub const WB97M_V_SPELLINGS: [&str; 4] = ["wB97M-V", "wB97MV", "ωB97M-V", "ωB97MV"];

/// The canonical spelling of ωB97X-V.
pub const WB97X_V: &str = "wB97X-V";

/// The spellings of ωB97X-V, compared case-insensitively.
pub const WB97X_V_SPELLINGS: [&str; 4] = ["wB97X-V", "wB97XV", "ωB97X-V", "ωB97XV"];

/// The canonical spelling of ωB97X-D4: ωB97X-V's exchange and correlation
/// with VV10 replaced by DFT-D4 (Najibi and Goerigk 2020).
pub const WB97X_D4: &str = "wB97X-D4";

/// The spellings of ωB97X-D4, compared case-insensitively.
pub const WB97X_D4_SPELLINGS: [&str; 2] = ["wB97X-D4", "ωB97X-D4"];

/// The canonical spelling of B97M-V.
pub const B97M_V: &str = "B97M-V";

/// The spellings of B97M-V, compared case-insensitively.
pub const B97M_V_SPELLINGS: [&str; 2] = ["B97M-V", "B97MV"];

/// The canonical spelling of B97M-D4: B97M-V's meta-GGA with VV10 replaced
/// by DFT-D4 (Najibi and Goerigk 2020).
pub const B97M_D4: &str = "B97M-D4";

/// What the capabilities document and the manual say of an open shell on
/// the range-separated driver.
pub const OPEN_SHELL_ITERATIONS: &str = "an unrestricted radical on the range-separated driver can need 80 to 150 iterations with the default DIIS (measured in the method's own tests, for wB97M-V and wB97X-V alike). The job layer does not raise engine.max_iterations for one functional: a run that exhausts it fails with the ordinary SCF_NO_CONV; raise engine.max_iterations, or set engine.second_order.mode = \"always\"";

/// What ωB97X-D4 is here, as the capabilities document and the result's
/// readers are told.
pub const WB97X_D4_DEFINITION: &str = "wB97X-V's exchange and semilocal correlation unchanged, with the VV10 nonlocal correlation replaced by DFT-D4 on the wb97x damping row (Najibi and Goerigk, J. Comput. Chem. 41, 2562 (2020)). It is not the 2008 wB97X of Chai and Head-Gordon with D4 added, which is what PySCF runs under wb97x-d4, nor wB97X-D3. The damping row is dftd4 v4.3.0's and was not checked against the paper's supporting information";

/// The uniform-gas correlation convention of the ωB97X pair, as stated
/// wherever they are listed.
pub const PW92_CONVENTION: &str = "the local correlation is PW92 with the constants the 1992 paper prints (libxc's LDA_C_PW), following libxc's HYB_GGA_XC_WB97X_V; the functional's paper does not say which constant set its authors used (unverified convention)";

/// The properties B97M-D4 is offered for: what its library tests measured.
pub const B97M_D4_PROPERTIES: [&str; 3] = ["energy", "gradient", "optimize"];

/// The one value of `engine.exchange`.
pub const SEMINUMERICAL: &str = "seminumerical";

/// The one value of `engine.screening`.
pub const DENSITY: &str = "density";

/// The one value of `engine.coulomb`.
pub const SPLIT: &str = "split";

/// What the split Coulomb build trades, as measured in the method's own
/// example (`qemicore-ints/examples/split_rij_timing.rs`, on the card).
pub const SPLIT_TRADE: &str = "a memory route, not a speed route: about 30 times slower per \
    Coulomb build at ethanol size (0.046 s against 0.0016 s for the stored tensor, cc-pVDZ over \
    def2-universal-JKFIT) for 0.5 MB held against 7.0 MB (3.8 MB against 157 MB projected at 200 \
    basis functions)";

/// The spellings of `engine.cosx.kernel`.
pub const COSX_KERNELS: [&str; 2] = ["batched", "per_point"];

/// The named schedules of `engine.cosx.schedule`, as `(name, iterations,
/// final)` in native exchange grid levels. The first is the default of a
/// block that names no level: the most accurate schedule measured.
pub const COSX_SCHEDULES: [(&str, u8, u8); 2] = [("2-4", 2, 4), ("1-3", 1, 3)];

/// What the RI-J + COSX route is, as its result and the capabilities
/// document state it, with what the method's author measured
/// (`qemicore-scf/src/provider/rijcosx.card.json`).
pub const RIJCOSX_STATEMENT: &str = "RI-J + COSX: a fitted Coulomb matrix beside seminumerical \
    exchange. Not a speed route at the size it was timed: Hartree-Fock on ethanol in cc-pVDZ took \
    4.2 s (2.1 s with a schedule) against 0.40 s dense and 0.44 s stored RI-JK, about ten times \
    slower; it removes the naux x n^2 exchange term and is expected to pay only for larger \
    molecules and basis sets, a crossover that was not measured. The batched kernel is 2.1 to 2.9 \
    times faster than the per-point kernel. With a schedule the reported energy is the iteration \
    grid's with the exchange energy of the converged density replaced by the final grid's; no \
    second SCF is run, and the orbitals, density and orbital energies are the iteration grid's. \
    The exchange error is measured, not bounded, and not monotone in the grid level: in the \
    method's own measurements level 2 alone left -122 microhartree per atom on LiH with \
    Hartree-Fock, outside the 100 microhartree per atom fitting allowance, while schedules \
    ending on levels 3 and 4 stayed inside it (2->4: at most 8.6 microhartree per atom)";

/// The contraction kernel of the RI-J + COSX route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CosxKernel {
    /// Batches of points with function lists and matrix products.
    Batched,
    /// Row loops: the arithmetic of [`cosx::Cosx`].
    PerPoint,
}

impl CosxKernel {
    const fn name(self) -> &'static str {
        match self {
            Self::Batched => COSX_KERNELS[0],
            Self::PerPoint => COSX_KERNELS[1],
        }
    }
}

/// The spellings of `engine.exchange_fitting`.
const FITTINGS: [(&str, cosx::Fitting); 2] = [
    ("overlap", cosx::Fitting::Overlap),
    ("none", cosx::Fitting::None),
];

/// What the measured grid term of a seminumerical job is, as its result
/// states it beside the method's own source text.
pub const GRID_CHANGE_STATEMENT: &str = "a measurement, not a bound: when both grid levels err on \
    the same side the change is smaller than the working level's error. In the method's own \
    tests with exact J it was at least the observed error in 7 of 10 runs and 0.5 to 0.8 of it \
    in the other three; with a fitted J the observed error also holds the fitting error, which \
    this term does not address";

/// What the energy bound of a screened job is, as its result states it.
pub const ENERGY_BOUND_STATEMENT: &str = "a bound, not an estimate: how far the reported energy \
    can be from the unscreened energy functional at the converged density, as a triangle bound \
    over every build and element. It is loose by orders of magnitude — hundreds to thousands of \
    times the error observed — and does not cover the difference between two separately \
    converged energies";

/// What the method's author measured of the two iteration modes for
/// ωB97M-V, as the capabilities document states it.
pub const SECOND_ORDER_FINDING: &str = "engine.second_order.mode = \"always\" converged in 10 to \
    11 iterations where DIIS took 30 to 70 in the method's own tests. The job layer does not \
    change its default for one functional: an absent mode resolves as for every job, and is \
    written back";

/// The functionals this module adds to the molecular table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Named {
    /// SCAN: a meta-GGA with a grid floor and no response kernel.
    Scan,
    /// r²SCAN: the regularised, restored SCAN; as SCAN, with its own floor.
    R2scan,
    /// r²SCANh: r²SCAN with 10 per cent exact exchange.
    R2scanh,
    /// r²SCAN0: r²SCAN with 25 per cent exact exchange.
    R2scan0,
    /// r²SCAN50: r²SCAN with 50 per cent exact exchange.
    R2scan50,
    /// ωB97M-V: a range-separated hybrid with nonlocal correlation.
    Wb97mV,
    /// ωB97X-V: a range-separated hybrid GGA with nonlocal correlation.
    Wb97xV,
    /// ωB97X-D4: ωB97X-V without VV10, completed by D4.
    Wb97xD4,
    /// B97M-V: a meta-GGA with nonlocal correlation and no exact exchange.
    B97mV,
    /// B97M-D4: B97M-V without VV10, completed by D4; routed as SCAN is.
    B97mD4,
}

impl Named {
    /// The functional a name spells, or `None` for every other.
    pub(crate) fn parse(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case(SCAN) {
            return Some(Self::Scan);
        }
        for (spelling, member) in
            R2SCAN_FAMILY
                .iter()
                .zip([Self::R2scan, Self::R2scanh, Self::R2scan0, Self::R2scan50])
        {
            if name.eq_ignore_ascii_case(spelling) {
                return Some(member);
            }
        }
        let lower = name.to_lowercase();
        let spelled = |spellings: &[&str]| {
            spellings
                .iter()
                .any(|spelling| spelling.to_lowercase() == lower)
        };
        if spelled(&WB97M_V_SPELLINGS) {
            Some(Self::Wb97mV)
        } else if spelled(&WB97X_V_SPELLINGS) {
            Some(Self::Wb97xV)
        } else if spelled(&WB97X_D4_SPELLINGS) {
            Some(Self::Wb97xD4)
        } else if spelled(&B97M_V_SPELLINGS) {
            Some(Self::B97mV)
        } else if spelled(&[B97M_D4]) {
            Some(Self::B97mD4)
        } else {
            None
        }
    }

    /// The canonical spelling: what is hashed and what the level reports.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Scan => SCAN,
            Self::R2scan => R2SCAN_FAMILY[0],
            Self::R2scanh => R2SCAN_FAMILY[1],
            Self::R2scan0 => R2SCAN_FAMILY[2],
            Self::R2scan50 => R2SCAN_FAMILY[3],
            Self::Wb97mV => WB97M_V,
            Self::Wb97xV => WB97X_V,
            Self::Wb97xD4 => WB97X_D4,
            Self::B97mV => B97M_V,
            Self::B97mD4 => B97M_D4,
        }
    }

    /// The functional itself.
    pub(crate) fn functional(self) -> Box<dyn Functional> {
        match self {
            Self::Scan => Box::new(Scan),
            Self::R2scan => Box::new(R2scan),
            Self::R2scanh => Box::new(R2scanh),
            Self::R2scan0 => Box::new(R2scan0),
            Self::R2scan50 => Box::new(R2scan50),
            Self::Wb97mV => Box::new(Wb97mV),
            Self::Wb97xV => Box::new(Wb97xV),
            Self::Wb97xD4 => Box::new(Wb97xD4),
            Self::B97mV => Box::new(B97mV),
            Self::B97mD4 => Box::new(B97mD4),
        }
    }

    /// Whether the functional is a meta-GGA on the ordinary quadrature:
    /// SCAN, a member of the r²SCAN family, or B97M-D4. Each has a grid
    /// floor and no response kernel, and is refused alike.
    pub(crate) const fn is_meta_gga(self) -> bool {
        matches!(
            self,
            Self::Scan
                | Self::R2scan
                | Self::R2scanh
                | Self::R2scan0
                | Self::R2scan50
                | Self::B97mD4
        )
    }

    /// Whether the functional is a range-separated hybrid, run by
    /// [`range_separated::run_molecular`].
    pub(crate) const fn is_range_separated(self) -> bool {
        matches!(self, Self::Wb97mV | Self::Wb97xV | Self::Wb97xD4)
    }

    /// Whether the functional runs on a route of its own that computes a
    /// single-point energy and nothing else: a range-separated hybrid, or
    /// B97M-V with its nonlocal term.
    pub(crate) const fn is_energy_only(self) -> bool {
        self.is_range_separated() || matches!(self, Self::B97mV)
    }

    /// Whether the functional's name carries a DFT-D4 correction: its
    /// definition is the semilocal part *with* D4 on the row fitted for it,
    /// so the job layer adds it without being asked and refuses another
    /// model beside it.
    pub(crate) const fn implies_d4(self) -> bool {
        matches!(self, Self::Wb97xD4 | Self::B97mD4)
    }

    /// The smallest grid the functional's own integrator accepts, as
    /// `(radial, angular_degree)`.
    pub(crate) fn floor(self) -> Option<(usize, u32)> {
        self.functional()
            .minimum_grid()
            .map(|floor| (floor.radial, floor.angular_degree))
    }
}

/// The functional of this module a job names, if it names one. A composed
/// `method.xc` block wins over a name, as everywhere else.
pub(crate) fn named(spec: &JobSpec) -> Option<Named> {
    if spec.method.xc.is_some() {
        return None;
    }
    Named::parse(&spec.method.functional)
}

/// Which supplied-interaction route a job takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Route {
    /// A range-separated hybrid through [`range_separated::run_molecular`].
    RangeSeparated {
        /// Which of them.
        functional: Named,
        /// The grid of the nonlocal correlation; not read by a functional
        /// that declares none.
        nonlocal_grid: GridSettings,
    },
    /// B97M-V: the semilocal quadrature and VV10 as one Fock contribution
    /// to the native drivers ([`NonlocalXcContribution`]).
    Nonlocal {
        /// The grid of the nonlocal correlation.
        nonlocal_grid: GridSettings,
    },
    /// Seminumerical exchange through [`cosx::run_molecular`].
    Seminumerical {
        /// The working exchange grid level.
        level: cosx::GridLevel,
        /// Whether the collocation is overlap-fitted.
        fitting: cosx::Fitting,
        /// The level the grid term is measured against.
        check: cosx::GridLevel,
    },
    /// RI-J + COSX through [`provider::rijcosx`] (`engine.cosx`).
    Rijcosx {
        /// The contraction kernel.
        kernel: CosxKernel,
        /// The exchange grid level of the iterations.
        iterations: cosx::GridLevel,
        /// The level of the reported energy's exchange; `None` for no
        /// final-grid step.
        last: Option<cosx::GridLevel>,
        /// Whether the Coulomb half is the split build.
        split: bool,
    },
    /// The density-screened direct build of
    /// [`qemicore_scf::provider::screened`].
    Screened {
        /// The screening threshold, in Hartree.
        threshold: f64,
    },
    /// The fitted Coulomb matrix without the three-index tensor
    /// ([`qemicore_ints::rij::split::SplitRij`]), for a closed-shell
    /// Kohn–Sham energy with a functional without exact exchange.
    SplitCoulomb,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

fn grid_spec(grid: GridSettings) -> GridSpec {
    GridSpec {
        preset: None,
        radial: u32::try_from(grid.radial).ok(),
        angular_degree: Some(grid.angular_degree),
        prune: Some(grid.prune),
    }
}

fn level(field: &str, number: u32) -> Result<cosx::GridLevel> {
    u8::try_from(number)
        .ok()
        .and_then(|n| cosx::GridLevel::new(n).ok())
        .ok_or_else(|| {
            invalid(
                field,
                format!(
                    "no exchange grid level {number}; the native levels are 1..={}",
                    cosx::LEVELS.len()
                ),
            )
        })
}

/// The route a job's controls name, every member resolved against the
/// methods' own defaults; `None` for a job that names none. The same
/// function reads a request and the canonical document made from it.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member: an unknown spelling, a value
/// out of range, a check level equal to the working one, and a parameter of
/// ωB97M-V that is not the functional's own.
pub(crate) fn controls(spec: &JobSpec) -> Result<Option<Route>> {
    let engine = &spec.engine;
    match named(spec) {
        Some(functional) if functional.is_range_separated() => {
            return range_separated_controls(spec, functional).map(Some);
        }
        Some(Named::B97mV) => return nonlocal_controls(spec).map(Some),
        _ => {}
    }
    if let Some(name) = engine.exchange.as_deref() {
        if engine.cosx.is_some() {
            return rijcosx_controls(spec, name).map(Some);
        }
        return seminumerical_controls(spec, name).map(Some);
    }
    if let Some(name) = engine.screening.as_deref() {
        return screening_controls(spec, name).map(Some);
    }
    if let Some(name) = engine.coulomb.as_deref() {
        return split_controls(spec, name).map(Some);
    }
    Ok(None)
}

/// The route of a split-Coulomb job: what the document alone decides.
///
/// Refused, under `engine.coulomb`: a spelling other than `"split"`, a Fock
/// build that is not the fit it replaces the tensor of, a generated
/// auxiliary set, an open shell, and a Newton step the route has no
/// response contractions for.
fn split_controls(spec: &JobSpec, name: &str) -> Result<Route> {
    let engine = &spec.engine;
    if name != SPLIT {
        return Err(invalid(
            "engine.coulomb",
            format!(
                "expected \"{SPLIT}\", or the field absent for the stored tensor of the fitted \
                 build; got {name:?}"
            ),
        ));
    }
    if engine.fock.as_deref() != Some("df") {
        return Err(invalid(
            "engine.coulomb",
            format!(
                "the split build is of the density-fitted Coulomb matrix and replaces its \
                 stored tensor: it needs engine.fock = \"df\" stated (engine.fock is {})",
                engine
                    .fock
                    .as_deref()
                    .map_or_else(|| "absent".to_owned(), |fock| format!("{fock:?}"))
            ),
        ));
    }
    if let Some(auxiliary) = engine.auxiliary.as_deref()
        && qemicore_ints::autoaux::named(auxiliary).is_some()
    {
        return Err(invalid(
            "engine.coulomb",
            format!(
                "the split build over the generated auxiliary set engine.auxiliary = \
                 {auxiliary:?} was not measured; name a vendored Coulomb-fitting set, or drop \
                 engine.coulomb"
            ),
        ));
    }
    let method = spec.method.method.to_ascii_uppercase();
    if spec.mol.mult != 1 || method == "UHF" {
        return Err(invalid(
            "engine.coulomb",
            "the split build on an unrestricted determinant: the unrestricted iteration asks \
             its interaction for the exchange matrices of both spins on every build (and \
             multiplies them by the functional's fraction, zero here), and this build has no \
             exchange to return. It is offered for closed shells; drop engine.coulomb for the \
             stored tensor"
                .into(),
        ));
    }
    if let Some(mode) = engine
        .second_order
        .as_ref()
        .and_then(|block| block.mode.as_deref())
        && !mode.eq_ignore_ascii_case("off")
    {
        return Err(invalid(
            "engine.second_order.mode",
            format!(
                "{mode:?} with engine.coulomb = \"{SPLIT}\": a Newton step contracts trial \
                 densities with the exchange as well as the Coulomb matrix, and the split build \
                 has no exchange. The route runs on DIIS alone; drop the member (it resolves to \
                 \"off\") or drop engine.coulomb"
            ),
        ));
    }
    Ok(Route::SplitCoulomb)
}

/// A grid a block names, resolved as `engine.grid` is, with its errors
/// under the block's own field.
fn block_grid(requested: &GridSpec, field: &str) -> Result<GridSettings> {
    crate::settings::resolve_grid(Some(requested)).map_err(|error| match error {
        QError::InvalidInput {
            field: found,
            message,
        } => QError::InvalidInput {
            field: found.replace("engine.grid", field),
            message,
        },
        other => other,
    })
}

/// The route of a range-separated job: the nonlocal grid, with every
/// parameter the job spelled held to the functional's own.
fn range_separated_controls(spec: &JobSpec, named: Named) -> Result<Route> {
    let label = named.label();
    let functional = named.functional();
    let block = spec.method.range_separated.clone().unwrap_or_default();
    let split = functional.range_separation();
    let nonlocal = functional.nonlocal_correlation();
    if nonlocal.is_none() {
        for (member, set) in [
            ("vv10_b", block.vv10_b.is_some()),
            ("vv10_c", block.vv10_c.is_some()),
            ("nonlocal_grid", block.nonlocal_grid.is_some()),
        ] {
            if set {
                return Err(invalid(
                    &format!("method.range_separated.{member}"),
                    format!(
                        "{label} has no nonlocal correlation: its dispersion is the D4 \
                         correction added after the self-consistent field, so there is no \
                         VV10 parameter or grid to set. Drop the member, or name {WB97X_V}"
                    ),
                ));
            }
        }
    }
    for (member, given, own) in [
        ("omega", block.omega, split.map(|s| s.omega)),
        (
            "short_range_exchange",
            block.short_range_exchange,
            split.map(|s| s.short_range),
        ),
        (
            "long_range_exchange",
            block.long_range_exchange,
            split.map(|s| s.long_range),
        ),
        ("vv10_b", block.vv10_b, nonlocal.map(|n| n.b)),
        ("vv10_c", block.vv10_c, nonlocal.map(|n| n.c)),
    ] {
        if let (Some(given), Some(own)) = (given, own)
            && given.to_bits() != own.to_bits()
        {
            return Err(invalid(
                &format!("method.range_separated.{member}"),
                format!(
                    "{label} is defined with {member} = {own}; {given} would be another \
                     functional under its name, and no range-separated functional with free \
                     parameters is offered. Drop the member: it is written back from the \
                     functional's own constants"
                ),
            ));
        }
    }
    let nonlocal_grid = match block.nonlocal_grid.as_ref() {
        None => range_separated::NONLOCAL_GRID,
        Some(requested) => block_grid(requested, "method.range_separated.nonlocal_grid")?,
    };
    Ok(Route::RangeSeparated {
        functional: named,
        nonlocal_grid,
    })
}

/// The route of a B97M-V job: the nonlocal grid, with the VV10 parameters
/// the job spelled held to the functional's own.
fn nonlocal_controls(spec: &JobSpec) -> Result<Route> {
    let block = spec.method.nonlocal_correlation.clone().unwrap_or_default();
    for (member, given, own) in [
        ("vv10_b", block.vv10_b, b97m_v::VV10_B),
        ("vv10_c", block.vv10_c, b97m_v::VV10_C),
    ] {
        if let Some(given) = given
            && given.to_bits() != own.to_bits()
        {
            return Err(invalid(
                &format!("method.nonlocal_correlation.{member}"),
                format!(
                    "{B97M_V} is defined with {member} = {own}; {given} would be another \
                     functional under its name. Drop the member: it is written back from the \
                     functional's own constants"
                ),
            ));
        }
    }
    let nonlocal_grid = match block.grid.as_ref() {
        None => range_separated::NONLOCAL_GRID,
        Some(requested) => block_grid(requested, "method.nonlocal_correlation.grid")?,
    };
    Ok(Route::Nonlocal { nonlocal_grid })
}

/// The route of a seminumerical-exchange job, resolved against the method's
/// own defaults.
fn seminumerical_controls(spec: &JobSpec, name: &str) -> Result<Route> {
    let engine = &spec.engine;
    if name != SEMINUMERICAL {
        return Err(invalid(
            "engine.exchange",
            format!(
                "expected \"{SEMINUMERICAL}\", or the field absent for the Fock build's own \
                 exchange; got {name:?}"
            ),
        ));
    }
    let working = match engine.exchange_grid {
        None => cosx::GridLevel::default(),
        Some(number) => level("engine.exchange_grid", number)?,
    };
    let fitting = match engine.exchange_fitting.as_deref() {
        None => cosx::Fitting::default(),
        Some(name) => FITTINGS
            .iter()
            .find(|(spelling, _)| *spelling == name)
            .map(|(_, fitting)| *fitting)
            .ok_or_else(|| {
                invalid(
                    "engine.exchange_fitting",
                    format!("expected one of overlap, none; got {name:?}"),
                )
            })?,
    };
    let check = match engine.exchange_grid_check {
        Some(number) => level("engine.exchange_grid_check", number)?,
        // The library's own choice: the next finer level, or the next
        // coarser one at the finest.
        None => working
            .finer()
            .or_else(|| working.coarser())
            .ok_or_else(|| {
                invalid(
                    "engine.exchange_grid_check",
                    "there is no second exchange grid level to compare with".into(),
                )
            })?,
    };
    if check == working {
        return Err(invalid(
            "engine.exchange_grid_check",
            format!(
                "the check level is the working level ({}); the measured grid term would be \
                 zero by construction. Name another level, or drop the field for the \
                 neighbouring one",
                working.number()
            ),
        ));
    }
    Ok(Route::Seminumerical {
        level: working,
        fitting,
        check,
    })
}

/// Members of `method` an RI-J + COSX job reads.
const RIJCOSX_METHOD: [&str; 6] = [
    "method",
    "functional",
    "xc",
    "basis",
    "dispersion",
    "dispersion_parameters",
];

/// Members of `engine` it reads: the SCF controls, the fit, the quadrature
/// of a hybrid and the route's own three.
const RIJCOSX_ENGINE: [&str; 14] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "auxiliary",
    "second_order",
    "stability",
    "grid",
    "exchange",
    "cosx",
    "coulomb",
];

const RIJCOSX_HINT: &str = "the RI-J + COSX route is wired on a molecular single-point energy by \
    Hartree-Fock or a global-hybrid functional (task.prop = \"energy\", method.method HF, RHF or \
    UHF) on one basis set, with engine.fock = \"df\" (or absent), engine.auxiliary, \
    engine.coulomb = \"split\", engine.grid, method.dispersion and SCF controls only; the levels \
    are the block's own. Drop the named member, or drop engine.cosx for the seminumerical \
    exchange the member ran before the block existed";

/// The Coulomb half of an RI-J + COSX job: whether it is the split build.
/// Refused: another Fock build than the fit, a spelling other than
/// `"split"`, the split half on an unrestricted determinant or over a
/// generated auxiliary set.
fn rijcosx_coulomb(spec: &JobSpec) -> Result<bool> {
    let engine = &spec.engine;
    let field = "engine.cosx";
    if let Some(fock) = engine.fock.as_deref()
        && fock != "df"
    {
        return Err(invalid(
            field,
            format!(
                "engine.fock = {fock:?} with engine.cosx: the route's Coulomb half is the \
                 density fit (the stored tensor, or the split build with engine.coulomb = \
                 \"{SPLIT}\"). Set engine.fock = \"df\" or drop it — the block resolves it to \
                 the fit — or drop engine.cosx for seminumerical exchange beside that build"
            ),
        ));
    }
    let split = match engine.coulomb.as_deref() {
        None => false,
        Some(SPLIT) => true,
        Some(other) => {
            return Err(invalid(
                "engine.coulomb",
                format!(
                    "expected \"{SPLIT}\", or the field absent for the stored tensor of the \
                     fitted build; got {other:?}"
                ),
            ));
        }
    };
    let open_shell = spec.mol.mult != 1 || spec.method.method.eq_ignore_ascii_case("UHF");
    if split && open_shell {
        return Err(invalid(
            "engine.coulomb",
            format!(
                "the split Coulomb half of the RI-J + COSX route on an unrestricted determinant \
                 was not run through a job; the unrestricted route takes the stored tensor. \
                 Drop engine.coulomb = \"{SPLIT}\""
            ),
        ));
    }
    if let (true, Some(auxiliary)) = (split, engine.auxiliary.as_deref())
        && qemicore_ints::autoaux::named(auxiliary).is_some()
    {
        return Err(invalid(
            "engine.coulomb",
            format!(
                "the split build over the generated auxiliary set engine.auxiliary = \
                 {auxiliary:?} was not measured; name a vendored Coulomb-fitting set"
            ),
        ));
    }
    Ok(split)
}

/// The two levels of an RI-J + COSX job: the iterations', and the final
/// one when there is a final step. A named schedule stands for both; an
/// empty block is the first named schedule.
fn rijcosx_levels(
    block: &qemicore_common::schema::job::CosxSpec,
) -> Result<(cosx::GridLevel, Option<cosx::GridLevel>)> {
    let (iterations, last) = match (
        block.schedule.as_deref(),
        block.iterations,
        block.final_level,
    ) {
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
            return Err(invalid(
                "engine.cosx.schedule",
                "a named schedule beside engine.cosx.iterations or engine.cosx.final: the name \
                 stands for the two levels. Name the schedule, or spell the levels out"
                    .into(),
            ));
        }
        (Some(name), None, None) => {
            let (_, first, second) = COSX_SCHEDULES
                .iter()
                .find(|(spelling, _, _)| *spelling == name)
                .ok_or_else(|| {
                    invalid(
                        "engine.cosx.schedule",
                        format!(
                            "expected one of {}; got {name:?}. Any other pair of levels is \
                             spelled out as engine.cosx.iterations and engine.cosx.final",
                            COSX_SCHEDULES.map(|(spelling, _, _)| spelling).join(", ")
                        ),
                    )
                })?;
            (
                level("engine.cosx.schedule", u32::from(*first))?,
                Some(level("engine.cosx.schedule", u32::from(*second))?),
            )
        }
        (None, None, None) => {
            let (_, first, second) = COSX_SCHEDULES[0];
            (
                level("engine.cosx.schedule", u32::from(first))?,
                Some(level("engine.cosx.schedule", u32::from(second))?),
            )
        }
        (None, None, Some(_)) => {
            return Err(invalid(
                "engine.cosx.iterations",
                "engine.cosx.final without the level the iterations run on; name both, or a \
                 schedule"
                    .into(),
            ));
        }
        (None, Some(first), second) => (
            level("engine.cosx.iterations", first)?,
            second
                .map(|number| level("engine.cosx.final", number))
                .transpose()?,
        ),
    };
    if let Some(last) = last
        && last <= iterations
    {
        return Err(invalid(
            "engine.cosx.final",
            format!(
                "the final level ({}) is not finer than the iteration level ({}): the reported \
                 energy is evaluated on a larger grid than the iterations ran on. Name a finer \
                 level, or drop the member to report the iteration grid's energy",
                last.number(),
                iterations.number()
            ),
        ));
    }
    Ok((iterations, last))
}

/// The route of an RI-J + COSX job: what the document alone decides, each
/// refusal under the member that causes it.
fn rijcosx_controls(spec: &JobSpec, name: &str) -> Result<Route> {
    let engine = &spec.engine;
    let field = "engine.cosx";
    if name != SEMINUMERICAL {
        return Err(invalid(
            "engine.exchange",
            format!(
                "expected \"{SEMINUMERICAL}\", or the field absent for the Fock build's own \
                 exchange; got {name:?}"
            ),
        ));
    }
    let block = engine
        .cosx
        .as_ref()
        .ok_or_else(|| misrouted("an RI-J + COSX job was resolved without its block"))?;
    for (member, set) in [
        ("engine.exchange_grid", engine.exchange_grid.is_some()),
        ("engine.exchange_fitting", engine.exchange_fitting.is_some()),
        (
            "engine.exchange_grid_check",
            engine.exchange_grid_check.is_some(),
        ),
    ] {
        if set {
            return Err(invalid(
                member,
                "a control of the seminumerical route that runs without engine.cosx, beside the \
                 block: the RI-J + COSX route names its levels in the block \
                 (engine.cosx.iterations, engine.cosx.final), is overlap-fitted, and measures \
                 its own grid step. Drop the member, or drop engine.cosx"
                    .into(),
            ));
        }
    }
    if let Some(member) =
        crate::mp2_variants::outside_single_point(spec, &RIJCOSX_METHOD, &RIJCOSX_ENGINE)?
    {
        return Err(refuse(
            format!("{field} on a job with {member}"),
            RIJCOSX_HINT,
        ));
    }
    let split = rijcosx_coulomb(spec)?;
    let kernel = match block.kernel.as_deref() {
        None => CosxKernel::Batched,
        Some(name) if name == COSX_KERNELS[0] => CosxKernel::Batched,
        Some(name) if name == COSX_KERNELS[1] => CosxKernel::PerPoint,
        Some(name) => {
            return Err(invalid(
                "engine.cosx.kernel",
                format!(
                    "expected \"{}\" or \"{}\"; got {name:?}",
                    COSX_KERNELS[0], COSX_KERNELS[1]
                ),
            ));
        }
    };
    let (iterations, last) = rijcosx_levels(block)?;
    Ok(Route::Rijcosx {
        kernel,
        iterations,
        last,
        split,
    })
}

/// The route of a density-screened job.
fn screening_controls(spec: &JobSpec, name: &str) -> Result<Route> {
    let engine = &spec.engine;
    if name != DENSITY {
        return Err(invalid(
            "engine.screening",
            format!(
                "expected \"{DENSITY}\", or the field absent for the direct build's own \
                 screening; got {name:?}"
            ),
        ));
    }
    let threshold = engine.screening_threshold.unwrap_or(DEFAULT_THRESHOLD);
    if !(threshold.is_finite() && threshold > 0.0) {
        return Err(invalid(
            "engine.screening_threshold",
            format!("expected a positive finite threshold in Hartree; got {threshold:e}"),
        ));
    }
    Ok(Route::Screened { threshold })
}

/// A control of one of these routes on a job that does not take the route.
fn refuse_orphans(spec: &JobSpec) -> Result<()> {
    let engine = &spec.engine;
    if engine.exchange.is_none() {
        for (field, set) in [
            ("engine.exchange_grid", engine.exchange_grid.is_some()),
            ("engine.exchange_fitting", engine.exchange_fitting.is_some()),
            (
                "engine.exchange_grid_check",
                engine.exchange_grid_check.is_some(),
            ),
        ] {
            if set {
                return Err(invalid(
                    field,
                    format!(
                        "a control of seminumerical exchange, which this job does not ask for; \
                         a setting accepted and discarded is not offered. Set engine.exchange \
                         = \"{SEMINUMERICAL}\", or drop it"
                    ),
                ));
            }
        }
    }
    if engine.exchange.is_none() && engine.cosx.is_some() {
        return Err(invalid(
            "engine.cosx",
            format!(
                "the block of the RI-J + COSX route, which runs beside seminumerical exchange; \
                 this job does not ask for it. Set engine.exchange = \"{SEMINUMERICAL}\", or \
                 drop the block"
            ),
        ));
    }
    if engine.screening.is_none() && engine.screening_threshold.is_some() {
        return Err(invalid(
            "engine.screening_threshold",
            format!(
                "the threshold of density-weighted screening, which this job does not ask for. \
                 Set engine.screening = \"{DENSITY}\", or drop it"
            ),
        ));
    }
    if spec.method.range_separated.is_some() && !named(spec).is_some_and(Named::is_range_separated)
    {
        return Err(invalid(
            "method.range_separated",
            format!(
                "the block records the parameters of a range-separated hybrid and names the \
                 grid of its nonlocal term; method.functional is {:?}, which is not one. Drop \
                 the block, or name {WB97M_V}, {WB97X_V} or {WB97X_D4}",
                spec.method.functional
            ),
        ));
    }
    if spec.method.nonlocal_correlation.is_some() && named(spec) != Some(Named::B97mV) {
        return Err(invalid(
            "method.nonlocal_correlation",
            format!(
                "the block records the VV10 parameters of a functional with nonlocal \
                 correlation and no range separation and names the grid of that term; \
                 method.functional is {:?}, which is not one (a range-separated hybrid \
                 records its own in method.range_separated). Drop the block, or name {B97M_V}",
                spec.method.functional
            ),
        ));
    }
    Ok(())
}

/// The door every request goes through before it is routed.
///
/// A job that names neither functional and neither engine control passes
/// untouched unless it carries a member only such a job may. One that does is
/// refused here for everything this build does not compute with it, so the
/// refusal names the functional or the control whichever route the rest of
/// the request would otherwise have taken.
///
/// # Errors
/// [`QError::Unsupported`] naming the functional or the control and the part
/// of the request that cannot be combined with it, and
/// [`QError::InvalidInput`] naming the field for a control with no route to
/// read it, an unknown spelling and a value out of range.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    refuse_orphans(spec)?;
    let functional = named(spec);
    let engine = &spec.engine;
    let (seminumerical, screened) = (engine.exchange.is_some(), engine.screening.is_some());
    let split = engine.coulomb.is_some();
    if functional.is_none() && !seminumerical && !screened && !split {
        return Ok(());
    }
    // SCAN on a plane-wave cell job is the plane-wave door's to admit and
    // the plane-wave engine's to run; nothing here applies to it.
    if functional == Some(Named::Scan)
        && !seminumerical
        && !screened
        && !split
        && crate::periodic::plane_wave::requested(spec)
    {
        return Ok(());
    }
    let meta = functional.filter(|named| named.is_meta_gga());
    // The RI-J + COSX route takes the split build as its Coulomb half; every
    // other job with `engine.coulomb` is the pure-functional route.
    let rijcosx = seminumerical && engine.cosx.is_some();
    if split && !rijcosx {
        refuse_split_combinations(spec, functional, seminumerical, screened)?;
    }
    if rijcosx && let Some(hybrid) = functional.filter(|named| named.is_energy_only()) {
        return Err(refuse(
            format!("the {} functional with engine.cosx", hybrid.label()),
            "a range-separated hybrid and a functional with nonlocal correlation run on routes \
             of their own, which take no seminumerical exchange. Drop engine.exchange and \
             engine.cosx",
        ));
    }
    controls(spec)?;
    let own_route = functional.filter(|named| named.is_energy_only());
    let supplied = own_route.is_some() || seminumerical || screened || split;
    let subject = if rijcosx {
        "the RI-J + COSX route (engine.cosx)".to_owned()
    } else if split {
        format!("the split Coulomb build (engine.coulomb = \"{SPLIT}\")")
    } else if let Some(own) = own_route {
        format!("the {} functional", own.label())
    } else if seminumerical {
        format!("seminumerical exchange (engine.exchange = \"{SEMINUMERICAL}\")")
    } else if screened {
        format!("density-weighted screening (engine.screening = \"{DENSITY}\")")
    } else {
        format!("the {} functional", meta.map_or(SCAN, Named::label))
    };
    refuse_combinations(spec, functional, seminumerical, screened)?;
    refuse_other_hamiltonians(spec, &subject, supplied)?;
    // A meta-GGA with a quadrature floor is an ordinary exchange-correlation
    // term: the restricted open-shell driver takes it as it takes PBE.
    // B97M-D4 carries a dispersion correction, which no restricted
    // open-shell energy takes ([`crate::dispersion`]).
    let restricted_open = meta.is_some_and(|named| named != Named::B97mD4) && !supplied;
    refuse_other_methods(spec, &subject, restricted_open)?;
    refuse_other_properties(spec, functional, &subject, supplied)?;
    if supplied {
        refuse_other_integrals(spec, functional, seminumerical, screened)?;
        refuse_analyses(spec, &subject)?;
    }
    Ok(())
}

/// What the split Coulomb build is not combined with: another of these
/// routes, a functional with a route or a floor of its own, Hartree–Fock
/// and every functional with exact exchange — the build has no exchange.
/// Each under `engine.coulomb`.
fn refuse_split_combinations(
    spec: &JobSpec,
    functional: Option<Named>,
    seminumerical: bool,
    screened: bool,
) -> Result<()> {
    let refuse_field = |message: String| Err(invalid("engine.coulomb", message));
    if seminumerical || screened {
        let other = if seminumerical {
            "engine.exchange"
        } else {
            "engine.screening"
        };
        return refuse_field(format!(
            "the split Coulomb build together with {other}: seminumerical exchange builds an \
             exchange matrix this route has no functional for, and density-weighted screening \
             is of the integral-direct build; the combinations were not run. Drop one"
        ));
    }
    if let Some(named) = functional {
        return refuse_field(format!(
            "the split Coulomb build with the {} functional, which has a quadrature floor or a \
             route of its own: the combination was not measured. Name a GGA or local functional \
             without exact exchange, or drop engine.coulomb",
            named.label()
        ));
    }
    if spec.method.xc.is_none() && spec.method.functional.is_empty() {
        return refuse_field(
            "the split Coulomb build on a Hartree-Fock job: it builds the Coulomb matrix alone, \
             and Hartree-Fock needs the exchange matrix. It is offered for Kohn-Sham functionals \
             without exact exchange; drop engine.coulomb, or name one (method.functional)"
                .into(),
        );
    }
    // The molecular table says what kind of functional the job names; a name
    // it does not know is refused by the resolver in its own words.
    let Ok(Some((label, chosen))) = crate::execute::select_functional(spec, &mut Vec::new()) else {
        return Ok(());
    };
    if chosen.range_separation().is_some() || chosen.exact_exchange() != 0.0 {
        return refuse_field(format!(
            "the split Coulomb build with the functional {label}, which keeps exact exchange \
             (fraction {}): the build has no exchange matrix. Name a functional without exact \
             exchange, or drop engine.coulomb for the stored tensor, which builds both",
            chosen.exact_exchange()
        ));
    }
    if chosen.needs_kinetic() || chosen.nonlocal_correlation().is_some() {
        return refuse_field(format!(
            "the split Coulomb build with the functional {label}: a meta-GGA or a functional \
             with nonlocal correlation was not run on this route. Name a GGA or local \
             functional without exact exchange, or drop engine.coulomb"
        ));
    }
    Ok(())
}

/// Two of the routes at once, and an exchange build with no exchange.
fn refuse_combinations(
    spec: &JobSpec,
    functional: Option<Named>,
    seminumerical: bool,
    screened: bool,
) -> Result<()> {
    if let Some(hybrid) = functional.filter(|named| named.is_range_separated())
        && (seminumerical || screened)
    {
        let field = if seminumerical {
            "engine.exchange"
        } else {
            "engine.screening"
        };
        return Err(refuse(
            format!("the {} functional with {field}", hybrid.label()),
            "the range-separated exchange is built from two operators' integrals, dense or \
             integral-direct with their own Schwarz screening; no seminumerical or \
             density-screened build of the attenuated operator exists. Drop the field",
        ));
    }
    if seminumerical && screened {
        return Err(refuse(
            "engine.exchange together with engine.screening".into(),
            "density-weighted screening is of the integral-direct build of both the Coulomb and \
             the exchange matrix, and seminumerical exchange replaces that exchange with a \
             grid build beside a Coulomb provider of its own; the two are not composed in this \
             build. Drop one",
        ));
    }
    if !(seminumerical || screened) {
        return Ok(());
    }
    let field = if seminumerical {
        "engine.exchange"
    } else {
        "engine.screening"
    };
    if spec.method.xc.is_none() && spec.method.functional.is_empty() {
        return Ok(());
    }
    // The molecular table says what kind of functional the job names; a name
    // it does not know is refused by the resolver in its own words.
    let Ok(Some((label, chosen))) = crate::execute::select_functional(spec, &mut Vec::new()) else {
        return Ok(());
    };
    if chosen.needs_kinetic() {
        return Err(refuse(
            format!("{field} with the meta-GGA functional {label}"),
            "a functional of the kinetic-energy density has not been run on a supplied \
             two-electron interaction in this build, and a combination that was never \
             measured is not offered. Drop the field, or name a functional without one",
        ));
    }
    if seminumerical && chosen.range_separation().is_none() && chosen.exact_exchange() == 0.0 {
        return Err(refuse(
            format!("seminumerical exchange with the pure functional {label}"),
            "a functional with no exact exchange builds no exchange matrix, so there is nothing \
             for the seminumerical build to do. Drop engine.exchange; engine.fock = \"df\" \
             alone is the fitted Coulomb build",
        ));
    }
    Ok(())
}

/// A cell, a retained interaction, an effective core potential, an X2C
/// Hamiltonian or an environment.
fn refuse_other_hamiltonians(spec: &JobSpec, subject: &str, supplied: bool) -> Result<()> {
    const HINT: &str = "it is offered for an isolated molecule in the all-electron, \
        non-relativistic, point-nucleus Hamiltonian in the gas phase, which is what its \
        validation covers. Drop it, or run the job on the ordinary molecular route";
    let other = if crate::periodic::requested(spec) {
        Some("a periodic cell job")
    } else if crate::interaction::requested(spec) {
        Some("a retained interaction (engine.interaction)")
    } else if crate::ecp::requested(spec) || spec.method.ecp.is_some() {
        Some("an effective core potential (an ECP method or method.ecp)")
    } else if crate::x2c::requested(spec) || spec.method.nuclei.is_some() {
        Some("an X2C Hamiltonian or an explicit nuclear model")
    } else if !spec.method.solvent.is_empty()
        || spec.method.dielectric.is_some()
        || spec.method.cavity.is_some()
    {
        Some("a solvent model (method.solvent, dielectric or cavity)")
    } else if spec.embedding.is_some() {
        Some("external point charges (embedding)")
    } else {
        None
    };
    match other {
        Some(other) => Err(refuse(format!("{subject} with {other}"), HINT)),
        None if supplied && spec.method.basis.contains('[') => Err(refuse(
            format!("{subject} with a basis-set ladder ({})", spec.method.basis),
            "the ladder's lower rungs run through the native Fock build, so they would not be \
             the calculation the largest rung is; name one basis set",
        )),
        None => Ok(()),
    }
}

/// Anything but a Hartree–Fock or Kohn–Sham determinant the route can run.
/// `restricted_open` says whether the route is the ordinary
/// exchange-correlation term, which the restricted open-shell driver takes
/// ([`crate::roks`]).
fn refuse_other_methods(spec: &JobSpec, subject: &str, restricted_open: bool) -> Result<()> {
    let method = spec.method.method.to_ascii_uppercase();
    if matches!(method.as_str(), "HF" | "RHF" | "UHF") {
        return Ok(());
    }
    if method == "ROHF" && restricted_open {
        return Ok(());
    }
    if method == "ROHF" {
        return Err(refuse(
            format!("{subject} on a restricted open-shell reference (method.method = \"ROHF\")"),
            "these routes carry no restricted open-shell reference: restricted open-shell \
             Kohn-Sham runs for the functionals of the ordinary exchange-correlation term \
             (SVWN, PBE, PBE0, B3LYP, BLYP, and the meta-GGAs SCAN, r2SCAN and its \
             hybrids). Run the open shell as UHF",
        ));
    }
    Err(refuse(
        format!("{subject} with method.method = {:?}", spec.method.method),
        "it is a statement about a Hartree-Fock or Kohn-Sham self-consistent field: \
         method.method = \"HF\", \"RHF\" or \"UHF\". The correlated methods read the dense \
         integrals or their own factors, on a Hartree-Fock reference",
    ))
}

/// B97M-D4's positive list: the energy, its analytic gradient and an
/// optimisation on it, which is what its validation covers.
fn refuse_b97m_d4_properties(functional: Option<Named>, prop: &str, subject: &str) -> Result<()> {
    if functional == Some(Named::B97mD4) && !B97M_D4_PROPERTIES.contains(&prop) {
        return Err(refuse(
            format!("task.prop = {prop:?} with {subject}"),
            "B97M-D4 is offered for energies, analytic nuclear gradients and optimisations on \
             them, which is what its validation covers: a Hessian by central differences of \
             its gradients was never measured for it, and it has no response kernel, so \
             frequencies, saddle searches, reaction paths, polarizabilities and excited \
             states are refused by name. Request one of the three, or name a functional that \
             has a kernel (PBE, PBE0, B3LYP)",
        ));
    }
    Ok(())
}

/// The properties a route does not compute.
fn refuse_other_properties(
    spec: &JobSpec,
    functional: Option<Named>,
    subject: &str,
    supplied: bool,
) -> Result<()> {
    let prop = spec.task.prop.as_str();
    for (field, value) in [
        ("task.target", spec.task.target.as_deref()),
        ("task.budget", spec.task.budget.as_deref()),
    ] {
        if let Some(value) = value {
            return Err(refuse(
                format!("{field} = {value:?} with {subject}"),
                "the accuracy contract chooses among levels it has an error model for, and has \
                 none for this one. Drop task.target and task.budget to run the level as pinned",
            ));
        }
    }
    if supplied {
        if prop == "energy" {
            return Ok(());
        }
        return Err(refuse(
            format!("task.prop = {prop:?} with {subject}"),
            "only task.prop = \"energy\" is offered: the converged state is not one an \
             analytic gradient, a Hessian or a response property may differentiate — the \
             interaction it ran on has no derivative integrals here — and a finite-difference \
             driver would rebuild it through the native Fock build, which is another \
             calculation. Request the energy, or drop the field for the native route",
        ));
    }
    let meta = functional.filter(|named| named.is_meta_gga());
    refuse_b97m_d4_properties(functional, prop, subject)?;
    if meta.is_some()
        && !matches!(
            prop,
            "energy" | "gradient" | "optimize" | "frequencies" | "saddle" | "irc"
        )
    {
        return Err(refuse(
            format!("task.prop = {prop:?} with {subject}"),
            "SCAN and the r2SCAN family are offered for energies, nuclear gradients, \
             optimisations, and — through a \
             Hessian formed by central differences of its analytic gradients — frequencies, \
             saddle searches and reaction paths. It has no response kernel in this build, so \
             anharmonic analyses (finite differences of a numerical Hessian), analytic IR and \
             Raman intensities, polarizabilities, hyperpolarizabilities and excited states are \
             refused by name, and the workflows built on them with them. Request one of the \
             six, or name a functional that has a kernel (PBE, PBE0, B3LYP)",
        ));
    }
    if meta.is_some() && matches!(prop, "frequencies" | "saddle" | "irc") {
        let open_shell = spec.mol.mult != 1 || spec.method.method.eq_ignore_ascii_case("UHF");
        if open_shell {
            return Err(refuse(
                format!("task.prop = {prop:?} with {subject} on an unrestricted reference"),
                "the Hessian is central differences of the analytic gradient, which is offered \
                 for SCAN on a restricted closed shell: there it equals central differences of \
                 the energy to 1.4e-7 Ha/bohr on water, while on an open shell the quadrature's \
                 rotational residual is two orders larger (1.1e-4 Ha/bohr across the bond of \
                 the OH radical) and the differenced Hessian would carry it. Run the open shell \
                 with a functional that has a kernel (PBE, PBE0, B3LYP), or the closed-shell \
                 SCAN job",
            ));
        }
        let engine = &spec.engine;
        let analytic = |route: Option<&str>| route == Some("analytic");
        let asked = if analytic(engine.hessian_response.as_deref()) {
            Some("an analytic Hessian (engine.hessian_response = \"analytic\")")
        } else if analytic(engine.ir_response.as_deref()) {
            Some("analytic IR intensities (engine.ir_response = \"analytic\")")
        } else if engine.raman_step.is_some()
            || engine.raman_field.is_some()
            || engine.raman_intensity.is_some()
        {
            Some("Raman activities (engine.raman_*)")
        } else {
            None
        };
        if let Some(asked) = asked {
            return Err(refuse(
                format!("{asked} with {subject}"),
                "each needs the functional's response kernel (its second derivative), which \
                 SCAN does not have here. The frequencies run from a Hessian of central \
                 differences of analytic gradients; drop the field, or ask for IR intensities \
                 by finite differences of the dipole (engine.ir_response = \
                 \"finite-difference\" with engine.ir_step)",
            ));
        }
    }
    if meta.is_some() && spec.engine.response.is_some() {
        return Err(refuse(
            format!("engine.response with {subject}"),
            "a response route is a control of a property SCAN has no kernel for. Drop it",
        ));
    }
    Ok(())
}

/// The integral representations a supplied-interaction route does not run
/// on.
fn refuse_other_integrals(
    spec: &JobSpec,
    functional: Option<Named>,
    seminumerical: bool,
    screened: bool,
) -> Result<()> {
    let engine = &spec.engine;
    let fock = engine.fock.as_deref();
    if let Some(hybrid) = functional.filter(|named| named.is_range_separated())
        && fock == Some("df")
    {
        return Err(refuse(
            format!(
                "the {} functional with engine.fock = \"df\"",
                hybrid.label()
            ),
            "the range-separated exchange needs the Coulomb and the attenuated operator's \
             integrals, and no density-fitted form of the second exists here. Set engine.fock \
             to \"dense\" or \"direct\", or leave it unset",
        ));
    }
    if screened && fock != Some("direct") {
        return Err(refuse(
            format!(
                "density-weighted screening (engine.screening = \"{DENSITY}\") with engine.fock \
                 {}",
                fock.map_or_else(|| "unset".to_owned(), |name| format!("= {name:?}"))
            ),
            "the screening is of the integral-direct build: the dense array and a fit evaluate \
             no quartet for it to skip. Set engine.fock = \"direct\"",
        ));
    }
    for (field, set) in [
        (
            "engine.cholesky_threshold",
            engine.cholesky_threshold.is_some(),
        ),
        (
            "engine.auxiliary_correlation",
            engine.auxiliary_correlation.is_some(),
        ),
    ] {
        if set {
            let what = if seminumerical {
                "seminumerical exchange"
            } else if screened {
                "density-weighted screening"
            } else if engine.coulomb.is_some() {
                "the split Coulomb build"
            } else {
                functional.map_or(WB97M_V, Named::label)
            };
            return Err(refuse(
                format!("{field} with {what}"),
                "a factorisation of the integrals belongs to a correlated method or a resource \
                 estimate, neither of which runs on this route. Drop it",
            ));
        }
    }
    Ok(())
}

/// What a job can ask for of the converged state that these routes do not
/// run: the analyses that rebuild or differentiate it, or read more of it
/// than its density and orbitals.
///
/// The density analyses and exports — bond orders, every charge scheme
/// (Hirshfeld, CM5, Hirshfeld-I, Becke, Bader, the potential fits and RESP),
/// multipoles, cubes, molden and the formatted checkpoint — read only the
/// converged density matrix and orbitals in the job's own basis, and run on
/// these routes through the same code as on the native one. A RESP ensemble
/// converges further geometries through the native Fock build, which would
/// not be this route's calculation, so it stays refused with the rest.
fn refuse_analyses(spec: &JobSpec, subject: &str) -> Result<()> {
    let task = &spec.task;
    let asked = [
        ("task.counterpoise", task.counterpoise.is_some()),
        ("task.split_calibration", task.split_calibration.is_some()),
        ("task.active_space", task.active_space.is_some()),
        ("task.encoding", task.encoding.is_some()),
        ("task.spectral", task.spectral.is_some()),
        ("task.sparsity", task.sparsity.is_some()),
        ("task.dynamics", task.dynamics.is_some()),
        ("task.localize", task.localize.is_some()),
        ("task.irreps", task.irreps),
        ("task.resp_ensemble", task.resp_ensemble.is_some()),
    ];
    match asked.iter().find(|(_, set)| *set) {
        None => Ok(()),
        Some((field, _)) => Err(refuse(
            format!("{field} with {subject}"),
            "this route runs the density analyses and exports of the converged state (bond \
             orders, charges, multipoles, cubes, molden, fchk) and nothing that rebuilds it at \
             other geometries, adds a calculation beside it or analyses its orbitals \
             further: those have not been run on its state in this build. Request it on a \
             job without the field",
        )),
    }
}

/// Settle what depends on the route before the engine block is written:
/// the grid of a functional with a floor, and the Fock build of a
/// range-separated hybrid.
///
/// Returns the grid the job runs on.
///
/// # Errors
/// [`QError::InvalidInput`] naming `engine.grid` for a grid the job named
/// below the functional's floor, with the floor and the spelling that
/// reaches it.
pub(crate) fn settle(
    spec: &JobSpec,
    scf: &mut ScfSettings,
    grid: Option<GridSettings>,
) -> Result<Option<GridSettings>> {
    if spec.engine.coulomb.is_some() {
        // The split build has no response contractions, so the route runs
        // on DIIS alone; written into the engine block like every resolved
        // control, so the run id records the iteration that ran. A job that
        // names another mode is refused by `split_controls`.
        scf.second_order.mode = SecondOrderMode::Off;
    }
    if spec.engine.cosx.is_some() && spec.engine.fock.is_none() {
        // The route's Coulomb half is the fit: an absent `engine.fock`
        // resolves to it at any size and is written back, so the run id
        // records the build that ran. Another build named beside the block
        // is refused by `rijcosx_controls`.
        scf.fock = FockBuild::DensityFitted {
            auxiliary: qemicore_basis::library::canonical_name(
                qemicore_scf::driver::DEFAULT_AUXILIARY,
            )?,
        };
    }
    if let (true, Some(resolved)) = (crate::grid_scheme::requested(spec), grid) {
        // A degree no Lebedev rule integrates, under the grid's own field.
        resolved
            .max_points_under(qemicore_dft::grid::GridScheme::Lebedev, 1)
            .map_err(|error| match error {
                QError::InvalidInput { message, .. } => invalid("engine.grid", message),
                other => other,
            })?;
    }
    let Some(functional) = named(spec) else {
        return Ok(grid);
    };
    if functional.is_range_separated()
        && spec.engine.fock.is_none()
        && matches!(scf.fock, FockBuild::DensityFitted { .. })
    {
        // The default becomes a fit above the size where the array stops
        // being sensible; a range-separated hybrid has no fitted form, so its
        // default there is the integral-direct build.
        scf.fock = FockBuild::Direct;
    }
    // The floor is a measured property of the functional and the rules
    // together: on the Lebedev scheme it is the functional's own statement
    // there (`engine.grid_scheme`, whose door admitted the functional).
    let scheme = crate::grid_scheme::scheme(spec)?;
    let Some((radial, angular_degree)) =
        crate::grid_scheme::floor(functional.functional().as_ref(), scheme)
    else {
        return Ok(grid);
    };
    let label = functional.label();
    let on_scheme = if scheme == qemicore_dft::grid::GridScheme::Lebedev {
        " on the Lebedev grid scheme"
    } else {
        ""
    };
    let Some(resolved) = grid else {
        return Ok(grid);
    };
    let Some(requested) = spec.engine.grid.as_ref() else {
        // No grid was named: the floor, raised to the default wherever the
        // default is finer, and written back like every resolved default.
        return Ok(Some(GridSettings {
            radial: resolved.radial.max(radial),
            angular_degree: resolved.angular_degree.max(angular_degree),
            prune: resolved.prune,
        }));
    };
    if resolved.radial >= radial && resolved.angular_degree >= angular_degree {
        return Ok(grid);
    }
    // Whether any named level reaches this floor: none reaches SCAN's or
    // the r²SCAN family's; the finest reaches B97M's.
    let fine = GridSettings::fine();
    let reach = if fine.radial >= radial && fine.angular_degree >= angular_degree {
        "the named level \"fine\" reaches the floor"
    } else {
        "no named level reaches the floor"
    };
    let named_level = requested
        .preset
        .as_deref()
        .map_or_else(String::new, |preset| {
            format!(
                " The named level {preset:?} is {} radial shells at degree {}; {reach}.",
                resolved.radial, resolved.angular_degree
            )
        });
    Err(invalid(
        "engine.grid",
        format!(
            "{label} is integrated{on_scheme} on at least {radial} radial shells per atom at \
             angular degree {angular_degree}: below that its leading error is the quadrature, and the \
             functional's own integrator refuses. The grid asked for is {} shells at degree \
             {}.{named_level} Set engine.grid = {{\"radial\": {radial}, \"angular_degree\": \
             {angular_degree}}} or finer, or drop engine.grid for that floor",
            resolved.radial, resolved.angular_degree
        ),
    ))
}

/// Write the route's resolved controls into the canonical document, after
/// the engine block was written: the functional's canonical spelling, the
/// parameters of a range-separated hybrid or of B97M-V with the nonlocal
/// grid, and the controls of
/// seminumerical exchange or density-weighted screening. A no-op for every
/// job that names none of them, whose identity is what it was.
///
/// # Errors
/// As [`controls`].
pub(crate) fn write_back(spec: &JobSpec, canonical: &mut JobSpec) -> Result<()> {
    if let Some(functional) = named(spec) {
        functional
            .label()
            .clone_into(&mut canonical.method.functional);
    }
    match controls(spec)? {
        None => {}
        Some(Route::RangeSeparated {
            functional,
            nonlocal_grid,
        }) => {
            let functional = functional.functional();
            let split = functional.range_separation();
            let nonlocal = functional.nonlocal_correlation();
            canonical.method.range_separated = Some(RangeSeparatedSpec {
                omega: split.map(|s| s.omega),
                short_range_exchange: split.map(|s| s.short_range),
                long_range_exchange: split.map(|s| s.long_range),
                vv10_b: nonlocal.map(|n| n.b),
                vv10_c: nonlocal.map(|n| n.c),
                // A functional with no nonlocal term has no grid for one.
                nonlocal_grid: nonlocal.map(|_| grid_spec(nonlocal_grid)),
            });
        }
        Some(Route::Nonlocal { nonlocal_grid }) => {
            canonical.method.nonlocal_correlation = Some(NonlocalCorrelationSpec {
                vv10_b: Some(b97m_v::VV10_B),
                vv10_c: Some(b97m_v::VV10_C),
                grid: Some(grid_spec(nonlocal_grid)),
            });
        }
        Some(Route::Seminumerical {
            level,
            fitting,
            check,
        }) => {
            let engine = &mut canonical.engine;
            engine.exchange = Some(SEMINUMERICAL.to_owned());
            engine.exchange_grid = Some(u32::from(level.number()));
            engine.exchange_fitting = Some(fitting_name(fitting).to_owned());
            engine.exchange_grid_check = Some(u32::from(check.number()));
        }
        Some(Route::Rijcosx {
            kernel,
            iterations,
            last,
            split,
        }) => {
            let engine = &mut canonical.engine;
            engine.exchange = Some(SEMINUMERICAL.to_owned());
            // A named schedule and the two levels it stands for are one job.
            engine.cosx = Some(qemicore_common::schema::job::CosxSpec {
                kernel: Some(kernel.name().to_owned()),
                schedule: None,
                iterations: Some(u32::from(iterations.number())),
                final_level: last.map(|level| u32::from(level.number())),
            });
            engine.coulomb = split.then(|| SPLIT.to_owned());
        }
        Some(Route::Screened { threshold }) => {
            canonical.engine.screening = Some(DENSITY.to_owned());
            canonical.engine.screening_threshold = Some(threshold);
        }
        Some(Route::SplitCoulomb) => {
            canonical.engine.coulomb = Some(SPLIT.to_owned());
        }
    }
    Ok(())
}

fn fitting_name(fitting: cosx::Fitting) -> &'static str {
    FITTINGS
        .iter()
        .find(|(_, candidate)| *candidate == fitting)
        .map_or("overlap", |(name, _)| name)
}

fn second_order_name(mode: SecondOrderMode) -> &'static str {
    match mode {
        SecondOrderMode::Off => "off",
        SecondOrderMode::OnStall => "on-stall",
        SecondOrderMode::Always => "always",
    }
}

/// The record of a quadrature for a result.
pub(crate) fn quadrature(
    grid: GridSettings,
    points: Option<usize>,
    floor: Option<(usize, u32)>,
) -> QuadratureGrid {
    QuadratureGrid {
        radial: grid.radial,
        angular_degree: grid.angular_degree,
        prune: grid.prune,
        points,
        floor,
        scheme: None,
        lebedev_rule_points: None,
        product_rule_points: None,
        light_element_radial: None,
    }
}

/// The converged density of a supplied-interaction run.
pub(crate) enum Densities {
    /// The total density of a closed shell.
    Restricted(Matrix<f64>),
    /// The two spin densities.
    Unrestricted {
        /// The α density.
        alpha: Matrix<f64>,
        /// The β density.
        beta: Matrix<f64>,
    },
}

/// What a supplied-interaction run produced, in the shapes the result
/// assembly reads.
pub(crate) struct Converged {
    /// Total energy, nuclear repulsion included.
    pub(crate) energy_total: f64,
    /// Nuclear repulsion.
    pub(crate) energy_nuclear: f64,
    /// SCF iterations.
    pub(crate) iterations: u32,
    /// Final residual.
    pub(crate) residual: f64,
    /// Highest occupied orbital energy.
    pub(crate) homo: Option<f64>,
    /// Lowest unoccupied orbital energy.
    pub(crate) lumo: Option<f64>,
    /// `⟨S²⟩` and its exact value, for an unrestricted state.
    pub(crate) spin: Option<(f64, f64)>,
    /// The route's own error terms and omissions, unchanged.
    pub(crate) budget: Budget,
    /// What the stability analysis computed, when the route ran one.
    pub(crate) stability: Option<qemicore_scf::stability::Report>,
    /// The fit of the Coulomb matrix, for a RIJCOSX job.
    pub(crate) fitting: Option<FittingInfo>,
    /// The converged density, for the populations and density analyses.
    pub(crate) densities: Densities,
    /// The converged orbitals, for the orbital exports: one set for a closed
    /// shell, the α and β sets of an unrestricted determinant.
    pub(crate) orbitals: Vec<OrbitalSet>,
    /// The route's record for the result.
    pub(crate) info: MeanFieldInfo,
}

/// One converged orbital set of a supplied-interaction run, in the job's
/// basis: metric-orthonormal columns, occupied block first.
pub(crate) struct OrbitalSet {
    /// `"Alpha"` or `"Beta"`, the label the writers take.
    pub(crate) spin: &'static str,
    /// The coefficient columns.
    pub(crate) coefficients: Matrix<f64>,
    /// Orbital energies, in Hartree, in column order.
    pub(crate) energies: Vec<f64>,
    /// Occupied columns.
    pub(crate) occupied: usize,
    /// Electrons per occupied column: 2 for a closed shell, 1 per spin set.
    pub(crate) occupation: f64,
}

/// The state of either reference, read alike.
enum State {
    Restricted(finite_basis::RhfResult),
    Unrestricted(finite_basis::UhfResult),
}

impl State {
    fn converged(
        self,
        budget: Budget,
        fitting: Option<FittingInfo>,
        info: MeanFieldInfo,
    ) -> Converged {
        match self {
            Self::Restricted(r) => Converged {
                energy_total: r.energy_total,
                energy_nuclear: r.energy_constant,
                iterations: r.iterations,
                residual: r.residual,
                homo: r
                    .n_occupied
                    .checked_sub(1)
                    .and_then(|i| r.orbital_energies.get(i))
                    .copied(),
                lumo: r.orbital_energies.get(r.n_occupied).copied(),
                spin: None,
                budget,
                stability: r.stability,
                fitting,
                densities: Densities::Restricted(r.density),
                orbitals: vec![OrbitalSet {
                    spin: "Alpha",
                    coefficients: r.coefficients,
                    energies: r.orbital_energies,
                    occupied: r.n_occupied,
                    occupation: 2.0,
                }],
                info,
            },
            Self::Unrestricted(r) => Converged {
                energy_total: r.energy_total,
                energy_nuclear: r.energy_constant,
                iterations: r.iterations,
                residual: r.residual,
                homo: match (r.alpha.homo(), r.beta.homo()) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                },
                lumo: match (r.alpha.lumo(), r.beta.lumo()) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                },
                spin: Some((r.s_squared, r.s_squared_exact)),
                budget,
                stability: r.stability,
                fitting,
                densities: Densities::Unrestricted {
                    alpha: r.alpha.density,
                    beta: r.beta.density,
                },
                orbitals: [
                    (
                        "Alpha",
                        r.alpha.coefficients,
                        r.alpha.orbital_energies,
                        r.alpha.n_occupied,
                    ),
                    (
                        "Beta",
                        r.beta.coefficients,
                        r.beta.orbital_energies,
                        r.beta.n_occupied,
                    ),
                ]
                .into_iter()
                .map(|(spin, coefficients, energies, occupied)| OrbitalSet {
                    spin,
                    coefficients,
                    energies,
                    occupied,
                    occupation: 1.0,
                })
                .collect(),
                info,
            },
        }
    }
}

/// The finite-basis controls that say what the resolved molecular ones say.
fn finite(settings: ScfSettings) -> finite_basis::Settings {
    finite_basis::Settings {
        convergence: settings.convergence,
        max_iterations: settings.max_iterations,
        linear_dependency_threshold: settings.linear_dependency_threshold,
        diis_space: settings.diis_space,
        level_shift: Energy::hartree(settings.level_shift),
        second_order: settings.second_order,
        stability: settings.stability,
        ..finite_basis::Settings::default()
    }
}

/// What a supplied-interaction run is given.
pub(crate) struct Job<'a> {
    /// The molecule.
    pub(crate) mol: &'a Molecule,
    /// The orbital basis.
    pub(crate) basis: &'a BasisSet,
    /// The resolved SCF controls; `fock` says what builds the Coulomb
    /// matrix.
    pub(crate) settings: ScfSettings,
    /// The grid of the exchange-correlation quadrature, for a functional
    /// with a route of its own.
    pub(crate) grid: Option<GridSettings>,
    /// Whether the determinant is a closed shell.
    pub(crate) restricted: bool,
    /// The exchange-correlation term of a Kohn–Sham job on the seminumerical
    /// or the screened route.
    pub(crate) xc: Option<&'a XcContribution>,
}

/// Converge a job on its supplied-interaction route.
///
/// # Errors
/// Everything the route's own entry point returns, unchanged — an SCF that
/// does not converge is its error, never a number — and
/// [`QError::Internal`] for a job the door should have refused.
pub(crate) fn converge(ctx: &Ctx, job: &Job<'_>, route: Route) -> Result<Converged> {
    match route {
        Route::RangeSeparated {
            functional,
            nonlocal_grid,
        } => range_separated_job(ctx, job, functional, nonlocal_grid),
        Route::Nonlocal { nonlocal_grid } => nonlocal_job(ctx, job, nonlocal_grid),
        Route::Seminumerical {
            level,
            fitting,
            check,
        } => seminumerical_job(ctx, job, level, fitting, check),
        Route::Rijcosx {
            kernel,
            iterations,
            last,
            split,
        } => rijcosx_job(ctx, job, kernel, iterations, last, split),
        Route::Screened { threshold } => screened_job(ctx, job, threshold),
        Route::SplitCoulomb => split_job(ctx, job),
    }
}

fn misrouted(what: &str) -> QError {
    QError::Internal {
        location: "mean_field::converge".into(),
        message: format!("{what}; `mean_field::validate_request` refuses it"),
    }
}

fn range_separated_job(
    ctx: &Ctx,
    job: &Job<'_>,
    functional: Named,
    nonlocal_grid: GridSettings,
) -> Result<Converged> {
    let grid = job
        .grid
        .ok_or_else(|| misrouted("a range-separated job reached its stage with no grid"))?;
    let integrals = match job.settings.fock {
        FockBuild::Dense => range_separated::Integrals::Dense,
        FockBuild::Direct => range_separated::Integrals::Direct,
        FockBuild::DensityFitted { .. } => {
            return Err(misrouted(
                "a range-separated job was dispatched with a fitted Fock build",
            ));
        }
    };
    let run = range_separated::run_molecular(
        ctx,
        functional.functional(),
        &range_separated::Job {
            mol: job.mol,
            basis: job.basis,
            grid,
            nonlocal_grid,
            integrals,
            screening: qemicore_ints::Screening::default(),
            reference: if job.restricted {
                range_separated::Reference::Restricted
            } else {
                range_separated::Reference::Unrestricted
            },
            scf: finite(job.settings),
            guess: None,
        },
        job.settings.guess,
    )?;
    let outcome = run.outcome;
    let evaluation = &outcome.evaluation;
    let split = outcome.range_separation;
    let info = MeanFieldInfo {
        interaction: Some(run.provider.identity.clone()),
        second_order: Some(second_order_name(run.provider.second_order).to_owned()),
        xc_grid: Some(quadrature(grid, Some(outcome.points), functional.floor())),
        range_separation: Some(RangeSeparationInfo {
            omega: split.omega,
            short_range_exchange: split.short_range,
            long_range_exchange: split.long_range,
            exact_exchange_energy: evaluation.exact_exchange,
            semilocal_energy: evaluation.semilocal,
            reassembly_deviation: (outcome.energy_total - evaluation.energy_total).abs(),
        }),
        nonlocal: outcome
            .nonlocal_correlation
            .map(|parameters| NonlocalCorrelationInfo {
                model: "VV10".to_owned(),
                b: parameters.b,
                c: parameters.c,
                energy: evaluation.nonlocal,
                grid: quadrature(nonlocal_grid, Some(outcome.nonlocal_points), None),
            }),
        ..MeanFieldInfo::default()
    };
    let state = match outcome.state {
        range_separated::Converged::Restricted(r) => State::Restricted(r),
        range_separated::Converged::Unrestricted(r) => State::Unrestricted(r),
    };
    Ok(state.converged(outcome.budget, None, info))
}

/// B97M-V: the native restricted or unrestricted driver, on whatever the
/// job's Fock build is, with the semilocal quadrature and the VV10 double
/// sum as its one Fock contribution. The two energies of the record are the
/// contribution's own at the converged density.
#[allow(
    clippy::too_many_lines,
    reason = "one converged state per reference, written member by member"
)]
fn nonlocal_job(ctx: &Ctx, job: &Job<'_>, nonlocal_grid: GridSettings) -> Result<Converged> {
    let grid = job
        .grid
        .ok_or_else(|| misrouted("a B97M-V job reached its stage with no grid"))?;
    let functional = Named::B97mV;
    let term = NonlocalXcContribution::new(
        ctx,
        job.mol,
        job.basis,
        functional.functional(),
        grid,
        nonlocal_grid,
    )?;
    let declared = term.nonlocal_correlation();
    let engine = MdEngine::new();
    let contribution = Some(&term as &dyn FockContribution);
    let record = |ctx: &Ctx, density: &qemicore_scf::fock::Density<'_>| -> Result<MeanFieldInfo> {
        let energies = term.energies(ctx, density)?;
        Ok(MeanFieldInfo {
            xc_grid: Some(quadrature(grid, Some(term.points()), functional.floor())),
            nonlocal: Some(NonlocalCorrelationInfo {
                model: "VV10".to_owned(),
                b: declared.b,
                c: declared.c,
                energy: energies.nonlocal,
                grid: quadrature(nonlocal_grid, Some(term.nonlocal_points()), None),
            }),
            ..MeanFieldInfo::default()
        })
    };
    if job.restricted {
        let r = rhf::run_with(ctx, job.mol, job.basis, &engine, job.settings, contribution)?;
        let info = record(ctx, &qemicore_scf::fock::Density::Restricted(&r.density))?;
        Ok(Converged {
            energy_total: r.energy_total,
            energy_nuclear: r.energy_nuclear,
            iterations: r.iterations,
            residual: r.residual,
            homo: r.homo(),
            lumo: r.lumo(),
            spin: None,
            budget: r.budget,
            stability: r.stability,
            fitting: r.fitting,
            densities: Densities::Restricted(r.density),
            orbitals: vec![OrbitalSet {
                spin: "Alpha",
                coefficients: r.coefficients,
                energies: r.orbital_energies,
                occupied: r.n_occupied,
                occupation: 2.0,
            }],
            info,
        })
    } else {
        let r = uhf::run_with(ctx, job.mol, job.basis, &engine, job.settings, contribution)?;
        let info = record(
            ctx,
            &qemicore_scf::fock::Density::Unrestricted {
                alpha: &r.alpha.density,
                beta: &r.beta.density,
            },
        )?;
        Ok(Converged {
            energy_total: r.energy_total,
            energy_nuclear: r.energy_nuclear,
            iterations: r.iterations,
            residual: r.residual,
            homo: match (r.alpha.homo(), r.beta.homo()) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            },
            lumo: match (r.alpha.lumo(), r.beta.lumo()) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            },
            spin: Some((r.s_squared, r.s_squared_exact)),
            budget: r.budget,
            stability: r.stability,
            fitting: r.fitting,
            densities: Densities::Unrestricted {
                alpha: r.alpha.density,
                beta: r.beta.density,
            },
            orbitals: [
                (
                    "Alpha",
                    r.alpha.coefficients,
                    r.alpha.orbital_energies,
                    r.alpha.n_occupied,
                ),
                (
                    "Beta",
                    r.beta.coefficients,
                    r.beta.orbital_energies,
                    r.beta.n_occupied,
                ),
            ]
            .into_iter()
            .map(|(spin, coefficients, energies, occupied)| OrbitalSet {
                spin,
                coefficients,
                energies,
                occupied,
                occupation: 1.0,
            })
            .collect(),
            info,
        })
    }
}

/// The Coulomb provider of a seminumerical job, built as the native driver
/// builds its integrals, with what the result calls it and the fit's record
/// when it is one.
fn coulomb_provider(ctx: &Ctx, job: &Job<'_>) -> Result<(Repulsion, String, Option<FittingInfo>)> {
    let engine = MdEngine::new();
    let stage = ctx.stage("integrals");
    Ok(match job.settings.fock {
        FockBuild::Dense => (
            Repulsion::Dense(engine.eri_dense(
                stage.ctx(),
                job.basis,
                qemicore_ints::Screening::default(),
                qemicore_ints::Derivative::Value,
            )?),
            "dense".to_owned(),
            None,
        ),
        FockBuild::Direct => (
            Repulsion::Direct(qemicore_ints::Direct::new(
                stage.ctx(),
                job.basis,
                qemicore_ints::Screening::default(),
            )?),
            "direct".to_owned(),
            None,
        ),
        FockBuild::DensityFitted { auxiliary } => {
            let aux = BasisSet::build(auxiliary, job.mol)?;
            // Triangular pair storage, as the native driver holds it: the
            // Coulomb build is the square one's bit for bit at half the
            // memory.
            let fitted = qemicore_ints::df::fit_packed(stage.ctx(), job.basis, &aux)?;
            let info = FittingInfo {
                auxiliary,
                naux: fitted.naux,
                naux_offered: fitted.naux_offered,
                compression: fitted.compression(),
                error_estimate: FITTING_ERROR_PER_ATOM * job.mol.atoms.len() as f64,
            };
            (
                Repulsion::FittedPacked(fitted),
                format!("density-fitted, {auxiliary}"),
                Some(info),
            )
        }
    })
}

fn seminumerical_job(
    ctx: &Ctx,
    job: &Job<'_>,
    level: cosx::GridLevel,
    fitting: cosx::Fitting,
    check: cosx::GridLevel,
) -> Result<Converged> {
    let (coulomb, description, fit) = coulomb_provider(ctx, job)?;
    let xc_workspace_bytes = match job.xc {
        Some(xc) => qemicore_dft::xc::XcIntegrator::estimate_response_workspace(
            job.basis.n_functions(),
            xc.points(),
            false,
        )?,
        None => 0,
    };
    let run = cosx::run_molecular(
        ctx,
        &cosx::Job {
            mol: job.mol,
            basis: job.basis,
            coulomb: &coulomb as &dyn TwoElectron<Value = f64>,
            xc: job.xc.map(|xc| xc as &dyn FockContribution),
            xc_workspace_bytes,
            reference: if job.restricted {
                cosx::Reference::Restricted
            } else {
                cosx::Reference::Unrestricted
            },
            exchange: cosx::Settings {
                level,
                fitting,
                screening: qemicore_ints::seminumerical_k::PairScreening::default(),
            },
            check: Some(check),
            scf: finite(job.settings),
            guess: None,
        },
        cosx::Molecular {
            guess: job.settings.guess,
            coulomb: &description,
        },
    )?;
    let outcome = run.outcome;
    let mut budget = outcome.budget;
    if let Some(fit) = fit.as_ref() {
        // The fit of the Coulomb matrix is this job's own approximation and
        // not the exchange grid's: its term, as a fitted SCF states it.
        budget.push(fit.error_term());
    }
    let measured = &outcome.grid;
    let info = MeanFieldInfo {
        interaction: Some(run.provider.identity.clone()),
        second_order: Some(second_order_name(run.provider.second_order).to_owned()),
        exchange: Some(SeminumericalExchangeInfo {
            grid_level: level.number(),
            points: outcome.points,
            fitting: fitting_name(fitting).to_owned(),
            coulomb: description,
            exact_exchange: outcome.exact_exchange,
            check_level: check.number(),
            grid_change: measured.change,
            matrix_change: measured.matrix_change,
            grid_change_label: format!(
                "{}. {GRID_CHANGE_STATEMENT}",
                measured.term.source.clone().unwrap_or_default()
            ),
        }),
        ..MeanFieldInfo::default()
    };
    let state = match outcome.state {
        cosx::Converged::Restricted(r) => State::Restricted(r),
        cosx::Converged::Unrestricted(r) => State::Unrestricted(r),
    };
    Ok(state.converged(budget, fit, info))
}

/// The seminumerical exchange of the RI-J + COSX route on one native
/// exchange grid level: the level's grid, the basis values on it, and the
/// kernel, as the method's card wires them.
fn rijcosx_exchange(
    ctx: &Ctx,
    job: &Job<'_>,
    overlap: &Matrix<f64>,
    level: cosx::GridLevel,
    kernel: CosxKernel,
) -> Result<qemicore_ints::seminumerical_k::exchange::Exchange> {
    use qemicore_ints::seminumerical_k::{PairScreening, batched, exchange};
    let grid = qemicore_dft::grid::MolecularGrid::build(ctx, job.mol, level.settings())?;
    let values = qemicore_dft::basis_eval::evaluate(ctx, job.basis, &grid.points, false)?.values;
    let points: Vec<[f64; 3]> = grid.points.iter().map(|p| [p.x, p.y, p.z]).collect();
    exchange::Exchange::new(
        ctx,
        job.basis,
        batched::Quadrature {
            points: &points,
            weights: &grid.weights,
            values: &values,
        },
        overlap,
        exchange::Settings {
            fitting: exchange::Fitting::Overlap,
            screening: PairScreening::default(),
            kernel: match kernel {
                CosxKernel::Batched => exchange::Kernel::Batched(batched::Options::default()),
                CosxKernel::PerPoint => exchange::Kernel::PerPoint,
            },
        },
        &format!("grid level {}", level.number()),
    )
}

/// The final-grid step of a schedule, as a result records it.
fn rijcosx_schedule(step: &provider::rijcosx::Schedule) -> RijcosxSchedule {
    RijcosxSchedule {
        points_iterations: step.points_iterations,
        points_final: step.points_final,
        energy_iterations: step.energy_iterations,
        energy_final: step.energy_final,
        exchange_iterations: step.exchange_iterations,
        exchange_final: step.exchange_final,
        change: step.change,
        matrix_change: step.matrix_change,
    }
}

/// The Coulomb half of an RI-J + COSX job, held for the length of the SCF:
/// the stored fitted tensor, or the split handle.
enum CoulombHalf {
    Stored(Repulsion, usize, usize),
    Split(SplitRij),
}

impl CoulombHalf {
    fn build(ctx: &Ctx, basis: &BasisSet, aux: &BasisSet, split: bool) -> Result<Self> {
        let stage = ctx.stage("integrals");
        if split {
            return Ok(Self::Split(SplitRij::new(stage.ctx(), basis, aux)?));
        }
        let fitted = qemicore_ints::df::fit_packed(stage.ctx(), basis, aux)?;
        let (naux, offered) = (fitted.naux, fitted.naux_offered);
        Ok(Self::Stored(Repulsion::FittedPacked(fitted), naux, offered))
    }

    /// The route's Coulomb build, its name in a result, and the auxiliary
    /// functions kept and offered.
    fn parts(
        &self,
    ) -> (
        qemicore_ints::seminumerical_k::route::Coulomb<'_>,
        &'static str,
        usize,
        usize,
    ) {
        use qemicore_ints::seminumerical_k::route::Coulomb;
        match self {
            Self::Stored(repulsion, naux, offered) => {
                (Coulomb::Stored(repulsion), "stored RI-J", *naux, *offered)
            }
            Self::Split(handle) => (
                Coulomb::Split(handle),
                "split RI-J",
                handle.naux(),
                handle.naux_offered(),
            ),
        }
    }
}

/// An energy on the RI-J + COSX route: [`provider::rijcosx::run_rhf`] or
/// [`provider::rijcosx::run_uhf`] on the fit the job resolved, the exchange
/// of the iteration level and, with a schedule, of the final level.
fn rijcosx_job(
    ctx: &Ctx,
    job: &Job<'_>,
    kernel: CosxKernel,
    iterations: cosx::GridLevel,
    last: Option<cosx::GridLevel>,
    split: bool,
) -> Result<Converged> {
    let FockBuild::DensityFitted { auxiliary } = job.settings.fock else {
        return Err(misrouted(
            "an RI-J + COSX job was dispatched without the density-fitted build",
        ));
    };
    if split && !job.restricted {
        return Err(misrouted(
            "an unrestricted RI-J + COSX job was dispatched on the split Coulomb build",
        ));
    }
    let engine = MdEngine::new();
    let aux = BasisSet::build(auxiliary, job.mol)?;
    let nbf = job.basis.n_functions();
    let half = CoulombHalf::build(ctx, job.basis, &aux, split)?;
    let (coulomb, coulomb_name, naux, naux_offered) = half.parts();
    let overlap = engine.one_electron(
        ctx,
        job.mol,
        job.basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let on_iterations = rijcosx_exchange(ctx, job, &overlap, iterations, kernel)?;
    let on_last = last
        .map(|level| rijcosx_exchange(ctx, job, &overlap, level, kernel))
        .transpose()?;
    let route = provider::rijcosx::Route {
        coulomb,
        coulomb_label: auxiliary,
        iterations: &on_iterations,
        last: on_last.as_ref(),
    };
    // The provider path takes the iteration's controls and none of the
    // native integral storage, which it does not build.
    let settings = provider::molecular_settings(finite(job.settings), job.settings.guess);
    let xc = job.xc.map(|xc| xc as &dyn FockContribution);
    let (state, record, schedule) = if job.restricted {
        let run =
            provider::rijcosx::run_rhf(ctx, job.mol, job.basis, &engine, settings, route, xc)?;
        (
            State::Restricted(run.outcome.scf),
            run.outcome.provider,
            run.schedule,
        )
    } else {
        let run =
            provider::rijcosx::run_uhf(ctx, job.mol, job.basis, &engine, settings, route, xc)?;
        (
            State::Unrestricted(run.outcome.scf),
            run.outcome.provider,
            run.schedule,
        )
    };
    let fit = FittingInfo {
        auxiliary,
        naux,
        naux_offered,
        compression: (nbf * nbf) as f64 / naux as f64,
        error_estimate: FITTING_ERROR_PER_ATOM * job.mol.atoms.len() as f64,
    };
    // The provider's terms — the SCF residue, the schedule's measured step
    // and its omissions — and the fit of the Coulomb matrix, which is this
    // job's own approximation, as a fitted SCF states it.
    let mut budget = match &state {
        State::Restricted(r) => r.budget.clone(),
        State::Unrestricted(r) => r.budget.clone(),
    };
    budget.push(fit.error_term());
    let info = MeanFieldInfo {
        interaction: Some(record.identity.clone()),
        second_order: Some(second_order_name(record.second_order).to_owned()),
        rijcosx: Some(RijcosxInfo {
            kernel: kernel.name().to_owned(),
            coulomb: coulomb_name.to_owned(),
            auxiliary: auxiliary.to_owned(),
            exact_exchange: record.exact_exchange,
            iterations_level: iterations.number(),
            iterations_points: on_iterations.points(),
            final_level: last.map(cosx::GridLevel::number),
            schedule: schedule.as_ref().map(rijcosx_schedule),
            statement: RIJCOSX_STATEMENT.to_owned(),
        }),
        ..MeanFieldInfo::default()
    };
    Ok(state.converged(budget, Some(fit), info))
}

fn screened_job(ctx: &Ctx, job: &Job<'_>, threshold: f64) -> Result<Converged> {
    if !matches!(job.settings.fock, FockBuild::Direct) {
        return Err(misrouted(
            "a density-screened job was dispatched without the integral-direct build",
        ));
    }
    let engine = MdEngine::new();
    // The provider path takes the iteration's controls and none of the
    // native integral storage, which it does not build.
    let settings = provider::molecular_settings(finite(job.settings), job.settings.guess);
    let screening = DensityScreening { threshold };
    let xc = job.xc.map(|xc| xc as &dyn FockContribution);
    let (state, record, report) = if job.restricted {
        let run =
            provider::screened::run_rhf(ctx, job.mol, job.basis, &engine, settings, screening, xc)?;
        (
            State::Restricted(run.outcome.scf),
            run.outcome.provider,
            run.screening,
        )
    } else {
        let run =
            provider::screened::run_uhf(ctx, job.mol, job.basis, &engine, settings, screening, xc)?;
        (
            State::Unrestricted(run.outcome.scf),
            run.outcome.provider,
            run.screening,
        )
    };
    let ledger = report.ledger;
    let info = MeanFieldInfo {
        interaction: Some(record.identity.clone()),
        second_order: Some(second_order_name(record.second_order).to_owned()),
        screening: Some(DensityScreeningInfo {
            threshold: report.threshold,
            builds: ledger.builds,
            quartets_tested: ledger.counts.quartets,
            quartets_evaluated: ledger.counts.evaluated,
            quartets_coulomb: ledger.counts.coulomb,
            quartets_exchange: ledger.counts.exchange,
            coulomb_bound: ledger.total_coulomb_bound,
            exchange_bound: ledger.total_exchange_bound,
            energy_bound: report.energy_bound,
            energy_bound_label: ENERGY_BOUND_STATEMENT.to_owned(),
        }),
        ..MeanFieldInfo::default()
    };
    let budget = match &state {
        State::Restricted(r) => r.budget.clone(),
        State::Unrestricted(r) => r.budget.clone(),
    };
    Ok(state.converged(budget, None, info))
}

/// The fitted Coulomb matrix of a [`SplitRij`] as a two-electron
/// interaction: the Coulomb build and nothing else. Every contraction that
/// would need an exchange matrix is refused, so a caller that reaches one
/// gets an error and never a matrix of zeros.
struct SplitCoulomb {
    handle: std::sync::Arc<SplitRij>,
}

impl SplitCoulomb {
    fn no_exchange(build: &str) -> QError {
        QError::Unsupported {
            what: format!(
                "{build} on the split Coulomb build (engine.coulomb = \"{SPLIT}\"), which has \
                 no exchange matrix"
            ),
            hint: Some(
                "the route serves closed-shell Kohn-Sham functionals without exact exchange, \
                 whose Fock build asks for the Coulomb matrix alone"
                    .into(),
            ),
        }
    }
}

impl TwoElectron for SplitCoulomb {
    type Value = f64;

    fn build_g(&self, _ctx: &Ctx, _density: &Matrix<f64>) -> Result<Matrix<f64>> {
        Err(Self::no_exchange("the Hartree-Fock matrix J - K/2"))
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.handle.coulomb(ctx, density)
    }

    fn build_jk(&self, _ctx: &Ctx, _density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        Err(Self::no_exchange("an exchange build"))
    }

    fn build_jk_pair(
        &self,
        _ctx: &Ctx,
        _alpha: &Matrix<f64>,
        _beta: &Matrix<f64>,
    ) -> Result<qemicore_tensor::mean_field::SpinPair<f64>> {
        Err(Self::no_exchange("a paired spin build"))
    }

    fn build_exchange_general(&self, _ctx: &Ctx, _density: &Matrix<f64>) -> Result<Matrix<f64>> {
        Err(Self::no_exchange("a response exchange build"))
    }
}

/// A closed-shell Kohn–Sham energy on the split Coulomb build: the
/// molecular preparation and iteration of the native driver
/// ([`provider::run_rhf`]) with the Coulomb matrix from
/// [`SplitRij::coulomb`], on DIIS alone.
fn split_job(ctx: &Ctx, job: &Job<'_>) -> Result<Converged> {
    let FockBuild::DensityFitted { auxiliary } = job.settings.fock else {
        return Err(misrouted(
            "a split-Coulomb job was dispatched without the density-fitted build",
        ));
    };
    let Some(xc) = job.xc else {
        return Err(misrouted(
            "a split-Coulomb job was dispatched without a functional",
        ));
    };
    if !job.restricted {
        return Err(misrouted(
            "a split-Coulomb job was dispatched on an open shell",
        ));
    }
    let engine = MdEngine::new();
    let aux = BasisSet::build(auxiliary, job.mol)?;
    let handle = {
        let stage = ctx.stage("integrals");
        std::sync::Arc::new(SplitRij::new(stage.ctx(), job.basis, &aux)?)
    };
    let (nbf, naux) = (handle.nbf(), handle.naux_offered());
    let coulomb = SplitCoulomb {
        handle: std::sync::Arc::clone(&handle),
    };
    let identity = format!("split RI-J, {auxiliary}; no exchange");
    // The provider path takes the iteration's controls and none of the
    // native integral storage; DIIS alone, as the canonical document says.
    let settings = provider::first_order(provider::molecular_settings(
        finite(job.settings),
        job.settings.guess,
    ));
    let run = provider::run_rhf(
        ctx,
        job.mol,
        job.basis,
        &engine,
        settings,
        provider::Interaction {
            provider: &coulomb as &dyn TwoElectron<Value = f64>,
            identity: &identity,
            capabilities: provider::Capabilities {
                exchange: provider::Exchange::Bare,
                // No exchange contraction exists, so no Newton step and no
                // stability analysis may use this interaction.
                response: false,
                // The fitted Coulomb operator, not the native one.
                native_kernel: false,
            },
            workspace_bytes: split::coulomb_scratch_bytes(nbf, naux),
        },
        Some(xc as &dyn FockContribution),
    )?;
    let fit = FittingInfo {
        auxiliary,
        naux: handle.naux(),
        naux_offered: handle.naux_offered(),
        // The fit's rank compression, `nbf² / naux`, as the stored fit
        // reports it for the same sets.
        compression: (nbf * nbf) as f64 / handle.naux() as f64,
        error_estimate: FITTING_ERROR_PER_ATOM * job.mol.atoms.len() as f64,
    };
    let mut budget = run.scf.budget.clone();
    // The fit of the Coulomb matrix is the job's approximation, as a fitted
    // SCF states it.
    budget.push(fit.error_term());
    let info = MeanFieldInfo {
        interaction: Some(run.provider.identity.clone()),
        second_order: Some(second_order_name(run.provider.second_order).to_owned()),
        coulomb: Some(SplitCoulombInfo {
            build: SPLIT.to_owned(),
            auxiliary: auxiliary.to_owned(),
            auxiliary_functions: handle.naux(),
            auxiliary_offered: handle.naux_offered(),
            metric_solve: match handle.metric_solve() {
                split::MetricSolve::Cholesky => "cholesky",
                split::MetricSolve::Projected => "projected",
            }
            .to_owned(),
            held_bytes: handle.bytes(),
            stored_tensor_bytes: qemicore_ints::df::packed_bytes(nbf, handle.naux()),
        }),
        ..MeanFieldInfo::default()
    };
    Ok(State::Restricted(run.scf).converged(budget, Some(fit), info))
}

/// What a plan holds for a split-Coulomb job in place of the fitted tensor:
/// the handle's bytes, and the route's peak — the larger of the handle's
/// own construction and the handle beside one build's scratch.
#[must_use]
pub(crate) fn split_storage(functions: usize, naux: usize) -> (u64, u64) {
    let held = split::held_bytes(naux);
    let peak = split::build_peak_bytes(naux)
        .max(held.saturating_add(split::coulomb_scratch_bytes(functions, naux)));
    (held, peak)
}

/// Bytes a plan adds for one of these jobs beyond the native route's own
/// figure, from point-count upper bounds of the grids the job resolves.
///
/// For a functional of the kinetic-energy density, the quadrature's own
/// reservation with `τ`
/// ([`qemicore_dft::xc::quadrature_workspace_bytes_with_kinetic`]); for
/// ωB97M-V also the second dense operator when the build is dense and the
/// basis tables of both grids; for seminumerical exchange the basis values
/// on the finer of the working and the check grid. Upper bounds on the point
/// counts give upper bounds here; the screened build holds no array.
///
/// # Errors
/// [`QError::InvalidInput`] if a count overflows.
pub(crate) fn plan_bytes(
    spec: &JobSpec,
    atoms: usize,
    functions: usize,
    grid: Option<GridSettings>,
    fock: FockBuild,
) -> Result<u64> {
    let overflow = || invalid("plan.memory", "mean-field route workspace overflow".into());
    let n = functions as u64;
    let table = |points: usize, per_function: u64| -> Result<u64> {
        (points as u64)
            .checked_mul(n)
            .and_then(|x| x.checked_mul(per_function))
            .ok_or_else(overflow)
    };
    let mut bytes = 0_u64;
    let functional = named(spec);
    if let (Some(_), Some(grid)) = (functional, grid) {
        let points = grid.max_points_under(crate::grid_scheme::scheme(spec)?, atoms)?;
        bytes = bytes
            .checked_add(qemicore_dft::xc::quadrature_workspace_bytes_with_kinetic(
                points,
            )?)
            .ok_or_else(overflow)?;
        if functional.is_some_and(Named::is_energy_only) {
            // Values and three gradients of every function at every point.
            bytes = bytes.checked_add(table(points, 32)?).ok_or_else(overflow)?;
        }
    }
    match controls(spec)? {
        Some(Route::Nonlocal { nonlocal_grid }) => {
            let points = nonlocal_grid.max_points(atoms)?;
            bytes = bytes
                .checked_add(table(points, 8)?)
                .and_then(|x| x.checked_add((points as u64).checked_mul(128)?))
                .ok_or_else(overflow)?;
        }
        Some(Route::RangeSeparated {
            functional,
            nonlocal_grid,
        }) => {
            if functional.functional().nonlocal_correlation().is_some() {
                let points = nonlocal_grid.max_points(atoms)?;
                bytes = bytes
                    .checked_add(table(points, 8)?)
                    .and_then(|x| x.checked_add((points as u64).checked_mul(128)?))
                    .ok_or_else(overflow)?;
            }
            if matches!(fock, FockBuild::Dense) {
                // The long-range operator's array beside the Coulomb one.
                bytes = bytes
                    .checked_add(
                        n.checked_pow(4)
                            .and_then(|x| x.checked_mul(8))
                            .ok_or_else(overflow)?,
                    )
                    .ok_or_else(overflow)?;
            }
        }
        Some(Route::Seminumerical { level, check, .. }) => {
            let points = level
                .settings()
                .max_points(atoms)?
                .max(check.settings().max_points(atoms)?);
            bytes = bytes.checked_add(table(points, 8)?).ok_or_else(overflow)?;
        }
        Some(Route::Rijcosx {
            iterations, last, ..
        }) => {
            // Each exchange holds its points, weights and basis values for
            // the length of the run, and the values are evaluated into a
            // table of the same size first: twice `N_grid (n + 4)` doubles
            // per level. The batched kernel's Hermite forms are admitted by
            // the kernel when it is built.
            for level in [Some(iterations), last].into_iter().flatten() {
                let points = level.settings().max_points(atoms)? as u64;
                bytes = points
                    .checked_mul(n + 4)
                    .and_then(|x| x.checked_mul(16))
                    .and_then(|x| x.checked_add(bytes))
                    .ok_or_else(overflow)?;
            }
        }
        Some(Route::Screened { .. } | Route::SplitCoulomb) | None => {}
    }
    Ok(bytes)
}

/// Why a plan carries no time for an RI-J + COSX job: the scaling, and the
/// one measurement of its cost.
fn rijcosx_cost(route: Route, atoms: usize, functions: usize, tail: &str) -> String {
    let Route::Rijcosx {
        kernel,
        iterations,
        last,
        split,
    } = route
    else {
        return String::new();
    };
    format!(
        "no timing model covers the RI-J + COSX route: each Fock build is a {} Coulomb \
             build and a seminumerical exchange build with the {} kernel on at most {} points \
             (level {}) over n = {functions} functions{}. Measured once, on ethanol in cc-pVDZ: \
             about ten times slower than the dense or the stored RI-JK run (4.2 s, 2.1 s with a \
             schedule, against 0.40 s and 0.44 s); the size at which it pays was not measured; \
             {tail}",
        if split { "split RI-J" } else { "stored RI-J" },
        kernel.name(),
        iterations
            .settings()
            .max_points(atoms)
            .unwrap_or(usize::MAX),
        iterations.number(),
        last.map_or_else(String::new, |level| format!(
            ", and the exchange of the converged density is evaluated once more on both \
                 levels for the final-grid energy (level {}, at most {} points)",
            level.number(),
            level.settings().max_points(atoms).unwrap_or(usize::MAX)
        )),
    )
}

/// Why a plan carries no time for one of these jobs, or `None` for a job
/// that names none: the scaling, and the statement that no constant was
/// measured.
pub(crate) fn cost_unknown(spec: &JobSpec, atoms: usize, functions: usize) -> Option<String> {
    const TAIL: &str = "no seconds-per-operation constant has been measured on the reference \
        machine for it, and the Hartree-Fock single-point model does not apply and is not quoted";
    let route = controls(spec).ok().flatten();
    Some(match (named(spec), route) {
        (
            _,
            Some(Route::RangeSeparated {
                functional: Named::Wb97mV,
                nonlocal_grid,
            }),
        ) => format!(
            "no timing model covers {WB97M_V}: each iteration builds the Coulomb matrix and two \
             exchange matrices over n = {functions} functions (n⁴ for each operator), a \
             meta-GGA quadrature, and the VV10 double sum over at most {} points squared; {TAIL}",
            nonlocal_grid.max_points(atoms).unwrap_or(usize::MAX)
        ),
        (
            _,
            Some(Route::RangeSeparated {
                functional,
                nonlocal_grid,
            }),
        ) => format!(
            "no timing model covers {}: each iteration builds the Coulomb matrix and two \
             exchange matrices over n = {functions} functions (n⁴ for each operator) and a \
             gradient-corrected quadrature{}; {TAIL}",
            functional.label(),
            if functional.functional().nonlocal_correlation().is_some() {
                format!(
                    ", and the VV10 double sum over at most {} points squared",
                    nonlocal_grid.max_points(atoms).unwrap_or(usize::MAX)
                )
            } else {
                String::new()
            }
        ),
        (_, Some(Route::Nonlocal { nonlocal_grid })) => format!(
            "no timing model covers {B97M_V}: each iteration builds the Coulomb matrix over n = \
             {functions} functions, a meta-GGA quadrature on a grid with a floor, and the VV10 \
             double sum over at most {} points squared; {TAIL}",
            nonlocal_grid.max_points(atoms).unwrap_or(usize::MAX)
        ),
        (_, Some(Route::Seminumerical { level, check, .. })) => format!(
            "no timing model covers seminumerical exchange: each exchange build evaluates one \
             analytic potential integral per basis-function pair and grid point, at most {} \
             points at level {} over n = {functions} functions, beside the Coulomb build, and \
             the converged exchange energy is evaluated once more at level {}; {TAIL}",
            level.settings().max_points(atoms).unwrap_or(usize::MAX),
            level.number(),
            check.number()
        ),
        (_, Some(route @ Route::Rijcosx { .. })) => rijcosx_cost(route, atoms, functions, TAIL),
        (_, Some(Route::Screened { threshold })) => format!(
            "no timing model covers the density-screened direct build: each Fock build tests \
             every quartet of n = {functions} functions and evaluates those whose \
             density-weighted estimate exceeds {threshold:e} Eh, a count known only when the \
             density is; {TAIL}"
        ),
        (_, Some(Route::SplitCoulomb)) => format!(
            "no timing model covers the split Coulomb build: each iteration evaluates the \
             Hermite tables of every primitive triple of n = {functions} functions and the \
             auxiliary set twice, beside the quadrature — {SPLIT_TRADE}; {TAIL}"
        ),
        (Some(meta), None) if meta.is_meta_gga() => format!(
            "no timing model covers {}: its quadrature has a floor of several times the \
             points of a named grid level, and a functional of the kinetic-energy density \
             evaluates the basis gradients at every one over n = {functions} functions{}; {TAIL}",
            meta.label(),
            match spec.task.prop.as_str() {
                "frequencies" | "saddle" | "irc" => format!(
                    ". The Hessian is central differences of analytic gradients: 6N = {} \
                     displaced self-consistent fields, each with its gradient",
                    6 * atoms
                ),
                _ => String::new(),
            }
        ),
        _ => return None,
    })
}

/// The analyses and exports of the converged state the three
/// supplied-interaction routes run, as the capabilities document lists them:
/// each reads only the converged density matrix or orbitals, through the
/// native route's own code.
const DENSITY_ANALYSES: [&str; 6] = [
    "task.bond_orders: Mayer and Löwdin-Wiberg bond indices",
    "task.charges: hirshfeld, cm5, hirshfeld-i, becke, bader, chelpg, mk, resp and resp-two-stage (with task.resp, task.resp_topology or task.resp_import; not task.resp_ensemble), with task.charge_grid, task.hirshfeld_i, task.bader and task.bader_convergence",
    "task.multipoles",
    "task.cubes: density, spin-density and orbital cubes",
    "task.molden (--molden)",
    "task.fchk (--fchk)",
];

/// What the capabilities document says a caller can request of these
/// routes, assembled from the constants this module and the methods
/// themselves enforce.
#[allow(
    clippy::too_many_lines,
    reason = "one document, written out member by member from the constants it states"
)]
pub(crate) fn capabilities() -> serde_json::Value {
    let scan_floor = Named::Scan.floor();
    let r2scan_floor = Named::R2scan.floor();
    let wb_floor = Named::Wb97mV.floor();
    let wb = Wb97mV;
    let split = wb.range_separation();
    let nonlocal = wb.nonlocal_correlation();
    let wbx = Wb97xV;
    let wbx_split = wbx.range_separation();
    let wbx_nonlocal = wbx.nonlocal_correlation();
    let b97m_floor = Named::B97mD4.floor();
    let nonlocal_default = serde_json::json!({"radial": range_separated::NONLOCAL_GRID.radial, "angular_degree": range_separated::NONLOCAL_GRID.angular_degree, "prune": range_separated::NONLOCAL_GRID.prune});
    let default_check = cosx::GridLevel::default()
        .finer()
        .map(cosx::GridLevel::number);
    let named_levels = [
        ("coarse", GridSettings::coarse()),
        ("medium", GridSettings::medium()),
        ("fine", GridSettings::fine()),
    ]
    .map(|(name, grid)| serde_json::json!({"preset": name, "radial": grid.radial, "angular_degree": grid.angular_degree}));
    let mut document = serde_json::json!({
        "functionals": {
            SCAN: {
                "request": "method.functional = \"SCAN\", case-insensitive, with method.method = HF, RHF or UHF",
                "kind": "meta-GGA: no exact exchange, reads the kinetic-energy density",
                "properties": ["energy", "gradient", "optimize", "frequencies", "saddle", "irc"],
                "gradient": "analytic on a closed shell, finite differences of the energy otherwise, as for every functional",
                "hessian": "restricted closed shell only (method HF or RHF, mult 1): semi-numerical, central differences of the analytic gradient at engine.hessian_step (default 5e-3 bohr), 6N displaced gradients, symmetrised after its asymmetry is measured; warning SEMI_NUMERICAL_HESSIAN (Info) names the route. IR intensities only by finite differences of the dipole (engine.ir_response = finite-difference with engine.ir_step); no Raman",
                "grid_floor": {"radial": scan_floor.map(|f| f.0), "angular_degree": scan_floor.map(|f| f.1)},
                "named_levels": named_levels,
                "grid_rule": "no named level reaches the floor. A job that names no engine.grid runs on the floor, raised to the default grid where the default is finer, and that grid is written into the canonical document and the run id; a grid the job names below the floor is INVALID_INPUT naming the floor and engine.grid = {radial, angular_degree}",
                "reported": "diag.mean_field.xc_grid: the grid that ran, its point count and the floor",
                "refused": [
                    "task.prop = anharmonic, polarizability, hyperpolarizability, excitations and every other property but the six: no response kernel",
                    "engine.hessian_response = analytic, engine.ir_response = analytic, engine.raman_*: each needs the response kernel",
                    "engine.response", "task.target, task.budget",
                    "X2C, ECP, retained-interaction and non-plane-wave periodic jobs",
                    "a solvent model, external point charges",
                    "ROHF (restricted open-shell Kohn-Sham) for a property other than the energy, its gradient and an optimisation",
                    "engine.exchange, engine.screening"
                ],
                "plane_wave": "also runs in a PW-DFT cell job with cell.plane_wave.allow_functional_mismatch; see plane_wave",
                "plan": "memory adds the quadrature's own reservation with the kinetic-energy density at the point-count upper bound of the resolved grid; cost is an explicit unknown"
            },
            "r2SCAN": {
                "request": "method.functional = r2SCAN, r2SCANh, r2SCAN0 or r2SCAN50, case-insensitive, with method.method = HF, RHF or UHF",
                "family": R2SCAN_FAMILY,
                "kind": "meta-GGA (r2SCAN) and its global hybrids with 10 (r2SCANh), 25 (r2SCAN0) and 50 (r2SCAN50) per cent exact exchange; each reads the kinetic-energy density",
                "library": "qemicore_dft::functional::r2scan::{R2scan, R2scanh, R2scan0, R2scan50}",
                "properties": ["energy", "gradient", "optimize", "frequencies", "saddle", "irc"],
                "routing": "as SCAN's in every respect: the same gradient and semi-numerical Hessian routes and the same refusals, with the family's own grid floor",
                "grid_floor": {"radial": r2scan_floor.map(|f| f.0), "angular_degree": r2scan_floor.map(|f| f.1)},
                "grid_floor_reason": "the named grids leave 3e-4 Eh (medium) and 4e-5 Eh (fine) on water in 6-31G; no named level reaches the floor",
                "grid_rule": "as SCAN's: an absent engine.grid resolves to the floor raised to the default grid and is written back; a grid the job names below the floor is INVALID_INPUT",
                "dispersion": "method.dispersion = d3bj, d3bj-atm or d4, each member by its own vendored row",
                "validation": "pointwise against libxc 7.0.0 to 2e-13 (derivatives 5e-12); self-consistent energies against PySCF to 3e-7 Eh on water in 6-31G (crates/qemicore-dft/tests/r2scan_scf.rs)",
                "refused": "what SCAN is refused: every property that needs a response kernel (anharmonic, polarizability, hyperpolarizability, excitations, analytic Hessians and IR, Raman, engine.response), frequencies on an unrestricted reference, the accuracy contract, X2C, ECP, retained-interaction and periodic jobs (plane-wave cells included: only SCAN is wired there), solvent models and external charges, ROHF, engine.exchange and engine.screening",
                "not_verified": "no benchmark set has been run; the stability analysis is refused for a meta-GGA by the SCF layer"
            },
            WB97M_V: {
                "request": "method.functional = one of spellings, case-insensitive, with method.method = HF, RHF or UHF",
                "spellings": WB97M_V_SPELLINGS,
                "canonical": WB97M_V,
                "kind": "range-separated hybrid meta-GGA with VV10 nonlocal correlation",
                "properties": ["energy"],
                "analyses": DENSITY_ANALYSES,
                "parameters": {
                    "omega_inverse_bohr": split.map(|s| s.omega),
                    "short_range_exchange": split.map(|s| s.short_range),
                    "long_range_exchange": split.map(|s| s.long_range),
                    "vv10_b": nonlocal.map(|n| n.b),
                    "vv10_c": nonlocal.map(|n| n.c),
                    "written_back": "method.range_separated, with the nonlocal grid: part of the run id. A member that differs from the functional's own is refused"
                },
                "grid_floor": {"radial": wb_floor.map(|f| f.0), "angular_degree": wb_floor.map(|f| f.1)},
                "grid_rule": "as SCAN's: an absent engine.grid resolves to the floor raised to the default grid; a named grid below the floor is INVALID_INPUT",
                "nonlocal_grid": {
                    "field": "method.range_separated.nonlocal_grid",
                    "default": {"radial": range_separated::NONLOCAL_GRID.radial, "angular_degree": range_separated::NONLOCAL_GRID.angular_degree, "prune": range_separated::NONLOCAL_GRID.prune}
                },
                "integrals": "engine.fock = dense or direct; unset, dense up to the size where every job's default becomes a fit, direct above",
                "second_order": SECOND_ORDER_FINDING,
                "stability": "not analysed in any mode on this route",
                "reported": "diag.mean_field: interaction, second_order, xc_grid, range_separation (with the exact-exchange and semilocal energies and the deviation of the driver's energy from the functional re-assembled at its density) and nonlocal (VV10 energy, parameters and grid)",
                "refused": [
                    "every task.prop but energy: no gradient, Hessian or response",
                    "engine.fock = df", "engine.exchange, engine.screening",
                    "engine.cholesky_threshold, engine.auxiliary_correlation",
                    "task.target, task.budget", "basis-set ladder",
                    "X2C, ECP, retained-interaction and periodic jobs",
                    "a solvent model, external point charges", "ROHF and correlated methods",
                    "orbital analyses (task.localize, task.irreps), a RESP ensemble (task.resp_ensemble), and counterpoise, active-space, encoding, spectral, sparsity and dynamics requests"
                ],
                "omitted_error_terms": "quadrature of the semilocal part and of the nonlocal double sum, Schwarz screening of both operators, and the functional's method error: listed, not estimated",
                "open_shell": OPEN_SHELL_ITERATIONS
            },
            WB97X_V: {
                "request": "method.functional = one of spellings, case-insensitive, with method.method = HF, RHF or UHF",
                "spellings": WB97X_V_SPELLINGS,
                "canonical": WB97X_V,
                "kind": "range-separated hybrid GGA with VV10 nonlocal correlation (Mardirossian and Head-Gordon 2014)",
                "library": "qemicore_dft::functional::wb97x_v::Wb97xV through qemicore_dft::range_separated::run_molecular",
                "properties": ["energy"],
                "analyses": DENSITY_ANALYSES,
                "routing": "as wB97M-V's in every respect: the same driver, the same integrals (engine.fock = dense or direct), the same record and the same refusals, with this functional's own constants",
                "parameters": {
                    "omega_inverse_bohr": wbx_split.map(|s| s.omega),
                    "short_range_exchange": wbx_split.map(|s| s.short_range),
                    "long_range_exchange": wbx_split.map(|s| s.long_range),
                    "vv10_b": wbx_nonlocal.map(|n| n.b),
                    "vv10_c": wbx_nonlocal.map(|n| n.c),
                    "written_back": "method.range_separated, with the nonlocal grid: part of the run id. A member that differs from the functional's own is refused"
                },
                "grid": "a GGA: no floor; engine.grid as for every functional",
                "nonlocal_grid": {"field": "method.range_separated.nonlocal_grid", "default": nonlocal_default},
                "local_correlation": PW92_CONVENTION,
                "validation": "pointwise against libxc 7.0.0 to 1.3e-11; self-consistent energies against PySCF 2.13 to 2e-7 Eh on converged grids (crates/qemicore-dft/tests/b97_family_scf.rs)",
                "open_shell": OPEN_SHELL_ITERATIONS,
                "refused": "what wB97M-V is refused: every task.prop but energy (no gradient, Hessian, response or excited state), engine.fock = df, engine.exchange, engine.screening, engine.cholesky_threshold, engine.auxiliary_correlation, method.dispersion (VV10 already carries the dispersion), the accuracy contract, a basis-set ladder, X2C, ECP, retained-interaction and periodic jobs, solvent models and external charges, ROHF and correlated methods; no stability analysis is run in any mode",
                "not_verified": "no benchmark set has been run; the PW92 constant set is libxc's choice, not the paper's statement"
            },
            WB97X_D4: {
                "request": "method.functional = one of spellings, case-insensitive, with method.method = HF, RHF or UHF",
                "spellings": WB97X_D4_SPELLINGS,
                "canonical": WB97X_D4,
                "definition": WB97X_D4_DEFINITION,
                "kind": "range-separated hybrid GGA with no nonlocal correlation, completed by DFT-D4",
                "library": "qemicore_dft::functional::wb97x_v::Wb97xD4 through qemicore_dft::range_separated::run_molecular, then qemicore_dft::dispersion::d4 with the wb97x row",
                "properties": ["energy"],
                "analyses": DENSITY_ANALYSES,
                "dispersion": "the name carries the model: method.dispersion resolves to d4 and is written back, so the job with it spelled out is the same job; d3bj and d3bj-atm are refused by name. energy.scf is the self-consistent energy without D4, energy.total adds it, and the dispersion block records the row. The level label is the functional's name, with no +D4 suffix",
                "parameters": {
                    "omega_inverse_bohr": wbx_split.map(|s| s.omega),
                    "short_range_exchange": wbx_split.map(|s| s.short_range),
                    "long_range_exchange": wbx_split.map(|s| s.long_range),
                    "written_back": "method.range_separated without VV10 members or a nonlocal grid; either of those on the job is refused by name"
                },
                "local_correlation": PW92_CONVENTION,
                "validation": "the self-consistent energy without D4 against PySCF 2.13 running the same semilocal part, to 2e-7 Eh on converged grids; the D4 row is found by the functional's name (crates/qemicore-dft/tests/b97_family_scf.rs)",
                "open_shell": OPEN_SHELL_ITERATIONS,
                "refused": "what wB97M-V is refused, and method.dispersion other than d4",
                "not_verified": "the damping row against the paper's supporting information; no benchmark set has been run"
            },
            B97M_V: {
                "request": "method.functional = B97M-V or B97MV, case-insensitive, with method.method = HF, RHF or UHF",
                "spellings": B97M_V_SPELLINGS,
                "canonical": B97M_V,
                "kind": "meta-GGA with VV10 nonlocal correlation and no exact exchange (Mardirossian and Head-Gordon 2015)",
                "library": "qemicore_dft::nonlocal_xc::NonlocalXcContribution as the Fock contribution of qemicore_scf::{rhf, uhf}::run_with",
                "properties": ["energy"],
                "analyses": DENSITY_ANALYSES,
                "integrals": "whatever engine.fock builds the Coulomb matrix with: dense, direct or df",
                "grid_floor": {"radial": b97m_floor.map(|f| f.0), "angular_degree": b97m_floor.map(|f| f.1)},
                "grid_rule": "as SCAN's: an absent engine.grid resolves to the floor raised to the default grid; a named grid below the floor is INVALID_INPUT. The named level fine (90, 41) reaches this floor; coarse and medium do not",
                "parameters": {
                    "vv10_b": b97m_v::VV10_B,
                    "vv10_c": b97m_v::VV10_C,
                    "written_back": "method.nonlocal_correlation = {vv10_b, vv10_c, grid}: part of the run id. A parameter that differs from the functional's own is refused"
                },
                "nonlocal_grid": {"field": "method.nonlocal_correlation.grid", "default": nonlocal_default},
                "reported": "diag.mean_field: xc_grid (with the floor) and nonlocal (VV10 energy at the converged density, parameters and grid)",
                "validation": "pointwise against libxc 7.0.0 to 1.3e-11; self-consistent energies against PySCF 2.13 to 2e-7 Eh on converged grids (crates/qemicore-dft/tests/b97_family_scf.rs)",
                "refused": [
                    "every task.prop but energy: VV10 has no nuclear gradient in this build, and the functional has no response kernel",
                    "engine.exchange, engine.screening",
                    "engine.cholesky_threshold, engine.auxiliary_correlation",
                    "method.dispersion (VV10 already carries the dispersion)",
                    "task.target, task.budget", "basis-set ladder",
                    "X2C, ECP, retained-interaction and periodic jobs",
                    "a solvent model, external point charges", "ROHF and correlated methods",
                    "orbital analyses (task.localize, task.irreps), a RESP ensemble (task.resp_ensemble), and counterpoise, active-space, encoding, spectral, sparsity and dynamics requests"
                ],
                "stability": "not analysed in any mode: the contribution has no density kernel",
                "not_verified": "no benchmark set has been run"
            },
            B97M_D4: {
                "request": "method.functional = B97M-D4, case-insensitive, with method.method = HF, RHF or UHF",
                "canonical": B97M_D4,
                "definition": "B97M-V's exchange and semilocal correlation unchanged, with the VV10 nonlocal correlation replaced by DFT-D4 on the b97m damping row (Najibi and Goerigk, J. Comput. Chem. 41, 2562 (2020)); the row is dftd4 v4.3.0's and was not checked against the paper's supporting information",
                "kind": "meta-GGA with no exact exchange, completed by DFT-D4",
                "library": "qemicore_dft::functional::b97m_v::B97mD4 through the ordinary Kohn-Sham path, then qemicore_dft::dispersion::d4 with the b97m row",
                "properties": B97M_D4_PROPERTIES,
                "gradient": "analytic on a closed shell, finite differences of the energy otherwise, as for every functional; the D4 gradient is added",
                "grid_floor": {"radial": b97m_floor.map(|f| f.0), "angular_degree": b97m_floor.map(|f| f.1)},
                "grid_rule": "as SCAN's: an absent engine.grid resolves to the floor raised to the default grid and is written back; a grid the job names below the floor is INVALID_INPUT. The named level fine (90, 41) reaches this floor; coarse and medium do not",
                "dispersion": "the name carries the model: method.dispersion resolves to d4 and is written back; d3bj and d3bj-atm are refused by name. The level label is the functional's name, with no +D4 suffix",
                "validation": "the semilocal part pointwise against libxc 7.0.0 to 1.3e-11 and self-consistently against PySCF 2.13 to 2e-7 Eh on converged grids; the analytic gradient against finite differences of the energy (crates/qemicore-dft/tests/b97_family_scf.rs)",
                "refused": "what SCAN is refused, and more: frequencies, saddle searches and reaction paths (a Hessian differenced from its gradients was never measured for it), every property that needs a response kernel, the accuracy contract, X2C, ECP, retained-interaction and periodic jobs, solvent models and external charges, ROHF, engine.exchange and engine.screening, and method.dispersion other than d4",
                "not_verified": "the damping row against the paper's supporting information; no benchmark set has been run"
            }
        },
        "seminumerical_exchange": {
            "request": format!("engine.exchange = \"{SEMINUMERICAL}\""),
            "methods": "HF, RHF, UHF, and the same with a hybrid functional (PBE0, B3LYP, a composed method.xc with exact exchange)",
            "properties": ["energy"],
            "analyses": DENSITY_ANALYSES,
            "coulomb": "whatever engine.fock builds: dense or direct for an exact J, df for a fitted J (the RIJCOSX combination, with the fit's own error term)",
            "controls": {
                "exchange_grid": {"levels": cosx::LEVELS.len(), "default": cosx::DEFAULT_LEVEL, "native": "radial and angular counts of this build's own rules; not another program's presets"},
                "exchange_fitting": {"values": FITTINGS.map(|(name, _)| name), "default": fitting_name(cosx::Fitting::default())},
                "exchange_grid_check": {"default": default_check, "rule": "the next finer level, or the next coarser one at the finest; equal to the working level is refused"},
                "written_back": "all four, resolved, and only on a job that sets engine.exchange"
            },
            "error": {
                "term": "the measured change of the exchange energy between the working and the check level at the converged density, scaled by the exact-exchange fraction: a numeric term of the budget",
                "statement": GRID_CHANGE_STATEMENT,
                "omitted": "quadrature error beyond that change; it is not variationally bounded"
            },
            "reported": "diag.mean_field.exchange: level, points, fitting, the Coulomb provider, the check level, the signed change and the largest matrix-element change",
            "refused": [
                "every task.prop but energy", "a pure functional (no exchange to build)",
                "a meta-GGA functional", "wB97M-V", "engine.screening",
                "engine.cholesky_threshold, engine.auxiliary_correlation",
                "task.target, task.budget", "basis-set ladder",
                "X2C, ECP, retained-interaction and periodic jobs",
                "a solvent model, external point charges", "ROHF and correlated methods",
                "orbital analyses (task.localize, task.irreps), a RESP ensemble (task.resp_ensemble), and counterpoise, active-space, encoding, spectral, sparsity and dynamics requests"
            ]
        },
        "rijcosx": {
            "request": format!("engine.cosx (a block, possibly empty) beside engine.exchange = \"{SEMINUMERICAL}\""),
            "library": "qemicore_scf::provider::rijcosx over qemicore_ints::seminumerical_k",
            "methods": "HF, RHF, UHF, and the same with a global-hybrid functional (PBE0, B3LYP, a composed method.xc with exact exchange)",
            "properties": ["energy"],
            "coulomb": "the density fit: engine.fock = \"df\" (resolved to it when absent, and written back) over engine.auxiliary, as the stored tensor or, with engine.coulomb = \"split\" on a closed shell, the split build",
            "controls": {
                "kernel": {"values": COSX_KERNELS, "default": COSX_KERNELS[0], "note": "the two agree to rounding (energies within 1e-10 Eh in the job tests), not bit for bit"},
                "schedule": {"values": COSX_SCHEDULES.map(|(name, _, _)| name), "default": COSX_SCHEDULES[0].0, "rule": "iterations on the first level, the reported energy with the exchange of the second; resolved into iterations and final and not written back; refused beside either"},
                "iterations": {"levels": cosx::LEVELS.len(), "rule": "given without final, the energy is the iteration grid's and no final step is taken"},
                "final": {"rule": "finer than iterations; refused without it"},
                "written_back": "exchange, cosx.kernel, cosx.iterations, cosx.final when there is one, engine.fock = df with its auxiliary, and engine.coulomb when it names split — only on a job that sets engine.cosx"
            },
            "error": {
                "term": "with a schedule, the measured step of the exchange energy between the two levels at the converged density, scaled by the exact-exchange fraction: a heuristic numeric term; and the fit's own term",
                "omitted": "the quadrature error of the grid the reported energy is evaluated on; it is not variationally bounded"
            },
            "statement": RIJCOSX_STATEMENT,
            "reported": "diag.mean_field.rijcosx: kernel, Coulomb half and auxiliary set, exact-exchange fraction, the two levels and, with a schedule, both point counts, both total energies, both exchange energies, the step and the largest exchange-matrix change",
            "refused": [
                "every task.prop but energy (the provider refuses analytic gradients by name)",
                "a pure functional, a meta-GGA, range-separated hybrids and B97M-V",
                "ROHF and correlated methods",
                "engine.fock = dense or direct beside the block",
                "engine.exchange_grid, engine.exchange_fitting, engine.exchange_grid_check beside the block",
                "engine.coulomb = split on an unrestricted determinant or over a generated auxiliary set",
                "engine.screening, engine.certify, engine.grid_scheme",
                "X2C, ECP, retained-interaction and periodic jobs, solvent models and point charges",
                "every task member but prop, basis-set ladders and the contract"
            ],
            "existing_route": "engine.exchange = seminumerical without the block is the job, the identity and the code path it was"
        },
        "density_screening": {
            "request": format!("engine.screening = \"{DENSITY}\" with engine.fock = \"direct\""),
            "methods": "HF, RHF, UHF, and the same with a functional that is neither a meta-GGA nor range-separated",
            "properties": ["energy"],
            "analyses": DENSITY_ANALYSES,
            "controls": {
                "screening_threshold_hartree": {"default": DEFAULT_THRESHOLD, "why": "the method's author found the SCF can stall at loose thresholds"},
                "written_back": "both, resolved, and only on a job that sets engine.screening"
            },
            "limit": "a threshold small enough to skip nothing reproduces the unscreened direct build bit for bit",
            "error": {
                "term": "the ledger's bound on the two-electron energy against unscreened integrals at the converged density: a numeric term of the budget, with basis `bound`",
                "statement": ENERGY_BOUND_STATEMENT
            },
            "reported": "diag.mean_field.screening: the threshold, builds, quartets tested, evaluated and digested, the summed Coulomb and exchange element bounds and the energy bound",
            "refused": [
                "every task.prop but energy", "engine.fock unset, dense or df",
                "a meta-GGA functional", "wB97M-V", "engine.exchange",
                "engine.cholesky_threshold, engine.auxiliary_correlation",
                "task.target, task.budget", "basis-set ladder",
                "X2C, ECP, retained-interaction and periodic jobs",
                "a solvent model, external point charges", "ROHF and correlated methods",
                "orbital analyses (task.localize, task.irreps), a RESP ensemble (task.resp_ensemble), and counterpoise, active-space, encoding, spectral, sparsity and dynamics requests"
            ]
        },
        "plan": {
            "memory": "the native route's figure plus point-count upper bounds of what the route holds: the kinetic quadrature, the second dense operator and both basis tables for a range-separated hybrid, both basis tables for B97M-V, the exchange grid's basis values for seminumerical exchange",
            "cost": "explicit unknown with the scaling stated, no measured constant"
        },
        "external_runtime_required": false,
        "certified_error_bound": false
    });
    document["split_coulomb"] = serde_json::json!({
    "member": "engine.coulomb",
    "values": [SPLIT],
    "library": "qemicore_ints::rij::split::SplitRij",
    "what": "the fitted Coulomb matrix from three-centre integrals contracted as they are evaluated, with a factor of the metric held in place of the stored three-index tensor; the same fitted Hamiltonian as engine.fock = df up to the order of the sums",
    "offered_for": "closed-shell Kohn-Sham single-point energies with a GGA or local functional without exact exchange, engine.fock = df stated, a vendored auxiliary set",
    "iteration": "DIIS alone: engine.second_order.mode resolves to off and is written back; no stability analysis is run",
    "trade": SPLIT_TRADE,
    "refused": "Hartree-Fock and every functional with exact exchange (no exchange matrix exists on the route), meta-GGAs and functionals with nonlocal correlation or a route of their own, open shells (the unrestricted iteration asks for both exchange matrices), engine.exchange, engine.screening, a generated auxiliary set, engine.second_order.mode other than off, every task.prop but energy, ECP, X2C, cells, solvent models, external charges, a basis-set ladder, correlated methods",
    "plan": "memory.fitted_bytes is the handle's bytes (split::held_bytes) and the peak the larger of its construction and the handle beside one build's scratch, in place of the fitted tensor; the cost is an explicit unknown",
    "reported": "diag.mean_field.coulomb: auxiliary set, functions kept and offered, how the metric is applied, bytes held and the bytes of the stored tensor; diag.mean_field.interaction and second_order"
    });
    document
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(body: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{body}}}"#
        ))
        .expect("spec")
    }

    #[test]
    fn the_two_functionals_are_read_by_every_listed_spelling_and_nothing_else_is() {
        for name in ["SCAN", "scan", "Scan"] {
            assert_eq!(Named::parse(name), Some(Named::Scan), "{name}");
        }
        for name in WB97M_V_SPELLINGS
            .into_iter()
            .chain(["wb97m-v", "WB97M-V", "wb97mv", "ΩB97M-V"])
        {
            assert_eq!(Named::parse(name), Some(Named::Wb97mV), "{name}");
        }
        for name in [
            "",
            "PBE",
            "RSCAN",
            "R2SCAN-3C",
            "SCAN0",
            "wB97X",
            "wB97X-D",
            "wB97X-D3",
            "wB97M",
            "wB97M-D4",
            "B97M",
            "B97-D4",
        ] {
            assert_eq!(Named::parse(name), None, "{name:?}");
        }
        // The B97 family of the 2026-11 round, each under the name its
        // functional reports.
        for (name, member) in [
            ("wb97x-v", Named::Wb97xV),
            ("ωB97X-V", Named::Wb97xV),
            ("WB97XV", Named::Wb97xV),
            ("wB97X-D4", Named::Wb97xD4),
            ("ΩB97X-D4", Named::Wb97xD4),
            ("b97m-v", Named::B97mV),
            ("B97MV", Named::B97mV),
            ("b97m-d4", Named::B97mD4),
        ] {
            assert_eq!(Named::parse(name), Some(member), "{name}");
            assert_eq!(member.label(), member.functional().name(), "{name}");
        }
        assert!(Named::Wb97xV.is_range_separated() && Named::Wb97xD4.is_range_separated());
        assert!(Named::B97mV.is_energy_only() && !Named::B97mV.is_range_separated());
        assert!(Named::B97mD4.is_meta_gga() && !Named::B97mD4.is_energy_only());
        assert!(Named::Wb97xD4.implies_d4() && Named::B97mD4.implies_d4());
        assert!(!Named::Wb97xV.implies_d4() && !Named::B97mV.implies_d4());
        assert_eq!(Named::B97mV.floor(), Some((75, 29)));
        assert_eq!(Named::B97mD4.floor(), Some((75, 29)));
        assert_eq!(Named::Wb97xV.floor(), None);
        assert_eq!(Named::Wb97mV.label(), Wb97mV.name());
        assert_eq!(Named::Scan.label(), Scan.name());
        // The r²SCAN family, each member under the name its functional
        // reports, with the family's floor and SCAN's routing.
        for (name, member) in [
            ("r2scan", Named::R2scan),
            ("R2SCAN", Named::R2scan),
            ("r2SCANh", Named::R2scanh),
            ("R2SCAN0", Named::R2scan0),
            ("r2scan50", Named::R2scan50),
        ] {
            assert_eq!(Named::parse(name), Some(member), "{name}");
            assert_eq!(member.label(), member.functional().name(), "{name}");
            assert!(member.is_meta_gga(), "{name}");
            assert_eq!(member.floor(), Some((150, 29)), "{name}");
        }
        assert!(Named::Scan.is_meta_gga() && !Named::Wb97mV.is_meta_gga());
    }

    #[test]
    fn a_job_that_names_none_of_the_routes_passes_the_door_untouched() {
        for body in [
            r#""method":{"method":"RHF"}"#,
            r#""method":{"method":"RHF","functional":"PBE"},"task":{"prop":"frequencies"}"#,
            r#""method":{"method":"MP2"},"engine":{"fock":"df"}"#,
        ] {
            validate_request(&spec(body)).expect(body);
            assert_eq!(controls(&spec(body)).expect(body), None);
        }
    }

    #[test]
    fn a_control_with_no_route_to_read_it_is_refused_by_field() {
        for (body, field) in [
            (r#""engine":{"exchange_grid":3}"#, "engine.exchange_grid"),
            (
                r#""engine":{"exchange_fitting":"none"}"#,
                "engine.exchange_fitting",
            ),
            (
                r#""engine":{"exchange_grid_check":3}"#,
                "engine.exchange_grid_check",
            ),
            (
                r#""engine":{"screening_threshold":1e-9}"#,
                "engine.screening_threshold",
            ),
            (
                r#""method":{"functional":"PBE","range_separated":{"omega":0.3}}"#,
                "method.range_separated",
            ),
            (r#""engine":{"exchange":"cosx"}"#, "engine.exchange"),
            (
                r#""engine":{"screening":"schwarz","fock":"direct"}"#,
                "engine.screening",
            ),
            (
                r#""engine":{"exchange":"seminumerical","exchange_grid":9}"#,
                "engine.exchange_grid",
            ),
            (
                r#""engine":{"exchange":"seminumerical","exchange_grid":2,"exchange_grid_check":2}"#,
                "engine.exchange_grid_check",
            ),
            (
                r#""method":{"functional":"wB97M-V","range_separated":{"omega":0.4}}"#,
                "method.range_separated.omega",
            ),
            (
                r#""method":{"functional":"wB97X-V","range_separated":{"omega":0.2}}"#,
                "method.range_separated.omega",
            ),
            (
                r#""method":{"functional":"wB97X-D4","range_separated":{"vv10_b":6.0}}"#,
                "method.range_separated.vv10_b",
            ),
            (
                r#""method":{"functional":"wB97X-D4","range_separated":{"nonlocal_grid":{"radial":50,"angular_degree":17}}}"#,
                "method.range_separated.nonlocal_grid",
            ),
            (
                r#""method":{"functional":"B97M-V","range_separated":{"omega":0.3}}"#,
                "method.range_separated",
            ),
            (
                r#""method":{"functional":"B97M-V","nonlocal_correlation":{"vv10_b":5.0}}"#,
                "method.nonlocal_correlation.vv10_b",
            ),
            (
                r#""method":{"functional":"wB97X-V","nonlocal_correlation":{"vv10_b":6.0}}"#,
                "method.nonlocal_correlation",
            ),
            (
                r#""method":{"functional":"B97M-D4","nonlocal_correlation":{}}"#,
                "method.nonlocal_correlation",
            ),
        ] {
            match validate_request(&spec(body)).expect_err(body) {
                QError::InvalidInput { field: found, .. } => assert_eq!(found, field, "{body}"),
                other => panic!("{body}: {other}"),
            }
        }
    }

    #[test]
    fn the_controls_resolve_against_the_methods_own_defaults() {
        let Some(Route::Seminumerical {
            level,
            fitting,
            check,
        }) = controls(&spec(r#""engine":{"exchange":"seminumerical"}"#)).expect("controls")
        else {
            panic!("a seminumerical route");
        };
        assert_eq!(level, cosx::GridLevel::default());
        assert_eq!(fitting, cosx::Fitting::default());
        assert_eq!(Some(check), level.finer());
        assert_eq!(
            controls(&spec(r#""engine":{"screening":"density","fock":"direct"}"#))
                .expect("controls"),
            Some(Route::Screened {
                threshold: DEFAULT_THRESHOLD
            })
        );
        assert_eq!(
            controls(&spec(r#""method":{"functional":"wb97m-v"}"#)).expect("controls"),
            Some(Route::RangeSeparated {
                functional: Named::Wb97mV,
                nonlocal_grid: range_separated::NONLOCAL_GRID
            })
        );
        assert_eq!(
            controls(&spec(r#""method":{"functional":"wb97x-d4"}"#)).expect("controls"),
            Some(Route::RangeSeparated {
                functional: Named::Wb97xD4,
                nonlocal_grid: range_separated::NONLOCAL_GRID
            })
        );
        assert_eq!(
            controls(&spec(r#""method":{"functional":"b97m-v"}"#)).expect("controls"),
            Some(Route::Nonlocal {
                nonlocal_grid: range_separated::NONLOCAL_GRID
            })
        );
        assert_eq!(
            controls(&spec(r#""method":{"functional":"B97M-D4"}"#)).expect("controls"),
            None
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of refusals, read row by row"
    )]
    fn every_refusal_at_the_door_is_unsupported_and_names_its_subject() {
        const SEMI: &str = r#""exchange":"seminumerical""#;
        for (body, needle) in [
            (
                r#""method":{"functional":"SCAN"},"task":{"prop":"anharmonic"}"#.to_owned(),
                "SCAN",
            ),
            (
                r#""method":{"functional":"SCAN"},"task":{"prop":"frequencies"},"engine":{"ir_response":"analytic"}"#.to_owned(),
                "analytic IR",
            ),
            (
                r#""method":{"method":"UHF","functional":"SCAN"},"task":{"prop":"frequencies"}"#.to_owned(),
                "unrestricted reference",
            ),
            (
                r#""method":{"functional":"SCAN"},"task":{"prop":"polarizability"}"#.to_owned(),
                "SCAN",
            ),
            (
                r#""method":{"functional":"SCAN"},"task":{"prop":"excitations"}"#.to_owned(),
                "SCAN",
            ),
            (
                r#""method":{"functional":"SCAN","solvent":"water"}"#.to_owned(),
                "solvent",
            ),
            (
                r#""method":{"method":"X2C-RKS","functional":"SCAN"}"#.to_owned(),
                "X2C",
            ),
            (
                r#""method":{"method":"ROHF","functional":"wB97M-V"}"#.to_owned(),
                "ROHF",
            ),
            (
                r#""method":{"functional":"wB97M-V"},"task":{"prop":"gradient"}"#.to_owned(),
                "wB97M-V",
            ),
            (
                r#""method":{"functional":"wB97M-V"},"engine":{"fock":"df"}"#.to_owned(),
                "engine.fock",
            ),
            (
                format!(r#""method":{{"functional":"wB97M-V"}},"engine":{{{SEMI}}}"#),
                "engine.exchange",
            ),
            (
                format!(r#""method":{{"functional":"PBE"}},"engine":{{{SEMI}}}"#),
                "pure functional",
            ),
            (
                format!(r#""method":{{"functional":"SCAN"}},"engine":{{{SEMI}}}"#),
                "meta-GGA",
            ),
            (
                format!(r#""engine":{{{SEMI}}},"task":{{"prop":"gradient"}}"#),
                "seminumerical exchange",
            ),
            (
                format!(r#""engine":{{{SEMI}}},"task":{{"prop":"polarizability"}}"#),
                "seminumerical exchange",
            ),
            (
                format!(r#""method":{{"method":"MP2"}},"engine":{{{SEMI}}}"#),
                "method.method",
            ),
            (
                format!(r#""engine":{{{SEMI}}},"task":{{"localize":"boys"}}"#),
                "task.localize",
            ),
            (
                format!(r#""engine":{{{SEMI},"screening":"density","fock":"direct"}}"#),
                "engine.screening",
            ),
            (
                r#""engine":{"screening":"density"}"#.to_owned(),
                "engine.fock",
            ),
            (
                r#""engine":{"screening":"density","fock":"df"}"#.to_owned(),
                "engine.fock",
            ),
            (
                r#""engine":{"screening":"density","fock":"direct"},"task":{"prop":"optimize"}"#
                    .to_owned(),
                "density-weighted screening",
            ),
            (
                r#""method":{"basis":"cc-pV[DT]Z"},"engine":{"screening":"density","fock":"direct"}"#
                    .to_owned(),
                "ladder",
            ),
        ] {
            match validate_request(&spec(&body)).expect_err(&body) {
                QError::Unsupported { what, hint } => {
                    assert!(what.contains(needle), "{body}: {what}");
                    assert!(hint.is_some_and(|hint| !hint.is_empty()), "{body}");
                }
                other => panic!("{body}: {other}"),
            }
        }
    }

    #[test]
    fn a_functional_with_a_floor_resolves_no_grid_to_the_floor_and_refuses_a_named_one_below_it() {
        let default = GridSettings::default();
        for functional in [Named::Scan, Named::Wb97mV] {
            let (radial, degree) = functional.floor().expect("a floor");
            let body = format!(r#""method":{{"functional":"{}"}}"#, functional.label());
            let mut scf = ScfSettings::default();
            let settled = settle(&spec(&body), &mut scf, Some(default))
                .expect("settle")
                .expect("a grid");
            assert_eq!(settled.radial, default.radial.max(radial));
            assert_eq!(settled.angular_degree, default.angular_degree.max(degree));
        }
        // Every named level is below SCAN's floor, and says so with the fix.
        for preset in ["coarse", "medium", "fine"] {
            let body = format!(
                r#""method":{{"functional":"SCAN"}},"engine":{{"grid":{{"preset":"{preset}"}}}}"#
            );
            let job = spec(&body);
            let grid = crate::settings::resolve_grid(job.engine.grid.as_ref()).expect("grid");
            match settle(&job, &mut ScfSettings::default(), Some(grid)).expect_err(preset) {
                QError::InvalidInput { field, message } => {
                    assert_eq!(field, "engine.grid");
                    assert!(
                        message.contains("350") && message.contains("29"),
                        "{message}"
                    );
                    assert!(message.contains(preset), "{message}");
                    assert!(message.contains("\"radial\": 350"), "{message}");
                }
                other => panic!("{preset}: {other}"),
            }
        }
        // An explicit grid at the floor is taken as given.
        let job = spec(
            r#""method":{"functional":"SCAN"},"engine":{"grid":{"radial":350,"angular_degree":29}}"#,
        );
        let grid = crate::settings::resolve_grid(job.engine.grid.as_ref()).expect("grid");
        assert_eq!(
            settle(&job, &mut ScfSettings::default(), Some(grid)).expect("settle"),
            Some(grid)
        );
    }

    #[test]
    fn the_capabilities_state_the_enforced_constants() {
        let document = capabilities();
        assert_eq!(
            document["functionals"]["SCAN"]["grid_floor"]["radial"],
            qemicore_dft::functional::scan::MINIMUM_RADIAL
        );
        assert_eq!(
            document["functionals"]["wB97M-V"]["parameters"]["omega_inverse_bohr"],
            qemicore_dft::functional::wb97m_v::OMEGA
        );
        assert_eq!(
            document["seminumerical_exchange"]["controls"]["exchange_grid"]["default"],
            cosx::DEFAULT_LEVEL
        );
        assert_eq!(
            document["density_screening"]["controls"]["screening_threshold_hartree"]["default"],
            DEFAULT_THRESHOLD
        );
    }

    #[test]
    fn the_density_analyses_and_exports_pass_the_door_of_every_supplied_route() {
        for route in [
            r#""method":{"functional":"wB97M-V"}"#,
            r#""engine":{"exchange":"seminumerical"}"#,
            r#""engine":{"screening":"density","fock":"direct"}"#,
        ] {
            for task in [
                r#""bond_orders":true"#,
                r#""charges":"hirshfeld""#,
                r#""charges":"cm5""#,
                r#""charges":"hirshfeld-i""#,
                r#""charges":"becke""#,
                r#""charges":"bader""#,
                r#""charges":"chelpg""#,
                r#""charges":"mk""#,
                r#""multipoles":{"ranks":[4]}"#,
                r#""molden":true"#,
                r#""fchk":true"#,
                r#""cubes":["density"]"#,
            ] {
                let body = format!(r#"{route},"task":{{{task}}}"#);
                validate_request(&spec(&body)).unwrap_or_else(|e| panic!("{body}: {e}"));
            }
        }
    }
}
