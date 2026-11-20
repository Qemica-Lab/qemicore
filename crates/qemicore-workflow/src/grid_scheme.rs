//! The opt-in molecular grid scheme: `engine.grid_scheme = "lebedev"`.
//!
//! The grids are [`qemicore_dft::grid::GridScheme`]'s, validated where they
//! live (`qemicore-dft`, `grid/mod.rs` and `tests/lebedev_scheme.rs`). The
//! product scheme is the default and the grid of every recorded number;
//! this module is the job layer's side of the other one: which requests may
//! name it, the floor a functional has on it, and what a result says.
//!
//! # What runs
//!
//! A Kohn–Sham single-point energy of an isolated molecule on a
//! Hartree–Fock-type reference (`method.method` HF, RHF or UHF with
//! `method.functional` or `method.xc`), with a functional the library
//! states as validated on the scheme
//! ([`qemicore_dft::functional::Functional::lebedev_grid`]): local,
//! gradient-corrected and global-hybrid functionals on any grid, the r²SCAN
//! family at 90 shells and degree 29 and B97M-D4 at 75 shells and degree 35.
//! The exchange-correlation term is
//! [`qemicore_dft::contribution::XcContribution::new_under`]; nothing else
//! in the job changes.
//!
//! # What is refused
//!
//! `validate_request` is a positive list, passed by every entry point
//! before a route is chosen. Refused under the field's name: every property
//! but the energy (gradients, Hessians, response and excited states were
//! not validated on the scheme — the library records a response kernel
//! 2e-6 to 5e-6 from its finite difference there, cause not identified);
//! SCAN and every functional with a floor that was measured on the product
//! grid only; range-separated hybrids and functionals with nonlocal
//! correlation, whose routes build product grids of their own; double
//! hybrids, density-corrected energies, MC-PDFT, RPA and the basis-set
//! correction, whose quadratures are built elsewhere; correlated methods;
//! cells, ECP and X2C Hamiltonians, environments; the supplied-interaction
//! routes (`engine.exchange`, `engine.screening`, `engine.coulomb`),
//! `engine.certify`, basis-set ladders and the accuracy contract.
//!
//! # Identity
//!
//! `"product"` is written as absent and `"lebedev"` as itself, so a job
//! that does not name the Lebedev scheme has the document it always had.

use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::QuadratureGrid;
use qemicore_common::{QError, Result};
use qemicore_dft::functional::{Functional, LebedevGrid};
use qemicore_dft::grid::{GridScheme, GridSettings, lebedev, radial, sphere};

/// The member.
pub(crate) const FIELD: &str = "engine.grid_scheme";

/// Its spellings: [`GridScheme::Product`] and [`GridScheme::Lebedev`].
pub const SCHEMES: [&str; 2] = ["product", "lebedev"];

/// What the scheme trades, as the library measured it
/// (`qemicore_dft::grid::GridScheme`).
pub const TRADE: &str = "more accurate at a named level, not cheaper: on self-consistent cc-pVDZ \
    energies of water, methanol, H2S, N2, LiF and NH2 against an unpruned (250, 59) Lebedev grid \
    the largest error is 5 to 30 times smaller than the product grid's at the medium and fine \
    levels (PBE 6.7e-6 against 1.6e-4 Eh at medium, B3LYP 4.4e-6 against 1.9e-4), on 1 to 27 per \
    cent more points. The table was measured on an earlier build of the same design";

const HINT: &str = "the Lebedev grid scheme is wired on a molecular Kohn-Sham single-point energy \
    (task.prop = \"energy\", method.method HF, RHF or UHF with method.functional or method.xc) on \
    one basis set, with engine.grid, engine.fock, method.dispersion and SCF controls only: \
    gradients, Hessians, response properties and every other route were not validated on it. \
    Drop the named member, or drop engine.grid_scheme for the product grid";

/// Members of `method` a job on the scheme reads.
const METHOD: [&str; 6] = [
    "method",
    "functional",
    "xc",
    "basis",
    "dispersion",
    "dispersion_parameters",
];

/// Members of `engine` it reads: the SCF controls (the second-order solver
/// and the stability block among them, which are written back on every
/// canonical document), the Fock build and the quadrature.
const ENGINE: [&str; 12] = [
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
    "grid_scheme",
];

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: FIELD.into(),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The scheme a job names; the product scheme when it names none.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for an unknown spelling.
pub(crate) fn scheme(spec: &JobSpec) -> Result<GridScheme> {
    match spec.engine.grid_scheme.as_deref() {
        None => Ok(GridScheme::Product),
        Some(name) if name.eq_ignore_ascii_case(SCHEMES[0]) => Ok(GridScheme::Product),
        Some(name) if name.eq_ignore_ascii_case(SCHEMES[1]) => Ok(GridScheme::Lebedev),
        Some(name) => Err(invalid(format!(
            "expected \"{}\" or \"{}\"; got {name:?}",
            SCHEMES[0], SCHEMES[1]
        ))),
    }
}

/// Whether the job names the Lebedev scheme. A spelling the door refuses
/// counts as none.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    scheme(spec).is_ok_and(|scheme| scheme == GridScheme::Lebedev)
}

/// The floor of a functional on a scheme, `(radial, angular_degree)`: the
/// product floor on the product grid, the functional's own statement on the
/// Lebedev one.
pub(crate) fn floor(functional: &dyn Functional, scheme: GridScheme) -> Option<(usize, u32)> {
    let floor = match scheme {
        GridScheme::Product => functional.minimum_grid(),
        GridScheme::Lebedev => match functional.lebedev_grid() {
            LebedevGrid::Validated(floor) => floor,
            LebedevGrid::NotValidated => None,
        },
    };
    floor.map(|floor| (floor.radial, floor.angular_degree))
}

/// The door every entry point passes before routing.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for an unknown spelling and
/// for a job without a functional; [`QError::Unsupported`] naming the member
/// and the part of the request the Lebedev scheme is not wired with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if spec.engine.grid_scheme.is_none() {
        return Ok(());
    }
    let scheme = scheme(spec)?;
    if spec.method.functional.trim().is_empty() && spec.method.xc.is_none() {
        return Err(invalid(
            "the scheme of the exchange-correlation quadrature only applies to a \
             density-functional calculation; set method.functional or method.xc, or drop it"
                .into(),
        ));
    }
    if scheme == GridScheme::Product {
        return Ok(());
    }
    let subject = format!("{FIELD} = \"{}\"", SCHEMES[1]);
    if let Some(member) = crate::mp2_variants::outside_single_point(spec, &METHOD, &ENGINE)? {
        return Err(refuse(format!("{subject} on a job with {member}"), HINT));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "UHF") {
        return Err(refuse(
            format!("{subject} with method.method = {:?}", spec.method.method),
            HINT,
        ));
    }
    let name = spec.method.functional.trim();
    if crate::double_hybrid::named(spec).is_some() || crate::double_hybrid::resembles(name) {
        return Err(refuse(
            format!("{subject} with the double hybrid {name}"),
            "a double hybrid builds its quadrature on its own route, which was not run on the \
             Lebedev scheme; drop engine.grid_scheme",
        ));
    }
    if let Some(own) = crate::mean_field::named(spec).filter(|named| named.is_energy_only()) {
        return Err(refuse(
            format!("{subject} with the {} functional", own.label()),
            "a range-separated hybrid and a functional with nonlocal correlation run on routes \
             that build product grids of their own (the nonlocal term's among them); the two \
             schemes are not mixed in one energy. Drop engine.grid_scheme",
        ));
    }
    // The molecular table says what the job names; a name it does not know
    // is refused by the resolver in its own words.
    let Ok(Some((label, functional))) = crate::execute::select_functional(spec, &mut Vec::new())
    else {
        return Ok(());
    };
    if functional.range_separation().is_some() || functional.nonlocal_correlation().is_some() {
        return Err(refuse(
            format!("{subject} with the functional {label}"),
            "a range-separated hybrid and a functional with nonlocal correlation run on routes \
             that build product grids of their own; drop engine.grid_scheme",
        ));
    }
    if functional.lebedev_grid() == LebedevGrid::NotValidated {
        return Err(refuse(
            format!("{subject} with the functional {label}"),
            "the functional has a grid floor that was measured on the product grid only, and no \
             measurement at a floor of the Lebedev scheme exists for it. Drop engine.grid_scheme, \
             or name a functional validated on the scheme (a local, gradient-corrected or \
             global-hybrid functional, the r2SCAN family, B97M-D4)",
        ));
    }
    Ok(())
}

/// Write the scheme into the canonical document: `"lebedev"` for a job that
/// names it, absence for every other, the product scheme spelled out
/// included.
pub(crate) fn write_back(spec: &JobSpec, canonical: &mut JobSpec) {
    canonical.engine.grid_scheme = requested(spec).then(|| SCHEMES[1].to_owned());
}

/// The record of a quadrature built on `scheme`, for a result.
pub(crate) fn record(
    grid: GridSettings,
    scheme: GridScheme,
    points: Option<usize>,
    floor: Option<(usize, u32)>,
) -> QuadratureGrid {
    let mut record = crate::mean_field::quadrature(grid, points, floor);
    if scheme == GridScheme::Lebedev {
        // The rule of an unpruned shell: the setting's degree, as the
        // builder takes it.
        let degree = if grid.prune {
            grid.angular_degree.max(5)
        } else {
            grid.angular_degree
        };
        record.scheme = Some(SCHEMES[1].to_owned());
        record.lebedev_rule_points = lebedev::rule_len(degree);
        record.product_rule_points = Some(sphere::rule_len(degree));
        record.light_element_radial = Some(radial::shells(grid.radial, 1));
    }
    record
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    let r2scan = qemicore_dft::functional::r2scan::LEBEDEV_GRID_FLOOR;
    let b97m = qemicore_dft::functional::b97m_v::LEBEDEV_GRID_FLOOR;
    serde_json::json!({
        "member": FIELD,
        "values": SCHEMES,
        "default": SCHEMES[0],
        "library": "qemicore_dft::grid::GridScheme, qemicore_dft::contribution::XcContribution::new_under",
        "lebedev": "Lebedev spheres with positive weights, exact at least to the setting's degree and nearest in size to the Gauss product rule of that degree (settings 17, 29 and 41 take 170, 434 and 974 points where the product rule has 162, 450 and 882); uniform-node Mura-Knowles shells, five sixths of them on hydrogen and helium; Becke's partition; each atom's points in Morton order. The warm-up twin of the SCF stays the coarse product grid",
        "trade": TRADE,
        "request": "a molecular Kohn-Sham single-point energy (method.method HF, RHF or UHF with method.functional or method.xc, task.prop = energy) with engine.grid, engine.fock, method.dispersion and SCF controls",
        "validated": {
            "any_grid": "local, gradient-corrected and global-hybrid functionals (every functional without a product-grid floor)",
            "r2scan_family": {"functionals": crate::mean_field::R2SCAN_FAMILY, "floor": [r2scan.radial, r2scan.angular_degree]},
            "b97m_d4": {"functionals": [crate::mean_field::B97M_D4], "floor": [b97m.radial, b97m.angular_degree]},
            "properties": ["energy"]
        },
        "grid_rule": "as on the product grid, with the scheme's floors: an absent engine.grid resolves to the functional's floor on the scheme raised to the default grid and is written back; a named grid below it is refused",
        "written_back": "only when it names lebedev; product is written as absent",
        "reported": "diag.mean_field.xc_grid: the grid that ran with scheme = lebedev, its point count, the Lebedev rule's points at the angular setting beside the product rule's, the shells on hydrogen and helium, and the functional's floor on the scheme",
        "plan": "the memory figure counts the points the scheme's builder visits (GridSettings::pruned_points_under, max_points_under)",
        "refused": "every task.prop but energy (gradients, Hessians, response, excited states: not validated on the scheme); SCAN and every functional whose floor was measured on the product grid only; range-separated hybrids and functionals with nonlocal correlation (wB97M-V, wB97X-V, wB97X-D4, B97M-V: their routes build product grids of their own); double hybrids, density-corrected energies, MC-PDFT, RPA, the basis-set correction and correlated methods; cells, ECP, X2C, solvent and embedding; engine.exchange, engine.screening, engine.coulomb, engine.certify; basis-set ladders and the contract; a job without a functional",
        "not_default": true
    })
}
