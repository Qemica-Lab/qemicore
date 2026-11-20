//! The MP2 method term against full CI.
//!
//! MP2's error budget says the residual is "half the correlation energy" — a
//! heuristic, labelled as one, because nothing in the build measured it. For
//! systems small enough to diagonalise, something can: full CI in the same
//! basis is the exact answer, and `E_MP2 − E_FCI` is the error the term is
//! trying to bracket.
//!
//! What is fitted is the **fraction** of the correlation energy that the
//! error is, not the error itself: an absolute interval from systems of two
//! to four electrons would say nothing about a molecule with forty. The
//! fraction is dimensionless, it is what the heuristic already claims (a half),
//! and it is what the term multiplies by this job's own correlation energy.
//!
//! The set is small and it is not a benchmark suite: eight system-basis pairs
//! within ten qubits, the same ones `tests/budget_coverage.rs` measures
//! coverage on. The `reference_note` in the output says so, and the term it
//! feeds says `Calibrated` with that coverage rather than implying a survey
//! that has not happened.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::{Mp2Settings, ao2mo, mp2};
use qemicore_ints::MdEngine;
use qemicore_mol::io;
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;
use qemicore_scf::driver::{ScfSettings, prepare};
use qemicore_scf::rhf;
use qemicore_uq::calibration::{Calibration, ErrorModel};

/// Where the fitted model goes.
pub(crate) const OUTPUT: &str = "data/benchmarks/fci-mp2-calibration.json";

/// One system in the set: closed shell, small enough to diagonalise.
struct System {
    name: &'static str,
    geom: &'static str,
    charge: i32,
    bases: &'static [&'static str],
    /// Whether the system is single-reference, and so inside the distribution
    /// the fit describes. A multireference system is measured and printed but
    /// left out of the interval: perturbation theory around one determinant
    /// has nothing to say where two are degenerate, and folding that into the
    /// same interval would widen it past usefulness while still not covering
    /// the case it came from.
    single_reference: bool,
}

/// The eight system-basis pairs within ten qubits, as the coverage gate runs
/// them.
const SYSTEMS: &[System] = &[
    System {
        name: "H2",
        geom: "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
        charge: 0,
        single_reference: true,
        bases: &["STO-3G", "6-31G"],
    },
    System {
        name: "HeH+",
        geom: "2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n",
        charge: 1,
        single_reference: true,
        bases: &["STO-3G", "6-31G"],
    },
    System {
        name: "H3+",
        geom: "3\nH3+\nH 0 0 0\nH 0.87 0 0\nH 0.435 0.7534 0\n",
        charge: 1,
        single_reference: true,
        bases: &["STO-3G"],
    },
    System {
        name: "He",
        geom: "1\nHe\nHe 0 0 0\n",
        charge: 0,
        single_reference: true,
        bases: &["6-31G", "cc-pVDZ"],
    },
    System {
        name: "Be",
        geom: "1\nBe\nBe 0 0 0\n",
        charge: 0,
        single_reference: true,
        bases: &["STO-3G"],
    },
    // Twelve qubits: a 4096-dimensional diagonalisation each, seconds rather
    // than milliseconds. They are here because eight residuals cannot support
    // a 90% conformal interval — the fitter refuses, correctly — and because
    // three of them carry the static correlation that MP2 misses worst.
    System {
        name: "H3+",
        geom: "3\nH3+\nH 0 0 0\nH 0.87 0 0\nH 0.435 0.7534 0\n",
        charge: 1,
        single_reference: true,
        bases: &["6-31G"],
    },
    System {
        name: "LiH",
        geom: "2\nLiH\nLi 0 0 0\nH 0 0 1.6\n",
        charge: 0,
        single_reference: true,
        bases: &["STO-3G"],
    },
    System {
        name: "BeH+",
        geom: "2\nBeH+\nBe 0 0 0\nH 0 0 1.31\n",
        charge: 1,
        single_reference: true,
        bases: &["STO-3G"],
    },
    // Square H4: the textbook static-correlation case, where the two lowest
    // determinants are degenerate and perturbation theory has nothing to
    // perturb around.
    System {
        name: "H4",
        geom: "4\nH4\nH 0 0 0\nH 1.23 0 0\nH 1.23 1.23 0\nH 0 1.23 0\n",
        charge: 0,
        single_reference: false,
        bases: &["STO-3G"],
    },
];

/// One system-basis pair inside the fit, with the geometry it was run at.
pub(crate) struct Fitted {
    pub(crate) name: &'static str,
    pub(crate) basis: &'static str,
    pub(crate) geom: &'static str,
    pub(crate) charge: i32,
}

/// The pairs inside the fit, in the order [`run`] fits them and the
/// calibration's `reactions` lists them: what [`super::envelope`] derives the
/// model's geometry envelope from. A system left out of the fit is left out
/// here.
pub(crate) fn fitted() -> Vec<Fitted> {
    SYSTEMS
        .iter()
        .filter(|system| system.single_reference)
        .flat_map(|system| {
            system.bases.iter().map(|basis| Fitted {
                name: system.name,
                basis,
                geom: system.geom,
                charge: system.charge,
            })
        })
        .collect()
}

/// The MP2 correlation energy and the exact one, in Hartree.
fn correlations(geom: &str, charge: i32, basis_name: &str) -> Result<(f64, f64)> {
    let ctx = Ctx::new();
    let mol = io::parse(geom, io::Format::Xyz, charge, 1)?;
    let basis = BasisSet::build(basis_name, &mol)?;
    let engine = MdEngine::new();
    let occupied = mol.n_occupied_closed_shell()?;
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default())?;
    let prepared = prepare(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        occupied,
    )?;
    let eri = prepared.eri.as_dense().ok_or_else(|| QError::Internal {
        location: "calibrate::fci".into(),
        message: "the dense array is what full CI needs".into(),
    })?;
    let approximate = mp2::run(
        &ctx,
        eri,
        &scf.coefficients,
        &scf.orbital_energies,
        occupied,
        Mp2Settings::default(),
    )?
    .correlation;
    let two_body = ao2mo::full(&ctx, eri, &scf.coefficients)?;
    let one_body = ao2mo::one_electron(&prepared.h_core, &scf.coefficients)?;
    let h = jordan_wigner::hamiltonian(&one_body, &two_body)?;
    let (electronic, _) = ground_state_in_sector(&ctx, &h, 2 * occupied, 0)?;
    let exact = electronic + prepared.e_nuclear - scf.energy_total;
    Ok((approximate, exact))
}

/// Run the set, fit the fraction, write the file.
///
/// # Errors
/// Any run's failure, a fit over too few residuals for the coverage, or the
/// write.
pub(crate) fn run(root: &Path, coverage: f64) -> Result<()> {
    let mut residuals = Vec::new();
    let mut names = Vec::new();
    let mut outside = Vec::new();
    let mut table = String::new();
    for system in SYSTEMS {
        for basis in system.bases {
            let (approximate, exact) = correlations(system.geom, system.charge, basis)?;
            // How much MP2 missed, as a multiple of what MP2 itself found —
            // the quantity a run knows, since the exact energy is what it
            // does not have. Positive when MP2 recovers too little, which is
            // the usual way.
            let fraction = (exact - approximate) / approximate;
            if system.single_reference {
                residuals.push(fraction);
                names.push(format!("{}/{basis}", system.name));
            } else {
                outside.push(format!(
                    "{}/{basis} at {fraction:+.2}",
                    system.name,
                    basis = basis
                ));
            }
            let _ = writeln!(
                table,
                "{:<8} {:<8} {:>14.8} {:>14.8} {:>+9.3}  {}",
                system.name,
                basis,
                approximate,
                exact,
                fraction,
                if system.single_reference {
                    "fitted"
                } else {
                    "multireference, outside the fit"
                }
            );
        }
    }
    eprintln!(
        "calibrate: correlation energies (Hartree): MP2, full CI, the miss as a multiple \
         of MP2's own\n{table}"
    );
    let model = ErrorModel::fit(
        "MP2",
        "any",
        "full CI in the same basis",
        "the miss as a multiple of MP2's own correlation energy",
        residuals,
        coverage,
    )?;
    eprintln!(
        "calibrate: MP2 vs full CI: median {:+.3} of the correlation energy, ±{:.3} at {:.0}% \
         ({} systems)",
        model.median,
        model.half_width,
        100.0 * coverage,
        model.residuals.len()
    );
    let mut models = BTreeMap::new();
    models.insert(Calibration::key("MP2", "any"), model);
    let calibration = Calibration {
        schema: super::SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        reference: "full CI".into(),
        reference_note: format!(
            "How much MP2 misses, as a multiple of the correlation energy MP2 itself finds, \
             against full CI in the same basis. A multiple and not an energy, because an \
             absolute interval from two to four electrons would say nothing about forty, and \
             because the correlation energy is what a run has when the exact one is what it \
             does not. Fitted over {} single-reference system-basis pairs within twelve \
             qubits: {}. Left out of the fit and reported instead: {}. That exclusion is the \
             limit of the model rather than a convenience — where two determinants are \
             degenerate, perturbation theory around one of them has nothing to perturb, and \
             an interval wide enough to cover square H4 would be useless everywhere else \
             while still not being a statement about multireference systems. A job whose \
             reference is not dominant is outside this distribution and the term does not \
             cover it; nothing in this build detects that yet, which is the open item.",
            names.len(),
            names.join(", "),
            outside.join(", ")
        ),
        reactions: names,
        models,
    };
    let out = root.join(OUTPUT);
    std::fs::write(&out, calibration.to_json()? + "\n")
        .map_err(|e| QError::io(out.display().to_string(), &e))?;
    eprintln!("calibrate: wrote {}", out.display());
    Ok(())
}
