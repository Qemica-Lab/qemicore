//! A joint calibration, with a parameter posterior, of the density-based
//! (SCCS) continuum that the molecular and plane-wave engines share
//! (`qemicore_solv::sccs`), against FreeSolv hydration free energies.
//!
//! Run once, in release, never as a test:
//!
//! ```text
//! cargo run --release --offline -p qemicore-uq --example sccs_joint_fit -- data/solvation/freesolv
//! ```
//!
//! # What it fits
//!
//! The four shared parameters `θ = (ln ρ_min, ln ρ_max, γ, β)` — the density
//! thresholds of the switch (in logarithms, so that a Gaussian posterior
//! cannot reach a negative density), the surface tension in dyn/cm and the
//! pressure in GPa — starting from the `fitg03+β` set of Andreussi, Dabo and
//! Marzari (2012) with a broad Gaussian prior about it. The data are the
//! FreeSolv molecules of H, C, N and O with one to `QEMICORE_FIT_MAX_HEAVY`
//! heavy atoms (default 3: 18 molecules; 4 gives 39), split deterministically into training (three in four, by sorted id) and
//! held-out molecules. Each molecule is computed with the molecular engine:
//! RHF in the given basis, gas phase and in the continuum, at the FreeSolv
//! geometry, `ΔG = E(solvated) − E(gas)`.
//!
//! # The Jacobian costs no self-consistent field
//!
//! The solvated SCF energy is stationary in the density, so the derivative
//! of `ΔG` in a parameter is the explicit derivative of the continuum term at
//! the converged density (Hellmann–Feynman): exactly `S` for `γ` and `V` for
//! `β`, and a central difference of the term at fixed density for the two
//! thresholds. Each Gauss–Newton step therefore costs one solvated SCF per
//! molecule, and `qemicore_uq::posterior` turns the step's predictions and
//! Jacobian into the linearised posterior, with the model discrepancy fitted
//! by evidence.
//!
//! # What is missing
//!
//! The report's plan was a joint fit to molecular hydration energies and
//! interfacial observables (capacitances, potentials of zero charge). No
//! interfacial data set is in the repository and none was cheaply
//! computable here, so this fit uses (a) alone; the posterior it prints is
//! the molecular half of the joint posterior and says nothing about slabs.
//!
//! Environment: `QEMICORE_FIT_BASIS` (default `6-31g*`),
//! `QEMICORE_FIT_SPACING` (Bohr, default 0.25: the egg-box error of the
//! switching layer is 0.5 kcal/mol for water at 0.35), `QEMICORE_FIT_STEPS` (default 3),
//! `QEMICORE_FIT_MAX_HEAVY` (default 3), `QEMICORE_FIT_LIMIT` (largest number
//! of molecules, default all).

#![allow(
    clippy::cast_precision_loss,
    clippy::single_match_else,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a driver: counts to floats for averages, one long main, progress on stdout, small fixed tables indexed in parallel"
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::sccs::molecular::{
    self, Continuum, HARTREE_PER_BOHR2_PER_DYN_CM, HARTREE_PER_BOHR3_PER_GPA, Parameters, Settings,
};
use qemicore_uq::posterior::{self, Data, Discrepancy, Linearisation, Posterior, Prior};

const KCAL: f64 = 627.509_474_063_1;

/// Step in `ln ρ` of the central differences of the threshold derivatives.
const LOG_STEP: f64 = 0.05;

struct Case {
    id: String,
    name: String,
    experiment: f64,
    uncertainty: f64,
    held_out: bool,
    molecule: Molecule,
    basis: BasisSet,
    gas: f64,
    continuum: Option<Continuum>,
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "freesolv".into(),
        message: message.into(),
    }
}

fn read(dir: &Path) -> Result<Vec<(String, String, f64, f64, Vec<(String, [f64; 3])>)>> {
    let database = std::fs::read_to_string(dir.join("database.txt"))
        .map_err(|e| invalid(format!("database.txt: {e}")))?;
    let mut entries = BTreeMap::new();
    for line in database
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let fields: Vec<&str> = line.split(';').map(str::trim).collect();
        if fields.len() < 5 {
            return Err(invalid(format!("short line: {line}")));
        }
        let value: f64 = fields[3].parse().map_err(|_| invalid(line.to_string()))?;
        let sigma: f64 = fields[4].parse().map_err(|_| invalid(line.to_string()))?;
        entries.insert(fields[0].to_string(), (fields[2].to_string(), value, sigma));
    }
    let geometries = std::fs::read_to_string(dir.join("geometries.xyz"))
        .map_err(|e| invalid(format!("geometries.xyz: {e}")))?;
    let lines: Vec<&str> = geometries.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim().is_empty() {
            i += 1;
            continue;
        }
        let count: usize = lines[i]
            .trim()
            .parse()
            .map_err(|_| invalid(lines[i].to_string()))?;
        let id = lines[i + 1].trim().to_string();
        let mut atoms = Vec::with_capacity(count);
        for line in &lines[i + 2..i + 2 + count] {
            let f: Vec<&str> = line.split_whitespace().collect();
            let r = [f[1], f[2], f[3]].map(|x| x.parse::<f64>().unwrap_or(f64::NAN));
            atoms.push((f[0].to_string(), r));
        }
        i += 2 + count;
        if let Some((name, value, sigma)) = entries.get(&id) {
            out.push((id, name.clone(), *value, *sigma, atoms));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn parameters(theta: &[f64]) -> Parameters {
    Parameters {
        rho_min: theta[0].exp(),
        rho_max: theta[1].exp(),
        surface_tension: theta[2] * HARTREE_PER_BOHR2_PER_DYN_CM,
        pressure: theta[3] * HARTREE_PER_BOHR3_PER_GPA,
        ..Parameters::water()
    }
}

fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

/// `ΔG` in kcal/mol and its Jacobian in the four parameters, for one case.
fn evaluate(
    ctx: &Ctx,
    case: &mut Case,
    theta: &[f64],
    spacing: f64,
    scf: ScfSettings,
) -> Result<(f64, Vec<f64>)> {
    let engine = MdEngine::new();
    let p = parameters(theta);
    let continuum = match &case.continuum {
        Some(c) => c.with_parameters(p),
        None => {
            let settings = Settings {
                spacing,
                ..Settings::new(p)
            };
            molecular::run(ctx, &case.molecule, &case.basis, settings)?
        }
    };
    let solvated = rhf::run_with(
        ctx,
        &case.molecule,
        &case.basis,
        &engine,
        scf,
        Some(&continuum),
    )?;
    let report = continuum.report(ctx, &solvated.density)?;
    let mut jacobian = vec![0.0; 4];
    for (k, slot) in jacobian.iter_mut().enumerate().take(2) {
        let at = |shift: f64| -> Result<f64> {
            let mut moved = theta.to_vec();
            moved[k] += shift;
            Ok(continuum
                .with_parameters(parameters(&moved))
                .report(ctx, &solvated.density)?
                .total)
        };
        *slot = (at(LOG_STEP)? - at(-LOG_STEP)?) / (2.0 * LOG_STEP) * KCAL;
    }
    jacobian[2] = report.surface * HARTREE_PER_BOHR2_PER_DYN_CM * KCAL;
    jacobian[3] = report.volume * HARTREE_PER_BOHR3_PER_GPA * KCAL;
    let change = (solvated.energy_total - case.gas) * KCAL;
    if case.continuum.is_none() {
        case.continuum = Some(continuum);
    }
    Ok((change, jacobian))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(
        args.get(1)
            .map_or("data/solvation/freesolv", String::as_str),
    )
    .to_path_buf();
    let basis_name = env("QEMICORE_FIT_BASIS", "6-31g*");
    let spacing: f64 = env("QEMICORE_FIT_SPACING", "0.25").parse().unwrap_or(0.25);
    let steps: usize = env("QEMICORE_FIT_STEPS", "3").parse().unwrap_or(3);
    let max_heavy: usize = env("QEMICORE_FIT_MAX_HEAVY", "3").parse().unwrap_or(3);
    let limit: usize = env("QEMICORE_FIT_LIMIT", "1000").parse().unwrap_or(1000);
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    // The energy is variational: a DIIS residual of 1e-6 leaves it accurate
    // far below the fit's resolution, and the continuum makes the last
    // decades slow.
    let scf = ScfSettings {
        convergence: 1e-6,
        max_iterations: 200,
        ..ScfSettings::default()
    };

    let mut cases = Vec::new();
    for (index, (id, name, value, sigma, atoms)) in read(&dir)?
        .into_iter()
        .filter(|(_, _, _, _, atoms)| {
            let heavy = atoms.iter().filter(|(e, _)| e != "H").count();
            atoms
                .iter()
                .all(|(e, _)| ["H", "C", "N", "O"].contains(&e.as_str()))
                && (1..=max_heavy).contains(&heavy)
        })
        .take(limit)
        .enumerate()
    {
        let molecule = Molecule::new(
            atoms
                .iter()
                .map(|(e, r)| Atom::new(e, Point::angstrom(r[0], r[1], r[2])))
                .collect::<Result<_>>()?,
            0,
            1,
        )?;
        let basis = BasisSet::build(&basis_name, &molecule)?;
        let gas = rhf::run(&ctx, &molecule, &basis, &engine, scf)?.energy_total;
        cases.push(Case {
            id,
            name,
            experiment: value,
            uncertainty: sigma,
            held_out: index % 4 == 3,
            molecule,
            basis,
            gas,
            continuum: None,
        });
    }
    println!(
        "{} molecules ({} held out), RHF/{basis_name}, grid {spacing} Bohr",
        cases.len(),
        cases.iter().filter(|c| c.held_out).count()
    );

    let prior = Prior {
        mean: vec![1e-4_f64.ln(), 5e-3_f64.ln(), 50.0, -0.35],
        sd: vec![1.0, 1.0, 30.0, 0.3],
    };
    let mut theta = prior.mean.clone();
    let mut last: Option<(Posterior, Vec<f64>, Vec<Vec<f64>>)> = None;
    for step in 0..=steps {
        let start = Instant::now();
        let mut predicted = Vec::new();
        let mut jacobian = Vec::new();
        for case in &mut cases {
            let start = Instant::now();
            // A solvated SCF that does not converge (the discretised
            // continuum can leave DIIS in a two-cycle at some parameters) drops
            // the molecule from this step rather than ending the fit.
            let (g, j) = match evaluate(&ctx, case, &theta, spacing, scf) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("  {} {}: dropped from this step: {e}", case.id, case.name);
                    (f64::NAN, vec![0.0; 4])
                }
            };
            eprintln!(
                "  {} {}: {g:.3} kcal/mol ({:?})",
                case.id,
                case.name,
                start.elapsed()
            );
            predicted.push(g);
            jacobian.push(j);
        }
        let train: Vec<usize> = (0..cases.len())
            .filter(|&i| !cases[i].held_out && predicted[i].is_finite())
            .collect();
        let observed: Vec<f64> = train.iter().map(|&i| cases[i].experiment).collect();
        let sigma: Vec<f64> = train.iter().map(|&i| cases[i].uncertainty).collect();
        let f: Vec<f64> = train.iter().map(|&i| predicted[i]).collect();
        let jac: Vec<Vec<f64>> = train.iter().map(|&i| jacobian[i].clone()).collect();
        let post = posterior::run(
            &ctx,
            &Data {
                observed: &observed,
                sigma: &sigma,
            },
            &prior,
            &Linearisation {
                parameters: &theta,
                predicted: &f,
                jacobian: &jac,
            },
            Discrepancy::Evidence {
                low: 0.05,
                high: 10.0,
            },
            if step == 0 { 0.5 } else { 0.0 },
        )?;
        let rms = |held: bool| {
            let errors: Vec<f64> = (0..cases.len())
                .filter(|&i| cases[i].held_out == held && predicted[i].is_finite())
                .map(|i| predicted[i] - cases[i].experiment)
                .collect();
            (errors.iter().map(|e| e * e).sum::<f64>() / errors.len().max(1) as f64).sqrt()
        };
        println!(
            "step {step} at theta = (rho_min {:.3e}, rho_max {:.3e}, gamma {:.2} dyn/cm, beta {:.3} GPa): train RMS {:.3}, held-out RMS {:.3} kcal/mol, discrepancy {:.3}, step/sd {:?}, {:?}",
            theta[0].exp(),
            theta[1].exp(),
            theta[2],
            theta[3],
            rms(false),
            rms(true),
            post.discrepancy,
            post.step
                .iter()
                .zip(&post.sd)
                .map(|(s, d)| format!("{:.2}", s / d))
                .collect::<Vec<_>>(),
            start.elapsed()
        );
        let converged = post
            .step
            .iter()
            .zip(&post.sd)
            .all(|(s, d)| (s / d).abs() < 0.1);
        if step == steps || converged {
            last = Some((post, predicted, jacobian));
            break;
        }
        theta.clone_from(&post.mean);
    }
    let Some((post, predicted, jacobian)) = last else {
        return Ok(());
    };

    println!("\nposterior at the last linearisation (theta* = linearised_at + step):");
    let names = ["ln rho_min", "ln rho_max", "gamma (dyn/cm)", "beta (GPa)"];
    for a in 0..4 {
        println!(
            "  {:<15} mean {:>9.4} sd {:>8.4}   corr {:?}",
            names[a],
            post.mean[a],
            post.sd[a],
            post.correlation[a]
                .iter()
                .map(|c| format!("{c:+.2}"))
                .collect::<Vec<_>>()
        );
    }
    println!(
        "  rho_min {:.3e} (x/÷ {:.2}), rho_max {:.3e} (x/÷ {:.2}); discrepancy {:.3} kcal/mol; log evidence {:.3}",
        post.mean[0].exp(),
        post.sd[0].exp(),
        post.mean[1].exp(),
        post.sd[1].exp(),
        post.discrepancy,
        post.log_evidence
    );
    println!(
        "\nper molecule (kcal/mol): computed at theta_k, moved to theta*, parameter sd, total sd, experiment"
    );
    let mut inside = (0, 0);
    let mut held_errors = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        if !predicted[i].is_finite() {
            println!(
                "  {:<16} {:<28} dropped (SCF did not converge)",
                case.id, case.name
            );
            continue;
        }
        let p = post.predict(predicted[i], &jacobian[i])?;
        let error = p.mean - case.experiment;
        if case.held_out {
            held_errors.push(error);
            inside.1 += 1;
            if error.abs() <= 1.96 * (p.total_sd.powi(2) + case.uncertainty.powi(2)).sqrt() {
                inside.0 += 1;
            }
        }
        println!(
            "  {:<16} {:<28} {:>7.2} {:>7.2} {:>6.3} {:>6.3} {:>7.2}{}",
            case.id,
            case.name,
            predicted[i],
            p.mean,
            p.parameter_sd,
            p.total_sd,
            case.experiment,
            if case.held_out { "  (held out)" } else { "" }
        );
    }
    let held_rms =
        (held_errors.iter().map(|e| e * e).sum::<f64>() / held_errors.len().max(1) as f64).sqrt();
    println!(
        "\nheld out: RMS {held_rms:.3} kcal/mol at theta* (linearised), {}/{} inside their 95% total interval",
        inside.0, inside.1
    );
    Ok(())
}
