//! The calibration driver of the pseudopotential error term
//! (`qemicore_resource::materials::pseudopotential`).
//!
//! Runs this repository's plane-wave engine (`qemicore-pw`) with the bundled
//! PseudoDojo potentials (`data/pseudo`) on a small set of elemental crystals
//! of the ACWF unaries set, at the seven volumes the ACWF Quantum ESPRESSO
//! PseudoDojo-0.4 run used, fits each equation of state, and compares it by
//! Δ, ε and ν with the ACWF all-electron average and with that Quantum
//! ESPRESSO run (same pseudopotential family and version, so the second
//! comparison isolates this engine's own numerical error). It writes the
//! measured table that the library reads.
//!
//! Run once, in release, never as a test:
//!
//! ```text
//! cargo run --release --offline -p qemicore-resource \
//!     --example acwf_calibration -- calibrate data/acwf/calibration/pw-pd04-unaries.json
//! ```
//!
//! `probe <system> <cutoff Ha> <k spacing 1/Å> <cold width Ha>` times one
//! self-consistent run at the central volume; `eos <system> <cutoff Ha>
//! <k spacing 1/Å> <cold width Ha>` runs and compares one equation of state.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "a driver: small fixed tables, mesh sizes from ceilings of positive lengths"
)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Lattice, Site, kpoints::Centering, pseudo::Loaded};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings, Symmetry},
    species::Species,
};
use qemicore_resource::materials::eos::{self, ANGSTROM_PER_BOHR, BirchMurnaghan, EV_PER_HARTREE};
use serde_json::Value;

/// One calibration system and the numerical settings it is run at.
#[derive(Debug, Clone, Copy)]
struct Plan {
    system: &'static str,
    cutoff_ha: f64,
    k_spacing: f64,
    width_ha: f64,
}

/// Cold-smearing width of every run, Hartree.
const WIDTH: f64 = 0.01;

/// The calibration set: the cheapest potentials of the bundle (lowest cutoff
/// hints), every structure of silicon and three of aluminium, and the simple
/// cubic phases of phosphorus and sulphur. Cutoffs are each potential's
/// PseudoDojo "normal" hint (data/pseudo/manifest.json); the k spacing (2π
/// included, 1/Å) — 0.3 for the insulator, 0.22 for the metals — and the
/// width are this driver's choice, measured by the checks below. Chosen so
/// that the whole run stays near twenty minutes on fourteen cores.
const PLAN: [Plan; 9] = [
    plan("Si-X/Diamond", 18.0, 0.30),
    plan("Si-X/FCC", 18.0, 0.22),
    plan("Si-X/BCC", 18.0, 0.22),
    plan("Si-X/SC", 18.0, 0.22),
    plan("Al-X/FCC", 20.0, 0.22),
    plan("Al-X/BCC", 20.0, 0.22),
    plan("Al-X/SC", 20.0, 0.22),
    plan("P-X/SC", 22.0, 0.22),
    plan("S-X/SC", 26.0, 0.22),
];

const fn plan(system: &'static str, cutoff_ha: f64, k_spacing: f64) -> Plan {
    Plan {
        system,
        cutoff_ha,
        k_spacing,
        width_ha: WIDTH,
    }
}

/// Systems rerun with the cutoff times the first factor and the k spacing
/// times the second, to measure how far the production settings are from
/// their own limit: one insulator, one metal. The width is not varied.
const CHECKS: [(&str, f64, f64); 2] = [("Si-X/Diamond", 1.25, 0.75), ("Al-X/FCC", 1.25, 0.75)];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/acwf")
}

fn read(name: &str) -> Value {
    let path = data_dir().join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn number(value: &Value, what: &str) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("{what} is not a number"))
}

/// Reference equation of state per atom from an ACWF entry.
fn reference(entry: &Value) -> BirchMurnaghan {
    let atoms = number(&entry["num_atoms_in_sim_cell"], "atoms");
    let fit = &entry["BM_fit_data"];
    BirchMurnaghan::new(
        number(&fit["min_volume"], "min_volume") / atoms,
        number(&fit["bulk_modulus_ev_ang3"], "bulk modulus"),
        number(&fit["bulk_deriv"], "bulk_deriv"),
    )
    .expect("reference parameters")
}

fn element(system: &str) -> (&str, u32) {
    let symbol = system.split('-').next().expect("element");
    let z = match symbol {
        "H" => 1,
        "Li" => 3,
        "Be" => 4,
        "B" => 5,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "Na" => 11,
        "Mg" => 12,
        "Al" => 13,
        "Si" => 14,
        "P" => 15,
        "S" => 16,
        "Cl" => 17,
        other => panic!("element {other} not in the driver's table"),
    };
    (symbol, z)
}

/// Crystal of `system` with `volume` Å³ per simulation cell.
fn crystal(ctx: &Ctx, system: &str, volume: f64) -> Result<Crystal> {
    let (_, z) = element(system);
    let structure = system.split('/').nth(1).expect("structure");
    let cell_bohr3 = volume / ANGSTROM_PER_BOHR.powi(3);
    let (rows, sites): ([[f64; 3]; 3], Vec<[f64; 3]>) = match structure {
        "SC" => {
            let a = cell_bohr3.cbrt();
            (
                [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
                vec![[0.0; 3]],
            )
        }
        "FCC" | "Diamond" => {
            let h = 0.5 * (4.0 * cell_bohr3).cbrt();
            let sites = if structure == "FCC" {
                vec![[0.0; 3]]
            } else {
                vec![[0.0; 3], [0.25; 3]]
            };
            ([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]], sites)
        }
        "BCC" => {
            let h = 0.5 * (2.0 * cell_bohr3).cbrt();
            ([[-h, h, h], [h, -h, h], [h, h, -h]], vec![[0.0; 3]])
        }
        other => panic!("structure {other} not in the driver's table"),
    };
    let lattice = Lattice::new(rows.map(|v| v.map(Length::bohr)))?;
    Crystal::new(
        ctx,
        lattice,
        [true; 3],
        sites
            .into_iter()
            .map(|fractional| Site { z, fractional })
            .collect(),
    )
}

/// Γ-centred divisions with at most `spacing` (1/Å, 2π included) between
/// points along each reciprocal vector of the cell at `volume`, rounded up to
/// an odd number. Odd: on silicon fcc at 18 Ha and a 0.01 Ha cold width the
/// even 12×12×12 mesh left a drift of 6 meV/atom across the seven volumes
/// against Quantum ESPRESSO (Δ 1.75 meV/atom), the odd 13×13×13 mesh at the
/// same cost 1 meV/atom (Δ 0.32), measured with the `eos` mode below.
fn divisions(ctx: &Ctx, system: &str, volume: f64, spacing: f64) -> Result<[u32; 3]> {
    let crystal = crystal(ctx, system, volume)?;
    let b = crystal.lattice().reciprocal_vectors();
    Ok(std::array::from_fn(|i| {
        let length = b[i].iter().map(|x| x * x).sum::<f64>().sqrt() / ANGSTROM_PER_BOHR;
        let n = ((length / spacing).ceil() as u32).max(1);
        if n.is_multiple_of(2) { n + 1 } else { n }
    }))
}

/// Potentials named by `QEMICORE_SPECIES` (comma-separated native `.qpp`
/// files, one per element), replacing the bundled set for every element they
/// cover; `None` when the variable is unset. Read once.
fn external_species() -> Option<&'static [Species]> {
    static SPECIES: OnceLock<Option<Vec<Species>>> = OnceLock::new();
    SPECIES
        .get_or_init(|| {
            let list = std::env::var("QEMICORE_SPECIES").ok()?;
            let ctx = Ctx::new();
            Some(
                list.split(',')
                    .map(|path| {
                        let text =
                            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
                        let loaded =
                            Loaded::parse(&ctx, &text).unwrap_or_else(|e| panic!("{path}: {e}"));
                        let species = Species::from_document(loaded.document())
                            .unwrap_or_else(|e| panic!("{path}: {e}"));
                        eprintln!(
                            "species {} from {path} (z_valence {})",
                            species.symbol, species.z_valence
                        );
                        species
                    })
                    .collect(),
            )
        })
        .as_deref()
}

/// One self-consistent ground state, warm-started from `previous` when given,
/// with [`external_species`] when set: elements they do not cover keep the
/// bundled potential.
fn solve(
    ctx: &Ctx,
    crystal: &Crystal,
    controls: &Settings,
    previous: Option<&scf::Ground>,
) -> Result<scf::Ground> {
    let Some(external) = external_species() else {
        return match previous {
            Some(before) => scf::run_from(ctx, crystal, &Pbe, controls, before),
            None => scf::run(ctx, crystal, &Pbe, controls),
        };
    };
    let mut numbers: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    numbers.sort_unstable();
    numbers.dedup();
    let mut species: Vec<Species> = Vec::new();
    for z in numbers {
        let bundled = Species::bundled(ctx, z)?;
        match external
            .iter()
            .find(|s| s.symbol.trim() == bundled.symbol.trim())
        {
            Some(s) => species.push(s.clone()),
            None => species.push(bundled),
        }
    }
    scf::run_with_species(ctx, crystal, &species, &Pbe, controls, previous)
}

fn settings(cutoff_ha: f64, divisions: [u32; 3], width_ha: f64) -> Settings {
    let mut settings = Settings::new(Energy::hartree(cutoff_ha), divisions);
    settings.kmesh.centering = Centering::Gamma;
    settings.occupations = Occupations::Cold { width: width_ha };
    settings.symmetry = Symmetry::SpaceGroup;
    settings.extra_bands = 6;
    settings.max_iterations = 100;
    settings
}

/// Volumes, atoms and central-volume mesh of a system.
fn eos_setup(ctx: &Ctx, system: &str, spacing: f64) -> (Vec<f64>, usize, [u32; 3]) {
    let qe = read("unaries-quantum-espresso-pseudodojo-0.4.json");
    let entry = &qe["systems"][system];
    let atoms = number(&entry["num_atoms_in_sim_cell"], "atoms") as usize;
    let volumes: Vec<f64> = entry["eos_data"]
        .as_array()
        .expect("eos_data")
        .iter()
        .map(|p| number(&p[0], "volume"))
        .collect();
    let central = volumes[volumes.len() / 2];
    let divisions = divisions(ctx, system, central, spacing).expect("mesh");
    (volumes, atoms, divisions)
}

/// Δ in meV/atom of one energy-per-cell curve (Hartree) against the
/// all-electron average and against Quantum ESPRESSO with the same
/// potentials.
fn deltas(ctx: &Ctx, system: &str, volumes: &[f64], atoms: usize, energies: &[f64]) -> (f64, f64) {
    let points: Vec<(f64, f64)> = volumes
        .iter()
        .zip(energies)
        .map(|(v, e)| (v / atoms as f64, e * EV_PER_HARTREE / atoms as f64))
        .collect();
    let ae = reference(&read("unaries-ae-average.json")["systems"][system]);
    let qe = reference(&read("unaries-quantum-espresso-pseudodojo-0.4.json")["systems"][system]);
    let d = |r: &BirchMurnaghan| eos::run(ctx, &points, r).map_or(f64::NAN, |c| c.delta);
    (d(&ae), d(&qe))
}

/// One computed equation of state.
struct Computed {
    atoms: usize,
    divisions: [u32; 3],
    /// `(V Å³/atom, F eV/atom)`.
    points: Vec<(f64, f64)>,
    /// Free energy per cell, Hartree, as computed.
    free_hartree: Vec<f64>,
    cycles: Vec<usize>,
    seconds: f64,
}

fn run_eos(ctx: &Ctx, system: &str, cutoff_ha: f64, spacing: f64, width_ha: f64) -> Computed {
    let qe = read("unaries-quantum-espresso-pseudodojo-0.4.json");
    let entry = &qe["systems"][system];
    let atoms = number(&entry["num_atoms_in_sim_cell"], "atoms") as usize;
    let volumes: Vec<f64> = entry["eos_data"]
        .as_array()
        .expect("eos_data")
        .iter()
        .map(|p| number(&p[0], "volume"))
        .collect();
    let central = volumes[volumes.len() / 2];
    let divisions = divisions(ctx, system, central, spacing).expect("mesh");
    let start = Instant::now();
    let mut points = Vec::new();
    let mut free_hartree = Vec::new();
    let mut cycles = Vec::new();
    // Each volume starts from the converged state of the one before it
    // (`scf::run_from`: its density, and its wavefunctions where the basis
    // allows), unless QEMICORE_COLD_START is set; the converged energies do
    // not depend on the start beyond the SCF tolerance.
    let warm = std::env::var_os("QEMICORE_COLD_START").is_none();
    let mut previous: Option<scf::Ground> = None;
    for &volume in &volumes {
        let crystal = crystal(ctx, system, volume).expect("crystal");
        let controls = settings(cutoff_ha, divisions, width_ha);
        let ground = match previous.as_ref().filter(|_| warm) {
            Some(before) => solve(ctx, &crystal, &controls, Some(before)),
            None => solve(ctx, &crystal, &controls, None),
        }
        .unwrap_or_else(|e| panic!("{system} at {volume} Å³: {e}"));
        assert!(ground.converged, "{system} at {volume} Å³ did not converge");
        free_hartree.push(ground.energies.free);
        cycles.push(ground.history.len());
        points.push((
            volume / atoms as f64,
            ground.energies.free * EV_PER_HARTREE / atoms as f64,
        ));
        previous = Some(ground);
    }
    Computed {
        atoms,
        divisions,
        points,
        free_hartree,
        cycles,
        seconds: start.elapsed().as_secs_f64(),
    }
}

/// Fit and the comparisons against the all-electron average and the Quantum
/// ESPRESSO PseudoDojo-0.4 run, as JSON.
fn compare(ctx: &Ctx, system: &str, computed: &Computed) -> Value {
    let ae = reference(&read("unaries-ae-average.json")["systems"][system]);
    let qe = reference(&read("unaries-quantum-espresso-pseudodojo-0.4.json")["systems"][system]);
    let against = |r: &BirchMurnaghan| eos::run(ctx, &computed.points, r);
    let measures = |c: &eos::Comparison| serde_json::json!({"delta_mev_per_atom": c.delta, "epsilon": c.epsilon, "nu": c.nu});
    match (against(&ae), against(&qe)) {
        (Ok(a), Ok(q)) => serde_json::json!({
            "fit": {
                "volume_a3_per_atom": a.fit.eos.volume,
                "bulk_modulus_ev_per_a3": a.fit.eos.bulk_modulus,
                "bulk_derivative": a.fit.eos.bulk_derivative,
                "minimum_ev_per_atom": a.fit.minimum_energy,
                "residual_rms_ev_per_atom": a.fit.residual_rms,
            },
            "vs_all_electron": measures(&a),
            "vs_quantum_espresso_pseudodojo_0_4": measures(&q),
            // The published pseudopotential error of the same potentials,
            // with Quantum ESPRESSO's converged numerics: ACWF's own numbers.
            "quantum_espresso_pseudodojo_0_4_vs_all_electron": {
                "delta_mev_per_atom": eos::delta(&qe, &ae),
                "epsilon": eos::epsilon(&qe, &ae),
                "nu": eos::nu(&qe, &ae),
            },
        }),
        (a, q) => serde_json::json!({
            "fit_failed": format!("{:?} / {:?}", a.err(), q.err()),
        }),
    }
}

fn record(plan: &Plan, computed: &Computed, comparison: &Value) -> Value {
    serde_json::json!({
        "system": plan.system,
        "atoms": computed.atoms,
        "cutoff_ha": plan.cutoff_ha,
        "k_spacing_per_angstrom": plan.k_spacing,
        "divisions": computed.divisions,
        "smearing": "cold",
        "width_ha": plan.width_ha,
        "points_a3_ev_per_atom": computed.points,
        "free_energy_hartree_per_cell": computed.free_hartree,
        "scf_cycles": computed.cycles,
        "seconds": computed.seconds,
        "comparison": comparison,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ctx = Ctx::new();
    match args.first().map(String::as_str) {
        Some("probe") => {
            let (system, cutoff, spacing, width) = parse(&args);
            let qe = read("unaries-quantum-espresso-pseudodojo-0.4.json");
            let entry = &qe["systems"][system.as_str()];
            let volumes = entry["eos_data"].as_array().expect("eos_data");
            let central = number(&volumes[volumes.len() / 2][0], "volume");
            let divisions = divisions(&ctx, &system, central, spacing).expect("mesh");
            let start = Instant::now();
            let crystal = crystal(&ctx, &system, central).expect("crystal");
            let ground =
                scf::run(&ctx, &crystal, &Pbe, &settings(cutoff, divisions, width)).expect("scf");
            println!(
                "{system}: {cutoff} Ha, mesh {divisions:?}, {} irreducible k, converged {} in {} cycles, F = {:.10} Ha, {:.2} s, H applications {:?}",
                ground.kpoints.len(),
                ground.converged,
                ground.history.len(),
                ground.energies.free,
                start.elapsed().as_secs_f64(),
                ground
                    .history
                    .iter()
                    .map(|i| i.applications)
                    .collect::<Vec<_>>()
            );
        }
        Some("eos") => {
            let (system, cutoff, spacing, width) = parse(&args);
            let computed = run_eos(&ctx, &system, cutoff, spacing, width);
            println!(
                "{system}: mesh {:?}, {:.1} s, cycles {:?}",
                computed.divisions, computed.seconds, computed.cycles
            );
            // Point by point against Quantum ESPRESSO with the same
            // potentials, meV/atom, relative to the first point.
            let qe = read("unaries-quantum-espresso-pseudodojo-0.4.json");
            let theirs = qe["systems"][system.as_str()]["eos_data"]
                .as_array()
                .expect("eos_data");
            let offsets: Vec<f64> = computed
                .points
                .iter()
                .zip(theirs)
                .map(|(p, q)| 1000.0 * (p.1 - number(&q[1], "energy") / computed.atoms as f64))
                .collect();
            let first = offsets[0];
            println!(
                "  this engine minus Quantum ESPRESSO, meV/atom, from the first point: {:?}",
                offsets.iter().map(|o| o - first).collect::<Vec<_>>()
            );
            println!(
                "{}",
                serde_json::to_string_pretty(&compare(&ctx, &system, &computed)).expect("json")
            );
        }
        Some("eos-twoscale") => {
            // eos-twoscale <system> <cutoff Ha> <k spacing 1/Å> <width Ha> <dense n> <dense width Ha> [star ratio]
            let system = args.get(1).expect("system").clone();
            let cutoff: f64 = args[2].parse().expect("cutoff");
            let spacing: f64 = args[3].parse().expect("spacing");
            let width: f64 = args[4].parse().expect("width");
            let dense: u32 = args[5].parse().expect("dense divisions");
            let dense_width: f64 = args[6].parse().expect("dense width");
            // [method]: stars:<ratio> or basis:<grid>:<tolerance>; the
            // default is the reduced basis.
            let method = match args.get(7).map(String::as_str) {
                Some(text) if text.starts_with("stars:") => qemicore_pw::twoscale::Method::Stars {
                    ratio: text[6..].parse().expect("ratio"),
                },
                Some(text) if text.starts_with("basis:") => {
                    let mut parts = text[6..].split(':');
                    qemicore_pw::twoscale::Method::ReducedBasis {
                        grid: parts.next().expect("grid").parse().expect("grid"),
                        tolerance: parts.next().map_or(1e-3, |t| t.parse().expect("tolerance")),
                    }
                }
                _ => qemicore_pw::twoscale::DEFAULT_REDUCED_BASIS,
            };
            let (volumes, atoms, mesh) = eos_setup(&ctx, &system, spacing);
            let start = Instant::now();
            let mut previous: Option<scf::Ground> = None;
            let (mut coarse_free, mut coarse_zero, mut two_free, mut two_zero) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut estimates, mut spreads) = (Vec::new(), Vec::new());
            let mut twoscale_seconds = 0.0;
            for &volume in &volumes {
                let crystal = crystal(&ctx, &system, volume).expect("crystal");
                let controls = settings(cutoff, mesh, width);
                let ground = match previous.as_ref() {
                    Some(before) => solve(&ctx, &crystal, &controls, Some(before)),
                    None => solve(&ctx, &crystal, &controls, None),
                }
                .unwrap_or_else(|e| panic!("{system} at {volume} Å³: {e}"));
                assert!(ground.converged);
                let clock = Instant::now();
                let two = qemicore_pw::twoscale::run(
                    &ctx,
                    &ground,
                    [dense; 3],
                    Occupations::Cold { width: dense_width },
                    method,
                )
                .unwrap_or_else(|e| panic!("two-scale at {volume} Å³: {e}"));
                twoscale_seconds += clock.elapsed().as_secs_f64();
                coarse_free.push(ground.energies.free);
                coarse_zero.push(ground.energies.zero_width);
                two_free.push(two.free);
                two_zero.push(two.zero_width);
                estimates.push(1000.0 * EV_PER_HARTREE * two.quadrature_estimate / atoms as f64);
                spreads.push(
                    1000.0
                        * EV_PER_HARTREE
                        * two
                            .interpolation_spread
                            .or(two.node_error)
                            .unwrap_or(f64::NAN)
                        / atoms as f64,
                );
                if previous.is_none() {
                    println!(
                        "  dense {} irreducible points, basis {} ({method:?})",
                        two.irreducible, two.basis_size
                    );
                }
                previous = Some(ground);
            }
            println!(
                "{system}: coarse mesh {mesh:?} width {width}, dense {dense}^3 width {dense_width}, {:.1} s ({twoscale_seconds:.1} s two-scale)",
                start.elapsed().as_secs_f64()
            );
            for (label, curve) in [
                ("coarse free", &coarse_free),
                ("coarse zero-width", &coarse_zero),
                ("two-scale free", &two_free),
                ("two-scale zero-width", &two_zero),
            ] {
                let (a, q) = deltas(&ctx, &system, &volumes, atoms, curve);
                println!("  {label}: Δ(AE) {a:.4} Δ(QE) {q:.4}");
            }
            println!("  quadrature estimate meV/atom {estimates:?}");
            println!("  interpolation spread (stars) or node error (basis), meV/atom {spreads:?}");
            // Per-atom curves for comparing two runs directly (a semicore
            // teacher and a refitted student share the k-point error).
            let per_atom =
                |curve: &[f64]| -> Vec<f64> { curve.iter().map(|e| e / atoms as f64).collect() };
            println!(
                "  curve V Å³/atom {:?}",
                volumes.iter().map(|v| v / atoms as f64).collect::<Vec<_>>()
            );
            println!("  curve two-scale free Ha/atom {:?}", per_atom(&two_free));
            println!("  curve coarse free Ha/atom {:?}", per_atom(&coarse_free));
        }
        Some("calibrate") => {
            let out = PathBuf::from(args.get(1).expect("output path"));
            let start = Instant::now();
            let mut systems = Vec::new();
            let mut computed_all = Vec::new();
            for plan in &PLAN {
                let computed = run_eos(
                    &ctx,
                    plan.system,
                    plan.cutoff_ha,
                    plan.k_spacing,
                    plan.width_ha,
                );
                let comparison = compare(&ctx, plan.system, &computed);
                eprintln!(
                    "{} done in {:.1} s: {comparison}",
                    plan.system, computed.seconds
                );
                systems.push(record(plan, &computed, &comparison));
                computed_all.push(computed);
            }
            let mut checks = Vec::new();
            for &(system, cutoff_factor, spacing_factor) in &CHECKS {
                let index = PLAN
                    .iter()
                    .position(|p| p.system == system)
                    .expect("a checked system is in the plan");
                let plan = &PLAN[index];
                let base = &computed_all[index];
                let tight = run_eos(
                    &ctx,
                    system,
                    plan.cutoff_ha * cutoff_factor,
                    plan.k_spacing * spacing_factor,
                    plan.width_ha,
                );
                let (Ok(b), Ok(t)) = (eos::fit(&base.points), eos::fit(&tight.points)) else {
                    panic!("{system}: a convergence fit failed");
                };
                eprintln!("{system} check done");
                checks.push(serde_json::json!({
                    "system": system,
                    "production": {"cutoff_ha": plan.cutoff_ha, "divisions": base.divisions},
                    "tight": {"cutoff_ha": plan.cutoff_ha * cutoff_factor, "divisions": tight.divisions},
                    "tight_points_a3_ev_per_atom": tight.points,
                    "production_vs_tight": {
                        "delta_mev_per_atom": eos::delta(&b.eos, &t.eos),
                        "epsilon": eos::epsilon(&b.eos, &t.eos),
                        "nu": eos::nu(&b.eos, &t.eos),
                    },
                    "tight_comparison": compare(&ctx, system, &tight),
                    "seconds": tight.seconds,
                }));
            }
            let table = serde_json::json!({
                "schema": "qemicore.acwf-calibration/1",
                "engine": "qemicore-pw (this repository), PBE, unpolarised, Gamma-centred mesh reduced by the space group, cold smearing, free energy",
                "pseudopotentials": "PseudoDojo NC scalar-relativistic PBE standard v0.4, as bundled in data/pseudo",
                "volumes": "the seven volumes of the ACWF Quantum ESPRESSO PseudoDojo-0.4 run (data/acwf/unaries-quantum-espresso-pseudodojo-0.4.json)",
                "reference": "ACWF all-electron average, WIEN2k and FLEUR (data/acwf/unaries-ae-average.json)",
                "measures": "Delta (meV/atom), epsilon, nu as in qemicore_resource::materials::eos; computed first, reference second",
                "driver": "crates/qemicore-resource/examples/acwf_calibration.rs",
                "threads": rayon_threads(),
                "wall_seconds": start.elapsed().as_secs_f64(),
                "systems": systems,
                "convergence_checks": checks,
            });
            let mut text = serde_json::to_string_pretty(&table).expect("json");
            let _ = writeln!(text);
            std::fs::write(&out, text).expect("write table");
            eprintln!(
                "wrote {} in {:.1} s",
                out.display(),
                start.elapsed().as_secs_f64()
            );
        }
        _ => eprintln!(
            "usage: probe|eos <system> <cutoff Ha> <k spacing 1/Å> <cold width Ha> | calibrate <out.json>"
        ),
    }
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

fn parse(args: &[String]) -> (String, f64, f64, f64) {
    let value = |i: usize| -> f64 {
        args.get(i)
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("argument {i} must be a number"))
    };
    (
        args.get(1).expect("system").clone(),
        value(2),
        value(3),
        value(4),
    )
}
