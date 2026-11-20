//! Calibration driver: the static constrained-RPA interaction between the
//! carbon `p_z` Wannier functions of freestanding graphene, against Wehling,
//! Şaşıoğlu, Friedrich, Lichtenstein, Katsnelson and Blügel, Phys. Rev.
//! Lett. 106, 236805 (2011) and its supplementary information.
//!
//! The paper's setup (FLEUR all-electron FLAPW, PBE, SPEX cRPA, mixed
//! product basis) is replaced by this repository's: the plane-wave engine
//! (`qemicore-pw`) with the bundled PseudoDojo 0.4 PBE norm-conserving carbon
//! potential, Wannier functions from `p_z` pseudo-atomic orbitals, and the
//! static cRPA of [`qemicore_wannier::crpa`] in plane waves. The geometry is
//! the paper's: lattice constant 2.47 Å, a cell of height `h` periodic in all
//! three directions (sheets `h` apart), a `N × N × 1` mesh.
//!
//! Run once, in release, never as a test:
//!
//! ```text
//! cargo run --release --offline -p qemicore-wannier --example graphene_crpa -- \
//!     run <h Å> <N> <cutoff Ha> <bands> <E_eps Ha> <band step> <E_eps step Ha> <mode> \
//!         [outer top eV] [scf mesh] [frozen half-width eV] [periodic|slab]
//! ```
//!
//! `mode` is `mlwf` (Souza–Marzari–Vanderbilt disentanglement with a frozen
//! window about the Dirac point — the paper's ±2 eV by default, none when the
//! half-width is 0 — then maximal localisation), `pwf` (the
//! Löwdin-orthonormalised projections of the `p_z` orbitals onto the outer
//! window, no iteration: projection functions in the sense of Ku, Rosner,
//! Pickett and Scalettar, though not with the paper's window, which it does
//! not state), `both` (the two from one set of Bloch states), `pi` (no
//! disentanglement: at every mesh point the two bands with the largest `p_z`
//! projection — the π and π* bands, odd under the mirror plane — then
//! maximal localisation inside them; the cRPA then removes exactly the
//! transitions between those two states at every mesh point and nothing
//! else) or `pipwf` (the same two bands, projections without localisation);
//! several modes separated by commas share one set of Bloch states.
//! The outer window runs from below the lowest band to `outer top` eV above
//! the Dirac point (default 20 eV); the self-consistent density uses an
//! `scf mesh × scf mesh × 1` mesh (default 8). The interaction is the
//! periodic one (default) or the slab-truncated one of an isolated sheet
//! (`slab`, [`qemicore_wannier::interactions::Coulomb::Slab`]). No mesh may
//! be a multiple of three: those contain K, where the gap closes and fixed
//! filling is undefined. One JSON object is printed per Wannier construction,
//! on a line beginning `RESULT `; the measured table in
//! `tests/data/graphene-crpa/` was assembled from those lines, and
//! `tests/graphene_published.rs` compares it with the paper.
//!
//! The runs behind that table (h in Å, mesh, cutoff Ha, bands, E_eps Ha,
//! band step, E_eps step, mode, outer top, scf mesh):
//!
//! ```text
//! run 10.6  4 20  32  4  8 1   mlwf 20 4    cutoff-20
//! run 10.6  4 37  32  4  8 1   mlwf 20 4    cutoff-37
//! run 10.6  4 20 192 10 48 2   mlwf 20 4    bands-192
//! run 10.6  8 20  64  6 16 1.5 mlwf 20 8    h10.6-n8
//! run 15.9  8 20  96  6 16 1.5 mlwf 20 8    h15.9-n8
//! run 10.6 10 20  80  8 16 1.5 both 20 8    h10.6-n10-mlwf, h10.6-n10-pwf
//! ```
//!
//! and, with the slab-truncated interaction (an isolated sheet, no height
//! extrapolation; then the frozen half-width and `slab`):
//!
//! ```text
//! run 10.6  8 20  64  6 16 1.5 mlwf    20 8 2 slab   slab-n8-mlwf
//! run 10.6  8 20  64  6 16 1.5 mlwf    20 8 1 slab   slab-n8-mlwf-f1
//! run 10.6  8 20  64  6 16 1.5 mlwf    20 8 0 slab   slab-n8-mlwf-f0
//! run 10.6  8 20  64  6 16 1.5 mlwf    12 8 2 slab   slab-n8-mlwf-o12
//! run 10.6  8 20  64  6 16 1.5 pi      20 8 2 slab   slab-n8-pi
//! run 10.6  8 20  64  6 16 1.5 pwf     20 8 2 slab   slab-n8-pwf
//! run 10.6  8 37  64  6 16 1.5 mlwf,pi 20 8 2 slab   slab-n8-c37-mlwf, slab-n8-c37-pi
//! run 10.6 10 20  80  8 16 1.5 mlwf,pi 20 8 2 slab   slab-n10-mlwf, slab-n10-pi
//! run 10.6 16 20  80  8 16 1.5 mlwf,pi 20 8 2 slab   slab-n16-mlwf, slab-n16-pi
//! ```

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "a driver: small fixed tables, mesh sizes from ceilings of positive lengths"
)]

use std::time::Instant;

use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_pw::scf::{self, Settings};
use qemicore_wannier::{
    bloch, crpa,
    crpa::Screening,
    disentangle,
    interactions::{self, Coulomb, Interactions},
    mlwf,
    overlaps::{self, Overlaps, Trial},
    polarisation::Elements,
};
use serde_json::{Value, json};

/// Hartree in eV (CODATA 2018).
const EV: f64 = 27.211_386_245_988;
/// Bohr in Å (CODATA 2018).
const BOHR: f64 = 0.529_177_210_903;
/// The paper's equilibrium lattice constant, Å (PRL p. 236805-2).
const A0: f64 = 2.47;
/// Default half-width of the frozen window about the Dirac point, eV
/// (supplement, section I: "an inner disentanglement window of ±2 eV").
const FROZEN: f64 = 2.0;

/// The memory budget of a run, bytes (the machine has 48 GiB).
const MEMORY: u64 = 40 << 30;

/// The pseudo-atomic `2p` orbital of carbon and the index of `z` among the
/// real `l = 1` harmonics (`x, y, z`).
const P_ORBITAL: usize = 1;
const Z_HARMONIC: usize = 2;

struct Plan {
    height: f64,
    mesh: usize,
    cutoff: f64,
    bands: usize,
    eps: f64,
    band_step: usize,
    eps_step: f64,
    mode: String,
    outer_top: f64,
    scf_mesh: usize,
    frozen: f64,
    coulomb: Coulomb,
}

fn parse(args: &[String]) -> Option<Plan> {
    if args.len() < 9 || args[0] != "run" {
        return None;
    }
    Some(Plan {
        height: args[1].parse().ok()?,
        mesh: args[2].parse().ok()?,
        cutoff: args[3].parse().ok()?,
        bands: args[4].parse().ok()?,
        eps: args[5].parse().ok()?,
        band_step: args[6].parse().ok()?,
        eps_step: args[7].parse().ok()?,
        mode: args[8].clone(),
        outer_top: args.get(9).and_then(|s| s.parse().ok()).unwrap_or(20.0),
        scf_mesh: args.get(10).and_then(|s| s.parse().ok()).unwrap_or(8),
        frozen: args.get(11).and_then(|s| s.parse().ok()).unwrap_or(FROZEN),
        coulomb: match args.get(12).map(String::as_str) {
            None | Some("periodic") => Coulomb::Periodic,
            Some("slab") => Coulomb::Slab,
            Some(_) => return None,
        },
    })
}

fn lattice(height: f64) -> Result<Lattice> {
    let a = A0 / BOHR;
    let c = height / BOHR;
    let r = 0.5 * a * 3.0_f64.sqrt();
    Lattice::new(
        [[0.5 * a, -r, 0.0], [0.5 * a, r, 0.0], [0.0, 0.0, c]].map(|v| v.map(Length::bohr)),
    )
}

/// The two carbon sites: with lattice vectors 120° apart the honeycomb sites
/// are `(1/3, 2/3)` and `(2/3, 1/3)`.
const SITES: [[f64; 3]; 2] = [[1.0 / 3.0, 2.0 / 3.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 0.0]];

/// Density–density elements grouped by the distance between the two sites,
/// in Å: `(distance, mean eV, largest deviation from the mean eV, count)`.
fn shells(lattice: &Lattice, v: &Interactions) -> Result<Vec<(f64, f64, f64, usize)>> {
    let cart = |f: [f64; 3]| -> Result<[f64; 3]> { lattice.cartesian(f).map(|x| [x.x, x.y, x.z]) };
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let distance = |i: usize, j: usize, r: [i32; 3]| -> Result<f64> {
        let shifted: [f64; 3] =
            std::array::from_fn(|a| SITES[j][a] + f64::from(r[a]) - SITES[i][a]);
        let x = cart(shifted)?;
        Ok((x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt() * BOHR)
    };
    for i in 0..2 {
        for j in 0..2 {
            pairs.push((distance(i, j, [0; 3])?, v.density[2 * i + j] * EV));
            for site in &v.intersite {
                pairs.push((distance(i, j, site.vector)?, site.values[2 * i + j] * EV));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64, f64, usize)> = Vec::new();
    let mut start = 0;
    while start < pairs.len() {
        let mut end = start;
        while end < pairs.len() && (pairs[end].0 - pairs[start].0).abs() < 1e-6 {
            end += 1;
        }
        let group = &pairs[start..end];
        let mean = group.iter().map(|p| p.1).sum::<f64>() / group.len() as f64;
        let deviation = group.iter().map(|p| (p.1 - mean).abs()).fold(0.0, f64::max);
        out.push((pairs[start].0, mean, deviation, group.len()));
        start = end;
    }
    Ok(out)
}

fn shells_json(list: &[(f64, f64, f64, usize)]) -> Value {
    Value::Array(
        list.iter()
            .take(5)
            .map(|(d, u, dev, n)| json!({"distance_angstrom": d, "ev": u, "spread_ev": dev, "pairs": n}))
            .collect(),
    )
}

/// The overlaps of the two bands with the largest `p_z` projection at every
/// mesh point, and per mesh point the smallest projection weight kept and
/// the largest left out (both normalised by the largest weight of any
/// state, the π band at its bottom).
#[allow(clippy::needless_range_loop)] // Mesh points index frames, projections and overlaps alike.
fn pi_bands(all: &Overlaps) -> (Overlaps, f64, f64) {
    let points = all.a.len();
    let states = all.states();
    let weights: Vec<Vec<f64>> = (0..points)
        .map(|k| {
            (0..states)
                .map(|m| (0..2).map(|t| all.a[k].get(m, t).norm_sqr()).sum())
                .collect()
        })
        .collect();
    let scale = weights.iter().flatten().copied().fold(0.0, f64::max);
    let (mut kept, mut left) = (f64::INFINITY, 0.0_f64);
    let selected: Vec<[usize; 2]> = weights
        .iter()
        .map(|w| {
            let mut order: Vec<usize> = (0..states).collect();
            order.sort_by(|&x, &y| w[y].total_cmp(&w[x]));
            let mut pair = [order[0], order[1]];
            pair.sort_unstable();
            kept = kept.min(w[pair[0]].min(w[pair[1]]) / scale);
            left = left.max(order.get(2).map_or(0.0, |&m| w[m] / scale));
            pair
        })
        .collect();
    let mut out = all.clone();
    for k in 0..points {
        let mut frame = qemicore_wannier::CMatrix::zeros(all.frame[k].rows(), 2);
        let mut a = qemicore_wannier::CMatrix::zeros(2, 2);
        for (column, &band) in selected[k].iter().enumerate() {
            for row in 0..all.frame[k].rows() {
                frame.set(row, column, all.frame[k].get(row, band));
            }
            for t in 0..2 {
                a.set(column, t, all.a[k].get(band, t));
            }
        }
        out.frame[k] = frame;
        out.a[k] = a;
        for (b, &neighbour) in all.neighbours[k].iter().enumerate() {
            let mut m = qemicore_wannier::CMatrix::zeros(2, 2);
            for (row, &x) in selected[k].iter().enumerate() {
                for (column, &y) in selected[neighbour].iter().enumerate() {
                    m.set(row, column, all.m[k][b].get(x, y));
                }
            }
            out.m[k][b] = m;
        }
    }
    (out, kept, left)
}

fn run(plan: &Plan) -> Result<Value> {
    let ctx = Ctx::new().with_memory_limit(MEMORY);
    let started = Instant::now();
    let lattice = lattice(plan.height)?;
    let crystal = Crystal::new(
        &ctx,
        lattice,
        [true; 3],
        SITES
            .iter()
            .map(|&fractional| Site { z: 6, fractional })
            .collect(),
    )?;
    // Fixed filling is exact here: no mesh used contains K (N not a multiple
    // of three), so the gap on the mesh is finite.
    if plan.mesh.is_multiple_of(3) || plan.scf_mesh.is_multiple_of(3) {
        eprintln!("refused: a mesh divisible by three contains K, where the gap closes");
        std::process::exit(2);
    }
    let n = plan.scf_mesh as u32;
    let mut settings = Settings::new(Energy::hartree(plan.cutoff), [n, n, 1]);
    settings.allow_low_cutoff = true;
    settings.max_iterations = 100;
    let ground = scf::run(&ctx, &crystal, &Pbe, &settings)?;
    let t_scf = started.elapsed().as_secs_f64();
    eprintln!(
        "scf: converged {} in {} cycles, {t_scf:.1} s, grid {:?}, warnings {:?}",
        ground.converged,
        ground.history.len(),
        ground.system().grid().dims(),
        ground.warnings
    );
    let bloch = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [plan.mesh, plan.mesh, 1],
            bands: plan.bands,
            davidson: None,
        },
    )?;
    let t_bloch = started.elapsed().as_secs_f64();
    let points = bloch.kpoints();
    let mut top_valence = f64::NEG_INFINITY;
    let mut bottom_conduction = f64::INFINITY;
    let mut lowest = f64::INFINITY;
    let mut highest_top = f64::INFINITY;
    for k in 0..points {
        let e = bloch.eigenvalues(k);
        top_valence = top_valence.max(e[3]);
        bottom_conduction = bottom_conduction.min(e[4]);
        lowest = lowest.min(e[0]);
        highest_top = highest_top.min(e[e.len() - 1]);
    }
    let dirac = 0.5 * (top_valence + bottom_conduction);
    eprintln!(
        "bloch: {points} points x {} bands, {:.1} s; gap on the mesh {:.3} eV, highest band everywhere above {:.2} eV",
        plan.bands,
        t_bloch - t_scf,
        (bottom_conduction - top_valence) * EV,
        (highest_top - dirac) * EV
    );

    let trials = [
        Trial::atomic(0, P_ORBITAL, Z_HARMONIC),
        Trial::atomic(1, P_ORBITAL, Z_HARMONIC),
    ];
    let all = overlaps::run(&ctx, &bloch, 0..plan.bands, &trials)?;
    // The p_z character of the lowest states at Γ, for the record.
    let gamma: Vec<Value> = (0..plan.bands.min(24))
        .map(|m| {
            let w: f64 = (0..2).map(|t| all.a[0].get(m, t).norm_sqr()).sum();
            json!([
                ((bloch.eigenvalues(0)[m] - dirac) * EV * 1000.0).round() / 1000.0,
                (w * 1e4).round() / 1e4
            ])
        })
        .collect();
    let outer_top = dirac + plan.outer_top / EV;
    let frozen = plan.frozen;
    let modes: Vec<&str> = if plan.mode == "both" {
        vec!["mlwf", "pwf"]
    } else {
        plan.mode.split(',').collect()
    };
    let mut results = Vec::new();
    for mode in modes {
        let mark = Instant::now();
        let localise = mode == "mlwf" || mode == "pi";
        let (subspace_overlaps, disentangled, invariant, selection) = if mode == "pi"
            || mode == "pipwf"
        {
            let (overlaps, kept, left) = pi_bands(&all);
            (overlaps, true, f64::NAN, Some((kept, left)))
        } else {
            let windows = disentangle::Windows {
                outer: (lowest - 1.0, outer_top),
                frozen: (mode == "mlwf" && frozen > 0.0)
                    .then_some((dirac - frozen / EV, dirac + frozen / EV)),
            };
            let disentangle_controls = disentangle::Controls {
                max_iterations: if mode == "mlwf" { 4000 } else { 0 },
                ..disentangle::Controls::default()
            };
            let subspace = disentangle::run(&ctx, &bloch, &all, &windows, &disentangle_controls)?;
            let highest_window = subspace.window.iter().map(|w| w.end).max().unwrap_or(0);
            eprintln!("disentangle ({mode}): highest window band {highest_window}");
            (
                subspace.overlaps,
                subspace.converged,
                subspace.invariant_spread,
                None,
            )
        };
        let mlwf_controls = mlwf::Controls {
            max_iterations: if localise { 5000 } else { 0 },
            reality_check: false,
            ..mlwf::Controls::default()
        };
        let wannier = mlwf::run(&ctx, &bloch, &subspace_overlaps, &mlwf_controls)?;
        let t_wannier = mark.elapsed().as_secs_f64();
        eprintln!(
            "wannier ({mode}): disentangled {disentangled} (Ω_I {invariant:.4} Bohr²), localised {}, spreads {:?} Bohr², centres {:?}; selection {selection:?}; {t_wannier:.1} s",
            wannier.converged, wannier.spreads, wannier.centres,
        );

        let controls = crpa::Controls {
            screening: Screening::Constrained,
            bands: plan.bands,
            cutoff: plan.eps,
            band_step: plan.band_step,
            cutoff_step: plan.eps_step,
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 2,
                exchange: false,
            },
        };
        let screened = crpa::run_with(&ctx, &bloch, &wannier, &controls, plan.coulomb)?;
        let t_crpa = mark.elapsed().as_secs_f64() - t_wannier;
        let record = screened.interactions.screening.as_ref();
        let bare = shells(&lattice, &screened.bare)?;
        let crpa_shells = shells(&lattice, &screened.interactions)?;
        let sequence = |rungs: &[interactions::Rung]| -> Value {
            Value::Array(
                rungs
                    .iter()
                    .map(|r| json!({"bands": r.bands, "cutoff_ha": r.cutoff, "plane_waves": r.largest_matrix, "u00_ev": r.onsite.iter().sum::<f64>() / r.onsite.len() as f64 * EV}))
                    .collect(),
            )
        };
        let result = json!({
            "height_angstrom": plan.height,
            "mesh": [plan.mesh, plan.mesh, 1],
            "scf_mesh": [plan.scf_mesh, plan.scf_mesh, 1],
            "cutoff_ha": plan.cutoff,
            "bands": plan.bands,
            "eps_cutoff_ha": plan.eps,
            "mode": mode,
            "outer_top_ev": plan.outer_top,
            "frozen_halfwidth_ev": if mode == "mlwf" { frozen } else { 0.0 },
            "coulomb": format!("{:?}", plan.coulomb).to_lowercase(),
            "confinement": screened.bare.confinement,
            "pi_selection_kept_left": selection.map(|(kept, left)| [kept, left]),
            "madelung_crpa_ha": screened.interactions.madelung,
            "scf_converged": ground.converged,
            "grid": ground.system().grid().dims(),
            "gap_on_mesh_ev": (bottom_conduction - top_valence) * EV,
            "gamma_states_ev_pz_weight": gamma,
            "disentangled": disentangled,
            "invariant_spread_bohr2": if invariant.is_finite() { json!(invariant) } else { Value::Null },
            "localised": wannier.converged,
            "spreads_bohr2": wannier.spreads,
            "bare": shells_json(&bare),
            "crpa": shells_json(&crpa_shells),
            "bare_finite_size_ev": screened.bare.density_finite_size.iter().map(|x| x * EV).collect::<Vec<_>>(),
            "madelung_ha": screened.bare.madelung,
            "band_sequence": record.map(|r| sequence(&r.band_sequence)),
            "cutoff_sequence": record.map(|r| sequence(&r.cutoff_sequence)),
            "macroscopic_principal": record.and_then(|r| r.long_wavelength.as_ref()).map(|l| l.macroscopic.principal),
            "q0_shift_ev": record.and_then(|r| r.long_wavelength.as_ref()).map(|l| l.shift * EV),
            "q0_spread_ev": record.and_then(|r| r.long_wavelength.as_ref()).and_then(|l| l.spread).map(|s| s * EV),
            "crpa_finite_size_ev": screened.interactions.density_finite_size.iter().map(|x| x * EV).collect::<Vec<_>>(),
            "projected": record.and_then(|r| r.projected.as_ref()).map(|p| json!({"bands": p.bands.len(), "mixed_states": p.mixed_states, "reduced_transitions": p.reduced_transitions})),
            "kept_transitions": record.map(|r| r.kept_transitions),
            "removed_transitions": record.map(|r| r.removed_transitions),
            "warnings": record.map(|r| r.warnings.clone()),
            "seconds": {"scf": t_scf, "bloch": t_bloch - t_scf, "wannier": t_wannier, "crpa": t_crpa},
            "threads": rayon::current_num_threads(),
        });
        println!("RESULT {result}");
        results.push(result);
    }
    Ok(Value::Array(results))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(plan) = parse(&args) else {
        eprintln!(
            "usage: graphene_crpa run <h Å> <N> <cutoff Ha> <bands> <E_eps Ha> <band step> <E_eps step Ha> <mlwf|pwf|both|pi|pipwf> [outer top eV] [scf mesh] [frozen half-width eV] [periodic|slab]"
        );
        std::process::exit(2);
    };
    match run(&plan) {
        Ok(_) => {}
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    }
}
