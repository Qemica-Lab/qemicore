//! Measurement driver for the preconditioners of `qemicore_pw::mixing`:
//! self-consistency cycles of Pulay–Kerker (the default) and of the LDOS
//! preconditioner, singly and along a warm-started series, on small cells
//! chosen for the failure modes the preconditioner addresses — a bulk metal,
//! a long metallic cell (charge sloshing along one axis), metal and
//! semiconductor slabs with vacuum.
//!
//! ```text
//! cargo run --release -p qemicore-pw --example mixing_bench -- [variants|series] [system ...]
//! ```
//!
//! Prints one line per (system, variant): converged, cycles, Hamiltonian
//! applications, free energy. Numbers recorded in the module docs of
//! `qemicore_pw::mixing` come from this driver.

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "a measurement driver: counts printed as floats, one table per function"
)]

use std::time::Instant;

use qemicore_common::{ctx::Ctx, units::Energy, units::Length};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_pw::{
    mixing::{Controls, Preconditioner},
    occupations::Occupations,
    scf::{self, Ground, Settings, Symmetry},
};

const ANGSTROM: f64 = 1.0 / 0.529_177_210_544;

struct System {
    name: &'static str,
    rows: [[f64; 3]; 3],
    sites: Vec<(u32, [f64; 3])>,
    divisions: [u32; 3],
    cutoff: f64,
}

fn crystal(ctx: &Ctx, system: &System, scale: f64) -> Crystal {
    let rows = system
        .rows
        .map(|r| r.map(|x| Length::bohr(x * ANGSTROM * scale)));
    let lattice = Lattice::new(rows).expect("lattice");
    Crystal::new(
        ctx,
        lattice,
        [true; 3],
        system
            .sites
            .iter()
            .map(|&(z, fractional)| Site { z, fractional })
            .collect(),
    )
    .expect("crystal")
}

fn systems() -> Vec<System> {
    let a = 4.04; // fcc aluminium, Å
    let h = a / 2.0;
    let s = a / std::f64::consts::SQRT_2; // (100) surface cell
    let layer = a / 2.0;
    let slab = |layers: usize, vacuum: f64| -> System {
        let c = layers as f64 * layer + vacuum;
        System {
            name: "",
            rows: [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, c]],
            sites: (0..layers)
                .map(|i| {
                    let shift = if i % 2 == 0 { 0.0 } else { 0.5 };
                    (13, [shift, shift, i as f64 * layer / c])
                })
                .collect(),
            divisions: [8, 8, 1],
            cutoff: 10.0,
        }
    };
    let si = 5.43;
    let si_layer = si / 4.0;
    let si_slab = |layers: usize, vacuum: f64| -> System {
        let t = si / std::f64::consts::SQRT_2;
        let c = layers as f64 * si_layer + vacuum;
        let offsets = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]];
        System {
            name: "",
            rows: [[t, 0.0, 0.0], [0.0, t, 0.0], [0.0, 0.0, c]],
            sites: (0..layers)
                .map(|i| {
                    let o = offsets[i % 4];
                    (14, [o[0], o[1], i as f64 * si_layer / c])
                })
                .collect(),
            divisions: [6, 6, 1],
            cutoff: 8.0,
        }
    };
    vec![
        System {
            name: "Al-fcc",
            rows: [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
            sites: vec![(13, [0.0; 3])],
            divisions: [10, 10, 10],
            cutoff: 10.0,
        },
        System {
            name: "Na-bcc",
            rows: [
                [-2.12, 2.12, 2.12],
                [2.12, -2.12, 2.12],
                [2.12, 2.12, -2.12],
            ],
            sites: vec![(11, [0.0; 3])],
            divisions: [10, 10, 10],
            cutoff: 10.0,
        },
        System {
            name: "Al-long",
            ..{
                let mut long = slab(16, 0.0);
                long.divisions = [8, 8, 1];
                long
            }
        },
        System {
            name: "Al-slab",
            ..slab(7, 12.0)
        },
        System {
            name: "Si-slab",
            ..si_slab(8, 10.0)
        },
    ]
}

fn settings(system: &System, controls: Controls) -> Settings {
    let mut settings = Settings::new(Energy::hartree(system.cutoff), system.divisions);
    settings.allow_low_cutoff = true;
    settings.occupations = Occupations::Cold { width: 0.01 };
    settings.extra_bands = 4 + system.sites.len();
    settings.symmetry = Symmetry::SpaceGroup;
    settings.max_iterations = 150;
    settings.mixing = controls;
    settings
}

fn variants() -> Vec<(&'static str, Controls)> {
    let base = Controls::default();
    vec![
        ("kerker", base),
        (
            "ldos",
            Controls {
                preconditioner: Preconditioner::Ldos,
                ..base
            },
        ),
    ]
}

fn report(name: &str, variant: &str, ground: &Ground, seconds: f64) {
    let applications: u64 = ground.history.iter().map(|i| i.applications).sum();
    println!(
        "{name:10} {variant:16} converged {:5} cycles {:3} applications {:8} F {:.8} Ha  {seconds:.1} s",
        ground.converged,
        ground.history.len(),
        applications,
        ground.energies.free
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.first().map_or("variants", String::as_str);
    let wanted: Vec<&str> = args.iter().skip(1).map(String::as_str).collect();
    let ctx = Ctx::new();
    for system in systems() {
        if !wanted.is_empty() && !wanted.contains(&system.name) {
            continue;
        }
        match mode {
            "variants" => {
                for (variant, controls) in variants() {
                    let crystal = crystal(&ctx, &system, 1.0);
                    let clock = Instant::now();
                    match scf::run(&ctx, &crystal, &Pbe, &settings(&system, controls)) {
                        Ok(ground) => {
                            report(system.name, variant, &ground, clock.elapsed().as_secs_f64());
                        }
                        Err(e) => println!("{:10} {variant:16} error {e}", system.name),
                    }
                }
            }
            "series" => {
                // A warm-started strain series (an equation of state's
                // volumes).
                for (variant, controls) in variants() {
                    let mut previous: Option<Ground> = None;
                    let (mut cycles, mut applications) = (0, 0_u64);
                    let clock = Instant::now();
                    for scale in [0.98, 0.99, 1.0, 1.01, 1.02] {
                        let crystal = crystal(&ctx, &system, scale);
                        let s = settings(&system, controls);
                        let ground = match &previous {
                            Some(before) => scf::run_from(&ctx, &crystal, &Pbe, &s, before),
                            None => scf::run(&ctx, &crystal, &Pbe, &s),
                        }
                        .expect("scf");
                        cycles += ground.history.len();
                        applications += ground.history.iter().map(|i| i.applications).sum::<u64>();
                        previous = Some(ground);
                    }
                    println!(
                        "{:10} {variant:8} cycles {cycles:4} applications {applications:9} {:.1} s",
                        system.name,
                        clock.elapsed().as_secs_f64()
                    );
                }
            }
            other => panic!("unknown mode {other}: variants | series"),
        }
    }
}
