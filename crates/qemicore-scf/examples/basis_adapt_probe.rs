//! What re-contracting a basis for the molecule buys, measured.
//!
//! A measurement record, not a test. For each molecule and published set it
//! runs `qemicore_scf::basis_adapt::run` and prints the RHF energy in the
//! published contraction, in the adapted set and in the set's primitives, the
//! part of the contraction error the adaptation recovers, and what it cost —
//! and then the same with the exponents adapted too.
//!
//! ```sh
//! cargo run --release --offline -p qemicore-scf --example basis_adapt_probe
//! ```

use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::basis_adapt::{self, Options};

fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|(s, c)| Atom::new(s, Point::angstrom(c[0], c[1], c[2])).expect("atom"))
        .collect();
    Molecule::new(atoms, 0, 1).expect("molecule")
}

fn main() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let molecules = [
        (
            "H2O",
            molecule(&[
                ("O", [0.0, 0.0, 0.117]),
                ("H", [0.0, 0.757, -0.467]),
                ("H", [0.0, -0.757, -0.467]),
            ]),
        ),
        (
            "NH3",
            molecule(&[
                ("N", [0.0, 0.0, 0.116]),
                ("H", [0.0, 0.939, -0.271]),
                ("H", [0.813, -0.470, -0.271]),
                ("H", [-0.813, -0.470, -0.271]),
            ]),
        ),
        (
            "HF",
            molecule(&[("H", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 0.917])]),
        ),
        (
            "CO",
            molecule(&[("C", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 1.128])]),
        ),
    ];
    for (label, mol) in &molecules {
        for name in ["STO-3G", "3-21G", "6-31G", "cc-pVDZ", "def2-SVP"] {
            let start = std::time::Instant::now();
            let out = basis_adapt::run(&ctx, mol, name, &engine, &Options::default())
                .expect("adaptation");
            let seconds = start.elapsed().as_secs_f64();
            let primitive = out.energy_primitive.expect("bound");
            let gap = out.energy_published - primitive;
            let lowering = out.energy_published - out.energy_adapted;
            println!(
                "{label:4} {name:8} functions {:3} primitives {:3} | published {:.8} adapted {:.8} primitive {primitive:.8} | lowering {:8.3} mEh = {:5.1}% of {:8.3} mEh | {} steps, {} SCFs, converged {}, {:.1} s",
                out.functions,
                out.primitive_functions,
                out.energy_published,
                out.energy_adapted,
                lowering * 1e3,
                if gap > 1e-12 {
                    100.0 * lowering / gap
                } else {
                    0.0
                },
                gap * 1e3,
                out.history.len() - 1,
                out.scf_runs,
                out.converged,
                seconds,
            );
            // The same with the exponents moved too.
            let start = std::time::Instant::now();
            let both = basis_adapt::run(
                &ctx,
                mol,
                name,
                &engine,
                &Options {
                    exponents: true,
                    max_exponent_iterations: std::env::var("MOVES")
                        .ok()
                        .and_then(|m| m.parse().ok())
                        .unwrap_or(qemicore_scf::basis_adapt::DEFAULT_MAX_EXPONENT_ITERATIONS),
                    ..Options::default()
                },
            )
            .expect("adaptation with exponents");
            println!(
                "     {name:8} with exponents: adapted {:.8}, lowering {:8.3} mEh ({:8.3} beyond the coefficients), primitive of the new exponents {:.8} | {} exponent moves, {} SCFs, {} Fock builds, converged {}, {:.1} s",
                both.energy_adapted,
                (both.energy_published - both.energy_adapted) * 1e3,
                (both.energy_coefficients - both.energy_adapted) * 1e3,
                both.energy_primitive.expect("bound"),
                both.exponent_steps,
                both.scf_runs,
                both.fock_builds,
                both.converged,
                start.elapsed().as_secs_f64(),
            );
            if std::env::var("HISTORY").is_ok() {
                let tail: Vec<String> = both
                    .history
                    .iter()
                    .rev()
                    .take(both.exponent_steps + 1)
                    .rev()
                    .map(|e| format!("{e:.5}"))
                    .collect();
                println!("       {}", tail.join(" "));
            }
        }
    }
}
