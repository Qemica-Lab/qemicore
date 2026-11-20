//! Accuracy, size and cost of the molecular grid under its two schemes
//! ([`GridScheme`]).
//!
//! `cargo run --release -p qemicore-dft --example grid_study -- <what> [basis] [which]`
//!
//! - `levels`: self-consistent energies and gradients of seven small
//!   molecules with four functionals on the three named levels, on the
//!   product grid ([`MolecularGrid::build`]) and on the Lebedev scheme, each
//!   against the same converged grid. `which` is a comma-separated list of
//!   the molecules to run.
//! - `iterations`: SCF iterations of twelve cases on the medium level with
//!   the warm-up twin in either scheme.
//! - `ladder`: one molecule (`which`: chain3, chain4, water, ethanol, H2S,
//!   N2) with SVWN over named and unpruned grids in both schemes.
//! - `vv10`: the nonlocal correlation energy at a Hartree–Fock density on
//!   both schemes' grids.
//! - `floors`: self-consistent r²SCAN and SCAN against the radial count.
//! - `floor-tables`: the tables the meta-GGA grid floors are set from, on
//!   Hartree–Fock densities.
//! - `consistency`: the analytic gradient against central differences.
//! - `rotation`: the spread of the energy over rigid rotations.
//!
//! The measured numbers in the documentation of [`GridScheme`] are this
//! program's output. Nothing in the build or the test suite runs it.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::kinetic::{GridFloor, Kinetic, MetaValue};
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_dft::functional::r2scan::R2scan;
use qemicore_dft::functional::scan::Scan;
use qemicore_dft::functional::{Density, Functional, Value};
use qemicore_dft::grid::{GridScheme, GridSettings, MolecularGrid};
use qemicore_ints::MdEngine;
use qemicore_ints::gradient::{OneElectron, one_electron, two_electron_scaled};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::grad::analytic::{energy_weighted_density, energy_weighted_density_unrestricted};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::uhf;
use qemicore_tensor::dense::Matrix;

/// A functional with its grid floor taken away, so that the floor can be
/// measured.
struct Unfloored(Box<dyn Functional>);

impl Functional for Unfloored {
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn needs_gradient(&self) -> bool {
        self.0.needs_gradient()
    }
    fn exact_exchange(&self) -> f64 {
        self.0.exact_exchange()
    }
    fn needs_kinetic(&self) -> bool {
        self.0.needs_kinetic()
    }
    fn evaluate(&self, density: &Density) -> Value {
        self.0.evaluate(density)
    }
    fn minimum_grid(&self) -> Option<GridFloor> {
        None
    }
    fn evaluate_kinetic(&self, density: &Density, kinetic: &Kinetic) -> MetaValue {
        self.0.evaluate_kinetic(density, kinetic)
    }
}

fn functional(name: &str) -> Box<dyn Functional> {
    let inner: Box<dyn Functional> = match name {
        "SVWN" => Box::new(Svwn),
        "PBE" => Box::new(Pbe),
        "PBE0" => Box::new(Pbe0),
        "B3LYP" => Box::new(B3lyp),
        "r2SCAN" => Box::new(R2scan),
        "SCAN" => Box::new(Scan),
        other => panic!("no functional {other}"),
    };
    Box::new(Unfloored(inner))
}

fn molecule(atoms: &[(&str, [f64; 3])], multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, r)| Atom::new(s, Point::angstrom(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        0,
        multiplicity,
    )
    .expect("molecule")
}

fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.117]),
            ("H", [0.0, 0.757, -0.467]),
            ("H", [0.0, -0.757, -0.467]),
        ],
        1,
    )
}

fn ethanol() -> Molecule {
    molecule(
        &[
            ("C", [-0.0469, 0.5609, 0.0]),
            ("C", [1.2315, -0.2514, 0.0]),
            ("O", [-1.1836, -0.2925, 0.0]),
            ("H", [-0.0749, 1.2046, 0.8854]),
            ("H", [-0.0749, 1.2046, -0.8854]),
            ("H", [1.2709, -0.8877, 0.8866]),
            ("H", [1.2709, -0.8877, -0.8866]),
            ("H", [2.1076, 0.4004, 0.0]),
            ("H", [-1.9783, 0.2528, 0.0]),
        ],
        1,
    )
}

fn hydrogen_sulfide() -> Molecule {
    molecule(
        &[
            ("S", [0.0, 0.0, 0.1030]),
            ("H", [0.0, 0.9616, -0.8239]),
            ("H", [0.0, -0.9616, -0.8239]),
        ],
        1,
    )
}

fn amino_radical() -> Molecule {
    molecule(
        &[
            ("N", [0.0, 0.0, 0.1411]),
            ("H", [0.0, 0.8036, -0.4936]),
            ("H", [0.0, -0.8036, -0.4936]),
        ],
        2,
    )
}

fn methanol() -> Molecule {
    molecule(
        &[
            ("C", [-0.0469, 0.6628, 0.0]),
            ("O", [-0.0469, -0.7574, 0.0]),
            ("H", [-1.0868, 0.9764, 0.0]),
            ("H", [0.4376, 1.0719, 0.8892]),
            ("H", [0.4376, 1.0719, -0.8892]),
            ("H", [0.8607, -1.0614, 0.0]),
        ],
        1,
    )
}

fn lithium_fluoride() -> Molecule {
    molecule(&[("Li", [0.0, 0.0, 0.0]), ("F", [0.0, 0.0, 1.5639])], 1)
}

fn nitrogen() -> Molecule {
    molecule(&[("N", [0.0, 0.0, 0.0]), ("N", [0.0, 0.0, 1.0977])], 1)
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

#[derive(Clone, Copy, PartialEq)]
enum Convention {
    Product,
    Lebedev,
}

fn build(ctx: &Ctx, mol: &Molecule, convention: Convention, grid: GridSettings) -> MolecularGrid {
    match convention {
        Convention::Product => MolecularGrid::build(ctx, mol, grid),
        Convention::Lebedev => MolecularGrid::build_scheme(ctx, mol, grid, GridScheme::Lebedev),
    }
    .expect("grid")
}

struct Run {
    energy: f64,
    gradient: Vec<[f64; 3]>,
    points: usize,
    seconds: f64,
    quadrature_seconds: f64,
}

/// One self-consistent calculation and its nuclear gradient.
fn run(
    mol: &Molecule,
    basis: &BasisSet,
    name: &str,
    convention: Convention,
    grid: GridSettings,
) -> Run {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let start = Instant::now();
    let xc = XcContribution::on_grid(
        &ctx,
        basis,
        functional(name),
        build(&ctx, mol, convention, grid),
        Some(build(&ctx, mol, convention, GridSettings::coarse())),
    )
    .expect("contribution");
    let fraction = functional(name).exact_exchange();
    let (energy, spins, weighted): (f64, [Matrix<f64>; 2], Matrix<f64>) = if mol.multiplicity == 1 {
        let result = rhf::run_with(&ctx, mol, basis, &engine, settings(), Some(&xc)).expect("rks");
        let half = result.density.axpy(-0.5, &result.density).expect("half");
        let weighted = energy_weighted_density(&result);
        (result.energy_total, [half.clone(), half], weighted)
    } else {
        let result = uhf::run_with(&ctx, mol, basis, &engine, settings(), Some(&xc)).expect("uks");
        let weighted = energy_weighted_density_unrestricted(&result);
        (
            result.energy_total,
            [result.alpha.density.clone(), result.beta.density.clone()],
            weighted,
        )
    };
    let seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let repeats = 3;
    for _ in 0..repeats {
        std::hint::black_box(
            xc.integrator()
                .evaluate(&ctx, &spins[0], &spins[1])
                .expect("quadrature"),
        );
    }
    let quadrature_seconds = start.elapsed().as_secs_f64() / f64::from(repeats);

    let total = spins[0].axpy(1.0, &spins[1]).expect("total");
    let kinetic = one_electron(&ctx, mol, basis, OneElectron::Kinetic, &total).expect("kinetic");
    let nuclear =
        one_electron(&ctx, mol, basis, OneElectron::NuclearAttraction, &total).expect("nuclear");
    let overlap = one_electron(&ctx, mol, basis, OneElectron::Overlap, &weighted).expect("overlap");
    let two = two_electron_scaled(&ctx, basis, &spins[0], &spins[1], fraction).expect("two");
    let repulsion = mol.nuclear_repulsion_gradient().expect("repulsion");
    let exchange_correlation = xc
        .gradient(&ctx, basis, &spins[0], &spins[1])
        .expect("xc gradient");
    let gradient = (0..mol.len())
        .map(|atom| {
            std::array::from_fn(|axis| {
                kinetic[atom][axis] + nuclear[atom][axis] - overlap[atom][axis]
                    + two[atom][axis]
                    + repulsion[atom][axis]
                    + exchange_correlation[atom][axis]
            })
        })
        .collect();
    Run {
        energy,
        gradient,
        points: xc.points(),
        seconds,
        quadrature_seconds,
    }
}

fn gradient_gap(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y))
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}

fn levels(basis_name: &str, only: Option<&str>) {
    let reference_grid = GridSettings {
        radial: 250,
        angular_degree: 59,
        prune: false,
    };
    let named = [
        ("coarse", GridSettings::coarse()),
        ("medium", GridSettings::medium()),
        ("fine", GridSettings::fine()),
    ];
    for (label, mol) in [
        ("water", water()),
        ("methanol", methanol()),
        ("H2S", hydrogen_sulfide()),
        ("N2", nitrogen()),
        ("NH2", amino_radical()),
        ("LiF", lithium_fluoride()),
        ("ethanol", ethanol()),
    ] {
        if only.is_some_and(|list| !list.split(',').any(|entry| entry == label)) {
            continue;
        }
        let basis = BasisSet::build(basis_name, &mol).expect("basis");
        for name in ["SVWN", "PBE", "B3LYP", "r2SCAN"] {
            let reference = run(&mol, &basis, name, Convention::Lebedev, reference_grid);
            println!(
                "{label} {name}/{basis_name}: reference {:.10} on {} points",
                reference.energy, reference.points
            );
            for (level, grid) in named {
                for (tag, convention) in [
                    ("product", Convention::Product),
                    ("lebedev", Convention::Lebedev),
                ] {
                    let r = run(&mol, &basis, name, convention, grid);
                    println!(
                        "  {level:6} {tag:7} points {:7} ({:6.0}/atom)  dE {:+.2e}  dG {:.2e}  \
                         scf {:6.2} s  quadrature {:7.4} s",
                        r.points,
                        r.points as f64 / mol.len() as f64,
                        r.energy - reference.energy,
                        gradient_gap(&r.gradient, &reference.gradient),
                        r.seconds,
                        r.quadrature_seconds
                    );
                }
            }
        }
    }
}

fn floors(basis_name: &str) {
    for (label, mol) in [
        ("water", water()),
        ("N2", nitrogen()),
        ("H2S", hydrogen_sulfide()),
        ("NH2", amino_radical()),
    ] {
        let basis = BasisSet::build(basis_name, &mol).expect("basis");
        for name in ["r2SCAN", "SCAN"] {
            let reference = run(
                &mol,
                &basis,
                name,
                Convention::Lebedev,
                GridSettings {
                    radial: 500,
                    angular_degree: 41,
                    prune: true,
                },
            );
            println!(
                "{label} {name}/{basis_name}: reference {:.10}",
                reference.energy
            );
            for degree in [29_u32, 41] {
                for radial in [60_usize, 75, 90, 105, 120, 150, 200, 250, 350] {
                    let grid = GridSettings {
                        radial,
                        angular_degree: degree,
                        prune: true,
                    };
                    let product = run(&mol, &basis, name, Convention::Product, grid);
                    let lebedev = run(&mol, &basis, name, Convention::Lebedev, grid);
                    println!(
                        "  ({radial:3}, {degree})  product {:+.2e} ({} pts)  lebedev {:+.2e} ({} pts)",
                        product.energy - reference.energy,
                        product.points,
                        lebedev.energy - reference.energy,
                        lebedev.points
                    );
                }
            }
        }
    }
}

/// `mol` turned rigidly: about `z` by `a`, then about `x` by `b`.
fn rotated(mol: &Molecule, a: f64, b: f64) -> Molecule {
    let atoms = mol
        .atoms
        .iter()
        .map(|atom| {
            let p = atom.position;
            let (x, y, z) = (
                p.x * a.cos() - p.y * a.sin(),
                p.x * a.sin() + p.y * a.cos(),
                p.z,
            );
            let (y, z) = (y * b.cos() - z * b.sin(), y * b.sin() + z * b.cos());
            Atom {
                z: atom.z,
                position: Point::bohr(x, y, z),
            }
        })
        .collect();
    Molecule::new(atoms, mol.charge, mol.multiplicity).expect("molecule")
}

fn rotation(basis_name: &str) {
    for (label, mol) in [
        ("water", water()),
        ("ethanol", ethanol()),
        ("N2", nitrogen()),
    ] {
        for name in ["PBE", "B3LYP"] {
            for (level, grid) in [
                ("coarse", GridSettings::coarse()),
                ("medium", GridSettings::medium()),
                ("fine", GridSettings::fine()),
            ] {
                for (tag, convention) in [
                    ("product", Convention::Product),
                    ("lebedev", Convention::Lebedev),
                ] {
                    let mut energies = Vec::new();
                    for (a, b) in [
                        (0.0, 0.0),
                        (0.3, 0.0),
                        (0.7, 0.4),
                        (1.1, 0.9),
                        (2.0, 1.3),
                        (std::f64::consts::FRAC_PI_2, 0.0),
                        (0.0, std::f64::consts::FRAC_PI_2),
                    ] {
                        let turned = rotated(&mol, a, b);
                        let basis = BasisSet::build(basis_name, &turned).expect("basis");
                        energies.push(run(&turned, &basis, name, convention, grid).energy);
                    }
                    let general = energies[..5]
                        .iter()
                        .fold(0.0_f64, |w, e| w.max((e - energies[0]).abs()));
                    let quarter = (energies[5] - energies[0])
                        .abs()
                        .max((energies[6] - energies[0]).abs());
                    println!(
                        "{label} {name} {level:6} {tag:7}: general rotations {general:.2e}, \
                         quarter turns {quarter:.2e}"
                    );
                }
            }
        }
    }
}

/// Whether the analytic gradient is the derivative of the energy on the
/// same grid: `g·d` against a central difference of the SCF energy along `d`,
/// the grid rebuilt at each displaced geometry.
fn consistency(basis_name: &str) {
    let mol = water();
    let direction = [[0.3, -0.5, 0.2], [-0.4, 0.1, 0.6], [0.1, 0.4, -0.8]];
    let displaced = |step: f64| {
        let atoms = mol
            .atoms
            .iter()
            .zip(direction)
            .map(|(atom, d)| Atom {
                z: atom.z,
                position: Point::bohr(
                    atom.position.x + step * d[0],
                    atom.position.y + step * d[1],
                    atom.position.z + step * d[2],
                ),
            })
            .collect();
        Molecule::new(atoms, 0, 1).expect("molecule")
    };
    let project = |g: &[[f64; 3]]| -> f64 {
        let mut sum = 0.0;
        for (row, d) in g.iter().zip(direction) {
            for axis in 0..3 {
                sum += row[axis] * d[axis];
            }
        }
        sum
    };
    let step = 2e-4;
    for (level, grid) in [
        ("medium", GridSettings::medium()),
        ("fine", GridSettings::fine()),
        (
            "(250, 59)",
            GridSettings {
                radial: 250,
                angular_degree: 59,
                prune: false,
            },
        ),
    ] {
        for (tag, convention) in [
            ("product", Convention::Product),
            ("lebedev", Convention::Lebedev),
        ] {
            let energy = |mol: &Molecule| {
                let basis = BasisSet::build(basis_name, mol).expect("basis");
                run(mol, &basis, "PBE", convention, grid)
            };
            let analytic = project(&energy(&mol).gradient);
            let numerical =
                (energy(&displaced(step)).energy - energy(&displaced(-step)).energy) / (2.0 * step);
            println!(
                "water PBE/{basis_name} {level:9} {tag:13}: g.d analytic {analytic:+.9} \
                 numerical {numerical:+.9} gap {:+.2e}",
                analytic - numerical
            );
        }
    }
}

/// The tables the meta-GGA grid floors are set from: the exchange-correlation
/// energy of a Hartree-Fock density against the radial count, and against the
/// angular degree, in both conventions.
fn floor_tables(basis_name: &str) {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let atom =
        |symbol: &str, multiplicity: u32| molecule(&[(symbol, [0.0, 0.0, 0.0])], multiplicity);
    for (label, mol) in [
        ("H2O", water()),
        ("N2", nitrogen()),
        ("N atom", atom("N", 4)),
        ("O atom", atom("O", 3)),
        ("H2S", hydrogen_sulfide()),
    ] {
        let basis = BasisSet::build(basis_name, &mol).expect("basis");
        let spins: [Matrix<f64>; 2] = if mol.multiplicity == 1 {
            let result = rhf::run(&ctx, &mol, &basis, &engine, settings()).expect("rhf");
            let half = result.density.axpy(-0.5, &result.density).expect("half");
            [half.clone(), half]
        } else {
            let result = uhf::run(&ctx, &mol, &basis, &engine, settings()).expect("uhf");
            [result.alpha.density.clone(), result.beta.density.clone()]
        };
        let energy = |name: &str, convention: Convention, grid: GridSettings| {
            let xc = XcContribution::on_grid(
                &ctx,
                &basis,
                functional(name),
                build(&ctx, &mol, convention, grid),
                None,
            )
            .expect("contribution");
            xc.integrator()
                .evaluate(&ctx, &spins[0], &spins[1])
                .expect("quadrature")
                .energy
        };
        for name in ["r2SCAN", "SCAN", "PBE"] {
            let reference = energy(
                name,
                Convention::Lebedev,
                GridSettings {
                    radial: 600,
                    angular_degree: 41,
                    prune: true,
                },
            );
            println!("{label} {name}/{basis_name}, HF density: radial count at degree 41");
            for radial in [35_usize, 60, 75, 90, 105, 120, 150, 200, 250, 300, 350] {
                let grid = GridSettings {
                    radial,
                    angular_degree: 41,
                    prune: true,
                };
                println!(
                    "  {radial:3}  product {:+.1e}  lebedev {:+.1e}",
                    energy(name, Convention::Product, grid) - reference,
                    energy(name, Convention::Lebedev, grid) - reference
                );
            }
            for radial in [90_usize, 250] {
                let reference = energy(
                    name,
                    Convention::Lebedev,
                    GridSettings {
                        radial,
                        angular_degree: 65,
                        prune: true,
                    },
                );
                println!("{label} {name}/{basis_name}, HF density: degree at {radial} shells");
                for degree in [17_u32, 23, 29, 35, 41, 53] {
                    let grid = GridSettings {
                        radial,
                        angular_degree: degree,
                        prune: true,
                    };
                    println!(
                        "  {degree:2}  lebedev {:+.1e}",
                        energy(name, Convention::Lebedev, grid) - reference
                    );
                }
            }
        }
    }
}

/// Alanine dipeptide, the larger molecule of `tools/perf-bench`.
#[allow(
    clippy::unreadable_literal,
    reason = "coordinates as the benchmark input writes them"
)]
/// The linear CH2 chain of `tests/tests/dft_scf.rs`: a gap of a few
/// millihartree under a local functional.
fn chain(n: usize) -> Molecule {
    let mut atoms = Vec::new();
    for i in 0..n {
        let z = i as f64 * 1.4;
        atoms.push(("C", [0.0, 0.0, z]));
        atoms.push(("H", [1.0, 0.0, z]));
        atoms.push(("H", [-1.0, 0.0, z]));
    }
    molecule(&atoms, 1)
}

/// Iterations of the default driver (stability analysis as the driver has
/// it) on the medium level: the product grid with its coarse twin, the new
/// grid with the product twin [`XcContribution::new`] gives it, and the new
/// grid with a twin in its own convention.
fn iterations() {
    let stretched = molecule(
        &[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.4, 1.1]),
            ("H", [0.0, -1.4, 1.1]),
        ],
        1,
    );
    let hydrogens = molecule(
        &[
            ("H", [0.0, 0.0, 0.0]),
            ("H", [0.0, 0.0, 1.6]),
            ("H", [0.0, 0.0, 3.2]),
            ("H", [0.0, 0.0, 4.8]),
            ("H", [0.0, 0.0, 6.4]),
            ("H", [0.0, 0.0, 8.0]),
        ],
        1,
    );
    let cases: [(&str, Molecule, &str, &str); 12] = [
        ("CH2 chain x4", chain(4), "STO-3G", "SVWN"),
        ("CH2 chain x4", chain(4), "STO-3G", "PBE"),
        ("CH2 chain x4", chain(4), "STO-3G", "B3LYP"),
        ("CH2 chain x3", chain(3), "STO-3G", "SVWN"),
        ("H6 stretched", hydrogens, "6-31G", "SVWN"),
        ("water stretched", stretched.clone(), "6-31G", "PBE"),
        ("water stretched", stretched, "6-31G", "B3LYP"),
        ("water", water(), "cc-pVDZ", "PBE"),
        ("water", water(), "cc-pVDZ", "B3LYP"),
        ("ethanol", ethanol(), "6-31G", "PBE"),
        ("NH2", amino_radical(), "6-31G", "B3LYP"),
        ("N2", nitrogen(), "cc-pVDZ", "PBE"),
    ];
    for (label, mol, basis_name, name) in cases {
        let basis = BasisSet::build(basis_name, &mol).expect("basis");
        for (tag, convention, twin) in [
            (
                "product grid, product twin",
                Convention::Product,
                Convention::Product,
            ),
            (
                "new grid, product twin",
                Convention::Lebedev,
                Convention::Product,
            ),
            (
                "new grid, new twin",
                Convention::Lebedev,
                Convention::Lebedev,
            ),
        ] {
            let ctx = Ctx::new();
            let engine = MdEngine::new();
            let xc = XcContribution::on_grid(
                &ctx,
                &basis,
                functional(name),
                build(&ctx, &mol, convention, GridSettings::medium()),
                Some(build(&ctx, &mol, twin, GridSettings::coarse())),
            )
            .expect("contribution");
            let scf = ScfSettings {
                max_iterations: 200,
                ..ScfSettings::default()
            };
            let outcome = if mol.multiplicity == 1 {
                rhf::run_with(&ctx, &mol, &basis, &engine, scf, Some(&xc))
                    .map(|r| (r.iterations, r.energy_total, r.residual))
            } else {
                uhf::run_with(&ctx, &mol, &basis, &engine, scf, Some(&xc))
                    .map(|r| (r.iterations, r.energy_total, r.residual))
            };
            match outcome {
                Ok((iterations, energy, residual)) => println!(
                    "{label:16} {name:6}/{basis_name:8} {tag:26} iterations {iterations:3}  \
                     E {energy:.10}  residual {residual:.1e}"
                ),
                Err(error) => {
                    println!("{label:16} {name:6}/{basis_name:8} {tag:26} FAILED {error}");
                }
            }
        }
    }
}

/// Self-consistent energies of one molecule over a ladder of grids, named
/// and unpruned, in both conventions and on the new rules under Becke's
/// cells.
fn ladder(basis_name: &str, which: &str) {
    let name = "SVWN";
    let mol = match which {
        "chain3" => chain(3),
        "chain4" => chain(4),
        "water" => water(),
        "ethanol" => ethanol(),
        "H2S" => hydrogen_sulfide(),
        "N2" => nitrogen(),
        other => panic!("{other}"),
    };
    let basis = BasisSet::build(basis_name, &mol).expect("basis");
    let unpruned = |radial, angular_degree| GridSettings {
        radial,
        angular_degree,
        prune: false,
    };
    for (label, grid) in [
        ("coarse", GridSettings::coarse()),
        ("medium", GridSettings::medium()),
        ("fine", GridSettings::fine()),
        ("(60,29)u", unpruned(60, 29)),
        ("(90,41)u", unpruned(90, 41)),
        ("(150,59)u", unpruned(150, 59)),
        ("(250,77)u", unpruned(250, 77)),
    ] {
        for (tag, convention) in [
            ("product", Convention::Product),
            ("lebedev", Convention::Lebedev),
        ] {
            let ctx = Ctx::new();
            let xc = XcContribution::on_grid(
                &ctx,
                &basis,
                functional(name),
                build(&ctx, &mol, convention, grid),
                None,
            )
            .expect("contribution");
            let scf = ScfSettings {
                max_iterations: 200,
                ..settings()
            };
            let result =
                rhf::run_with(&ctx, &mol, &basis, &MdEngine::new(), scf, Some(&xc)).expect("rks");
            println!(
                "{which} {name} {label:10} {tag:9} points {:8} E {:.10} iterations {}",
                xc.points(),
                result.energy_total,
                result.iterations
            );
        }
    }
}

/// VV10 nonlocal correlation at a Hartree–Fock density on the grids of the
/// two conventions against a fine one.
fn vv10(basis_name: &str) {
    use qemicore_dft::nonlocal::{Parameters, Vv10};
    use qemicore_dft::range_separated::NONLOCAL_GRID;
    // wB97M-V's b and C.
    let parameters = Parameters::new(6.0, 0.01).expect("parameters");
    for (label, mol) in [
        ("water", water()),
        ("H2S", hydrogen_sulfide()),
        ("N2", nitrogen()),
    ] {
        let ctx = Ctx::new();
        let basis = BasisSet::build(basis_name, &mol).expect("basis");
        let hf = rhf::run_with(&ctx, &mol, &basis, &MdEngine::new(), settings(), None).expect("hf");
        let energy = |grid: MolecularGrid| {
            let points = grid.len();
            let term = Vv10::on_grid(&ctx, &basis, parameters, grid).expect("vv10");
            (
                points,
                term.evaluate(&ctx, &hf.density).expect("energy").energy,
            )
        };
        let (reference_points, reference) = energy(build(
            &ctx,
            &mol,
            Convention::Lebedev,
            GridSettings {
                radial: 60,
                angular_degree: 47,
                prune: false,
            },
        ));
        println!(
            "{label} VV10/{basis_name}: reference {reference:.10} on {reference_points} points"
        );
        for (level, grid) in [
            ("nonlocal", NONLOCAL_GRID),
            ("coarse", GridSettings::coarse()),
            ("medium", GridSettings::medium()),
            ("fine", GridSettings::fine()),
        ] {
            for (tag, convention) in [
                ("product", Convention::Product),
                ("lebedev", Convention::Lebedev),
            ] {
                let (points, value) = energy(build(&ctx, &mol, convention, grid));
                println!(
                    "  {level:8} {tag:7} points {points:7}  dE {:+.2e}",
                    value - reference
                );
            }
        }
    }
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let what = arguments.next().unwrap_or_else(|| "levels".into());
    let basis = arguments.next().unwrap_or_else(|| "cc-pVDZ".into());
    let extra = arguments.next();
    match what.as_str() {
        "levels" => levels(&basis, extra.as_deref()),
        "floors" => floors(&basis),
        "floor-tables" => floor_tables(&basis),
        "rotation" => rotation(&basis),
        "consistency" => consistency(&basis),
        "iterations" => iterations(),
        "ladder" => ladder(&basis, extra.as_deref().unwrap_or("chain3")),
        "vv10" => vv10(&basis),
        other => panic!(
            "levels, floors, floor-tables, rotation, consistency, iterations, ladder or vv10; \
             got {other}"
        ),
    }
}
