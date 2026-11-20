//! The opt-in Lebedev grid scheme ([`GridScheme::Lebedev`]).
//!
//! The product scheme is the default and every other test of this crate is
//! on it; nothing here moves it, and the first test holds
//! [`MolecularGrid::build_scheme`] to that. The rest is the Lebedev scheme's
//! own evidence:
//!
//! * closed forms: normalized Gaussians on water, at the tolerances the
//!   product grid is held to in `src/grid/mod.rs`;
//! * the point bounds a planner reads;
//! * the floors and refusals of [`Functional::lebedev_grid`];
//! * **PySCF 2.13.0**: self-consistent r²SCAN and r²SCAN0 on water/6-31G and
//!   its cation at the scheme's r²SCAN floor, and B97M (no dispersion) at
//!   the scheme's B97M floor, against the reference energies of
//!   `tests/r2scan_scf.rs` and `tests/b97_family_scf.rs` (copied here; their
//!   provenance is stated there) at those tests' tolerances;
//! * the measured ordering: nearer the converged energy than the product
//!   grid on the default level;
//! * the SCF path: the small-gap chain of `tests/tests/dft_scf.rs` takes
//!   the product grid's iterations.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::b97m_v::{self, B97mD4};
use qemicore_dft::functional::lda::Svwn;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::functional::r2scan::{self, R2scan, R2scan0};
use qemicore_dft::functional::scan::Scan;
use qemicore_dft::functional::{Functional, LebedevGrid};
use qemicore_dft::grid::{GridScheme, GridSettings, MolecularGrid, lebedev};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::rhf::{self, ScfSettings};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::uhf;

const LEBEDEV: GridScheme = GridScheme::Lebedev;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, r)| Atom::new(s, Point::bohr(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// The water of `tests/r2scan_scf.rs` and `tests/b97_family_scf.rs`, Bohr.
fn water(charge: i32) -> Molecule {
    molecule(
        &[
            ("O", [0.0, 0.0, 0.221_103_6]),
            ("H", [0.0, 1.430_522_5, -0.882_525_7]),
            ("H", [0.0, -1.430_522_5, -0.882_525_7]),
        ],
        charge,
        if charge == 0 { 1 } else { 2 },
    )
}

/// The water of the grid's own unit tests.
fn grid_water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
            Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
            Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
        ],
        0,
        1,
    )
    .expect("molecule")
}

fn settings() -> ScfSettings {
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    settings
}

fn at(floor: qemicore_dft::functional::GridFloor) -> GridSettings {
    GridSettings {
        radial: floor.radial,
        angular_degree: floor.angular_degree,
        prune: true,
    }
}

fn gaussian_error(grid: &MolecularGrid, center: Point, exponent: f64) -> f64 {
    let norm = (exponent / std::f64::consts::PI).powf(1.5);
    let values: Vec<f64> = grid
        .points
        .iter()
        .map(|p| {
            let (dx, dy, dz) = (p.x - center.x, p.y - center.y, p.z - center.z);
            norm * (-exponent * (dx * dx + dy * dy + dz * dz)).exp()
        })
        .collect();
    (grid.integrate(&values) - 1.0).abs()
}

/// Self-consistent total energy on the scheme's grid.
fn energy(
    mol: &Molecule,
    basis: &BasisSet,
    functional: Box<dyn Functional>,
    grid: GridSettings,
    scheme: GridScheme,
) -> (f64, u32) {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let term = XcContribution::new_under(&ctx, mol, basis, functional, grid, scheme).expect("term");
    if mol.multiplicity == 1 {
        let state = rhf::run_with(&ctx, mol, basis, &engine, settings(), Some(&term)).expect("rks");
        (state.energy_total, state.iterations)
    } else {
        let state = uhf::run_with(&ctx, mol, basis, &engine, settings(), Some(&term)).expect("uks");
        (state.energy_total, state.iterations)
    }
}

/// The product scheme is the default and is `MolecularGrid::build` to the
/// bit: points, weights, owners and order.
#[test]
fn the_product_scheme_is_the_default_and_is_build_bit_for_bit() {
    assert_eq!(GridScheme::default(), GridScheme::Product);
    let ctx = Ctx::new();
    let mol = grid_water();
    for settings in [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings {
            radial: 24,
            angular_degree: 11,
            prune: false,
        },
    ] {
        let built = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
        let named =
            MolecularGrid::build_scheme(&ctx, &mol, settings, GridScheme::Product).expect("grid");
        assert_eq!(built.len(), named.len());
        assert_eq!(built.owners, named.owners);
        for k in 0..built.len() {
            assert_eq!(built.weights[k].to_bits(), named.weights[k].to_bits());
            assert_eq!(
                built.unpartitioned[k].to_bits(),
                named.unpartitioned[k].to_bits()
            );
            for (a, b) in [
                (built.points[k].x, named.points[k].x),
                (built.points[k].y, named.points[k].y),
                (built.points[k].z, named.points[k].z),
            ] {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        assert_eq!(
            settings
                .max_points_under(GridScheme::Product, 3)
                .expect("bound"),
            settings.max_points(3).expect("bound")
        );
        assert_eq!(
            settings
                .pruned_points_under(GridScheme::Product, &mol)
                .expect("bound"),
            settings.pruned_points(&mol).expect("bound")
        );
        // The other scheme is another grid.
        let other = MolecularGrid::build_scheme(&ctx, &mol, settings, LEBEDEV).expect("grid");
        assert_ne!(other.len(), built.len());
    }
}

/// A normalized Gaussian integrates to one wherever it is centred, at the
/// tolerances the product grid is held to, and nearer one than on the
/// product grid in each case.
///
/// Measured (Lebedev / product): on oxygen 2.1e-10 / 2.0e-8 and
/// 4.8e-13 / 6.0e-10 on the medium and fine levels, on hydrogen
/// 1.4e-10 / 2.4e-9 and 3.6e-11 / 3.1e-9, tight on oxygen 1.5e-9 / 1.9e-8
/// and 1.9e-10 / 4.8e-10.
#[test]
fn a_normalized_gaussian_integrates_to_one() {
    let ctx = Ctx::new();
    let mol = grid_water();
    for (settings, tolerance) in [(GridSettings::medium(), 1e-7), (GridSettings::fine(), 1e-8)] {
        let grid = MolecularGrid::build_scheme(&ctx, &mol, settings, LEBEDEV).expect("grid");
        let product = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
        for (label, center, exponent) in [
            ("on oxygen", mol.atoms[0].position, 1.5_f64),
            ("on hydrogen", mol.atoms[1].position, 0.8),
            ("tight on oxygen", mol.atoms[0].position, 40.0),
        ] {
            let error = gaussian_error(&grid, center, exponent);
            let before = gaussian_error(&product, center, exponent);
            println!("{label} at {settings:?}: {error:.1e}, product grid {before:.1e}");
            assert!(error < tolerance, "{label} at {settings:?}: {error:e}");
            assert!(
                error < before,
                "{label} at {settings:?}: {error:e} vs {before:e}"
            );
        }
    }
}

/// The bound a planner reads counts the shells the builder visits at the
/// rule pruning gives each, and the grid falls short of it only by what the
/// partition cutoff drops.
///
/// Shells per pruning band (below 0.375 Bohr, below 0.75, below 6, beyond)
/// from the radii `-5 ln(1 - x^3)` at the midpoints: oxygen has the
/// setting's shells and hydrogen five sixths of them; the bands take the
/// rules of `lebedev::matched` for a third, a half and all of the setting.
#[test]
fn the_point_bounds_count_what_the_builder_visits() {
    let ctx = Ctx::new();
    let mol = grid_water();
    for (settings, oxygen, hydrogen, rules, built) in [
        (
            GridSettings::coarse(),
            [15_usize, 3, 13, 4],
            [12_usize, 4, 11, 3],
            [14_usize, 50, 170, 50],
            7_478_usize,
        ),
        (
            GridSettings::medium(),
            [25, 6, 22, 7],
            [21, 5, 18, 6],
            [50, 110, 434, 110],
            32_100,
        ),
        (
            GridSettings::fine(),
            [37, 10, 33, 10],
            [31, 8, 28, 8],
            [110, 194, 974, 194],
            106_678,
        ),
    ] {
        assert_eq!(oxygen.iter().sum::<usize>(), settings.radial);
        assert_eq!(
            hydrogen.iter().sum::<usize>(),
            (5 * settings.radial).div_ceil(6)
        );
        let count = |shells: [usize; 4]| -> usize {
            shells.iter().zip(rules).map(|(n, rule)| n * rule).sum()
        };
        let bound = settings.pruned_points_under(LEBEDEV, &mol).expect("bound");
        assert_eq!(bound, count(oxygen) + 2 * count(hydrogen), "{settings:?}");
        assert_eq!(
            settings.max_points_under(LEBEDEV, 3).expect("bound"),
            3 * settings.radial * rules[2]
        );
        let grid = MolecularGrid::build_scheme(&ctx, &mol, settings, LEBEDEV).expect("grid");
        assert_eq!(grid.len(), built, "{settings:?}");
        assert!(built <= bound && 50 * (bound - built) < bound);
        assert!(grid.weights.iter().all(|w| w.is_finite() && *w > 0.0));
    }
    // No Lebedev rule reaches beyond degree 131, and an empty grid is
    // refused as the product grid refuses it.
    let beyond = GridSettings {
        radial: 4,
        angular_degree: 133,
        prune: false,
    };
    assert!(beyond.max_points_under(LEBEDEV, 1).is_err());
    assert!(MolecularGrid::build_scheme(&ctx, &mol, beyond, LEBEDEV).is_err());
    assert_eq!(lebedev::MAX_DEGREE, 131);
    let empty = GridSettings {
        radial: 0,
        ..GridSettings::medium()
    };
    assert_eq!(
        MolecularGrid::build_scheme(&ctx, &mol, empty, LEBEDEV)
            .expect_err("refused")
            .code(),
        "INVALID_INPUT"
    );
}

/// What each functional states about the scheme, and that the statement is
/// enforced where the grid meets the functional. The product scheme's
/// floors are untouched.
#[test]
fn floors_and_refusals_under_the_scheme() {
    let ctx = Ctx::new();
    let mol = water(0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    assert_eq!(Svwn.lebedev_grid(), LebedevGrid::Validated(None));
    assert_eq!(Pbe.lebedev_grid(), LebedevGrid::Validated(None));
    assert_eq!(Scan.lebedev_grid(), LebedevGrid::NotValidated);
    assert_eq!(
        R2scan.lebedev_grid(),
        LebedevGrid::Validated(Some(r2scan::LEBEDEV_GRID_FLOOR))
    );
    assert_eq!(
        B97mD4.lebedev_grid(),
        LebedevGrid::Validated(Some(b97m_v::LEBEDEV_GRID_FLOOR))
    );
    let (r2, b97) = (r2scan::LEBEDEV_GRID_FLOOR, b97m_v::LEBEDEV_GRID_FLOOR);
    assert_eq!((r2.radial, r2.angular_degree), (90, 29));
    assert_eq!((b97.radial, b97.angular_degree), (75, 35));
    // The product floors are what they were.
    assert_eq!(
        (r2scan::MINIMUM_RADIAL, r2scan::MINIMUM_ANGULAR_DEGREE),
        (150, 29)
    );
    assert_eq!(
        (b97m_v::MINIMUM_RADIAL, b97m_v::MINIMUM_ANGULAR_DEGREE),
        (75, 29)
    );

    let refused = |functional: Box<dyn Functional>, grid: GridSettings, scheme: GridScheme| {
        XcContribution::new_under(&ctx, &mol, &basis, functional, grid, scheme)
            .expect_err("refused")
            .code()
    };
    // SCAN is not validated on the scheme, at any grid.
    let dense = GridSettings {
        radial: 400,
        angular_degree: 41,
        prune: true,
    };
    assert_eq!(refused(Box::new(Scan), dense, LEBEDEV), "UNSUPPORTED");
    // r2SCAN: below its Lebedev floor in either direction, and the medium
    // level; its Lebedev floor is below the product floor and the product
    // scheme still refuses it.
    for grid in [
        GridSettings::medium(),
        GridSettings {
            radial: 89,
            ..at(r2)
        },
        GridSettings {
            angular_degree: 23,
            ..at(r2)
        },
    ] {
        assert_eq!(refused(Box::new(R2scan), grid, LEBEDEV), "UNSUPPORTED");
    }
    assert_eq!(
        refused(Box::new(R2scan), at(r2), GridScheme::Product),
        "UNSUPPORTED"
    );
    XcContribution::new_under(&ctx, &mol, &basis, Box::new(R2scan), at(r2), LEBEDEV)
        .expect("at the floor");
    XcContribution::new_under(
        &ctx,
        &mol,
        &basis,
        Box::new(R2scan),
        GridSettings::fine(),
        LEBEDEV,
    )
    .expect("the fine level reaches the floor");
    // B97M: the product floor's setting is refused on the scheme.
    assert_eq!(
        refused(
            Box::new(B97mD4),
            GridSettings {
                radial: 75,
                angular_degree: 29,
                prune: true
            },
            LEBEDEV
        ),
        "UNSUPPORTED"
    );
    XcContribution::new_under(&ctx, &mol, &basis, Box::new(B97mD4), at(b97), LEBEDEV)
        .expect("at the floor");
}

/// r²SCAN and r²SCAN0 on water/6-31G and the cation at the scheme's floor
/// are PySCF's, to the tolerances of `tests/r2scan_scf.rs` (its constants:
/// PySCF 2.13.0, libxc 7.0.0, unpruned (200, 1454)).
///
/// Measured: +7.8e-7, +5.6e-7 and, for the cation, -1.7e-7 Hartree.
#[test]
fn r2scan_at_the_scheme_floor_is_pyscfs() {
    const PYSCF_WATER: [(&str, f64); 2] = [
        ("r2SCAN", -76.342_672_721_384),
        ("r2SCAN0", -76.332_394_036_088),
    ];
    const PYSCF_CATION: f64 = -75.881_182_404_016;
    let family = |name: &str| -> Box<dyn Functional> {
        if name == "r2SCAN" {
            Box::new(R2scan)
        } else {
            Box::new(R2scan0)
        }
    };
    let floor = at(r2scan::LEBEDEV_GRID_FLOOR);
    let mol = water(0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    for (name, reference) in PYSCF_WATER {
        let (value, _) = energy(&mol, &basis, family(name), floor, LEBEDEV);
        println!(
            "water {name}/6-31G at the Lebedev floor: {:+.2e} from PySCF",
            value - reference
        );
        assert!((value - reference).abs() < 2e-6, "{name}: {value}");
    }
    let cation = water(1);
    let basis = BasisSet::build("6-31G", &cation).expect("basis");
    let (value, _) = energy(&cation, &basis, Box::new(R2scan0), floor, LEBEDEV);
    println!(
        "water cation r2SCAN0/6-31G at the Lebedev floor: {:+.2e} from PySCF",
        value - PYSCF_CATION
    );
    assert!((value - PYSCF_CATION).abs() < 2e-6, "{value}");
}

/// B97M without dispersion on water/6-31G and the cation at the scheme's
/// floor is PySCF's, to the `6e-6` of `tests/b97_family_scf.rs` (its
/// constants). At the product floor's setting the cation stands `1.04e-5`
/// off on this scheme, which is why the floor is one rule up.
///
/// Measured: +1.3e-6 and +1.2e-6 Hartree.
#[test]
fn b97m_at_the_scheme_floor_is_pyscfs() {
    const PYSCF_WATER_B97M: f64 = -76.402_302_621_223;
    const PYSCF_CATION_B97M: f64 = -75.942_095_703_325;
    let floor = at(b97m_v::LEBEDEV_GRID_FLOOR);
    for (charge, reference) in [(0, PYSCF_WATER_B97M), (1, PYSCF_CATION_B97M)] {
        let mol = water(charge);
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        let (value, _) = energy(&mol, &basis, Box::new(B97mD4), floor, LEBEDEV);
        println!(
            "charge {charge} B97M/6-31G at the Lebedev floor: {:+.2e} from PySCF",
            value - reference
        );
        assert!((value - reference).abs() < 6e-6, "charge {charge}: {value}");
    }
}

/// On the default level the scheme is nearer the converged energy than the
/// product grid, for a local and a gradient-corrected functional.
///
/// The reference is an unpruned (150, 53) grid of the scheme. Asserted
/// loosely: within a microhartree, and no further than the product grid.
#[test]
fn the_default_level_is_nearer_the_converged_energy_than_the_product_grid() {
    let mol = water(0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let reference_grid = GridSettings {
        radial: 150,
        angular_degree: 53,
        prune: false,
    };
    let make: [(&str, fn() -> Box<dyn Functional>); 2] =
        [("SVWN", || Box::new(Svwn)), ("PBE", || Box::new(Pbe))];
    for (name, functional) in make {
        let (reference, _) = energy(&mol, &basis, functional(), reference_grid, LEBEDEV);
        let (lebedev, _) = energy(&mol, &basis, functional(), GridSettings::medium(), LEBEDEV);
        let (product, _) = energy(
            &mol,
            &basis,
            functional(),
            GridSettings::medium(),
            GridScheme::Product,
        );
        let (new, old) = ((lebedev - reference).abs(), (product - reference).abs());
        println!("water {name}/6-31G, medium level: Lebedev {new:.1e}, product {old:.1e}");
        assert!(new < 1e-6, "{name}: {new:e}");
        assert!(new <= old, "{name}: {new:e} against {old:e}");
    }
}

/// The small-gap CH2 chain of `tests/tests/dft_scf.rs` converges on the
/// scheme inside the driver's default limit, in the product grid's
/// iterations: the warm-up twin is the product scheme's.
///
/// Measured: 22 on both; a coarse Lebedev twin took 71.
#[test]
fn the_small_gap_chain_keeps_the_product_grids_iterations() {
    let mut atoms = Vec::new();
    let to_bohr = 1.0 / 0.529_177_210_903;
    for i in 0..4 {
        let z = f64::from(i) * 1.4 * to_bohr;
        atoms.push(("C", [0.0, 0.0, z]));
        atoms.push(("H", [to_bohr, 0.0, z]));
        atoms.push(("H", [-to_bohr, 0.0, z]));
    }
    let mol = molecule(&atoms, 0, 1);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let run = |scheme: GridScheme| {
        let term = XcContribution::new_under(
            &ctx,
            &mol,
            &basis,
            Box::new(Svwn),
            GridSettings::medium(),
            scheme,
        )
        .expect("term");
        rhf::run_with(
            &ctx,
            &mol,
            &basis,
            &engine,
            ScfSettings::default(),
            Some(&term),
        )
        .expect("converges inside the default limit")
    };
    let (product, scheme) = (run(GridScheme::Product), run(LEBEDEV));
    println!(
        "CH2 chain SVWN/STO-3G: {} iterations on the product grid, {} on the Lebedev scheme",
        product.iterations, scheme.iterations
    );
    assert!(scheme.iterations <= product.iterations + 2);
    assert!((scheme.energy_total - product.energy_total).abs() < 1e-3);
}
