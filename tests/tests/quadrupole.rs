//! The electric quadrupole moment: the second-moment integrals against
//! quadrature and against the closed-form engine, the translation identity,
//! and the property against what symmetry, tracelessness and the sign
//! conventions of the literature demand.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::DEBYE_ANGSTROM_PER_AU_QUADRUPOLE;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, SOnlyEngine};
use qemicore_mol::io::Format;
use qemicore_mol::{Molecule, Point};
use qemicore_props::{Quadrupole, quadrupole};
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const H2: &str = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
const N2: &str = "2\nN2\nN 0 0 -0.55\nN 0 0 0.55\n";
const CO2: &str = "3\nCO2\nC 0 0 0\nO 0 0 1.16\nO 0 0 -1.16\n";
const HEH: &str = "2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n";

fn molecule(xyz: &str, charge: i32) -> Molecule {
    qemicore_mol::io::parse(xyz, Format::Xyz, charge, 1).expect("molecule")
}

fn coordinate(r: &Point, axis: Axis) -> f64 {
    match axis {
        Axis::X => r.x,
        Axis::Y => r.y,
        Axis::Z => r.z,
    }
}

fn integrals(
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    operator: OneElectronOperator,
) -> qemicore_tensor::dense::Matrix<f64> {
    engine
        .one_electron(&Ctx::new(), mol, basis, operator, Derivative::Value)
        .expect("integrals")
}

/// **The second-moment integrals against numerical quadrature.**
/// `⟨μ|x_k x_l|ν⟩` on the DFT grid, with the grid's own basis values, for
/// every pair in cc-pVDZ water — `s`, `p` and `d` functions, contracted
/// shells, so the `t = 2` Hermite slot is exercised on every angular
/// momentum, including the `s`–`s` pairs where it is absent from the table.
/// The overlap is checked first, so the tolerance is the grid's.
#[test]
fn the_second_moment_integrals_match_quadrature() {
    let ctx = Ctx::new();
    let mol = molecule(WATER, 0);
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::fine()).expect("grid");
    let values =
        qemicore_dft::basis_eval::evaluate(&ctx, &basis, &grid.points, false).expect("values");
    let n = basis.n_functions();
    let engine = MdEngine::new();

    let quadrature = |weight_of: &dyn Fn(&Point) -> f64| {
        let mut m = vec![0.0; n * n];
        for (p, point) in grid.points.iter().enumerate() {
            let w = grid.weights[p] * weight_of(point);
            let row = values.row(p);
            for mu in 0..n {
                for nu in 0..n {
                    m[mu * n + nu] += w * row[mu] * row[nu];
                }
            }
        }
        m
    };
    let worst = |numeric: &[f64], analytic: &qemicore_tensor::dense::Matrix<f64>| {
        let mut worst = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                worst = worst.max((numeric[mu * n + nu] - analytic.get(mu, nu)).abs());
            }
        }
        worst
    };
    let overlap = integrals(&engine, &mol, &basis, OneElectronOperator::Overlap);
    let grid_error = worst(&quadrature(&|_| 1.0), &overlap);
    assert!(
        grid_error < 1e-5,
        "the grid itself is off by {grid_error:.2e} on the overlap"
    );
    for (k, l) in Axis::PAIRS {
        let analytic = integrals(
            &engine,
            &mol,
            &basis,
            OneElectronOperator::SecondMoment(k, l),
        );
        let numeric = quadrature(&|r| coordinate(r, k) * coordinate(r, l));
        let d = worst(&numeric, &analytic);
        assert!(
            d < 20.0 * grid_error.max(1e-7),
            "{k:?}{l:?}: kernel off by {d:.2e} against the grid"
        );
        assert!(analytic.max_abs() > 0.1, "{k:?}{l:?}: trivial");
        assert!(analytic.is_symmetric(1e-12), "{k:?}{l:?}: not symmetric");
        let transposed = integrals(
            &engine,
            &mol,
            &basis,
            OneElectronOperator::SecondMoment(l, k),
        );
        let swap = analytic.axpy(-1.0, &transposed).expect("axpy").max_abs();
        assert!(
            swap < 1e-14,
            "{k:?}{l:?}: the axis order matters by {swap:.2e}"
        );
    }
}

/// The two engines agree on an `s`-only basis, and translating the molecule
/// along `x` by `d` obeys `⟨(x+d) y⟩ = ⟨xy⟩ + d ⟨y⟩` and
/// `⟨(x+d)²⟩ = ⟨x²⟩ + 2d ⟨x⟩ + d² S` exactly.
#[test]
fn the_kernels_agree_and_translate_correctly() {
    let md = MdEngine::new();
    let s_only = SOnlyEngine::new();
    let h2 = molecule(H2, 0);
    let h2_basis = BasisSet::build("STO-3G", &h2).expect("basis");
    for (k, l) in Axis::PAIRS {
        let a = integrals(&md, &h2, &h2_basis, OneElectronOperator::SecondMoment(k, l));
        let b = integrals(
            &s_only,
            &h2,
            &h2_basis,
            OneElectronOperator::SecondMoment(k, l),
        );
        let d = a.axpy(-1.0, &b).expect("axpy").max_abs();
        assert!(d < 1e-12, "{k:?}{l:?}: engines differ by {d:.2e}");
    }

    let mol = molecule(WATER, 0);
    let sto = BasisSet::build("STO-3G", &mol).expect("basis");
    let shift = 1.3;
    let moved = qemicore_mol::io::parse(
        "3\nwater\nO 1.3 0.0 0.0\nH 1.3 0.757 0.587\nH 1.3 -0.757 0.587\n",
        Format::Xyz,
        0,
        1,
    )
    .expect("molecule");
    let moved_basis = BasisSet::build("STO-3G", &moved).expect("basis");
    let d = shift * qemicore_common::units::BOHR_PER_ANGSTROM;
    let at = |op: OneElectronOperator| integrals(&md, &mol, &sto, op);
    let after = |op: OneElectronOperator| integrals(&md, &moved, &moved_basis, op);

    let expected = at(OneElectronOperator::SecondMoment(Axis::X, Axis::Y))
        .axpy(d, &at(OneElectronOperator::Dipole(Axis::Y)))
        .expect("axpy");
    let got = after(OneElectronOperator::SecondMoment(Axis::X, Axis::Y));
    let err = got.axpy(-1.0, &expected).expect("axpy").max_abs();
    assert!(err < 1e-10, "xy translation identity off by {err:.2e}");

    let expected = at(OneElectronOperator::SecondMoment(Axis::X, Axis::X))
        .axpy(2.0 * d, &at(OneElectronOperator::Dipole(Axis::X)))
        .expect("axpy")
        .axpy(d * d, &at(OneElectronOperator::Overlap))
        .expect("axpy");
    let got = after(OneElectronOperator::SecondMoment(Axis::X, Axis::X));
    let err = got.axpy(-1.0, &expected).expect("axpy").max_abs();
    assert!(err < 1e-10, "xx translation identity off by {err:.2e}");
}

fn assert_traceless_and_symmetric(q: &Quadrupole, what: &str) {
    let t = q.traceless_au;
    let trace = t[0][0] + t[1][1] + t[2][2];
    assert!(trace.abs() < 1e-10, "{what}: trace {trace:.2e}");
    for (k, row) in t.iter().enumerate() {
        for (l, &value) in row.iter().enumerate() {
            assert!(
                (value - t[l][k]).abs() < 1e-12,
                "{what}: not symmetric at {k}{l}"
            );
        }
    }
}

/// **The quadrupole is physical.** Traceless and symmetric for everything.
/// A linear molecule along `z` has `Θ_xx = Θ_yy = −Θ_zz/2`; H₂ is positive
/// (the protons dominate the elongated cloud, +0.65 D·Å measured), N₂ is
/// negative (the π cloud wins, −1.4 D·Å measured) and CO₂ is strongly
/// negative (−4.3 D·Å measured), so a sign convention slip fails three ways.
/// Water's off-diagonal elements vanish by C₂ᵥ symmetry in this orientation.
/// HeH⁺ is charged and polar, so its quadrupole depends on the origin, and
/// about the centre of nuclear charge it must not move with the molecule.
#[test]
fn the_quadrupole_is_physical() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let run = |mol: &Molecule, basis: &str| {
        let basis = BasisSet::build(basis, mol).expect("basis");
        let scf = rhf::run(&ctx, mol, &basis, &engine, ScfSettings::default()).expect("rhf");
        quadrupole(&ctx, &engine, mol, &basis, &scf.density).expect("quadrupole")
    };
    let linear = |name: &str, q: &Quadrupole| -> f64 {
        assert_traceless_and_symmetric(q, name);
        let t = q.debye_angstrom();
        assert!(
            (t[0][0] - t[1][1]).abs() < 1e-8 && (t[0][0] + 0.5 * t[2][2]).abs() < 1e-8,
            "{name}: not axially symmetric: {t:?}"
        );
        assert!(
            t[0][1].abs() < 1e-8 && t[0][2].abs() < 1e-8 && t[1][2].abs() < 1e-8,
            "{name}: off-diagonal elements {t:?}"
        );
        eprintln!("{name} HF/cc-pVDZ Θ_zz {:.4} D·Å", t[2][2]);
        t[2][2]
    };

    let h2 = linear("H2", &run(&molecule(H2, 0), "cc-pVDZ"));
    assert!((0.3..1.0).contains(&h2), "H2 Θ_zz {h2:.3} D·Å");
    let n2 = linear("N2", &run(&molecule(N2, 0), "cc-pVDZ"));
    assert!((-2.0..-0.7).contains(&n2), "N2 Θ_zz {n2:.3} D·Å");
    let co2 = linear("CO2", &run(&molecule(CO2, 0), "cc-pVDZ"));
    assert!((-6.0..-3.0).contains(&co2), "CO2 Θ_zz {co2:.3} D·Å");

    let water = run(&molecule(WATER, 0), "cc-pVDZ");
    assert_traceless_and_symmetric(&water, "water");
    let t = water.traceless_au;
    assert!(
        t[0][1].abs() < 1e-8 && t[0][2].abs() < 1e-8 && t[1][2].abs() < 1e-8,
        "water: off-diagonal elements {t:?}"
    );
    let da = water.debye_angstrom();
    for k in 0..3 {
        assert!((da[k][k] - t[k][k] * DEBYE_ANGSTROM_PER_AU_QUADRUPOLE).abs() < 1e-12);
    }
    eprintln!(
        "water HF/cc-pVDZ Θ (D·Å): xx {:.4} yy {:.4} zz {:.4}",
        da[0][0], da[1][1], da[2][2]
    );

    let ion = run(&molecule(HEH, 1), "cc-pVDZ");
    let moved = run(
        &qemicore_mol::io::parse(
            "2\nHeH+\nHe 2.0 -1.0 0.5\nH 2.0 -1.0 1.27\n",
            Format::Xyz,
            1,
            1,
        )
        .expect("molecule"),
        "cc-pVDZ",
    );
    for k in 0..3 {
        for l in 0..3 {
            assert!(
                (ion.traceless_au[k][l] - moved.traceless_au[k][l]).abs() < 1e-8,
                "HeH+ quadrupole moved with the origin: {:?} vs {:?}",
                ion.traceless_au,
                moved.traceless_au
            );
        }
    }
}

#[test]
fn the_result_carries_the_quadrupole() {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},"task":{{"prop":"energy"}},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#,
        geom = serde_json::to_string(CO2).expect("geometry"),
    );
    let spec = qemicore::common::schema::job::JobSpec::from_json(&json).expect("spec");
    let result = qemicore::workflow::execute(&Ctx::new(), &spec).expect("execute");
    let block = result
        .props
        .as_ref()
        .and_then(|p| p.quadrupole.as_ref())
        .expect("quadrupole block");
    assert!(
        block.debye_angstrom[2][2] < -1.0,
        "{:?}",
        block.debye_angstrom
    );
    let trace = block.au[0][0] + block.au[1][1] + block.au[2][2];
    assert!(trace.abs() < 1e-10);
    assert!(block.origin_bohr[2].abs() < 1e-12);
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Quadrupole moment"), "{report}");
}
