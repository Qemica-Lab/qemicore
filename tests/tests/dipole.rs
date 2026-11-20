//! The electric dipole moment: the integrals against quadrature, and the
//! property against what symmetry and origin-independence demand.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::DEBYE_PER_AU_DIPOLE;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, SOnlyEngine};
use qemicore_mol::io::Format;
use qemicore_mol::{Molecule, Point};
use qemicore_props::dipole;
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const H2: &str = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
const HEH: &str = "2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n";

fn molecule(xyz: &str, charge: i32) -> Molecule {
    qemicore_mol::io::parse(xyz, Format::Xyz, charge, 1).expect("molecule")
}

/// **The position integrals against numerical quadrature.** `⟨μ|x_k|ν⟩` on
/// the DFT grid, with the grid's own basis values, for every pair in
/// cc-pVDZ water — `s`, `p` and `d` functions, contracted shells — must agree
/// with the Hermite kernel to the grid's own accuracy. The overlap is checked
/// the same way first, so the tolerance is the grid's and not the kernel's.
#[test]
fn the_position_integrals_match_quadrature() {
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
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let grid_error = worst(&quadrature(&|_| 1.0), &overlap);
    assert!(
        grid_error < 1e-5,
        "the grid itself is off by {grid_error:.2e} on the overlap"
    );
    for axis in Axis::ALL {
        let analytic = engine
            .one_electron(
                &ctx,
                &mol,
                &basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .expect("dipole integrals");
        let numeric = quadrature(&|r| match axis {
            Axis::X => r.x,
            Axis::Y => r.y,
            Axis::Z => r.z,
        });
        let d = worst(&numeric, &analytic);
        assert!(
            d < 10.0 * grid_error.max(1e-7),
            "{axis:?}: kernel off by {d:.2e} against the grid"
        );
        assert!(analytic.max_abs() > 0.1, "{axis:?}: trivial");
        assert!(analytic.is_symmetric(1e-12), "{axis:?}: not symmetric");
    }
}

/// The two engines agree on an `s`-only basis, and translating the molecule
/// shifts every integral by exactly the displacement times the overlap.
#[test]
fn the_kernels_agree_and_translate_correctly() {
    let ctx = Ctx::new();
    let mol = molecule(WATER, 0);
    let sto = BasisSet::build("STO-3G", &mol).expect("basis");
    let md = MdEngine::new();
    let s_only = SOnlyEngine::new();
    // STO-3G water has p functions, so compare on H2 where it is s-only.
    let h2 = molecule(H2, 0);
    let h2_basis = BasisSet::build("STO-3G", &h2).expect("basis");
    for axis in Axis::ALL {
        let a = md
            .one_electron(
                &ctx,
                &h2,
                &h2_basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .expect("md");
        let b = s_only
            .one_electron(
                &ctx,
                &h2,
                &h2_basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .expect("s-only");
        let d = a.axpy(-1.0, &b).expect("axpy").max_abs();
        assert!(d < 1e-12, "{axis:?}: engines differ by {d:.2e}");
    }
    // Translation: ⟨μ|x + d|ν⟩ = ⟨μ|x|ν⟩ + d ⟨μ|ν⟩.
    let shift = 1.3;
    let moved = qemicore_mol::io::parse(
        "3\nwater\nO 1.3 0.0 0.0\nH 1.3 0.757 0.587\nH 1.3 -0.757 0.587\n",
        Format::Xyz,
        0,
        1,
    )
    .expect("molecule");
    let moved_basis = BasisSet::build("STO-3G", &moved).expect("basis");
    let x0 = md
        .one_electron(
            &ctx,
            &mol,
            &sto,
            OneElectronOperator::Dipole(Axis::X),
            Derivative::Value,
        )
        .expect("x");
    let x1 = md
        .one_electron(
            &ctx,
            &moved,
            &moved_basis,
            OneElectronOperator::Dipole(Axis::X),
            Derivative::Value,
        )
        .expect("x");
    let overlap = md
        .one_electron(
            &ctx,
            &mol,
            &sto,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let shift_bohr = shift * qemicore_common::units::BOHR_PER_ANGSTROM;
    let expected = x0.axpy(shift_bohr, &overlap).expect("axpy");
    let d = x1.axpy(-1.0, &expected).expect("axpy").max_abs();
    assert!(d < 1e-10, "translation identity off by {d:.2e}");
}

/// **The property.** H₂ has none; water's lies along its axis with a
/// Hartree–Fock magnitude near two Debye; a cation's is origin-dependent,
/// and reporting it about the centre of nuclear charge makes it
/// translation-invariant.
#[test]
fn the_dipole_is_physical() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let run = |mol: &Molecule, basis: &str| {
        let basis = BasisSet::build(basis, mol).expect("basis");
        let scf = rhf::run(&ctx, mol, &basis, &engine, ScfSettings::default()).expect("rhf");
        dipole(&ctx, &engine, mol, &basis, &scf.density).expect("dipole")
    };
    let h2 = run(&molecule(H2, 0), "cc-pVDZ");
    assert!(
        h2.magnitude_debye() < 1e-8,
        "H2 has a dipole of {:.2e} D",
        h2.magnitude_debye()
    );

    let water = run(&molecule(WATER, 0), "cc-pVDZ");
    assert!(
        water.au[0].abs() < 1e-8 && water.au[1].abs() < 1e-8,
        "water's dipole is off-axis: {:?}",
        water.au
    );
    let magnitude = water.magnitude_debye();
    eprintln!("water HF/cc-pVDZ dipole {magnitude:.4} D");
    assert!(
        (1.7..2.4).contains(&magnitude),
        "water HF/cc-pVDZ dipole {magnitude:.3} D"
    );
    assert!(water.au[2] > 0.0, "points from O towards the hydrogens");
    assert!((water.debye()[2] - water.au[2] * DEBYE_PER_AU_DIPOLE).abs() < 1e-12);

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
        assert!(
            (ion.au[k] - moved.au[k]).abs() < 1e-8,
            "HeH+ dipole moved with the origin: {:?} vs {:?}",
            ion.au,
            moved.au
        );
    }
    assert!(
        ion.magnitude_debye() > 0.1,
        "HeH+ has a dipole about its centre of charge"
    );
}

/// The workflow reports it, in the result and the report.
#[test]
fn the_result_carries_the_dipole() {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},"task":{{"prop":"energy"}},"method":{{"method":"RHF","basis":"STO-3G"}}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    let spec = qemicore::common::schema::job::JobSpec::from_json(&json).expect("spec");
    let result = qemicore::workflow::execute(&Ctx::new(), &spec).expect("execute");
    let block = result
        .props
        .as_ref()
        .and_then(|p| p.dipole.as_ref())
        .expect("dipole block");
    assert!(block.magnitude_debye > 1.0 && block.magnitude_debye < 2.5);
    assert!(block.origin_bohr[0].abs() < 1e-12);
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Dipole moment"), "{report}");
}
