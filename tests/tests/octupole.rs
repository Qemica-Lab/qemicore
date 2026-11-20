//! The electric octupole moment: the third-moment integrals against
//! quadrature and against the closed-form engine, the translation identities,
//! and the property against what parity, symmetry and tracelessness demand.
//!
//! Every check here is a statement about the chemistry or the algebra rather
//! than a comparison against a tabulated number. That is deliberate: an
//! octupole is quoted in the literature under at least two conventions that
//! differ by a factor, and a test that pinned a published magnitude would be
//! asserting a convention as much as a calculation. Parity, `T_d` symmetry and
//! origin invariance are conventions-free, and each fails for a real error.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::DEBYE_ANGSTROM2_PER_AU_OCTUPOLE;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, SOnlyEngine};
use qemicore_mol::io::Format;
use qemicore_mol::{Molecule, Point};
use qemicore_props::{Octupole, octupole};
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const H2: &str = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
const N2: &str = "2\nN2\nN 0 0 -0.55\nN 0 0 0.55\n";
const HEH: &str = "2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n";
/// Methane at `r(CH) = 1.087` Å, the carbon at the origin and the hydrogens on
/// alternate corners of a cube: `a = r/√3 = 0.62758` Å.
const METHANE: &str = "5\nmethane\nC 0 0 0\nH 0.62758 0.62758 0.62758\n\
                       H 0.62758 -0.62758 -0.62758\nH -0.62758 0.62758 -0.62758\n\
                       H -0.62758 -0.62758 0.62758\n";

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

#[test]
fn fourth_moment_kernels_agree_translate_and_permute() {
    let ctx = Ctx::new();
    let md = MdEngine::new();
    let s_only = SOnlyEngine::new();
    let mut mol = molecule(HEH, 1);
    for atom in &mut mol.atoms {
        atom.position.x += 0.4;
        atom.position.y -= 0.7;
    }
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    for (i, j, k, l) in Axis::QUADRUPLES {
        let op = OneElectronOperator::FourthMoment(i, j, k, l);
        let a = integrals(&md, &mol, &basis, op);
        let b = integrals(&s_only, &mol, &basis, op);
        assert!(a.axpy(-1.0, &b).unwrap().max_abs() < 1e-12);
        for op in [
            OneElectronOperator::FourthMoment(l, k, j, i),
            OneElectronOperator::FourthMoment(j, i, k, l),
            OneElectronOperator::FourthMoment(i, k, j, l),
        ] {
            assert_eq!(a, integrals(&md, &mol, &basis, op));
        }
    }
    // Fourth-order binomial identity, including all lower orders.
    let water = molecule(WATER, 0);
    let basis = BasisSet::build("cc-pVDZ", &water).unwrap();
    let d = 0.63_f64;
    let mut moved = water.clone();
    for atom in &mut moved.atoms {
        atom.position.x += d;
    }
    let moved_basis = BasisSet::build("cc-pVDZ", &moved).unwrap();
    let x = Axis::X;
    let op = OneElectronOperator::FourthMoment(x, x, x, x);
    let mut expected = integrals(&md, &water, &basis, op);
    for (coefficient, lower) in [
        (4.0 * d, OneElectronOperator::ThirdMoment(x, x, x)),
        (6.0 * d * d, OneElectronOperator::SecondMoment(x, x)),
        (4.0 * d.powi(3), OneElectronOperator::Dipole(x)),
        (d.powi(4), OneElectronOperator::Overlap),
    ] {
        expected = expected
            .axpy(coefficient, &integrals(&md, &water, &basis, lower))
            .unwrap();
    }
    let got = integrals(&md, &moved, &moved_basis, op);
    assert!(got.axpy(-1.0, &expected).unwrap().max_abs() < 1e-11);
    let tiny = Ctx::new().with_memory_limit(1);
    // Engine matrix reservations start at 1 MiB. Enlarge the basis so this
    // tests actual large-array admission, not intentionally untracked scratch.
    let mut memory_basis = basis.clone();
    for _ in 0..16 {
        memory_basis.shells.extend_from_slice(&basis.shells);
    }
    assert_eq!(
        md.one_electron(&tiny, &water, &memory_basis, op, Derivative::Value)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(
        md.one_electron(&ctx, &water, &basis, op, Derivative::First)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        md.one_electron(&ctx, &water, &basis, op, Derivative::Value)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn fourth_moment_integrals_match_independent_grid_quadrature() {
    let ctx = Ctx::new();
    let mol = molecule(WATER, 0);
    let basis = BasisSet::build("cc-pVDZ", &mol).unwrap();
    let grid = MolecularGrid::build(&ctx, &mol, GridSettings::fine()).unwrap();
    let values = qemicore_dft::basis_eval::evaluate(&ctx, &basis, &grid.points, false).unwrap();
    let n = basis.n_functions();
    for (i, j, k, l) in Axis::QUADRUPLES {
        let analytic = integrals(
            &MdEngine::new(),
            &mol,
            &basis,
            OneElectronOperator::FourthMoment(i, j, k, l),
        );
        let mut numerical = vec![0.0; n * n];
        for (p, point) in grid.points.iter().enumerate() {
            let weight = grid.weights[p]
                * coordinate(point, i)
                * coordinate(point, j)
                * coordinate(point, k)
                * coordinate(point, l);
            let row = values.row(p);
            for mu in 0..n {
                for nu in 0..n {
                    numerical[mu * n + nu] += weight * row[mu] * row[nu];
                }
            }
        }
        for mu in 0..n {
            for nu in 0..n {
                // Absolute grid allowance selected before comparison, with a
                // small relative allowance for diffuse fourth moments.
                let value = analytic.get(mu, nu);
                assert!(
                    (numerical[mu * n + nu] - value).abs() < 2e-5 * value.abs().max(1.0),
                    "{i:?}{j:?}{k:?}{l:?} ({mu},{nu}): {} vs {value}",
                    numerical[mu * n + nu]
                );
            }
        }
    }
}

#[test]
fn hexadecapole_is_traceless_translation_covariant_and_thread_deterministic() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = molecule(HEH, 1);
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let reference = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let run = |m: &Molecule, b: &BasisSet| {
        qemicore_props::hexadecapole(&ctx, &engine, m, b, &reference.density).unwrap()
    };
    let expected = run(&mol, &basis);
    assert!(expected.traceless_au[2][2][2][2].abs() > 0.1);
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(expected, pool.install(|| run(&mol, &basis)));
    }
    let delta = [2.3, -1.1, 0.7];
    let mut moved = mol.clone();
    for atom in &mut moved.atoms {
        atom.position = Point::bohr(
            atom.position.x + delta[0],
            atom.position.y + delta[1],
            atom.position.z + delta[2],
        );
    }
    let moved_basis = BasisSet::build("6-31G", &moved).unwrap();
    let got = run(&moved, &moved_basis);
    for (axis, d) in delta.iter().enumerate() {
        assert!((got.origin[axis] - expected.origin[axis] - d).abs() < 1e-14);
    }
    let tensor = expected.traceless_au;
    let converted = expected.debye_angstrom_cubed();
    for i in 0..3 {
        for j in 0..3 {
            assert!((0..3).map(|a| tensor[i][j][a][a]).sum::<f64>().abs() < 1e-10);
            for k in 0..3 {
                for l in 0..3 {
                    assert!((tensor[i][j][k][l] - got.traceless_au[i][j][k][l]).abs() < 1e-10);
                    assert_eq!(tensor[i][j][k][l].to_bits(), tensor[l][j][i][k].to_bits());
                    let units = qemicore_common::units::DEBYE_PER_AU_DIPOLE
                        / qemicore_common::units::BOHR_PER_ANGSTROM.powi(3);
                    assert!((converted[i][j][k][l] - units * tensor[i][j][k][l]).abs() < 1e-12);
                }
            }
        }
    }
    // An arbitrary non-normalized density still translates as supplied.
    let density = reference.density.axpy(0.3, &reference.density).unwrap();
    let a = qemicore_props::hexadecapole(&ctx, &engine, &mol, &basis, &density).unwrap();
    let b = qemicore_props::hexadecapole(&ctx, &engine, &moved, &moved_basis, &density).unwrap();
    assert!((a.traceless_au[2][2][2][2] - b.traceless_au[2][2][2][2]).abs() < 1e-10);
}

#[test]
fn hexadecapole_reaches_workflow_report_and_additive_result_schema() {
    use qemicore_common::schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    };
    for (method, functional) in [
        ("RHF", ""),
        ("UHF", ""),
        ("ROHF", ""),
        ("RHF", ",\"functional\":\"PBE\""),
    ] {
        let mult = if matches!(method, "UHF" | "ROHF") {
            3
        } else {
            1
        };
        let spec = JobSpec::from_json(&format!(r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n","mult":{mult}}},"method":{{"method":"{method}","basis":"STO-3G"{functional}}}}}"#)).unwrap();
        let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        // A converged triplet can carry the existing SCF stability warning;
        // the diagnostic must still be present for that converged density.
        assert!(
            matches!(result.status, Status::Ok | Status::Warn),
            "{:?}",
            result.warnings
        );
        let h = result
            .props
            .as_ref()
            .unwrap()
            .hexadecapole
            .as_ref()
            .unwrap();
        assert!(h.au[2][2][2][2].abs() > 1e-3);
        let restored = CalcResult::from_json(&result.to_json().unwrap()).unwrap();
        assert_eq!(
            h,
            restored
                .props
                .as_ref()
                .unwrap()
                .hexadecapole
                .as_ref()
                .unwrap()
        );
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Hexadecapole moment (traceless, Buckingham)"));
        assert!(report.contains("zzzz"));
        assert!(report.contains("D·Å³"));
        let mut old: serde_json::Value = serde_json::from_str(&result.to_json().unwrap()).unwrap();
        old["props"].as_object_mut().unwrap().remove("hexadecapole");
        let restored = CalcResult::from_json(&old.to_string()).unwrap();
        assert!(restored.props.as_ref().unwrap().hexadecapole.is_none());
        assert!(
            !qemicore_common::report::markdown::render(&restored)
                .unwrap()
                .contains("Hexadecapole")
        );
    }
}

/// **The third-moment integrals against numerical quadrature.**
///
/// `⟨μ|x_k x_l x_m|ν⟩` on the DFT grid, with the grid's own basis values, for
/// every one of the ten distinct triples over cc-pVDZ water — `s`, `p` and `d`
/// functions and contracted shells, so the `t = 3` Hermite slot is exercised
/// at every angular momentum, including the `s`–`s` pairs where the `E` table
/// stops at `t = 0` and the whole moment comes from the recurrence.
///
/// The overlap is checked first, so the tolerance is the grid's own and not a
/// number chosen to make this pass. Third moments are larger than second ones
/// on the same distribution — they carry another factor of a coordinate — so
/// the allowance scales accordingly.
#[test]
fn the_third_moment_integrals_match_quadrature() {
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

    let mut largest = 0.0_f64;
    for (k, l, m) in Axis::TRIPLES {
        let analytic = integrals(
            &engine,
            &mol,
            &basis,
            OneElectronOperator::ThirdMoment(k, l, m),
        );
        let numeric = quadrature(&|r| coordinate(r, k) * coordinate(r, l) * coordinate(r, m));
        let d = worst(&numeric, &analytic);
        assert!(
            d < 100.0 * grid_error.max(1e-7),
            "{k:?}{l:?}{m:?}: kernel off by {d:.2e} against the grid"
        );
        assert!(
            analytic.is_symmetric(1e-12),
            "{k:?}{l:?}{m:?}: not symmetric"
        );
        largest = largest.max(analytic.max_abs());

        // Permuting the operator's axes cannot change the integral, the three
        // factors commuting. A kernel that read the axes positionally rather
        // than by how many point along each direction would fail here and
        // nowhere else, since `xxy` and `xyx` differ only in the argument order.
        for (a, b, c) in [(l, k, m), (m, l, k), (k, m, l), (l, m, k), (m, k, l)] {
            let permuted = integrals(
                &engine,
                &mol,
                &basis,
                OneElectronOperator::ThirdMoment(a, b, c),
            );
            let swap = analytic.axpy(-1.0, &permuted).expect("axpy").max_abs();
            assert!(
                swap < 1e-14,
                "{k:?}{l:?}{m:?}: the axis order matters by {swap:.2e}"
            );
        }
    }
    assert!(largest > 0.1, "every third moment came out trivially small");
}

/// The two engines agree on an `s`-only basis, and translating the molecule
/// along `x` by `d` obeys the binomial identities exactly:
/// `⟨(x+d)yz⟩ = ⟨xyz⟩ + d⟨yz⟩`, `⟨(x+d)²y⟩ = ⟨x²y⟩ + 2d⟨xy⟩ + d²⟨y⟩` and
/// `⟨(x+d)³⟩ = ⟨x³⟩ + 3d⟨x²⟩ + 3d²⟨x⟩ + d³S`.
///
/// The three cover the three ways a direction can carry the operator: once,
/// twice and three times. Each brings in a different order of the Hermite
/// recurrence, so a coefficient wrong at one order fails one identity and
/// leaves the others standing.
#[test]
fn the_kernels_agree_and_translate_correctly() {
    let md = MdEngine::new();
    let s_only = SOnlyEngine::new();
    let h2 = molecule(H2, 0);
    let h2_basis = BasisSet::build("STO-3G", &h2).expect("basis");
    for (k, l, m) in Axis::TRIPLES {
        let a = integrals(
            &md,
            &h2,
            &h2_basis,
            OneElectronOperator::ThirdMoment(k, l, m),
        );
        let b = integrals(
            &s_only,
            &h2,
            &h2_basis,
            OneElectronOperator::ThirdMoment(k, l, m),
        );
        let d = a.axpy(-1.0, &b).expect("axpy").max_abs();
        assert!(d < 1e-12, "{k:?}{l:?}{m:?}: engines differ by {d:.2e}");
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

    let expected = at(OneElectronOperator::ThirdMoment(Axis::X, Axis::Y, Axis::Z))
        .axpy(d, &at(OneElectronOperator::SecondMoment(Axis::Y, Axis::Z)))
        .expect("axpy");
    let got = after(OneElectronOperator::ThirdMoment(Axis::X, Axis::Y, Axis::Z));
    let err = got.axpy(-1.0, &expected).expect("axpy").max_abs();
    assert!(err < 1e-10, "xyz translation identity off by {err:.2e}");

    let expected = at(OneElectronOperator::ThirdMoment(Axis::X, Axis::X, Axis::Y))
        .axpy(
            2.0 * d,
            &at(OneElectronOperator::SecondMoment(Axis::X, Axis::Y)),
        )
        .expect("axpy")
        .axpy(d * d, &at(OneElectronOperator::Dipole(Axis::Y)))
        .expect("axpy");
    let got = after(OneElectronOperator::ThirdMoment(Axis::X, Axis::X, Axis::Y));
    let err = got.axpy(-1.0, &expected).expect("axpy").max_abs();
    assert!(err < 1e-10, "xxy translation identity off by {err:.2e}");

    let expected = at(OneElectronOperator::ThirdMoment(Axis::X, Axis::X, Axis::X))
        .axpy(
            3.0 * d,
            &at(OneElectronOperator::SecondMoment(Axis::X, Axis::X)),
        )
        .expect("axpy")
        .axpy(3.0 * d * d, &at(OneElectronOperator::Dipole(Axis::X)))
        .expect("axpy")
        .axpy(d * d * d, &at(OneElectronOperator::Overlap))
        .expect("axpy");
    let got = after(OneElectronOperator::ThirdMoment(Axis::X, Axis::X, Axis::X));
    let err = got.axpy(-1.0, &expected).expect("axpy").max_abs();
    assert!(err < 1e-9, "xxx translation identity off by {err:.2e}");
}

/// Full permutation symmetry, and tracelessness in every contracted pair.
#[expect(
    clippy::needless_range_loop,
    reason = "the loop variables are the tensor's indices and appear permuted \
              inside the body; `enumerate` would name one of the three and hide \
              that the assertion is about all six orderings of them"
)]
fn assert_traceless_and_symmetric(o: &Octupole, what: &str) {
    let t = o.traceless_au;
    let scale = t
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        .max(1.0);
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                for permuted in [t[k][m][l], t[l][k][m], t[l][m][k], t[m][k][l], t[m][l][k]] {
                    assert!(
                        (t[k][l][m] - permuted).abs() < 1e-12 * scale,
                        "{what}: not symmetric at {k}{l}{m}"
                    );
                }
            }
        }
    }
    // Three contractions, all of which must vanish — and by symmetry they are
    // one condition, so checking the first only would pass a tensor that was
    // traceless in the wrong index.
    for m in 0..3 {
        let over_first: f64 = (0..3).map(|d| t[d][d][m]).sum();
        let over_second: f64 = (0..3).map(|d| t[d][m][d]).sum();
        let over_third: f64 = (0..3).map(|d| t[m][d][d]).sum();
        for (which, value) in [
            ("kk", over_first),
            ("kmk", over_second),
            ("mkk", over_third),
        ] {
            assert!(
                value.abs() < 1e-9 * scale,
                "{what}: contraction {which} over index {m} is {value:.2e}"
            );
        }
    }
}

/// A converged RHF density's octupole, about the centre of nuclear charge.
fn run(mol: &Molecule, basis: &str) -> Octupole {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let basis = BasisSet::build(basis, mol).expect("basis");
    let scf = rhf::run(&ctx, mol, &basis, &engine, ScfSettings::default()).expect("rhf");
    octupole(&ctx, &engine, mol, &basis, &scf.density).expect("octupole")
}

/// The largest component of a tensor, for a scale or a vanishing check.
fn largest(t: &[[[f64; 3]; 3]; 3]) -> f64 {
    t.iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
}

/// **A centrosymmetric molecule has no octupole.**
///
/// H₂ and N₂ are inversion symmetric about their midpoints, every odd moment of
/// such a distribution vanishes by parity, and the centre of nuclear charge is
/// that midpoint. An integral wrong at any order, a shift term with a wrong
/// sign, or a permutation written into the wrong slot all break this — and it
/// needs no reference value at all.
#[test]
fn a_centrosymmetric_molecule_has_no_octupole() {
    for (name, xyz) in [("H2", H2), ("N2", N2)] {
        let o = run(&molecule(xyz, 0), "cc-pVDZ");
        assert_traceless_and_symmetric(&o, name);
        let worst = largest(&o.traceless_au);
        assert!(
            worst < 1e-9,
            "{name} is centrosymmetric and must have no octupole; largest {worst:.2e}"
        );
    }
}

/// **Methane's octupole is its whole electrostatics.**
///
/// This is the case the moment exists for: `T_d` kills the charge, the dipole
/// *and* the quadrupole, so nothing below the octupole survives to describe the
/// field. Only the six permutations of `xyz` may be nonzero, and they must be
/// equal to one another.
#[test]
#[expect(
    clippy::needless_range_loop,
    reason = "the loop variables are the tensor's indices and the assertion is \
              about which of them coincide; `enumerate` would name one and hide it"
)]
fn methanes_octupole_is_its_whole_electrostatics() {
    let methane = run(&molecule(METHANE, 0), "cc-pVDZ");
    assert_traceless_and_symmetric(&methane, "methane");
    let t = methane.traceless_au;
    let xyz = t[0][1][2];
    assert!(
        xyz.abs() > 0.1,
        "methane's whole electrostatics is Ω_xyz and it came out {xyz:.2e}"
    );
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                let mixed = k != l && l != m && k != m;
                let expected = if mixed { xyz } else { 0.0 };
                assert!(
                    (t[k][l][m] - expected).abs() < 1e-3 * xyz.abs(),
                    "methane {k}{l}{m}: {} against {expected}",
                    t[k][l][m]
                );
            }
        }
    }
    eprintln!(
        "methane HF/cc-pVDZ Ω_xyz {:.4} D·Å²",
        methane.debye_angstrom_squared()[0][1][2]
    );
}

/// **Water's octupole obeys its mirror plane**, and the unit conversion is
/// applied to every component rather than to the one anybody prints.
///
/// The fixture puts the molecule in the plane `x = 0`, so `C₂ᵥ` forces every
/// component carrying an odd number of `x` indices to vanish — and the rest not
/// to, which is checked too: a tensor of zeros would satisfy the first half.
#[test]
#[expect(
    clippy::needless_range_loop,
    reason = "the loop variables are the tensor's indices and the assertion \
              counts how many of them are the out-of-plane one"
)]
fn waters_octupole_obeys_its_mirror_plane() {
    let water = run(&molecule(WATER, 0), "cc-pVDZ");
    assert_traceless_and_symmetric(&water, "water");
    let t = water.traceless_au;
    let scale = largest(&t);
    assert!(scale > 0.1, "water's octupole came out trivially small");
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                let out_of_plane = [k, l, m].iter().filter(|&&i| i == 0).count();
                if out_of_plane % 2 == 1 {
                    assert!(
                        t[k][l][m].abs() < 1e-8 * scale,
                        "water {k}{l}{m} is odd in the out-of-plane axis and must vanish: {}",
                        t[k][l][m]
                    );
                }
            }
        }
    }
    let da = water.debye_angstrom_squared();
    for k in 0..3 {
        for l in 0..3 {
            for m in 0..3 {
                assert!(
                    (da[k][l][m] - t[k][l][m] * DEBYE_ANGSTROM2_PER_AU_OCTUPOLE).abs() < 1e-12,
                    "the unit conversion is not applied at {k}{l}{m}"
                );
            }
        }
    }
    eprintln!(
        "water HF/cc-pVDZ Ω (D·Å²): zzz {:.4} yyz {:.4} xxz {:.4}",
        da[2][2][2], da[1][1][2], da[0][0][2]
    );
}

/// **An ion's octupole does not move with the molecule.**
///
/// The hardest test of the shift arithmetic: HeH⁺ has a charge, a dipole *and*
/// a quadrupole, so its octupole depends on the origin through every one of
/// them and all eight terms of the closed-form shift are live. Translating the
/// molecule moves the centre of nuclear charge with it, so the reported tensor
/// must not change.
#[test]
fn an_ions_octupole_does_not_move_with_the_molecule() {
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
    assert!(
        largest(&ion.traceless_au) > 0.1,
        "HeH+ has an octupole, so this test is not vacuous"
    );
    for (k, plane) in ion.traceless_au.iter().enumerate() {
        for (l, row) in plane.iter().enumerate() {
            for (m, &value) in row.iter().enumerate() {
                assert!(
                    (value - moved.traceless_au[k][l][m]).abs() < 1e-7,
                    "HeH+ octupole moved with the origin at {k}{l}{m}: {value} vs {}",
                    moved.traceless_au[k][l][m]
                );
            }
        }
    }
}
