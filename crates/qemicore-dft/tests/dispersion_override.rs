//! The explicit damping override and the extended damping rows.
//!
//! - An override carrying a row's own values reproduces the row's energy,
//!   gradient and Hessian bit for bit, for D3(BJ) and D4.
//! - An override that changes the parameters changes the energy and the
//!   gradient consistently: the analytic gradient is still the derivative
//!   of the energy (central differences on water, three atoms), and the
//!   Hessian is still the derivative of that gradient.
//! - Every extended row resolves by name, carries the upstream decimals and
//!   gives a finite energy and gradient.
//!
//! Water only: the whole file costs milliseconds.

// Exact equalities are contracts here: an override with a row's values is
// the row, and vendored decimals are the upstream literals.
#![allow(clippy::float_cmp)]

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_dft::dispersion::d3::{
    self, Cutoffs, DampingOverride, Derivatives, Dispersion, Parameters,
};
use qemicore_dft::dispersion::hessian::STEP;
use qemicore_dft::dispersion::{d4, data};
use qemicore_mol::{Atom, Point};

/// Water, Bohr.
fn water() -> Vec<Atom> {
    [
        (8, [0.0, 0.0, 0.221_103_6]),
        (1, [0.0, 1.430_522_5, -0.882_525_7]),
        (1, [0.0, -1.430_522_5, -0.882_525_7]),
    ]
    .iter()
    .map(|&(z, r): &(u32, [f64; 3])| Atom {
        z,
        position: Point::bohr(r[0], r[1], r[2]),
    })
    .collect()
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Model {
    D3,
    D4,
}

fn run(model: Model, atoms: &[Atom], p: &Parameters, d: Derivatives) -> Dispersion {
    let ctx = Ctx::new();
    match model {
        Model::D3 => d3::run(&ctx, atoms, p, Cutoffs::default(), d).unwrap(),
        Model::D4 => d4::run(&ctx, atoms, 0, p, d4::default_cutoffs(), d).unwrap(),
    }
}

fn hessian(model: Model, atoms: &[Atom], p: &Parameters) -> Vec<f64> {
    let ctx = Ctx::new();
    let h = match model {
        Model::D3 => d3::hessian(&ctx, atoms, p, Cutoffs::default(), STEP).unwrap(),
        Model::D4 => d4::hessian(&ctx, atoms, 0, p, d4::default_cutoffs(), STEP).unwrap(),
    };
    let n = 3 * atoms.len();
    (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| h.matrix.get(i, j))
        .collect()
}

fn lookup(model: Model, name: &str) -> Result<Parameters, QError> {
    match model {
        Model::D3 => Parameters::for_functional(name),
        Model::D4 => d4::parameters_for_functional(name),
    }
}

fn resolve(
    model: Model,
    name: Option<&str>,
    damping: &DampingOverride,
) -> Result<Parameters, QError> {
    match model {
        Model::D3 => Parameters::resolve(name, damping),
        Model::D4 => d4::resolve_parameters(name, damping),
    }
}

fn bits(g: &[[f64; 3]]) -> Vec<u64> {
    g.iter().flatten().map(|x| x.to_bits()).collect()
}

/// The numbers of two parameter sets, without their labels.
fn numbers(p: &Parameters) -> [f64; 6] {
    [p.s6, p.s8, p.a1, p.a2, p.s9, p.alp]
}

#[test]
fn an_empty_override_is_the_lookup() {
    for model in [Model::D3, Model::D4] {
        for name in ["PBE0", "b3lyp", "HF", "r2SCAN", "B2PLYP"] {
            assert_eq!(
                resolve(model, Some(name), &DampingOverride::default()).unwrap(),
                lookup(model, name).unwrap(),
                "{model:?} {name}"
            );
        }
        assert!(DampingOverride::default().is_empty());
        assert!(!DampingOverride::default().is_complete());
    }
}

#[test]
fn an_override_with_the_looked_up_values_reproduces_the_lookup_bitwise() {
    let mol = water();
    for model in [Model::D3, Model::D4] {
        for name in ["PBE0", "B3LYP", "revDSD-PBEP86"] {
            let row = lookup(model, name).unwrap();
            // Complete, with and without s9 spelled out, and with no
            // functional named at all.
            let with_s9 = DampingOverride::complete(row.s6, row.s8, row.a1, row.a2, row.s9);
            let without_s9 = DampingOverride {
                s9: None,
                ..with_s9
            };
            // Partial, laid over the row it was read from.
            let partial = DampingOverride {
                s8: Some(row.s8),
                a2: Some(row.a2),
                ..DampingOverride::default()
            };
            let cases = [
                resolve(model, None, &with_s9).unwrap(),
                resolve(model, Some("no such functional"), &without_s9).unwrap(),
                resolve(model, Some(name), &partial).unwrap(),
                partial.apply(row.clone()).unwrap(),
            ];
            let reference = run(model, &mol, &row, Derivatives::Gradient);
            let reference_hessian = hessian(model, &mol, &row);
            for (index, p) in cases.iter().enumerate() {
                assert_eq!(numbers(p), numbers(&row), "{model:?} {name} case {index}");
                assert_ne!(p.label, row.label);
                let got = run(model, &mol, p, Derivatives::Gradient);
                assert_eq!(got.energy.to_bits(), reference.energy.to_bits());
                assert_eq!(got.two_body.to_bits(), reference.two_body.to_bits());
                assert_eq!(got.three_body.to_bits(), reference.three_body.to_bits());
                assert_eq!(
                    bits(got.gradient.as_ref().unwrap()),
                    bits(reference.gradient.as_ref().unwrap())
                );
                let h = hessian(model, &mol, p);
                assert!(
                    h.iter()
                        .zip(&reference_hessian)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{model:?} {name} case {index}: Hessian"
                );
            }
            assert_eq!(cases[0].label, "custom");
            assert!(cases[2].label.ends_with("+override"));
        }
    }
}

/// Central difference of the energy along one Cartesian coordinate.
fn numerical_gradient(model: Model, mol: &[Atom], p: &Parameters) -> Vec<[f64; 3]> {
    let h = 1e-4;
    let mut out = vec![[0.0; 3]; mol.len()];
    for (atom, row) in out.iter_mut().enumerate() {
        for (axis, slot) in row.iter_mut().enumerate() {
            let energy = |sign: f64| {
                let mut moved = mol.to_vec();
                let r = &mut moved[atom].position;
                match axis {
                    0 => r.x += sign * h,
                    1 => r.y += sign * h,
                    _ => r.z += sign * h,
                }
                run(model, &moved, p, Derivatives::Energy).energy
            };
            *slot = (energy(1.0) - energy(-1.0)) / (2.0 * h);
        }
    }
    out
}

#[test]
fn an_override_changes_the_energy_and_the_gradient_consistently() {
    let mol = water();
    for model in [Model::D3, Model::D4] {
        let row = lookup(model, "PBE0").unwrap();
        let reference = run(model, &mol, &row, Derivatives::Gradient);
        let overrides = [
            // One value replaced on the row.
            (
                Some("PBE0"),
                DampingOverride {
                    s8: Some(2.5),
                    ..DampingOverride::default()
                },
            ),
            // A double-hybrid-like set with its own s6 and the three-body term.
            (
                None,
                DampingOverride::complete(0.5132, 0.0, 0.44, 3.60, 1.0),
            ),
            // Everything different, s9 negative: nothing is clamped.
            (
                Some("PBE0"),
                DampingOverride {
                    s6: Some(0.64),
                    a1: Some(0.3065),
                    a2: Some(5.0570),
                    s9: Some(-0.5),
                    ..DampingOverride::default()
                },
            ),
        ];
        for (index, (name, damping)) in overrides.iter().enumerate() {
            let p = resolve(model, *name, damping).unwrap();
            assert_ne!(numbers(&p), numbers(&row));
            let got = run(model, &mol, &p, Derivatives::Gradient);
            assert_ne!(got.energy.to_bits(), reference.energy.to_bits());
            assert!(got.energy.is_finite());
            // The override reaches the three-body term.
            assert_eq!(got.three_body == 0.0, p.s9 == 0.0);

            // Gradient: the analytic one is the derivative of the overridden
            // energy, and differs from the row's.
            let analytic = got.gradient.as_ref().unwrap();
            let numeric = numerical_gradient(model, &mol, &p);
            let mut worst = 0.0_f64;
            let mut moved = 0.0_f64;
            for ((a, n), r) in analytic
                .iter()
                .zip(&numeric)
                .zip(reference.gradient.as_ref().unwrap())
            {
                for k in 0..3 {
                    worst = worst.max((a[k] - n[k]).abs());
                    moved = moved.max((a[k] - r[k]).abs());
                }
            }
            println!(
                "{model:?} override {index}: gradient vs differences {worst:.2e}, moved {moved:.2e}"
            );
            // The differences reproduce the analytic gradient four orders
            // below the change the override made to it.
            assert!(worst < 1e-11, "{model:?} override {index}: {worst:e}");
            assert!(moved > 1e-8, "{model:?} override {index}: {moved:e}");

            // Hessian: column 0 is the central difference of the overridden
            // gradient along the first coordinate.
            let h = hessian(model, &mol, &p);
            let n = 3 * mol.len();
            let gradient_at = |sign: f64| {
                let mut shifted = mol.clone();
                shifted[0].position.x += sign * STEP;
                run(model, &shifted, &p, Derivatives::Gradient)
                    .gradient
                    .unwrap()
            };
            let (plus, minus) = (gradient_at(1.0), gradient_at(-1.0));
            for row_index in 0..n {
                let (atom, axis) = (row_index / 3, row_index % 3);
                let column = (plus[atom][axis] - minus[atom][axis]) / (2.0 * STEP);
                // The Hessian is symmetrised, so compare to its tolerance.
                assert!(
                    (h[row_index * n] - column).abs() < 1e-9,
                    "{model:?} override {index} row {row_index}"
                );
            }
        }
    }
}

#[test]
fn incomplete_and_invalid_overrides_are_refused() {
    let partial = DampingOverride {
        s8: Some(1.0),
        ..DampingOverride::default()
    };
    for model in [Model::D3, Model::D4] {
        // No functional and not all four two-body parameters.
        let error = resolve(model, None, &partial).unwrap_err();
        assert!(matches!(error, QError::InvalidInput { .. }));
        let text = error.to_string();
        assert!(text.contains("s6, a1, a2"), "{text}");
        assert!(matches!(
            resolve(model, None, &DampingOverride::default()),
            Err(QError::InvalidInput { .. })
        ));
        // A functional without a row cannot fill the gaps, and the refusal
        // says which values the override left out.
        let error = resolve(model, Some("SVWN"), &partial).unwrap_err();
        assert!(matches!(error, QError::Unsupported { .. }));
        let text = error.to_string();
        assert!(
            text.contains("s6, a1, a2") && text.contains("SVWN"),
            "{text}"
        );
        // A complete override serves it.
        let p = resolve(
            model,
            Some("SVWN"),
            &DampingOverride::complete(1.0, 1.0, 0.4, 4.5, 0.0),
        )
        .unwrap();
        assert_eq!(p.label, "custom");
        assert_eq!(p.alp, if model == Model::D3 { 14.0 } else { 16.0 });
        // A complete override without s9 takes the model's default.
        let p = resolve(
            model,
            None,
            &DampingOverride {
                s9: None,
                ..DampingOverride::complete(1.0, 1.0, 0.4, 4.5, 0.0)
            },
        )
        .unwrap();
        assert_eq!(p.s9, if model == Model::D3 { 0.0 } else { 1.0 });
        // Non-finite values are refused by name, complete or not.
        for bad in [f64::NAN, f64::INFINITY] {
            let error = resolve(
                model,
                Some("PBE"),
                &DampingOverride {
                    a2: Some(bad),
                    ..DampingOverride::default()
                },
            )
            .unwrap_err();
            assert!(matches!(error, QError::InvalidInput { .. }));
            assert!(error.to_string().contains("damping.a2"), "{error}");
            assert!(matches!(
                resolve(
                    model,
                    None,
                    &DampingOverride::complete(1.0, 1.0, 0.4, 4.5, bad)
                ),
                Err(QError::InvalidInput { .. })
            ));
        }
        // wB97M-V stays refused with a partial override: its row does not exist.
        assert!(matches!(
            resolve(model, Some("wB97M-V"), &partial),
            Err(QError::Unsupported { .. })
        ));
    }
}

#[test]
fn every_extended_row_resolves_and_gives_a_finite_energy_and_gradient() {
    let mol = water();
    for (model, names, table, curated_s9) in [
        (
            Model::D3,
            &d3::EXTENDED[..],
            data::bj_extended_table().unwrap(),
            0.0,
        ),
        (
            Model::D4,
            &d4::EXTENDED[..],
            data::d4_bj_extended_table().unwrap(),
            1.0,
        ),
    ] {
        // Every row of the file is reachable by exactly one name.
        assert_eq!(names.len(), table.rows.len());
        for row in &table.rows {
            assert_eq!(
                names.iter().filter(|(_, k)| *k == row.key).count(),
                1,
                "{}",
                row.key
            );
        }
        for &(name, key) in names {
            let row = table.row(key).unwrap();
            let p = lookup(model, name).unwrap();
            assert_eq!(
                numbers(&p),
                [
                    row.s6.unwrap_or(table.s6),
                    row.s8,
                    row.a1,
                    row.a2,
                    curated_s9,
                    table.alp
                ],
                "{model:?} {name}"
            );
            // Case and the model's own suffix do not matter.
            assert_eq!(lookup(model, &name.to_lowercase()).unwrap(), p);
            let got = run(model, &mol, &p, Derivatives::Gradient);
            assert!(
                got.energy.is_finite() && got.energy < 0.0,
                "{model:?} {name}"
            );
            assert!(
                got.gradient
                    .as_ref()
                    .unwrap()
                    .iter()
                    .flatten()
                    .all(|g| g.is_finite()),
                "{model:?} {name}"
            );
        }
    }
}

#[test]
fn names_carry_their_model_and_the_vv10_functionals_stay_refused() {
    // The suffix of the model itself is accepted, in either spelling.
    let d3_row = Parameters::for_functional("revDSD-PBEP86").unwrap();
    assert_eq!(
        Parameters::for_functional("revDSD-PBEP86-D3BJ").unwrap(),
        d3_row
    );
    assert_eq!(
        Parameters::for_functional("revdsd-pbep86-d3(bj)").unwrap(),
        d3_row
    );
    assert_eq!(Parameters::for_functional("PBE0-D3BJ").unwrap().a1, 0.4145);
    let d4_row = d4::parameters_for_functional("revDSD-PBEP86").unwrap();
    assert_eq!(
        d4::parameters_for_functional("revDSD-PBEP86-D4").unwrap(),
        d4_row
    );
    // Santra, Sylvetsky and Martin (2019): Table 3 (D3(BJ)) and Table 4 (D4).
    assert_eq!(numbers(&d3_row), [0.4377, 0.0, 0.0, 5.5, 0.0, 14.0]);
    assert_eq!(numbers(&d4_row), [0.5132, 0.0, 0.44, 3.60, 1.0, 16.0]);
    // The other model's suffix names a different functional and is refused.
    assert!(Parameters::for_functional("revDSD-PBEP86-D4").is_err());
    assert!(d4::parameters_for_functional("revDSD-PBEP86-D3BJ").is_err());
    // The D3(BJ)/D4 refits of the VV10 functionals need their full names.
    assert_eq!(Parameters::for_functional("wB97X-D3BJ").unwrap().a2, 5.4959);
    assert_eq!(
        Parameters::for_functional("ωB97X-D3(BJ)").unwrap().a2,
        5.4959
    );
    assert_eq!(
        d4::parameters_for_functional("ωB97X-D4").unwrap().a2,
        5.4487
    );
    assert_eq!(d4::parameters_for_functional("B97M-D4").unwrap().a1, 0.4288);
    for name in ["wB97X", "wB97M", "B97M", "wB97X-V", "B97M-V", "ωB97M-V"] {
        for result in [
            Parameters::for_functional(name),
            d4::parameters_for_functional(name),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, QError::Unsupported { .. }), "{name}");
            if name.ends_with("-V") {
                assert!(error.to_string().contains("VV10"), "{name}: {error}");
            }
        }
    }
    // No revDOD-BLYP row exists in dftd4 v4.3.0; the D3(BJ) one does.
    assert!(Parameters::for_functional("revDOD-BLYP").is_ok());
    assert!(d4::parameters_for_functional("revDOD-BLYP").is_err());
    // The refusal of an unknown name lists the curated and the extended rows.
    let text = Parameters::for_functional("OLYP").unwrap_err().to_string();
    assert!(text.contains("PBE, PBE0, B3LYP, BLYP, SCAN and Hartree-Fock (HF)"));
    assert!(
        text.contains("R2SCAN") && text.contains("DampingOverride"),
        "{text}"
    );
}

/// The r²SCAN family resolves by the names its functionals report
/// (`Functional::name`), for both models, to the rows of the upstream
/// parameter files: r²SCAN from Ehlert, Huniar, Ning, Furness, Sun, Kaplan,
/// Perdew and Brandenburg (doi 10.1063/5.0041008) and the three hybrids from
/// Bursch, Neugebauer, Ehlert and Grimme (doi 10.1063/5.0086040), as
/// simple-dftd3 v1.6.0 and dftd4 v4.3.0 print them
/// (`data/dispersion/d3bj-parameters-extended.txt`,
/// `d4bj-parameters-extended.txt`).
// r²SCAN50's published D4 `s8` is 1.0471, which is not π/3.
#[allow(clippy::approx_constant)]
#[test]
fn the_r2scan_family_resolves_by_its_own_names() {
    use qemicore_dft::functional::Functional;
    use qemicore_dft::functional::r2scan::{R2scan, R2scan0, R2scan50, R2scanh};

    // (functional, D3(BJ) [s8, a1, a2], D4 [s8, a1, a2]); s6 = 1 in all.
    let family: [(&dyn Functional, [f64; 3], [f64; 3]); 4] = [
        (
            &R2scan,
            [0.789_813_45, 0.494_840_01, 5.730_836_94],
            [0.601_874_90, 0.515_592_35, 5.773_429_11],
        ),
        (&R2scanh, [1.1236, 0.4709, 5.9157], [0.8324, 0.4944, 5.9019]),
        (&R2scan0, [1.1846, 0.4534, 5.8972], [0.8992, 0.4778, 5.8779]),
        (
            &R2scan50,
            [1.3294, 0.4311, 5.9240],
            [1.0471, 0.4574, 5.8969],
        ),
    ];
    for (functional, d3_row, d4_row) in family {
        let name = functional.name();
        let d3_parameters = Parameters::for_functional(name).unwrap();
        assert_eq!(
            numbers(&d3_parameters),
            [1.0, d3_row[0], d3_row[1], d3_row[2], 0.0, 14.0],
            "{name}"
        );
        let d4_parameters = d4::parameters_for_functional(name).unwrap();
        assert_eq!(
            numbers(&d4_parameters),
            [1.0, d4_row[0], d4_row[1], d4_row[2], 1.0, 16.0],
            "{name}"
        );
        // With the model's own suffix as well, and through the override
        // entry point a driver calls.
        assert_eq!(
            Parameters::for_functional(&format!("{name}-D3(BJ)")).unwrap(),
            d3_parameters
        );
        assert_eq!(
            d4::parameters_for_functional(&format!("{name}-D4")).unwrap(),
            d4_parameters
        );
        assert_eq!(
            resolve(Model::D4, Some(name), &DampingOverride::default()).unwrap(),
            d4_parameters
        );
        assert_eq!(
            resolve(Model::D3, Some(name), &DampingOverride::default()).unwrap(),
            d3_parameters
        );
    }
}
