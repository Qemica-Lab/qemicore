//! Actual native KS state, ordered XC curvature and physical-mass public modes.
use super::*;
use qemicore_dft::{
    ecp::{self, Spin, response},
    functional::{Functional, pbe::Pbe0},
    grid::GridSettings,
};

pub(super) fn job(geometry: &str, charge: i32, mult: u32, restricted: bool) -> JobSpec {
    serde_json::from_value(json!({
        "mol":{"geom":geometry,"charge":charge,"mult":mult},
        "method":{"method":if restricted {"ECP-RKS"} else {"ECP-UKS"},"basis":"LANL2DZ+6-31G","functional":"PBE0"},
        "engine":{"grid":{"radial":12,"angular_degree":9,"prune":false}},
        "task":{"prop":"frequencies"}
    })).unwrap()
}
pub(super) fn atom(restricted: bool) -> JobSpec {
    job(
        "Na 0 0 0",
        if restricted { -1 } else { 0 },
        if restricted { 1 } else { 2 },
        restricted,
    )
}
pub(super) fn passed(r: &CalcResult) {
    assert_eq!(r.status, Status::Warn, "{:?}", r.error);
    assert!(r.error.is_none() && r.diag.converged);
    assert_eq!(r.run.engine, "native-md/paired-ecp-ks");
    assert!(r.freq.is_none() && r.freq_analytic.is_none() && r.thermo.is_none());
    let e = r.ecp.as_ref().unwrap();
    assert!(!e.physical_accuracy_certified && !e.stability_analyzed);
    let f = &e.frequencies.as_ref().unwrap().harmonic;
    let p = e.plan.ks.as_ref().unwrap();
    let k = f.kohn_sham.as_ref().unwrap();
    assert_eq!(
        f.reference,
        if p.restricted { "ECP-RKS" } else { "ECP-UKS" }
    );
    assert_eq!(
        f.algorithm,
        if p.restricted {
            "native-paired-rks-frequencies/1"
        } else {
            "native-paired-uks-frequencies/1"
        }
    );
    assert_eq!(f.reference_convergence.to_bits(), 1e-11_f64.to_bits());
    assert_eq!(f.reference_max_iterations, 256);
    assert_eq!(
        f.reference_linear_dependency_threshold.to_bits(),
        1e-10_f64.to_bits()
    );
    assert_eq!(f.scf_evaluations, 1);
    assert_eq!(f.mixed_xc_evaluations, Some(f.response_evaluations.pow(2)));
    assert_eq!(
        f.reference_energy_hartree.to_bits(),
        r.energy.total.to_bits()
    );
    assert_eq!(k.functional, p.functional);
    assert_eq!(k.exact_exchange.to_bits(), p.exact_exchange.to_bits());
    assert_eq!(k.grid, p.grid);
    assert_eq!(k.grid_points, Some(e.ks.as_ref().unwrap().grid_points));
    assert_eq!(
        k.residual_convention,
        "true-relative-gmres-orbital-equation"
    );
    assert!(f.reference_convention.is_none() && f.infrared.is_none() && f.raman.is_none());
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("core-density corrections"))
    );
    assert!(
        r.unc
            .omitted
            .iter()
            .any(|s| s.contains("ECP harmonic modes"))
    );
}

#[test]
fn paired_rks_and_empty_beta_uks_match_actual_native_hessian_and_every_radial_channel() {
    for restricted in [true, false] {
        let spec = job(
            "Na 0 0 0\nH 1.85 0.1 -0.05",
            i32::from(!restricted),
            if restricted { 1 } else { 2 },
            restricted,
        );
        compare_native(&spec, Box::new(Pbe0));
    }
}

#[allow(clippy::too_many_lines)]
fn compare_native(spec: &JobSpec, functional: Box<dyn Functional>) {
    let ctx = Ctx::new();
    let planned = plan_with_ctx(&ctx, spec).unwrap();
    let got = execute(&ctx, spec).unwrap();
    passed(&got);
    assert_eq!(Some(&got.ecp.as_ref().unwrap().plan), planned.ecp.as_ref());
    assert_eq!(ctx.memory().used(), 0);
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::Xyz,
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let pair = qemicore_basis::ecp_library::build(&ctx, &spec.method.basis, &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| qemicore_ints::relativistic::semilocal::Site { atom, potential })
        .collect();
    let canonical = canonical_spec(spec).unwrap();
    let controls = ecp::gradient::Settings {
        energy: ecp::Settings {
            model: qemicore_scf::model::extended::Settings {
                envelope: qemicore_ints::relativistic::semilocal::analytic::extended::Envelope {
                    exponent_ratio: 65536,
                    scaled_displacement: 256,
                },
                scf: qemicore_scf::model::Settings {
                    convergence: 1e-11,
                    max_iterations: 256,
                    linear_dependency_threshold: 1e-10,
                    ..Default::default()
                },
            },
            level_shift: canonical.engine.level_shift.unwrap(),
            stability: None,
        },
        ..Default::default()
    };
    let reference = response::Reference::new_second_order(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        controls,
        if canonical.method.method == "ECP-RKS" {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        },
        functional,
        GridSettings {
            radial: 12,
            angular_degree: 9,
            prune: false,
        },
    )
    .unwrap();
    let h = reference
        .hessian(response::hessian::HessianSettings::default())
        .unwrap();
    let modes = qemicore_opt::vibrations::run(&ctx, &mol, &h.matrix).unwrap();
    let e = got.ecp.as_ref().unwrap();
    let f = e.frequencies.as_ref().unwrap();
    assert_eq!(
        got.energy.total.to_bits(),
        reference.state().energy_total().to_bits()
    );
    assert_eq!(f.harmonic.gradient_hartree_per_bohr, h.gradient);
    for (i, row) in f.harmonic.hessian_hartree_per_bohr2.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            assert_eq!(value.to_bits(), h.matrix.get(i, j).to_bits());
        }
    }
    assert_eq!(f.harmonic.response_iterations, h.iterations);
    assert_eq!(f.harmonic.response_residuals, h.residuals);
    assert_eq!(f.harmonic.wavenumbers, modes.wavenumbers);
    assert_eq!(
        f.harmonic.zero_point_energy.to_bits(),
        modes.zero_point_energy.to_bits()
    );
    assert_eq!(
        f.energy_consistency_change.to_bits(),
        h.energy_consistency_change.to_bits()
    );
    assert_eq!(
        f.gradient_consistency_change.to_bits(),
        h.gradient_consistency_change.to_bits()
    );
    super::same_radial_parts(f, &h.directional_refinement, &h.refinement);
    let xc = reference
        .integrator()
        .integrator()
        .evaluate(
            &ctx,
            &reference.state().alpha().density,
            &reference.state().beta().density,
        )
        .unwrap();
    assert_eq!(
        e.ks.as_ref().unwrap().xc_energy.to_bits(),
        xc.energy.to_bits()
    );
    assert_eq!(
        e.ks.as_ref().unwrap().integrated_electrons.to_bits(),
        xc.electrons.to_bits()
    );
    let markdown = qemicore_common::report::markdown::render(&got).unwrap();
    assert!(markdown.contains("KS functional") && markdown.contains("ordered mixed XC traversals"));
    assert!(
        markdown.contains("ecp.frequencies.harmonic") && markdown.contains("raw radial evidence")
    );
    assert!(serde_json::to_vec(&got).unwrap().len() < 4 << 20);
    drop(h);
    drop(reference);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn custom_same_label_functionals_remain_distinct_in_curvature_and_identity() {
    let mut spec = job("He 0 0 0\nH 0.8 0.1 -0.05", 1, 1, true);
    spec.method.functional.clear();
    let mut results = Vec::new();
    for coefficient in [0.7, 0.8] {
        spec.method.xc = Some(
            serde_json::from_value(
                json!({"label":"same","exact":0.25,"terms":[[coefficient,"PBE-X"],[1.0,"PBE-C"]]}),
            )
            .unwrap(),
        );
        compare_native(
            &spec,
            Box::new(
                qemicore_dft::functional::mixture::Mixture::new(
                    "same",
                    0.25,
                    &[(coefficient, "pbe-x"), (1.0, "pbe-c")],
                )
                .unwrap(),
            ),
        );
        let r = execute(&Ctx::new(), &spec).unwrap();
        passed(&r);
        results.push(r);
    }
    let [a, b] = results.as_slice() else {
        unreachable!()
    };
    assert_ne!(a.run.id, b.run.id);
    let fa = &a
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let fb = &b
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_eq!(
        fa.kohn_sham.as_ref().unwrap().functional,
        fb.kohn_sham.as_ref().unwrap().functional
    );
    assert!(
        fa.hessian_hartree_per_bohr2
            .iter()
            .flatten()
            .zip(fb.hessian_hartree_per_bohr2.iter().flatten())
            .any(|(a, b)| (a - b).abs() > 1e-6)
    );
}

#[test]
fn physical_mass_changes_only_modes_and_worker_counts_preserve_electronic_bits() {
    let spec = job("He 0 0 0\nH 0.8 0.1 -0.05", 1, 1, true);
    let ctx = Ctx::new();
    let a = execute(&ctx, &spec).unwrap();
    passed(&a);
    let f = &a
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    let mut heavy = spec.clone();
    heavy.engine.thermo = Some(qemicore_common::schema::job::ThermoSpec {
        masses_u: Some(f.normal_modes.masses_u.iter().map(|m| 2. * m).collect()),
        ..Default::default()
    });
    let b = execute(&ctx, &heavy).unwrap();
    passed(&b);
    let g = &b
        .ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic;
    assert_eq!(f.hessian_hartree_per_bohr2, g.hessian_hartree_per_bohr2);
    assert_eq!(f.gradient_hartree_per_bohr, g.gradient_hartree_per_bohr);
    assert_eq!(f.kohn_sham, g.kohn_sham);
    for (a, b) in f.wavenumbers.iter().zip(&g.wavenumbers) {
        assert!((a / 2_f64.sqrt() - b).abs() < 1e-8);
    }
    let expected = serde_json::to_vec(&a.ecp).unwrap();
    for workers in [1, 2, 8] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let r = execute(&Ctx::new(), &spec).unwrap();
                passed(&r);
                assert_eq!(serde_json::to_vec(&r.ecp).unwrap(), expected);
            });
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn explicit_level_shift_retains_physical_hessian_and_is_reported_in_the_plan() {
    let ctx = Ctx::new();
    for restricted in [true, false] {
        let mut spec = job("He 0 0 0\nH 0.8 0.1 -0.05", 1, 1, restricted);
        let a = execute(&ctx, &spec).unwrap();
        passed(&a);
        spec.engine.level_shift = Some(0.2);
        let b = execute(&ctx, &spec).unwrap();
        passed(&b);
        assert_ne!(a.run.id, b.run.id);
        assert_eq!(
            b.ecp
                .as_ref()
                .unwrap()
                .plan
                .ks
                .as_ref()
                .unwrap()
                .level_shift
                .to_bits(),
            0.2_f64.to_bits()
        );
        assert!((a.energy.total - b.energy.total).abs() < 1e-9);
        let h = |r: &CalcResult| {
            r.ecp
                .as_ref()
                .unwrap()
                .frequencies
                .as_ref()
                .unwrap()
                .harmonic
                .hessian_hartree_per_bohr2
                .clone()
        };
        for (a, b) in h(&a).iter().flatten().zip(h(&b).iter().flatten()) {
            assert!((a - b).abs() < 2e-8);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn curated_functionals_keep_ks_metadata_and_closed_spin_hessian_limits() {
    let ctx = Ctx::new();
    for name in ["SVWN", "PW92", "PBE", "PBE0", "B3LYP", "BLYP"] {
        let mut spec = job("He 0 0 0\nH 0.8 0.1 -0.05", 1, 1, true);
        spec.method.functional = name.into();
        let a = execute(&ctx, &spec).unwrap();
        passed(&a);
        spec.method.method = "ECP-UKS".into();
        let b = execute(&ctx, &spec).unwrap();
        passed(&b);
        let a = &a
            .ecp
            .as_ref()
            .unwrap()
            .frequencies
            .as_ref()
            .unwrap()
            .harmonic;
        let b = &b
            .ecp
            .as_ref()
            .unwrap()
            .frequencies
            .as_ref()
            .unwrap()
            .harmonic;
        assert_eq!(a.kohn_sham.as_ref().unwrap().functional, name);
        assert_eq!(a.kohn_sham, b.kohn_sham);
        assert!(
            (a.reference_energy_hartree - b.reference_energy_hartree).abs() < 2e-9,
            "{name}"
        );
        for (a, b) in a
            .hessian_hartree_per_bohr2
            .iter()
            .flatten()
            .zip(b.hessian_hartree_per_bohr2.iter().flatten())
        {
            assert!((a - b).abs() < 2e-8, "{name}");
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// A diatomic with its first atom at the origin and its second at `bond`
/// times `direction`, in Angstrom, under a curated functional.
fn diatomic(
    symbols: [&str; 2],
    bond: f64,
    direction: [f64; 3],
    charge: i32,
    mult: u32,
    restricted: bool,
    functional: &str,
) -> JobSpec {
    let [x, y, z] = direction.map(|d| bond * d);
    let mut spec = job(
        &format!("{} 0 0 0\n{} {x:?} {y:?} {z:?}", symbols[0], symbols[1]),
        charge,
        mult,
        restricted,
    );
    spec.method.functional = functional.into();
    spec
}

fn harmonic(r: &CalcResult) -> &qemicore_common::schema::frequency::AnalyticFrequencyBlock {
    &r.ecp
        .as_ref()
        .unwrap()
        .frequencies
        .as_ref()
        .unwrap()
        .harmonic
}

/// The analytic gradient of an independent job of the same model with one
/// Cartesian coordinate moved by `shift` Bohr, Ha/Bohr. The positions are
/// restated in the request's own unit to every digit.
fn displaced_gradient(spec: &JobSpec, coordinate: usize, shift: f64) -> Vec<[f64; 3]> {
    let mol = qemicore_mol::io::parse(
        &spec.mol.geom,
        qemicore_mol::io::Format::Xyz,
        spec.mol.charge,
        spec.mol.mult,
    )
    .unwrap();
    let mut lines = Vec::new();
    for (atom, line) in mol.atoms.iter().zip(spec.mol.geom.lines()) {
        let mut p = [atom.position.x, atom.position.y, atom.position.z];
        if lines.len() == coordinate / 3 {
            p[coordinate % 3] += shift;
        }
        let [x, y, z] = p.map(|v| qemicore_common::units::Length::bohr(v).as_angstrom());
        let symbol = line.split_whitespace().next().unwrap();
        lines.push(format!("{symbol} {x:.17} {y:.17} {z:.17}"));
    }
    let mut moved = spec.clone();
    moved.task.prop = "gradient".into();
    moved.mol.geom = lines.join("\n");
    let r = execute(&Ctx::new(), &moved).unwrap();
    assert!(r.error.is_none(), "{:?}", r.error);
    let g = r.gradient.as_ref().unwrap();
    assert_eq!(g.method, "analytic");
    g.components.clone()
}

/// Hold the named Cartesian columns of a diatomic frequency job's Hessian,
/// and its one wavenumber, to its own analytic gradients.
///
/// Fixed before comparing, as in the model-layer Hessian tests: every entry
/// of a column within 4e-6 Ha/Bohr^2 of the central difference of two
/// independent analytic gradient jobs, at steps of 1e-3 and 5e-4 Bohr
/// (truncation h^2/6 times a fourth derivative of order ten at most). The
/// last coordinate, the second atom along the bond, must be among them.
fn held_to_gradient_differences(spec: &JobSpec, columns: &[usize]) {
    const DALTON: f64 = 1.660_539_066_60e-27; // kg
    const HARTREE: f64 = 4.359_744_722_207_1e-18; // J
    const BOHR: f64 = 5.291_772_109_03e-11; // m
    const LIGHT: f64 = 299_792_458.0; // m/s
    let label = format!("{} {}", spec.method.method, spec.method.functional);
    let got = execute(&Ctx::new(), spec).unwrap();
    passed(&got);
    let f = harmonic(&got);
    assert_eq!(
        f.kohn_sham.as_ref().unwrap().functional,
        spec.method.functional
    );
    assert_eq!(f.hessian_hartree_per_bohr2.len(), 6);
    let mut bond_constant = [0.0; 2];
    for &coordinate in columns {
        let mut numeric = [[0.0; 6]; 2];
        for (k, step) in [1e-3, 5e-4].into_iter().enumerate() {
            let plus = displaced_gradient(spec, coordinate, step);
            let minus = displaced_gradient(spec, coordinate, -step);
            for row in 0..6 {
                let difference = (plus[row / 3][row % 3] - minus[row / 3][row % 3]) / (2. * step);
                let analytic = f.hessian_hartree_per_bohr2[row][coordinate];
                assert!(
                    (analytic - difference).abs() < 4e-6,
                    "{label}, step {step:e}, ({row},{coordinate}): {analytic} vs {difference}"
                );
                numeric[k][row] = difference;
            }
        }
        // The two steps differ by two, so their second-order truncation
        // cancels in (4 D(h/2) - D(h)) / 3. What is left is the noise of four
        // converged gradients over the step, 3000 times that of one: 1e-7
        // Ha/Bohr^2 allows each 3e-11 Ha/Bohr.
        for (row, (wide, narrow)) in numeric[0].iter().zip(&numeric[1]).enumerate() {
            let extrapolated = (4. * narrow - wide) / 3.;
            let analytic = f.hessian_hartree_per_bohr2[row][coordinate];
            assert!(
                (analytic - extrapolated).abs() < 1e-7,
                "{label}, extrapolated ({row},{coordinate}): {analytic} vs {extrapolated}"
            );
        }
        if coordinate == 5 {
            bond_constant = [numeric[0][5], numeric[1][5]];
        }
    }
    // The one mode of a diatomic is its stretch, whatever force it carries:
    // sqrt(k/mu) from the differenced bond force alone, with the masses the
    // job reports and SI constants. 4e-6 Ha/Bohr^2 in a force constant of
    // 0.2 or more is 1e-5 of the wavenumber: 0.05 cm-1 at 5000 cm-1.
    let m = &f.normal_modes.masses_u;
    let reduced = m[0] * m[1] / (m[0] + m[1]) * DALTON;
    assert_eq!((f.wavenumbers.len(), f.imaginary), (1, 0), "{label}");
    for k in bond_constant {
        assert!(k > 0.15, "{label}: {k}");
        let expected = (k * HARTREE / (BOHR * BOHR) / reduced).sqrt()
            / (2. * std::f64::consts::PI * LIGHT * 100.);
        assert!(
            (f.wavenumbers[0] - expected).abs() < 0.05,
            "{label}: analytic {} cm-1 against finite-difference {expected} cm-1",
            f.wavenumbers[0]
        );
    }
}

#[test]
fn hessians_along_an_axis_are_central_differences_of_analytic_gradients() {
    // Along a coordinate axis a displacement across the bond has an explicit
    // functional derivative that vanishes by symmetry in every element of
    // these s-only bases, and a gradient-corrected quadrature returns it as
    // rounding noise that is not symmetric. The route refused such a molecule
    // (`cphf.directional`) for every functional below; the local-density
    // functional, whose noise is the same on both sides, always ran.
    let z = [0., 0., 1.];
    for (restricted, functional) in [
        (true, "PBE"),
        (true, "B3LYP"),
        (true, "BLYP"),
        (false, "PBE"),
        (false, "B3LYP"),
        (false, "PBE0"),
    ] {
        // The closed-shell cation, and the neutral doublet for the open family.
        let spec = if restricted {
            diatomic(["He", "H"], 0.8, z, 1, 1, true, functional)
        } else {
            diatomic(["He", "H"], 0.8, z, 0, 2, false, functional)
        };
        held_to_gradient_differences(&spec, &[0, 1, 2, 3, 4, 5]);
    }
    // The noise that is resolved is itself summed in a fixed order, so which
    // derivatives are taken as their symmetric part does not depend on the
    // number of workers, and neither does a bit of the result.
    for (restricted, functional) in [(true, "PBE"), (false, "B3LYP")] {
        let spec = if restricted {
            diatomic(["He", "H"], 0.8, z, 1, 1, true, functional)
        } else {
            diatomic(["He", "H"], 0.8, z, 0, 2, false, functional)
        };
        let expected = serde_json::to_vec(&execute(&Ctx::new(), &spec).unwrap().ecp).unwrap();
        for workers in [1, 2, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let r = execute(&Ctx::new(), &spec).unwrap();
                    passed(&r);
                    assert_eq!(serde_json::to_vec(&r.ecp).unwrap(), expected);
                });
        }
    }
}

#[test]
fn a_valence_p_shell_along_an_axis_keeps_the_derivative_it_returned() {
    // With p functions on the sodium a displacement across the bond couples s
    // to p, so the functional derivative has real elements beside the ones
    // that vanish by symmetry. The noise in those was enough to refuse the
    // molecule, each pair measured against itself; against the largest
    // element it is rounding, and the derivative goes on as it was returned.
    // The columns of the hydrogen across and along the bond.
    let spec = diatomic(["Na", "H"], 1.85, [0., 0., 1.], 0, 1, true, "PBE");
    held_to_gradient_differences(&spec, &[3, 5]);
}

/// The one wavenumber, cm-1, of a hydrogen molecule or its cation with the
/// second atom `tilt` Angstrom across a bond of `bond` Angstrom along z.
fn across(
    (restricted, functional, charge, mult, bond): (bool, &str, i32, u32, f64),
    tilt: f64,
) -> f64 {
    let spec = diatomic(
        ["H", "H"],
        1.,
        [tilt, 0., bond],
        charge,
        mult,
        restricted,
        functional,
    );
    let got = execute(&Ctx::new(), &spec).unwrap();
    passed(&got);
    let f = harmonic(&got);
    assert_eq!((f.wavenumbers.len(), f.imaginary), (1, 0));
    f.wavenumbers[0]
}

/// Hold every tilt to the molecule on the axis. The model and its quadrature
/// have the mirror plane that sends `tilt` to `-tilt`, so the wavenumber is
/// even in it: 1e-3 Angstrom sets the scale, and each smaller tilt must fall
/// by the square of the ratio, to 1e-7 cm-1.
fn approaches_the_axis(system: (bool, &str, i32, u32, f64), tilts: &[f64]) {
    let functional = system.1;
    let axis = across(system, 0.);
    let scale = (across(system, 1e-3) - axis).abs();
    assert!(
        scale > 1e-4 && scale < 0.1,
        "{functional}: {scale} cm-1 at 1e-3 Angstrom"
    );
    for &tilt in tilts {
        let change = (across(system, tilt) - axis).abs();
        let ratio: f64 = tilt / 1e-3;
        assert!(
            change < 1.5 * scale * ratio * ratio + 1e-7,
            "{functional}: {change} cm-1 at {tilt:e} Angstrom"
        );
    }
}

#[test]
fn geometries_just_off_an_axis_approach_the_axis_as_the_square_of_the_tilt() {
    // The second atom moved `tilt` Angstrom across the bond, a decade at a
    // time: the difference from the molecule on the axis falls as the square
    // of the tilt until it is below the convergence of the two jobs. Every
    // tilt here below about 1e-3 was refused before, with the axis: the real
    // elements of the derivative across the bond are then smaller than its
    // rounding noise is against them. The decades are not the whole of it;
    // the next test is between them.
    for system in [
        (true, "PBE", 0, 1, 0.78),
        (true, "B3LYP", 0, 1, 0.78),
        (false, "PBE0", 1, 2, 1.1),
    ] {
        approaches_the_axis(system, &[1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14]);
    }
}

#[test]
fn tilts_where_the_derivative_resolves_and_its_sum_does_not_are_answered() {
    // Near 1e-6 Angstrom the functional derivative across the bond is just
    // symmetric to its own largest element, so it goes on as it was returned,
    // and the integral derivative it is added to cancels part of it: the sum
    // the solver is handed has a smaller largest element (0.52 to 0.75 of the
    // term's, measured) and the same noise. Resolving the functional term
    // alone left that sum refused, under the solver's own field
    // (`cphf.open_shell`), at tilts that depend on the last bits of the
    // quadrature. The six below are the ones found refused (2026-10-12), each
    // with running neighbours a few percent either side; no whole decade is
    // among them. The run of 6% steps from 1e-6 crosses the region, so a
    // window moved by a change in rounding has a chance of being sampled; the
    // case is built without that chance in the response layer's own tests
    // (`model_ks_response/resolution.rs`). All are held to the same square
    // law as the decades.
    let near: Vec<f64> = (0..24).map(|k| 1e-6 * 1.06_f64.powi(k)).collect();
    for (functional, refused) in [
        (
            "PBE",
            &[
                1.338_225_577_600_000_1e-6,
                1.503_630_258_991_360_5e-6,
                1.584_893_192_461_114e-6,
                1.898_298_558_335_425_8e-6,
            ][..],
        ),
        (
            "B3LYP",
            &[1.584_893_192_461_114e-6, 1.593_848_074_530_842_3e-6][..],
        ),
    ] {
        let tilts = [refused, &near[..]].concat();
        approaches_the_axis((true, functional, 0, 1, 0.78), &tilts);
    }
}

#[test]
fn a_molecule_turned_off_its_axis_keeps_its_frequency_to_the_variance_of_the_quadrature() {
    // The functional does not know the orientation; a finite quadrature does,
    // and that is all a rigid rotation can show: the Hessian in each
    // orientation is already held to its own gradients above and in the
    // tilted tests. So the tolerance is the grid's, not the Hessian's. At the
    // twelve-point test grid two orientations of one molecule differ by
    // hundreds of cm-1; at the default grid (60 radial points, degree 29,
    // pruned) by under one. 2 cm-1 and 1e-5 Ha are fixed for that grid, and
    // the difference must fall from each grid to the next, as a quadrature
    // error does and a defect of the response would not. How fast it falls is
    // the grids' business and is not held: observed 2026-10-12, 114, 4.6 and
    // 0.4 cm-1.
    let turned = [2. / 7., 3. / 7., 6. / 7.];
    let grids = [
        Some(json!({"radial": 12, "angular_degree": 9, "prune": false})),
        Some(json!({"radial": 40, "angular_degree": 23, "prune": false})),
        None,
    ];
    let pair = |restricted: bool, functional: &str, grid: &Option<Value>| -> (f64, f64) {
        let [axis, off] = [[0., 0., 1.], turned].map(|direction| {
            let mut spec = if restricted {
                diatomic(["He", "H"], 0.8, direction, 1, 1, true, functional)
            } else {
                diatomic(["He", "H"], 0.8, direction, 0, 2, false, functional)
            };
            spec.engine.grid = grid
                .as_ref()
                .map(|g| serde_json::from_value(g.clone()).unwrap());
            let got = execute(&Ctx::new(), &spec).unwrap();
            passed(&got);
            let f = harmonic(&got);
            assert_eq!((f.wavenumbers.len(), f.imaginary), (1, 0));
            (f.wavenumbers[0], got.energy.total)
        });
        ((axis.0 - off.0).abs(), (axis.1 - off.1).abs())
    };
    let ladder = grids.each_ref().map(|grid| pair(true, "PBE", grid).0);
    assert!(ladder[0] > ladder[1] && ladder[1] > ladder[2], "{ladder:?}");
    assert!(ladder[2] < 2., "{ladder:?}");
    let (wavenumber, energy) = pair(false, "B3LYP", &None);
    assert!(wavenumber < 2. && energy < 1e-5, "{wavenumber} {energy}");
}
