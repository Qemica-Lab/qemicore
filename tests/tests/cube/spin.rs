//! Spin density is a signed spatial field, not an atomic population or a moment.
use super::*;
use qemicore_common::schema::result::Status;
use qemicore_tensor::dense::Matrix;
use qemicore_workflow::cubes::{
    SpinDensity, render_owned_with_spin, render_with_spin, workspace_bytes,
};

fn hydrogen() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = qemicore_mol::io::parse("1\nH\nH 0 0 0\n", Format::Xyz, 0, 2).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let state = qemicore_scf::uhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .unwrap();
    assert!(
        state
            .beta
            .density
            .as_slice()
            .iter()
            .all(|v| v.abs() < 1e-15)
    );
    (mol, basis, state.alpha.density)
}

/// Independent one-electron s-Gaussian oracle on the *written finite grid*.
/// The default three-bohr box does not contain the entire hydrogen tail.
fn assert_hydrogen_samples(grid: &Parsed) {
    let mol = qemicore_mol::io::parse("1\nH\nH 0 0 0\n", Format::Xyz, 0, 2).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    assert_eq!(basis.shells.len(), 1);
    let shell = &basis.shells[0];
    assert_eq!(shell.l, 0);
    let mut overlap = 0.;
    for (&a, &ca) in shell.exponents.iter().zip(&shell.coefficients) {
        for (&b, &cb) in shell.exponents.iter().zip(&shell.coefficients) {
            overlap += ca * cb * (std::f64::consts::PI / (a + b)).powf(1.5);
        }
    }
    let mut index = 0;
    let mut expected_integral = 0.;
    for i in 0..grid.counts[0] {
        for j in 0..grid.counts[1] {
            for k in 0..grid.counts[2] {
                let r2: f64 = [i, j, k]
                    .iter()
                    .enumerate()
                    .map(|(axis, &n)| (grid.origin[axis] + n as f64 * grid.spacing[axis]).powi(2))
                    .sum();
                let value: f64 = shell
                    .exponents
                    .iter()
                    .zip(&shell.coefficients)
                    .map(|(&a, &c)| c * (-a * r2).exp())
                    .sum();
                let expected = value * value / overlap;
                // Cube fields have six significant decimal digits.
                assert!((grid.values[index] - expected).abs() <= 5.1e-6 * expected + 1e-14);
                expected_integral += expected * grid.spacing.iter().product::<f64>();
                index += 1;
            }
        }
    }
    assert!((integrate(grid, |v| v) - expected_integral).abs() < 5.1e-6);
    eprintln!(
        "finite-box hydrogen spin integral: file {:.9}, independent Gaussian {:.9}",
        integrate(grid, |v| v),
        expected_integral
    );
}

#[test]
fn spin_field_integrates_to_unpaired_electrons_and_changes_sign_without_clipping() {
    let (mol, basis, density) = hydrogen();
    let negative = Matrix::zeros(density.rows(), density.cols())
        .axpy(-1., &density)
        .unwrap();
    let mut errors = Vec::new();
    for spacing in [1., 0.5, 0.25] {
        let grid = CubeGrid::around(&mol, spacing, 6.).unwrap();
        let fields = [Field::Density, Field::SpinDensity];
        let files = render_with_spin(
            &Ctx::new(),
            &mol,
            &basis,
            &density,
            Some(SpinDensity::Difference(&density)),
            None,
            &fields,
            &grid,
        )
        .unwrap();
        let total = parse(&files[0].contents);
        let spin = parse(&files[1].contents);
        assert_eq!(
            spin.values, total.values,
            "one alpha electron, no beta electrons"
        );
        assert!(files[1].contents.contains("alpha-minus-beta"));
        errors.push((integrate(&spin, |v| v) - 1.).abs());
        let reversed = render_with_spin(
            &Ctx::new(),
            &mol,
            &basis,
            &density,
            Some(SpinDensity::Difference(&negative)),
            None,
            &[Field::SpinDensity],
            &grid,
        )
        .unwrap();
        let reversed = parse(&reversed[0].contents);
        for (&a, &b) in spin.values.iter().zip(&reversed.values) {
            assert!((a + b).abs() < 1e-15);
        }
    }
    assert!(errors[2] < 1e-5 && errors[2] < errors[0], "{errors:?}");
}

#[test]
fn spin_source_is_explicit_and_owned_rendering_keeps_exact_admission() {
    let (mol, basis, density) = hydrogen();
    let grid = CubeGrid::around(&mol, 1., 1.).unwrap();
    let fields = [Field::Density, Field::SpinDensity];
    assert_eq!(
        render(&Ctx::new(), &mol, &basis, &density, None, &fields, &grid)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let spin = Some(SpinDensity::Difference(&density));
    let expected = render_with_spin(
        &Ctx::new(),
        &mol,
        &basis,
        &density,
        spin,
        None,
        &fields,
        &grid,
    )
    .unwrap();
    let quote = workspace_bytes(&Ctx::new(), &mol, &basis, &fields, &grid).unwrap();
    let root = Ctx::new().with_memory_limit(quote);
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        render_owned_with_spin(&short, &mol, &basis, &density, spin, None, &fields, &grid)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = root.reserve_memory(1).unwrap();
    assert_eq!(
        render_owned_with_spin(&root, &mol, &basis, &density, spin, None, &fields, &grid)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let owned =
        render_owned_with_spin(&root, &mol, &basis, &density, spin, None, &fields, &grid).unwrap();
    assert_eq!(owned.files(), expected);
    assert_eq!(root.memory().used(), quote);
    drop(owned);
    assert_eq!(root.memory().used(), 0);
    let zero = render_with_spin(
        &root,
        &mol,
        &basis,
        &density,
        Some(SpinDensity::ClosedShell),
        None,
        &fields,
        &grid,
    )
    .unwrap();
    assert!(
        parse(&zero[1].contents)
            .values
            .iter()
            .all(|v| v.to_bits() == 0)
    );
    for broken in [Matrix::zeros(2, 2), Matrix::zeros(0, 0)] {
        assert!(
            render_owned_with_spin(
                &root,
                &mol,
                &basis,
                &density,
                Some(SpinDensity::Difference(&broken)),
                None,
                &fields,
                &grid
            )
            .is_err()
        );
        assert_eq!(root.memory().used(), 0);
    }
    let mut broken = density.clone();
    broken.set(0, 0, f64::NAN);
    assert!(
        render_with_spin(
            &root,
            &mol,
            &basis,
            &density,
            Some(SpinDensity::Difference(&broken)),
            None,
            &fields,
            &grid
        )
        .is_err()
    );
    root.cancel_token().cancel();
    assert_eq!(
        render_owned_with_spin(&root, &mol, &basis, &density, spin, None, &fields, &grid)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(root.memory().used(), 0);
}

fn job(method: &str, closed: bool) -> JobSpec {
    let method = match method {
        "RKS" => "RHF",
        "UKS" => "UHF",
        other => other,
    };
    JobSpec::from_json(
        &serde_json::json!({
            "mol":{"geom": if closed {"He 0 0 0"} else {"H 0 0 0"}, "mult": if closed {1} else {2}},
            "method":{"method":method,"basis":"STO-3G"},
            "task":{"cubes":["density"," SPIN-DENSITY "]},
        "engine":{"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}}
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn ordinary_reference_jobs_deliver_spin_fields_with_canonical_identity() {
    for (method, closed) in [
        ("RHF", true),
        ("RKS", true),
        ("UHF", false),
        ("ROHF", false),
        ("UKS", false),
    ] {
        let mut spec = job(method, closed);
        if method.ends_with("KS") {
            spec.method.functional = "LDA".into();
        }
        let canonical = qemicore_workflow::settings::canonical_spec(&spec).unwrap();
        assert_eq!(canonical.task.cubes, ["density", "spin-density"]);
        let ctx = Ctx::new();
        let (result, files) = qemicore_workflow::execute_with_exports(&ctx, &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{method}: {:?}", result.error);
        assert_eq!(ctx.memory().used(), 0);
        let spin = parse(&files.cubes[1].contents);
        if closed {
            assert!(spin.values.iter().all(|v| v.to_bits() == 0));
        } else {
            assert_eq!(spin.values, parse(&files.cubes[0].contents).values);
            assert_hydrogen_samples(&spin);
        }
        let mut plain = canonical.clone();
        plain.task.cubes.pop();
        assert_ne!(
            plain.content_hash().unwrap(),
            canonical.content_hash().unwrap()
        );
        let mut duplicated = canonical;
        duplicated.task.cubes.push(" SPIN-DENSITY ".into());
        assert!(qemicore_workflow::settings::canonical_spec(&duplicated).is_err());
    }
}

#[test]
fn open_shell_cli_writes_the_signed_field_without_external_programs() {
    let Some(bin) = binary() else { return };
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("qemicore-spin-cube-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    for (method, retained) in [
        ("UHF", false),
        ("ROHF", false),
        ("UHF", true),
        ("ROHF", true),
    ] {
        let label = format!("{method}-{retained}");
        let request = dir.join(format!("{label}.toml"));
        let mut spec = job(method, false);
        if retained {
            let mut value = serde_json::to_value(&spec).unwrap();
            value["mol"]["geom"] = serde_json::json!("H 0 0 0\nH 0 0 0.85\nH 0 0 1.8");
            value["engine"]["interaction"] = serde_json::json!({"kind":"spectral", "cholesky_threshold":1e-12, "spectral_threshold":0.02});
            spec = JobSpec::from_json(&value.to_string()).unwrap();
        }
        std::fs::write(&request, spec.to_toml().unwrap()).unwrap();
        let (result, expected) =
            qemicore_workflow::execute_with_exports(&Ctx::new(), &spec).unwrap();
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        let cubes = dir.join(&label);
        let output = Command::new(&bin)
            .args(["run", "--request"])
            .arg(request)
            .arg("--output")
            .arg(dir.join(format!("{label}.json")))
            .arg("--cube-dir")
            .arg(&cubes)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = std::fs::read_to_string(cubes.join("spin-density.cube")).unwrap();
        assert_eq!(text, expected.cubes[1].contents);
        if !retained {
            assert_hydrogen_samples(&parse(&text));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
