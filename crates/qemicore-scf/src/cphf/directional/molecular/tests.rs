use super::*;
use qemicore_mol::{Atom, Point};

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(0., -1.4309, -0.8867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}
fn displaced(mol: &Molecule, basis: &BasisSet, d: &[[f64; 3]], h: f64) -> (Molecule, BasisSet) {
    let mut mol = mol.clone();
    for (atom, d) in mol.atoms.iter_mut().zip(d) {
        atom.position = Point::bohr(
            atom.position.x + h * d[0],
            atom.position.y + h * d[1],
            atom.position.z + h * d[2],
        );
    }
    let mut basis = basis.clone();
    for s in &mut basis.shells {
        s.center = mol.atoms[s.atom].position;
    }
    (mol, basis)
}

#[test]
fn water_nuclear_response_matches_reconverged_densities_and_energy() {
    let ctx = Ctx::new();
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    let direction = [[0.1, -0.2, 0.3], [-0.3, 0.2, 0.1], [0.2, 0.1, -0.2]];
    let response = reference.directional(&direction).unwrap();
    // Predeclared gates: density 2e-6, energy derivative 2e-7; two steps.
    for step in [1e-4, 5e-5] {
        let (mp, bp) = displaced(&mol, &basis, &direction, step);
        let (mm, bm) = displaced(&mol, &basis, &direction, -step);
        let plus = Reference::new(&ctx, &mp, &bp).unwrap();
        let minus = Reference::new(&ctx, &mm, &bm).unwrap();
        for ((a, p), m) in response
            .relaxed
            .density
            .as_slice()
            .iter()
            .zip(plus.state().density.as_slice())
            .zip(minus.state().density.as_slice())
        {
            let fd = (p - m) / (2. * step);
            assert!((a - fd).abs() < 2e-6, "density response {a} vs {fd}");
        }
        let fd = (plus.state().energy_total - minus.state().energy_total) / (2. * step);
        assert!(
            (response.energy_derivative - fd).abs() < 2e-7,
            "{} vs {fd}",
            response.energy_derivative
        );
    }
    let w = crate::grad::analytic::energy_weighted_density(reference.state());
    let lagrangian = autodiff::rhf_lagrangian(
        &ctx,
        &mol,
        &basis,
        &reference.state().density,
        &w,
        &direction,
    )
    .unwrap();
    assert!((response.energy_derivative - lagrangian.derivative).abs() < 2e-9);
    let trace = crate::driver::trace_product;
    assert!(
        (trace(&response.relaxed.density, reference.overlap())
            + trace(
                &reference.state().density,
                &response.explicit.overlap_derivative
            ))
        .abs()
            < 2e-9
    );
}

#[test]
fn charged_reference_translation_direction_scaling_threads_and_retention() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    let mol = Molecule::new(
        vec![
            Atom::new("He", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(1.5, 0.2, -0.1)).unwrap(),
        ],
        1,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    assert_eq!(ctx.memory().used(), REFERENCE_BYTES);
    let translated = reference.directional(&[[0.1, -0.2, 0.3]; 2]).unwrap();
    assert!(
        translated
            .relaxed
            .density
            .as_slice()
            .iter()
            .all(|v| v.abs() < 2e-10)
    );
    assert!(translated.energy_derivative.abs() < 2e-10);
    drop(translated);
    let direction = [[0., 0., 0.], [0.4, -0.2, 0.1]];
    let result = reference.directional(&direction).unwrap();
    assert_eq!(
        ctx.memory().used(),
        REFERENCE_BYTES + autodiff::response::OUTPUT_BYTES + super::super::output_bytes(2).unwrap()
    );
    let bits = |r: &Response<'_>| {
        r.relaxed
            .density
            .as_slice()
            .iter()
            .map(|x| x.to_bits())
            .chain([r.energy_derivative.to_bits()])
            .collect::<Vec<_>>()
    };
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let current = pool.install(|| reference.directional(&direction).unwrap());
        assert_eq!(bits(&current), bits(&result));
    }
    let scaled = reference
        .directional(&direction.map(|d| d.map(|x| -1.7 * x)))
        .unwrap();
    assert!((scaled.energy_derivative + 1.7 * result.energy_derivative).abs() < 2e-10);
    for (s, r) in scaled
        .relaxed
        .density
        .as_slice()
        .iter()
        .zip(result.relaxed.density.as_slice())
    {
        assert!((s + 1.7 * r).abs() < 2e-10);
    }
    drop(scaled);
    drop(result);
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_domains_reference_admission_and_cancelled_directions_do_not_leak() {
    let mol = water();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let low = Ctx::new().with_memory_limit(REFERENCE_BYTES + REFERENCE_SCRATCH_BYTES - 1);
    assert_eq!(
        Reference::new(&low, &mol, &basis).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(REFERENCE_BYTES + REFERENCE_SCRATCH_BYTES);
    let reference = Reference::new(&exact, &mol, &basis).unwrap();
    assert_eq!(exact.memory().used(), REFERENCE_BYTES);
    drop(reference);
    assert_eq!(exact.memory().used(), 0);
    let ctx = Ctx::new();
    let reference = Reference::new(&ctx, &mol, &basis).unwrap();
    assert!(reference.directional(&[]).is_err());
    assert_eq!(ctx.memory().used(), REFERENCE_BYTES);
    ctx.cancel_token().cancel();
    assert_eq!(
        reference.directional(&[[0.; 3]; 3]).unwrap_err().code(),
        "CANCELLED"
    );
    drop(reference);
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    let mut duplicate = basis.clone();
    duplicate.shells.push(duplicate.shells[0].clone());
    assert!(
        Reference::new(&ctx, &mol, &duplicate)
            .unwrap_err()
            .to_string()
            .contains("rank")
    );
    assert_eq!(ctx.memory().used(), 0);
}
