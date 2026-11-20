use super::*;
use qemicore_basis::Shell;
use qemicore_mol::{Atom, Point};
use qemicore_tensor::linalg::eigh;

fn system() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        vec![
            Atom {
                z: 1,
                position: Point::bohr(0.0, 0.0, -0.7),
            },
            Atom {
                z: 1,
                position: Point::bohr(0.0, 0.0, 0.7),
            },
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    let error = a.axpy(-1.0, b).unwrap().max_abs();
    assert!(error < tolerance, "error {error:e} exceeds {tolerance:e}");
}

#[test]
fn reconstructed_native_integrals_match_original_contractions() {
    let ctx = Ctx::new();
    let (mol, mut basis) = system();
    for pure in [false, true] {
        basis.shells.clear();
        for (atom, a) in mol.atoms.iter().enumerate() {
            for l in 0..=2 {
                let mut s = Shell::new(l, vec![0.7, 1.9], &[0.8, -0.15], a.position, atom).unwrap();
                s.pure = pure;
                basis.shells.push(s);
            }
        }
        let original = point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
        let expanded = decontract(&ctx, &basis, 128).unwrap();
        let primitive = point_nuclear_integrals(&ctx, &mol, expanded.basis()).unwrap();
        for (a, b) in [
            &original.overlap,
            &original.kinetic,
            &original.potential,
            &original.momentum_potential,
        ]
        .into_iter()
        .zip([
            &primitive.overlap,
            &primitive.kinetic,
            &primitive.potential,
            &primitive.momentum_potential,
        ]) {
            near(a, &congruence(expanded.transformation(), b).unwrap(), 2e-12);
        }
    }
}

#[test]
fn molecular_hamiltonian_matches_explicit_expansion_and_block_lifts() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let result = point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    assert_eq!(result.hcore.rows(), 2);
    assert_eq!(result.primitive.hcore.rows(), 6);
    let ints = point_nuclear_integrals(&ctx, &mol, result.expansion.basis()).unwrap();
    let c2 = SPEED_OF_LIGHT_AU.powi(2);
    let cross = result
        .large_component
        .transpose()
        .matmul(&ints.kinetic)
        .unwrap()
        .matmul(&result.small_component)
        .unwrap();
    let lower = super::super::scale(&ints.momentum_potential, 1.0 / (4.0 * c2))
        .axpy(-1.0, &ints.kinetic)
        .unwrap();
    let explicit = congruence(&result.large_component, &ints.potential)
        .unwrap()
        .axpy(1.0, &cross)
        .unwrap()
        .axpy(1.0, &cross.transpose())
        .unwrap()
        .axpy(1.0, &congruence(&result.small_component, &lower).unwrap())
        .unwrap();
    near(&result.hcore, &explicit, 1e-11);
    let original = point_nuclear_integrals(&ctx, &mol, &basis).unwrap();
    near(&result.overlap, &original.overlap, 1e-12);
    assert!(result.metric_residual < 1e-11);
    // Decoupling after contraction is a genuinely different finite-basis
    // approximation; this check prevents silently falling back to the old path.
    let contracted_first = decouple(
        &ctx,
        &original.overlap,
        &original.kinetic,
        &original.potential,
        &original.momentum_potential,
    )
    .unwrap();
    assert!(
        result
            .hcore
            .axpy(-1.0, &contracted_first.hcore)
            .unwrap()
            .max_abs()
            > 1e-8
    );
}

#[test]
fn an_already_primitive_basis_reproduces_direct_decoupling() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let expansion = decontract(&ctx, &basis, 128).unwrap();
    let ints = point_nuclear_integrals(&ctx, &mol, expansion.basis()).unwrap();
    let direct = decouple(
        &ctx,
        &ints.overlap,
        &ints.kinetic,
        &ints.potential,
        &ints.momentum_potential,
    )
    .unwrap();
    let result = point_nuclear_hamiltonian(&ctx, &mol, expansion.basis()).unwrap();
    near(&result.hcore, &direct.hcore, 1e-11);
    near(&result.large_component, &direct.renormalization, 1e-11);
}

#[test]
fn contracted_spectrum_is_a_ritz_projection_not_the_primitive_root_list() {
    let ctx = Ctx::new();
    let (mol, basis) = system();
    let result = point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let (_, si) = roots(&ctx, &result.overlap).unwrap();
    let (energies, _) = eigh(&ctx, &congruence(&si, &result.hcore).unwrap()).unwrap();
    assert_eq!(energies.len(), 2);
    assert_eq!(result.primitive.electronic_energies.len(), 6);
    assert!(energies[0] >= result.primitive.electronic_energies[0] - 1e-9);
    assert!(energies[0] - result.primitive.electronic_energies[0] > 1e-4);
}

#[test]
fn molecular_limits_near_duplicates_cancellation_and_memory_are_typed() {
    let (mol, basis) = system();
    for budget in [1, 2 << 20, 4 << 20] {
        let ctx = Ctx::new().with_memory_limit(budget);
        assert_eq!(
            point_nuclear_hamiltonian(&ctx, &mol, &basis)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let mut bad = basis.clone();
    bad.shells[0].exponents[1] = bad.shells[0].exponents[0] * (1.0 + 1e-10);
    assert!(point_nuclear_hamiltonian(&ctx, &mol, &bad).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let mut large = basis.clone();
    large.shells.clear();
    for i in 0..12 {
        large.shells.push(
            Shell::new(
                0,
                (0..12)
                    .map(|j| 0.2 + f64::from(12 * i + j) * 0.01)
                    .collect(),
                &[1.0; 12],
                mol.atoms[0].position,
                0,
            )
            .unwrap(),
        );
    }
    assert_eq!(
        point_nuclear_hamiltonian(&ctx, &mol, &large)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        point_nuclear_hamiltonian(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn molecular_mapping_is_bitwise_reproducible_across_threads() {
    let evaluate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let (mol, basis) = system();
                let result = point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
                [
                    &result.hcore,
                    &result.overlap,
                    &result.large_component,
                    &result.small_component,
                    result.expansion.transformation(),
                ]
                .into_iter()
                .flat_map(|m| m.as_slice().iter().map(|x| x.to_bits()))
                .collect::<Vec<_>>()
            })
    };
    assert_eq!(evaluate(1), evaluate(2));
    assert_eq!(evaluate(1), evaluate(8));
}

#[test]
fn structural_work_plan_counts_primitives_without_integral_admission() {
    let (mol, basis) = system();
    let ctx = Ctx::new().with_memory_limit(2 << 20);
    let plan = point_nuclear_work_plan(&ctx, &mol, &basis).unwrap();
    assert_eq!(plan.original_functions, 2);
    assert_eq!(plan.primitive_functions, 6);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        point_nuclear_hamiltonian(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let admitted = Ctx::new().with_memory_limit(plan.memory_bytes);
    drop(point_nuclear_hamiltonian(&admitted, &mol, &basis).unwrap());
    assert_eq!(admitted.memory().used(), 0);
}

#[test]
fn structural_work_plan_refuses_invalid_attachment_memory_and_cancellation() {
    let (mol, mut basis) = system();
    let ctx = Ctx::new().with_memory_limit((2 << 20) - 1);
    assert_eq!(
        point_nuclear_work_plan(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    basis.shells[0].center.x += 0.1;
    assert_eq!(
        point_nuclear_work_plan(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        point_nuclear_work_plan(&ctx, &mol, &basis)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
