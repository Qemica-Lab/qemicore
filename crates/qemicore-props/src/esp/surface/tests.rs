use super::*;
use crate::esp::{chelpg_points, connolly_points, esp, exclusion_radii, workspace_bytes};
use qemicore_basis::BasisSet;
use qemicore_mol::{Atom, Point};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

const SCHEMES: [Scheme; 3] = [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp];

fn helium() -> Molecule {
    Molecule::new(
        vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
        0,
        1,
    )
    .unwrap()
}

#[test]
fn planned_surfaces_preserve_every_ordered_legacy_point_bit() {
    let mut mol = crate::esp::tests::water();
    for shift in [0.0, 3.7, -8.3] {
        for atom in &mut mol.atoms {
            atom.position.x += shift;
            atom.position.y -= shift;
        }
        let radii = exclusion_radii(&mol).unwrap();
        for scheme in SCHEMES {
            let plan = Plan::new(&mol, &radii, scheme).unwrap();
            let points = plan.points(Some(&Ctx::new())).unwrap();
            let old = if scheme == Scheme::Chelpg {
                chelpg_points(&mol, &radii)
            } else {
                connolly_points(&mol, &radii)
            };
            assert_eq!(points.len(), old.len());
            assert!(points.len() <= plan.capacity);
            assert_eq!(points.capacity(), plan.capacity);
            for (a, b) in points.iter().zip(old) {
                assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
            }
        }
    }
}

#[test]
fn malformed_geometry_and_radii_are_rejected_before_enumeration() {
    for scheme in SCHEMES {
        let mut mol = helium();
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            mol.atoms[0].position.x = x;
            assert!(workspace_bytes(&mol, scheme).is_err());
        }
        mol.atoms.clear();
        assert!(workspace_bytes(&mol, scheme).is_err());
        mol.atoms = vec![helium().atoms[0].clone(); MAX_ATOMS + 1];
        assert!(workspace_bytes(&mol, scheme).is_err());
        for radii in [
            vec![],
            vec![0.0],
            vec![-1.0],
            vec![f64::NAN],
            vec![1.0, 1.0],
        ] {
            assert!(Plan::new(&helium(), &radii, scheme).is_err());
        }
    }
}

#[test]
fn checked_grid_axis_product_and_shell_limits_precede_sampling() {
    let mut mol = helium();
    for x in [f64::MAX, 1e30] {
        mol.atoms[0].position.x = x;
        assert!(workspace_bytes(&mol, Scheme::Chelpg).is_err());
    }
    mol = helium();
    let mut far = mol.atoms[0].clone();
    // Each axis is individually below the trial cap; their product is not.
    far.position = Point::bohr(1000.0, 1000.0, 1000.0);
    mol.atoms.push(far);
    assert!(workspace_bytes(&mol, Scheme::Chelpg).is_err());
    mol.atoms[0].position.x = -f64::MAX;
    mol.atoms[1].position.x = f64::MAX;
    assert!(workspace_bytes(&mol, Scheme::Chelpg).is_err());
    assert!(Plan::new(&helium(), &[f64::MAX], Scheme::MerzKollman).is_err());
    assert_eq!(bounded_count(MAX_TRIALS as f64).unwrap(), MAX_TRIALS);
    assert!(bounded_count(MAX_TRIALS as f64 + 1.0).is_err());
}

#[test]
fn retained_point_ceiling_refuses_without_truncating_or_growing() {
    let mut points = Vec::with_capacity(MAX_POINTS);
    points.resize(MAX_POINTS - 1, [0.0; 3]);
    push(&mut points, [1.0; 3]).unwrap();
    let capacity = points.capacity();
    assert!(push(&mut points, [2.0; 3]).is_err());
    assert_eq!(points.len(), MAX_POINTS);
    assert_eq!(points.capacity(), capacity);
    assert_eq!(
        points.last().unwrap().map(f64::to_bits),
        [1.0_f64.to_bits(); 3]
    );
    assert!(push(&mut Vec::new(), [f64::INFINITY; 3]).is_err());
}

#[test]
fn connolly_trial_capacity_stays_within_existing_resp_surface_allowance() {
    let mut mol = helium();
    mol.atoms = vec![mol.atoms[0].clone(); MAX_ATOMS];
    for z in 1..=36 {
        for atom in &mut mol.atoms {
            atom.z = z;
        }
        let radii = exclusion_radii(&mol).unwrap();
        let plan = Plan::new(&mol, &radii, Scheme::MerzKollman).unwrap();
        assert!(plan.capacity <= 4096 * mol.atoms.len());
    }
}

#[test]
fn cancellation_precedes_allocation_and_propagates_through_fit() {
    let mol = helium();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let density = Matrix::zeros(1, 1);
    let radii = exclusion_radii(&mol).unwrap();
    let ctx = Ctx::new().with_memory_limit(0);
    ctx.cancel_token().cancel();
    for scheme in SCHEMES {
        let plan = Plan::new(&mol, &radii, scheme).unwrap();
        assert_eq!(plan.points(Some(&ctx)).unwrap_err().code(), "CANCELLED");
        assert_eq!(
            esp(&ctx, &mol, &basis, &density, scheme)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_and_occupied_workspace_budgets_release_correctly() {
    let mol = helium();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    // Zero electrons gives a nuclear potential without needing an SCF.
    let density = Matrix::zeros(1, 1);
    for scheme in SCHEMES {
        let bytes = workspace_bytes(&mol, scheme).unwrap();
        let ctx = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            esp(&ctx, &mol, &basis, &density, scheme)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(bytes);
        {
            let live = Reservation::new(&ctx, 1 << 20).unwrap();
            assert_eq!(
                esp(&ctx, &mol, &basis, &density, scheme)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), live.bytes());
        }
        let fit = esp(&ctx, &mol, &basis, &density, scheme).unwrap();
        assert!(fit.charges[0].abs() < 1e-10);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn failed_fit_releases_its_surface_and_solve_allowance() {
    let mut mol = helium();
    mol.atoms.push(mol.atoms[0].clone());
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let density = Matrix::zeros(2, 2);
    let bytes = workspace_bytes(&mol, Scheme::Chelpg).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert_eq!(
        esp(&ctx, &mol, &basis, &density, Scheme::Chelpg)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_native_density_is_rejected_without_memory_charge() {
    let mol = helium();
    let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new().with_memory_limit(0);
    for density in [
        Matrix::zeros(2, 2),
        Matrix::from_col_major(1, 1, vec![f64::NAN]).unwrap(),
    ] {
        assert_eq!(
            esp(&ctx, &mol, &basis, &density, Scheme::Chelpg)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    basis.shells[0].l = 7;
    assert_eq!(
        esp(&ctx, &mol, &basis, &Matrix::zeros(1, 1), Scheme::Chelpg)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
}
