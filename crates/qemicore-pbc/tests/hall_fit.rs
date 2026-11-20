//! Public fit-before-detection integration; the supplied constraint need not be maximal.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    hall::{self, fit},
    primitive,
    spacegroup::{self, SearchLimits},
};

#[test]
fn fitting_restores_the_symmetry_missed_by_unfitted_detection_and_primitive_reduction() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let reference = groups.entry(6).unwrap();
    assert_eq!(reference.operations().len(), 2); // P 2yb, a supplied screw constraint.
    let lattice = Lattice::new(
        [
            [2.01, 0.0015, 0.01],
            [0.0002, 3.01, 0.0011],
            [0.02, 0.0013, 4.02],
        ]
        .map(|row| row.map(Length::bohr)),
    )
    .unwrap();
    let input = Crystal::new(
        &ctx,
        lattice,
        [true; 3],
        [[0.13701, 0.233, 0.419], [0.863, 0.733, 0.58098]]
            .map(|fractional| Site { z: 14, fractional })
            .to_vec(),
    )
    .unwrap();
    let original_hash = input.content_hash(&ctx).unwrap();
    let tolerance = Length::bohr(1e-7);
    let before = spacegroup::detect(&ctx, &input, tolerance, SearchLimits::default()).unwrap();
    let screw_rotation = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]];
    assert_eq!(before.operations().len(), 2); // Triclinic metric: identity and inversion.
    assert!(
        !before
            .operations()
            .iter()
            .any(|op| op.rotation == screw_rotation)
    );

    let fitted = fit::run(
        &ctx,
        &input,
        reference,
        fit::Settings {
            matching_tolerance: Length::bohr(0.01),
            validation_tolerance: Length::bohr(1e-9),
            max_principal_strain: 0.05,
            max_site_displacement: Length::bohr(0.01),
            max_site_tests: 16,
            max_permutation_products: 16,
        },
    )
    .unwrap();
    let after =
        spacegroup::detect(&ctx, fitted.crystal(), tolerance, SearchLimits::default()).unwrap();
    // This two-site motif also admits inversion and the product mirror. The
    // supplied order-two Hall constraint is not a detected maximal space group.
    assert_eq!(after.operations().len(), 4);
    assert!(
        after
            .operations()
            .iter()
            .any(|op| op.rotation == screw_rotation)
    );
    let reduced =
        primitive::run(&ctx, fitted.crystal(), tolerance, SearchLimits::default()).unwrap();
    assert_eq!(reduced.multiplicity(), 1);
    assert_eq!(reduced.symmetry().operations().len(), 4);
    assert_eq!(reduced.crystal().sites().len(), input.sites().len());
    assert_eq!(input.content_hash(&ctx).unwrap(), original_hash);
    assert_ne!(fitted.crystal().content_hash(&ctx).unwrap(), original_hash);
    assert!(fitted.diagnostics().principal_strain > 0.);
    assert!(fitted.diagnostics().max_site_displacement.as_bohr() > 0.);
}
