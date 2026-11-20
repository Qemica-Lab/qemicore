//! Independent polynomial identity checks, not evaluation at one fitted geometry.
use super::*;
use crate::{
    Crystal, Lattice, Site,
    symmetry::{Operation, action_groups, lifted::SiteImage, primitive_search, translation_frame},
};
use qemicore_common::units::Length;

const GAUGES: [[i32; 3]; 4] = [[3, -2, 1], [-1, 2, -2], [0, 1, 3], [2, -1, 0]];

fn source() -> Crystal {
    let sites = GAUGES
        .iter()
        .enumerate()
        .map(|(i, gauge)| Site {
            z: if i < 2 { 1 } else { 2 },
            fractional: [
                f64::from(gauge[0]) + if i % 2 == 1 { 0.5 } else { 0. },
                f64::from(gauge[1]) + if i % 2 == 1 { 0.5 } else { 0. },
                f64::from(gauge[2]) + if i >= 2 { 0.5 } else { 0. },
            ],
        })
        .collect();
    Crystal::new(
        &Ctx::new(),
        Lattice::new([[2., 0., 0.], [0., 4., 0.], [0., 0., 8.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn translations() -> Vec<SiteImage> {
    let mut images: Vec<_> = (0..4)
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    for (i, gauge) in GAUGES.iter().enumerate() {
        let target = i ^ 1;
        images.push(SiteImage {
            target,
            shift: std::array::from_fn(|a| {
                gauge[a] - GAUGES[target][a] + i32::from(i % 2 == 1 && a < 2)
            }),
        });
    }
    images
}

// Evaluate the original geometric equations directly with integer variables.
// This does not assemble coefficient rows or call production matrix helpers.
fn equations(form: &Form<'_, '_>, variables: &[i128]) -> Vec<i128> {
    let candidates = form.candidates();
    let a = candidates.coordinate_transform();
    let images = candidates.primitive_images();
    let positions: Vec<[i128; 3]> = (0..images.len())
        .map(|site| {
            std::array::from_fn(|axis| {
                (0..3)
                    .map(|j| i128::from(a[axis][j]) * variables[3 + 3 * site + j])
                    .sum::<i128>()
                    - i128::from(images[site][axis])
            })
        })
        .collect();
    let origin: [i128; 3] =
        std::array::from_fn(|axis| (0..3).map(|j| i128::from(a[axis][j]) * variables[j]).sum());
    let representatives = candidates.representatives();
    let mut result = Vec::new();
    for (i, &mapped) in candidates.mapping().iter().enumerate() {
        for (value, reference) in positions[i]
            .into_iter()
            .zip(positions[representatives[mapped]])
        {
            result.push(value - reference);
        }
    }
    for (g, &member) in candidates
        .groups()
        .group(form.group_index())
        .unwrap()
        .iter()
        .enumerate()
    {
        let action = candidates.groups().action(member).unwrap();
        for (site, image) in action.images.iter().enumerate() {
            for axis in 0..3 {
                let rotated: i128 = (0..3)
                    .map(|j| {
                        i128::from(action.rotation[axis][j])
                            * (positions[representatives[site]][j] - origin[j])
                    })
                    .sum();
                result.push(
                    i128::from(form.denominator())
                        * (rotated + origin[axis]
                            - positions[representatives[image.target]][axis]
                            - i128::from(image.shift[axis]))
                        + i128::from(form.lifted_translation_numerators()[g][axis]),
                );
            }
        }
    }
    result
}

fn check_coefficients(ctx: &Ctx, form: &Form<'_, '_>) {
    let columns = 3 * form.candidates().mapping().len() + 4;
    let mut emitted = Vec::new();
    rows::emit(ctx, form, columns, |_, row| {
        emitted.push(row);
        Ok(())
    })
    .unwrap();
    // Affine functions agree everywhere iff constant and every variable
    // coefficient agree. The zero point and each unit vector establish that.
    for coordinate in 0..columns {
        let mut variables = vec![0; columns];
        variables[columns - 1] = 1;
        if coordinate < columns - 1 {
            variables[coordinate] = 1;
        }
        let expected = equations(form, &variables);
        assert_eq!(emitted.len(), expected.len());
        for (row, value) in emitted.iter().zip(expected) {
            assert_eq!(row.len(), columns);
            assert_eq!(
                row.iter().zip(&variables).map(|(a, b)| a * b).sum::<i128>(),
                value
            );
        }
    }
    let actual = run(ctx, form, LIMITS).unwrap();
    assert_eq!(actual.work().rows, u64::try_from(emitted.len()).unwrap());
}

#[test]
fn every_emitted_coefficient_matches_original_equations_in_a_gauged_nondiagonal_frame() {
    let ctx = Ctx::new();
    let source = source();
    let frame = translation_frame::run(
        &ctx,
        &source,
        &[Operation::IDENTITY.rotation; 2],
        &translations(),
        100,
    )
    .unwrap();
    let a = frame.coordinate_transform();
    assert!(
        a.iter()
            .enumerate()
            .any(|(i, row)| row.iter().enumerate().any(|(j, &v)| i != j && v != 0))
    );
    assert_eq!(frame.representatives().len(), 2);
    assert_eq!(frame.mapping().len(), 4);
    assert!(frame.primitive_images().iter().flatten().any(|&v| v != 0));
    let candidates = primitive_search::run(
        &ctx,
        &source,
        &frame,
        action_groups::Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(0.),
        },
        canonical::tests::SEARCH,
    )
    .unwrap();
    let mut nondiagonal_rotation = false;
    for index in 0..candidates.groups().group_count() {
        let form = canonical::run(&ctx, &source, &candidates, index, FORMS).unwrap();
        nondiagonal_rotation |= form.rotations().iter().any(|r| {
            r.iter()
                .enumerate()
                .any(|(i, row)| row.iter().enumerate().any(|(j, &v)| i != j && v != 0))
        });
        check_coefficients(&ctx, &form);
    }
    assert!(nondiagonal_rotation);
}
