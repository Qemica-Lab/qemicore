//! End-to-end physical coverage, not a second independent audit of the Hall table.
//!
//! Two element-labelled orbits are constructed by exact rational arithmetic from
//! the already license-reviewed embedded reference. A general H orbit and an O
//! orbit through the origin constrain maximal symmetry; the detected translation
//! and point-group orders must agree before any assigned type is accepted.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site, conventional, hall, niggli, origin, primitive,
    spacegroup::SearchLimits, symmetry::Operation, wyckoff,
};
use std::{collections::BTreeSet, ops::RangeInclusive};

const DENOMINATOR: i32 = 12 * 1009;

fn vectors(number: u16) -> [[f64; 3]; 3] {
    match number {
        1..=2 => [[3., 0., 0.], [0.37, 4.1, 0.], [0.23, 0.51, 5.3]],
        3..=15 => [[3., 0., 0.], [0., 4.1, 0.], [-0.7, 0., 5.3]],
        16..=74 => [[3., 0., 0.], [0., 4.1, 0.], [0., 0., 5.3]],
        75..=142 => [[3., 0., 0.], [0., 3., 0.], [0., 0., 5.3]],
        143..=194 => [[3., 0., 0.], [-1.5, 1.5 * 3_f64.sqrt(), 0.], [0., 0., 5.3]],
        195..=230 => [[3., 0., 0.], [0., 3., 0.], [0., 0., 3.]],
        _ => panic!("invalid international number"),
    }
}

fn orbit(entry: &hall::Entry<'_>, seed: [i32; 3]) -> BTreeSet<[i32; 3]> {
    entry
        .operations()
        .iter()
        .map(|op| {
            std::array::from_fn(|i| {
                ((0..3).map(|j| op.rotation[i][j] * seed[j]).sum::<i32>()
                    + 1009 * op.translation_twelfths[i])
                    .rem_euclid(DENOMINATOR)
            })
        })
        .collect()
}

fn motif(ctx: &Ctx, entry: &hall::Entry<'_>) -> Crystal {
    let general = orbit(entry, [137 * 12, 271 * 12, 419 * 12]);
    assert_eq!(general.len(), entry.operations().len(), "general seed");
    let mut sites: Vec<_> = general
        .into_iter()
        .map(|p| Site {
            z: 1,
            fractional: p.map(|v| f64::from(v) / f64::from(DENOMINATOR)),
        })
        .collect();
    sites.extend(orbit(entry, [0; 3]).into_iter().map(|p| Site {
        z: 8,
        fractional: p.map(|v| f64::from(v) / f64::from(DENOMINATOR)),
    }));
    Crystal::new(
        ctx,
        Lattice::new(vectors(entry.metadata().international_number).map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn conventional_settings() -> conventional::crystal::Settings {
    conventional::crystal::Settings {
        basis: conventional::Settings {
            niggli: niggli::Settings {
                relative_tolerance: 1e-10,
                max_steps: 10_000,
            },
            max_plane_steps: 10_000,
        },
        site_tolerance: Length::bohr(1e-9),
        max_matching_steps: 100_000_000_000,
    }
}

fn assignment_settings() -> hall::crystal::Settings {
    hall::crystal::Settings {
        preferred_hall_index: None,
        origin: origin::Settings {
            fractional_tolerance: 1e-10,
            max_candidates: 2_000_000,
            max_pair_tests: 2_000_000_000,
        },
        points: wyckoff::site::Settings {
            fractional_tolerance: 1e-10,
            max_pair_tests: 100_000_000,
            max_projector_tests: 1_000_000,
        },
        cartesian_tolerance: Length::bohr(1e-9),
        max_validation_steps: 100_000_000_000,
        max_site_tests: 100_000_000,
        max_permutation_products: 100_000_000,
    }
}

fn check_type(
    ctx: &Ctx,
    entry: &hall::Entry<'_>,
    groups: &hall::Catalogue<'_>,
    positions: &wyckoff::Catalogue<'_>,
) {
    let number = entry.metadata().international_number;
    let c = motif(ctx, entry);
    let before = c.to_json(ctx).unwrap();
    let p = primitive::run(ctx, &c, Length::bohr(1e-7), SearchLimits::default())
        .unwrap_or_else(|e| panic!("type {number} primitive: {e:?}"));
    let translations = entry
        .operations()
        .iter()
        .filter(|op| op.rotation == Operation::IDENTITY.rotation)
        .count();
    assert_eq!(
        p.multiplicity() as usize,
        translations,
        "type {number}: maximal translations"
    );
    assert_eq!(
        p.symmetry().operations().len() * translations,
        entry.operations().len(),
        "type {number}: maximal group, not merely a valid supplied subgroup"
    );
    let converted = conventional::crystal::run(ctx, &p, conventional_settings())
        .unwrap_or_else(|e| panic!("type {number} conventional: {e:?}"));
    let result = hall::crystal::run(ctx, &converted, groups, positions, assignment_settings())
        .unwrap_or_else(|e| panic!("type {number} Hall: {e:?}"));
    assert_eq!(
        result.international_number(),
        number,
        "reference Hall {}",
        entry.metadata().hall_index
    );
    let order = groups
        .entry(result.selected().hall_index)
        .unwrap()
        .operations()
        .len();
    let orbits: BTreeSet<_> = result.sites().iter().map(|s| s.equivalent_site).collect();
    assert_eq!(orbits.len(), 2, "type {number}");
    for (i, (site, label)) in result
        .crystal()
        .sites()
        .iter()
        .zip(result.sites())
        .enumerate()
    {
        check_parameters(label);
        assert_eq!(
            Some((label.primitive_source, label.centering_coset)),
            converted.source(i)
        );
        if site.z == 1 {
            assert_eq!(
                usize::from(label.point.multiplicity),
                order,
                "type {number}"
            );
            assert_eq!(label.point.rank, 3, "type {number}");
            assert_eq!(label.point.stabilizer_order, 1, "type {number}");
        }
    }
    assert_eq!(c.to_json(ctx).unwrap(), before);
}

fn check_parameters(label: &hall::crystal::SiteLabel) {
    let p = &label.parameterization;
    assert_eq!(p.assignment(), &label.point);
    assert_eq!(p.parameters().len(), usize::from(label.point.rank));
    assert!(p.max_residual() <= 1e-10);
    for i in 0..3 {
        let f = p
            .parameters()
            .iter()
            .map(|u| f64::from(u.direction[i]) * u.value)
            .sum::<f64>()
            + f64::from(p.offset_twenty_fourths()[i]) / 24.;
        let d = f - label.point.representative[i];
        assert!((d - d.round()).abs() <= 1e-10);
    }
}

fn check_range(numbers: RangeInclusive<u16>) {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let positions = wyckoff::run(&ctx, &groups).unwrap();
    for number in numbers {
        let entry = groups
            .entries()
            .iter()
            .find(|e| e.metadata().international_number == number)
            .unwrap();
        check_type(&ctx, entry, &groups, &positions);
        assert_eq!(ctx.memory().used(), 0, "type {number}");
    }
}

#[test]
fn physical_triclinic_types() {
    check_range(1..=2);
}

#[test]
fn physical_monoclinic_types() {
    check_range(3..=15);
}

#[test]
fn physical_orthorhombic_types() {
    check_range(16..=74);
}

#[test]
fn physical_tetragonal_types() {
    check_range(75..=142);
}

#[test]
fn physical_trigonal_types() {
    check_range(143..=167);
}

#[test]
fn physical_hexagonal_types() {
    check_range(168..=194);
}

#[test]
fn physical_cubic_types() {
    check_range(195..=230);
}
