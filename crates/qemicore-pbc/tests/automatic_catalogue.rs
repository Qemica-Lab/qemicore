//! Perturbed-catalogue acceptance for the owned automatic-symmetry report.
//!
//! `Decision::Selected` names no space-group type: it carries a fitted donor, a
//! supplied-primitive geometry and operations in that primitive's basis. Every
//! such claim is therefore recomputed here from the document alone, and the type
//! is assigned by the separate detection chain that `hall_coverage` checks against
//! the pinned reference table for all 230 types. The cohort is every type whose
//! first reference setting has at most twelve operations, plus three named larger
//! settings. Nothing above 24 operations is exercised, and one explicit policy is
//! used throughout: this is not a statement about other ceilings or about speed.
//!
//! A selection is required well inside the bounds and far outside them. Near
//! the bound a typed non-selection is an accepted answer and a wrong selection
//! is not; that band has its own smaller cohort at the end of this file.
use qemicore_common::{
    ctx::Ctx,
    schema::automatic_symmetry::{self as wire, report as doc},
    units::Length,
};
use qemicore_pbc::{
    Crystal, Lattice, Site, conventional, hall, niggli, origin, primitive,
    spacegroup::SearchLimits, symmetry::automatic, wyckoff,
};
use std::{collections::BTreeSet, ops::RangeInclusive};

type Matrix = [[f64; 3]; 3];

const DENOMINATOR: i32 = 12 * 1009;
/// Largest reference-setting order admitted by rule.
const MAX_ORDER: usize = 12;
/// Larger settings added by name: P4/mmm, I23 and Pm-3.
const LARGER: [u16; 3] = [123, 197, 200];
/// Fixed generic direction of unit length for the single displaced site.
const OUTLIER_DIRECTION: [f64; 3] = [0.48, 0.6, 0.64];

/// Deterministic perturbation and the explicit policy bounds it is judged against.
#[derive(Clone, Copy)]
struct Level {
    /// Radius bounding every site's Cartesian displacement, in Bohr.
    noise: f64,
    /// Bound on the spectral norm of the symmetric cell strain.
    strain: f64,
    /// Additional Cartesian displacement of the first general site, in Bohr.
    outlier: f64,
    max_displacement: f64,
    max_strain: f64,
}

const EXACT: Level = Level {
    noise: 0.,
    strain: 0.,
    outlier: 0.,
    max_displacement: 1e-7,
    max_strain: 1e-7,
};
/// A quarter of each bound: the unperturbed motif is a witness well inside both.
const INSIDE: Level = Level {
    noise: 2.5e-4,
    strain: 2.5e-4,
    outlier: 0.,
    max_displacement: 1e-3,
    max_strain: 1e-3,
};
/// One general site moved by fifty displacement bounds. Its orbit is free, so
/// every non-identity reference operation would carry it onto an unmoved site.
/// Moving the orbit origin, or the symmetry element with its special sites,
/// absorbs only a few bounds of that. This is a constructed case, not a proof:
/// that no unrelated isometry fits the generic motif is what the test observes.
const OUTSIDE: Level = Level {
    outlier: 0.05,
    ..INSIDE
};
/// The exact motif with one general site moved by one and a half bounds. The
/// reference orbit of the point half-way along that move displaces every
/// general site by three quarters of a bound and nothing else, so the whole
/// reference group is inside both bounds.
const HALF_SHIFT: Level = Level {
    noise: 0.,
    strain: 0.,
    outlier: 1.5e-3,
    max_displacement: 1e-3,
    max_strain: 1e-3,
};
/// Three bounds on top of the inside noise: past the half-shift, yet close
/// enough that discovery can still propose the reference operations.
const BAND: Level = Level {
    outlier: 3e-3,
    ..INSIDE
};

fn vectors(number: u16) -> Matrix {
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

/// Exact rational motif of `hall_coverage`: a general H orbit, then O through the origin.
fn motif(entry: &hall::Entry<'_>) -> Vec<Site> {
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
    sites
}

/// SplitMix64, reduced to 32 uniform bits in [-1, 1].
struct Random(u64);

impl Random {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        f64::from(u32::try_from(z >> 32).unwrap()) / f64::from(u32::MAX) * 2. - 1.
    }
}

fn product(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn transpose(a: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

fn inverse(a: Matrix) -> Matrix {
    let minor = |i: usize, j: usize| {
        a[(i + 1) % 3][(j + 1) % 3] * a[(i + 2) % 3][(j + 2) % 3]
            - a[(i + 1) % 3][(j + 2) % 3] * a[(i + 2) % 3][(j + 1) % 3]
    };
    let determinant: f64 = (0..3).map(|j| a[0][j] * minor(0, j)).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| minor(j, i) / determinant))
}

/// Cartesian row vector of fractional coordinates in a row basis.
fn cartesian(fractional: [f64; 3], cell: Matrix) -> [f64; 3] {
    std::array::from_fn(|j| (0..3).map(|i| fractional[i] * cell[i][j]).sum())
}

fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Cyclic Jacobi eigenvalues of a symmetric matrix.
fn eigenvalues(mut a: Matrix) -> [f64; 3] {
    for _ in 0..64 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = 0.5 * (2. * a[p][q]).atan2(a[q][q] - a[p][p]);
            let mut rotation = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
            rotation[p][p] = theta.cos();
            rotation[q][q] = theta.cos();
            rotation[p][q] = theta.sin();
            rotation[q][p] = -theta.sin();
            a = product(transpose(rotation), product(a, rotation));
        }
    }
    std::array::from_fn(|i| a[i][i])
}

/// Minimum-image Cartesian length of a fractional difference.
fn separation(a: [f64; 3], b: [f64; 3], cell: Matrix) -> f64 {
    let wrapped = std::array::from_fn(|i| {
        let d = a[i] - b[i];
        d - d.round()
    });
    norm(cartesian(wrapped, cell))
}

fn bohr(m: [[Length; 3]; 3]) -> Matrix {
    m.map(|r| r.map(Length::as_bohr))
}

/// `repeat` copies of the motif along the first vector, then the level's perturbation.
///
/// Every site moves by a Cartesian vector inside a cube inscribed in the noise
/// ball, measured in the unstrained cell; the cell is then stretched by a
/// symmetric matrix whose nine entries are at most a third of the strain bound.
/// The unperturbed motif is therefore a symmetric structure within both radii.
fn source(ctx: &Ctx, entry: &hall::Entry<'_>, level: Level, repeat: u8) -> Crystal {
    let number = entry.metadata().international_number;
    let mut cell = vectors(number);
    cell[0] = cell[0].map(|v| v * f64::from(repeat));
    let to_fractional = inverse(cell);
    let mut random = Random(u64::from(number));
    let base = motif(entry);
    let mut sites = Vec::with_capacity(base.len() * usize::from(repeat));
    for image in 0..repeat {
        for site in &base {
            let mut shift: [f64; 3] =
                std::array::from_fn(|_| level.noise / 3_f64.sqrt() * random.unit());
            if sites.is_empty() {
                for (s, d) in shift.iter_mut().zip(OUTLIER_DIRECTION) {
                    *s += level.outlier * d;
                }
            }
            let delta = cartesian(shift, to_fractional);
            let mut fractional = site.fractional;
            fractional[0] = (fractional[0] + f64::from(image)) / f64::from(repeat);
            sites.push(Site {
                z: site.z,
                fractional: std::array::from_fn(|i| fractional[i] + delta[i]),
            });
        }
    }
    let e: [f64; 6] = std::array::from_fn(|_| level.strain / 3. * random.unit());
    let stretch = [
        [1. + e[0], e[3], e[4]],
        [e[3], 1. + e[1], e[5]],
        [e[4], e[5], 1. + e[2]],
    ];
    Crystal::new(
        ctx,
        Lattice::new(product(cell, stretch).map(|r| r.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

/// One explicit policy for the whole cohort; no ceiling is a default.
fn policy(level: Level) -> wire::Policy {
    let search = wire::ActionLimits {
        rotations: wire::RotationLimits {
            vector_trials: 1_000_000,
            rotation_trials: 1_000_000,
        },
        site_pairs: 1_000_000,
        image_trials: 10_000_000,
        bijection_trials: 10_000_000,
        actions: 128,
        extension_trials: 1_000_000,
        product_work: 100_000_000,
        groups: 256,
    };
    wire::Policy {
        max_principal_strain: level.max_strain,
        max_site_displacement_bohr: Length::bohr(level.max_displacement),
        validation_tolerance_bohr: Length::bohr(1e-9),
        translations: wire::TranslationLimits {
            site_pairs: search.site_pairs,
            image_trials: search.image_trials,
            bijection_trials: search.bijection_trials,
            actions: search.actions,
            extension_trials: search.extension_trials,
            product_work: search.product_work,
            groups: search.groups,
        },
        frames: wire::FrameLimits {
            max_groups: 8,
            max_products: 10_000_000,
        },
        searches: wire::SearchLimits {
            max_frames: 8,
            search,
        },
        fitting: wire::FittingLimits {
            max_frames: 8,
            max_groups: 512,
            iterations_per_group: 2000,
            max_iterations: 1_000_000,
            max_products: 100_000_000,
            max_pair_tests: 1_000_000,
            max_rows: 1_000_000,
            max_reductions: 1_000_000,
            projector: wire::ProjectorLimits {
                max_coordinates: 200,
                max_rank: 200,
            },
        },
        cross_validation: wire::CrossLimits {
            max_frames: 8,
            max_groups: 512,
            max_donors: 512,
            max_checks: 100_000,
            max_products: 100_000_000,
            max_pair_tests: 1_000_000,
        },
        selection: selection_policy(),
    }
}

fn selection_policy() -> wire::SelectionLimits {
    wire::SelectionLimits {
        max_frames: 8,
        max_groups: 512,
        max_products: 100_000_000,
        max_pair_tests: 1_000_000,
        max_comparisons: 100_000,
        per_comparison: wire::ContainmentLimits {
            max_rotation_tests: 100_000,
            max_cosets: 10_000,
            max_coset_pair_tests: 1_000_000,
            max_expanded_operations: 10_000,
            origin: wire::OriginLimits {
                max_source_operations: 384,
                max_target_operations: 10_000,
                max_candidates: 100_000,
                max_pair_tests: 1_000_000,
            },
        },
    }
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
        site_tolerance: Length::bohr(1e-7),
        max_matching_steps: 100_000_000_000,
    }
}

fn assignment_settings() -> hall::crystal::Settings {
    hall::crystal::Settings {
        preferred_hall_index: None,
        origin: origin::Settings {
            fractional_tolerance: 1e-8,
            max_candidates: 2_000_000,
            max_pair_tests: 2_000_000_000,
        },
        points: wyckoff::site::Settings {
            fractional_tolerance: 1e-8,
            max_pair_tests: 100_000_000,
            max_projector_tests: 1_000_000,
        },
        cartesian_tolerance: Length::bohr(1e-7),
        max_validation_steps: 100_000_000_000,
        max_site_tests: 100_000_000,
        max_permutation_products: 100_000_000,
    }
}

/// The donor stays inside both policy bounds, recomputed from the two geometries.
fn check_bounds(source: &Crystal, level: Level, witness: &doc::Selected, label: &str) {
    let fitted = &witness.fitted_source;
    assert_eq!(fitted.periodic, [true; 3], "{label}");
    assert_eq!(fitted.sites.len(), source.sites().len(), "{label}");
    assert_eq!(
        witness.fractional_corrections.len(),
        source.sites().len(),
        "{label}"
    );
    let cell = bohr(fitted.vectors_bohr);
    let mut displacement = 0_f64;
    for ((old, new), correction) in source
        .sites()
        .iter()
        .zip(&fitted.sites)
        .zip(&witness.fractional_corrections)
    {
        assert_eq!(old.z, new.z, "{label}: ordered species");
        let delta: [f64; 3] = std::array::from_fn(|i| new.fractional[i] - old.fractional[i]);
        for (a, b) in delta.iter().zip(correction) {
            assert!((a - b).abs() <= 1e-14, "{label}: stored correction");
        }
        displacement = displacement.max(norm(cartesian(delta, cell)));
    }
    assert!(
        displacement <= level.max_displacement + 1e-12,
        "{label}: displacement {displacement}"
    );
    let reported = witness.diagnostics.max_site_displacement_bohr.as_bohr();
    assert!((displacement - reported).abs() <= 1e-12, "{label}");
    // Principal stretches from the Cauchy-Green tensor, so a hidden rigid
    // rotation of the fitted cell could not lower the recomputed strain.
    let gradient = product(inverse(source.lattice().vectors_bohr()), cell);
    let strain = eigenvalues(product(gradient, transpose(gradient)))
        .iter()
        .fold(0_f64, |s, v| s.max((v.sqrt() - 1.).abs()));
    assert!(
        strain <= level.max_strain + 1e-12,
        "{label}: strain {strain}"
    );
    assert!(
        (strain - witness.diagnostics.principal_strain).abs() <= 1e-10,
        "{label}"
    );
}

/// Every original observation reaches its supplied-primitive site and image.
fn check_transport(witness: &doc::Selected, label: &str) {
    let fitted = &witness.fitted_source;
    let primitive = &witness.supplied_primitive;
    let basis = witness.frame.basis;
    let fitted_cell = bohr(fitted.vectors_bohr);
    let primitive_cell = bohr(primitive.vectors_bohr);
    let scale = f64::from(basis.multiplicity);
    let numerator = basis.numerator.map(|r| r.map(|v| v as f64 / scale));
    for (actual, expected) in primitive_cell
        .iter()
        .flatten()
        .zip(product(numerator, fitted_cell).iter().flatten())
    {
        assert!(
            (actual - expected).abs() <= 1e-9,
            "{label}: primitive basis"
        );
    }
    let n = fitted.sites.len();
    assert_eq!(witness.frame.mapping.len(), n, "{label}");
    assert_eq!(witness.frame.images.len(), n, "{label}");
    assert_eq!(
        primitive.sites.len() * basis.multiplicity as usize,
        n,
        "{label}"
    );
    for (site, &representative) in witness.frame.representatives.iter().enumerate() {
        let representative = usize::try_from(representative).unwrap();
        assert_eq!(
            usize::try_from(witness.frame.mapping[representative]).unwrap(),
            site,
            "{label}"
        );
    }
    for ((original, &target), image) in fitted
        .sites
        .iter()
        .zip(&witness.frame.mapping)
        .zip(&witness.frame.images)
    {
        let target = &primitive.sites[usize::try_from(target).unwrap()];
        assert_eq!(target.z, original.z, "{label}: transported species");
        let lifted = std::array::from_fn(|i| target.fractional[i] + image[i] as f64);
        let a = cartesian(lifted, primitive_cell);
        let b = cartesian(original.fractional, fitted_cell);
        let residual = norm(std::array::from_fn(|i| a[i] - b[i]));
        assert!(residual <= 1e-8, "{label}: transport residual {residual}");
    }
}

/// Each selected operation is a distinct isometry permuting the selected geometry.
fn check_operations(witness: &doc::Selected, label: &str) {
    let cell = bohr(witness.supplied_primitive.vectors_bohr);
    let metric = product(cell, transpose(cell));
    let sites = &witness.supplied_primitive.sites;
    for (index, op) in witness.operations.iter().enumerate() {
        let rotation = op.rotation.map(|r| r.map(f64::from));
        let moved = product(transpose(rotation), product(metric, rotation));
        for (a, b) in moved.iter().flatten().zip(metric.iter().flatten()) {
            assert!((a - b).abs() <= 1e-7, "{label}: operation {index} metric");
        }
        let mut used = vec![false; sites.len()];
        for site in sites {
            let image: [f64; 3] = std::array::from_fn(|i| {
                (0..3)
                    .map(|j| rotation[i][j] * site.fractional[j])
                    .sum::<f64>()
                    + op.translation[i]
            });
            let target = sites
                .iter()
                .position(|s| s.z == site.z && separation(image, s.fractional, cell) <= 1e-8)
                .unwrap_or_else(|| panic!("{label}: operation {index} leaves the geometry"));
            assert!(
                !std::mem::replace(&mut used[target], true),
                "{label}: operation {index} is not a permutation"
            );
        }
        for earlier in &witness.operations[..index] {
            assert!(
                earlier.rotation != op.rotation
                    || separation(earlier.translation, op.translation, cell) > 1e-6,
                "{label}: repeated operation {index}"
            );
        }
    }
}

struct Tables<'ctx> {
    groups: hall::Catalogue<'ctx>,
    positions: wyckoff::Catalogue<'ctx>,
}

/// Independent type of the selected geometry, and completeness of its operations.
///
/// `number` is absent only for a selection that is neither the whole reference
/// group nor P1, whose type the reference table does not predict.
fn check_type(
    ctx: &Ctx,
    tables: &Tables<'_>,
    witness: &doc::Selected,
    number: Option<u16>,
    label: &str,
) {
    let geometry = &witness.supplied_primitive;
    let selected = Crystal::new(
        ctx,
        Lattice::new(geometry.vectors_bohr).unwrap(),
        geometry.periodic,
        geometry
            .sites
            .iter()
            .map(|s| Site {
                z: s.z,
                fractional: s.fractional,
            })
            .collect(),
    )
    .unwrap();
    assert_eq!(
        selected.content_hash(ctx).unwrap().to_hex(),
        geometry.crystal_hash,
        "{label}"
    );
    assert_eq!(
        witness.operation_geometry_hash, geometry.crystal_hash,
        "{label}"
    );
    assert_eq!(
        witness.operation_basis,
        doc::OperationBasis::SelectedSuppliedPrimitive
    );
    let reduced = primitive::run(ctx, &selected, Length::bohr(1e-7), SearchLimits::default())
        .unwrap_or_else(|e| panic!("{label} primitive: {e:?}"));
    assert_eq!(
        reduced.symmetry().operations().len() * reduced.multiplicity() as usize,
        witness.operations.len(),
        "{label}: the operations are the whole group of the selected geometry"
    );
    let converted = conventional::crystal::run(ctx, &reduced, conventional_settings())
        .unwrap_or_else(|e| panic!("{label} conventional: {e:?}"));
    let assigned = hall::crystal::run(
        ctx,
        &converted,
        &tables.groups,
        &tables.positions,
        assignment_settings(),
    )
    .unwrap_or_else(|e| panic!("{label} Hall: {e:?}"));
    if let Some(number) = number {
        assert_eq!(assigned.international_number(), number, "{label}");
    }
}

/// A selection whose every claim has been recomputed.
struct Checked {
    /// Operations per supplied cell: selected operations times frame multiplicity.
    order: usize,
    /// Translation order of the selected frame.
    multiplicity: u32,
}

/// Run one perturbed source and recompute whatever it selects.
///
/// A typed non-selection is returned by name. Whether it is acceptable is the
/// caller's decision; `NoCandidates` never is, because the identity is faithful.
fn decide(
    ctx: &Ctx,
    tables: &Tables<'_>,
    entry: &hall::Entry<'_>,
    level: Level,
    repeat: u8,
) -> Result<Checked, String> {
    let number = entry.metadata().international_number;
    let label = format!(
        "type {number} x{repeat} noise {} outlier {}",
        level.noise, level.outlier
    );
    let held = ctx.memory().used();
    let original = source(ctx, entry, level, repeat);
    let before = original.to_json(ctx).unwrap();
    let spec = wire::Spec {
        workspace_bytes: 1 << 30,
        policy: policy(level),
    };
    let report =
        automatic::run_report(ctx, &original, &spec).unwrap_or_else(|e| panic!("{label}: {e:?}"));
    let document = report.document();
    assert_eq!(
        document.source_crystal_hash,
        original.content_hash(ctx).unwrap().to_hex(),
        "{label}"
    );
    let outcome = match &document.decision {
        doc::Decision::Selected { witness } => {
            let multiplicity = witness.frame.basis.multiplicity;
            let order = witness.operations.len() * multiplicity as usize;
            let whole = entry.operations().len() * usize::from(repeat);
            // Only the whole reference group and P1 have a tabulated type.
            let expected = if order == whole {
                Some(number)
            } else if order == 1 {
                Some(1)
            } else {
                None
            };
            check_bounds(&original, level, witness, &label);
            check_transport(witness, &label);
            check_operations(witness, &label);
            check_type(ctx, tables, witness, expected, &label);
            Ok(Checked {
                order,
                multiplicity,
            })
        }
        doc::Decision::NoCandidates => panic!("{label}: no faithful candidate"),
        other => Err(format!("{label}: {other:?}")),
    };
    drop(report);
    assert_eq!(ctx.memory().used(), held, "{label}");
    assert_eq!(original.to_json(ctx).unwrap(), before, "{label}");
    outcome
}

/// Run one source that must select, and return the selected frame's translation order.
fn check_case(
    ctx: &Ctx,
    tables: &Tables<'_>,
    entry: &hall::Entry<'_>,
    level: Level,
    repeat: u8,
) -> u32 {
    let checked = decide(ctx, tables, entry, level, repeat).unwrap_or_else(|e| panic!("{e}"));
    // Far above the bound only the identity survives, and in a repeated cell
    // not even the repeat translation: the answer is P1, never the reference
    // type and never one of its nontrivial subgroups.
    let expected = if level.outlier > 0. {
        1
    } else {
        entry.operations().len() * usize::from(repeat)
    };
    assert_eq!(
        checked.order,
        expected,
        "type {} x{repeat} outlier {}: operations per original cell",
        entry.metadata().international_number,
        level.outlier
    );
    checked.multiplicity
}

fn first<'a>(tables: &'a Tables<'_>, number: u16) -> &'a hall::Entry<'static> {
    tables
        .groups
        .entries()
        .iter()
        .find(|e| e.metadata().international_number == number)
        .unwrap()
}

fn check_range(numbers: RangeInclusive<u16>, types: usize) {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let positions = wyckoff::run(&ctx, &groups).unwrap();
    let tables = Tables { groups, positions };
    let mut checked = 0;
    for number in numbers {
        let entry = first(&tables, number);
        if entry.operations().len() > MAX_ORDER && !LARGER.contains(&number) {
            continue;
        }
        for level in [EXACT, INSIDE, OUTSIDE] {
            check_case(&ctx, &tables, entry, level, 1);
        }
        checked += 1;
    }
    assert_eq!(checked, types, "the cohort must not shrink silently");
}

#[test]
fn perturbed_triclinic_types() {
    check_range(1..=2, 2);
}

#[test]
fn perturbed_monoclinic_types() {
    check_range(3..=15, 13);
}

#[test]
fn perturbed_orthorhombic_types() {
    check_range(16..=74, 44);
}

#[test]
fn perturbed_tetragonal_types() {
    check_range(75..=142, 37);
}

#[test]
fn perturbed_trigonal_types() {
    check_range(143..=167, 19);
}

#[test]
fn perturbed_hexagonal_types() {
    check_range(168..=194, 23);
}

#[test]
fn perturbed_cubic_types() {
    check_range(195..=230, 4);
}

#[test]
fn doubled_cells_recover_the_reference_type_through_a_translation_frame() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let positions = wyckoff::run(&ctx, &groups).unwrap();
    let tables = Tables { groups, positions };
    for number in [5, 19, 75, 81, 143, 168, 195] {
        let entry = first(&tables, number);
        let multiplicity = check_case(&ctx, &tables, entry, INSIDE, 2);
        // A rotation exchanging the doubled vector with another is not integral
        // in the doubled cell, so from the tetragonal system on the complete
        // group exists only in the halved frame. Below that the representative
        // frame is a selection policy and is left unpinned.
        if number >= 75 {
            assert_eq!(multiplicity, 2, "type {number}");
        }
        assert_eq!(check_case(&ctx, &tables, entry, OUTSIDE, 2), 1);
    }
}

#[test]
fn perturbed_centred_report_is_identical_at_one_two_and_eight_threads() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let entry = groups
        .entries()
        .iter()
        .find(|e| e.metadata().international_number == 146)
        .unwrap();
    let original = source(&ctx, entry, INSIDE, 1);
    let spec = wire::Spec {
        workspace_bytes: 1 << 30,
        policy: policy(INSIDE),
    };
    let mut expected = None;
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let report = automatic::run_report(&ctx, &original, &spec).unwrap();
                (report.to_json().unwrap(), report.content_hash().unwrap())
            });
        if let Some(expected) = &expected {
            assert_eq!(&actual, expected);
        } else {
            expected = Some(actual);
        }
    }
}

#[test]
fn near_the_bound_a_source_selects_the_whole_group_or_nothing_lower() {
    let ctx = Ctx::new();
    let groups = hall::run(&ctx).unwrap();
    let positions = wyckoff::run(&ctx, &groups).unwrap();
    let tables = Tables { groups, positions };
    for number in [2, 4, 14, 19, 75, 143, 146, 168, 195] {
        let entry = first(&tables, number);
        let whole = entry.operations().len();
        // The whole group is inside the bounds, so P1 or a proper subgroup
        // would be a wrong answer. The fit claims no nearest geometry and may
        // fail to reach the witness: that is a non-selection, accepted here
        // except for a two-site orbit, whose centroid is already the half-shift.
        match decide(&ctx, &tables, entry, HALF_SHIFT, 1) {
            Ok(checked) => assert_eq!(checked.order, whole, "type {number}: half-shift"),
            Err(unselected) => assert!(whole > 2, "{unselected}"),
        }
        // Past the half-shift no expectation is tabulated. Whatever is selected
        // has been recomputed in full by `decide`; a selection must still be a
        // subgroup order of the reference, and a non-selection is accepted.
        if let Ok(checked) = decide(&ctx, &tables, entry, BAND, 1) {
            assert_eq!(whole % checked.order, 0, "type {number}: band");
        }
    }
}
