use super::*;
use qemicore_common::ctx::{Progress, ProgressSink};
use qemicore_mol::{Atom, Molecule, Point};
use std::sync::Arc;

fn controls() -> Settings {
    Settings {
        max_action_applications: 1_000_000,
    }
}
fn symmetry_controls() -> proper_symmetry::Settings {
    proper_symmetry::Settings {
        rms_tolerance_bohr: 1e-7,
        max_search_nodes: 1_000_000,
        max_group_order: 64,
        max_group_products: 4096,
    }
}
fn molecule(sites: &[(u32, [f64; 3])]) -> Molecule {
    let electrons: u32 = sites.iter().map(|s| s.0).sum();
    Molecule::new(
        sites
            .iter()
            .map(|&(z, p)| Atom {
                z,
                position: Point::bohr(p[0], p[1], p[2]),
            })
            .collect(),
        0,
        1 + electrons % 2,
    )
    .unwrap()
}
fn hydrogen() -> Molecule {
    molecule(&[(1, [0., 0., -1.]), (1, [0., 0., 1.])])
}
fn tetrahedron(z: u32) -> Molecule {
    molecule(&[
        (z, [1., 1., 1.]),
        (z, [1., -1., -1.]),
        (z, [-1., 1., -1.]),
        (z, [-1., -1., 1.]),
    ])
}
fn sources(mol: &Molecule) -> (Group, Mixture) {
    let group = proper_symmetry::run(&Ctx::new(), mol, symmetry_controls()).unwrap();
    let elements: Vec<_> = mol.atoms.iter().map(|a| a.z).collect();
    let source = mixture::run(&Ctx::new(), &elements, mixture::MAX_ISOTOPOLOGUES).unwrap();
    (group, source)
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 3e-15 * b.abs().max(1e-300),
        "{a:e} != {b:e}"
    );
}

// Independent pull-back action (rather than the implementation's forward
// scatter), checking every retained map and stabilizer against isotope labels.
fn image(numbers: &[u16], operation: &[usize]) -> Vec<u16> {
    (0..numbers.len())
        .map(|j| numbers[operation.iter().position(|&target| target == j).unwrap()])
        .collect()
}
fn check_evidence(partition: &Partition<'_>) {
    let mixture = partition.mixture();
    let operations = partition.group().operations();
    let mut coverage = vec![false; mixture.isotopologues().len()];
    for (orbit_index, orbit) in partition.orbits().iter().enumerate() {
        assert_eq!(orbit.representative, orbit.members[0]);
        assert!(orbit.members.windows(2).all(|w| w[0] < w[1]));
        let rep = &mixture.isotopologues()[orbit.representative].mass_numbers;
        let mut probabilities = Vec::new();
        for &member in &orbit.members {
            assert!(!coverage[member]);
            coverage[member] = true;
            let record = &partition.assignments()[member];
            assert_eq!(record.orbit, orbit_index);
            let numbers = &mixture.isotopologues()[member].mass_numbers;
            let all_images: Vec<_> = operations
                .iter()
                .map(|op| image(numbers, &op.permutation))
                .collect();
            assert_eq!(all_images.iter().min().unwrap(), rep);
            assert_eq!(&all_images[record.operation_to_representative], rep);
            assert_eq!(
                all_images.iter().position(|a| a == rep).unwrap(),
                record.operation_to_representative
            );
            let expected_stabilizers: Vec<_> = all_images
                .iter()
                .enumerate()
                .filter(|(_, a)| *a == numbers)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(record.stabilizer_operations, expected_stabilizers);
            assert_eq!(
                record.stabilizer_operations.len() * orbit.members.len(),
                operations.len()
            );
            let mut targets = all_images;
            targets.sort();
            targets.dedup();
            let expected: Vec<_> = orbit
                .members
                .iter()
                .map(|&i| mixture.isotopologues()[i].mass_numbers.clone())
                .collect();
            assert_eq!(targets, expected);
            probabilities.push(mixture.isotopologues()[member].probability);
        }
        assert_eq!(
            orbit.probability.to_bits(),
            reduce::sum(&probabilities).to_bits()
        );
    }
    assert!(coverage.into_iter().all(|b| b));
    assert_eq!(partition.assignments().len(), mixture.isotopologues().len());
    let weights: Vec<_> = partition.orbits().iter().map(|o| o.probability).collect();
    assert_eq!(
        partition.total_probability().to_bits(),
        reduce::sum(&weights).to_bits()
    );
    assert_eq!(
        partition.probability_sum_difference().to_bits(),
        (partition.total_probability() - mixture.total_probability()).to_bits()
    );
    close(partition.total_probability(), mixture.total_probability());
}

#[test]
fn hydrogen_has_three_orbits_with_explicit_hd_dh_mapping_and_binomial_weights() {
    let (group, mixture) = sources(&hydrogen());
    let original = mixture.isotopologues().to_vec();
    let partition = run(&Ctx::new(), &group, &mixture, controls()).unwrap();
    assert!(std::ptr::eq(partition.group(), &raw const group));
    assert!(std::ptr::eq(partition.mixture(), &raw const mixture));
    assert_eq!(partition.settings(), controls());
    assert_eq!(partition.quote().action_applications, 8);
    assert_eq!(
        partition
            .orbits()
            .iter()
            .map(|o| o.members.clone())
            .collect::<Vec<_>>(),
        [vec![0], vec![1, 2], vec![3]]
    );
    let p = 99.9855_f64 / 100.;
    let q = 0.0145_f64 / 100.;
    for (orbit, expected) in partition.orbits().iter().zip([p * p, 2. * p * q, q * q]) {
        close(orbit.probability, expected);
    }
    assert_eq!(partition.assignments()[2].operation_to_representative, 1);
    assert_eq!(
        partition
            .assignments()
            .iter()
            .map(|a| a.stabilizer_operations.len())
            .collect::<Vec<_>>(),
        [2, 1, 1, 2]
    );
    check_evidence(&partition);
    assert_eq!(mixture.isotopologues(), original);
}

#[test]
fn water_retains_all_twelve_assignments_in_nine_source_weighted_orbits() {
    let mol = molecule(&[(8, [0., 0., 0.]), (1, [1., 1., 0.]), (1, [-1., 1., 0.])]);
    let (group, mixture) = sources(&mol);
    let partition = run(&Ctx::new(), &group, &mixture, controls()).unwrap();
    assert_eq!(partition.orbits().len(), 9);
    assert_eq!(partition.assignments().len(), 12);
    let p = 99.9855_f64 / 100.;
    let q = 0.0145_f64 / 100.;
    let oxygen = &mixture.distributions()[1];
    assert_ne!(oxygen.source_sum_percent.to_bits(), 100_f64.to_bits());
    for (oi, choice) in oxygen.choices.iter().enumerate() {
        let o = choice.abundance.percent / oxygen.source_sum_percent;
        for (j, probability) in [o * p * p, 2. * o * p * q, o * q * q]
            .into_iter()
            .enumerate()
        {
            close(partition.orbits()[3 * oi + j].probability, probability);
        }
    }
    check_evidence(&partition);
}

#[test]
fn methane_orbits_match_independent_binomial_counts_and_actual_stabilizers() {
    let mut mol = tetrahedron(1);
    mol.atoms.insert(
        0,
        Atom {
            z: 6,
            position: Point::bohr(0., 0., 0.),
        },
    );
    let (group, mixture) = sources(&mol);
    assert_eq!(group.operations().len(), 12);
    let partition = run(&Ctx::new(), &group, &mixture, controls()).unwrap();
    assert_eq!(partition.orbits().len(), 10);
    let p = 99.9855_f64 / 100.;
    let q = 0.0145_f64 / 100.;
    for orbit in partition.orbits() {
        let member = &mixture.isotopologues()[orbit.representative];
        let heavy = member.mass_numbers[1..].iter().filter(|&&a| a == 2).count();
        let count = [1, 4, 6, 4, 1][heavy];
        assert_eq!(orbit.members.len(), count);
        assert_eq!(
            partition.assignments()[orbit.representative]
                .stabilizer_operations
                .len(),
            [12, 3, 2, 3, 12][heavy]
        );
        let carbon = if member.mass_numbers[0] == 12 {
            98.94 / 100.
        } else {
            1.06 / 100.
        };
        let product = [
            p * p * p * p,
            p * p * p * q,
            p * p * q * q,
            p * q * q * q,
            q * q * q * q,
        ][heavy];
        close(orbit.probability, carbon * count as f64 * product);
    }
    check_evidence(&partition);
}

#[test]
fn four_isotope_tetrahedron_keeps_two_chiral_orbits_not_an_improper_merge() {
    // Synthetic sulfur sites exercise all four embedded isotope labels. This is
    // a group-action fixture, not an S4 molecule or physical-spectrum assertion.
    let (group, mixture) = sources(&tetrahedron(16));
    assert_eq!(group.operations().len(), 12);
    let partition = run(&Ctx::new(), &group, &mixture, controls()).unwrap();
    // Burnside: identity fixes 4^4; eight 3-cycles and three double swaps
    // each fix 4^2 colourings. The full improper S4 would yield only 35.
    assert_eq!(partition.orbits().len(), (256 + 8 * 16 + 3 * 16) / 12);
    let chiral: Vec<_> = partition
        .orbits()
        .iter()
        .filter(|o| {
            let numbers = &mixture.isotopologues()[o.representative].mass_numbers;
            (0..4).all(|i| (0..i).all(|j| numbers[i] != numbers[j]))
        })
        .collect();
    assert_eq!(chiral.len(), 2);
    let product = mixture.distributions()[0]
        .choices
        .iter()
        .map(|c| c.probability)
        .product::<f64>();
    for orbit in &chiral {
        assert_eq!(orbit.members.len(), 12);
        close(orbit.probability, 12. * product);
        assert_eq!(
            partition.assignments()[orbit.representative].stabilizer_operations,
            [0]
        );
    }
    let reflected = image(
        &mixture.isotopologues()[chiral[0].representative].mass_numbers,
        &[1, 0, 2, 3],
    );
    let target = mixture
        .isotopologues()
        .iter()
        .position(|a| a.mass_numbers == reflected)
        .unwrap();
    assert!(chiral[1].members.contains(&target));
    check_evidence(&partition);
}

#[test]
fn atomic_and_monoisotopic_limits_keep_exact_source_probabilities() {
    for mol in [molecule(&[(1, [0., 0., 0.])]), tetrahedron(15)] {
        let (group, mixture) = sources(&mol);
        let partition = run(&Ctx::new(), &group, &mixture, controls()).unwrap();
        assert_eq!(partition.orbits().len(), mixture.isotopologues().len());
        for (orbit, source) in partition.orbits().iter().zip(mixture.isotopologues()) {
            assert_eq!(orbit.members.len(), 1);
            assert_eq!(orbit.probability.to_bits(), source.probability.to_bits());
            assert_eq!(
                partition.assignments()[orbit.representative]
                    .stabilizer_operations
                    .len(),
                group.operations().len()
            );
        }
        check_evidence(&partition);
    }
}

#[test]
fn shape_quotes_correspondence_and_exact_action_ceiling_fail_before_allocation() {
    let (group, mixture) = sources(&hydrogen());
    let exact = Settings {
        max_action_applications: 8,
    };
    let q = quote(&group, &mixture, exact).unwrap();
    assert_eq!(q, quote_request(&[1, 1], 4, 2, exact).unwrap());
    assert_eq!(
        run(&Ctx::new(), &group, &mixture, exact).unwrap().quote(),
        q
    );
    let ctx = Ctx::new();
    assert_eq!(
        run(
            &ctx,
            &group,
            &mixture,
            Settings {
                max_action_applications: 7
            }
        )
        .unwrap_err()
        .code(),
        "TARGET_UNREACHABLE"
    );
    assert_eq!(
        run(
            &ctx,
            &group,
            &mixture,
            Settings {
                max_action_applications: 0
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    for elements in [&[1][..], &[1, 2][..], &[2, 1][..]] {
        let mismatch = mixture::run(&Ctx::new(), elements, 4).unwrap();
        assert_eq!(
            run(&ctx, &group, &mismatch, exact).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for g in [0, proper_symmetry::MAX_GROUP_ORDER + 1] {
        assert!(quote_request(&[1, 1], 4, g, controls()).is_err());
    }
    assert!(quote_request(&[19], 4, 1, controls()).is_err());
    assert!(quote_request(&[1, 1], 3, 2, controls()).is_err());
    assert!(quote_request(&[1, 1], 4, 3, exact).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_retained_and_shared_parent_memory_are_accounted() {
    let (group, mixture) = sources(&hydrogen());
    let bytes = quote(&group, &mixture, controls()).unwrap().required_bytes;
    let ctx = Ctx::new().with_memory_limit(bytes);
    let result = run(&ctx, &group, &mixture, controls()).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    assert_eq!(
        run(&ctx, &group, &mixture, controls()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(result);
    assert_eq!(ctx.memory().used(), 0);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        run(&ctx, &group, &mixture, controls()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(occupied);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        run(&short, &group, &mixture, controls())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let group_bytes = group.quote().required_bytes;
    let mixture_bytes = mixture.quote().bytes;
    let shared = Ctx::new().with_memory_limit(bytes + group_bytes + mixture_bytes);
    let group = proper_symmetry::run(&shared, &hydrogen(), symmetry_controls()).unwrap();
    let mixture = mixture::run(&shared, &[1, 1], 4).unwrap();
    let result = run(&shared, &group, &mixture, controls()).unwrap();
    assert_eq!(shared.memory().used(), bytes + group_bytes + mixture_bytes);
    drop(result);
    assert_eq!(shared.memory().used(), group_bytes + mixture_bytes);
    drop(mixture);
    assert_eq!(shared.memory().used(), group_bytes);
    drop(group);
    assert_eq!(shared.memory().used(), 0);
}

struct CancelAt {
    ctx: Ctx,
    suffix: &'static str,
    index: u64,
}
impl ProgressSink for CancelAt {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.suffix) && p.iteration == Some(self.index) {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[test]
fn cancellation_during_action_rows_weights_and_return_releases_only_added_quota() {
    let (group, mixture) = sources(&hydrogen());
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        run(&ctx, &group, &mixture, controls()).unwrap_err().code(),
        "CANCELLED"
    );
    for (suffix, index) in [
        ("isotope-species", 0),
        ("action", 0),
        ("isotope-species", 2),
        ("orbit-weights", 1),
        ("isotope-species", 4),
    ] {
        let ctx = Ctx::new();
        let sink = Arc::new(CancelAt {
            ctx: ctx.clone(),
            suffix,
            index,
        });
        let ctx = ctx.with_progress(sink);
        assert_eq!(
            run(&ctx, &group, &mixture, controls()).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(group.operations().len(), 2);
    assert_eq!(mixture.isotopologues().len(), 4);

    // Cancel inside an operation block after earlier assignments have already
    // been retained, with both parents charged to the very same root budget.
    let ctx = Ctx::new();
    let group = proper_symmetry::run(&ctx, &tetrahedron(16), symmetry_controls()).unwrap();
    let mixture = mixture::run(&ctx, &[16; 4], 256).unwrap();
    let parent_bytes = group.quote().required_bytes + mixture.quote().bytes;
    assert_eq!(ctx.memory().used(), parent_bytes);
    let sink = Arc::new(CancelAt {
        ctx: ctx.clone(),
        suffix: "action",
        index: 1024,
    });
    let ctx = ctx.with_progress(sink);
    assert_eq!(
        run(&ctx, &group, &mixture, controls()).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), parent_bytes);
    drop(mixture);
    drop(group);
    assert_eq!(ctx.memory().used(), 0);
}

type OrbitSignature = (Vec<Vec<u16>>, u64, Vec<usize>);
fn signatures(partition: &Partition<'_>, order: &[usize]) -> Vec<OrbitSignature> {
    let mut signatures: Vec<_> = partition
        .orbits()
        .iter()
        .map(|orbit| {
            let mut labels: Vec<_> = orbit
                .members
                .iter()
                .map(|&member| {
                    let numbers = &partition.mixture().isotopologues()[member].mass_numbers;
                    let mut original = vec![0; order.len()];
                    for (i, &old) in order.iter().enumerate() {
                        original[old] = numbers[i];
                    }
                    original
                })
                .collect();
            labels.sort();
            let stabilizers: Vec<_> = orbit
                .members
                .iter()
                .map(|&member| partition.assignments()[member].stabilizer_operations.len())
                .collect();
            (labels, orbit.probability.to_bits(), stabilizers)
        })
        .collect();
    signatures.sort();
    signatures
}

#[test]
fn frame_site_permutation_and_one_two_eight_workers_preserve_full_partition() {
    let mol = tetrahedron(16);
    let (group, mixture) = sources(&mol);
    let reference = run(&Ctx::new(), &group, &mixture, controls()).unwrap();
    let order = [2, 0, 3, 1];
    let sites: Vec<_> = order
        .iter()
        .map(|&old| {
            let a = &mol.atoms[old];
            let p = a.position;
            (
                a.z,
                [
                    0.6 * p.x - 0.8 * p.y + 3.,
                    0.8 * p.x + 0.6 * p.y - 7.,
                    p.z + 4.,
                ],
            )
        })
        .collect();
    let (moved_group, moved_mixture) = sources(&molecule(&sites));
    let transformed = run(&Ctx::new(), &moved_group, &moved_mixture, controls()).unwrap();
    assert_eq!(
        signatures(&reference, &[0, 1, 2, 3]),
        signatures(&transformed, &order)
    );
    check_evidence(&transformed);
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| run(&Ctx::new(), &group, &mixture, controls()).unwrap()))
                .collect();
            for handle in handles {
                let actual = handle.join().unwrap();
                assert_eq!(actual.assignments(), reference.assignments());
                assert_eq!(actual.orbits(), reference.orbits());
                assert_eq!(
                    actual.total_probability().to_bits(),
                    reference.total_probability().to_bits()
                );
                assert_eq!(actual.quote(), reference.quote());
            }
        });
    }
}

#[test]
fn maximum_atom_and_assignment_domains_keep_the_rarest_members() {
    for (z, count) in [(4, 128), (1, 16)] {
        // Nonuniform collinear spacing leaves only identity, and avoids an
        // unrelated large symmetry search in this complete-assignment test.
        let sites: Vec<_> = (0..count)
            .map(|i| (z, [f64::from(i * i) / 16384., 0., 0.]))
            .collect();
        let (group, mixture) = sources(&molecule(&sites));
        assert_eq!(group.operations().len(), 1);
        let bytes = quote(&group, &mixture, controls()).unwrap().required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let partition = run(&ctx, &group, &mixture, controls()).unwrap();
        let k = if z == 4 { 1 } else { 65536 };
        assert_eq!(partition.orbits().len(), k);
        assert_eq!(partition.quote().action_applications, k as u64);
        for (i, orbit) in partition.orbits().iter().enumerate() {
            assert_eq!(orbit.members, [i]);
            assert_eq!(
                orbit.probability.to_bits(),
                mixture.isotopologues()[i].probability.to_bits()
            );
            assert_eq!(partition.assignments()[i].stabilizer_operations, [0]);
        }
        assert!(partition.orbits().last().unwrap().probability > 0.);
        assert_eq!(
            partition.total_probability().to_bits(),
            mixture.total_probability().to_bits()
        );
        assert_eq!(ctx.memory().used(), bytes);
        drop(partition);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn grouping_borrows_live_native_spectrum_without_removing_hd_dh_bands() {
    use crate::isotope_spectra;
    use qemicore_tensor::dense::Matrix;
    let mol = hydrogen();
    let mut hessian = Matrix::zeros(6, 6);
    for (i, j, value) in [(2, 2, 0.3), (5, 5, 0.3), (2, 5, -0.3), (5, 2, -0.3)] {
        hessian.set(i, j, value);
    }
    let mut gradient = vec![[[0.; 3]; 3]; 2];
    gradient[0][2][2] = -1.;
    gradient[1][2][2] = 1.;
    let spectrum = isotope_spectra::run(
        &Ctx::new(),
        &mol,
        &hessian,
        &gradient,
        isotope_spectra::Settings {
            max_isotopologues: 4,
            max_mode_work: 864,
        },
    )
    .unwrap();
    let group = proper_symmetry::run(&Ctx::new(), &mol, symmetry_controls()).unwrap();
    let original = spectrum.sticks().to_vec();
    let partition = run(&Ctx::new(), &group, spectrum.mixture(), controls()).unwrap();
    assert_eq!(partition.orbits().len(), 3);
    assert_eq!(spectrum.components().len(), 4);
    assert_eq!(spectrum.sticks().len(), 4);
    assert_eq!(spectrum.sticks(), original);
    check_evidence(&partition);
}
