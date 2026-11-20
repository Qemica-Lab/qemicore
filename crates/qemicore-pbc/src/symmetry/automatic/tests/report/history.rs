//! Independent field observations, not calls to production report converters.
use super::*;
use crate::symmetry::{joint_fit::source::validation, primitive_fits, translation_frame};

macro_rules! same {
    ($a:expr, $b:expr, $($field:ident),+ $(,)?) => {
        $(assert_eq!($a.$field, $b.$field, stringify!($field));)+
    };
}

fn index(a: doc::Index, b: cross::Index) {
    assert_eq!(a.frame, u64::try_from(b.frame).unwrap());
    assert_eq!(a.group, u64::try_from(b.group).unwrap());
}

fn collision(a: &doc::AffineCollision, b: primitive_fits::AffineCollision) {
    assert_eq!(a.first_operation, u64::try_from(b.first).unwrap());
    assert_eq!(a.second_operation, u64::try_from(b.second).unwrap());
    same!(a, b, residue, denominator);
}

fn rejection(a: doc::FrameRejection, b: translation_frame::Rejection) {
    match (a, b) {
        (
            doc::FrameRejection::SiteCount {
                site_count,
                translation_order,
            },
            translation_frame::Rejection::SiteCount {
                site_count: n,
                translation_order: m,
            },
        ) => {
            assert_eq!(site_count, u64::try_from(n).unwrap());
            assert_eq!(translation_order, u64::try_from(m).unwrap());
        }
        (
            doc::FrameRejection::DuplicateTranslation {
                first_operation,
                second_operation,
                residue,
                denominator,
            },
            translation_frame::Rejection::DuplicateTranslation {
                first_operation: i,
                second_operation: j,
                residue: r,
                denominator: d,
            },
        ) => {
            assert_eq!(first_operation, u64::try_from(i).unwrap());
            assert_eq!(second_operation, u64::try_from(j).unwrap());
            assert_eq!(residue, r);
            assert_eq!(denominator, d);
        }
        pair => panic!("different frame rejection: {pair:?}"),
    }
}

fn physical(a: doc::PhysicalDiagnostics, b: validation::Diagnostics) {
    assert_eq!(a.products, b.products);
    assert_eq!(a.principal_strain.to_bits(), b.principal_strain.to_bits());
    assert_eq!(a.max_site_displacement_bohr, b.max_site_displacement);
    assert_eq!(a.transport_residual_bohr, b.transport_residual);
    assert_eq!(a.site_residual_bohr, b.site_residual);
    assert_eq!(a.product_residual_bohr, b.product_residual);
}

fn fitted(ctx: &Ctx, a: &doc::FitOutcome, b: &family::GroupOutcome<'_>) {
    match (a, b) {
        (
            doc::FitOutcome::Fitted {
                fitted_source_hash,
                supplied_primitive_hash,
                diagnostics,
            },
            family::GroupOutcome::Fitted(w),
        ) => {
            assert_eq!(
                *fitted_source_hash,
                w.crystal().content_hash(ctx).unwrap().to_hex()
            );
            assert_eq!(
                *supplied_primitive_hash,
                w.primitive().content_hash(ctx).unwrap().to_hex()
            );
            let d = w.diagnostics();
            assert_eq!(diagnostics.iterations, d.iterations);
            assert_eq!(diagnostics.physical.products, d.products);
            assert_eq!(
                diagnostics.physical.principal_strain.to_bits(),
                d.principal_strain.to_bits()
            );
            assert_eq!(
                diagnostics.physical.max_site_displacement_bohr,
                d.max_site_displacement
            );
            assert_eq!(
                diagnostics.physical.transport_residual_bohr,
                d.transport_residual
            );
            assert_eq!(diagnostics.physical.site_residual_bohr, d.site_residual);
            assert_eq!(
                diagnostics.physical.product_residual_bohr,
                d.product_residual
            );
        }
        (
            doc::FitOutcome::Unresolved {
                iterations,
                products,
            },
            family::GroupOutcome::Unresolved(e),
        ) => {
            assert_eq!(*iterations, e.iterations);
            assert_eq!(*products, e.products);
        }
        (doc::FitOutcome::Rejected { collision: c }, family::GroupOutcome::Rejected(r)) => {
            collision(c, *r);
        }
        pair => panic!("different original fit: {pair:?}"),
    }
}

fn cross(ctx: &Ctx, a: &doc::CrossEvidence, b: &cross::Group<'_, '_>) {
    match (a, b) {
        (doc::CrossEvidence::Rejected { collision: c }, cross::Group::Rejected(r)) => {
            collision(c, *r);
        }
        (
            doc::CrossEvidence::Checks {
                canonical_work,
                checks,
            },
            cross::Group::Checks {
                canonical_work: c,
                checks: n,
            },
        ) => {
            assert_eq!(
                canonical_work.map(|x| (x.products, x.pair_tests)),
                c.map(|x| (x.products, x.pair_tests))
            );
            assert_eq!(checks.len(), n.len());
            for (a, b) in checks.iter().zip(n) {
                match (a, b) {
                    (
                        doc::Check::NotValidated { donor, products },
                        cross::Check::NotValidated {
                            donor: d,
                            products: p,
                        },
                    ) => {
                        index(*donor, *d);
                        assert_eq!(products, p);
                    }
                    (
                        doc::Check::Validated {
                            donor,
                            fitted_source_hash,
                            supplied_primitive_hash,
                            origin,
                            diagnostics,
                        },
                        cross::Check::Validated(w),
                    ) => {
                        index(*donor, w.donor());
                        assert_eq!(
                            *fitted_source_hash,
                            w.crystal().content_hash(ctx).unwrap().to_hex()
                        );
                        assert_eq!(
                            *supplied_primitive_hash,
                            w.primitive().content_hash(ctx).unwrap().to_hex()
                        );
                        assert_eq!(origin.map(f64::to_bits), w.origin().map(f64::to_bits));
                        physical(*diagnostics, w.diagnostics());
                    }
                    pair => panic!("different donor check: {pair:?}"),
                }
            }
        }
        pair => panic!("different target evidence: {pair:?}"),
    }
}

pub(super) fn assert_same(
    ctx: &Ctx,
    a: &doc::Report,
    b: &selection::Selection<'_, '_, '_, '_, '_, '_>,
) {
    let evidence = b.evidence();
    let fits = evidence.fits();
    assert_eq!(a.frames.len(), fits.frame_count());
    for (f, frame) in a.frames.iter().enumerate() {
        assert_eq!(frame.index, u64::try_from(f).unwrap());
        match (
            &frame.outcome,
            fits.outcome(f).unwrap(),
            evidence.outcome(f).unwrap(),
            fits.searches().outcome(f).unwrap(),
        ) {
            (
                doc::FrameOutcome::Rejected { reason },
                family::Outcome::Rejected(r),
                cross::Outcome::Rejected(e),
                primitive_searches::Outcome::Rejected(s),
            ) => {
                rejection(*reason, *r);
                assert_eq!(r, e);
                assert_eq!(r, s);
            }
            (
                doc::FrameOutcome::Groups { basis, groups },
                family::Outcome::Groups(n),
                cross::Outcome::Groups(e),
                primitive_searches::Outcome::Candidates(s),
            ) => {
                assert_eq!(basis.numerator, s.numerator());
                assert_eq!(basis.multiplicity, s.multiplicity());
                assert_eq!(basis.coordinate_transform, s.coordinate_transform());
                assert_eq!(groups.len(), n.len());
                assert_eq!(groups.len(), e.len());
                for (g, ((a, b), e)) in groups.iter().zip(n).zip(e).enumerate() {
                    assert_eq!(a.index, u64::try_from(g).unwrap());
                    fitted(ctx, &a.fit, b.outcome());
                    cross(ctx, &a.cross_validation, e);
                    assert_eq!(
                        a.canonical_work.map(|x| (x.products, x.pair_tests)),
                        b.canonical_work().map(|x| (x.products, x.pair_tests))
                    );
                    assert_eq!(
                        a.constraint_work.map(|x| (x.rows, x.reductions)),
                        b.constraint_work().map(|x| (x.rows, x.reductions))
                    );
                }
            }
            _ => panic!("frame lineage changed"),
        }
    }
    assert_eq!(a.donors.len(), evidence.donors().len());
    for (&a, &b) in a.donors.iter().zip(evidence.donors()) {
        index(a, b);
    }
    assert_eq!(a.candidates.len(), b.candidates().len());
    for (a, b) in a.candidates.iter().zip(b.candidates()) {
        index(a.index, b.index);
        assert_eq!(a.witnessed, b.witnessed);
        assert_eq!(
            a.dominated_by.map(|x| (x.frame, x.group)),
            b.dominated_by.map(|x| (
                u64::try_from(x.frame).unwrap(),
                u64::try_from(x.group).unwrap()
            ))
        );
    }
    assert_eq!(
        a.frontier,
        b.frontier()
            .iter()
            .map(|&i| u64::try_from(i).unwrap())
            .collect::<Vec<_>>()
    );
    assert_relations(a, b);
    assert_work(a, b);
    assert_decision(a, b);
}

fn assert_relations(a: &doc::Report, b: &selection::Selection<'_, '_, '_, '_, '_, '_>) {
    let n = b.candidates().len();
    assert_eq!(a.relations.len(), n * n);
    for i in 0..n {
        for j in 0..n {
            let a = &a.relations[i * n + j];
            let b = b.relation(i, j).unwrap();
            assert_eq!(a.source_candidate, u64::try_from(i).unwrap());
            assert_eq!(a.target_candidate, u64::try_from(j).unwrap());
            assert_eq!(a.group_index, b.group_index);
            same!(
                a.work,
                b.work,
                rotation_tests,
                coset_generations,
                coset_pair_tests,
                expanded_operations,
                origin_candidates,
                origin_pair_tests
            );
            match (&a.outcome, b.outcome) {
                (
                    doc::ContainmentOutcome::LatticeNotIncluded,
                    containment::Outcome::LatticeNotIncluded,
                )
                | (
                    doc::ContainmentOutcome::RotationNotIncluded,
                    containment::Outcome::RotationNotIncluded,
                ) => {}
                (
                    doc::ContainmentOutcome::OriginSearch {
                        included_at,
                        constraint_rank,
                        candidates,
                        pair_tests,
                    },
                    containment::Outcome::OriginSearch(s),
                ) => {
                    assert_eq!(
                        included_at
                            .map(|o| (o.numerators.map(i128::from), i128::from(o.denominator))),
                        s.included_at.map(|o| (o.numerators, o.denominator))
                    );
                    assert_eq!(*constraint_rank, u64::try_from(s.constraint_rank).unwrap());
                    assert_eq!(*candidates, s.candidates);
                    assert_eq!(*pair_tests, s.pair_tests);
                }
                pair => panic!("relation changed: {pair:?}"),
            }
        }
    }
}

fn assert_work(a: &doc::Report, b: &selection::Selection<'_, '_, '_, '_, '_, '_>) {
    let e = b.evidence();
    let f = e.fits();
    let s = f.searches();
    let frames = s.frames();
    let t = frames.candidates().groups();
    same!(
        a.work.translations,
        t.work(),
        vector_trials,
        rotation_trials,
        site_pairs,
        image_trials,
        bijection_trials,
        extension_trials,
        product_work
    );
    assert_eq!(a.work.frame_products, frames.product_tests());
    same!(
        a.work.searches,
        s.work(),
        vector_trials,
        rotation_trials,
        site_pairs,
        image_trials,
        bijection_trials,
        extension_trials,
        product_work
    );
    same!(
        a.work.fitting,
        f.work(),
        products,
        classification_products,
        canonical_products,
        fitting_products,
        pair_tests,
        rows,
        reductions,
        iterations
    );
    same!(
        a.work.cross_validation,
        e.work(),
        checks,
        products,
        canonical_products,
        validation_products,
        pair_tests
    );
    same!(
        a.work.selection,
        b.work(),
        products,
        pair_tests,
        comparisons
    );
    same!(
        a.work.selection.containment,
        b.work().containment,
        rotation_tests,
        coset_generations,
        coset_pair_tests,
        expanded_operations,
        origin_candidates,
        origin_pair_tests
    );
    assert_eq!(
        a.counts.translation_actions,
        u64::try_from(t.action_count()).unwrap()
    );
    assert_eq!(
        a.counts.translation_groups,
        u64::try_from(t.group_count()).unwrap()
    );
    assert_eq!(
        a.counts.primitive_actions,
        u64::try_from(s.action_count()).unwrap()
    );
    assert_eq!(
        a.counts.primitive_groups,
        u64::try_from(s.group_count()).unwrap()
    );
}

fn assert_decision(a: &doc::Report, b: &selection::Selection<'_, '_, '_, '_, '_, '_>) {
    match (&a.decision, b.decision()) {
        (doc::Decision::NoCandidates, selection::Decision::NoCandidates)
        | (doc::Decision::Unresolved, selection::Decision::Unresolved)
        | (doc::Decision::AmbiguousGroups, selection::Decision::AmbiguousGroups)
        | (doc::Decision::AmbiguousWitnesses, selection::Decision::AmbiguousWitnesses) => {
            assert!(b.selected_witness().is_none());
        }
        (
            doc::Decision::Selected { witness: a },
            selection::Decision::Selected { target, donor },
        ) => {
            index(a.target, target);
            index(a.donor, donor);
            let w = b.selected_witness().unwrap();
            assert_eq!(&reconstruct(&a.fitted_source), w.crystal());
            assert_eq!(&reconstruct(&a.supplied_primitive), w.primitive());
            assert_eq!(a.fractional_corrections, w.fractional_corrections());
            assert_eq!(a.origin.map(f64::to_bits), w.origin().map(f64::to_bits));
            physical(a.diagnostics, w.diagnostics());
            let Some(primitive_searches::Outcome::Candidates(c)) =
                b.evidence().fits().searches().outcome(target.frame)
            else {
                panic!();
            };
            assert_eq!(a.frame.basis.numerator, c.numerator());
            assert_eq!(a.frame.basis.multiplicity, c.multiplicity());
            assert_eq!(a.frame.basis.coordinate_transform, c.coordinate_transform());
            assert_eq!(
                a.frame.representatives,
                c.representatives()
                    .iter()
                    .map(|&i| u64::try_from(i).unwrap())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                a.frame.mapping,
                c.mapping()
                    .iter()
                    .map(|&i| u64::try_from(i).unwrap())
                    .collect::<Vec<_>>()
            );
            assert_eq!(a.frame.images, c.primitive_images());
            let members = c.groups().group(target.group).unwrap();
            assert_eq!(a.operations.len(), members.len());
            for (i, op) in a.operations.iter().enumerate() {
                assert_eq!(
                    &op.rotation,
                    c.groups().action(members[i]).unwrap().rotation
                );
                assert_eq!(
                    op.translation.map(f64::to_bits),
                    w.translations()[i].map(f64::to_bits)
                );
            }
        }
        pair => panic!("decision changed: {pair:?}"),
    }
}
