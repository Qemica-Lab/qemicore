//! Copy complete live lineage, preserving original outcomes and representation.
use super::{count, failure, records, work};
use crate::symmetry::{
    affine_canonical::containment,
    joint_fit::source::family::{self, cross, selection},
    primitive_searches,
};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::automatic_symmetry::{Settings, report as wire},
};

pub(super) fn document(
    ctx: &Ctx,
    selected: &selection::Selection<'_, '_, '_, '_, '_, '_>,
    settings: &Settings,
) -> Result<wire::Report> {
    ctx.check_cancelled()?;
    let evidence = selected.evidence();
    let fits = evidence.fits();
    let searches = fits.searches();
    let frames = searches.frames();
    let translations = frames.candidates().groups();
    let mut donors = Vec::with_capacity(evidence.donors().len());
    for &donor in evidence.donors() {
        ctx.check_cancelled()?;
        donors.push(records::index(donor)?);
    }
    let mut candidates = Vec::with_capacity(selected.candidates().len());
    for candidate in selected.candidates() {
        ctx.check_cancelled()?;
        candidates.push(wire::Candidate {
            index: records::index(candidate.index)?,
            witnessed: candidate.witnessed,
            dominated_by: candidate.dominated_by.map(records::index).transpose()?,
        });
    }
    let mut frontier = Vec::with_capacity(selected.frontier().len());
    for &position in selected.frontier() {
        ctx.check_cancelled()?;
        frontier.push(count(position)?);
    }
    let n = candidates.len();
    let mut relations = Vec::with_capacity(
        n.checked_mul(n)
            .ok_or_else(|| failure("relation count overflow"))?,
    );
    for source in 0..n {
        for target in 0..n {
            ctx.check_cancelled()?;
            let relation = selected
                .relation(source, target)
                .ok_or_else(|| failure("ordered relation is missing"))?;
            relations.push(wire::Relation {
                source_candidate: count(source)?,
                target_candidate: count(target)?,
                outcome: relation_outcome(relation.outcome)?,
                group_index: relation.group_index,
                work: work::containment(relation.work),
            });
        }
    }
    let report = wire::Report {
        schema: wire::SCHEMA.into(),
        method: super::super::METHOD.into(),
        source_crystal_hash: fits.source_hash().to_hex(),
        settings: *settings,
        frames: family_frames(ctx, evidence)?,
        donors,
        candidates,
        frontier,
        relations,
        decision: decision(ctx, selected)?,
        work: wire::Work {
            translations: work::action(translations.work()),
            frame_products: frames.product_tests(),
            searches: work::action(searches.work()),
            fitting: work::fitting(fits.work()),
            cross_validation: work::cross(evidence.work()),
            selection: work::selection(selected.work()),
        },
        counts: wire::DiscoveryCounts {
            translation_actions: count(translations.action_count())?,
            translation_groups: count(translations.group_count())?,
            primitive_actions: count(searches.action_count())?,
            primitive_groups: count(searches.group_count())?,
        },
    };
    ctx.check_cancelled()?;
    Ok(report)
}

fn family_frames(
    ctx: &Ctx,
    evidence: &cross::Evidence<'_, '_, '_, '_>,
) -> Result<Vec<wire::Frame>> {
    let fits = evidence.fits();
    let mut frames = Vec::with_capacity(fits.frame_count());
    for index in 0..fits.frame_count() {
        ctx.check_cancelled()?;
        let outcome = match (
            fits.outcome(index),
            evidence.outcome(index),
            fits.searches().outcome(index),
        ) {
            (
                Some(family::Outcome::Rejected(a)),
                Some(cross::Outcome::Rejected(b)),
                Some(primitive_searches::Outcome::Rejected(c)),
            ) if a == b && a == c => wire::FrameOutcome::Rejected {
                reason: records::rejection(*a)?,
            },
            (
                Some(family::Outcome::Groups(original)),
                Some(cross::Outcome::Groups(evidence)),
                Some(primitive_searches::Outcome::Candidates(candidates)),
            ) if original.len() == evidence.len() => {
                let mut groups = Vec::with_capacity(original.len());
                for (index, (fit, cross)) in original.iter().zip(evidence).enumerate() {
                    ctx.check_cancelled()?;
                    groups.push(wire::Group {
                        index: count(index)?,
                        fit: fit_outcome(ctx, fit.outcome())?,
                        canonical_work: fit.canonical_work().map(work::canonical),
                        constraint_work: fit.constraint_work().map(work::constraints),
                        cross_validation: cross_evidence(ctx, cross)?,
                    });
                }
                wire::FrameOutcome::Groups {
                    basis: records::frame(candidates),
                    groups,
                }
            }
            _ => return Err(failure("frame/group lineage does not agree")),
        };
        frames.push(wire::Frame {
            index: count(index)?,
            outcome,
        });
    }
    Ok(frames)
}

fn fit_outcome(ctx: &Ctx, value: &family::GroupOutcome<'_>) -> Result<wire::FitOutcome> {
    Ok(match value {
        family::GroupOutcome::Fitted(value) => wire::FitOutcome::Fitted {
            fitted_source_hash: value.crystal().content_hash(ctx)?.to_hex(),
            supplied_primitive_hash: value.primitive().content_hash(ctx)?.to_hex(),
            diagnostics: records::fitting(value.diagnostics()),
        },
        family::GroupOutcome::Unresolved(value) => wire::FitOutcome::Unresolved {
            iterations: value.iterations,
            products: value.products,
        },
        family::GroupOutcome::Rejected(value) => wire::FitOutcome::Rejected {
            collision: records::collision(*value)?,
        },
    })
}

fn cross_evidence(ctx: &Ctx, value: &cross::Group<'_, '_>) -> Result<wire::CrossEvidence> {
    Ok(match value {
        cross::Group::Rejected(value) => wire::CrossEvidence::Rejected {
            collision: records::collision(*value)?,
        },
        cross::Group::Checks {
            canonical_work,
            checks,
        } => {
            let mut output = Vec::with_capacity(checks.len());
            for check in checks {
                ctx.check_cancelled()?;
                output.push(match check {
                    cross::Check::Validated(value) => wire::Check::Validated {
                        donor: records::index(value.donor())?,
                        fitted_source_hash: value.crystal().content_hash(ctx)?.to_hex(),
                        supplied_primitive_hash: value.primitive().content_hash(ctx)?.to_hex(),
                        origin: value.origin(),
                        diagnostics: records::physical(value.diagnostics()),
                    },
                    cross::Check::NotValidated { donor, products } => wire::Check::NotValidated {
                        donor: records::index(*donor)?,
                        products: *products,
                    },
                });
            }
            wire::CrossEvidence::Checks {
                canonical_work: canonical_work.map(work::canonical),
                checks: output,
            }
        }
    })
}

fn relation_outcome(value: containment::Outcome) -> Result<wire::ContainmentOutcome> {
    Ok(match value {
        containment::Outcome::LatticeNotIncluded => wire::ContainmentOutcome::LatticeNotIncluded,
        containment::Outcome::RotationNotIncluded => wire::ContainmentOutcome::RotationNotIncluded,
        containment::Outcome::OriginSearch(search) => wire::ContainmentOutcome::OriginSearch {
            included_at: search.included_at.map(|o| wire::ExactOrigin {
                numerators: o.numerators.map(Into::into),
                denominator: o.denominator.into(),
            }),
            constraint_rank: count(search.constraint_rank)?,
            candidates: search.candidates,
            pair_tests: search.pair_tests,
        },
    })
}

fn decision(
    ctx: &Ctx,
    selected: &selection::Selection<'_, '_, '_, '_, '_, '_>,
) -> Result<wire::Decision> {
    Ok(match selected.decision() {
        selection::Decision::NoCandidates => wire::Decision::NoCandidates,
        selection::Decision::Unresolved => wire::Decision::Unresolved,
        selection::Decision::AmbiguousGroups => wire::Decision::AmbiguousGroups,
        selection::Decision::AmbiguousWitnesses => wire::Decision::AmbiguousWitnesses,
        selection::Decision::Selected { target, donor } => {
            let witness = selected
                .selected_witness()
                .ok_or_else(|| failure("selected witness is missing"))?;
            if witness.target() != target || witness.donor() != donor {
                return Err(failure("selected witness indices disagree"));
            }
            let Some(primitive_searches::Outcome::Candidates(candidates)) =
                selected.evidence().fits().searches().outcome(target.frame)
            else {
                return Err(failure("selected target frame is missing"));
            };
            wire::Decision::Selected {
                witness: Box::new(records::selected(ctx, witness, candidates)?),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::origin::exact::{Origin, inclusion::Search};

    #[test]
    fn exact_relation_conversion_keeps_exclusions_absence_and_wide_native_origins_distinct() {
        assert_eq!(
            relation_outcome(containment::Outcome::LatticeNotIncluded).unwrap(),
            wire::ContainmentOutcome::LatticeNotIncluded
        );
        assert_eq!(
            relation_outcome(containment::Outcome::RotationNotIncluded).unwrap(),
            wire::ContainmentOutcome::RotationNotIncluded
        );
        let exact = Origin {
            numerators: [1, 1_i128 << 100, (1_i128 << 100) + 1],
            denominator: i128::MAX,
        };
        for included_at in [None, Some(exact)] {
            let original = Search {
                included_at,
                constraint_rank: 3,
                candidates: u64::MAX,
                pair_tests: u64::MAX - 1,
            };
            let outcome = relation_outcome(containment::Outcome::OriginSearch(original)).unwrap();
            let wire::ContainmentOutcome::OriginSearch {
                included_at,
                constraint_rank,
                candidates,
                pair_tests,
            } = &outcome
            else {
                panic!();
            };
            assert_eq!(
                included_at.map(|o| (o.numerators.map(i128::from), i128::from(o.denominator))),
                original.included_at.map(|o| (o.numerators, o.denominator))
            );
            assert_eq!(*constraint_rank, 3);
            assert_eq!(*candidates, u64::MAX);
            assert_eq!(*pair_tests, u64::MAX - 1);
            let json = serde_json::to_string(&outcome).unwrap();
            assert_eq!(
                serde_json::from_str::<wire::ContainmentOutcome>(&json).unwrap(),
                outcome
            );
            let value = serde_json::to_value(&outcome).unwrap();
            assert_eq!(
                serde_json::from_value::<wire::ContainmentOutcome>(value).unwrap(),
                outcome
            );
        }
    }
}
