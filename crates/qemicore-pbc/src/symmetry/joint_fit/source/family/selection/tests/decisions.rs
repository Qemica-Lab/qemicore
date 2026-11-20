//! Independent private policy tables, not native physical discovery fixtures.
use super::*;

fn index(group: usize) -> Index {
    Index { frame: 0, group }
}
fn relation(group_index: Option<u64>) -> Relation {
    Relation {
        outcome: containment::Outcome::OriginSearch(crate::origin::exact::inclusion::Search {
            included_at: group_index.map(|_| crate::origin::exact::Origin {
                numerators: [0; 3],
                denominator: 1,
            }),
            constraint_rank: 0,
            candidates: 1,
            pair_tests: 0,
        }),
        group_index,
        work: containment::Work::default(),
    }
}
fn table(indices: &[Option<u64>], valid: &[&[bool]]) -> (Vec<Candidate>, Vec<usize>, Decision) {
    let mut candidates: Vec<_> = valid
        .iter()
        .enumerate()
        .map(|(i, row)| Candidate {
            index: index(i),
            witnessed: row.iter().any(|v| *v),
            dominated_by: None,
        })
        .collect();
    let relations: Vec<_> = indices.iter().copied().map(relation).collect();
    let donors: Vec<_> = (0..valid.first().map_or(0, |row| row.len()))
        .map(index)
        .collect();
    let (frontier, decision) = policy::run(
        &Ctx::new(),
        &mut candidates,
        &relations,
        &donors,
        |target, donor| Ok(valid[target.group][donor]),
    )
    .unwrap();
    (candidates, frontier, decision)
}

#[test]
fn unresolved_larger_equal_and_incomparable_candidates_cannot_be_silently_dropped() {
    for relations in [
        [Some(1), Some(2), None, Some(1)],
        [Some(1), Some(1), Some(1), Some(1)],
        [Some(1), None, None, Some(1)],
    ] {
        let (candidates, frontier, decision) = table(&relations, &[&[true], &[false]]);
        assert_eq!(frontier, [0, 1]);
        assert_eq!(decision, Decision::Unresolved);
        assert!(candidates.iter().all(|c| c.dominated_by.is_none()));
    }
    let (candidates, frontier, decision) =
        table(&[Some(1), Some(2), None, Some(1)], &[&[false], &[true]]);
    assert_eq!(frontier, [1]);
    assert_eq!(candidates[0].dominated_by, Some(index(1)));
    assert!(
        !candidates[0].witnessed,
        "domination does not fabricate a fit"
    );
    assert_eq!(
        decision,
        Decision::Selected {
            target: index(1),
            donor: index(0)
        }
    );
}

#[test]
fn group_ambiguity_and_global_common_donor_are_distinct_from_pairwise_overlap() {
    let (_, _, decision) = table(&[Some(1), None, None, Some(1)], &[&[true], &[true]]);
    assert_eq!(decision, Decision::AmbiguousGroups);
    let equal = [Some(1); 9];
    let (_, frontier, decision) = table(
        &equal,
        &[
            &[true, true, false],
            &[false, true, true],
            &[true, false, true],
        ],
    );
    assert_eq!(frontier, [0, 1, 2]);
    assert_eq!(
        decision,
        Decision::AmbiguousWitnesses,
        "pairwise common donors do not imply a global donor"
    );
    let (_, _, decision) = table(
        &equal,
        &[
            &[false, true, true],
            &[true, true, true],
            &[false, true, true],
        ],
    );
    assert_eq!(
        decision,
        Decision::Selected {
            target: index(0),
            donor: index(1)
        }
    );
    let (_, frontier, decision) = table(&[], &[]);
    assert!(frontier.is_empty());
    assert_eq!(decision, Decision::NoCandidates);
    let (_, frontier, decision) = table(&[Some(1)], &[&[]]);
    assert_eq!(frontier, [0]);
    assert_eq!(decision, Decision::Unresolved);
}
