//! Climbing the accuracy contract to a target on a relation between
//! species: the part a network and an answer job share.
//!
//! # The one-level rule
//!
//! A target on `K`, `k`, a pKa or a potential resolves to a tolerance `T` on
//! one governing free-energy difference `ΔG = Σ νᵢ Gᵢ`
//! ([`qemicore_opt::answers::target`]). The contract's claim at a level is a
//! measured interval of **reaction energies** at that level — the
//! hydrogenation energies of its benchmark — so the cancellation between
//! the species of a reaction is already inside it. The rule
//! ([`ONE_LEVEL_RULE`]) therefore runs every species of the governing
//! energy at **one** level and takes that level's claim **once**: the
//! widest over the species' classes, since one level claims differently for
//! a closed shell, an open shell and a second-row molecule.
//!
//! Until 2026-11-29 the tolerance was divided instead, `t = T / Σ|νᵢ|` per
//! species, and each species was handed to the job-level contract alone.
//! That bounded the sum by the triangle inequality with no cancellation
//! assumed — but the figure it bounded each species with was never a
//! species' error: it was the measured error of a difference. A
//! four-species relation could not be claimed below four times the
//! narrowest claim, and its species could land on different levels, where
//! nothing cancels and no claim applies at all.
//!
//! # What "met under the contract" means
//!
//! A target is met **under the contract** ([`check_relation`]) when every
//! species of its governing energy came from a job the contract chose a
//! level for, all at one level, and that level's claim plus `Σ |νᵢ| ×` each
//! run's own terms — what the run added that the level's measured interval
//! does not already hold, as the job-level contract counts them — is within
//! `T`. A species at a pinned level is unclaimed, and species at more than
//! one level have no claim between them; a target over either is not met
//! under the contract, which is what starts a climb.
//!
//! # Targets that share species
//!
//! In a network a species has one energy, so targets that share one run at
//! one level together ([`SHARED_SPECIES_RULE`], [`group_levels`]).
//!
//! # The single point
//!
//! [`single_point`] writes the job a species is re-run as: the structure of
//! the job its energy came from, verbatim; that job's method block with the
//! level (`method`, `basis`, `functional`, `xc`) left to the contract and
//! every other member kept, so a continuum or a frozen core is the job's to
//! accept or refuse; its engine block — only the SCF controls of it when the
//! energy came from a frequencies job, whose other members belong to that
//! property; and `task = { prop = "energy", target = T }`.
//! [`single_point_at`] adds `task.level`, the relation's level, so the
//! job-level contract reports on that level and tries no other. Written by
//! hand, it is the same job with the same run id.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::schema::job::{EngineSpec, JobSpec, MethodSpec, TaskSpec};
use qemicore_common::schema::result::{CalcResult, ContractCheck};

/// The `task.target` text for a tolerance in Hartree: the shortest decimal
/// that reads back to the same number, so the contract holds the level
/// against exactly the tolerance.
#[must_use]
pub fn target_text(tolerance: f64) -> String {
    format!("{tolerance} Ha")
}

/// What the contract claims for the level a result ran at: its calibrated
/// error (the level's band against the reference rung plus the reference's
/// own, or the reference's own when it is the level), and whether the run
/// met its target once its own terms were known. `None` for a result the
/// contract chose no level for.
#[must_use]
pub fn claim(result: &CalcResult) -> Option<(f64, bool)> {
    let contract = result.plan.contract.as_ref()?;
    let width = |term: &qemicore_common::schema::error_term::ErrorTerm| term.minus.max(term.plus);
    let reference = contract.reference.as_ref().map_or(0.0, width);
    Some((width(&contract.level) + reference, contract.met))
}

/// The one-level rule, as every climb states it.
pub const ONE_LEVEL_RULE: &str = "Every species of the governing free energy ΔG = Σ ν_i G_i is \
    run at one level of the contract's ladder, and that level's claim on a relative energy is \
    taken once for the relation. The claim is a measured interval of reaction energies at one \
    level — the hydrogenation energies of the benchmark, up to ten molecules a reaction — so \
    the cancellation between species is already in it: splitting it between the species, or \
    running them at different levels, asks of each species what was only ever measured of \
    their difference. The level is the cheapest, by the summed cost prediction, that every \
    species is eligible for and whose claim — the widest over the species' spin classes — is \
    within the tolerance. Each species' energy is re-run as a single point with task.target = \
    the tolerance and task.level = that level, so it is a job that can be written by hand. \
    The target is met under the contract when every species ran at that one level and the \
    claim plus Σ |ν_i| × each run's own terms is within the tolerance; when the runs' own \
    terms push it past, every species climbs together to the next level that would hold. A \
    reaction unlike the benchmark's — a barrier, a free energy in solution, a reaction of \
    radicals at a level measured on closed shells — is outside what was measured, and the \
    terms on each species' result say so";

/// The level a result ran at and what the contract claims for it there
/// ([`claim`]): `None` for a result the contract chose no level for.
#[must_use]
pub fn level_claim(result: &CalcResult) -> Option<(String, f64)> {
    claim(result).map(|(width, _)| (result.plan.level.clone(), width))
}

/// What a network adds to [`ONE_LEVEL_RULE`]: its targets share species.
pub const SHARED_SPECIES_RULE: &str = "In a network a species has one energy, so targets that \
    share a species cannot be given levels of their own: every target reachable from another \
    through shared species forms one group, and the group runs at one level — the cheapest, by \
    the cost prediction summed over the group's species, that every one of them is eligible \
    for and whose claim holds each target's own tolerance, the claim of a target being the \
    widest over that target's species. A target the group's levels cannot hold is left out by \
    name and keeps its first-pass verdict; a target already met is re-run with its group when \
    another target of the group is not, so that no relation is left with two levels in it. \
    And where the rule above has every species climb again when the runs' own terms push the \
    target past, a network does not: it runs each species once, as its plan counts, and \
    reports such a target not met at that level, with the margin";

/// The contract's verdict on one target under [`ONE_LEVEL_RULE`].
///
/// `claims` holds, per species, the level its energy came from and the
/// contract's claim for it there; `own` is `Σ |ν| ×` the runs' own terms.
/// The claim of the relation is the widest of the species' — one level
/// claims differently for a closed and an open shell — and exists only when
/// every species is claimed and all ran at one level.
#[must_use]
pub fn check_relation(
    tolerance: f64,
    own: Option<f64>,
    coefficients: &BTreeMap<String, i32>,
    claims: &BTreeMap<String, Option<(String, f64)>>,
) -> ContractCheck {
    let mut unclaimed = Vec::new();
    let mut levels: Vec<String> = Vec::new();
    let mut widest = 0.0_f64;
    for name in coefficients.keys() {
        match claims.get(name).cloned().flatten() {
            Some((level, width)) => {
                if !levels.contains(&level) {
                    levels.push(level);
                }
                widest = widest.max(width);
            }
            None => unclaimed.push(name.clone()),
        }
    }
    levels.sort();
    let one_level = unclaimed.is_empty() && levels.len() == 1;
    let claimed = one_level.then_some(widest);
    let met = matches!((own, claimed), (Some(own), Some(claim)) if own + claim <= tolerance);
    ContractCheck {
        tolerance,
        achieved: own,
        claimed,
        unclaimed,
        level: if one_level {
            levels.first().cloned()
        } else {
            None
        },
        levels: if levels.len() > 1 { levels } else { Vec::new() },
        met,
    }
}

/// A level for a whole relation: the rung and its claim there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelationLevel {
    /// The rung every species runs at.
    pub rung: crate::contract::Rung,
    /// Its claim on the relation: the widest over the species' spin classes.
    pub claim: f64,
}

/// A level every job of a group is eligible for: the rung, what it claims
/// for each job's class, and the summed cost prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupLevel {
    /// The rung every job would run at.
    pub rung: crate::contract::Rung,
    /// Its claim for each job, in the jobs' order.
    pub claims: Vec<f64>,
    /// The cost prediction, summed over the jobs.
    pub seconds: f64,
}

impl GroupLevel {
    /// The level's claim on a relation over the jobs at `members`: the
    /// widest over their classes. Zero for no members.
    #[must_use]
    pub fn claim_over(&self, members: &[usize]) -> f64 {
        members
            .iter()
            .filter_map(|member| self.claims.get(*member))
            .fold(0.0_f64, |widest, claim| widest.max(*claim))
    }
}

/// Every rung of the ladder every one of `jobs` is eligible for, in ladder
/// order: a finite claim for the job's class and a finite cost prediction.
/// What a relation, or several relations that share species, can run at.
#[must_use]
pub fn group_levels(jobs: &[&JobSpec]) -> Vec<GroupLevel> {
    crate::contract::LADDER
        .iter()
        .filter_map(|rung| {
            let mut claims = Vec::with_capacity(jobs.len());
            let mut seconds = 0.0_f64;
            for job in jobs {
                let width =
                    crate::contract::effective_error_in(rung, crate::contract::JobClass::of(job));
                let predicted = crate::settings::rung_predictor(job)(rung);
                if !(width.is_finite() && predicted.is_finite() && predicted >= 0.0) {
                    return None;
                }
                claims.push(width);
                seconds += predicted;
            }
            Some(GroupLevel {
                rung: *rung,
                claims,
                seconds,
            })
        })
        .collect()
}

/// Every rung of the ladder every one of `jobs` is eligible for, with its
/// claim on their relation and the summed cost prediction, in ladder order.
fn eligible(jobs: &[&JobSpec]) -> Vec<(RelationLevel, f64)> {
    let all: Vec<usize> = (0..jobs.len()).collect();
    group_levels(jobs)
        .into_iter()
        .map(|level| {
            let claim = level.claim_over(&all);
            (
                RelationLevel {
                    rung: level.rung,
                    claim,
                },
                level.seconds,
            )
        })
        .collect()
}

/// The level a relation over `jobs` runs at under [`ONE_LEVEL_RULE`]: the
/// cheapest rung, by the summed cost prediction, that every job is eligible
/// for and whose claim plus `own` is within `tolerance`. With `narrower_than`
/// — the claim of a level the runs' own terms pushed past the tolerance —
/// only a level that claims less. `None` when there is none.
#[must_use]
pub fn relation_level(
    tolerance: f64,
    own: f64,
    jobs: &[&JobSpec],
    narrower_than: Option<f64>,
) -> Option<RelationLevel> {
    eligible(jobs)
        .into_iter()
        .filter(|(level, _)| level.claim + own <= tolerance)
        .filter(|(level, _)| narrower_than.is_none_or(|claim| level.claim < claim))
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.rung.cost.cmp(&b.0.rung.cost)))
        .map(|(level, _)| level)
}

/// The narrowest claim any level makes on a relation over `jobs`, for a
/// refusal's words: `None` when no level takes every job.
#[must_use]
pub fn tightest_level(jobs: &[&JobSpec]) -> Option<RelationLevel> {
    eligible(jobs)
        .into_iter()
        .map(|(level, _)| level)
        .min_by(|a, b| a.claim.total_cmp(&b.claim))
}

/// [`single_point`] at a level the relation named: the same job with
/// `task.level`, so the contract reports on that level and tries no other.
///
/// # Errors
/// As [`single_point`].
pub fn single_point_at(
    source: &JobSpec,
    from_frequencies: bool,
    tolerance: f64,
    rung: &crate::contract::Rung,
) -> Result<JobSpec> {
    let mut job = single_point(source, from_frequencies, &target_text(tolerance))?;
    job.task.level = Some(crate::contract::key(rung));
    Ok(job)
}

/// The SCF controls of an engine block, and nothing that belongs to one
/// property.
#[must_use]
pub fn scf_controls(engine: &EngineSpec) -> EngineSpec {
    EngineSpec {
        convergence: engine.convergence,
        max_iterations: engine.max_iterations,
        linear_dependency_threshold: engine.linear_dependency_threshold,
        diis_space: engine.diis_space,
        guess: engine.guess.clone(),
        level_shift: engine.level_shift,
        second_order: engine.second_order.clone(),
        stability: engine.stability.clone(),
        ..EngineSpec::default()
    }
}

/// A method block with its level left to the contract and every other
/// member kept.
#[must_use]
pub fn level_cleared(method: &MethodSpec) -> MethodSpec {
    let default = MethodSpec::default();
    MethodSpec {
        method: default.method,
        basis: default.basis,
        functional: default.functional,
        xc: None,
        ..method.clone()
    }
}

/// The single point a species is re-run as, from the job its energy came
/// from: see the module documentation.
///
/// # Errors
/// [`qemicore_common::QError::Internal`] if the empty document fails to
/// parse.
pub fn single_point(source: &JobSpec, from_frequencies: bool, target: &str) -> Result<JobSpec> {
    let mut job = JobSpec::from_json(r#"{"mol":{"geom":""}}"#)?;
    job.mol = source.mol.clone();
    job.method = level_cleared(&source.method);
    job.engine = if from_frequencies {
        scf_controls(&source.engine)
    } else {
        source.engine.clone()
    };
    job.embedding.clone_from(&source.embedding);
    job.task = TaskSpec {
        prop: "energy".into(),
        target: Some(target.to_owned()),
        ..TaskSpec::default()
    };
    Ok(job)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_target_text_reads_back_to_the_same_number() {
        for tolerance in [0.1, 1.0 / 3.0, 2.5e-7, 0.012_345_678_901_234_5] {
            let parsed = crate::contract::parse_target(&target_text(tolerance)).expect("parses");
            assert_eq!(parsed.to_bits(), tolerance.to_bits(), "{tolerance}");
        }
    }

    fn species(geom: &str, mult: u32) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"{geom}","mult":{mult}}},"task":{{"target":"1 Ha"}}}}"#
        ))
        .expect("spec")
    }

    /// **One level, its claim once.** Every species at one level: the claim
    /// is that level's, the widest over the species, taken once whatever the
    /// coefficients. Two levels: nothing is claimed, the levels are named
    /// and the target is not met. A species at a pinned level is unclaimed.
    #[test]
    fn a_relation_is_claimed_once_at_one_level() {
        let coefficients: BTreeMap<String, i32> =
            [("A".into(), -1), ("B".into(), -3), ("C".into(), 2)].into();
        let at = |level: &str, width: f64| Some((level.to_owned(), width));
        let one = BTreeMap::from([
            ("A".to_owned(), at("MP2/cc-pVTZ", 0.02)),
            ("B".to_owned(), at("MP2/cc-pVTZ", 0.02)),
            ("C".to_owned(), at("MP2/cc-pVTZ", 0.03)),
        ]);
        let met = check_relation(0.04, Some(0.005), &coefficients, &one);
        assert!(met.met);
        assert_eq!(
            met.claimed,
            Some(0.03),
            "the widest, once: not 0.02+0.06+0.06"
        );
        assert_eq!(met.level.as_deref(), Some("MP2/cc-pVTZ"));
        assert!(met.levels.is_empty() && met.unclaimed.is_empty());
        assert!(!check_relation(0.034, Some(0.005), &coefficients, &one).met);
        assert!(!check_relation(1.0, None, &coefficients, &one).met);

        let mut mixed = one.clone();
        mixed.insert("B".into(), at("MP2/cc-pV[DT]Z", 0.01));
        let two = check_relation(1.0, Some(0.0), &coefficients, &mixed);
        assert!(!two.met, "nothing cancels between two levels");
        assert!(two.claimed.is_none() && two.level.is_none());
        assert_eq!(two.levels, ["MP2/cc-pVTZ", "MP2/cc-pV[DT]Z"]);

        let mut pinned = one;
        pinned.insert("C".into(), None);
        let unclaimed = check_relation(1.0, Some(0.0), &coefficients, &pinned);
        assert!(!unclaimed.met && unclaimed.claimed.is_none());
        assert_eq!(unclaimed.unclaimed, ["C"]);
    }

    /// **The level is the relation's.** The cheapest rung every species is
    /// eligible for whose claim, the widest over their classes, is within the
    /// tolerance less the runs' own terms; with a claim to beat, only a
    /// narrower one; and none when a species has no model there — an open
    /// shell beside a closed one has no composite, and its second-order
    /// claim is the open-shell one.
    #[test]
    fn the_level_is_chosen_for_the_whole_relation() {
        use crate::contract::{
            COMPOSITE, JobClass, SpinClass, effective_error_for, effective_error_in, key,
            reference_rung,
        };
        let water = species("O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587", 1);
        let hydrogen = species("H 0 0 0\\nH 0 0 0.74", 1);
        let hydroxyl = species("O 0 0 0\\nH 0 0 0.97", 2);
        let closed = [&water, &hydrogen];
        // Water and hydrogen are first-row: the composite's first-row model.
        let composite = effective_error_in(&COMPOSITE, JobClass::of(&water));
        // And the reference rung's first-row model.
        let reference = effective_error_in(reference_rung(), JobClass::of(&water));

        let loose = relation_level(1.0, 0.0, &closed, None).expect("a level");
        assert_eq!(key(&loose.rung), "RHF/6-31G", "the cheapest");
        let top = relation_level(reference, 0.0, &closed, None).expect("a level");
        assert_eq!(top.rung, *reference_rung());
        assert_eq!(top.claim.to_bits(), reference.to_bits());
        // The runs' own terms leave no room at the reference rung.
        let pushed = relation_level(reference, 1e-6, &closed, None).expect("a level");
        assert_eq!(pushed.rung, COMPOSITE);
        // Only a narrower claim than the one that missed.
        let narrower = relation_level(1.0, 0.0, &closed, Some(reference)).expect("a level");
        assert_eq!(narrower.rung, COMPOSITE);
        assert!(relation_level(1.0, 0.0, &closed, Some(composite)).is_none());
        assert_eq!(tightest_level(&closed).expect("a level").rung, COMPOSITE);
        assert!(relation_level(0.5 * composite, 0.0, &closed, None).is_none());

        // A second-row molecule in the relation: the composite's claim on it
        // is the second-row one, the widest over the species, although water
        // is first-row.
        let sulfide = species("S 0 0 0\\nH 0 0.96 0.92\\nH 0 -0.96 0.92", 1);
        let second = effective_error_in(&COMPOSITE, JobClass::of(&sulfide));
        assert!(second > composite);
        let mixed = tightest_level(&[&water, &sulfide]).expect("a level");
        assert_eq!(mixed.rung, COMPOSITE);
        assert_eq!(mixed.claim.to_bits(), second.to_bits());

        // A radical in the relation: no restricted rung, no composite, and
        // the claim is the open-shell one although water is closed-shell.
        let radical = [&water, &hydroxyl];
        let open = effective_error_for(reference_rung(), Some(SpinClass::OpenShell));
        assert!(open > reference);
        let tightest = tightest_level(&radical).expect("a level");
        assert_eq!(tightest.rung, *reference_rung());
        assert_eq!(tightest.claim.to_bits(), open.to_bits());
        assert!(relation_level(reference, 0.0, &radical, None).is_none());
        let level = relation_level(1.0, 0.0, &radical, None).expect("a level");
        assert_eq!(
            level.rung.method, "MP2",
            "the restricted rungs are not eligible"
        );
    }

    /// The species single point at a named level is the plain one with
    /// `task.level`, and nothing else.
    #[test]
    fn the_single_point_at_a_level_names_it() {
        let source = species("H 0 0 0\\nH 0 0 0.74", 1);
        let rung = crate::contract::named_rung("MP2/cc-pVTZ").expect("rung");
        let at = single_point_at(&source, false, 0.25, &rung).expect("job");
        let plain = single_point(&source, false, &target_text(0.25)).expect("job");
        assert_eq!(at.task.level.as_deref(), Some("MP2/cc-pVTZ"));
        assert_eq!(at.task.target, plain.task.target);
        let mut without = at.clone();
        without.task.level = None;
        assert_eq!(without, plain);
    }

    #[test]
    fn a_cleared_level_keeps_every_other_member() {
        let method = MethodSpec {
            method: "MP2".into(),
            basis: "cc-pVDZ".into(),
            functional: "PBE".into(),
            solvent: "cpcm".into(),
            dielectric: Some(78.4),
            ..MethodSpec::default()
        };
        let cleared = level_cleared(&method);
        assert_eq!(cleared.method, MethodSpec::default().method);
        assert_eq!(cleared.basis, MethodSpec::default().basis);
        assert!(cleared.functional.is_empty());
        assert_eq!(cleared.solvent, "cpcm");
        assert_eq!(cleared.dielectric, Some(78.4));
    }
}
