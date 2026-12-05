//! Reaction networks, end to end.
//!
//! # What is held here, and against what
//!
//! A network's reaction quantities are answer jobs over species its steps
//! computed, so the reference for each is **the relation called directly**
//! on records this file fills itself from the stored results:
//! `qemicore_opt::answers::equilibrium::run` for `ΔG°` and `K`,
//! `tst::run` for `k(T)`, `target::run` for the contract. The identities of
//! the error sources are chosen here, by the rule the network states, and
//! the intervals are also evaluated by hand from the species' terms.
//!
//! What the network adds — one identity per source across the whole set — is
//! held by the two things only it can get right: a closed cycle sums to
//! exactly zero with exactly zero width while the same sum over independent
//! legs does not, and a kind listed for sharing is shared only between
//! species at an identical level of theory.
//!
//! A network that climbs the contract (`climb = true`) is held to the graph
//! its climb writes, written here by hand, and each re-run species to the
//! energy job written here by hand, both to the bit; see the section at the
//! end of this file.
//!
//! # The systems
//!
//! `H2 + Li2 → 2 LiH`, optimised and vibrated at RHF/STO-3G with one
//! RHF/cc-pV[DT]Z single point each: an extrapolated energy carries a
//! basis-set term, which is what gives the intervals something to cancel.
//! And `HCN → HNC` through its saddle at RHF/STO-3G, for the rate.

use std::sync::OnceLock;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{Combination, TermKind};
use qemicore::common::schema::graph::{
    GraphResult, GraphSpec, NetworkResult, NetworkSpeciesResult, StepStatus,
};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{AnswerValue, CalcResult, Status};
use qemicore::workflow::graph;
use qemicore::workflow::store::SqliteStore;
use qemicore_opt::answers::{StandardState, State, equilibrium, target, tst};
use qemicore_uq::propagate::Source;

const H2: &str = "H 0 0 0\nH 0 0 0.71\n";
const LI2: &str = "Li 0 0 0\nLi 0 0 2.70\n";
const LIH: &str = "Li 0 0 0\nH 0 0 1.51\n";

/// The exchange network: three generated species with a single point each,
/// one species bound to the low level, one to a second ladder.
fn exchange(sharing: &str, target: &str) -> GraphSpec {
    GraphSpec::from_json(&format!(
        r#"{{
          "step":[{{"name":"H2.tq","geometry_from":"H2.opt","task":{{"prop":"energy"}},
                    "method":{{"method":"RHF","basis":"cc-pV[TQ]Z"}}}}],
          "network":{{
            "level":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},
            "single_point":{{"method":{{"method":"RHF","basis":"cc-pV[DT]Z"}}}},
            "error_sharing":{sharing},
            "species":[
              {{"name":"H2","mol":{{"geom":{H2:?}}}}},
              {{"name":"Li2","mol":{{"geom":{LI2:?}}}}},
              {{"name":"LiH","mol":{{"geom":{LIH:?}}}}},
              {{"name":"LiH-low","frequencies":"LiH.freq"}},
              {{"name":"H2-tq","frequencies":"H2.freq","energy":"H2.tq"}}
            ],
            "reactions":[
              {{"name":"r1","reactants":["H2","Li2"],"products":["LiH","LiH"]{target}}},
              {{"name":"r2","reactants":["LiH","LiH"],"products":["Li2","H2"]}},
              {{"name":"r3","reactants":["H2","Li2"],"products":["LiH-low","LiH-low"]}},
              {{"name":"r4","reactants":["LiH-low"],"products":["LiH"]}},
              {{"name":"r5","reactants":["H2"],"products":["H2-tq"]}}
            ],
            "cycles":[
              {{"name":"there-and-back","reactions":["r1","r2"]}},
              {{"name":"three-legs","reactions":["r3","r4","r4","-r1"]}},
              {{"name":"two-levels","reactions":["r1","-r3"]}}
            ]
          }}
        }}"#
    ))
    .expect("graph")
}

/// One store for the file: every network below reads the same species runs.
fn store() -> std::sync::MutexGuard<'static, SqliteStore> {
    static STORE: OnceLock<std::sync::Mutex<SqliteStore>> = OnceLock::new();
    STORE
        .get_or_init(|| std::sync::Mutex::new(SqliteStore::in_memory().expect("store")))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn run(spec: &GraphSpec) -> GraphResult {
    let mut store = store();
    graph::execute(&Ctx::new(), spec, Some(&mut *store)).expect("runs")
}

fn network(result: &GraphResult) -> &NetworkResult {
    // A step may carry a warning of its own; none may have failed.
    for step in &result.steps {
        assert!(
            matches!(step.status, StepStatus::Ok | StepStatus::Warn),
            "{}: {:?}",
            step.name,
            step.error
        );
    }
    assert_ne!(result.status, Status::Fail);
    result.network.as_ref().expect("a network")
}

/// The stored result of a step, read back through its own job.
fn stored(result: &GraphResult, step: &str) -> CalcResult {
    let record = result
        .step(step)
        .unwrap_or_else(|| panic!("no step {step}"));
    let job = record.job.as_ref().expect("a job");
    let mut store = store();
    let found = qemicore::workflow::store::execute_cached(&Ctx::new(), job, Some(&mut *store))
        .expect("a lookup");
    assert!(found.run.cached, "{step}");
    found
}

/// A species record for the relations, filled here from the stored results:
/// thermochemistry from the frequency run, the electronic energy and the
/// error terms from the energy run where there is one, each term under the
/// identity `id_of` gives it.
fn state(
    label: &str,
    frequencies: &CalcResult,
    energy: Option<&CalcResult>,
    id_of: &dyn Fn(TermKind) -> String,
) -> State {
    let thermo = frequencies.thermo.as_ref().expect("thermochemistry");
    let electronic = energy.unwrap_or(frequencies);
    State {
        label: label.to_owned(),
        temperature: thermo.temperature,
        standard_state: StandardState::Gas {
            pressure: thermo.pressure,
        },
        electronic_energy: electronic.energy.total,
        zero_point_energy: thermo.zero_point_energy,
        enthalpy_correction: thermo.enthalpy,
        gibbs_correction: thermo.gibbs,
        entropy: thermo.entropy,
        rotational_symmetry_number: thermo.symmetry_number.unwrap_or(1),
        sources: electronic
            .unc
            .terms
            .iter()
            .map(|term| Source::from_term(id_of(term.kind), term))
            .collect(),
        omitted: electronic.unc.omitted.clone(),
    }
}

fn kind_name(kind: TermKind) -> String {
    serde_json::to_value(kind)
        .unwrap()
        .as_str()
        .unwrap()
        .to_owned()
}

/// The three species of `r1` as records, with a basis term that is one
/// source for all of them when `shared`, and each species' own otherwise.
fn exchange_states(result: &GraphResult, shared: bool) -> [State; 3] {
    ["H2", "Li2", "LiH"].map(|name| {
        let own = name.to_owned();
        state(
            name,
            &stored(result, &format!("{name}.freq")),
            Some(&stored(result, &format!("{name}.sp"))),
            &move |kind| {
                if shared && kind == TermKind::Basis {
                    "the basis".to_owned()
                } else {
                    format!("{own}/{}", kind_name(kind))
                }
            },
        )
    })
}

fn species<'a>(network: &'a NetworkResult, name: &str) -> &'a NetworkSpeciesResult {
    network
        .species
        .iter()
        .find(|found| found.name == name)
        .unwrap_or_else(|| panic!("no species {name}"))
}

/// The magnitude of a species' term of one kind.
fn term(found: &NetworkSpeciesResult, kind: TermKind) -> f64 {
    found
        .terms
        .iter()
        .filter(|entry| entry.term.kind == kind)
        .map(|entry| entry.term.plus)
        .sum()
}

fn same(value: &AnswerValue, reference: &qemicore_uq::propagate::Propagated) {
    for (got, wanted) in [
        (value.value, reference.value),
        (value.minus, reference.minus),
        (value.plus, reference.plus),
    ] {
        assert!(
            (got - wanted).abs() <= 1e-13 * wanted.abs().max(1e-12),
            "{}: {got:e} against {wanted:e}",
            value.label
        );
    }
}

fn equilibrium_of(states: &[State; 3]) -> equilibrium::Equilibrium {
    let participants = [
        equilibrium::Participant {
            coefficient: -1,
            state: &states[0],
        },
        equilibrium::Participant {
            coefficient: -1,
            state: &states[1],
        },
        equilibrium::Participant {
            coefficient: 2,
            state: &states[2],
        },
    ];
    equilibrium::run(
        &Ctx::new(),
        &equilibrium::Input {
            participants: &participants,
            combination: Combination::Linear,
        },
    )
    .expect("the relation")
}

#[test]
fn reaction_answers_are_the_relations_called_directly() {
    for (sharing, shared) in [("[]", false), (r#"["basis"]"#, true)] {
        let result = run(&exchange(sharing, ""));
        let found = network(&result);
        let direct = equilibrium_of(&exchange_states(&result, shared));
        let reaction = found.reaction("r1").expect("r1");
        let thermo = reaction.thermodynamics.as_ref().expect("thermodynamics");
        assert_eq!(reaction.equation, "H2 + Li2 -> LiH + LiH");
        assert_eq!(reaction.stoichiometry["LiH"], 2);
        same(&thermo.free_energy, &direct.free_energy);
        same(&thermo.constant, &direct.constant);
        assert!((thermo.enthalpy.value - direct.enthalpy).abs() < 1e-13);
        assert_eq!(thermo.temperature.to_bits(), direct.temperature.to_bits());

        // The interval by hand, from the species' own terms.
        let (h2, li2, lih) = (
            species(found, "H2"),
            species(found, "Li2"),
            species(found, "LiH"),
        );
        let numeric = term(h2, TermKind::Numeric)
            + term(li2, TermKind::Numeric)
            + 2.0 * term(lih, TermKind::Numeric);
        let (b_h2, b_li2, b_lih) = (
            term(h2, TermKind::Basis),
            term(li2, TermKind::Basis),
            term(lih, TermKind::Basis),
        );
        assert!(
            b_h2 > 1e-4 && b_li2 > 1e-4 && b_lih > 1e-4,
            "an extrapolated energy has a basis term"
        );
        let basis = if shared {
            (2.0 * b_lih - b_h2 - b_li2).abs()
        } else {
            2.0 * b_lih + b_h2 + b_li2
        };
        for side in [thermo.free_energy.minus, thermo.free_energy.plus] {
            assert!((side - (basis + numeric)).abs() < 1e-15, "{side:e}");
        }
        // ΔE and ΔH° carry the same sources, so the same interval; their
        // values are the species' own numbers combined.
        let energy = 2.0 * lih.electronic_energy - h2.electronic_energy - li2.electronic_energy;
        assert!((thermo.energy.value - energy).abs() < 1e-12);
        assert_eq!(
            thermo.energy.plus.to_bits(),
            thermo.free_energy.plus.to_bits()
        );
        assert_eq!(
            thermo.enthalpy.minus.to_bits(),
            thermo.free_energy.minus.to_bits()
        );
        let free = 2.0 * lih.gibbs - h2.gibbs - li2.gibbs;
        assert!((thermo.free_energy.value - free).abs() < 1e-12);
        // The single point's energy is the species' energy; the frequency
        // run's is not.
        let single = stored(&result, "LiH.sp");
        assert_eq!(
            lih.electronic_energy.to_bits(),
            single.energy.total.to_bits()
        );
        assert_eq!(lih.energy_run.as_deref(), Some(single.run.id.as_str()));
        assert!(species(found, "LiH-low").electronic_energy > lih.electronic_energy + 0.05);
        // The reverse reaction is the same numbers, signed.
        let back = found
            .reaction("r2")
            .expect("r2")
            .thermodynamics
            .as_ref()
            .expect("r2");
        assert_eq!(
            back.free_energy.value.to_bits(),
            (-thermo.free_energy.value).to_bits()
        );
        assert_eq!(
            back.free_energy.plus.to_bits(),
            thermo.free_energy.minus.to_bits()
        );
    }
}

#[test]
fn a_listed_kind_is_shared_only_at_an_identical_level() {
    let result = run(&exchange(r#"["basis"]"#, ""));
    let found = network(&result);
    assert_eq!(found.sharing.kinds, [TermKind::Basis]);
    // One shared source, carried by the three species whose energies come
    // from the same ladder — and not by the hydrogen at the other ladder,
    // though the request lists its kind too.
    assert_eq!(
        found.sharing.sources.len(),
        1,
        "{:?}",
        found.sharing.sources
    );
    let shared = &found.sharing.sources[0];
    assert_eq!(shared.kind, TermKind::Basis);
    assert_eq!(shared.species, ["H2", "Li2", "LiH"]);
    let level = &species(found, "H2").level_id;
    assert_eq!(shared.id, format!("basis@{level}"));
    assert!(shared.justification.contains(level.as_str()));
    assert_eq!(&species(found, "LiH").level_id, level);
    let other = species(found, "H2-tq");
    assert_ne!(&other.level_id, level);
    assert_ne!(species(found, "LiH-low").level_id, other.level_id);
    assert!(
        other
            .terms
            .iter()
            .any(|entry| entry.term.kind == TermKind::Basis
                && entry.id == format!("basis@{}", other.level_id))
    );
    // So between the two hydrogens nothing cancels: the interval is the sum.
    let relabel = found
        .reaction("r5")
        .expect("r5")
        .thermodynamics
        .as_ref()
        .expect("r5");
    let expected = term(species(found, "H2"), TermKind::Basis)
        + term(other, TermKind::Basis)
        + term(species(found, "H2"), TermKind::Numeric)
        + term(other, TermKind::Numeric);
    assert!((relabel.free_energy.plus - expected).abs() < 1e-15);
    // A numeric term is never listed, so it is always the species' own.
    for name in ["H2", "Li2", "LiH"] {
        assert!(species(found, name).terms.iter().any(|entry| {
            entry.term.kind == TermKind::Numeric
                && !entry.shared
                && entry.id == format!("{name}/numeric")
        }));
    }
    // Without the listing, nothing is shared between species at all.
    let apart = run(&exchange("[]", ""));
    assert!(network(&apart).sharing.sources.is_empty());
    assert!(
        network(&apart)
            .species
            .iter()
            .all(|s| s.terms.iter().all(|t| !t.shared))
    );
    // The second network recomputed nothing but its own answers.
    assert!(
        apart
            .steps
            .iter()
            .all(|step| step.cached || step.prop == "equilibrium")
    );
}

#[test]
fn a_closed_cycle_is_exactly_zero_and_independent_legs_are_not() {
    for sharing in ["[]", r#"["basis"]"#] {
        let result = run(&exchange(sharing, ""));
        let found = network(&result);
        for name in ["there-and-back", "three-legs"] {
            let cycle = found.cycle(name).expect("the cycle");
            assert!(cycle.net.is_empty(), "{name}: closed species by species");
            for value in [&cycle.free_energy, &cycle.enthalpy, &cycle.energy] {
                assert_eq!(value.value.to_bits(), 0.0_f64.to_bits(), "{name}");
                assert_eq!(value.minus.to_bits(), 0.0_f64.to_bits(), "{name}");
                assert_eq!(value.plus.to_bits(), 0.0_f64.to_bits(), "{name}");
            }
            assert!(cycle.closes);
            // The same sum with every leg an independent quantity has the
            // legs' widths added, which is not zero.
            let legs: f64 = cycle
                .reactions
                .iter()
                .map(|leg| {
                    let reaction = found.reaction(leg.trim_start_matches('-')).expect("a leg");
                    let thermo = reaction.thermodynamics.as_ref().expect("thermodynamics");
                    thermo.free_energy.plus.max(thermo.free_energy.minus)
                })
                .sum();
            assert!(
                cycle.independent.plus > 1e-4,
                "{name}: {:e}",
                cycle.independent.plus
            );
            assert!(
                (cycle.independent.plus - legs).abs() < 1e-12,
                "{name}: {:e} against {legs:e}",
                cycle.independent.plus
            );
            assert!(cycle.independent.value.abs() < 1e-12);
        }
        // A cycle that is not closed species by species is a real
        // difference: two records of one molecule at two levels, which do
        // not describe one free energy.
        let open = found.cycle("two-levels").expect("the cycle");
        assert_eq!(open.net.len(), 2);
        assert_eq!((open.net["LiH"], open.net["LiH-low"]), (2, -2));
        let gap = 2.0 * (species(found, "LiH").gibbs - species(found, "LiH-low").gibbs);
        assert!((open.free_energy.value - gap).abs() < 1e-12);
        assert!(open.free_energy.plus > 0.0 && open.free_energy.plus < gap.abs());
        assert!(!open.closes);
    }
}

#[test]
fn a_target_on_a_reaction_quantity_names_the_term_to_shrink() {
    // A factor of two in K is k_BT ln 2, about 0.65 mEh; the budget's basis
    // terms are several times that.
    let result = run(&exchange("[]", r#","target":"factor of 2 in K""#));
    let found = network(&result);
    assert_eq!(found.verdict.targets, 1);
    assert!(!found.verdict.met);
    let unmet = &found.verdict.unmet[0];
    assert_eq!(
        (unmet.reaction.as_str(), unmet.quantity.as_str()),
        ("r1", "K")
    );
    assert_eq!(unmet.requested, "factor of 2 in K");

    // The same assessment made directly on this file's own records.
    let states = exchange_states(&result, false);
    let direct = equilibrium_of(&states);
    let assessed = target::run(
        &Ctx::new(),
        &target::parse("factor of 2 in K").expect("parses"),
        &target::Relation::Equilibrium {
            temperature: direct.temperature,
        },
        &direct.free_energy,
    )
    .expect("assesses");
    assert!(!assessed.met);
    assert!((unmet.tolerance - assessed.tolerance).abs() < 1e-15);
    assert_eq!(unmet.achieved, assessed.achieved);
    let first = &assessed.requirements[0];
    assert_eq!(unmet.source.as_deref(), Some(first.id.as_str()));
    assert_eq!(unmet.current, Some(first.current));
    assert_eq!(unmet.required, first.required);
    // The largest reach on ΔG° is the product's, which enters twice.
    assert_eq!(first.id, "LiH/basis");
    assert_eq!(unmet.species, ["LiH"]);
    assert!(unmet.action.contains("LiH/basis") && unmet.action.contains("Nothing was re-run"));
    assert_eq!(
        found.verdict.next_action.as_deref(),
        Some(unmet.action.as_str())
    );
    // The answer step carries the engine's own warning for it.
    let step = result.step("r1.equilibrium").expect("the answer step");
    assert_eq!(step.status, StepStatus::Warn);
    assert_eq!(step.warnings, ["ANSWER_TARGET_NOT_MET"]);

    // A target the budget meets is met, and the verdict says so.
    let loose = run(&exchange("[]", r#","target":"factor of 1e9 in K""#));
    let verdict = &loose.network.as_ref().expect("a network").verdict;
    assert!(verdict.met && verdict.unmet.is_empty() && verdict.targets == 1);
    assert_eq!(
        loose
            .step("r1.equilibrium")
            .expect("the answer step")
            .status,
        StepStatus::Ok
    );
}

const HCN: &str = "H 0 0 -1.07\nC 0 0 0\nN 0 0 1.16\n";
const HNC: &str = "H 0 0 2.16\nC 0 0 0\nN 0 0 1.17\n";
const BRIDGED: &str = "H 0.0 1.10 0.25\nC 0.0 0.0 0.0\nN 0.0 0.0 1.19\n";

fn isomerisation() -> GraphSpec {
    GraphSpec::from_toml(&format!(
        r#"
[defaults.method]
method = "RHF"
basis = "STO-3G"

[[network.species]]
name = "HCN"
mol = {{ geom = {HCN:?} }}

[[network.species]]
name = "HNC"
mol = {{ geom = {HNC:?} }}

[[network.species]]
name = "TS"
saddle = true
mol = {{ geom = {BRIDGED:?} }}

# The same three runs under second names, for the way back.
[[network.species]]
name = "HCN-again"
frequencies = "HCN.freq"

[[network.species]]
name = "TS-again"
saddle = true
frequencies = "TS.freq"

[[network.reactions]]
name = "forward"
reactants = ["HCN"]
products = ["HNC"]
saddle = "TS"
tunnelling = "wigner"

[[network.reactions]]
name = "back"
reactants = ["HNC"]
products = ["HCN-again"]
saddle = "TS-again"
tunnelling = "wigner"

# And out of the cyanide again, starting from the isocyanide.
[[network.species]]
name = "HNC-again"
frequencies = "HNC.freq"

[[network.reactions]]
name = "out"
reactants = ["HCN-again"]
products = ["HNC-again"]
saddle = "TS"
tunnelling = "wigner"

[[network.mechanisms]]
name = "round-trip"
steps = ["forward", "back"]

[[network.mechanisms]]
name = "from-the-isocyanide"
steps = ["back", "out"]

[[network.mechanisms]]
name = "one-way"
steps = ["forward"]
"#
    ))
    .expect("graph")
}

#[test]
#[allow(clippy::too_many_lines)] // one scenario read top to bottom
fn a_rate_is_transition_state_theory_called_directly_and_the_slow_step_is_a_query() {
    let result = run(&isomerisation());
    let found = network(&result);
    assert_eq!(result.step("TS.opt").expect("the search").prop, "saddle");

    let own = |name: &'static str| move |kind: TermKind| format!("{name}/{}", kind_name(kind));
    let reactant = state("HCN", &stored(&result, "HCN.freq"), None, &own("HCN"));
    let product = state("HNC", &stored(&result, "HNC.freq"), None, &own("HNC"));
    let saddle_run = stored(&result, "TS.freq");
    let saddle = state("TS", &saddle_run, None, &own("TS"));
    let block = saddle_run.freq.as_ref().expect("frequencies");
    assert_eq!(block.imaginary, 1);
    let direct = tst::run(
        &Ctx::new(),
        &tst::Input {
            reactants: std::slice::from_ref(&reactant),
            saddle: &saddle,
            products: Some(std::slice::from_ref(&product)),
            molecularity: 1,
            imaginary_wavenumber: block.wavenumbers[0],
            symmetry: tst::Symmetry::InPartitionFunctions,
            tunnelling: tst::Tunnelling::Wigner,
            combination: Combination::Linear,
        },
    )
    .expect("the relation");
    let forward = found.reaction("forward").expect("forward");
    let rate = forward.rate.as_ref().expect("a rate");
    same(&rate.constant, &direct.constant);
    same(
        &rate.free_energy_of_activation,
        &direct.free_energy_of_activation,
    );
    assert_eq!(rate.constant.units, "s^-1");
    assert_eq!(rate.tunnelling, "wigner");
    assert!(rate.transmission > 1.0);
    assert_eq!(rate.saddle, "TS");
    assert_eq!(
        species(found, "TS").imaginary_wavenumber,
        Some(block.wavenumbers[0])
    );

    // One step: it limits, and there is nothing to decide between.
    let single = found.rate_limiting("one-way").expect("a mechanism");
    assert_eq!(single.limiting.reaction, "forward");
    assert!(single.decided && single.runner_up.is_none());
    let barrier = species(found, "TS").gibbs - species(found, "HCN").gibbs;
    assert!((single.limiting.span.value - barrier).abs() < 1e-12);
    assert!((single.limiting.span.value - rate.free_energy_of_activation.value).abs() < 1e-12);

    // There and back over the same saddle: the largest span is the saddle
    // above HCN, the most stable state before it — for the way back too,
    // whose own reactant HNC lies higher. Two spans of one size over two
    // records of one run cannot be told apart, and the result says so.
    let trip = found.rate_limiting("round-trip").expect("a mechanism");
    assert_eq!(trip.limiting.resting_state, "HCN");
    assert!((trip.limiting.span.value - barrier).abs() < 1e-12);
    let second = trip.runner_up.as_ref().expect("a second saddle");
    assert_ne!(second.reaction, trip.limiting.reaction);
    assert_eq!(second.resting_state, "HCN");
    assert!(trip.margin.as_ref().expect("a margin").value.abs() < 1e-12);
    assert!(!trip.decided);
    assert!(trip.rule.contains("most stable state that precedes it"));
    // The way back from HNC is downhill of the way out, so the forward
    // step has the smaller rate constant.
    let back = found
        .reaction("back")
        .expect("back")
        .rate
        .as_ref()
        .expect("a rate");
    assert!(back.constant.value > rate.constant.value);
    let mechanism = found
        .mechanisms
        .iter()
        .find(|m| m.name == "round-trip")
        .expect("round-trip");
    assert_eq!(mechanism.slowest_step.as_deref(), Some("forward"));

    // Starting from the isocyanide the path falls into the cyanide and has
    // to climb out of it: the second step limits, measured not from where
    // the mechanism starts but from the deeper intermediate, and the budget
    // separates it from the first by the isomers' own free-energy gap.
    let decided = found
        .rate_limiting("from-the-isocyanide")
        .expect("a mechanism");
    assert_eq!(decided.limiting.reaction, "out");
    assert_eq!(decided.limiting.resting_state, "HCN-again");
    assert!((decided.limiting.span.value - barrier).abs() < 1e-12);
    let first = decided.runner_up.as_ref().expect("the first step");
    assert_eq!(
        (first.reaction.as_str(), first.resting_state.as_str()),
        ("back", "HNC")
    );
    let reverse = species(found, "TS").gibbs - species(found, "HNC").gibbs;
    assert!((first.span.value - reverse).abs() < 1e-12);
    let margin = decided.margin.as_ref().expect("a margin");
    let gap = species(found, "HNC").gibbs - species(found, "HCN").gibbs;
    assert!((margin.value - gap).abs() < 1e-12 && gap > 0.02);
    assert!(margin.minus < 1e-6 && decided.decided);
    let downhill = found
        .mechanisms
        .iter()
        .find(|m| m.name == "from-the-isocyanide")
        .expect("the mechanism");
    assert_eq!(downhill.slowest_step.as_deref(), Some("out"));
    assert!(
        downhill.profile[2].free_energy.value < 0.0,
        "the intermediate lies below"
    );
    assert_eq!(mechanism.profile.len(), 5);
    assert_eq!(
        mechanism.profile[0].free_energy.value.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(mechanism.profile[1].kind, "saddle");
    let hnc = species(found, "HNC").gibbs - species(found, "HCN").gibbs;
    assert!((mechanism.profile[2].free_energy.value - hnc).abs() < 1e-12);
    assert!(mechanism.profile[4].free_energy.value.abs() < 1e-12);
}

#[test]
fn malformed_networks_are_refused_by_name_before_anything_runs() {
    let refusal = |network: &str| {
        let spec = GraphSpec::from_json(&format!(
            r#"{{"defaults":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},"network":{network}}}"#
        ))
        .expect("parses");
        let mut fresh = SqliteStore::in_memory().expect("store");
        let error = graph::execute(&Ctx::new(), &spec, Some(&mut fresh)).expect_err("refused");
        assert!(fresh.is_empty().expect("len"), "nothing ran");
        error
    };
    let h2 = format!(r#"{{"name":"H2","mol":{{"geom":{H2:?}}}}}"#);
    let lih = format!(r#"{{"name":"LiH","mol":{{"geom":{LIH:?}}}}}"#);
    let unbalanced = refusal(&format!(
        r#"{{"species":[{h2},{lih}],
            "reactions":[{{"name":"r","reactants":["H2"],"products":["LiH"]}}]}}"#
    ));
    assert_eq!(unbalanced.code(), "INVALID_INPUT");
    let text = unbalanced.to_string();
    assert!(
        text.contains("not balanced") && text.contains("H2") && text.contains("H1 Li1"),
        "{text}"
    );
    let charged = refusal(&format!(
        r#"{{"species":[{h2},{{"name":"H2+","mol":{{"geom":{H2:?},"charge":1,"mult":2}}}}],
            "reactions":[{{"name":"r","reactants":["H2"],"products":["H2+"]}}]}}"#
    ));
    assert!(charged.to_string().contains("charge 0") && charged.to_string().contains("charge 1"));
    for (network, message) in [
        (
            format!(
                r#"{{"species":[{h2}],"reactions":[{{"name":"r","reactants":["H2"],"products":["He"]}}]}}"#
            ),
            "no species \"He\"",
        ),
        (
            format!(
                r#"{{"species":[{h2},{lih}],"reactions":[{{"name":"r","reactants":["H2"],"products":["H2"]}}]}}"#
            ),
            "no net change",
        ),
        (
            format!(
                r#"{{"species":[{h2},{lih}],"reactions":[{{"name":"r","reactants":["H2"],"products":["LiH"],"saddle":"LiH"}}]}}"#
            ),
            "declared with saddle = true",
        ),
        (
            format!(
                r#"{{"species":[{h2},{lih}],"reactions":[{{"name":"r","reactants":["H2"],"products":["LiH"],"rate_target":"factor of 2 in k"}}]}}"#
            ),
            "names no saddle",
        ),
        (
            format!(r#"{{"species":[{{"name":"H2","mol":{{"geom":{H2:?}}},"frequencies":"x"}}]}}"#),
            "exactly one of the two",
        ),
        (format!(r#"{{"species":[{h2},{h2}]}}"#), "used twice"),
        (
            format!(r#"{{"species":[{h2}],"error_sharing":["vibes"]}}"#),
            "not an error-term kind",
        ),
        (
            format!(r#"{{"species":[{h2}],"cycles":[{{"name":"c","reactions":["nowhere"]}}]}}"#),
            "no reaction \"nowhere\"",
        ),
        (
            format!(r#"{{"species":[{h2},{{"name":"X","frequencies":"nowhere"}}]}}"#),
            "the graph has no step of that name",
        ),
        (
            format!(r#"{{"species":[{h2},{{"name":"X","frequencies":"H2.opt"}}]}}"#),
            "as a frequencies step",
        ),
    ] {
        let error = refusal(&network);
        assert!(error.to_string().contains(message), "{message}: {error}");
    }
}

#[test]
fn a_species_that_fails_blocks_its_reactions_and_nothing_else() {
    // One SCF iteration: the lithium hydride's optimisation fails as a job.
    let spec = GraphSpec::from_json(&format!(
        r#"{{
          "defaults":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},
          "step":[
            {{"name":"bad.opt","mol":{{"geom":{LIH:?}}},"task":{{"prop":"optimize"}},
              "engine":{{"max_iterations":1,"guess":"core"}}}},
            {{"name":"bad.freq","geometry_from":"bad.opt","task":{{"prop":"frequencies"}}}}
          ],
          "network":{{
            "species":[
              {{"name":"H2","mol":{{"geom":{H2:?}}}}},
              {{"name":"Li2","mol":{{"geom":{LI2:?}}}}},
              {{"name":"LiH","frequencies":"bad.freq"}},
              {{"name":"H2-again","frequencies":"H2.freq"}}
            ],
            "reactions":[
              {{"name":"dead","reactants":["H2","Li2"],"products":["LiH","LiH"],
                "target":"1 kcal/mol"}},
              {{"name":"alive","reactants":["H2"],"products":["H2-again"]}}
            ],
            "cycles":[{{"name":"c","reactions":["dead","-dead"]}}]
          }}
        }}"#
    ))
    .expect("graph");
    let mut fresh = SqliteStore::in_memory().expect("store");
    let result = graph::execute(&Ctx::new(), &spec, Some(&mut fresh)).expect("runs");
    assert_eq!(result.status, Status::Fail);
    let found = result.network.as_ref().expect("a network");
    let dead = found.reaction("dead").expect("dead");
    assert!(dead.thermodynamics.is_none());
    assert_eq!(dead.blocked_by, ["bad.opt"]);
    assert_eq!(
        result.step("dead.equilibrium").expect("the step").status,
        StepStatus::Blocked
    );
    assert!(
        found
            .reaction("alive")
            .expect("alive")
            .thermodynamics
            .is_some()
    );
    assert!(found.species.iter().all(|s| s.name != "LiH"));
    let cycle = found.cycle("c").expect("the cycle");
    assert_eq!(cycle.blocked_by, ["bad.opt"]);
    assert!(!cycle.closes);
    assert!(!found.verdict.met);
    assert!(found.verdict.unmet[0].action.contains("not computed"));
}

// ---------------------------------------------------------------------------
// Climbing the accuracy contract at graph level: `[network] climb = true`.
//
// The reference for a climb is **the graph it writes, written by hand**: the
// same species steps, each re-run species bound for its energy to a single
// point that carries `task.level` — the one level its group of targets runs
// at — and `task.target`, the tolerance, run without `climb`. The climb's
// network must equal that graph's, and each single point the job written out
// here by hand, to the bit. The level is checked against the contract's own
// claim for it, taken once for the reaction and not once per species.
// ---------------------------------------------------------------------------

/// `H2 + Li2 → 2 LiH`, every species optimised and vibrated at RHF/STO-3G —
/// a pinned level, which the contract claims nothing for — with a target on
/// `K`, climbing or not.
fn climbing(target: &str, climb: Option<bool>) -> GraphSpec {
    let climb = climb.map_or_else(String::new, |climb| format!(r#""climb":{climb},"#));
    GraphSpec::from_json(&format!(
        r#"{{
          "network":{{
            {climb}
            "level":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},
            "species":[
              {{"name":"H2","mol":{{"geom":{H2:?}}}}},
              {{"name":"Li2","mol":{{"geom":{LI2:?}}}}},
              {{"name":"LiH","mol":{{"geom":{LIH:?}}}}}
            ],
            "reactions":[
              {{"name":"r1","reactants":["H2","Li2"],"products":["LiH","LiH"],
                "target":{target:?}}}
            ]
          }}
        }}"#
    ))
    .expect("graph")
}

/// What a rung claims for the species of these networks: closed shells of
/// the first row, every one.
fn claim_at(rung: &qemicore::workflow::contract::Rung) -> f64 {
    use qemicore::workflow::contract::{JobClass, Row, SpinClass, effective_error_in};
    effective_error_in(
        rung,
        JobClass {
            spin: Some(SpinClass::ClosedShell),
            row: Some(Row::FirstRow),
        },
    )
}

/// A tolerance on `r1`'s governing energy, in Hartree, just loose enough for
/// the cheapest rung of the ladder: its claim on a relative energy, and five
/// per cent. Under the split rule the reaction's four species each needed
/// this much, so the target had to be four times it.
fn loose_tolerance() -> f64 {
    claim_at(&qemicore::workflow::contract::LADDER[0]) * 1.05
}

fn loose_target() -> String {
    format!("{} Ha", loose_tolerance())
}

/// One store for the climbs below: they share the first pass.
fn climb_store() -> std::sync::MutexGuard<'static, SqliteStore> {
    static STORE: OnceLock<std::sync::Mutex<SqliteStore>> = OnceLock::new();
    STORE
        .get_or_init(|| std::sync::Mutex::new(SqliteStore::in_memory().expect("store")))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn climb_run(spec: &GraphSpec) -> GraphResult {
    let mut store = climb_store();
    graph::execute(&Ctx::new(), spec, Some(&mut *store)).expect("runs")
}

/// A network with its climb report left out, as JSON: what the same graph
/// written by hand without `climb` gives.
fn without_climb(found: &NetworkResult) -> String {
    let mut copy = found.clone();
    copy.climb = None;
    serde_json::to_string(&copy).expect("serializes")
}

/// **Without `climb`, nothing moves.** `climb = false` is the document
/// without it: one identity, one serialisation, and a result with no climb
/// report — every existing network keeps its run ids and its bits. With
/// `climb = true` the identity is another, and the plan counts the most
/// jobs the climb can add: one single point per species, one answer step.
#[test]
fn a_network_that_does_not_climb_is_unchanged() {
    let target = loose_target();
    let absent = graph::check(&climbing(&target, None)).expect("checks");
    let off = graph::check(&climbing(&target, Some(false))).expect("checks");
    let on = graph::check(&climbing(&target, Some(true))).expect("checks");
    assert_eq!(absent.hash(), off.hash());
    assert_ne!(absent.hash(), on.hash());
    assert!(
        !climbing(&target, Some(false))
            .to_json()
            .expect("json")
            .contains("climb")
    );
    let plan = graph::plan(&Ctx::new(), &climbing(&target, Some(true))).expect("plans");
    assert_eq!(plan.climb_jobs, Some(3 + 1));
    assert!(plan.statement.contains("climb_jobs"));
    let unclimbed = graph::plan(&Ctx::new(), &climbing(&target, None)).expect("plans");
    assert_eq!(unclimbed.climb_jobs, None);

    let result = climb_run(&climbing(&target, Some(false)));
    let found = network(&result);
    assert!(found.climb.is_none());
    // The budget of pinned levels meets the target; the contract has no
    // claim on them, which is what a climb would act on and this run does
    // not.
    assert!(found.verdict.met);
    assert!(result.steps.iter().all(|step| {
        !step
            .name
            .ends_with(qemicore::workflow::network::CLIMB_SUFFIX)
    }));
}

/// **A climb re-runs the species at one level, and is the graph it writes
/// run by hand.** The first pass is at a pinned level, so no species carries
/// a claim and the target is not met under the contract. The tolerance is
/// just above the cheapest rung's claim on a relative energy, so the
/// reaction is run there — every species at that one level, as
/// `<species>.climb` with `task.level` and the whole tolerance as
/// `task.target` — and the claim is taken once: under the split rule this
/// tolerance, a quarter of what four species needed, was refused. The
/// network after the climb equals, to the bit, the network of the graph
/// written here by hand with those single points bound; each single point is
/// the energy job written here by hand, run id and energy alike; and the
/// target is met under the contract afterwards.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the climb, each single point against its job by hand, then the graph by hand"
)]
fn a_climb_is_the_graph_it_writes_run_by_hand() {
    let cheapest = qemicore::workflow::contract::key(&qemicore::workflow::contract::LADDER[0]);
    let target = loose_target();
    let result = climb_run(&climbing(&target, Some(true)));
    let found = network(&result);
    let climb = found.climb.as_ref().expect("a climb report");
    assert!(climb.rule.contains("run at one level"), "{}", climb.rule);
    assert!(climb.rule.contains("share a species"), "{}", climb.rule);
    assert!(climb.before.met, "the first pass meets the budget");
    let r1 = &climb.reactions[0];
    assert_eq!((r1.reaction.as_str(), r1.quantity.as_str()), ("r1", "K"));
    let tolerance = r1.before.as_ref().expect("a first-pass verdict").tolerance;
    let parsed = loose_tolerance();
    assert!((tolerance - parsed).abs() <= 1e-15 * parsed, "{tolerance}");
    // Not divided between the species.
    assert_eq!(
        r1.species_tolerance.map(f64::to_bits),
        Some(tolerance.to_bits())
    );
    let before = r1.before.as_ref().expect("before");
    assert!(!before.met);
    assert_eq!(before.unclaimed, ["H2", "Li2", "LiH"]);
    assert!(r1.climbed, "{:?}", r1.reason);
    assert_eq!(r1.level.as_deref(), Some(cheapest.as_str()));
    let after = r1.after.as_ref().expect("after");
    assert!(after.met && after.unclaimed.is_empty(), "{after:?}");
    assert_eq!(after.level.as_deref(), Some(cheapest.as_str()));
    // The claim once: the level's, not four of them.
    let claimed = after.claimed.expect("a claim");
    assert_eq!(
        claimed.to_bits(),
        claim_at(&qemicore::workflow::contract::LADDER[0]).to_bits()
    );
    assert!(claimed <= tolerance && 4.0 * claimed > tolerance);

    // The single points, each against the job written out here by hand.
    let text = format!("{tolerance} Ha");
    let mut store = climb_store();
    for name in ["H2", "Li2", "LiH"] {
        let climbed = climb
            .species
            .iter()
            .find(|species| species.name == name)
            .expect("re-run");
        assert_eq!(climbed.refused, None);
        assert_eq!(climbed.tolerance.to_bits(), tolerance.to_bits());
        assert_eq!(climbed.target, text);
        assert_eq!(
            climbed.step.as_deref(),
            Some(format!("{name}.climb").as_str())
        );
        assert_eq!(climbed.reactions, ["r1"]);
        assert!(climbed.claim.expect("a claim") <= tolerance);
        assert_eq!(climbed.contract_met, Some(true));
        assert!(
            climbed.escalated_from.is_empty(),
            "a named level climbs to no other"
        );
        let optimised = qemicore::workflow::store::execute_cached(
            &Ctx::new(),
            result
                .step(&format!("{name}.opt"))
                .and_then(|step| step.job.as_ref())
                .expect("the optimisation's job"),
            Some(&mut *store),
        )
        .expect("a lookup");
        let block = optimised.opt.as_ref().expect("a structure");
        let by_hand = JobSpec::from_json(
            &serde_json::json!({
                "mol": {
                    "geom": qemicore::workflow::graph::geometry_text(&block.symbols, &block.geometry),
                    "format": "xyz",
                },
                "task": { "prop": "energy", "target": text, "level": cheapest },
            })
            .to_string(),
        )
        .expect("job");
        let single =
            qemicore::workflow::store::execute_cached(&Ctx::new(), &by_hand, Some(&mut *store))
                .expect("runs");
        assert!(
            single.run.cached,
            "{name}: the climb's single point is in the store"
        );
        assert_eq!(Some(single.run.id.clone()), climbed.run_id, "{name}");
        assert_eq!(Some(single.plan.level.clone()), climbed.level, "{name}");
        assert_eq!(single.plan.level, cheapest, "{name}");
        let record = climb
            .steps
            .iter()
            .find(|step| step.name == format!("{name}.climb"))
            .expect("the step");
        assert_eq!(
            record.energy.map(f64::to_bits),
            Some(single.energy.total.to_bits())
        );
        assert_eq!(record.job.as_ref(), Some(&by_hand), "{name}");
        println!(
            "{name}: tolerance {tolerance:.4e} Eh -> {} (claim {:.4e} Eh), run {}",
            single.plan.level,
            climbed.claim.unwrap_or(f64::NAN),
            single.run.id
        );
    }
    drop(store);

    // The graph the climb writes, written out here by hand, without climb.
    let steps: Vec<serde_json::Value> = [("H2", H2), ("Li2", LI2), ("LiH", LIH)]
        .into_iter()
        .flat_map(|(name, geom)| {
            let level = serde_json::json!({ "method": "RHF", "basis": "STO-3G" });
            [
                serde_json::json!({ "name": format!("{name}.opt"), "mol": { "geom": geom },
                    "task": { "prop": "optimize" }, "method": level }),
                serde_json::json!({ "name": format!("{name}.freq"),
                    "geometry_from": format!("{name}.opt"),
                    "task": { "prop": "frequencies" }, "method": level }),
                serde_json::json!({ "name": format!("{name}.climb"),
                    "geometry_from": format!("{name}.opt"),
                    "task": { "prop": "energy", "target": text, "level": cheapest } }),
            ]
        })
        .collect();
    let bound: Vec<serde_json::Value> = ["H2", "Li2", "LiH"]
        .into_iter()
        .map(|name| {
            serde_json::json!({ "name": name, "frequencies": format!("{name}.freq"),
                "energy": format!("{name}.climb") })
        })
        .collect();
    let by_hand = GraphSpec::from_json(
        &serde_json::json!({
            "step": steps,
            "network": {
                "species": bound,
                "reactions": [{ "name": "r1", "reactants": ["H2", "Li2"],
                    "products": ["LiH", "LiH"], "target": target }],
            },
        })
        .to_string(),
    )
    .expect("graph");
    let hand = climb_run(&by_hand);
    let reference = network(&hand);
    assert_eq!(without_climb(found), without_climb(reference));
    // Climbing again from where the contract put the species — the same
    // single points under other step names, since `<species>.climb` is the
    // climb's own — re-runs nothing: every energy already came from one
    // level under the contract, and the target is met under it.
    let renamed = by_hand
        .to_json()
        .expect("json")
        .replace(".climb", ".targeted");
    let mut again = GraphSpec::from_json(&renamed).expect("graph");
    again.network.as_mut().expect("network").climb = true;
    let settled = climb_run(&again);
    let report = network(&settled).climb.as_ref().expect("a report");
    assert!(report.steps.is_empty() && report.species.is_empty());
    let settled_r1 = &report.reactions[0];
    assert!(settled_r1.before.as_ref().expect("before").met);
    assert!(!settled_r1.climbed);
    assert!(
        settled_r1
            .reason
            .as_deref()
            .is_some_and(|reason| reason.contains("met under the contract on the first pass"))
    );
}

/// **A target no level reaches is refused by name, and nothing moves.** A
/// factor of two in `K` is `k_BT ln 2`, about 0.4 kcal/mol on the governing
/// energy, below every level's claim on a relative energy — the tolerance is
/// whole, not a quarter of it, and it is still out of reach. The reaction is
/// named with the contract's refusal and the narrowest claim there is, is
/// not climbed and keeps its first-pass verdict; no species is re-run; and
/// the network is the one the same graph gives without `climb`.
#[test]
fn an_unreachable_target_is_refused_by_name() {
    let result = climb_run(&climbing("factor of 2 in K", Some(true)));
    let found = network(&result);
    let climb = found.climb.as_ref().expect("a climb report");
    assert!(climb.steps.is_empty() && climb.species.is_empty());
    let r1 = &climb.reactions[0];
    assert!(!r1.climbed && r1.after.is_none() && r1.level.is_none());
    let reason = r1.reason.as_deref().expect("a reason");
    assert!(
        reason.starts_with("TARGET_UNREACHABLE")
            && reason.contains("the narrowest claim of a level every species")
            && reason.contains("CCSD(T)/cc-pVDZ")
            && reason.contains("first-pass verdict stands"),
        "{reason}"
    );
    let plain = climb_run(&climbing("factor of 2 in K", None));
    assert_eq!(without_climb(found), without_climb(network(&plain)));
}

/// **A climb runs each species once; own terms that push a target past its
/// tolerance are reported, not climbed.** The tolerance is the cheapest
/// rung's claim and a billionth of a millihartree: the rung is chosen on its
/// claim, and its runs' own terms — convergence residues of every species,
/// times `|ν|` — are then more than that margin. The reaction is reported
/// climbed at that level and not met, with the margin and what to ask for;
/// nothing is run a second time, so the jobs stay within the plan's
/// `climb_jobs`.
#[test]
fn own_terms_that_push_a_target_past_are_reported_and_nothing_runs_twice() {
    use qemicore::workflow::contract::{LADDER, key};
    let cheapest = key(&LADDER[0]);
    let tolerance = claim_at(&LADDER[0]) + 1e-12;
    let spec = climbing(&format!("{tolerance} Ha"), Some(true));
    let bound = graph::plan(&Ctx::new(), &spec)
        .expect("plans")
        .climb_jobs
        .expect("a bound");
    // Its own store: a named level's run id does not depend on the target,
    // so these single points would replace, mid-test, the ones another
    // climb of this file holds its own to.
    let mut fresh = SqliteStore::in_memory().expect("store");
    let result = graph::execute(&Ctx::new(), &spec, Some(&mut fresh)).expect("runs");
    let found = network(&result);
    let climb = found.climb.as_ref().expect("a climb report");
    let r1 = &climb.reactions[0];
    assert!(r1.climbed);
    assert_eq!(r1.level.as_deref(), Some(cheapest.as_str()));
    let after = r1.after.as_ref().expect("after");
    assert!(!after.met, "{after:?}");
    assert_eq!(after.level.as_deref(), Some(cheapest.as_str()));
    let claimed = after.claimed.expect("a claim");
    let own = after.achieved.expect("the runs' own terms");
    assert!(claimed <= after.tolerance && own > 0.0 && claimed + own > after.tolerance);
    let reason = r1.reason.as_deref().expect("a reason");
    assert!(
        reason.contains("runs each species once") && reason.contains("tighter by that margin"),
        "{reason}"
    );
    assert_eq!(climb.species.len(), 3);
    for species in &climb.species {
        assert_eq!(species.level.as_deref(), Some(cheapest.as_str()));
        assert_eq!(species.refused, None);
    }
    assert!(
        climb.steps.len() <= bound,
        "{} steps, {bound} planned",
        climb.steps.len()
    );
    println!("at {cheapest}: own terms {own:.3e} Eh past a margin of 1e-12");
}

/// Three reactions over five species: `r1` and `r2` share all of theirs,
/// `r3` shares none with them.
fn shared(loose: &str, tight: &str) -> GraphSpec {
    GraphSpec::from_json(&format!(
        r#"{{
          "network":{{
            "climb":true,
            "level":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},
            "species":[
              {{"name":"H2","mol":{{"geom":{H2:?}}}}},
              {{"name":"Li2","mol":{{"geom":{LI2:?}}}}},
              {{"name":"LiH","mol":{{"geom":{LIH:?}}}}},
              {{"name":"HCN","mol":{{"geom":{HCN:?}}}}},
              {{"name":"HNC","mol":{{"geom":{HNC:?}}}}}
            ],
            "reactions":[
              {{"name":"r1","reactants":["H2","Li2"],"products":["LiH","LiH"],
                "target":{loose:?}}},
              {{"name":"r2","reactants":["LiH","LiH"],"products":["H2","Li2"],
                "target":{tight:?}}},
              {{"name":"r3","reactants":["HCN"],"products":["HNC"],
                "target":{loose:?}}}
            ]
          }}
        }}"#
    ))
    .expect("graph")
}

/// **Targets that share a species run at one level; a target that shares
/// none keeps its own.** `r1` asks loosely and `r2`, over the same species,
/// more tightly: a species has one energy, so both are run at the level
/// `r2` needs, and `r1` is not left with two levels in it or at a level of
/// its own. `r3` shares no species with them and is run at the cheapest
/// level its loose target allows. Every species ran at exactly one level,
/// and each target's claim is that level's, once.
#[test]
fn targets_that_share_a_species_climb_together() {
    use qemicore::workflow::contract::{LADDER, key};
    let cheapest = key(&LADDER[0]);
    let loose = loose_tolerance();
    // Below the cheapest rung's claim, above the narrowest second-order one.
    let second = LADDER
        .iter()
        .find(|rung| rung.method == "MP2" && rung.basis == "cc-pVDZ")
        .expect("the rung");
    let tight = claim_at(second) * 1.02;
    assert!(tight < claim_at(&LADDER[0]));
    let mut fresh = SqliteStore::in_memory().expect("store");
    let result = graph::execute(
        &Ctx::new(),
        &shared(&format!("{loose} Ha"), &format!("{tight} Ha")),
        Some(&mut fresh),
    )
    .expect("runs");
    let found = network(&result);
    let climb = found.climb.as_ref().expect("a climb report");
    let reaction = |name: &str| {
        climb
            .reactions
            .iter()
            .find(|reaction| reaction.reaction == name)
            .expect("a target")
    };
    let (r1, r2, r3) = (reaction("r1"), reaction("r2"), reaction("r3"));
    for target in [r1, r2, r3] {
        assert!(target.climbed, "{}: {:?}", target.reaction, target.reason);
        let after = target.after.as_ref().expect("after");
        assert!(after.met, "{}: {after:?}", target.reaction);
        assert!(after.levels.is_empty(), "one level: {after:?}");
        assert_eq!(after.level, target.level);
        assert!(after.claimed.expect("a claim") <= after.tolerance);
    }
    // One group, one level: the one the tighter target needs.
    let level = r2.level.clone().expect("a level");
    assert_eq!(r1.level.as_deref(), Some(level.as_str()));
    assert_ne!(level, cheapest, "the cheapest rung does not hold r2");
    // The loose target alone would have run at the cheapest; it does, where
    // it shares no species with a tighter one.
    assert_eq!(r3.level.as_deref(), Some(cheapest.as_str()));
    println!("r1, r2 at {level}; r3 at {cheapest}");
    for species in &climb.species {
        assert_eq!(species.refused, None, "{}", species.name);
        let own = if ["HCN", "HNC"].contains(&species.name.as_str()) {
            &cheapest
        } else {
            &level
        };
        assert_eq!(species.level.as_ref(), Some(own), "{}", species.name);
        // The single point is held to the tightest target the species is in.
        let held = if own == &cheapest { loose } else { tight };
        assert!(
            (species.tolerance - held).abs() <= 1e-15 * held,
            "{}: {}",
            species.name,
            species.tolerance
        );
        assert_eq!(species.contract_met, Some(true), "{}", species.name);
    }
    assert_eq!(climb.species.len(), 5);
    let shared: Vec<&str> = climb
        .species
        .iter()
        .filter(|species| species.reactions == ["r1", "r2"])
        .map(|species| species.name.as_str())
        .collect();
    assert_eq!(shared, ["H2", "Li2", "LiH"]);
}

/// **A climb does not see the thread count.** The same climbing network,
/// each time through a fresh store, at one and at three threads: every
/// step, every single point and the network after the climb are the same to
/// the bit.
#[test]
fn a_climb_does_not_depend_on_the_thread_count() {
    let target = loose_target();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let mut fresh = SqliteStore::in_memory().expect("store");
                graph::execute(
                    &Ctx::new(),
                    &climbing(&target, Some(true)),
                    Some(&mut fresh),
                )
                .expect("runs")
            })
    };
    let steady = |result: &GraphResult| {
        let mut copy = network(result).clone();
        if let Some(climb) = copy.climb.as_mut() {
            for step in &mut climb.steps {
                step.wall_seconds = 0.0;
            }
        }
        serde_json::to_string(&copy).expect("serializes")
    };
    let one = run(1);
    let three = run(3);
    assert!(
        network(&one)
            .climb
            .as_ref()
            .is_some_and(|c| !c.steps.is_empty())
    );
    assert_eq!(steady(&one), steady(&three));
    for (a, b) in one.steps.iter().zip(&three.steps) {
        assert_eq!(a.run_id, b.run_id, "{}", a.name);
        assert_eq!(
            a.energy.map(f64::to_bits),
            b.energy.map(f64::to_bits),
            "{}",
            a.name
        );
    }
}
