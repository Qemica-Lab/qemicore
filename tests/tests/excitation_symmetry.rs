//! The symmetry label of an excited state (`task.irreps` on an excitation
//! job).
//!
//! In an abelian group the spatial part of a state transforms as the product
//! of the irreps of any occupied–virtual pair that carries it — and, for an
//! EOM-CCSD state, of any double excitation in it — so the label is read off
//! the amplitudes a state already lists. These tests hold the labels to
//! facts that do not depend on the labelling: the dipole selection rules. A
//! transition from a totally symmetric ground state has an oscillator
//! strength only if the state transforms as x, y or z.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, ExcitationsInfo, Status};
use qemicore::workflow;

const FORMALDEHYDE: &str = "C 0 0 0\\nO 0 0 1.205\\nH 0 0.943 -0.587\\nH 0 -0.943 -0.587";
const ETHYLENE: &str = "C 0 0 0.6695\\nC 0 0 -0.6695\\nH 0 0.9289 1.2321\\nH 0 -0.9289 1.2321\\nH 0 0.9289 -1.2321\\nH 0 -0.9289 -1.2321";

fn run(geometry: &str, method: &str, task: &str) -> CalcResult {
    let json = format!(r#"{{"mol":{{"geom":"{geometry}"}},"method":{method},"task":{task}}}"#);
    let spec = JobSpec::from_json(&json).expect("spec");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn states(result: &CalcResult) -> &ExcitationsInfo {
    result.excitations.as_ref().expect("excitations")
}

const HF: &str = r#"{"method":"RHF","basis":"6-31G"}"#;

/// **Formaldehyde, C2v.** The lowest singlet is n→π*, the textbook ¹A₂ state,
/// dipole-forbidden; π→π* is ¹A₁ and bright. A₂ holds no component of the
/// dipole, so every A₂ state is dark and no bright state is A₂ — whichever of
/// the two mirror planes the frame calls B₁.
#[test]
fn formaldehyde_states_obey_the_c2v_selection_rule() {
    let result = run(
        FORMALDEHYDE,
        HF,
        r#"{"prop":"excitations","irreps":true,"excitations":{"roots":6}}"#,
    );
    let block = states(&result);
    assert_eq!(block.symmetry_group.as_deref(), Some("C2v"));
    assert_eq!(block.states.len(), 6);
    assert_eq!(block.states[0].symmetry.as_deref(), Some("A2"), "n→π*");
    let mut dark = 0;
    let mut totally_symmetric_bright = 0;
    for state in &block.states {
        let label = state.symmetry.as_deref().expect("a label");
        assert!(["A1", "A2", "B1", "B2"].contains(&label), "{label}");
        let strength = state.oscillator_strength.expect("singlet");
        if label == "A2" {
            assert!(strength < 1e-10, "an A2 state with f = {strength}");
            dark += 1;
        }
        if strength > 1e-6 {
            assert_ne!(label, "A2");
        }
        if label == "A1" && strength > 0.1 {
            totally_symmetric_bright += 1;
        }
    }
    assert!(dark >= 2, "the two n→π*-type states");
    assert_eq!(totally_symmetric_bright, 1, "π→π*");
}

/// **Ethylene, D2h.** The dipole is ungerade, so a state reached from the
/// gerade ground state with any intensity is ungerade and every gerade state
/// is dark. Parity does not depend on how the axes are named. The same holds
/// for the Kohn–Sham response, and a triplet has the label of the singlet
/// built on the same orbital pair.
#[test]
fn ethylene_states_obey_the_parity_rule() {
    for (method, task) in [
        (
            HF,
            r#"{"prop":"excitations","irreps":true,"excitations":{"roots":8}}"#,
        ),
        (
            r#"{"method":"RHF","basis":"6-31G","functional":"PBE0"}"#,
            r#"{"prop":"excitations","irreps":true,"excitations":{"roots":8,"spin":"both"}}"#,
        ),
    ] {
        let result = run(ETHYLENE, method, task);
        let block = states(&result);
        assert_eq!(block.symmetry_group.as_deref(), Some("D2h"));
        let mut gerade = 0;
        let mut bright = 0;
        for state in &block.states {
            let label = state.symmetry.as_deref().expect("a label");
            assert!(label.ends_with('g') || label.ends_with('u'), "{label}");
            let Some(strength) = state.oscillator_strength else {
                continue; // a triplet: spin-forbidden whatever its symmetry
            };
            if label.ends_with('g') {
                assert!(strength < 1e-10, "{label} with f = {strength}");
                gerade += 1;
            }
            if strength > 1e-6 {
                assert!(label.ends_with('u'), "a bright {label} state");
                bright += 1;
            }
        }
        assert!(
            gerade >= 1 && bright >= 1,
            "{gerade} gerade, {bright} bright"
        );
        // Singlet and triplet of one orbital pair share the spatial symmetry.
        for triplet in block.states.iter().filter(|s| s.spin == "triplet") {
            let pair = &triplet.contributions[0];
            if let Some(singlet) = block.states.iter().find(|s| {
                s.spin == "singlet"
                    && s.contributions[0].occupied == pair.occupied
                    && s.contributions[0].virtual_orbital == pair.virtual_orbital
            }) {
                assert_eq!(singlet.symmetry, triplet.symmetry);
            }
        }
    }
}

/// **Not asked, not written.** Without `task.irreps` the states carry no
/// label and the document has no such key.
#[test]
fn the_label_is_opt_in() {
    let plain = run(
        FORMALDEHYDE,
        HF,
        r#"{"prop":"excitations","excitations":{"roots":2}}"#,
    );
    assert!(states(&plain).symmetry_group.is_none());
    assert!(states(&plain).states.iter().all(|s| s.symmetry.is_none()));
    let json = serde_json::to_string(&plain).expect("json");
    assert!(!json.contains("symmetry_group"));
}

/// **EOM-CCSD states carry the same labels, read from their amplitudes.** A
/// state's singles `i → a` and doubles `ij → ab` all transform as one irrep
/// in an abelian group, so the label is the common product over the
/// amplitudes the state lists. Held to the selection rule, which the
/// labelling does not enter: an A₂ state of formaldehyde has no oscillator
/// strength and no bright state is A₂. The lowest singlet is the n→π* ¹A₂
/// state, as for the linear response, and a triplet built on the same
/// leading orbital pair as a singlet has its label.
#[test]
fn eom_ccsd_states_obey_the_c2v_selection_rule() {
    let result = run(
        FORMALDEHYDE,
        r#"{"method":"CCSD","basis":"STO-3G"}"#,
        r#"{"prop":"excitations","irreps":true,"excitations":{"roots":4,"spin":"both"}}"#,
    );
    let block = states(&result);
    assert_eq!(block.method, "EOM-CCSD");
    assert_eq!(block.symmetry_group.as_deref(), Some("C2v"));
    let singlets: Vec<_> = block
        .states
        .iter()
        .filter(|s| s.spin == "singlet")
        .collect();
    assert_eq!(singlets.len(), 4);
    assert_eq!(singlets[0].symmetry.as_deref(), Some("A2"), "n→π*");
    let mut dark = 0;
    for state in &block.states {
        let label = state.symmetry.as_deref().expect("a label");
        assert!(["A1", "A2", "B1", "B2"].contains(&label), "{label}");
        let Some(strength) = state.oscillator_strength else {
            continue; // a triplet
        };
        if label == "A2" {
            assert!(strength.abs() < 1e-8, "an A2 state with f = {strength}");
            dark += 1;
        }
        if strength > 1e-6 {
            assert_ne!(label, "A2");
        }
    }
    assert!(dark >= 1, "the n→π* state");
    for triplet in block.states.iter().filter(|s| s.spin == "triplet") {
        let pair = &triplet.contributions[0];
        if let Some(singlet) = singlets.iter().find(|s| {
            s.contributions[0].occupied == pair.occupied
                && s.contributions[0].virtual_orbital == pair.virtual_orbital
        }) {
            assert_eq!(singlet.symmetry, triplet.symmetry);
        }
    }
}

/// **The factorised route labels the same states the same way.** EOM-CCSD
/// from Cholesky vectors computes the singlets; at a tight threshold they
/// are the dense route's states, and each carries the dense state's label.
#[test]
fn factorised_eom_ccsd_states_carry_the_dense_labels() {
    let task = r#"{"prop":"excitations","irreps":true,"excitations":{"roots":3}}"#;
    let method = r#"{"method":"CCSD","basis":"STO-3G"}"#;
    let dense = run(FORMALDEHYDE, method, task);
    let json = format!(
        r#"{{"mol":{{"geom":"{FORMALDEHYDE}"}},"method":{method},"engine":{{"cholesky_threshold":1e-10}},"task":{task}}}"#
    );
    let spec = JobSpec::from_json(&json).expect("spec");
    let factorised = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_ne!(factorised.status, Status::Fail, "{:?}", factorised.error);
    let (dense, factorised) = (states(&dense), states(&factorised));
    assert_eq!(factorised.integrals, "cholesky");
    assert_eq!(factorised.symmetry_group.as_deref(), Some("C2v"));
    assert_eq!(dense.states.len(), factorised.states.len());
    for (exact, fitted) in dense.states.iter().zip(&factorised.states) {
        assert!(
            (exact.energy - fitted.energy).abs() < 1e-6,
            "{} against {}",
            exact.energy,
            fitted.energy
        );
        assert!(exact.symmetry.is_some());
        assert_eq!(exact.symmetry, fitted.symmetry);
    }
}

/// **A molecule without symmetry has one irrep**, and says so: every state of
/// a C1 molecule is `A`.
#[test]
fn a_molecule_without_symmetry_has_one_label() {
    let result = run(
        "C 0 0 0\\nO 0 0.1 1.2\\nH 0.2 0.943 -0.587\\nF 0 -0.943 -0.6",
        r#"{"method":"RHF","basis":"STO-3G"}"#,
        r#"{"prop":"excitations","irreps":true,"excitations":{"roots":2}}"#,
    );
    let block = states(&result);
    assert_eq!(block.symmetry_group.as_deref(), Some("C1"));
    assert!(
        block
            .states
            .iter()
            .all(|s| s.symmetry.as_deref() == Some("A"))
    );
}
