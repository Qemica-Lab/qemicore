//! Trends every correct implementation shows, asserted as orderings only.
//!
//! No number here is held to a published value: the bases are too small for
//! that to mean anything, and the literature figures quoted in the printed
//! lines are recalled, not looked up, and are labelled so. What is asserted
//! is what must hold in any basis — the lowest triplet below the lowest
//! singlet, a semilocal functional's valence excitation below the CIS one,
//! and a symmetry-forbidden state with no intensity.

mod tddft_support;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_dft::functional::Functional;
use qemicore_dft::functional::b3lyp::B3lyp;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::{Excitations, Settings, Spin, casida, tda};
use qemicore_scf::ScfSettings;
use tddft_support::Case;

fn report(label: &str, result: &Excitations) {
    for (index, state) in result.states.iter().enumerate() {
        let lead = state.contributions[0];
        println!(
            "{label} {:>5} {:>7} state {}: {:.6} Eh = {:.4} eV = {:.1} nm, f = {:.5}, lead \
             {}->{} weight {:.3}, <X|X> {:.5} <Y|Y> {:.5}; {} iterations, {} products",
            result.method.name(),
            result.spin.name(),
            index + 1,
            state.energy,
            state.energy_ev(),
            state.wavelength_nm(),
            state.oscillator_strength,
            lead.occupied,
            lead.virtual_orbital,
            lead.weight,
            state.x_norm,
            state.y_norm,
            result.history.len(),
            result.products,
        );
    }
}

struct Lowest {
    tda_singlet: Excitations,
    tda_triplet: Excitations,
    full_singlet: Excitations,
    /// An error when the reference is triplet-unstable.
    full_triplet: Result<Excitations>,
}

fn lowest(label: &str, case: &Case, roots: usize, max_subspace: usize) -> Lowest {
    let settings = |spin: Spin| Settings {
        roots,
        spin,
        max_subspace,
        guard_roots: 1,
        ..Settings::default()
    };
    case.with_reference(|ctx, reference| {
        let out = Lowest {
            tda_singlet: tda::run(ctx, reference, settings(Spin::Singlet)).expect("tda singlet"),
            tda_triplet: tda::run(ctx, reference, settings(Spin::Triplet)).expect("tda triplet"),
            full_singlet: casida::run(ctx, reference, settings(Spin::Singlet))
                .expect("full singlet"),
            full_triplet: casida::run(ctx, reference, settings(Spin::Triplet)),
        };
        for result in [&out.tda_singlet, &out.tda_triplet, &out.full_singlet]
            .into_iter()
            .chain(out.full_triplet.as_ref().ok())
        {
            report(label, result);
            assert!(result.warnings.is_empty(), "{:?}", result.warnings);
            for state in &result.states {
                assert!(state.energy > 0.0 && state.oscillator_strength >= 0.0);
                assert!(state.residual <= settings(Spin::Singlet).tolerance);
            }
        }
        out
    })
}

/// Triplet below singlet, Tamm–Dancoff above full, in one set of results.
fn internal_orderings(label: &str, set: &Lowest) {
    let mut pairs = vec![(&set.tda_singlet, &set.tda_triplet)];
    let mut bounds = vec![(&set.tda_singlet, &set.full_singlet)];
    if let Ok(full_triplet) = &set.full_triplet {
        pairs.push((&set.full_singlet, full_triplet));
        bounds.push((&set.tda_triplet, full_triplet));
    }
    for (singlet, triplet) in pairs {
        assert!(
            triplet.states[0].energy < singlet.states[0].energy,
            "{label} {}: the lowest triplet {} is not below the lowest singlet {}",
            singlet.method.name(),
            triplet.states[0].energy,
            singlet.states[0].energy
        );
    }
    for (upper, lower) in bounds {
        for (a, b) in upper.states.iter().zip(&lower.states) {
            assert!(a.energy >= b.energy - 1e-9, "{label}");
        }
    }
}

fn orderings(label: &str, hartree_fock: &Lowest, semilocal: &Lowest) {
    internal_orderings(label, hartree_fock);
    internal_orderings(label, semilocal);
    assert!(
        semilocal.tda_singlet.states[0].energy < hartree_fock.tda_singlet.states[0].energy,
        "{label}: the semilocal TDA valence singlet is not below the CIS one"
    );
    assert!(
        semilocal.full_singlet.states[0].energy < hartree_fock.full_singlet.states[0].energy,
        "{label}: the semilocal TDDFT valence singlet is not below the TDHF one"
    );
}

/// Water in 6-31G. Recalled, not asserted: the experimental vertical 1¹B₁
/// excitation is near 7.4 eV and the ³B₁ near 7.0–7.2 eV; CIS overshoots by
/// well over an electronvolt in small bases and semilocal TDDFT undershoots.
#[test]
fn water_orders_its_states_as_every_method_must() {
    let functional = |f: Option<Box<dyn Functional>>| {
        Case::new(tddft_support::water(), "6-31G", f, GridSettings::coarse())
    };
    let hartree_fock = lowest("H2O/6-31G HF", &functional(None), 2, 16);
    let pbe = lowest("H2O/6-31G PBE", &functional(Some(Box::new(Pbe))), 2, 16);
    orderings("water", &hartree_fock, &pbe);
    let b3lyp = lowest("H2O/6-31G B3LYP", &functional(Some(Box::new(B3lyp))), 2, 16);
    internal_orderings("water B3LYP", &b3lyp);
    for set in [&hartree_fock, &pbe, &b3lyp] {
        assert!(set.full_triplet.is_ok(), "water is triplet-stable");
    }
    // A hybrid sits between the two for the valence state.
    let s1 = |set: &Lowest| set.full_singlet.states[0].energy;
    assert!(s1(&pbe) < s1(&b3lyp) && s1(&b3lyp) < s1(&hartree_fock));
    // The 1B1 state is polarized perpendicular to the molecular plane (x
    // here) and weakly allowed.
    let state = &hartree_fock.tda_singlet.states[0];
    assert!(state.oscillator_strength > 1e-4);
    assert!(state.transition_dipole[1].abs() < 1e-8 && state.transition_dipole[2].abs() < 1e-8);
}

/// Formaldehyde in 6-31G, 112 occupied–virtual pairs. The lowest singlet is
/// n→π* (¹A₂), electric-dipole forbidden in C2v: its oscillator strength is
/// zero by symmetry in every method. Recalled, not asserted: experiment puts
/// the ¹A₂ state near 4.0 eV and the ³A₂ near 3.5 eV.
///
/// Restricted Hartree–Fock is triplet-unstable here (the π→π* triplet), as
/// the SCF's own stability analysis reports; TDHF must then refuse the
/// triplet problem, and nothing else. The Kohn–Sham reference is stable.
#[test]
fn formaldehyde_has_a_dark_lowest_singlet_below_the_cis_one() {
    let with_stability = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    let hf_case = Case::with_settings(
        Ctx::new(),
        tddft_support::formaldehyde(),
        "6-31G",
        None,
        GridSettings::coarse(),
        with_stability,
    );
    let spin = hf_case
        .scf
        .stability
        .expect("the analysis ran")
        .spin
        .expect("spin class");
    let hartree_fock = lowest("H2CO/6-31G HF", &hf_case, 1, 0);
    println!("H2CO/6-31G HF: lowest spin-class stability eigenvalue {spin:.6}");
    match &hartree_fock.full_triplet {
        Ok(result) => assert!(
            spin > 0.0,
            "TDHF found a triplet at {} on a reference the SCF calls unstable ({spin})",
            result.states[0].energy
        ),
        Err(error) => {
            assert!(
                spin < 0.0,
                "TDHF refused a reference the SCF calls stable: {error}"
            );
            assert!(
                matches!(error, QError::ScfUnstable { kind, lowest_eigenvalue }
                    if kind.starts_with("triplet real (A+B") && *lowest_eigenvalue < 0.0),
                "{error:?}"
            );
            println!("H2CO/6-31G HF TDHF triplet refused: {error}");
        }
    }
    let pbe = lowest(
        "H2CO/6-31G PBE",
        &Case::new(
            tddft_support::formaldehyde(),
            "6-31G",
            Some(Box::new(Pbe)),
            GridSettings::coarse(),
        ),
        1,
        0,
    );
    assert!(
        pbe.full_triplet.is_ok(),
        "the Kohn-Sham reference is stable"
    );
    orderings("formaldehyde", &hartree_fock, &pbe);
    for set in [&hartree_fock, &pbe] {
        for result in [&set.tda_singlet, &set.full_singlet] {
            assert!(!result.exhaustive, "112 pairs do not fit the subspace");
            assert!(
                result.states[0].oscillator_strength < 1e-8,
                "the n->pi* state should be dark: f = {}",
                result.states[0].oscillator_strength
            );
        }
    }
}
