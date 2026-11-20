//! EOM-CCSD against results that are exact by construction.
//!
//! No external number appears here. Every reference is one of:
//!
//! - **Full configuration interaction for two electrons.** Singles and
//!   doubles are every excitation there is, so every EOM-CCSD state — each
//!   singlet, each triplet, in every basis — is a full CI state, with the
//!   full CI excitation energy and the full CI oscillator strength. The
//!   full CI states come from diagonalising the determinant Hamiltonian of
//!   `sci`, which shares nothing with the amplitude equations; triplets are
//!   also taken from the `M_S = ±1` sectors, where there is nothing else.
//! - **Two distant electron pairs.** The exponential ansatz factorises over
//!   non-interacting fragments and an excitation on one fragment leaves the
//!   other in its ground state, so four-electron EOM-CCSD reproduces the
//!   *two-electron* full CI spectrum of each fragment — with delocalised
//!   canonical orbitals, and with every term that needs two occupied
//!   orbitals active.
//! - **The definition of `H̄`.** For four to ten electrons `e^{−T} H e^{T}` is
//!   applied to the returned eigenvectors as written — the determinant
//!   Hamiltonian between two power series of the cluster operator — and the
//!   eigenvalue equation is checked element by element in the space of the
//!   reference, singles and doubles.

mod cc_support;
mod eom_support;

use cc_support::{Molecular, molecular, molecule, rotated, tight};
use eom_support::{
    FullCi, Transformed, active_hamiltonian, by_level, exact_strengths, excited, of_spin, position,
    position_mo, sharp,
};
use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::ccsd;
use qemicore_corr::cc::eom::{self, Spin};
use qemicore_mol::Molecule;

/// Agreement required between an EOM-CCSD excitation energy and an exact
/// one, in Hartree.
const TOL: f64 = 1e-8;

fn h2(length: f64, z: f64) -> [(&'static str, [f64; 3]); 2] {
    [("H", [0.0, 0.0, z]), ("H", [length, 0.0, z])]
}

fn water() -> Molecule {
    molecule(
        &[
            ("O", [0.0, -0.143_225_816_552, 0.0]),
            ("H", [1.638_036_840_407, 1.136_548_822_547, 0.0]),
            ("H", [-1.638_036_840_407, 1.136_548_822_547, 0.0]),
        ],
        0,
    )
}

/// Exact excitation energies of a two-electron molecule, singlets then
/// triplets, and the singlets' oscillator strengths.
struct TwoElectron {
    ground: f64,
    singlets: Vec<f64>,
    triplets: Vec<f64>,
    strengths: Vec<f64>,
}

fn two_electron_exact(ctx: &Ctx, mol: &Molecular, system: &Molecule, basis: &str) -> TwoElectron {
    let h = active_hamiltonian(ctx, mol, 0);
    let sector = Sector { alpha: 1, beta: 1 };
    let ci = FullCi::solve(ctx, &h, sector);
    let singlets = ci.of_spin(0.0);
    let triplets = ci.of_spin(2.0);
    assert_eq!(singlets[0].0, 0, "the ground state is a singlet");
    assert_eq!(singlets.len() + triplets.len(), ci.energies.len());
    let ground = singlets[0].1;
    // The same triplets, where nothing else lives.
    for sector in [Sector { alpha: 2, beta: 0 }, Sector { alpha: 0, beta: 2 }] {
        let high = FullCi::solve(ctx, &h, sector);
        assert_eq!(high.energies.len(), triplets.len());
        for (m1, (_, m0)) in high.energies.iter().zip(&triplets) {
            assert!((m1 - m0).abs() < 1e-10);
        }
        assert!(high.spin_squared.iter().all(|s2| (s2 - 2.0).abs() < 1e-9));
    }
    let r = position_mo(mol, &position(ctx, system, basis), 0);
    let excited: Vec<usize> = singlets[1..].iter().map(|(k, _)| *k).collect();
    TwoElectron {
        ground: ground + h.core_energy,
        strengths: exact_strengths(ctx, &ci, sector, &r, &excited),
        singlets: singlets[1..].iter().map(|(_, e)| e - ground).collect(),
        triplets: triplets.iter().map(|(_, e)| e - ground).collect(),
    }
}

#[test]
fn for_two_electrons_every_state_is_a_full_ci_state() {
    let ctx = Ctx::new();
    let hydrogen = molecule(&h2(1.4, 0.0), 0);
    let helium_hydride = molecule(&[("He", [0.0; 3]), ("H", [0.0, 0.0, 1.4632])], 1);
    let helium = molecule(&[("He", [0.0; 3])], 0);
    for (name, system) in [
        ("H2", &hydrogen),
        ("HeH+", &helium_hydride),
        ("He", &helium),
    ] {
        for basis in ["STO-3G", "6-31G", "cc-pVDZ"] {
            if name == "He" && basis == "STO-3G" {
                // One orbital, no virtual: there is nothing to excite into.
                continue;
            }
            let mol = molecular(&ctx, system, basis);
            let v = mol.nmo() - 1;
            let exact = two_electron_exact(&ctx, &mol, system, basis);
            assert_eq!(exact.singlets.len(), v + v * (v + 1) / 2);
            assert_eq!(exact.triplets.len(), v + v * (v - 1) / 2);

            let r = position(&ctx, system, basis);
            let settings = sharp(exact.singlets.len(), exact.triplets.len());
            let (ground, result) = excited(&ctx, &mol, None, Some(&r), &settings);
            assert!((result.ground_state_energy - exact.ground).abs() < 1e-9);
            assert!(result.amplitude_residual < 1e-9);
            assert_eq!(
                result.states.len(),
                exact.singlets.len() + exact.triplets.len()
            );
            assert!(
                result
                    .states
                    .windows(2)
                    .all(|w| w[0].excitation_energy <= w[1].excitation_energy)
            );

            let singlets = of_spin(&result, Spin::Singlet);
            let triplets = of_spin(&result, Spin::Triplet);
            let mut worst = 0.0_f64;
            for (state, want) in singlets.iter().zip(&exact.singlets) {
                worst = worst.max((state.excitation_energy - want).abs());
            }
            let mut worst_triplet = 0.0_f64;
            for (state, want) in triplets.iter().zip(&exact.triplets) {
                worst_triplet = worst_triplet.max((state.excitation_energy - want).abs());
                assert!(state.r0.abs() < 1e-10 && state.transition.is_none());
            }

            // Oscillator strengths, level by level: within a degenerate
            // level only the sum is defined.
            let energies: Vec<f64> = singlets.iter().map(|s| s.excitation_energy).collect();
            let strengths: Vec<f64> = singlets
                .iter()
                .map(|s| s.transition.expect("dipole supplied").oscillator_strength)
                .collect();
            let got = by_level(&energies, &strengths, 1e-7);
            let want = by_level(&exact.singlets, &exact.strengths, 1e-7);
            assert_eq!(got.len(), want.len(), "{name}/{basis}: level structure");
            let mut worst_strength = 0.0_f64;
            let mut brightest = 0.0_f64;
            for ((_, f), (_, exact)) in got.iter().zip(&want) {
                worst_strength = worst_strength.max((f - exact).abs());
                brightest = brightest.max(*exact);
            }
            let mut worst_left = 0.0_f64;
            let mut worst_overlap = 0.0_f64;
            for state in &singlets {
                let t = state.transition.expect("dipole supplied");
                worst_left = worst_left.max(t.left_energy_difference);
                worst_overlap = worst_overlap.max(t.ground_overlap.abs());
            }
            println!(
                "{name}/{basis}: {} singlets within {worst:.1e}, {} triplets within \
                 {worst_triplet:.1e}; f within {worst_strength:.1e} (brightest {brightest:.4}); \
                 left-right {worst_left:.1e}, <L0|R> {worst_overlap:.1e}; first singlet \
                 {:.8} Eh",
                singlets.len(),
                triplets.len(),
                exact.singlets[0]
            );
            assert!(worst < TOL && worst_triplet < TOL, "{name}/{basis}");
            assert!(worst_strength < 1e-7, "{name}/{basis}");
            assert!(worst_left < TOL && worst_overlap < 1e-7, "{name}/{basis}");
            if v > 1 {
                assert!(
                    brightest > 1e-2,
                    "{name}/{basis}: no bright state to compare"
                );
            }
            // Exact means the method term of every budget is zero.
            for state in &result.states {
                assert_eq!(state.budget.terms[0].plus.to_bits(), 0.0_f64.to_bits());
                assert!(
                    (state.total_energy
                        - ground.reference_energy
                        - ground.correlation
                        - state.excitation_energy)
                        .abs()
                        < 1e-12
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The same from a determinant that is not the Hartree–Fock one: the
/// occupied–virtual Fock block is then large, the singles amplitudes are
/// large, and two electrons still make every answer exact.
#[test]
fn two_electron_states_are_exact_from_a_reference_that_is_not_hartree_fock() {
    let ctx = Ctx::new();
    let system = molecule(&[("He", [0.0; 3]), ("H", [0.0, 0.0, 1.4632])], 1);
    let mol = molecular(&ctx, &system, "6-31G");
    let exact = two_electron_exact(&ctx, &mol, &system, "6-31G");
    let r = position(&ctx, &system, "6-31G");
    let orbitals = rotated(&mol.coefficients, 0, 1, 0.2);
    let reference = mol.reference_with(&orbitals);
    let ground = ccsd::run(&ctx, &reference, tight()).expect("ccsd");
    assert!(ground.brillouin_violation > 1e-2 && ground.t1_diagnostic > 0.02);
    let settings = sharp(exact.singlets.len(), exact.triplets.len());
    let result = eom::run(&ctx, &reference, &ground, Some(&r), &settings).expect("eom");
    let singlets = of_spin(&result, Spin::Singlet);
    for (state, (want, strength)) in singlets
        .iter()
        .zip(exact.singlets.iter().zip(&exact.strengths))
    {
        let t = state.transition.expect("dipole supplied");
        println!(
            "rotated reference: singlet {:.8} Eh ({:+.1e}), f {:.6} ({:+.1e})",
            state.excitation_energy,
            state.excitation_energy - want,
            t.oscillator_strength,
            t.oscillator_strength - strength
        );
        assert!((state.excitation_energy - want).abs() < TOL);
        assert!((t.oscillator_strength - strength).abs() < 1e-7);
    }
    for (state, want) in of_spin(&result, Spin::Triplet).iter().zip(&exact.triplets) {
        assert!((state.excitation_energy - want).abs() < TOL);
    }
}

/// Two different hydrogen molecules a hundred bohr apart. Each is a
/// two-electron problem, so the four-electron EOM-CCSD spectrum must
/// contain each molecule's full CI spectrum — energies and, for these
/// molecules, oscillator strengths — as long as the states are below the
/// first charge-transfer state (which belongs to neither molecule and is
/// not asserted on).
///
/// The second molecule is turned so that the two bright transition dipoles
/// are perpendicular to each other and to the line between the molecules.
/// With both along one axis the test still passes on the energies and
/// fails on the strengths, correctly: at a hundred bohr the transition
/// dipoles of two bright states 0.05 Eh apart still couple, by 2e-6 Eh,
/// which moves 5e-5 of oscillator strength from one state to the other —
/// in full CI as in EOM-CCSD.
#[test]
fn two_distant_electron_pairs_have_each_pair_s_exact_spectrum() {
    let ctx = Ctx::new();
    let basis = "6-31G";
    let turned = [("H", [0.0, 0.0, 100.0]), ("H", [0.0, 1.7, 100.0])];
    let mut merged_singlets: Vec<(f64, f64)> = Vec::new();
    let mut merged_triplets: Vec<f64> = Vec::new();
    for atoms in [h2(1.4, 0.0), turned] {
        let system = molecule(&atoms, 0);
        let mol = molecular(&ctx, &system, basis);
        let exact = two_electron_exact(&ctx, &mol, &system, basis);
        merged_singlets.extend(exact.singlets.iter().copied().zip(exact.strengths));
        merged_triplets.extend(exact.triplets);
    }
    merged_singlets.sort_by(|p, q| p.0.total_cmp(&q.0));
    merged_triplets.sort_by(f64::total_cmp);

    let atoms: Vec<_> = h2(1.4, 0.0).into_iter().chain(turned).collect();
    let system = molecule(&atoms, 0);
    let pair = molecular(&ctx, &system, basis);
    let r = position(&ctx, &system, basis);
    let (ground, result) = excited(&ctx, &pair, None, Some(&r), &sharp(4, 4));
    assert_eq!(ground.active_occupied, 2);
    let singlets = of_spin(&result, Spin::Singlet);
    let triplets = of_spin(&result, Spin::Triplet);
    let transformed = Transformed::new(&ctx, &pair, &ground);
    let r_mo = position_mo(&pair, &r, 0);
    // The two lowest singlets and the two lowest triplets are one local
    // excitation on each molecule; above them come the charge-transfer
    // states.
    for k in 0..4 {
        let t = singlets[k].transition.expect("dipole supplied");
        println!(
            "pair singlet {k}: {:.8} Eh f {:.8}; fragments {:.8} Eh f {:.8}; triplet {:.8} Eh, \
             fragments {:.8} Eh",
            singlets[k].excitation_energy,
            t.oscillator_strength,
            merged_singlets[k].0,
            merged_singlets[k].1,
            triplets[k].excitation_energy,
            merged_triplets[k]
        );
    }
    for k in 0..2 {
        let t = singlets[k].transition.expect("dipole supplied");
        let (energy, strength) = merged_singlets[k];
        assert!((singlets[k].excitation_energy - energy).abs() < TOL);
        assert!((triplets[k].excitation_energy - merged_triplets[k]).abs() < TOL);
        assert!(strength > 0.1, "a bright state");
        assert!((t.oscillator_strength - strength).abs() < 1e-7);
        // And the model's own definition, evaluated for four electrons.
        let by_definition = transformed.strength(&ctx, singlets[k], &r_mo);
        assert!((t.oscillator_strength - by_definition).abs() < 1e-8);
        // Four electrons: the budget no longer says exact.
        assert!(singlets[k].budget.terms[0].plus > 0.0);
    }
    // The next states are not either molecule's.
    assert!(singlets[2].excitation_energy < merged_singlets[2].0 - 1e-2);
}

/// Oscillator strengths for more than two electrons, against the
/// definition: `Λ`, the left eigenvector and both transition moments are
/// recomputed by dense linear algebra on `e^{−T} · e^{T}` applied as
/// written. Molecules without spatial degeneracy, so each state's strength
/// is defined on its own.
#[test]
fn oscillator_strengths_are_those_of_the_definition() {
    let ctx = Ctx::new();
    let chain: Vec<_> = (0..4)
        .map(|n| ("H", [0.0, 0.0, 1.8 * f64::from(n)]))
        .collect();
    let h4 = molecule(&chain, 0);
    for (name, system, frozen_core, roots) in [
        ("H4/STO-3G", &h4, None, 4),
        ("H2O/STO-3G", &water(), None, 4),
        ("H2O/STO-3G", &water(), Some(1), 4),
    ] {
        let mol = molecular(&ctx, system, "STO-3G");
        let r = position(&ctx, system, "STO-3G");
        let (ground, result) = excited(&ctx, &mol, frozen_core, Some(&r), &sharp(roots, 0));
        let transformed = Transformed::new(&ctx, &mol, &ground);
        let r_mo = position_mo(&mol, &r, ground.frozen_core);
        let mut brightest = 0.0_f64;
        for state in &result.states {
            let t = state.transition.expect("dipole supplied");
            let want = transformed.strength(&ctx, state, &r_mo);
            println!(
                "{name} frozen {frozen_core:?}: {:.8} Eh f {:.10} ({:+.1e}); left-right \
                 {:.1e}, <L0|R> {:.1e}, r0 {:+.6}",
                state.excitation_energy,
                t.oscillator_strength,
                t.oscillator_strength - want,
                t.left_energy_difference,
                t.ground_overlap,
                state.r0
            );
            assert!((t.oscillator_strength - want).abs() < 1e-8, "{name}");
            assert!(t.left_energy_difference < TOL && t.ground_overlap.abs() < 1e-7);
            brightest = brightest.max(want);
        }
        assert!(brightest > 1e-2, "{name}: no bright state to compare");
        let lambda = result.lambda.expect("lambda");
        assert!(lambda.residual_norm <= 1e-10 && lambda.iterations > 2);
    }
}

/// `e^{−T} H e^{T} R = (E_CCSD + ω) R` in the space of the reference,
/// singles and doubles, with the left side evaluated from the definition.
fn check_against_the_definition(
    ctx: &Ctx,
    name: &str,
    mol: &Molecular,
    orbitals: Option<&qemicore_tensor::dense::Matrix<f64>>,
    frozen_core: Option<usize>,
    roots: usize,
) {
    let reference = match orbitals {
        Some(orbitals) => mol.reference_with(orbitals),
        None => mol.reference(),
    };
    let settings = ccsd::CcsdSettings {
        frozen_core,
        ..tight()
    };
    let ground = ccsd::run(ctx, &reference, settings).expect("ccsd");
    let result = eom::run(ctx, &reference, &ground, None, &sharp(roots, roots)).expect("eom");
    let rotated_mol;
    let mol = match orbitals {
        Some(orbitals) => {
            rotated_mol = Molecular {
                core: mol.core.clone(),
                overlap: mol.overlap.clone(),
                eri: mol.eri.clone(),
                coefficients: orbitals.clone(),
                orbital_energies: mol.orbital_energies.clone(),
                occupied: mol.occupied,
                nuclear: mol.nuclear,
                scf_total: mol.scf_total,
                scf_electronic: mol.scf_electronic,
            };
            &rotated_mol
        }
        None => mol,
    };
    let transformed = Transformed::new(ctx, mol, &ground);

    // The fixture first: the reference column of H̄ is the CCSD energy and
    // nothing else in the model space.
    let image = transformed.apply(&transformed.reference());
    let mut column = 0.0_f64;
    for (index, (y, x)) in image.iter().zip(transformed.reference()).enumerate() {
        if transformed.in_model_space(index) {
            let energy = result.ground_state_energy - transformed.core_energy;
            column = column.max((y - energy * x).abs());
        }
    }
    assert!(column < 1e-8, "{name}: reference column {column:e}");

    let mut worst = 0.0_f64;
    for state in &result.states {
        let defect = transformed.defect(state, result.ground_state_energy);
        worst = worst.max(defect);
        assert!(
            defect < 1e-8,
            "{name}: {} state at {:.8} Eh has defect {defect:e}",
            state.spin.label(),
            state.excitation_energy
        );
    }
    let lowest = &result.states[0];
    println!(
        "{name} frozen {frozen_core:?}: o={} v={}, {} states, largest defect {worst:.1e}; \
         lowest {} {:.8} Eh, singles weight {:.3}",
        ground.active_occupied,
        ground.virtuals,
        result.states.len(),
        lowest.spin.label(),
        lowest.excitation_energy,
        lowest.singles_weight
    );
    // A real correlated ground state: the check is not of a CI matrix.
    assert!(ground.correlation < -1e-3);
}

#[test]
fn eigenvectors_satisfy_the_definition_of_the_transformed_hamiltonian() {
    let ctx = Ctx::new();
    let chain: Vec<_> = (0..4)
        .map(|n| ("H", [0.0, 0.0, 1.8 * f64::from(n)]))
        .collect();
    let h4 = molecular(&ctx, &molecule(&chain, 0), "STO-3G");
    check_against_the_definition(&ctx, "H4/STO-3G", &h4, None, None, 4);

    let lih = molecular(
        &ctx,
        &molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])], 0),
        "STO-3G",
    );
    check_against_the_definition(&ctx, "LiH/STO-3G", &lih, None, None, 5);

    let h2o = molecular(&ctx, &water(), "STO-3G");
    check_against_the_definition(&ctx, "H2O/STO-3G", &h2o, None, None, 4);
    check_against_the_definition(&ctx, "H2O/STO-3G", &h2o, None, Some(1), 4);
}

/// Three occupied orbitals and four virtuals: the smallest case in which
/// three occupied indices can all differ.
#[test]
fn beryllium_hydride_satisfies_the_definition_with_three_occupied_orbitals() {
    let ctx = Ctx::new();
    let beh2 = molecular(
        &ctx,
        &molecule(
            &[
                ("Be", [0.0; 3]),
                ("H", [0.0, 0.0, 2.5]),
                ("H", [0.0, 0.0, -2.5]),
            ],
            0,
        ),
        "STO-3G",
    );
    check_against_the_definition(&ctx, "BeH2/STO-3G", &beh2, None, None, 4);
}

/// Orbitals that are neither canonical nor Hartree–Fock: occupied mixed
/// with occupied, virtual with virtual, and occupied with virtual. CCSD
/// keeps every Fock term and so does the transformed Hamiltonian built on
/// it; the definition is indifferent to all of it.
#[test]
fn the_definition_holds_for_orbitals_that_are_not_canonical_hartree_fock() {
    let ctx = Ctx::new();
    let lih = molecular(
        &ctx,
        &molecule(&[("Li", [0.0; 3]), ("H", [0.0, 0.0, 3.015])], 0),
        "STO-3G",
    );
    let mut orbitals = rotated(&lih.coefficients, 0, 1, 0.3);
    orbitals = rotated(&orbitals, 2, 4, -0.5);
    orbitals = rotated(&orbitals, 1, 2, 0.1);
    check_against_the_definition(&ctx, "LiH/STO-3G rotated", &lih, Some(&orbitals), None, 4);
}
