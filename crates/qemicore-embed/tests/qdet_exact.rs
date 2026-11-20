//! The opt-in choices of quantum defect embedding on the hydrogen-chain
//! model of `tests/qdet.rs` — a row of H₂ molecules with one stretched: the
//! exact double counting at the G₀W₀ level against its limits and against
//! the whole chain's full CI, and the sectors of nonzero spin projection
//! against the `S_z = 0` sector and against `casci` in the same sector.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_embed::qdet::{self, DoubleCounting, Options, Screening, Selection, Settings};
use qemicore_wannier::active_ed::ExactDiagonalisation;
use support::{hartree_fock, in_pool};

/// `molecules` H₂ molecules 1.4 bohr long, 3.0 bohr apart, along x, the
/// middle one stretched to 2.4 bohr: the "defect". Returns the atoms and the
/// midpoint of the stretched bond.
fn defect_chain(molecules: usize) -> (Vec<(&'static str, [f64; 3])>, [f64; 3]) {
    let mut atoms = Vec::new();
    let mut x = 0.0;
    let mut centre = [0.0; 3];
    for index in 0..molecules {
        let bond = if index == molecules / 2 { 2.4 } else { 1.4 };
        atoms.push(("H", [x, 0.0, 0.0]));
        atoms.push(("H", [x + bond, 0.0, 0.0]));
        if index == molecules / 2 {
            centre = [x + 0.5 * bond, 0.0, 0.0];
        }
        x += bond + 3.0;
    }
    (atoms, centre)
}

fn settings(centre: [f64; 3], screening: Screening) -> Settings {
    Settings {
        selection: Selection {
            centre,
            radius: 1.3,
            threshold: 0.5,
        },
        screening,
        states: 4,
    }
}

fn named_term(result: &qdet::QdetResult, name: &str) -> Option<f64> {
    result
        .errors
        .iter()
        .find(|t| t.name == name)
        .expect("term")
        .value
}

/// The exact double counting at the G₀W₀ level: off by default to the bit;
/// with every orbital active it leaves the bare one-electron Hamiltonian, so
/// the embedded spectrum is the molecule's full CI; with the defect's two
/// orbitals active its one-body term is symmetric, is assembled from the
/// parts it reports, and differs from the Hartree–Fock form by a measured
/// amount; and it is refused for the interactions it is not defined for.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario: default, full space, defect space, refusals, threads"
)]
fn the_exact_double_counting_at_the_g0w0_level() {
    let ctx = Ctx::new();
    let (atoms, centre) = defect_chain(3);
    let system = hartree_fock(&ctx, &atoms, "STO-3G");
    let at: Vec<[f64; 3]> = atoms.iter().map(|(_, r)| *r).collect();
    let reference = system.reference();
    let solver = ExactDiagonalisation::default();
    let exact = Options {
        double_counting: DoubleCounting::ExactG0W0,
        ..Options::default()
    };
    let crpa = settings(centre, Screening::Crpa);
    let with = |settings: Settings, options: &Options| {
        qdet::run_with_options(&ctx, &reference, &at, settings, options, &solver)
    };

    // Default options: the existing entry point, bit for bit.
    let before = qdet::run(&ctx, &reference, &at, crpa).expect("qdet");
    let same = with(crpa, &Options::default()).expect("default options");
    let (old, new) = (
        before.screened.as_ref().expect("screened"),
        same.screened.as_ref().expect("screened"),
    );
    assert_eq!(new.double_counting, DoubleCounting::HartreeFock);
    assert!(new.exact.is_none());
    assert_eq!(
        old.hamiltonian.one_body.as_slice(),
        new.hamiltonian.one_body.as_slice()
    );
    assert_eq!(old.hamiltonian.two_body, new.hamiltonian.two_body);
    for (a, b) in old.states.iter().zip(&new.states) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
    }
    assert_eq!(before.errors.len(), same.errors.len());

    // Every orbital active: nothing is left in the environment, and the
    // effective Hamiltonian is the full Hamiltonian of the orbital space.
    let all = Settings {
        selection: Selection {
            centre,
            radius: 100.0,
            threshold: 0.5,
        },
        screening: Screening::Crpa,
        states: 4,
    };
    let whole = with(all, &exact).expect("whole");
    let screened = whole.screened.as_ref().expect("screened");
    let parts = screened.exact.as_ref().expect("parts");
    assert_eq!(screened.double_counting, DoubleCounting::ExactG0W0);
    assert_eq!(parts.pole_distance, None);
    assert!(parts.hartree_fock_difference < 1e-10);
    let m = whole.active.len();
    assert_eq!(m, 6);
    for p in 0..m {
        for q in 0..m {
            assert_eq!(parts.exchange.get(p, q).to_bits(), 0.0_f64.to_bits());
            assert_eq!(parts.correlation.get(p, q).to_bits(), 0.0_f64.to_bits());
            let bare = whole.bare.hamiltonian.one_body.get(p, q);
            assert!((screened.hamiltonian.one_body.get(p, q) - bare).abs() < 1e-9);
        }
    }
    let total = screened.states[0].energy + whole.bare.hamiltonian.core_energy + system.nuclear;
    assert!((total - system.full_ci_total(&ctx)).abs() < 1e-8);
    for (mine, bare) in screened.states.iter().zip(&whole.bare.states) {
        assert!((mine.excitation - bare.excitation).abs() < 1e-8);
        assert_eq!(mine.multiplicity, bare.multiplicity);
    }

    // The defect's two orbitals active.
    let result = with(crpa, &exact).expect("exact");
    let found = result.screened.as_ref().expect("screened");
    let parts = found.exact.as_ref().expect("parts");
    assert_eq!(result.active, vec![2, 3]);
    let h = &found.hamiltonian;
    assert_eq!(h.two_body, old.hamiltonian.two_body);
    let m = 2;
    let at4 = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    for p in 0..m {
        for q in 0..m {
            assert_eq!(
                h.one_body.get(p, q).to_bits(),
                h.one_body.get(q, p).to_bits()
            );
            // F − V_xc − W^R ρ^A + ΔΣ_x + ΔΣ_c, with F diagonal.
            let fock = if p == q {
                system.orbital_energies[result.active[p]]
            } else {
                0.0
            };
            let assembled = fock - parts.potential.get(p, q) - parts.hartree.get(p, q)
                + parts.exchange.get(p, q)
                + parts.correlation.get(p, q);
            assert!((h.one_body.get(p, q) - assembled).abs() < 1e-6);
            // −V_xc + ΔΣ_x is the bare exchange of the active occupied
            // orbital, an element of the frozen-core Hamiltonian; the
            // Hartree term is that of the screened interaction.
            let active_exchange = result.bare.hamiltonian.two_body[at4(p, 0, q, 0)];
            assert!(
                (parts.exchange.get(p, q) - parts.potential.get(p, q) - active_exchange).abs()
                    < 1e-10
            );
            assert!((parts.hartree.get(p, q) - 2.0 * h.two_body[at4(p, q, 0, 0)]).abs() < 1e-12);
        }
    }
    // A Hartree–Fock reference: Σ_x = V_xc, so the quasiparticle shift is
    // the correlation self-energy alone, and it closes the gap.
    for q in &parts.quasiparticles {
        assert!((q.exchange - q.potential).abs() < 1e-10);
        assert!((q.energy - q.reference - q.correlation).abs() < 1e-9);
        assert!(q.renormalisation > 0.5 && q.renormalisation <= 1.0);
    }
    assert!(parts.quasiparticles[1].energy > parts.quasiparticles[0].energy);
    assert!(parts.smallest_weight() > 0.9);
    assert_eq!(
        named_term(&result, "double_counting.quasiparticle_weight"),
        Some(parts.smallest_weight())
    );
    assert!(parts.hartree_fock_difference > 1e-4);
    assert!(parts.pole_distance.expect("environment") > 0.1);
    assert_eq!(parts.transitions, 9);
    let named = |name: &str| result.errors.iter().find(|t| t.name == name).expect("term");
    assert_eq!(
        named("double_counting.exact").value,
        Some(parts.hartree_fock_difference)
    );
    assert_eq!(
        named("double_counting.pole_distance").value,
        parts.pole_distance
    );
    assert!(named("double_counting.model").value.is_none());
    assert_eq!(found.states[0].multiplicity, Some(1));
    assert_eq!(found.states[1].multiplicity, Some(3));

    // Against the whole chain's full CI: no assertion on which double
    // counting is closer — six orbitals of a minimal basis are no test of
    // that — the numbers are printed for the record.
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..system.nmo()).collect(),
        electrons: 2 * system.occupied,
    };
    let full = active::hamiltonian(
        &ctx,
        &system.core,
        &system.eri,
        &system.coefficients,
        &space,
    )
    .expect("full hamiltonian");
    let sector = |alpha: usize, beta: usize| {
        casci::run(&ctx, &full, Sector { alpha, beta })
            .expect("full ci")
            .active_energy
    };
    let full_ci_gap = sector(4, 2) - sector(3, 3);
    println!(
        "singlet-triplet gap, Ha: bare {:.6}, cRPA + Hartree-Fock dc {:.6}, cRPA + exact dc \
         {:.6}; whole-chain full CI {:.6}",
        result.bare.states[1].excitation,
        old.states[1].excitation,
        found.states[1].excitation,
        full_ci_gap
    );
    println!(
        "quasiparticles (reference, G0W0, Z): {:?}; lowest RPA excitation {:.6} Ha; exact \
         minus Hartree-Fock one-body {:.6} Ha; nearest pole {:.4} Ha",
        parts
            .quasiparticles
            .iter()
            .map(|q| (q.reference, q.energy, q.renormalisation))
            .collect::<Vec<_>>(),
        parts.lowest_excitation,
        parts.hartree_fock_difference,
        parts.pole_distance.expect("environment")
    );

    // Refused for the interactions it is not defined for.
    for screening in [Screening::Bare, Screening::Rpa] {
        let error = with(settings(centre, screening), &exact).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(error.to_string().contains("exact double counting"));
        assert_eq!(ctx.memory().used(), 0);
    }

    // Bitwise the same on any thread count.
    let bits = |threads| {
        in_pool(threads, || {
            let result =
                qdet::run_with_options(&Ctx::new(), &reference, &at, crpa, &exact, &solver)
                    .expect("exact");
            let screened = result.screened.expect("screened");
            (
                screened.states[1].excitation.to_bits(),
                screened.hamiltonian.one_body.get(0, 1).to_bits(),
                screened.hamiltonian.one_body.get(1, 1).to_bits(),
            )
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}

/// The sectors of nonzero spin projection: the `S_z = 0` results are
/// untouched to the bit; a sector of `S_z = k` holds only spins `S ≥ k`,
/// with `⟨S²⟩` and a multiplicity on every state; its states have the
/// energies the same multiplets have in the `S_z = 0` sector and of an
/// independent diagonalisation of that sector; more flips than the active
/// space allows are refused.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario: defect space, full space, both double countings, refusal"
)]
fn spin_flip_sectors_hold_the_triplets_and_quintets() {
    let ctx = Ctx::new();
    let (atoms, centre) = defect_chain(3);
    let system = hartree_fock(&ctx, &atoms, "STO-3G");
    let at: Vec<[f64; 3]> = atoms.iter().map(|(_, r)| *r).collect();
    let reference = system.reference();
    let solver = ExactDiagonalisation::default();
    let crpa = settings(centre, Screening::Crpa);
    let with = |settings: Settings, options: &Options| {
        qdet::run_with_options(&ctx, &reference, &at, settings, options, &solver)
    };
    let flips = |spin_flips: usize| Options {
        spin_flips,
        ..Options::default()
    };

    // The defect's two orbitals, two electrons: one flip, the triplet.
    let before = qdet::run(&ctx, &reference, &at, crpa).expect("qdet");
    let flipped = with(crpa, &flips(1)).expect("one flip");
    assert!(before.bare.spin_sectors.is_empty());
    for (old, new) in [
        (&before.bare, &flipped.bare),
        (
            before.screened.as_ref().expect("screened"),
            flipped.screened.as_ref().expect("screened"),
        ),
    ] {
        // Singlets, and everything else in the S_z = 0 sector, unchanged.
        assert_eq!(old.states.len(), new.states.len());
        for (a, b) in old.states.iter().zip(&new.states) {
            assert_eq!(a.energy.to_bits(), b.energy.to_bits());
            assert_eq!(a.spin_squared.to_bits(), b.spin_squared.to_bits());
            assert_eq!(a.multiplicity, b.multiplicity);
        }
        assert_eq!(
            old.hamiltonian.one_body.as_slice(),
            new.hamiltonian.one_body.as_slice()
        );
        assert_eq!(new.spin_sectors.len(), 1);
        let sector = &new.spin_sectors[0];
        assert_eq!((sector.alpha, sector.beta), (2, 0));
        // Two α electrons in two orbitals: one determinant, the triplet.
        assert_eq!(sector.states.len(), 1);
        let triplet = &sector.states[0];
        assert_eq!(triplet.multiplicity, Some(3));
        assert!((triplet.spin_squared - 2.0).abs() < 1e-10);
        assert_eq!(new.states[1].multiplicity, Some(3));
        assert!((triplet.energy - new.states[1].energy).abs() < 1e-10);
        assert!((triplet.excitation - new.states[1].excitation).abs() < 1e-10);
        println!(
            "{:?}: triplet at {:.8} Ha above the singlet in the S_z = 1 sector, {:.8} Ha in \
             S_z = 0; <S^2> {:.6}",
            new.screening, triplet.excitation, new.states[1].excitation, triplet.spin_squared
        );
    }
    let error = with(crpa, &flips(2)).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(error.to_string().contains("spin flips"), "{error}");
    assert_eq!(ctx.memory().used(), 0);

    // Every orbital active, six electrons in six orbitals, with the exact
    // double counting: triplets in (4, 2), quintets in (5, 1).
    let all = Settings {
        selection: Selection {
            centre,
            radius: 100.0,
            threshold: 0.5,
        },
        screening: Screening::Crpa,
        states: 6,
    };
    let whole = with(
        all,
        &Options {
            double_counting: DoubleCounting::ExactG0W0,
            spin_flips: 2,
        },
    )
    .expect("whole");
    for solved in [&whole.bare, whole.screened.as_ref().expect("screened")] {
        assert_eq!(solved.spin_sectors.len(), 2);
        let ground = solved.states[0].energy;
        for (k, sector) in solved.spin_sectors.iter().enumerate() {
            let flips = k + 1;
            assert_eq!((sector.alpha, sector.beta), (3 + flips, 3 - flips));
            assert_eq!(sector.states.len(), 6);
            // Independent of the solver seam: casci in the same sector.
            let direct = casci::run(
                &ctx,
                &solved.hamiltonian,
                Sector {
                    alpha: sector.alpha,
                    beta: sector.beta,
                },
            )
            .expect("sector");
            assert!((direct.active_energy - sector.states[0].energy).abs() < 1e-9);
            #[allow(clippy::cast_precision_loss, reason = "one or two flips")]
            let least = (flips * (flips + 1)) as f64;
            for state in &sector.states {
                // S ≥ S_z.
                assert!(state.spin_squared > least - 1e-6, "{state:?}");
                assert!(state.multiplicity.is_some_and(|m| m as usize > 2 * flips));
                assert!((state.excitation - (state.energy - ground)).abs() < 1e-12);
                assert!(state.excitation > 0.0);
            }
            println!(
                "{:?}, S_z = {flips}: {:?}",
                solved.screening,
                sector
                    .states
                    .iter()
                    .map(|s| (s.excitation, s.multiplicity))
                    .collect::<Vec<_>>()
            );
        }
        // Every triplet among the lowest S_z = 0 states is in the S_z = 1
        // sector with the same energy, and the lowest S_z = 1 state is the
        // lowest triplet of the S_z = 0 sector.
        let triplets = &solved.spin_sectors[0].states;
        let mut matched = 0;
        for state in solved.states.iter().filter(|s| s.multiplicity == Some(3)) {
            assert!(
                triplets
                    .iter()
                    .any(|t| (t.energy - state.energy).abs() < 1e-8),
                "{state:?}"
            );
            matched += 1;
        }
        assert!(matched >= 1);
        let lowest = solved
            .states
            .iter()
            .find(|s| s.multiplicity.is_some_and(|m| m >= 3))
            .expect("a triplet among the lowest");
        assert!((lowest.energy - triplets[0].energy).abs() < 1e-8);
        assert_eq!(solved.spin_sectors[1].states[0].multiplicity, Some(5));
    }
}
