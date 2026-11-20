//! Quantum defect embedding on a hydrogen-chain model of a point defect —
//! a row of H₂ molecules with one stretched — against the whole-molecule
//! full CI, the reference's own Hartree–Fock energy and orbital energies,
//! other spin sectors, and a second solution of the screening equation.

mod support;

use qemicore_common::ctx::Ctx;
use qemicore_corr::ao2mo;
use qemicore_corr::casci::{self, Sector};
use qemicore_embed::lattice::Basis;
use qemicore_embed::qdet::{self, QdetResult, Screening, Selection, Settings};
use support::{Molecular, hartree_fock, in_pool};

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

fn positions(atoms: &[(&'static str, [f64; 3])]) -> Vec<[f64; 3]> {
    atoms.iter().map(|(_, r)| *r).collect()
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

fn embed(ctx: &Ctx, system: &Molecular, at: &[[f64; 3]], settings: Settings) -> QdetResult {
    qdet::run(ctx, &system.reference(), at, settings).expect("qdet")
}

/// The stretched molecule's bonding and antibonding orbitals are selected
/// by their weight in the sphere; with the bare interaction the effective
/// Hamiltonian's mean-field energy is the reference's Hartree–Fock energy,
/// its triplet is the lowest state of the `(2, 0)` sector, and with every
/// orbital active its ground state is the molecule's full CI.
#[test]
fn the_defect_orbitals_are_selected_and_the_bare_embedding_is_exact() {
    let ctx = Ctx::new();
    let (atoms, centre) = defect_chain(3);
    let system = hartree_fock(&ctx, &atoms, "STO-3G");
    let at = positions(&atoms);
    let result = embed(&ctx, &system, &at, settings(centre, Screening::Bare));
    println!("weights inside the sphere: {:.4?}", result.weights);
    assert_eq!(result.active, vec![2, 3], "{:?}", result.weights);
    assert_eq!(result.core, vec![0, 1]);
    assert_eq!(result.electrons, 2);
    assert!(result.screened.is_none() && result.screening_transitions == 0);
    assert!((result.region.mean_field_energy - system.scf_total).abs() < 1e-8);
    for (mine, theirs) in result.orbital_energies.iter().zip(&system.orbital_energies) {
        assert!((mine - theirs).abs() < 1e-6);
    }
    let states = &result.bare.states;
    assert_eq!(states.len(), 4);
    assert_eq!(states[0].multiplicity, Some(1));
    assert_eq!(states[1].multiplicity, Some(3));
    assert!(states[0].excitation == 0.0 && states[1].excitation > 0.0);
    let triplet =
        casci::run(&ctx, &result.bare.hamiltonian, Sector { alpha: 2, beta: 0 }).expect("triplet");
    assert!((triplet.active_energy - states[1].energy).abs() < 1e-10);
    println!(
        "bare: singlet-triplet {:.6} Ha, first singlet excitation {:.6} Ha",
        states[1].excitation, states[2].excitation
    );
    let localisation = &result.errors[0];
    assert_eq!(localisation.name, "active_space.localisation");
    assert!(localisation.value.expect("weight") < 0.5);
    assert!(
        result
            .errors
            .iter()
            .any(|t| t.name == "supercell.size" && t.value.is_none())
    );

    // Every orbital active: the sphere holds the whole chain.
    let all = Settings {
        selection: Selection {
            centre,
            radius: 100.0,
            threshold: 0.5,
        },
        screening: Screening::Crpa,
        states: 2,
    };
    let whole = embed(&ctx, &system, &at, all);
    assert_eq!(whole.active.len(), 6);
    let total = whole.bare.states[0].energy + whole.bare.hamiltonian.core_energy + system.nuclear;
    assert!((total - system.full_ci_total(&ctx)).abs() < 1e-9);
    // Nothing is left to screen: the constrained interaction is the bare
    // one to the bit.
    assert_eq!(whole.screening_transitions, 0);
    let screened = whole.screened.expect("screened");
    for (a, b) in screened
        .hamiltonian
        .two_body
        .iter()
        .zip(&whole.bare.hamiltonian.two_body)
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((screened.states[1].excitation - whole.bare.states[1].excitation).abs() < 1e-9);
}

/// Gaussian elimination with partial pivoting for several right-hand sides.
fn solve_general(a: &mut [f64], b: &mut [f64], n: usize, columns: usize) {
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row * n + col].abs() > a[pivot * n + col].abs() {
                pivot = row;
            }
        }
        for k in 0..n {
            a.swap(col * n + k, pivot * n + k);
        }
        for k in 0..columns {
            b.swap(col * columns + k, pivot * columns + k);
        }
        for row in 0..n {
            if row != col {
                let factor = a[row * n + col] / a[col * n + col];
                for k in 0..n {
                    a[row * n + k] -= factor * a[col * n + k];
                }
                for k in 0..columns {
                    b[row * columns + k] -= factor * b[col * columns + k];
                }
            }
        }
    }
    for row in 0..n {
        for k in 0..columns {
            b[row * columns + k] /= a[row * n + row];
        }
    }
}

/// The screened interaction solved a second way: `W = v + v P W` with the
/// static polarisation `P_t = −4/(ε_a − ε_i)` of every screening transition,
/// as the unsymmetric linear system `(1 − B P) X = L`, by elimination.
fn dyson(ctx: &Ctx, system: &Molecular, active: &[usize], constrained: bool) -> Vec<f64> {
    let nmo = system.nmo();
    let mo = ao2mo::full(ctx, &system.eri, &system.coefficients).expect("mo integrals");
    let g = |p: usize, q: usize, r: usize, s: usize| mo[((p * nmo + q) * nmo + r) * nmo + s];
    let mut transitions = Vec::new();
    for i in 0..system.occupied {
        for a in system.occupied..nmo {
            if !(constrained && active.contains(&i) && active.contains(&a)) {
                transitions.push((i, a));
            }
        }
    }
    let (t, m) = (transitions.len(), active.len());
    let polarisation: Vec<f64> = transitions
        .iter()
        .map(|&(i, a)| -4.0 / (system.orbital_energies[a] - system.orbital_energies[i]))
        .collect();
    let mut matrix = vec![0.0; t * t];
    for (row, &(i, a)) in transitions.iter().enumerate() {
        for (col, &(j, b)) in transitions.iter().enumerate() {
            matrix[row * t + col] =
                f64::from(u8::from(row == col)) - g(i, a, j, b) * polarisation[col];
        }
    }
    let mut x = vec![0.0; t * m * m];
    for (row, &(i, a)) in transitions.iter().enumerate() {
        for (r, &cr) in active.iter().enumerate() {
            for (s, &cs) in active.iter().enumerate() {
                x[row * m * m + r * m + s] = g(i, a, cr, cs);
            }
        }
    }
    solve_general(&mut matrix, &mut x, t, m * m);
    let mut w = vec![0.0; m * m * m * m];
    for (p, &cp) in active.iter().enumerate() {
        for (q, &cq) in active.iter().enumerate() {
            for (r, &cr) in active.iter().enumerate() {
                for (s, &cs) in active.iter().enumerate() {
                    let mut value = g(cp, cq, cr, cs);
                    for (row, &(i, a)) in transitions.iter().enumerate() {
                        value += g(cp, cq, i, a) * polarisation[row] * x[row * m * m + r * m + s];
                    }
                    w[((p * m + q) * m + r) * m + s] = value;
                }
            }
        }
    }
    w
}

/// The constrained-RPA interaction equals the Dyson equation solved by
/// elimination, lies between the RPA and the bare interaction on every
/// diagonal element, and comes with a double counting that makes the
/// reference the mean field of the effective Hamiltonian: its Fock matrix in
/// the active space is the reference's orbital energies.
#[test]
fn the_screened_interaction_and_its_double_counting() {
    let ctx = Ctx::new();
    let (atoms, centre) = defect_chain(3);
    let system = hartree_fock(&ctx, &atoms, "STO-3G");
    let at = positions(&atoms);
    let crpa = embed(&ctx, &system, &at, settings(centre, Screening::Crpa));
    let rpa = embed(&ctx, &system, &at, settings(centre, Screening::Rpa));
    assert_eq!(crpa.screening_transitions, 8);
    assert_eq!(rpa.screening_transitions, 9);
    let constrained = crpa.screened.as_ref().expect("crpa");
    let full = rpa.screened.as_ref().expect("rpa");
    for (which, solved, flag) in [("cRPA", constrained, true), ("RPA", full, false)] {
        let reference = dyson(&ctx, &system, &crpa.active, flag);
        for (mine, theirs) in solved.hamiltonian.two_body.iter().zip(&reference) {
            assert!((mine - theirs).abs() < 1e-10, "{which}: {mine} vs {theirs}");
        }
    }
    let m = crpa.active.len();
    let diagonal = |h: &[f64], p: usize| h[((p * m + p) * m + p) * m + p];
    for p in 0..m {
        let bare = diagonal(&crpa.bare.hamiltonian.two_body, p);
        let middle = diagonal(&constrained.hamiltonian.two_body, p);
        let low = diagonal(&full.hamiltonian.two_body, p);
        println!("(pp|pp), orbital {p}: bare {bare:.6}, cRPA {middle:.6}, RPA {low:.6} Ha");
        // The one transition the constraint removes is odd under the
        // chain's inversion and cannot screen an even density, so the RPA
        // and the constrained value coincide here; the order is not strict.
        assert!(low <= middle + 1e-12 && middle < bare);
    }
    // The exchange element is the removed transition's own density: there
    // the order is strict.
    let exchange = |h: &[f64]| h[m * m + 1];
    let (bare, middle, low) = (
        exchange(&crpa.bare.hamiltonian.two_body),
        exchange(&constrained.hamiltonian.two_body),
        exchange(&full.hamiltonian.two_body),
    );
    println!("(01|01): bare {bare:.6}, cRPA {middle:.6}, RPA {low:.6} Ha");
    assert!(low < middle - 1e-4 && middle <= bare + 1e-12);
    // The Hartree–Fock Fock matrix of the effective Hamiltonian.
    let h = &constrained.hamiltonian;
    for p in 0..m {
        for q in 0..m {
            let k = 0;
            let fock = h.one_body.get(p, q) + 2.0 * h.two_body[((p * m + q) * m + k) * m + k]
                - h.two_body[((p * m + k) * m + q) * m + k];
            let target = if p == q {
                system.orbital_energies[crpa.active[p]]
            } else {
                0.0
            };
            assert!((fock - target).abs() < 1e-6, "{p} {q}: {fock} vs {target}");
        }
    }
    let effect = crpa
        .errors
        .iter()
        .find(|t| t.name == "screening.effect")
        .expect("term");
    assert_eq!(effect.basis, Basis::Measured);
    assert!(effect.value.expect("measured") > 1e-3);
    println!(
        "singlet-triplet: bare {:.6}, cRPA {:.6} Ha; first singlet: bare {:.6}, cRPA {:.6} Ha",
        crpa.bare.states[1].excitation,
        constrained.states[1].excitation,
        crpa.bare.states[2].excitation,
        constrained.states[2].excitation
    );
    assert_eq!(constrained.states[0].multiplicity, Some(1));
    assert_eq!(constrained.states[1].multiplicity, Some(3));
    assert_eq!(
        constrained.hamiltonian.core_energy.to_bits(),
        0.0_f64.to_bits()
    );
    assert!((constrained.states[2].excitation - crpa.bare.states[2].excitation).abs() > 1e-4);

    // A longer chain is the larger "supercell": the size term is measured.
    let (longer, middle) = defect_chain(5);
    let larger = embed(
        &ctx,
        &hartree_fock(&ctx, &longer, "STO-3G"),
        &positions(&longer),
        settings(middle, Screening::Crpa),
    );
    assert_eq!(larger.active.len(), 2);
    let term = qdet::size_term(&crpa, &larger).expect("two states each");
    println!("{}", term.detail);
    assert_eq!(term.basis, Basis::Measured);
    assert!(term.value.expect("measured") < 0.05);
}

/// References the method is not defined for, selections that select
/// nothing, and malformed input are refused by name; memory, cancellation
/// and the thread count behave.
#[test]
fn refusals_memory_cancellation_and_thread_count() {
    let ctx = Ctx::new();
    let (atoms, centre) = defect_chain(3);
    let system = hartree_fock(&ctx, &atoms, "STO-3G");
    let at = positions(&atoms);
    let good = settings(centre, Screening::Crpa);
    let code = |reference: &qemicore_embed::Reference<'_>, at: &[[f64; 3]], settings: Settings| {
        let error = qdet::run(&ctx, reference, at, settings).unwrap_err();
        assert_eq!(ctx.memory().used(), 0);
        (error.code().to_owned(), error.to_string())
    };
    // The two lowest occupied orbitals rotated into one another: the same
    // determinant, no longer canonical.
    let mut rotated = system.coefficients.clone();
    let (c, s) = (0.8_f64, 0.6_f64);
    for mu in 0..rotated.rows() {
        let (a, b) = (rotated.get(mu, 0), rotated.get(mu, 1));
        rotated.set(mu, 0, c * a - s * b);
        rotated.set(mu, 1, s * a + c * b);
    }
    let mut reference = system.reference();
    reference.coefficients = &rotated;
    let (kind, message) = code(&reference, &at, good);
    assert_eq!(kind, "UNSUPPORTED", "{message}");
    assert!(message.contains("canonical"), "{message}");
    let mut open = system.reference();
    open.beta -= 1;
    assert_eq!(code(&open, &at, good).0, "UNSUPPORTED");

    let reference = system.reference();
    assert_eq!(code(&reference, &at[1..], good).0, "INVALID_INPUT");
    let nowhere = Settings {
        selection: Selection {
            centre: [500.0, 0.0, 0.0],
            ..good.selection
        },
        ..good
    };
    let (kind, message) = code(&reference, &at, nowhere);
    assert_eq!(kind, "INVALID_INPUT");
    assert!(message.contains("no orbital"), "{message}");
    for settings in [
        Settings { states: 0, ..good },
        Settings {
            selection: Selection {
                threshold: 0.0,
                ..good.selection
            },
            ..good
        },
        Settings {
            selection: Selection {
                radius: -1.0,
                ..good.selection
            },
            ..good
        },
    ] {
        assert_eq!(code(&reference, &at, settings).0, "INVALID_INPUT");
    }

    let bytes = qdet::workspace_bytes(6, 3).expect("bytes");
    assert_eq!(bytes % (1 << 20), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = qdet::run(&short, &reference, &at, good).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED", "{error}");
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        qdet::run(&cancelled, &reference, &at, good)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert!(qdet::workspace_bytes(usize::MAX, 1).is_err());

    let bits = |threads| {
        in_pool(threads, || {
            let result = embed(&Ctx::new(), &system, &at, good);
            let screened = result.screened.expect("screened");
            (
                screened.states[1].excitation.to_bits(),
                result.bare.states[0].energy.to_bits(),
            )
        })
    };
    let one = bits(1);
    assert_eq!(one, bits(2));
    assert_eq!(one, bits(8));
}
