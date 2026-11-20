//! What the multireference perturbation theories are invariant to, and
//! whether they are separable.
//!
//! - **Orbital rotations.** The uncontracted and partially contracted NEVPT2
//!   energies and the CASPT2 energy are properties of the core, active and
//!   external *spaces*. The strongly contracted energy is invariant to the
//!   active orbitals, and — being defined in semicanonical core and external
//!   orbitals the method rotates to — to the supplied core and external
//!   orbitals wherever the Fock eigenvalues are distinct.
//! - **Orbital order.** Which columns hold the core, active and external
//!   orbitals is bookkeeping.
//! - **Separability.** NEVPT2 is exactly additive over non-interacting
//!   systems, in all three contractions. CASPT2 is not in general; what it
//!   does is measured and printed, and asserted only where the theory
//!   guarantees it.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule, rotated};
use mrpt_support::orbital_hamiltonian;
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, Settings};
use qemicore_corr::mrpt::{Reference, caspt2, nevpt2};
use qemicore_tensor::dense::Matrix;

const SINGLET_PAIR: Sector = Sector { alpha: 1, beta: 1 };

/// Strongly contracted, partially contracted, uncontracted, CASPT2.
fn energies(ctx: &Ctx, h: &ActiveHamiltonian, space: &ActiveSpace, sector: Sector) -> [f64; 4] {
    let reference = Reference {
        hamiltonian: h,
        space,
        sector,
    };
    let n = nevpt2::run(
        ctx,
        &reference,
        &nevpt2::Settings {
            partially_contracted: true,
            uncontracted: true,
            ..nevpt2::Settings::default()
        },
    )
    .expect("nevpt2");
    let c = caspt2::run(ctx, &reference, &caspt2::Settings::default()).expect("caspt2");
    [
        n.strongly_contracted.correction,
        n.partially_contracted.expect("pc").correction,
        n.uncontracted.expect("uc").correction,
        c.correction,
    ]
}

fn assert_same(actual: [f64; 4], expected: [f64; 4], tolerance: f64, what: &str) {
    for (k, name) in ["SC", "PC", "UC", "CASPT2"].into_iter().enumerate() {
        assert!(
            (actual[k] - expected[k]).abs() <= tolerance,
            "{what}, {name}: {} against {}, difference {:e}",
            actual[k],
            expected[k],
            actual[k] - expected[k]
        );
    }
}

fn chain(count: usize, spacing: f64) -> Vec<(&'static str, [f64; 3])> {
    (0..count)
        .map(|k| ("H", [0.0, 0.0, spacing * k as f64]))
        .collect()
}

#[test]
fn rotations_inside_the_three_spaces_change_nothing() {
    let ctx = Ctx::new();
    // Six orbitals: two core, two active, two external.
    let mol = molecular(&ctx, &molecule(&chain(6, 1.8), 0), "STO-3G");
    let space = ActiveSpace {
        core: vec![0, 1],
        active: vec![2, 3],
        electrons: 2,
    };
    let at = |c: &Matrix<f64>| {
        let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, c);
        energies(&ctx, &h, &space, SINGLET_PAIR)
    };
    let base = at(&mol.coefficients);
    println!("H6 CAS(2,2) [SC, PC, UC, CASPT2] = {base:?}");
    for (name, p, q) in [("core", 0, 1), ("active", 2, 3), ("external", 4, 5)] {
        let turned = at(&rotated(&mol.coefficients, p, q, 0.61));
        assert_same(turned, base, 1e-10, &format!("{name} rotation"));
    }
    let everything = rotated(
        &rotated(&rotated(&mol.coefficients, 0, 1, -0.4), 2, 3, 1.1),
        4,
        5,
        0.27,
    );
    assert_same(at(&everything), base, 1e-10, "all three rotations");
    // A rotation between spaces changes the reference, and the energies.
    let mixed = at(&rotated(&mol.coefficients, 1, 2, 0.2));
    assert!((mixed[0] - base[0]).abs() > 1e-5);
    assert!((mixed[3] - base[3]).abs() > 1e-5);
}

#[test]
fn the_position_of_an_orbital_in_the_list_is_bookkeeping() {
    let ctx = Ctx::new();
    let mol = molecular(&ctx, &molecule(&chain(6, 1.8), 0), "STO-3G");
    let space = ActiveSpace {
        core: vec![0, 1],
        active: vec![2, 3],
        electrons: 2,
    };
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &mol.coefficients);
    let base = energies(&ctx, &h, &space, SINGLET_PAIR);
    // Columns shuffled so that core, active and external interleave.
    let order = [4, 2, 0, 5, 3, 1];
    let mut shuffled = Matrix::zeros(mol.coefficients.rows(), 6);
    for (slot, &source) in order.iter().enumerate() {
        for row in 0..mol.coefficients.rows() {
            shuffled.set(row, slot, mol.coefficients.get(row, source));
        }
    }
    let place = |orbital: usize| order.iter().position(|&o| o == orbital).expect("orbital");
    let mut core = vec![place(0), place(1)];
    let mut active = vec![place(2), place(3)];
    core.sort_unstable();
    active.sort_unstable();
    let moved = ActiveSpace {
        core,
        active,
        electrons: 2,
    };
    let h = orbital_hamiltonian(&ctx, &mol.core, &mol.eri, &shuffled);
    assert_same(
        energies(&ctx, &h, &moved, SINGLET_PAIR),
        base,
        1e-10,
        "shuffled columns",
    );
}

/// A fragment: its integrals over its own orbitals, and which are which.
struct Fragment {
    h: ActiveHamiltonian,
    core: usize,
    active: usize,
    sector: Sector,
}

impl Fragment {
    fn orbitals(&self) -> usize {
        self.h.one_body.rows()
    }

    fn space(&self) -> ActiveSpace {
        ActiveSpace {
            core: (0..self.core).collect(),
            active: (self.core..self.core + self.active).collect(),
            electrons: self.sector.alpha + self.sector.beta,
        }
    }

    fn energies(&self, ctx: &Ctx) -> [f64; 4] {
        energies(ctx, &self.h, &self.space(), self.sector)
    }
}

/// Two fragments that do not interact at all: every integral with indices on
/// both is zero. The reference of the pair is the product of the fragments'.
fn pair(a: &Fragment, b: &Fragment) -> (ActiveHamiltonian, ActiveSpace, Sector) {
    let (na, nb) = (a.orbitals(), b.orbitals());
    let n = na + nb;
    let mut one_body = Matrix::square(n);
    let mut two_body = vec![0.0; n.pow(4)];
    for (fragment, offset, size) in [(a, 0, na), (b, na, nb)] {
        for p in 0..size {
            for q in 0..size {
                one_body.set(offset + p, offset + q, fragment.h.one_body.get(p, q));
                for r in 0..size {
                    for s in 0..size {
                        two_body
                            [(((offset + p) * n + offset + q) * n + offset + r) * n + offset + s] =
                            fragment.h.two_body[((p * size + q) * size + r) * size + s];
                    }
                }
            }
        }
    }
    let list = |pick: fn(&Fragment) -> std::ops::Range<usize>| {
        pick(a).chain(pick(b).map(|p| na + p)).collect::<Vec<_>>()
    };
    let sector = Sector {
        alpha: a.sector.alpha + b.sector.alpha,
        beta: a.sector.beta + b.sector.beta,
    };
    (
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        },
        ActiveSpace {
            core: list(|f| 0..f.core),
            active: list(|f| f.core..f.core + f.active),
            electrons: sector.alpha + sector.beta,
        },
        sector,
    )
}

/// H2 at the given bond length in 6-31G with CASSCF(2,2) orbitals.
fn hydrogen(ctx: &Ctx, bond: f64) -> Fragment {
    let atoms = [("H", [0.0; 3]), ("H", [0.0, 0.0, bond])];
    let mol: Molecular = molecular(ctx, &molecule(&atoms, 0), "6-31G");
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2,
        nuclear_repulsion: mol.nuclear,
    };
    let settings = Settings {
        energy_tolerance: 1e-12,
        gradient_tolerance: 1e-9,
        ..Settings::default()
    };
    let result = casscf::run(ctx, &reference, &space, SINGLET_PAIR, settings).expect("casscf");
    Fragment {
        h: result.orbital_hamiltonian,
        core: 0,
        active: 2,
        sector: SINGLET_PAIR,
    }
}

/// Helium in 6-31G with its Hartree–Fock orbitals: one core, one external.
fn helium(ctx: &Ctx) -> Fragment {
    let mol = molecular(ctx, &molecule(&[("He", [0.0; 3])], 0), "6-31G");
    Fragment {
        h: orbital_hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients),
        core: 1,
        active: 0,
        sector: Sector { alpha: 0, beta: 0 },
    }
}

#[test]
fn nevpt2_is_additive_over_non_interacting_systems_and_caspt2_is_measured() {
    let ctx = Ctx::new();
    let stretched = hydrogen(&ctx, 2.6);
    let short = hydrogen(&ctx, 1.4);
    let atom = helium(&ctx);
    let (e_stretched, e_short, e_atom) = (
        stretched.energies(&ctx),
        short.energies(&ctx),
        atom.energies(&ctx),
    );

    // An active molecule beside a closed-shell atom that is all core and
    // external: CAS(2,2) with one core orbital.
    let (h, space, sector) = pair(&stretched, &atom);
    let together = energies(&ctx, &h, &space, sector);
    let sum: [f64; 4] = std::array::from_fn(|k| e_stretched[k] + e_atom[k]);
    println!("H2 + He   together {together:?}\n          separate {sum:?}");
    assert_same(
        together,
        [sum[0], sum[1], sum[2], together[3]],
        1e-10,
        "H2 + He",
    );
    let caspt2_closed_shell = together[3] - sum[3];

    // Two active molecules as one CAS(4,4).
    let (h, space, sector) = pair(&stretched, &short);
    let together = energies(&ctx, &h, &space, sector);
    let sum: [f64; 4] = std::array::from_fn(|k| e_stretched[k] + e_short[k]);
    println!("H2 + H2   together {together:?}\n          separate {sum:?}");
    assert_same(
        together,
        [sum[0], sum[1], sum[2], together[3]],
        1e-10,
        "H2 + H2",
    );
    let caspt2_two_active = together[3] - sum[3];

    // A fragment whose three contractions differ, beside one that is all
    // active and has nothing to correct: H4 with CAS(2,2) and stretched
    // minimal-basis H2, together a CAS(4,4) with one core and one external.
    let h4 = molecular(&ctx, &molecule(&chain(4, 1.8), 0), "STO-3G");
    let four = Fragment {
        h: orbital_hamiltonian(&ctx, &h4.core, &h4.eri, &h4.coefficients),
        core: 1,
        active: 2,
        sector: SINGLET_PAIR,
    };
    let h2 = molecular(&ctx, &molecule(&chain(2, 2.6), 0), "STO-3G");
    let two = Fragment {
        h: orbital_hamiltonian(&ctx, &h2.core, &h2.eri, &h2.coefficients),
        core: 0,
        active: 2,
        sector: SINGLET_PAIR,
    };
    let alone = four.energies(&ctx);
    assert!(
        alone[0] - alone[2] > 1e-7,
        "the contractions differ: {alone:?}"
    );
    assert_same(two.energies(&ctx), [0.0; 4], 0.0, "all-active H2");
    let (h, space, sector) = pair(&four, &two);
    let together = energies(&ctx, &h, &space, sector);
    println!("H4 + H2   together {together:?}\n          separate {alone:?}");
    assert_same(
        together,
        [alone[0], alone[1], alone[2], together[3]],
        1e-10,
        "H4 + H2",
    );
    let caspt2_spectator = together[3] - alone[3];

    println!(
        "CASPT2 size-consistency deviation: {caspt2_closed_shell:e} Eh beside a closed-shell \
         atom, {caspt2_two_active:e} Eh for two active molecules, {caspt2_spectator:e} Eh \
         beside an all-active spectator"
    );
    assert!(caspt2_spectator.abs() < 1e-3);
    // Not a theorem for CASPT2. What is asserted is that the deviation is
    // the small effect the literature describes and not an error of
    // evaluation: orders of magnitude under the correlation energy.
    assert!(caspt2_closed_shell.abs() < 1e-3);
    assert!(caspt2_two_active.abs() < 1e-3);
}
