//! Spin–orbit state interaction with the X2C picture-changed operator,
//! against the Breit–Pauli one, at fixed (nonrelativistic RHF/TDA) states.
//!
//! * **Anchor**: the Breit–Pauli SOMF S0–T1 coupling of formaldehyde is the
//!   PySCF number of `fixtures/SOC_STATES.md` (51.02 cm⁻¹), so the states
//!   and the plumbing are the validated ones.
//! * **The difference** the picture change makes to a coupling is small
//!   below argon and of the size of the operator's own change: formaldehyde
//!   (C, O) and HCl in STO-3G, with every operator kind.
//! * **Names**: every kind parses from its name and states its approximations.

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code)]
#[path = "fixtures/soc_states_pyscf.rs"]
mod fixture;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_dft::tddft::{self, Molecular, Spin};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::soc::ao_operator::{self, Kind};
use qemicore_props::soc::{
    self as interaction, Coupling, Excitation, Input, Operator, Settings, States, Tda,
};
use qemicore_scf::ScfSettings;
use qemicore_scf::rhf;
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;

fn formaldehyde() -> Molecule {
    Molecule::new(
        fixture::ATOMS
            .iter()
            .map(|(sym, p)| Atom::new(sym, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap()
}

/// HCl at 1.2746 Å along z.
fn hydrogen_chloride() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Cl", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 0.0, 2.4086)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

fn excitations(set: &tddft::Excitations) -> Vec<Excitation<'_>> {
    set.states
        .iter()
        .map(|s| Excitation {
            energy: s.energy,
            amplitudes: &s.x,
        })
        .collect()
}

/// RHF, three TDA singlets and triplets, and the coupling by each kind.
fn couplings(mol: &Molecule, kinds: &[Kind]) -> Vec<(Kind, Coupling, Option<f64>)> {
    let ctx = Ctx::new();
    let basis = BasisSet::build("STO-3G", mol).unwrap();
    let engine = MdEngine::new();
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let scf = rhf::run_with(&ctx, mol, &basis, &engine, settings, None).unwrap();
    let molecular = Molecular::new(&ctx, mol, &basis, &engine, settings, &scf, None).unwrap();
    let linear = molecular.interaction(&ctx).unwrap();
    let reference = molecular.reference(&ctx, &scf, &linear).unwrap();
    let solve = |spin| {
        tddft::tda::run(
            &ctx,
            &reference,
            tddft::Settings {
                roots: 3,
                spin,
                tolerance: 1e-9,
                ..tddft::Settings::default()
            },
        )
        .unwrap()
    };
    let (singlets, triplets) = (solve(Spin::Singlet), solve(Spin::Triplet));
    let positions: [Matrix<f64>; 3] = Axis::ALL.map(|axis| {
        engine
            .one_electron(
                &ctx,
                mol,
                &basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
            .unwrap()
    });
    let orbitals = reference.coefficients();
    let rm = interaction::to_orbitals(&ctx, &positions, orbitals).unwrap();
    kinds
        .iter()
        .map(|&kind| {
            let op = ao_operator::build(&ctx, mol, &basis, &scf.density, kind).unwrap();
            let zm = interaction::to_orbitals(&ctx, &op.spatial, orbitals).unwrap();
            let coupling = interaction::run(
                &ctx,
                &Input {
                    operator: Operator {
                        spatial: [&zm[0], &zm[1], &zm[2]],
                        position: [&rm[0], &rm[1], &rm[2]],
                    },
                    states: States::Tda(Tda {
                        occupied: reference.occupied(),
                        virtuals: reference.virtuals(),
                        singlets: excitations(&singlets),
                        triplets: excitations(&triplets),
                    }),
                },
                Settings::default(),
            )
            .unwrap();
            (kind, coupling, op.picture_change)
        })
        .collect()
}

fn rss(c: &Coupling, bra: &str, ket: &str) -> f64 {
    let index = |label: &str| c.levels.iter().position(|l| l.label == label).unwrap();
    let (a, b) = (index(bra), index(ket));
    c.pairs
        .iter()
        .find(|p| (p.bra, p.ket) == (a.min(b), a.max(b)))
        .unwrap()
        .root_sum_square
}

fn get(all: &[(Kind, Coupling, Option<f64>)], kind: Kind) -> (&Coupling, Option<f64>) {
    let (_, c, pc) = all.iter().find(|(k, _, _)| *k == kind).unwrap();
    (c, *pc)
}

/// Formaldehyde S0–T1 and HCl S0–T1 (to its π triplet), cm⁻¹, on the
/// generation date: Breit–Pauli SOMF 51.0234 and 209.1067, X2C SOMF 50.9707
/// and 207.6472 — a 0.10 % and a 0.70 % reduction, the same 0.0528 and
/// 1.4594 cm⁻¹ for the bare, SOMF and one-centre operators.
#[test]
fn the_picture_change_lowers_couplings_slightly_below_argon() {
    for (name, mol, window) in [
        ("H2CO", formaldehyde(), (5e-4, 2e-3)),
        ("HCl", hydrogen_chloride(), (4e-3, 1e-2)),
    ] {
        let all = couplings(&mol, &Kind::ALL);
        if name == "H2CO" {
            // The anchor: PySCF's Breit-Pauli SOMF coupling (SOC_STATES.md).
            let (somf, _) = get(&all, Kind::Somf);
            let reference = fixture::OPERATORS
                .iter()
                .find(|(k, _, _)| *k == "somf")
                .unwrap()
                .1
                .rss
                .iter()
                .find(|(a, b, _)| (*a, *b) == ("S0", "T1"))
                .unwrap()
                .2;
            let value = rss(somf, "S0", "T1");
            assert!(
                (value / reference - 1.0).abs() < 1e-6,
                "{value} vs {reference}"
            );
        }
        let mut shifts = Vec::new();
        for (bp, x2c) in [
            (Kind::OneElectron, Kind::X2cOneElectron),
            (Kind::Somf, Kind::X2cSomf),
            (Kind::Amfi, Kind::X2cAmfi),
        ] {
            let ((a, none), (b, pc)) = (get(&all, bp), get(&all, x2c));
            assert!(none.is_none());
            let pc = pc.unwrap();
            assert!(
                pc > window.0 && pc < window.1,
                "{name}: operator change {pc:e}"
            );
            let (va, vb) = (rss(a, "S0", "T1"), rss(b, "S0", "T1"));
            let reduction = 1.0 - vb / va;
            assert!(
                reduction > 0.0 && reduction < 2.0 * window.1,
                "{name} {}: {va} -> {vb}",
                x2c.name()
            );
            shifts.push(va - vb);
            // Every coupling larger than 1 cm^-1 is lowered.
            for (p, q) in a.pairs.iter().zip(&b.pairs) {
                if p.root_sum_square > 1.0 {
                    assert!(q.root_sum_square < p.root_sum_square, "{name}: {p:?}");
                }
            }
        }
        // The picture change is a change of the one-electron term alone, and
        // S0-T1 is one real amplitude: the same shift whatever the
        // two-electron terms.
        for s in &shifts[1..] {
            assert!((s - shifts[0]).abs() < 1e-6, "{name}: {shifts:?}");
        }
    }
}

#[test]
fn kinds_round_trip_and_name_their_approximations() {
    for kind in Kind::ALL {
        assert_eq!(Kind::parse(kind.name()), Some(kind));
        let text = kind.approximations().join("; ");
        assert_eq!(kind.is_x2c(), kind.name().starts_with("x2c_"));
        if kind.is_x2c() {
            assert!(text.contains("spin-free X2C-1e decoupling"), "{text}");
        } else {
            assert!(text.contains("untransformed"), "{text}");
        }
        if matches!(kind, Kind::X2cSomf | Kind::X2cAmfi) {
            assert!(text.contains("Breit-Pauli level"), "{text}");
        }
    }
    assert_eq!(Kind::parse("x2c"), None);
}
