//! Spin–orbit state interaction fully on top of spin-free X2C-1e: the X2C
//! RHF reference, TDA (CIS) and CASCI states built with the X2C core
//! Hamiltonian, and the X2C picture-changed operators between them.
//!
//! * **PySCF 2.13**, generated once (`fixtures/SOC_X2C_STATES.md`): water
//!   and HCl in STO-3G (rotated off every axis), `scf.RHF(mol).sfx2c1e()`,
//!   PySCF's own TDA operator on that reference diagonalised outright, and
//!   for water `mcscf.CASCI(4e, 4o)` on it; the three X2C operators
//!   (one-electron, SOMF, one-centre) built from PySCF's spin-free `X`, `R`
//!   and `int1e_pnucxp`/`int2e_p1vxp1`, coupled with the formulas of
//!   `fixtures/SOC_STATES.md`. HCl's Π states are degenerate, so couplings
//!   are compared summed over degenerate groups, with the coupled energies.
//! * **The states are the X2C ones**: the nonrelativistic RHF of the same
//!   fixture is reproduced too, and HCl's excitations move under X2C by far
//!   more than the tolerance.
//! * **Determinism** at one and three threads, bit for bit.

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/soc_x2c_states_pyscf.rs"]
mod fixture;

use std::collections::BTreeMap;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active;
use qemicore_corr::casci::{self, Sector};
use qemicore_dft::tddft::{self, Determinant, Molecular, Spin, tda};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::soc::ao_operator::{self, Kind};
use qemicore_props::soc::{
    self as interaction, Configuration, Coupling, Excitation, Input, Operator, Settings, States,
    Tda,
};
use qemicore_scf::stability::StabilityMode;
use qemicore_scf::{ScfSettings, rhf, x2c};
use qemicore_tensor::dense::Matrix;

/// Levels of one multiplicity closer than this, in Hartree, form one group
/// (the fixture's grouping).
const DEGENERATE: f64 = 1e-6;

fn system(spec: &fixture::System) -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        spec.atoms
            .iter()
            .map(|(sym, p)| Atom::new(sym, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

#[test]
fn the_vendored_basis_is_the_one_pyscf_used() {
    for spec in [&fixture::WATER, &fixture::HCL] {
        let (_, basis) = system(spec);
        assert_eq!(basis.shells.len(), spec.shells.len());
        for (ours, s) in basis.shells.iter().zip(spec.shells) {
            let p = spec.atoms[s.atom].1;
            let theirs = Shell::new(
                s.l,
                s.exponents.to_vec(),
                s.coefficients,
                Point::bohr(p[0], p[1], p[2]),
                s.atom,
            )
            .unwrap();
            assert_eq!((ours.l, ours.atom), (theirs.l, theirs.atom));
            assert_eq!(ours.exponents, theirs.exponents);
            for (a, b) in ours.coefficients.iter().zip(&theirs.coefficients) {
                assert!((a - b).abs() < 1e-12 * b.abs(), "{a} vs {b}");
            }
        }
    }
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

fn columns(m: &Matrix<f64>, which: std::ops::Range<usize>) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), which.len());
    for (t, s) in which.enumerate() {
        for r in 0..m.rows() {
            out.set(r, t, m.get(r, s));
        }
    }
    out
}

/// What one system gives.
struct Computed {
    scf: f64,
    singlets: Vec<f64>,
    triplets: Vec<f64>,
    tda: Vec<(Kind, Coupling)>,
    cas: Vec<f64>,
    casci: Vec<(Kind, Coupling)>,
}

const KINDS: [Kind; 3] = [Kind::X2cOneElectron, Kind::X2cSomf, Kind::X2cAmfi];

#[allow(clippy::too_many_lines)]
fn compute(ctx: &Ctx, spec: &fixture::System, cas: bool) -> Computed {
    let (mol, basis) = system(spec);
    let engine = MdEngine::new();
    let settings = x2c::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        ..x2c::Settings::default()
    };
    let rhf = x2c::run_rhf(ctx, &mol, &basis, settings).unwrap();

    // TDA (CIS) on the X2C reference: the X2C core enters the Fock matrix.
    let molecular = Molecular::x2c(ctx, &mol, &basis, &engine, &rhf).unwrap();
    let linear = molecular.interaction(ctx).unwrap();
    let reference = molecular
        .reference_for(ctx, Determinant::from(&rhf), &linear)
        .unwrap();
    let solve = |spin| {
        tda::cis(
            ctx,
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

    let one = |op| {
        engine
            .one_electron(ctx, &mol, &basis, op, Derivative::Value)
            .unwrap()
    };
    let positions: [Matrix<f64>; 3] = Axis::ALL.map(|axis| one(OneElectronOperator::Dipole(axis)));

    // CASCI(4e, 4o) over the X2C core, canonical window.
    let roots = cas.then(|| {
        let eri = engine
            .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
            .unwrap();
        let space = active::window(rhf.n_occupied(), rhf.coefficients().cols(), 4, 4).unwrap();
        let (h, _) = active::hamiltonian_symmetric(
            ctx,
            &rhf.hamiltonian.hcore,
            &eri,
            rhf.coefficients(),
            &space,
        )
        .unwrap();
        let roots = casci::roots(ctx, &h, Sector { alpha: 2, beta: 2 }, 4).unwrap();
        let first = space.active[0];
        (roots, columns(rhf.coefficients(), first..first + 4))
    });

    let mut tda = Vec::new();
    let mut casci = Vec::new();
    for kind in KINDS {
        let z = ao_operator::build(ctx, &mol, &basis, rhf.density(), kind)
            .unwrap()
            .spatial;
        let orbitals = reference.coefficients();
        let (zm, rm) = (
            interaction::to_orbitals(ctx, &z, orbitals).unwrap(),
            interaction::to_orbitals(ctx, &positions, orbitals).unwrap(),
        );
        let coupling = interaction::run(
            ctx,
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
        tda.push((kind, coupling));
        if let Some((roots, active_orbitals)) = &roots {
            let (za, ra) = (
                interaction::to_orbitals(ctx, &z, active_orbitals).unwrap(),
                interaction::to_orbitals(ctx, &positions, active_orbitals).unwrap(),
            );
            let coupling = interaction::run(
                ctx,
                &Input {
                    operator: Operator {
                        spatial: [&za[0], &za[1], &za[2]],
                        position: [&ra[0], &ra[1], &ra[2]],
                    },
                    states: States::Determinants {
                        orbitals: 4,
                        states: roots
                            .iter()
                            .map(|r| Configuration {
                                energy: r.energy,
                                determinants: &r.determinants,
                                coefficients: &r.coefficients,
                            })
                            .collect(),
                    },
                },
                Settings::default(),
            )
            .unwrap();
            casci.push((kind, coupling));
        }
    }
    Computed {
        scf: rhf.energy_total(),
        singlets: singlets.states.iter().map(|s| s.energy).collect(),
        triplets: triplets.states.iter().map(|s| s.energy).collect(),
        tda,
        cas: roots
            .iter()
            .flat_map(|(r, _)| r.iter().map(|r| r.energy + rhf.energy_nuclear()))
            .collect(),
        casci,
    }
}

fn close(label: &str, ours: f64, theirs: f64, relative: f64, absolute: f64) {
    eprintln!("{label}: deviation {:.1e}", (ours - theirs).abs());
    assert!(
        (ours - theirs).abs() <= relative * theirs.abs() + absolute,
        "{label}: {ours:e} vs PySCF {theirs:e}"
    );
}

/// Canonical name of a group: its labels sorted and joined by `+`.
fn group_key(labels: &str) -> String {
    let mut parts: Vec<&str> = labels.split('+').collect();
    parts.sort_unstable();
    parts.join("+")
}

/// `√(Σ rss²)` over the pairs between (or within) degenerate groups, keyed
/// by the unordered pair of group names.
fn group_couplings(c: &Coupling) -> BTreeMap<(String, String), f64> {
    let mut order: Vec<usize> = (0..c.levels.len()).collect();
    order.sort_by(|&a, &b| {
        (c.levels[a].multiplicity, c.levels[a].energy)
            .partial_cmp(&(c.levels[b].multiplicity, c.levels[b].energy))
            .unwrap()
    });
    let mut group_of = vec![0; c.levels.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &level in &order {
        let joins = groups.last().is_some_and(|g| {
            let first = &c.levels[g[0]];
            first.multiplicity == c.levels[level].multiplicity
                && (first.energy - c.levels[level].energy).abs() < DEGENERATE
        });
        if !joins {
            groups.push(Vec::new());
        }
        groups.last_mut().unwrap().push(level);
        group_of[level] = groups.len() - 1;
    }
    let names: Vec<String> = groups
        .iter()
        .map(|g| {
            group_key(
                &g.iter()
                    .map(|&l| c.levels[l].label.as_str())
                    .collect::<Vec<_>>()
                    .join("+"),
            )
        })
        .collect();
    let mut out = BTreeMap::new();
    for pair in &c.pairs {
        let (a, b) = (
            names[group_of[pair.bra]].clone(),
            names[group_of[pair.ket]].clone(),
        );
        let key = if a <= b { (a, b) } else { (b, a) };
        *out.entry(key).or_insert(0.0) += pair.root_sum_square * pair.root_sum_square;
    }
    out.into_iter().map(|(k, v)| (k, v.sqrt())).collect()
}

fn agrees(name: &str, c: &Coupling, reference: &fixture::Interaction) {
    let ours = group_couplings(c);
    for &(a, b, v) in reference.group_rss {
        let (a, b) = (group_key(a), group_key(b));
        let key = if a <= b { (a, b) } else { (b, a) };
        let value = *ours
            .get(&key)
            .unwrap_or_else(|| panic!("{name}: no coupling between {key:?}"));
        close(&format!("{name} {key:?}"), value, v, 1e-7, 1e-6);
    }
    assert_eq!(c.mixed.len(), reference.mixed.len(), "{name}");
    for (k, (ours, theirs)) in c.mixed.iter().zip(reference.mixed).enumerate() {
        close(
            &format!("{name} mixed {k}"),
            ours.energy,
            *theirs,
            0.0,
            2e-9,
        );
    }
}

fn kind_named(name: &str) -> Kind {
    Kind::parse(name).unwrap()
}

#[test]
fn water_states_and_couplings_match_pyscf() {
    let ctx = Ctx::new();
    let spec = &fixture::WATER;
    let c = compute(&ctx, spec, true);
    close("SCF", c.scf, spec.scf_energy, 0.0, 1e-9);
    for (ours, theirs) in c.singlets.iter().zip(spec.singlets) {
        close("TDA singlet", *ours, *theirs, 0.0, 1e-8);
    }
    for (ours, theirs) in c.triplets.iter().zip(spec.triplets) {
        close("TDA triplet", *ours, *theirs, 0.0, 1e-8);
    }
    assert_eq!(c.cas.len(), spec.cas_energies.len());
    for (ours, theirs) in c.cas.iter().zip(spec.cas_energies) {
        close("CASCI", *ours, *theirs, 0.0, 1e-8);
    }
    for ((kind, tda), (name, reference)) in c.tda.iter().zip(spec.tda) {
        assert_eq!(*kind, kind_named(name));
        agrees(&format!("water TDA {name}"), tda, reference);
    }
    for ((kind, cas), (name, reference)) in c.casci.iter().zip(spec.cas) {
        assert_eq!(*kind, kind_named(name));
        agrees(&format!("water CASCI {name}"), cas, reference);
    }
}

#[test]
fn hydrogen_chloride_states_and_couplings_match_pyscf() {
    let ctx = Ctx::new();
    let spec = &fixture::HCL;
    let c = compute(&ctx, spec, false);
    close("SCF", c.scf, spec.scf_energy, 0.0, 1e-9);
    for (ours, theirs) in c.singlets.iter().zip(spec.singlets) {
        close("TDA singlet", *ours, *theirs, 0.0, 1e-8);
    }
    for (ours, theirs) in c.triplets.iter().zip(spec.triplets) {
        close("TDA triplet", *ours, *theirs, 0.0, 1e-8);
    }
    for ((kind, tda), (name, reference)) in c.tda.iter().zip(spec.tda) {
        assert_eq!(*kind, kind_named(name));
        agrees(&format!("HCl TDA {name}"), tda, reference);
    }

    // The same fixture's nonrelativistic RHF is reproduced by the ordinary
    // path, and X2C moves the excitations well beyond the tolerance.
    let (mol, basis) = system(spec);
    let engine = MdEngine::new();
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let scf = rhf::run_with(&ctx, &mol, &basis, &engine, settings, None).unwrap();
    close(
        "nonrelativistic SCF",
        scf.energy_total,
        spec.nonrelativistic_scf_energy,
        0.0,
        1e-9,
    );
    let molecular = Molecular::new(&ctx, &mol, &basis, &engine, settings, &scf, None).unwrap();
    let linear = molecular.interaction(&ctx).unwrap();
    let reference = molecular.reference(&ctx, &scf, &linear).unwrap();
    let plain = tda::cis(
        &ctx,
        &reference,
        tddft::Settings {
            roots: 1,
            spin: Spin::Singlet,
            tolerance: 1e-9,
            ..tddft::Settings::default()
        },
    )
    .unwrap();
    let shift = (plain.states[0].energy - c.singlets[0]).abs();
    assert!(shift > 1e-4, "X2C shift of the lowest singlet {shift:e}");
}

/// Bits of everything a coupling reports that the tests read.
fn fingerprint(c: &Computed) -> Vec<u64> {
    let mut out: Vec<u64> = c
        .singlets
        .iter()
        .chain(&c.triplets)
        .chain(&c.cas)
        .map(|e| e.to_bits())
        .collect();
    for (_, coupling) in c.tda.iter().chain(&c.casci) {
        out.extend(coupling.mixed.iter().map(|m| m.energy.to_bits()));
        for pair in &coupling.pairs {
            for e in &pair.elements {
                out.push(e.value.re.to_bits());
                out.push(e.value.im.to_bits());
            }
        }
    }
    out
}

#[test]
fn deterministic_across_thread_counts() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fingerprint(&compute(&Ctx::new(), &fixture::WATER, true)))
    };
    assert_eq!(run(1), run(3));
}
