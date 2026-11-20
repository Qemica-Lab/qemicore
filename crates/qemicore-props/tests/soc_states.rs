//! Spin–orbit state interaction for formaldehyde in STO-3G against PySCF,
//! and the selection rules the molecule's symmetry imposes.
//!
//! * **PySCF 2.13**, generated once (`fixtures/SOC_STATES.md`): RHF, three
//!   TDA (CIS) singlets and triplets, and the four lowest CASCI(4e,4o) roots,
//!   coupled by the one-electron Breit–Pauli, SOMF and one-centre operators.
//!   PySCF has no turnkey TDA or CASCI spin–orbit coupling: the reference
//!   builds it from intors, PySCF's TDA vectors (spin-orbital einsums of the
//!   textbook single-excitation formula) and PySCF's FCI vectors (ladder
//!   operators of `pyscf.fci.addons`). Only phase-free numbers are compared:
//!   every `|⟨S M|H_SO|S′ M′⟩|`, root sums of squares, coupled energies and
//!   the lowest triplet's sublevel splittings and emission rates.
//! * **Selection rules** (C2v, C=O along z, molecule in yz): S0 (A1) couples
//!   to T1 (³A2, n→π*) only through `M = 0` (`R_z` is A2); S1 and T1 are both
//!   n→π* and do not couple (El-Sayed); S0 and T2 (³A1) do not couple at all.
//! * **Determinism** at one and three threads, bit for bit.

#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/soc_states_pyscf.rs"]
mod fixture;

use std::sync::OnceLock;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active;
use qemicore_corr::casci::{self, Sector};
use qemicore_dft::tddft::{self, Molecular, Spin};
use qemicore_ints::relativistic::soc;
use qemicore_ints::relativistic::soc::mean_field::{self, Approximation};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::soc::{
    self as interaction, Configuration, Coupling, Excitation, Input, Operator, Settings, States,
    Tda,
};
use qemicore_scf::ScfSettings;
use qemicore_scf::rhf;
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;

fn system() -> (Molecule, BasisSet) {
    let mol = Molecule::new(
        fixture::ATOMS
            .iter()
            .map(|(sym, p)| Atom::new(sym, Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        1,
    )
    .unwrap();
    // The SCF driver rebuilds the basis by name, so the vendored set is used;
    // `the_vendored_basis_is_the_one_pyscf_used` holds it to PySCF's numbers.
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis)
}

#[test]
fn the_vendored_basis_is_the_one_pyscf_used() {
    let (_, basis) = system();
    assert_eq!(basis.shells.len(), fixture::SHELLS.len());
    for (ours, spec) in basis.shells.iter().zip(fixture::SHELLS) {
        let p = fixture::ATOMS[spec.atom].1;
        let theirs = Shell::new(
            spec.l,
            spec.exponents.to_vec(),
            spec.coefficients,
            Point::bohr(p[0], p[1], p[2]),
            spec.atom,
        )
        .unwrap();
        assert_eq!((ours.l, ours.atom), (theirs.l, theirs.atom));
        assert_eq!(ours.exponents, theirs.exponents);
        for (a, b) in ours.coefficients.iter().zip(&theirs.coefficients) {
            assert!((a - b).abs() < 1e-12 * b.abs(), "{a} vs {b}");
        }
    }
}

/// Everything the tests compare, computed once.
struct Computed {
    /// Per operator kind: the TDA and the CAS interaction.
    couplings: Vec<(&'static str, Coupling, Coupling)>,
    scf_energy: f64,
    singlets: Vec<f64>,
    triplets: Vec<f64>,
    cas: Vec<f64>,
    /// Inputs kept for the determinism test.
    tda_operator: [Matrix<f64>; 6],
    tda_vectors: (Vec<Vec<f64>>, Vec<Vec<f64>>),
}

fn columns(m: &Matrix<f64>, range: std::ops::Range<usize>) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), range.len());
    for (t, s) in range.enumerate() {
        for r in 0..m.rows() {
            out.set(r, t, m.get(r, s));
        }
    }
    out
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

#[allow(clippy::too_many_lines)]
fn computed() -> &'static Computed {
    static CELL: OnceLock<Computed> = OnceLock::new();
    CELL.get_or_init(|| {
        let ctx = Ctx::new();
        let (mol, basis) = system();
        let engine = MdEngine::new();
        let mut settings = ScfSettings {
            convergence: 1e-11,
            max_iterations: 200,
            keep_integrals: true,
            ..ScfSettings::default()
        };
        settings.stability.mode = StabilityMode::Off;
        let scf = rhf::run_with(&ctx, &mol, &basis, &engine, settings, None).unwrap();

        // TDA (CIS) singlets and triplets.
        let molecular = Molecular::new(&ctx, &mol, &basis, &engine, settings, &scf, None).unwrap();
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

        // CASCI(4e, 4o) roots in the M_S = 0 sector, canonical RHF orbitals.
        let one = |op| {
            engine
                .one_electron(&ctx, &mol, &basis, op, Derivative::Value)
                .unwrap()
        };
        let core = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .unwrap();
        let eri = engine
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .unwrap();
        let space = active::window(scf.n_occupied, scf.coefficients.cols(), 4, 4).unwrap();
        let (h, _) =
            active::hamiltonian_symmetric(&ctx, &core, &eri, &scf.coefficients, &space).unwrap();
        let roots = casci::roots(&ctx, &h, Sector { alpha: 2, beta: 2 }, 4).unwrap();
        let active_orbitals = columns(&scf.coefficients, space.active[0]..space.active[0] + 4);

        let positions: [Matrix<f64>; 3] =
            Axis::ALL.map(|axis| one(OneElectronOperator::Dipole(axis)));
        let mut couplings = Vec::new();
        let mut tda_operator = None;
        for kind in ["one_electron", "somf", "one_centre"] {
            let z = match kind {
                "one_electron" => soc::breit_pauli_one_electron(&ctx, &mol, &basis).unwrap(),
                "somf" => {
                    mean_field::run(&ctx, &mol, &basis, &scf.density, Approximation::Full)
                        .unwrap()
                        .total
                }
                _ => {
                    mean_field::run(&ctx, &mol, &basis, &scf.density, Approximation::OneCentre)
                        .unwrap()
                        .total
                }
            };
            let orbitals = reference.coefficients();
            let (zm, rm) = (
                interaction::to_orbitals(&ctx, &z, orbitals).unwrap(),
                interaction::to_orbitals(&ctx, &positions, orbitals).unwrap(),
            );
            let tda = interaction::run(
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
            if kind == "somf" {
                tda_operator = Some([
                    zm[0].clone(),
                    zm[1].clone(),
                    zm[2].clone(),
                    rm[0].clone(),
                    rm[1].clone(),
                    rm[2].clone(),
                ]);
            }
            let (za, ra) = (
                interaction::to_orbitals(&ctx, &z, &active_orbitals).unwrap(),
                interaction::to_orbitals(&ctx, &positions, &active_orbitals).unwrap(),
            );
            let cas = interaction::run(
                &ctx,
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
            couplings.push((kind, tda, cas));
        }
        Computed {
            couplings,
            scf_energy: scf.energy_total,
            singlets: singlets.states.iter().map(|s| s.energy).collect(),
            triplets: triplets.states.iter().map(|s| s.energy).collect(),
            cas: roots
                .iter()
                .map(|r| r.energy + scf.energy_nuclear)
                .collect(),
            tda_operator: tda_operator.unwrap(),
            tda_vectors: (
                singlets.states.iter().map(|s| s.x.clone()).collect(),
                triplets.states.iter().map(|s| s.x.clone()).collect(),
            ),
        }
    })
}

fn level(c: &Coupling, label: &str) -> usize {
    c.levels.iter().position(|l| l.label == label).unwrap()
}

/// `|⟨bra M|H|ket M′⟩|` in cm⁻¹, whichever order the pair is listed in.
fn magnitude(c: &Coupling, bra: &str, ket: &str, mb: i64, mk: i64) -> f64 {
    let (b, k) = (level(c, bra), level(c, ket));
    let (pair, flipped) = c
        .pairs
        .iter()
        .find_map(|p| {
            if (p.bra, p.ket) == (b, k) {
                Some((p, false))
            } else if (p.bra, p.ket) == (k, b) {
                Some((p, true))
            } else {
                None
            }
        })
        .unwrap();
    let (mb, mk) = if flipped { (mk, mb) } else { (mb, mk) };
    pair.elements
        .iter()
        .find(|e| e.bra_twice_m == mb && e.ket_twice_m == mk)
        .unwrap()
        .value
        .abs()
}

fn root_sum_square(c: &Coupling, bra: &str, ket: &str) -> f64 {
    let (b, k) = (level(c, bra), level(c, ket));
    c.pairs
        .iter()
        .find(|p| (p.bra, p.ket) == (b, k) || (p.bra, p.ket) == (k, b))
        .unwrap()
        .root_sum_square
}

fn close(label: &str, ours: f64, theirs: f64, relative: f64, absolute: f64) {
    if theirs.abs() > 1e-6 {
        eprintln!(
            "{label}: relative deviation {:.1e}",
            (ours - theirs).abs() / theirs.abs()
        );
    }
    assert!(
        (ours - theirs).abs() <= relative * theirs.abs() + absolute,
        "{label}: {ours:e} vs PySCF {theirs:e}"
    );
}

fn agrees(name: &str, c: &Coupling, reference: &fixture::Interaction) {
    for &(a, b, ma, mb, v) in reference.elements {
        let ours = magnitude(c, a, b, ma, mb);
        close(
            &format!("{name} |<{a} {ma}|H|{b} {mb}>|"),
            ours,
            v,
            1e-5,
            1e-6,
        );
    }
    for &(a, b, v) in reference.rss {
        close(
            &format!("{name} rss {a}-{b}"),
            root_sum_square(c, a, b),
            v,
            1e-5,
            1e-6,
        );
    }
    assert_eq!(c.mixed.len(), reference.mixed.len());
    for (k, (ours, theirs)) in c.mixed.iter().zip(reference.mixed).enumerate() {
        close(
            &format!("{name} mixed {k}"),
            ours.energy,
            *theirs,
            0.0,
            2e-8,
        );
    }
    let phos = c.phosphorescence.as_ref().unwrap();
    assert_eq!(c.levels[phos.triplet].label, "T1");
    for (i, s) in phos.sublevels.iter().enumerate() {
        close(
            &format!("{name} T1 splitting {i}"),
            s.splitting,
            reference.splittings[i],
            1e-4,
            1e-6,
        );
        // Near-degenerate sublevels with vanishing rates mix freely; the floor
        // is far below any rate that is not zero by symmetry.
        close(
            &format!("{name} T1 rate {i}"),
            s.rate,
            reference.rates[i],
            1e-4,
            1e-12,
        );
    }
    close(
        &format!("{name} thermal rate"),
        phos.thermal_rate,
        reference.thermal_rate,
        1e-4,
        1e-12,
    );
}

#[test]
fn spin_free_states_match_pyscf() {
    let c = computed();
    close("SCF", c.scf_energy, fixture::SCF_ENERGY, 0.0, 1e-9);
    for (ours, theirs) in c.singlets.iter().zip(fixture::TDA_SINGLETS) {
        close("TDA singlet", *ours, *theirs, 0.0, 1e-8);
    }
    for (ours, theirs) in c.triplets.iter().zip(fixture::TDA_TRIPLETS) {
        close("TDA triplet", *ours, *theirs, 0.0, 1e-8);
    }
    for (ours, theirs) in c.cas.iter().zip(fixture::CAS_ENERGIES) {
        close("CASCI", *ours, *theirs, 0.0, 1e-8);
    }
}

#[test]
fn tda_state_interaction_matches_pyscf() {
    for ((kind, tda, _), (name, reference, _)) in
        computed().couplings.iter().zip(fixture::OPERATORS)
    {
        assert_eq!(kind, name);
        agrees(&format!("TDA {kind}"), tda, reference);
    }
}

#[test]
fn casci_state_interaction_matches_pyscf() {
    for ((kind, _, cas), (name, _, reference)) in
        computed().couplings.iter().zip(fixture::OPERATORS)
    {
        assert_eq!(kind, name);
        let labels: Vec<&str> = cas.levels.iter().map(|l| l.label.as_str()).collect();
        assert_eq!(labels, ["S0", "T1", "S1", "T2"]);
        agrees(&format!("CAS {kind}"), cas, reference);
    }
}

#[test]
fn symmetry_forbidden_couplings_vanish() {
    for (kind, tda, cas) in &computed().couplings {
        for c in [tda, cas] {
            let allowed = root_sum_square(c, "S0", "T1");
            assert!(allowed > 10.0, "{kind}: S0-T1 {allowed}");
            // R_z alone: only M = 0.
            assert!(magnitude(c, "S0", "T1", 0, 2) < 1e-9 * allowed);
            assert!(magnitude(c, "S0", "T1", 0, -2) < 1e-9 * allowed);
            // El-Sayed: 1(n pi*) and 3(n pi*) do not couple; S0 and 3A1 do not.
            assert!(root_sum_square(c, "S1", "T1") < 1e-9 * allowed, "{kind}");
            assert!(root_sum_square(c, "S0", "T2") < 1e-9 * allowed, "{kind}");
            assert!(c.hermiticity_error < 1e-13);
            for p in &c.pairs {
                assert!(p.wigner_eckart_residual < 1e-9 * allowed);
            }
        }
    }
}

#[test]
fn the_two_electron_terms_screen_the_one_electron_coupling() {
    let rss = |kind: &str| {
        let (_, tda, _) = computed()
            .couplings
            .iter()
            .find(|(k, _, _)| *k == kind)
            .unwrap();
        root_sum_square(tda, "S0", "T1")
    };
    let (bare, somf, local) = (rss("one_electron"), rss("somf"), rss("one_centre"));
    // Screening by roughly a third to a half, and the one-centre terms carry
    // nearly all of it (measured here: 85.1, 51.0, 51.0 cm^-1).
    assert!(somf < 0.75 * bare && somf > 0.4 * bare, "{bare} {somf}");
    assert!((local - somf).abs() < 0.02 * somf, "{somf} {local}");
}

#[test]
fn results_are_the_same_bits_on_any_number_of_threads() {
    let c = computed();
    let m = &c.tda_operator;
    let (singlets, triplets) = &c.tda_vectors;
    let (sv, tv) = (
        c.singlets.iter().zip(singlets),
        c.triplets.iter().zip(triplets),
    );
    let s: Vec<Excitation<'_>> = sv
        .map(|(e, x)| Excitation {
            energy: *e,
            amplitudes: x,
        })
        .collect();
    let t: Vec<Excitation<'_>> = tv
        .map(|(e, x)| Excitation {
            energy: *e,
            amplitudes: x,
        })
        .collect();
    let occupied = 8;
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let input = Input {
                    operator: Operator {
                        spatial: [&m[0], &m[1], &m[2]],
                        position: [&m[3], &m[4], &m[5]],
                    },
                    states: States::Tda(Tda {
                        occupied,
                        virtuals: m[0].rows() - occupied,
                        singlets: s.clone(),
                        triplets: t.clone(),
                    }),
                };
                let out = interaction::run(&Ctx::new(), &input, Settings::default()).unwrap();
                let (mol, basis) = system();
                let mut d = Matrix::zeros(basis.n_functions(), basis.n_functions());
                for i in 0..d.rows() {
                    d.set(i, i, 1.0);
                }
                let field =
                    mean_field::run(&Ctx::new(), &mol, &basis, &d, Approximation::Full).unwrap();
                let mut bits: Vec<u64> = out
                    .hamiltonian
                    .as_slice()
                    .iter()
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                    .collect();
                bits.extend(out.mixed.iter().map(|x| x.emission_rate.to_bits()));
                bits.extend(
                    field
                        .total
                        .iter()
                        .flat_map(|z| z.as_slice().iter().map(|v| v.to_bits())),
                );
                bits
            })
    };
    assert_eq!(run(1), run(3));
}
