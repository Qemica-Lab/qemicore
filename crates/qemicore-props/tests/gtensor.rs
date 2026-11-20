//! The EPR `g`-tensor, spin–orbit/orbital-Zeeman term included, against
//! PySCF and the PySCF properties extension, and against identities that
//! share none of their arithmetic.
//!
//! * **PySCF 2.13 + `pyscf.prop.gtensor.uhf`**, generated once
//!   (`fixtures/GTENSOR.md`): the paramagnetic (`para`) term of CH₃
//!   (STO-3G), NH₂ (6-31G) and H₂O⁺ (STO-3G) with the one-electron operator
//!   (bare and Koseki charges), SOMF, the one-centre SOMF and the full
//!   SSO + SOO operator, coupled and uncoupled, in London and common gauge
//!   (the centre of electronic charge), and the spin–orbit-free terms.
//!   Stored as `Δg / α²`; the SCF energies are compared first.
//! * **Translation**: London-gauge tensors do not move with the molecule.
//! * Kohn–Sham bookkeeping, refusals, determinism across thread counts.

// Generated numbers; formatting would only add lines.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
#[path = "fixtures/gtensor_pyscf.rs"]
mod fixture;

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ints::magnetic::Gauge;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Repulsion, Screening};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_props::gtensor::{self, Charges, Hamiltonian, OpenShell, Settings, SpinOrbit};
use qemicore_props::spectroscopy::{FINE_STRUCTURE, G_ELECTRON};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::{ScfSettings, rohf, uhf};

fn molecule(case: &fixture::Case, shift: [f64; 3]) -> Molecule {
    Molecule::new(
        case.atoms
            .iter()
            .map(|(s, p)| {
                Atom::new(
                    s,
                    Point::bohr(p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]),
                )
                .unwrap()
            })
            .collect(),
        case.charge,
        case.multiplicity,
    )
    .unwrap()
}

fn scf_settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        keep_integrals: true,
        guess: InitialGuess::Core,
        ..ScfSettings::default()
    }
}

/// PySCF's own shells, so no basis-library difference can enter.
fn basis(case: &fixture::Case, mol: &Molecule) -> BasisSet {
    let shells = case
        .basis
        .iter()
        .map(|s| {
            let p = mol.atoms[s.atom].position;
            Shell::new(s.l, s.exponents.to_vec(), s.coefficients, p, s.atom).unwrap()
        })
        .collect();
    BasisSet {
        shells,
        name: "PySCF fixture".into(),
    }
}

struct Run {
    mol: Molecule,
    basis: BasisSet,
    scf: uhf::UhfResult,
    eri: Repulsion,
}

fn reference(case: &fixture::Case, shift: [f64; 3]) -> Run {
    let ctx = Ctx::new();
    let mol = molecule(case, shift);
    let basis = basis(case, &mol);
    let scf = uhf::run(&ctx, &mol, &basis, &MdEngine, scf_settings()).unwrap();
    assert!(
        (scf.energy_total - case.energy).abs() < 1e-9,
        "UHF energy {} vs PySCF {}",
        scf.energy_total,
        case.energy
    );
    assert!((scf.s_squared - case.s_squared).abs() < 1e-7);
    let eri = Repulsion::Dense(
        MdEngine
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .unwrap(),
    );
    Run {
        mol,
        basis,
        scf,
        eri,
    }
}

impl Run {
    fn open_shell(&self, hamiltonian: Hamiltonian) -> OpenShell<'_> {
        OpenShell {
            coefficients: [&self.scf.alpha.coefficients, &self.scf.beta.coefficients],
            orbital_energies: [
                &self.scf.alpha.orbital_energies,
                &self.scf.beta.orbital_energies,
            ],
            n_occupied: [self.scf.alpha.n_occupied, self.scf.beta.n_occupied],
            eri: &self.eri,
            hamiltonian,
        }
    }

    fn full(&self, settings: &Settings) -> gtensor::GTensor {
        gtensor::full(
            &Ctx::new(),
            &MdEngine,
            &self.mol,
            &self.basis,
            &self.open_shell(Hamiltonian::HartreeFock),
            settings,
        )
        .unwrap()
    }
}

fn au(tensor: &[[f64; 3]; 3]) -> Vec<f64> {
    let alpha2 = FINE_STRUCTURE * FINE_STRUCTURE;
    tensor
        .iter()
        .flatten()
        .map(|v| v / (alpha2 * gtensor::PPT))
        .collect()
}

/// Largest `|a − b| / max(1, |b|)`, asserted below `tolerance`.
fn compare(label: &str, ours: &[f64], reference: &[f64], tolerance: f64) -> f64 {
    assert_eq!(ours.len(), reference.len(), "{label}: length");
    let mut worst = 0.0_f64;
    for (i, (a, b)) in ours.iter().zip(reference).enumerate() {
        let d = (a - b).abs() / b.abs().max(1.0);
        worst = worst.max(d);
        assert!(
            d < tolerance,
            "{label} [{i}]: {a} vs PySCF {b} (relative {d:.2e})"
        );
    }
    worst
}

#[allow(clippy::too_many_lines)]
fn agrees(case: &fixture::Case) {
    assert!((fixture::PYSCF_ALPHA / FINE_STRUCTURE - 1.0).abs() < 1e-9);
    let ctx = Ctx::new();
    let run = reference(case, [0.0; 3]);
    let total = run
        .scf
        .alpha
        .density
        .axpy(1.0, &run.scf.beta.density)
        .unwrap();
    let centre =
        gtensor::electronic_charge_centre(&ctx, &MdEngine, &run.mol, &run.basis, &total).unwrap();
    compare("charge centre", &centre, case.centre, 1e-10);
    let mut worst = 0.0_f64;
    for london in [true, false] {
        let gauge = if london {
            Gauge::London
        } else {
            Gauge::Common(centre)
        };
        let pick = |l: &'static [f64], c: &'static [f64]| if london { l } else { c };
        let base = Settings {
            gauge,
            tolerance: 1e-11,
            ..Settings::default()
        };
        let operators = [
            (
                SpinOrbit::OneElectron,
                Charges::Bare,
                true,
                pick(case.london_one_electron, case.common_one_electron),
                pick(case.london_dia_bare, case.common_dia_bare),
            ),
            (
                SpinOrbit::OneElectron,
                Charges::Supplied(case.koseki.to_vec()),
                true,
                pick(case.london_koseki, case.common_koseki),
                pick(case.london_dia_koseki, case.common_dia_koseki),
            ),
            (
                SpinOrbit::MeanField,
                Charges::Bare,
                true,
                pick(case.london_somf, case.common_somf),
                pick(case.london_dia_bare, case.common_dia_bare),
            ),
            (
                SpinOrbit::OneCentre,
                Charges::Bare,
                true,
                pick(case.london_amfi, case.common_amfi),
                pick(case.london_dia_bare, case.common_dia_bare),
            ),
            (
                SpinOrbit::BreitPauli,
                Charges::Bare,
                true,
                pick(case.london_breit_pauli, case.common_breit_pauli),
                pick(case.london_dia_bare, case.common_dia_bare),
            ),
            (
                SpinOrbit::OneElectron,
                Charges::Bare,
                false,
                pick(
                    case.london_one_electron_uncoupled,
                    case.common_one_electron_uncoupled,
                ),
                pick(case.london_dia_bare, case.common_dia_bare),
            ),
            (
                SpinOrbit::MeanField,
                Charges::Bare,
                false,
                pick(case.london_somf_uncoupled, case.common_somf_uncoupled),
                pick(case.london_dia_bare, case.common_dia_bare),
            ),
        ];
        for (operator, charges, coupled, para, dia) in operators {
            let g = run.full(&Settings {
                spin_orbit: operator,
                charges,
                coupled,
                ..base.clone()
            });
            let label = format!("{} london={london} coupled={coupled}", operator.name());
            worst = worst.max(compare(&label, &au(&g.spin_orbit_ppt), para, 1e-9));
            let mut free = g.gauge_correction_ppt;
            for (k, row) in free.iter_mut().enumerate() {
                row[k] += g.relativistic_mass_ppt;
            }
            compare(&format!("{label} spin-free"), &au(&free), dia, 1e-8);
            let total: Vec<f64> = para.iter().zip(dia).map(|(a, b)| a + b).collect();
            compare(&format!("{label} total"), &au(&g.shift_ppt), &total, 1e-9);
            // The bookkeeping of the reported pieces.
            for k in 0..3 {
                for l in 0..3 {
                    let parts =
                        g.spin_orbit_one_electron_ppt[k][l] + g.spin_orbit_two_electron_ppt[k][l];
                    assert!((parts - g.spin_orbit_ppt[k][l]).abs() < 1e-14);
                    let diag = if k == l { G_ELECTRON } else { 0.0 };
                    assert!((g.g[k][l] - diag - g.shift_ppt[k][l] / gtensor::PPT).abs() < 1e-15);
                }
            }
            if operator == SpinOrbit::OneElectron {
                assert!(
                    g.spin_orbit_two_electron_ppt
                        .iter()
                        .flatten()
                        .all(|v| *v == 0.0)
                );
            }
            assert!(g.principal_shift_ppt.windows(2).all(|w| w[0] <= w[1]));
            assert!(
                g.errors.budget.total().0.is_nan(),
                "the budget names omissions"
            );
            assert_eq!(g.coupled, coupled);
        }
    }
    eprintln!("largest relative Delta g_SO/OZ deviation from PySCF: {worst:.1e}");
}

#[test]
fn methyl_sto3g_matches_pyscf() {
    agrees(&fixture::METHYL_STO3G);
}

#[test]
fn amidogen_631g_matches_pyscf() {
    agrees(&fixture::AMIDOGEN_631G);
}

#[test]
fn water_cation_sto3g_matches_pyscf() {
    agrees(&fixture::WATER_CATION_STO3G);
}

#[test]
fn london_tensors_do_not_move_with_the_molecule_and_common_origin_ones_do() {
    // Not CH3: its D3h spin density makes both common-origin terms origin
    // independent by symmetry.
    let case = &fixture::WATER_CATION_STO3G;
    let here = reference(case, [0.0; 3]);
    let there = reference(case, [0.7, -1.1, 0.4]);
    let settings = |gauge, spin_orbit| Settings {
        gauge,
        spin_orbit,
        tolerance: 1e-11,
        ..Settings::default()
    };
    // Largest change relative to the largest element.
    let moved = |a: &gtensor::GTensor, b: &gtensor::GTensor| {
        let scale = a
            .shift_ppt
            .iter()
            .flatten()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        a.shift_ppt
            .iter()
            .flatten()
            .zip(b.shift_ppt.iter().flatten())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
            / scale
    };
    // With the one-electron operator every London derivative is present.
    let a = here.full(&settings(Gauge::London, SpinOrbit::OneElectron));
    let b = there.full(&settings(Gauge::London, SpinOrbit::OneElectron));
    let one = moved(&a, &b);
    assert!(one < 1e-11, "one-electron London tensor moved by {one:e}");
    // The two-electron operator's London derivative belongs to the omitted
    // Delta g_GC(2e): it shows as a small translation dependence.
    let a = here.full(&settings(Gauge::London, SpinOrbit::MeanField));
    let b = there.full(&settings(Gauge::London, SpinOrbit::MeanField));
    let two = moved(&a, &b);
    eprintln!("one-electron: {one:.1e}; SOMF, London derivative omitted: {two:.1e}");
    assert!(
        two > 1e-11 && two < 1e-5,
        "SOMF London tensor moved by {two:e}"
    );
    let origin = [0.3, -0.4, 0.5];
    let c = here.full(&settings(Gauge::Common(origin), SpinOrbit::MeanField));
    let d = there.full(&settings(Gauge::Common(origin), SpinOrbit::MeanField));
    let common = moved(&c, &d);
    eprintln!("common origin: {common:.1e}");
    assert!(
        common > 1e-3,
        "a common-origin tensor moves with the molecule: {common:e}"
    );
}

#[test]
fn kohn_sham_bookkeeping() {
    let ctx = Ctx::new();
    let run = reference(&fixture::METHYL_STO3G, [0.0; 3]);
    let common = Settings {
        gauge: Gauge::Common([0.1, -0.2, 0.15]),
        spin_orbit: SpinOrbit::MeanField,
        ..Settings::default()
    };
    let full = |hamiltonian, settings: &Settings| {
        gtensor::full(
            &ctx,
            &MdEngine,
            &run.mol,
            &run.basis,
            &run.open_shell(hamiltonian),
            settings,
        )
    };
    // Full exact exchange is Hartree–Fock's response, operation for operation.
    let hf = full(Hamiltonian::HartreeFock, &common).unwrap();
    let hybrid = full(
        Hamiltonian::KohnSham {
            exact_exchange: 1.0,
        },
        &common,
    )
    .unwrap();
    assert_eq!(hf.shift_ppt, hybrid.shift_ppt);
    // A pure functional has no imaginary response kernel: coupled is uncoupled.
    let pure = full(
        Hamiltonian::KohnSham {
            exact_exchange: 0.0,
        },
        &common,
    )
    .unwrap();
    let uncoupled = full(
        Hamiltonian::HartreeFock,
        &Settings {
            coupled: false,
            ..common.clone()
        },
    )
    .unwrap();
    assert_eq!(pure.shift_ppt, uncoupled.shift_ppt);
    assert_eq!(pure.iterations, [[0; 3]; 2]);
    assert!(matches!(
        full(
            Hamiltonian::KohnSham {
                exact_exchange: 0.2
            },
            &Settings {
                gauge: Gauge::London,
                ..common.clone()
            }
        ),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        full(
            Hamiltonian::KohnSham {
                exact_exchange: 1.5
            },
            &common
        ),
        Err(QError::InvalidInput { .. })
    ));
}

#[test]
fn refusals() {
    let ctx = Ctx::new();
    let run = reference(&fixture::METHYL_STO3G, [0.0; 3]);
    let somf = Settings {
        spin_orbit: SpinOrbit::MeanField,
        ..Settings::default()
    };
    let call = |reference: &OpenShell<'_>, settings: &Settings| {
        gtensor::full(&ctx, &MdEngine, &run.mol, &run.basis, reference, settings)
    };
    let hf = run.open_shell(Hamiltonian::HartreeFock);
    // The whole tensor needs a spin-orbit operator; densities alone cannot give one.
    assert!(matches!(
        call(&hf, &Settings::default()),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        gtensor::run(
            &ctx,
            &MdEngine,
            &run.mol,
            &run.basis,
            &run.scf.alpha.density,
            &run.scf.beta.density,
            &somf
        ),
        Err(QError::Unsupported { .. })
    ));
    // Occupations that do not hold the molecule's electrons and spin.
    let swapped = OpenShell {
        n_occupied: [run.scf.beta.n_occupied, run.scf.alpha.n_occupied],
        ..hf
    };
    assert!(matches!(
        call(&swapped, &somf),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        call(
            &hf,
            &Settings {
                tolerance: 0.0,
                ..somf.clone()
            }
        ),
        Err(QError::InvalidInput { .. })
    ));
    // ROHF orbitals are not the canonical orbitals of a UHF Fock matrix.
    let ro = rohf::run(&ctx, &run.mol, &run.basis, &MdEngine, scf_settings()).unwrap();
    let rohf_reference = OpenShell {
        coefficients: [&ro.coefficients, &ro.coefficients],
        orbital_energies: [&ro.orbital_energies, &ro.orbital_energies],
        ..hf
    };
    assert!(matches!(
        call(&rohf_reference, &somf),
        Err(QError::InvalidInput { .. })
    ));
}

#[test]
fn the_tensor_is_the_same_bits_on_any_number_of_threads() {
    let run = reference(&fixture::METHYL_STO3G, [0.0; 3]);
    let settings = Settings {
        spin_orbit: SpinOrbit::BreitPauli,
        ..Settings::default()
    };
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run.full(&settings))
    };
    let one = on(1);
    let three = on(3);
    assert_eq!(one, three);
}
