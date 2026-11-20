//! The opt-in choices of the plane-wave point-defect pipeline on the model
//! defect of `tests/qdet_pw.rs`: one hydrogen of a compressed H₂ molecular
//! crystal replaced by helium in a 2 × 2 × 1 supercell, charged +1 (the
//! HeH⁺ cation), at a 3 Ha cutoff. The numbers are those of this crude
//! model; what is asserted holds at any cutoff.
//!
//! The exact double counting at the G₀W₀ level: with every computed band
//! active the one-body term must be the kinetic and ionic Hamiltonian, which
//! the plane-wave engine's own energy components measure independently; with
//! the defect's σ and σ* active it is symmetric, assembled from its reported
//! parts, and departs from the Hartree–Fock form by a measured amount.
//!
//! The sectors of nonzero spin projection: the triplet of the `S_z = 1`
//! sector against the same state in `S_z = 0`.
//!
//! The screened long-wavelength head: the Madelung constant of the screened
//! kernel against its isotropic limit, the change of the interaction equal
//! to `(ξ_ε − ξ) δ_ab δ_cd`, and what that does to either double counting.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare exact values and keep one scenario per function"
)]

use qemicore_common::{QError, ctx::Ctx, units::Length};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_embed::qdet::{DoubleCounting, Screening};
use qemicore_embed::qdet_pw::{
    self, Defect, DefectCell, DefectKind, DefectQdet, Head, Options, Settings, Step,
};
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_pw::scf::{self, Ground};
use qemicore_wannier::active_ed::ExactDiagonalisation;
use qemicore_wannier::interactions;
use qemicore_wannier::solver::{Registry, Verdict};

/// Lattice constant of the cubic primitive cell, in Bohr.
const A: f64 = 5.5;

/// One H₂ molecule, 1.4 Bohr long along x, in the middle of a cubic cell.
fn hydrogen_crystal(ctx: &Ctx) -> Crystal {
    let lattice =
        Lattice::new([[A, 0.0, 0.0], [0.0, A, 0.0], [0.0, 0.0, A]].map(|v| v.map(Length::bohr)))
            .unwrap();
    let h = 0.7 / A;
    Crystal::new(
        ctx,
        lattice,
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.5 - h, 0.5, 0.5],
            },
            Site {
                z: 1,
                fractional: [0.5 + h, 0.5, 0.5],
            },
        ],
    )
    .unwrap()
}

fn settings(extra_bands: usize) -> Settings {
    let mut settings = Settings::new(3.0);
    settings.scf.allow_low_cutoff = true;
    settings.scf.extra_bands = extra_bands;
    settings.scf.energy_tolerance = 1e-7;
    settings.scf.density_tolerance = 1e-5;
    settings.radius = 2.5;
    settings.threshold = 0.4;
    settings
}

/// The HeH⁺ supercell and its ground state with `extra_bands` empty bands.
fn model(ctx: &Ctx, settings: &Settings) -> (DefectCell, Ground) {
    let defect = Defect {
        kind: DefectKind::Substitution { z: 2 },
        site: 0,
        supercell: [2, 2, 1],
        charge: 1,
    };
    let cell = qdet_pw::supercell(ctx, &hydrogen_crystal(ctx), &defect).unwrap();
    let mut scf_settings = settings.scf;
    scf_settings.charge = 1.0;
    let ground = scf::run(ctx, &cell.crystal, &Pbe, &scf_settings).unwrap();
    assert!(ground.converged);
    (cell, ground)
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(work)
}

/// The exact double counting, everything else at its default.
fn exact() -> Options {
    Options {
        double_counting: DoubleCounting::ExactG0W0,
        ..Options::default()
    }
}

/// The screened head, everything else at its default.
fn screened_head() -> Options {
    Options {
        head: Head::Screened,
        ..Options::default()
    }
}

fn bits(result: &DefectQdet) -> Vec<u64> {
    let screened = result.screened.as_ref().unwrap();
    result
        .bare
        .states
        .iter()
        .chain(&screened.states)
        .map(|s| s.energy.to_bits())
        .chain(
            screened
                .hamiltonian
                .one_body
                .as_slice()
                .iter()
                .map(|x| x.to_bits()),
        )
        .collect()
}

/// Every computed band active: the environment is empty, so the exact
/// one-body term is `H^KS − V_xc − V_H` — the kinetic and ionic Hamiltonian
/// in the band space. Its trace over the occupied bands is measured against
/// the plane-wave engine's own kinetic, local and nonlocal energies; the
/// Hartree–Fock double counting misses it by `Σ_x − V_xc`.
#[test]
fn with_every_band_active_the_exact_one_body_term_is_the_bare_hamiltonian() {
    let ctx = Ctx::new();
    let mut settings = settings(2);
    settings.radius = 40.0;
    settings.threshold = 0.5;
    let (cell, ground) = model(&ctx, &settings);
    let result =
        qdet_pw::from_ground_with(&ctx, &cell, &ground, &settings, &exact(), Step::Exact).unwrap();
    let m = result.active.len();
    let pairs = result.occupied;
    println!(
        "{m} bands active, {pairs} occupied; levels {:?}",
        result.levels
    );
    assert_eq!(result.active, (0..result.levels.len()).collect::<Vec<_>>());
    assert_eq!((pairs, result.electrons), (4, 8));
    assert!(m > pairs);
    assert_eq!(result.screening_transitions, 0);
    let screened = result.screened.as_ref().unwrap();
    let parts = screened.exact.as_ref().unwrap();
    assert_eq!(screened.double_counting, DoubleCounting::ExactG0W0);
    assert_eq!(result.bare.double_counting, DoubleCounting::HartreeFock);
    // Nothing screens and nothing is left outside.
    assert_eq!(
        screened.hamiltonian.two_body,
        result.bare.hamiltonian.two_body
    );
    assert_eq!(parts.pole_distance, None);
    assert_eq!(parts.transitions, pairs * (m - pairs));
    let h = &screened.hamiltonian;
    for p in 0..m {
        for q in 0..m {
            assert_eq!(parts.exchange.get(p, q), 0.0);
            assert_eq!(parts.correlation.get(p, q), 0.0);
            let expected =
                result.kohn_sham.get(p, q) - parts.potential.get(p, q) - parts.hartree.get(p, q);
            assert!((h.one_body.get(p, q) - expected).abs() < 1e-12);
            assert_eq!(h.one_body.get(p, q), h.one_body.get(q, p));
        }
    }

    // Independent of this crate: Σ_occ 2ε = T + E_loc + E_nl + 2E_H + ∫v_xc ρ
    // for the plane-wave engine's energies, so the occupied trace of
    // H^KS − V_xc − V_H must be T + E_loc + E_nl, less the Madelung term the
    // Coulomb integrals carry at G = 0 (ξ N²).
    let energies = &ground.energies;
    let volume = ground.system().cell().volume();
    #[allow(clippy::cast_precision_loss, reason = "a small grid")]
    let dv = volume / ground.system().grid().len() as f64;
    let xc_density: f64 = ground.density[0]
        .iter()
        .zip(&ground.xc_potential()[0])
        .map(|(rho, v)| rho * v)
        .sum::<f64>()
        * dv;
    let band_sum: f64 = result.levels[..pairs].iter().map(|e| 2.0 * e).sum();
    let one_electron = energies.kinetic + energies.local + energies.nonlocal;
    println!(
        "band sum {band_sum:.8}; T + E_loc + E_nl {one_electron:.8}; 2 E_H {:.8}; ∫v_xc ρ \
         {xc_density:.8}; alpha Z {:.8}",
        2.0 * energies.hartree,
        energies.alpha_z
    );
    let xi = interactions::madelung(&ctx, &ground.system().cell().lattice()).unwrap();
    #[allow(clippy::cast_precision_loss, reason = "eight electrons")]
    let n = (2 * pairs) as f64;
    let trace: f64 = (0..pairs).map(|k| 2.0 * h.one_body.get(k, k)).sum();
    let xc_trace: f64 = (0..pairs).map(|k| 2.0 * parts.potential.get(k, k)).sum();
    let hartree_trace: f64 = (0..pairs).map(|k| 2.0 * parts.hartree.get(k, k)).sum();
    println!(
        "occupied trace of the exact one-body term {trace:.8} (+ ξN² = {:.8}); of V_xc \
         {xc_trace:.8}; of the Hartree term {hartree_trace:.8} (2E_H + ξN² = {:.8})",
        trace + xi * n * n,
        2.0 * energies.hartree + xi * n * n
    );
    assert!((xc_trace - xc_density).abs() < 1e-8);
    assert!((hartree_trace - 2.0 * energies.hartree - xi * n * n).abs() < 1e-6);
    let residual = band_sum - one_electron - 2.0 * energies.hartree - xc_density;
    println!("band-sum identity of the ground state: residual {residual:.3e}");
    assert!(residual.abs() < 1e-5, "{residual}");
    assert!((trace + xi * n * n - one_electron).abs() < 1e-5);

    // The Hartree–Fock double counting of the same space leaves V_xc − Σ_x
    // behind: the Fock matrix of its Hamiltonian is H^KS, of the exact one
    // H^KS − V_xc + Σ_x.
    let fock = qdet_pw::reference_fock(h, pairs);
    for (p, found) in parts.quasiparticles.iter().enumerate() {
        let shift = fock.get(p, p) - result.kohn_sham.get(p, p);
        assert!((shift - (found.exchange - found.potential)).abs() < 1e-10);
        assert!(found.renormalisation > 0.0 && found.renormalisation <= 1.0);
    }
    assert!(parts.hartree_fock_difference > 1e-2);
    // Nothing screens, so a screened head has a unit tensor and changes
    // nothing, to the bit.
    let headed = qdet_pw::from_ground_with(
        &ctx,
        &cell,
        &ground,
        &settings,
        &Options {
            head: Head::Screened,
            ..exact()
        },
        Step::Exact,
    )
    .unwrap();
    let limit = headed.head.unwrap();
    assert_eq!(limit.principal, [1.0; 3]);
    assert_eq!(limit.screened, limit.bare);
    assert_eq!(limit.transitions, 0);
    assert_eq!(bits(&headed), bits(&result));
    assert!(result.head.is_none());

    let hartree_fock = qdet_pw::from_ground(&ctx, &cell, &ground, &settings, Step::Exact).unwrap();
    println!(
        "full band space, lowest excitations (Ha): exact dc {:?}; Hartree-Fock dc {:?}",
        screened
            .states
            .iter()
            .map(|s| s.excitation)
            .collect::<Vec<_>>(),
        hartree_fock
            .screened
            .as_ref()
            .unwrap()
            .states
            .iter()
            .map(|s| s.excitation)
            .collect::<Vec<_>>()
    );
}

/// The defect's σ and σ* active among ten bands: default options are the
/// existing pipeline to the bit; the exact double counting keeps the
/// interaction, changes the one-body term by a measured amount, reports its
/// parts and terms, is refused for other interactions and is bitwise
/// independent of the thread count.
#[test]
fn the_exact_double_counting_of_the_helium_substitution() {
    let ctx = Ctx::new();
    let settings = settings(6);
    let (cell, ground) = model(&ctx, &settings);
    let before = in_pool(1, || {
        qdet_pw::from_ground(&ctx, &cell, &ground, &settings, Step::Exact).unwrap()
    });
    let same = in_pool(1, || {
        qdet_pw::from_ground_with(
            &ctx,
            &cell,
            &ground,
            &settings,
            &Options::default(),
            Step::Exact,
        )
        .unwrap()
    });
    assert_eq!(bits(&before), bits(&same));
    assert_eq!(before.errors.len(), same.errors.len());
    for (a, b) in before.errors.iter().zip(&same.errors) {
        assert_eq!((a.name, &a.detail, a.value), (b.name, &b.detail, b.value));
    }
    assert!(same.screened.as_ref().unwrap().exact.is_none());

    let result = in_pool(1, || {
        qdet_pw::from_ground_with(&ctx, &cell, &ground, &settings, &exact(), Step::Exact).unwrap()
    });
    assert_eq!(result.active, vec![0, 4]);
    let old = before.screened.as_ref().unwrap();
    let found = result.screened.as_ref().unwrap();
    let parts = found.exact.as_ref().unwrap();
    assert_eq!(found.hamiltonian.two_body, old.hamiltonian.two_body);
    assert_eq!(
        bits(&before)[..before.bare.states.len()],
        bits(&result)[..before.bare.states.len()]
    );
    let h = &found.hamiltonian;
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
    for p in 0..2 {
        for q in 0..2 {
            assert_eq!(h.one_body.get(p, q), h.one_body.get(q, p));
            let assembled =
                result.kohn_sham.get(p, q) - parts.potential.get(p, q) - parts.hartree.get(p, q)
                    + parts.exchange.get(p, q)
                    + parts.correlation.get(p, q);
            assert!((h.one_body.get(p, q) - assembled).abs() < 1e-12);
            assert!((parts.hartree.get(p, q) - 2.0 * h.two_body[at(p, q, 0, 0)]).abs() < 1e-12);
        }
    }
    assert_eq!(parts.potential.get(0, 1), parts.potential.get(1, 0));
    assert_eq!(parts.transitions, 4 * (result.levels.len() - 4));
    for q in &parts.quasiparticles {
        assert!(q.potential < 0.0 && q.exchange < 0.0);
        assert!(q.renormalisation > 0.0 && q.renormalisation <= 1.0);
        assert!((q.energy - q.reference - q.exchange + q.potential - q.correlation).abs() < 1e-8);
    }
    for q in &parts.quasiparticles {
        println!(
            "band {}: Kohn-Sham {:.6}, Σ_x {:.6}, V_xc {:.6}, Σ_c {:.6}, G0W0 {:.6} Ha, Z {:.4}",
            q.orbital,
            q.reference,
            q.exchange,
            q.potential,
            q.correlation,
            q.energy,
            q.renormalisation
        );
    }
    println!(
        "Kohn-Sham gap {:.6} Ha, G0W0 gap {:.6} Ha; lowest RPA excitation {:.6} Ha; exact \
         minus Hartree-Fock one-body term {:.6} Ha; nearest pole {:.4} Ha",
        parts.quasiparticles[1].reference - parts.quasiparticles[0].reference,
        parts.quasiparticles[1].energy - parts.quasiparticles[0].energy,
        parts.lowest_excitation,
        parts.hartree_fock_difference,
        parts.pole_distance.unwrap()
    );
    for (label, solved) in [("Hartree-Fock dc", old), ("exact dc", found)] {
        println!(
            "cRPA, {label}: {:?}",
            solved
                .states
                .iter()
                .map(|s| (s.excitation, s.multiplicity))
                .collect::<Vec<_>>()
        );
    }
    assert!(parts.hartree_fock_difference > 1e-3);
    assert!(parts.pole_distance.unwrap() > 1e-3);
    let multiplicities: Vec<Option<u32>> = found.states.iter().map(|s| s.multiplicity).collect();
    assert_eq!(&multiplicities[..3], &[Some(1), Some(3), Some(1)]);
    let named = |name: &str| result.errors.iter().find(|t| t.name == name);
    assert_eq!(
        named("double_counting.exact").unwrap().value,
        Some(parts.hartree_fock_difference)
    );
    assert_eq!(
        named("double_counting.pole_distance").unwrap().value,
        parts.pole_distance
    );
    assert!(named("double_counting.model").is_some());
    assert_eq!(
        named("double_counting.quasiparticle_weight").unwrap().value,
        Some(parts.smallest_weight())
    );
    assert!(named("double_counting").is_none());
    assert!(before.errors.iter().any(|t| t.name == "double_counting"));

    // Refused for the interactions it is not defined for.
    for screening in [Screening::Bare, Screening::Rpa] {
        let mut other = settings;
        other.screening = screening;
        let error = qdet_pw::from_ground_with(&ctx, &cell, &ground, &other, &exact(), Step::Exact)
            .unwrap_err();
        assert!(matches!(error, QError::Unsupported { .. }), "{error}");
    }

    // Bitwise the same on two threads.
    let again = in_pool(2, || {
        qdet_pw::from_ground_with(&ctx, &cell, &ground, &settings, &exact(), Step::Exact).unwrap()
    });
    assert_eq!(bits(&result), bits(&again));
}

/// The screened long-wavelength head: `ξ_ε` against its isotropic and
/// axis-scaled limits; the tensor of the screening transitions; the change
/// of the interaction equal to `(ξ_ε − ξ) δ_ab δ_cd`; with the Hartree–Fock
/// double counting the occupied active level moves by that amount, with the
/// exact one no excitation energy moves.
#[test]
fn the_screened_long_wavelength_head() {
    let ctx = Ctx::new();
    let settings = settings(6);
    let (cell, ground) = model(&ctx, &settings);
    let lattice = ground.system().cell().lattice();
    let xi = interactions::madelung(&ctx, &lattice).unwrap();
    let diagonal = |a: f64, b: f64, c: f64| [[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, c]];
    let madelung = |tensor: [[f64; 3]; 3]| qdet_pw::screened_madelung(&ctx, &lattice, &tensor);
    assert!((madelung(diagonal(1.0, 1.0, 1.0)).unwrap() - xi).abs() < 1e-12);
    assert!((madelung(diagonal(2.5, 2.5, 2.5)).unwrap() - xi / 2.5).abs() < 1e-10);
    // ε = diag(e, e, f) on this tetragonal cell (2A, 2A, A): the bare
    // constant of the cell (2A/√e, 2A/√e, A/√f), over √(e²f).
    let (e, f) = (1.7_f64, 3.1_f64);
    let scaled = Lattice::new(
        [
            [2.0 * A / e.sqrt(), 0.0, 0.0],
            [0.0, 2.0 * A / e.sqrt(), 0.0],
            [0.0, 0.0, A / f.sqrt()],
        ]
        .map(|v| v.map(Length::bohr)),
    )
    .unwrap();
    let expected = interactions::madelung(&ctx, &scaled).unwrap() / (e * e * f).sqrt();
    assert!((madelung(diagonal(e, e, f)).unwrap() - expected).abs() < 1e-10);
    // The same tensor rotated by 90° about z is itself on this cell; one
    // with an off-diagonal element equals its transpose.
    let skew = [[2.0, 0.3, 0.0], [0.3, 1.5, 0.0], [0.0, 0.0, 1.2]];
    let mirrored = [[1.5, 0.3, 0.0], [0.3, 2.0, 0.0], [0.0, 0.0, 1.2]];
    assert!((madelung(skew).unwrap() - madelung(mirrored).unwrap()).abs() < 1e-10);
    assert!(madelung(diagonal(1.0, -1.0, 1.0)).is_err());

    let run = |options: &Options| {
        in_pool(1, || {
            qdet_pw::from_ground_with(&ctx, &cell, &ground, &settings, options, Step::Exact)
                .unwrap()
        })
    };
    let before = run(&Options::default());
    let headed = run(&screened_head());
    assert!(before.head.is_none());
    let limit = headed.head.unwrap();
    println!(
        "dielectric tensor of the screening transitions: principal {:.5?} (without local \
         fields {:.5?}); ξ {:.6} Ha, ξ_ε {:.6} Ha; {} transitions, local fields inside {} Ha",
        limit.principal,
        [
            limit.without_local_fields[0][0],
            limit.without_local_fields[1][1],
            limit.without_local_fields[2][2]
        ],
        limit.bare,
        limit.screened,
        limit.transitions,
        limit.cutoff
    );
    assert_eq!(limit.bare, xi);
    assert!(limit.principal[0] > 1.0 - 1e-9 && limit.principal[2] > 1.2);
    assert!(limit.screened / limit.bare > 0.0 && limit.screened / limit.bare < 1.0);
    assert_eq!(limit.transitions, headed.screening_transitions);
    assert_eq!(headed.active, vec![0, 4]);
    // Local fields reduce the screening.
    for axis in 0..3 {
        assert!(limit.tensor[axis][axis] <= limit.without_local_fields[axis][axis] + 1e-12);
    }

    // The interaction changes by (ξ_ε − ξ) δ_ab δ_cd, the bare Hamiltonian
    // not at all.
    let shift = limit.screened - limit.bare;
    let (old, new) = (
        before.screened.as_ref().unwrap(),
        headed.screened.as_ref().unwrap(),
    );
    let m = 2;
    for index in 0..m * m * m * m {
        let (p, q, r, s) = (index / 8, (index / 4) % 2, (index / 2) % 2, index % 2);
        let delta = if p == q && r == s { shift } else { 0.0 };
        let change = new.hamiltonian.two_body[index] - old.hamiltonian.two_body[index];
        assert!(
            (change - delta).abs() < 1e-9,
            "{p}{q}{r}{s}: {change} vs {delta}"
        );
    }
    assert_eq!(
        before.bare.hamiltonian.two_body,
        headed.bare.hamiltonian.two_body
    );
    // Hartree–Fock double counting: −2·pairs·shift on every level from the
    // Hartree term, +shift on the occupied one from the exchange term.
    let change = |p: usize| new.hamiltonian.one_body.get(p, p) - old.hamiltonian.one_body.get(p, p);
    assert!((change(0) - (-2.0 * shift + shift)).abs() < 1e-9);
    assert!((change(1) - (-2.0 * shift)).abs() < 1e-9);
    assert!((new.hamiltonian.one_body.get(0, 1) - old.hamiltonian.one_body.get(0, 1)).abs() < 1e-9);
    let excitations = |result: &DefectQdet| -> Vec<f64> {
        result
            .screened
            .as_ref()
            .unwrap()
            .states
            .iter()
            .map(|s| s.excitation)
            .collect()
    };
    println!(
        "cRPA, Hartree-Fock dc: bare head {:.6?}; screened head {:.6?}",
        excitations(&before),
        excitations(&headed)
    );
    assert!((excitations(&before)[1] - excitations(&headed)[1]).abs() > 1e-4);
    let model_term = headed
        .errors
        .iter()
        .find(|t| t.name == "screening.model")
        .unwrap();
    assert!(
        model_term
            .detail
            .contains("screened by the macroscopic dielectric tensor")
    );

    // Exact double counting: its exchange has no active orbital in it, so
    // the head is a constant in the sector and no excitation energy moves.
    let exact_bare = run(&exact());
    let exact_headed = run(&Options {
        head: Head::Screened,
        ..exact()
    });
    for (a, b) in excitations(&exact_bare)
        .iter()
        .zip(excitations(&exact_headed))
    {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
    let (old, new) = (
        exact_bare.screened.as_ref().unwrap(),
        exact_headed.screened.as_ref().unwrap(),
    );
    for p in 0..m {
        let change = new.hamiltonian.one_body.get(p, p) - old.hamiltonian.one_body.get(p, p);
        assert!((change - (-2.0 * shift)).abs() < 1e-9);
    }

    // The full RPA screens with the active transition too: no principal
    // value is smaller.
    let mut rpa = settings;
    rpa.screening = Screening::Rpa;
    let full = qdet_pw::from_ground_with(&ctx, &cell, &ground, &rpa, &screened_head(), Step::Exact)
        .unwrap()
        .head
        .unwrap();
    println!(
        "RPA tensor: principal {:.5?}, ξ_ε {:.6} Ha",
        full.principal, full.screened
    );
    assert_eq!(full.transitions, limit.transitions + 1);
    for axis in 0..3 {
        assert!(full.principal[axis] >= limit.principal[axis] - 1e-10);
    }

    // Refused with the bare interaction; bitwise the same on two threads.
    let mut bare = settings;
    bare.screening = Screening::Bare;
    let error =
        qdet_pw::from_ground_with(&ctx, &cell, &ground, &bare, &screened_head(), Step::Exact)
            .unwrap_err();
    assert!(matches!(error, QError::Unsupported { .. }), "{error}");
    let again = in_pool(2, || {
        qdet_pw::from_ground_with(
            &ctx,
            &cell,
            &ground,
            &settings,
            &screened_head(),
            Step::Exact,
        )
        .unwrap()
    });
    assert_eq!(bits(&headed), bits(&again));
    assert_eq!(
        again.head.unwrap().screened.to_bits(),
        limit.screened.to_bits()
    );
}

/// The `S_z = 1` sector of the helium substitution: the `S_z = 0` results
/// are untouched to the bit; the sector holds the triplet alone, with its
/// `⟨S²⟩`, at the energy it has in `S_z = 0`, for both interactions and
/// with every other option switched on; a registry records one choice per
/// sector; a second flip, which two electrons in two orbitals do not have,
/// is refused.
#[test]
fn the_triplet_sector_of_the_helium_substitution() {
    let ctx = Ctx::new();
    let settings = settings(6);
    let (cell, ground) = model(&ctx, &settings);
    let run = |options: &Options| {
        qdet_pw::from_ground_with(&ctx, &cell, &ground, &settings, options, Step::Exact)
    };
    let before = run(&Options::default()).unwrap();
    let flipped = run(&Options {
        spin_flips: 1,
        ..Options::default()
    })
    .unwrap();
    assert_eq!(bits(&before), bits(&flipped));
    assert!(before.bare.spin_sectors.is_empty());
    let everything = run(&Options {
        double_counting: DoubleCounting::ExactG0W0,
        head: Head::Screened,
        spin_flips: 1,
    })
    .unwrap();
    for result in [&flipped, &everything] {
        for solved in [&result.bare, result.screened.as_ref().unwrap()] {
            assert_eq!(solved.spin_sectors.len(), 1);
            let sector = &solved.spin_sectors[0];
            assert_eq!((sector.alpha, sector.beta), (2, 0));
            assert_eq!(sector.states.len(), 1);
            let triplet = &sector.states[0];
            assert_eq!(triplet.multiplicity, Some(3));
            assert!((triplet.spin_squared - 2.0).abs() < 1e-10);
            assert_eq!(solved.states[1].multiplicity, Some(3));
            assert!((triplet.energy - solved.states[1].energy).abs() < 1e-10);
            assert!((triplet.excitation - solved.states[1].excitation).abs() < 1e-10);
            println!(
                "{:?}, {:?}: triplet {:.8} Ha above the singlet (S_z = 1), {:.8} Ha (S_z = 0), \
                 <S^2> {:.6}",
                solved.screening,
                solved.double_counting,
                triplet.excitation,
                solved.states[1].excitation,
                triplet.spin_squared
            );
        }
    }

    // One recorded choice per Hamiltonian and sector.
    let classical = ExactDiagonalisation::default();
    let registry = Registry::new(&classical).unwrap();
    let verdict = Verdict::quantum("asserted by the test");
    let routed = qdet_pw::from_ground_with(
        &ctx,
        &cell,
        &ground,
        &settings,
        &Options {
            spin_flips: 1,
            ..Options::default()
        },
        Step::Routed {
            registry: &registry,
            verdict: &verdict,
        },
    )
    .unwrap();
    assert_eq!(routed.choices.len(), 4);
    assert_eq!(bits(&routed), bits(&flipped));

    let error = run(&Options {
        spin_flips: 2,
        ..Options::default()
    })
    .unwrap_err();
    assert!(matches!(error, QError::InvalidInput { .. }), "{error}");
}
