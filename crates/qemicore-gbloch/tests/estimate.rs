//! The lattice-sum estimate a fit reports against the error it estimates.
//!
//! The error is measured: the fitted integrals and the nuclear attraction of
//! a fit at the default thresholds against the compensated fit of the same
//! cell with its short-range and reciprocal sums converged. The pair
//! threshold is the same in both, so both keep the same orbital pairs and the
//! same auxiliary functions, and the difference is what the two lattice sums
//! of the fit left out, which is what [`Fitted::coulomb_estimate`] states.
//!
//! The cells are those the range-separated fit was measured on, and a helium
//! atom with one diffuse s primitive, which has the thirty-Bohr sums of the
//! lithium 2sp primitive of rock-salt LiH at a hundredth of its cost. LiH
//! itself is a one-off measurement in a release build
//! (`cargo test --release --test estimate -- --ignored --nocapture
//! lithium_hydride`); its numbers are in the method card.

mod common;

use std::time::Instant;

use common::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_dft::functional::pbe::{Pbe, Pbe0};
use qemicore_gbloch::fitting::{self, Fitted, Pairs};
use qemicore_gbloch::rks::{self, KsSettings};
use qemicore_gbloch::uhf::{self, Spin};
use qemicore_gbloch::{C, Cell, FitScheme, KPoints, Occupations, Settings, overlap, rhf};
use qemicore_mol::Point;

fn largest(a: &[C], b: &[C]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.re - y.re).abs().max((x.im - y.im).abs()))
        .fold(0.0, f64::max)
}

/// Largest difference between the fitted integrals `(μν|λσ)` of the pair
/// `(ki, kj)` two fits give: independent of the order of the fitting index.
fn integrals(a: &Fitted, b: &Fitted, ki: usize, kj: usize) -> f64 {
    let n = a.functions();
    let gram = |fit: &Fitted| {
        let block = fit.tensor(ki, kj).expect("held");
        let mut out = vec![C::ZERO; n * n * n * n];
        for slab in block.chunks_exact(n * n) {
            for (x, &left) in slab.iter().enumerate() {
                for (y, &right) in slab.iter().enumerate() {
                    out[x * n * n + y] += left.conj() * right;
                }
            }
        }
        out
    };
    largest(&gram(a), &gram(b))
}

/// Largest differences of the fitted integrals and of the nuclear attraction
/// between two fits of every pair.
fn differences(a: &Fitted, b: &Fitted, nk: usize) -> (f64, f64) {
    let (mut fitted, mut nuclear) = (0.0_f64, 0.0_f64);
    for ki in 0..nk {
        nuclear = nuclear.max(largest(a.nuclear[ki].as_slice(), b.nuclear[ki].as_slice()));
        for kj in 0..nk {
            fitted = fitted.max(integrals(a, b, ki, kj));
        }
    }
    (fitted, nuclear)
}

/// A helium atom in a cubic cell with one diffuse s primitive beside its
/// STO-3G 1s function (Hehre, Stewart and Pople, J. Chem. Phys. 51, 2657
/// (1969), as distributed by the Basis Set Exchange): the smallest cell whose
/// real-space sums are as long as those of the lithium 2sp primitive of
/// exponent 0.048 in rock-salt LiH.
fn diffuse_helium(position: [f64; 3], exponent: f64) -> BasisSet {
    let centre = Point::bohr(position[0], position[1], position[2]);
    let core = vec![6.362_421_39, 1.158_923_0, 0.313_649_79];
    let weights = [0.154_328_97, 0.535_328_14, 0.444_634_54];
    BasisSet {
        shells: vec![
            Shell::new(0, core, &weights, centre, 0).expect("He 1s"),
            Shell::new(0, vec![exponent], &[1.0], centre, 0).expect("diffuse s"),
        ],
        name: "STO-3G with a diffuse s primitive".into(),
    }
}

struct Case {
    name: &'static str,
    crystal: qemicore_pbc::Crystal,
    basis: Option<&'static str>,
    divisions: [u32; 3],
    open: bool,
}

const HELIUM: [f64; 3] = [0.4, 0.3, 0.2];

fn cases() -> Vec<Case> {
    let h2 = [(1, [0.0, 0.0, 0.0]), (1, [0.0, 0.0, 1.4])];
    vec![
        Case {
            name: "H2+He triclinic STO-3G 2x1x1",
            crystal: crystal(SKEW, &h2_he()),
            basis: Some("STO-3G"),
            divisions: [2, 1, 1],
            open: false,
        },
        Case {
            name: "H2 6-31G 2x2x2",
            crystal: crystal(cube(6.0), &h2),
            basis: Some("6-31G"),
            divisions: [2, 2, 2],
            open: false,
        },
        Case {
            name: "H chain 6-31G 1x1x4",
            crystal: crystal(
                [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.8]],
                &[(1, [0.2, 0.3, 0.1])],
            ),
            basis: Some("6-31G"),
            divisions: [1, 1, 4],
            open: true,
        },
        Case {
            name: "He + diffuse s (0.05) cubic 7 Bohr, Γ",
            crystal: crystal(cube(7.0), &[(2, HELIUM)]),
            basis: None,
            divisions: [1, 1, 1],
            open: false,
        },
    ]
}

fn cell<'a>(ctx: &Ctx, case: &'a Case) -> Cell<'a> {
    match case.basis {
        Some(basis) if case.open => Cell::open(ctx, &case.crystal, 0, basis, JKFIT),
        Some(basis) => Cell::new(ctx, &case.crystal, 0, basis, JKFIT),
        None => {
            let auxiliary =
                BasisSet::build(JKFIT, &molecule(&[(2, HELIUM)])).expect("auxiliary basis");
            Cell::from_basis_sets(
                ctx,
                &case.crystal,
                0,
                diffuse_helium(HELIUM, 0.05),
                auxiliary,
            )
        }
    }
    .expect("cell")
}

fn fnv(hash: &mut u64, bits: u64) {
    for byte in bits.to_le_bytes() {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
}

/// A fingerprint of everything a fit holds except its estimates: every
/// tensor, the nuclear attraction and the retained counts, bit for bit.
fn fingerprint(fit: &Fitted, nk: usize) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for ki in 0..nk {
        for value in fit.nuclear[ki].as_slice() {
            fnv(&mut hash, value.re.to_bits());
            fnv(&mut hash, value.im.to_bits());
        }
        for kj in 0..nk {
            for value in fit.block(ki, kj).expect("stored") {
                fnv(&mut hash, value.re.to_bits());
                fnv(&mut hash, value.im.to_bits());
            }
        }
    }
    for &rank in &fit.rank {
        fnv(&mut hash, rank as u64);
    }
    fnv(&mut hash, fit.auxiliary_functions as u64);
    fnv(&mut hash, fit.reciprocal_vectors as u64);
    fnv(&mut hash, fit.tensor_bytes);
    hash
}

/// One-off: the fingerprints of the fits and of the Hartree–Fock states on
/// them, to be compared between two versions of the sources
/// (`cargo test --test estimate -- --ignored --nocapture fingerprints`). The
/// lines that start with `FP` hold everything but the estimates and must not
/// move when only an estimate is changed; the lines that start with `EST`
/// hold the estimates.
#[test]
#[ignore = "a measurement, not a check"]
fn fingerprints() {
    let ctx = Ctx::new();
    for case in cases() {
        let cell = cell(&ctx, &case);
        let kpoints = KPoints::new(&ctx, &cell, mesh(case.divisions)).expect("mesh");
        for fit in [FitScheme::Compensated, FitScheme::range_separated()] {
            let settings = Settings {
                fit,
                ..Settings::default()
            };
            let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
            let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
            println!(
                "FP {} {:?}: {:016x} rank {:?} cutoff {:?}",
                case.name,
                fit,
                fingerprint(&fitted, kpoints.len()),
                fitted.rank,
                fitted
                    .separation
                    .map(|s| (s.real_space_cutoff.to_bits(), s.plane_wave_cutoff.to_bits())),
            );
            println!(
                "EST {} {:?}: short {:e} reciprocal {:e} asymmetry {:e} total {:e}",
                case.name,
                fit,
                fitted.short_range_tail,
                fitted.reciprocal_tail,
                fitted.metric_asymmetry,
                fitted.coulomb_estimate()
            );
            if !case.open && case.basis.is_some() {
                let state =
                    rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
                let mut hash = 0xcbf2_9ce4_8422_2325_u64;
                for step in &state.history {
                    fnv(&mut hash, step.energy.to_bits());
                    fnv(&mut hash, step.residual.to_bits());
                }
                for band in state.orbital_energies.iter().flatten() {
                    fnv(&mut hash, band.to_bits());
                }
                println!(
                    "FP RHF {} {:?}: E {:016x} ({:.12}) iterations {} history+bands {:016x}",
                    case.name,
                    fit,
                    state.energy_total.to_bits(),
                    state.energy_total,
                    state.history.len(),
                    hash
                );
                println!(
                    "EST RHF {} {:?}: energy estimate {:e}",
                    case.name, fit, state.energy_estimate
                );
            }
        }
    }
}

/// The converged compensated fit of a case: the reference of every error.
fn converged(short_range: f64) -> Settings {
    Settings {
        short_range_threshold: short_range,
        reciprocal_threshold: 1e-12,
        ..Settings::default()
    }
}

/// The restricted Hartree–Fock energy on a fit, converged well below the
/// differences that are measured, with the estimate the state reports; or
/// why there is none.
fn hartree_fock(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    fit: &Fitted,
    settings: &Settings,
) -> Result<(f64, f64), String> {
    let settings = Settings {
        convergence: 1e-9,
        ..*settings
    };
    let one = overlap::run(ctx, cell, kpoints, &settings).expect("overlap");
    rhf::solve(ctx, cell, kpoints, &one, fit, &settings)
        .map(|state| (state.energy_total, state.energy_estimate))
        .map_err(|error| error.to_string())
}

/// `(|Δ(μν|λσ)|, |ΔV|, estimate)` of the fit with `settings` against
/// `reference`, printed; with the Hartree–Fock energy on `reference`, the
/// change of that energy and the estimate of the state beside it.
fn error(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    reference: &Fitted,
    label: &str,
    settings: &Settings,
    energy: Option<f64>,
) -> (f64, f64, f64) {
    let one = overlap::run(ctx, cell, kpoints, settings).expect("overlap");
    let start = Instant::now();
    let fit = fitting::run(ctx, cell, kpoints, &one, settings).expect("fit");
    let time = start.elapsed().as_secs_f64();
    assert_eq!(fit.rank, reference.rank, "{label}");
    let (fitted, nuclear) = differences(&fit, reference, kpoints.len());
    println!(
        "    {label}: {time:.2} s, |Δ(μν|λσ)| {fitted:.2e}, |ΔV| {nuclear:.2e}; estimate {:.2e} \
         (short-range {:.2e}, reciprocal {:.2e}, asymmetry {:.2e}): {:.1} times the larger error",
        fit.coulomb_estimate(),
        fit.short_range_tail,
        fit.reciprocal_tail,
        fit.metric_asymmetry,
        fit.coulomb_estimate() / fitted.max(nuclear),
    );
    if let Some(reference) = energy {
        match hartree_fock(ctx, cell, kpoints, &fit, settings) {
            Ok((energy, estimate)) => println!(
                "        Hartree-Fock: E {energy:.12}, |ΔE| {:.2e}, energy estimate {estimate:.2e}",
                (energy - reference).abs()
            ),
            Err(refusal) => println!("        Hartree-Fock: {refusal}"),
        }
    }
    (fitted, nuclear, fit.coulomb_estimate())
}

/// The default fit of case `index`, compensated and range-separated: the
/// estimate each reports is above the measured error of its fitted integrals
/// and of its nuclear attraction, and that of the compensated fit by no more
/// than a factor of ten.
fn check(index: usize) {
    let ctx = Ctx::new();
    let case = cases().swap_remove(index);
    let cell = cell(&ctx, &case);
    let kpoints = KPoints::new(&ctx, &cell, mesh(case.divisions)).expect("mesh");
    let tight = converged(1e-11);
    let one = overlap::run(&ctx, &cell, &kpoints, &tight).expect("overlap");
    let reference = fitting::run(&ctx, &cell, &kpoints, &one, &tight).expect("fit");
    println!("{}", case.name);
    let base = Settings::default();
    let (fitted, nuclear, estimate) = error(
        &ctx,
        &cell,
        &kpoints,
        &reference,
        "compensated",
        &base,
        None,
    );
    assert!(fitted < estimate, "{fitted:e} above {estimate:e}");
    assert!(nuclear < estimate, "{nuclear:e} above {estimate:e}");
    assert!(
        estimate < 10.0 * fitted.max(nuclear),
        "{estimate:e} against {fitted:e} and {nuclear:e}"
    );
    let ranged = Settings {
        fit: FitScheme::range_separated(),
        ..base
    };
    let (fitted, nuclear, estimate) = error(
        &ctx,
        &cell,
        &kpoints,
        &reference,
        "range-separated",
        &ranged,
        None,
    );
    assert!(fitted < estimate, "{fitted:e} above {estimate:e}");
    assert!(nuclear < estimate, "{nuclear:e} above {estimate:e}");
}

#[test]
fn the_estimate_covers_the_error_of_the_triclinic_cell() {
    check(0);
}

#[test]
fn the_estimate_covers_the_error_of_a_split_valence_basis() {
    check(1);
}

#[test]
fn the_estimate_covers_the_error_of_a_chain_on_a_mesh() {
    check(2);
}

/// The diffuse primitive: hundreds of translations of the orbital pair pass
/// the pair threshold, each leaves out its own remainder, and the largest
/// single one, which is what was reported before, is a small part of their
/// sum.
#[test]
fn the_estimate_covers_the_error_of_a_diffuse_basis() {
    check(3);
}

/// The estimate follows the error when the short-range threshold is loosened
/// a hundredfold, on the diffuse cell.
#[test]
fn the_estimate_follows_the_threshold() {
    let ctx = Ctx::new();
    let case = cases().swap_remove(3);
    let cell = cell(&ctx, &case);
    let kpoints = KPoints::gamma(&ctx, &cell).expect("mesh");
    let tight = converged(1e-11);
    let one = overlap::run(&ctx, &cell, &kpoints, &tight).expect("overlap");
    let reference = fitting::run(&ctx, &cell, &kpoints, &one, &tight).expect("fit");
    let [(_, base), (label, loose), _] = variants();
    let (_, default_nuclear, default_estimate) = error(
        &ctx,
        &cell,
        &kpoints,
        &reference,
        "compensated",
        &base,
        None,
    );
    let (fitted, nuclear, estimate) = error(&ctx, &cell, &kpoints, &reference, label, &loose, None);
    assert!(fitted < estimate && nuclear < estimate);
    assert!(estimate < 10.0 * fitted.max(nuclear));
    assert!(nuclear > 30.0 * default_nuclear && estimate > 30.0 * default_estimate);
}

/// The fits whose errors [`measure`] reports.
fn variants() -> [(&'static str, Settings); 3] {
    let base = Settings::default();
    [
        ("compensated", base),
        (
            "compensated, short-range 1e-7",
            Settings {
                short_range_threshold: 1e-7,
                ..base
            },
        ),
        (
            "range-separated",
            Settings {
                fit: FitScheme::range_separated(),
                ..base
            },
        ),
    ]
}

fn measure_cases(cases: Vec<Case>) {
    let ctx = Ctx::new();
    for case in cases {
        let cell = cell(&ctx, &case);
        let kpoints = KPoints::new(&ctx, &cell, mesh(case.divisions)).expect("mesh");
        let tight = converged(1e-12);
        let one = overlap::run(&ctx, &cell, &kpoints, &tight).expect("overlap");
        let start = Instant::now();
        let reference = fitting::run(&ctx, &cell, &kpoints, &one, &tight).expect("fit");
        println!(
            "{}: reference {:.2} s, rank {:?}",
            case.name,
            start.elapsed().as_secs_f64(),
            reference.rank
        );
        // The closed-shell cells also give the change of an energy.
        let energy = if case.open {
            None
        } else {
            match hartree_fock(&ctx, &cell, &kpoints, &reference, &tight) {
                Ok((energy, _)) => Some(energy),
                Err(refusal) => {
                    println!("    no Hartree-Fock energy: {refusal}");
                    None
                }
            }
        };
        for (label, settings) in variants() {
            error(&ctx, &cell, &kpoints, &reference, label, &settings, energy);
        }
    }
}

/// One-off: the reported estimate against the measured error on every case,
/// the reference being the compensated fit with its short-range and
/// reciprocal thresholds at 1e-12, and for the closed-shell cells the change
/// of the Hartree–Fock energy against the estimate of the state.
#[test]
#[ignore = "a measurement, not a check"]
fn measure() {
    measure_cases(cases());
}

/// One-off, release build: rock-salt LiH in full STO-3G at Γ, whose
/// compensated fit takes about a minute on one core and its reference two.
#[test]
#[ignore = "a measurement, not a check"]
fn lithium_hydride() {
    let (rock, atoms) = lih(7.6);
    measure_cases(vec![Case {
        name: "LiH rock salt STO-3G Γ",
        crystal: crystal(rock, &atoms),
        basis: Some("STO-3G"),
        divisions: [1, 1, 1],
        open: false,
    }]);
}

/// What the cut of the orbital pairs adds to the energy estimate of a state:
/// the part that is not the fit's. The reference of the measured changes has
/// the same pair threshold, so they hold nothing of it.
fn pair_term(ctx: &Ctx, cell: &Cell<'_>, kpoints: &KPoints) -> f64 {
    let one = overlap::run(ctx, cell, kpoints, &Settings::default()).expect("overlap");
    let electrons = cell.electrons() as f64;
    electrons * (one.kinetic_tail + 2.0 * electrons * one.overlap_tail)
}

/// A measured change below this is rounding of the two cycles, in Hartree.
const NOISE: f64 = 2e-11;

/// How far above the measured change the fit's part of the energy estimate
/// may lie. Most of it is the cancellation between the attraction and the
/// Hartree energy of a neutral cell, which a sum of magnitudes cannot see.
const LOOSENESS: f64 = 200.0;

/// One energy per cell and the estimate reported with it, by name.
type Energies = Vec<(&'static str, f64, f64)>;

/// The energies of `cycle` on the default compensated and range-separated
/// fits against those on the compensated fit with its two lattice sums at
/// thresholds of 1e-12: every measured change is under the energy estimate
/// reported with it, and the fit's part of that estimate is within
/// [`LOOSENESS`] of the change where the change is above rounding.
fn energy_check(index: usize, cycle: &dyn Fn(&Ctx, &Cell<'_>, &KPoints, &Settings) -> Energies) {
    let ctx = Ctx::new();
    let case = cases().swap_remove(index);
    let cell = cell(&ctx, &case);
    let kpoints = KPoints::new(&ctx, &cell, mesh(case.divisions)).expect("mesh");
    let converge = |settings: Settings| Settings {
        convergence: 1e-9,
        ..settings
    };
    let reference = cycle(&ctx, &cell, &kpoints, &converge(converged(1e-12)));
    let pairs = pair_term(&ctx, &cell, &kpoints);
    println!("{}", case.name);
    for fit in [FitScheme::Compensated, FitScheme::range_separated()] {
        let settings = converge(Settings {
            fit,
            ..Settings::default()
        });
        let states = cycle(&ctx, &cell, &kpoints, &settings);
        for (&(name, energy, estimate), &(_, exact, _)) in states.iter().zip(&reference) {
            let measured = (energy - exact).abs();
            let fitted = estimate - pairs;
            println!(
                "    {name} {fit:?}: |ΔE| {measured:.2e}, energy estimate {estimate:.2e} (fit \
                 {fitted:.2e}, {:.1} times the change; {:.2e} with the weighting N·2N)",
                fitted / measured,
                2.0 * (cell.electrons() as f64).powi(2) * coulomb(&ctx, &cell, &kpoints, &settings),
            );
            assert!(
                measured <= estimate,
                "{name}: {measured:e} above {estimate:e}"
            );
            assert!(fitted > 0.0, "{name}: {fitted:e}");
            if measured > NOISE {
                assert!(
                    fitted <= LOOSENESS * measured,
                    "{name}: {fitted:e} against {measured:e}"
                );
            }
        }
    }
}

/// The integral-level estimate of the fit with `settings`.
fn coulomb(ctx: &Ctx, cell: &Cell<'_>, kpoints: &KPoints, settings: &Settings) -> f64 {
    let one = overlap::run(ctx, cell, kpoints, settings).expect("overlap");
    fitting::run(ctx, cell, kpoints, &one, settings)
        .expect("fit")
        .coulomb_estimate()
}

fn restricted(ctx: &Ctx, cell: &Cell<'_>, kpoints: &KPoints, settings: &Settings) -> Energies {
    let state = rhf::run(ctx, cell, kpoints, settings).expect("RHF");
    vec![("RHF", state.energy_total, state.energy_estimate)]
}

#[test]
fn the_energy_estimate_covers_the_triclinic_cell() {
    energy_check(0, &restricted);
}

#[test]
fn the_energy_estimate_covers_a_split_valence_basis() {
    energy_check(1, &restricted);
}

#[test]
fn the_energy_estimate_covers_a_diffuse_basis() {
    energy_check(3, &restricted);
}

/// The hydrogen chain has one electron per cell: the restricted cycle with
/// Fermi–Dirac occupations, whose free energy is the variational one and is
/// held beside the energy, and the unrestricted cycle with one unpaired
/// electron.
#[test]
fn the_energy_estimate_covers_a_chain_on_a_mesh() {
    energy_check(2, &|ctx, cell, kpoints, settings| {
        let smeared = Settings {
            occupations: Occupations::FermiDirac { width: 0.02 },
            ..*settings
        };
        let state = rhf::run(ctx, cell, kpoints, &smeared).expect("smeared RHF");
        let free = state.smearing.as_ref().expect("smeared").energy_free;
        let open = uhf::run(ctx, cell, kpoints, settings, Spin::fixed(1)).expect("UHF");
        vec![
            ("smeared RHF", state.energy_total, state.energy_estimate),
            ("smeared RHF, free energy", free, state.energy_estimate),
            ("UHF", open.energy_total, open.energy_estimate),
        ]
    });
}

/// PBE, which reads the Hartree part alone, and PBE0 with a quarter of the
/// exchange part, on the triclinic cell and one grid.
#[test]
fn the_energy_estimate_covers_kohn_sham_cycles() {
    energy_check(0, &|ctx, cell, kpoints, settings| {
        let ks = KsSettings {
            grid: coarse_grid(30, 17),
            value_threshold: 1e-8,
            ..KsSettings::default()
        };
        let prepared = rks::prepare(ctx, cell, kpoints, &Pbe0, settings, &ks).expect("pieces");
        let pbe = rks::solve(ctx, cell, kpoints, &Pbe, &prepared, settings).expect("PBE");
        let pbe0 = rks::solve(ctx, cell, kpoints, &Pbe0, &prepared, settings).expect("PBE0");
        vec![
            ("PBE", pbe.state.energy_total, pbe.state.energy_estimate),
            ("PBE0", pbe0.state.energy_total, pbe0.state.energy_estimate),
        ]
    });
}

/// The parts of the bound are those the state adds up, the exchange part
/// scales with the fraction kept, and a pure functional reads the diagonal
/// pairs alone.
#[test]
fn the_energy_bound_is_what_the_state_reports() {
    let ctx = Ctx::new();
    let case = cases().swap_remove(0);
    let cell = cell(&ctx, &case);
    let kpoints = KPoints::new(&ctx, &cell, mesh(case.divisions)).expect("mesh");
    let settings = Settings::default();
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let fit = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fit, &settings).expect("RHF");
    let density = state.density.as_slice();
    let bound =
        |fit: &Fitted, share: f64| fit.energy_bound(&ctx, &kpoints, density, &[(share, density)]);
    let full = bound(&fit, 0.25).expect("bound");
    println!("{full:?}");
    let reported = pair_term(&ctx, &cell, &kpoints) + fitting::ENERGY_BOUND_SAFETY * full.total();
    assert!((state.energy_estimate - reported).abs() < 1e-12 * reported);
    assert!(full.attraction > 0.0 && full.coulomb > 0.0 && full.exchange > 0.0);
    assert!(full.metric > 0.0 && full.metric < 1e-3 * full.total());
    // The integral-level estimate with the weighting N·2N is far above it.
    let electrons = cell.electrons() as f64;
    assert!(4.0 * full.total() < 2.0 * electrons * electrons * fit.coulomb_estimate());
    let quarter = bound(&fit, 0.0625).expect("bound");
    assert!((quarter.exchange - 0.25 * full.exchange).abs() < 1e-12 * full.exchange);
    assert_eq!(quarter.attraction.to_bits(), full.attraction.to_bits());
    assert_eq!(quarter.coulomb.to_bits(), full.coulomb.to_bits());
    let diagonal = fitting::run_pairs(&ctx, &cell, &kpoints, &one, &settings, Pairs::Diagonal)
        .expect("diagonal fit");
    let pure = bound(&diagonal, 0.0).expect("bound");
    assert_eq!(pure.exchange.to_bits(), 0.0_f64.to_bits());
    assert_eq!(pure.attraction.to_bits(), full.attraction.to_bits());
    assert_eq!(pure.coulomb.to_bits(), full.coulomb.to_bits());
    assert!(bound(&diagonal, 0.25).is_err());
    assert!(
        fit.energy_bound(&ctx, &kpoints, &density[..1], &[])
            .is_err()
    );
}
