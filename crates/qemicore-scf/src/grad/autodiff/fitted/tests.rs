use super::*;
use crate::driver::{DEFAULT_AUXILIARY, FITTING_ERROR_PER_ATOM};
use qemicore_ints::autodiff::fitted::{MAX_AUXILIARY_FUNCTIONS, MIN_METRIC_EIGENVALUE};
use qemicore_mol::io::{Format, parse};
use qemicore_mol::{Atom, Point};

const WATER: &str = "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";
const HEH: &str = "2\n\nHe 0 0 0\nH 0.1 0.2 0.85\n";

fn molecule(xyz: &str, charge: i32, basis: &str) -> (Molecule, BasisSet) {
    let mol = parse(xyz, Format::Xyz, charge, 1).unwrap();
    let basis = BasisSet::build(basis, &mol).unwrap();
    (mol, basis)
}

fn fitted_settings() -> crate::ScfSettings {
    crate::ScfSettings {
        fock: FockBuild::DensityFitted {
            auxiliary: DEFAULT_AUXILIARY,
        },
        ..super::super::settings()
    }
}

/// What a difference of two reconverged fitted energies may be off by beyond
/// its measured truncation, in ulps of the energy over the step. The energy
/// is a sum through the inverse metric root at a density converged to `1e-11`;
/// on water the gradient and the extrapolated difference are 2.6e-10 apart at
/// a step of 2e-3, which is 32 ulps of 75 Ha.
const ENERGY_ULPS: f64 = 256.0;

/// Reconverged central differences of the fitted RHF energy at three steps,
/// extrapolated once, with what the finer extrapolation can still be wrong by:
/// the change between the two extrapolations is fifteen times its `h⁴`
/// remainder, and the rounding of a difference is [`ENERGY_ULPS`] of the
/// energy over the step.
fn extrapolated(ctx: &Ctx, mol: &Molecule, orbital: &str, energy: f64) -> Vec<[(f64, f64); 3]> {
    let difference = |h: f64| {
        crate::grad::numerical::numerical_gradient(ctx, mol, h, &|ctx, mol| {
            fitted_energy(ctx, mol, orbital)
        })
        .unwrap()
        .components
    };
    let (d1, d2, d4) = (
        difference(STEP),
        difference(2.0 * STEP),
        difference(4.0 * STEP),
    );
    (0..mol.len())
        .map(|atom| {
            std::array::from_fn(|axis| {
                richardson(d1[atom][axis], d2[atom][axis], d4[atom][axis], energy)
            })
        })
        .collect()
}

const STEP: f64 = 2e-3;

fn fitted_energy(ctx: &Ctx, mol: &Molecule, orbital: &str) -> Result<f64> {
    let basis = BasisSet::build(orbital, mol)?;
    Ok(crate::rhf::run(ctx, mol, &basis, &MdEngine, fitted_settings())?.energy_total)
}

fn richardson(d1: f64, d2: f64, d4: f64, energy: f64) -> (f64, f64) {
    let (fine, coarse) = ((4.0 * d1 - d2) / 3.0, (4.0 * d2 - d4) / 3.0);
    let rounding = ENERGY_ULPS * f64::EPSILON * energy.abs() / STEP;
    (fine, (coarse - fine).abs() + rounding)
}

/// One component of [`extrapolated`], for a basis where all of them would be
/// most of this file's running time: six reconverged energies instead of
/// `18·atoms`.
fn extrapolated_component(
    ctx: &Ctx,
    mol: &Molecule,
    orbital: &str,
    (atom, axis): (usize, usize),
    energy: f64,
) -> (f64, f64) {
    let difference = |h: f64| {
        let at = |delta: f64| {
            let mut moved = mol.clone();
            let position = &mut moved.atoms[atom].position;
            match axis {
                0 => position.x += delta,
                1 => position.y += delta,
                _ => position.z += delta,
            }
            fitted_energy(ctx, &moved, orbital).unwrap()
        };
        (at(h) - at(-h)) / (2.0 * h)
    };
    richardson(
        difference(STEP),
        difference(2.0 * STEP),
        difference(4.0 * STEP),
        energy,
    )
}

/// The gradient against the only reference the tree has for it: reconverged
/// central differences of the density-fitted RHF energy, with a tolerance
/// read off the steps. No analytic fitted gradient exists to compare with.
#[test]
fn fitted_ad_matches_reconverged_step_derived_differences_of_the_fitted_energy() {
    let ctx = Ctx::new();
    for (xyz, charge, orbital) in [(WATER, 0, "STO-3G"), (HEH, 1, "6-31G")] {
        let (mol, basis) = molecule(xyz, charge, orbital);
        let got = gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY).unwrap();
        let differences = extrapolated(&ctx, &mol, orbital, got.energy_total);
        let (mut largest, mut apart) = (0.0_f64, 0.0_f64);
        for (atom, (got, want)) in got.gradient.iter().zip(&differences).enumerate() {
            for (axis, (got, &(fine, allowed))) in got.iter().zip(want).enumerate() {
                assert!(
                    allowed < 1e-8,
                    "{orbital}: the steps leave a vacuous test: {allowed:e}"
                );
                assert!(
                    (got - fine).abs() <= allowed,
                    "{orbital} atom={atom}, axis={axis}: AD={got}, FD={fine} (allowed {allowed:e})"
                );
                largest = largest.max(fine.abs());
                apart = apart.max((got - fine).abs());
            }
        }
        assert!(largest > 1e-2, "{orbital}: nothing to compare: {largest:e}");
        // Tighter than the allowance, which only says what the steps
        // resolve: 2.6e-10 is measured on water and 2.7e-12 on HeH⁺.
        assert!(apart < 1e-9, "{orbital}: {apart:e}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// The same reference with a contracted Cartesian d shell in the orbital
/// basis, which the two fixtures above do not carry: water in 6-31G*, one
/// component, the oxygen along the symmetry axis, where the d shell's own
/// centre moves.
#[test]
fn a_d_carrying_basis_matches_reconverged_differences_on_the_heavy_atom() {
    let ctx = Ctx::new();
    let (mol, basis) = molecule(WATER, 0, "6-31G*");
    assert!(
        basis
            .shells
            .iter()
            .any(|s| s.l == 2 && !s.pure && s.atom == 0)
    );
    let got = gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY).unwrap();
    let (fine, allowed) = extrapolated_component(&ctx, &mol, "6-31G*", (0, 2), got.energy_total);
    assert!(
        allowed < 1e-8,
        "the steps leave a vacuous test: {allowed:e}"
    );
    assert!(
        (got.gradient[0][2] - fine).abs() <= allowed,
        "AD={}, FD={fine} (allowed {allowed:e})",
        got.gradient[0][2]
    );
    assert!(fine.abs() > 1e-2, "nothing to compare: {fine:e}");
    assert_eq!(ctx.memory().used(), 0);
}

/// The reference is the fitted one and the result says so. The contraction's
/// value rebuilds the fitted SCF energy, which is not the dense energy, and
/// the gradient is not the dense gradient: the two differ by the fitting
/// error, inside the fit's own heuristic budget for the energy and inside a
/// band around the measured difference for the gradient. That band records
/// the size of the difference on this fixture; it is not evidence that either
/// gradient is right.
#[test]
fn the_gradient_belongs_to_the_fitted_hamiltonian_and_not_the_dense_one() {
    let ctx = Ctx::new();
    let (mol, basis) = molecule(WATER, 0, "STO-3G");
    let got = gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY).unwrap();
    let fitted = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, fitted_settings()).unwrap();
    let dense = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, super::super::settings()).unwrap();
    assert_eq!(got.energy_total.to_bits(), fitted.energy_total.to_bits());
    assert_eq!(Some(got.fitting), fitted.fitting);
    assert_eq!(got.fitting.auxiliary, DEFAULT_AUXILIARY);
    assert_eq!((got.fitting.naux, got.fitting.naux_offered), (113, 113));
    assert!(got.energy_consistency_change < 1e-11);
    assert!(got.metric_floor > 10.0 * MIN_METRIC_EIGENVALUE && got.metric_floor < 1e-6);

    let energy_change = (got.energy_total - dense.energy_total).abs();
    assert!(energy_change > 1e-7, "{energy_change:e}");
    assert!(
        energy_change < got.fitting.error_estimate,
        "{energy_change:e}"
    );
    assert!((got.fitting.error_estimate - 3.0 * FITTING_ERROR_PER_ATOM).abs() < 1e-18);

    let exact = super::super::gradient(&ctx, &mol, &basis).unwrap();
    let change = got
        .gradient
        .iter()
        .flatten()
        .zip(exact.iter().flatten())
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    // 2.35e-5 Ha/Bohr is measured. The band pins the figure the card quotes
    // for this fixture; it is not a bound on the fitting error elsewhere.
    assert!((1.5e-5..3.5e-5).contains(&change), "{change:e}");
}

fn turned(mol: &Molecule, rotation: [[f64; 3]; 3]) -> Molecule {
    Molecule::new(
        mol.atoms
            .iter()
            .map(|a| {
                let r = [a.position.x, a.position.y, a.position.z];
                let p: [f64; 3] = std::array::from_fn(|i| {
                    rotation[i][0] * r[0] + rotation[i][1] * r[1] + rotation[i][2] * r[2]
                });
                Atom::new(a.symbol().unwrap(), Point::bohr(p[0], p[1], p[2])).unwrap()
            })
            .collect(),
        mol.charge,
        mol.multiplicity,
    )
    .unwrap()
}

/// Rigid motions of the whole molecule, p orbitals and d and g auxiliary
/// functions included. The gradient has no net force and no net torque, and
/// the gradient of a turned molecule, from its own reconverged fitted
/// reference, is the turned gradient.
#[test]
fn the_fitted_gradient_is_force_free_torque_free_and_turns_with_the_molecule() {
    let ctx = Ctx::new();
    // Off the axes, so no component vanishes by the frame.
    let (mol, basis) = molecule(
        "3\n\nO 0.1 -0.2 0.3\nH 0.5 0.6 0.9\nH -0.4 -0.8 1.0\n",
        0,
        "STO-3G",
    );
    let got = gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY).unwrap();
    let mut torque = [0.0_f64; 3];
    for axis in 0..3 {
        let net: f64 = got.gradient.iter().map(|g| g[axis]).sum();
        assert!(net.abs() < 1e-9, "axis {axis}: {net:e}");
    }
    for (atom, g) in mol.atoms.iter().zip(&got.gradient) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        torque[0] += r[1] * g[2] - r[2] * g[1];
        torque[1] += r[2] * g[0] - r[0] * g[2];
        torque[2] += r[0] * g[1] - r[1] * g[0];
    }
    assert!(torque.iter().all(|t| t.abs() < 1e-8), "{torque:?}");

    // A proper rotation about (1, 2, 2)/3 by 0.7 rad, from Rodrigues' formula.
    let (n, (s, c)) = ([1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0], 0.7_f64.sin_cos());
    let cross = [[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]];
    let rotation: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            f64::from(u8::from(i == j)) * c + s * cross[i][j] + (1.0 - c) * n[i] * n[j]
        })
    });
    let mol_turned = turned(&mol, rotation);
    let basis_turned = BasisSet::build("STO-3G", &mol_turned).unwrap();
    let there = gradient(&ctx, &mol_turned, &basis_turned, DEFAULT_AUXILIARY).unwrap();
    assert!((there.energy_total - got.energy_total).abs() < 1e-10);
    let mut largest = 0.0_f64;
    for (here, there) in got.gradient.iter().zip(&there.gradient) {
        for i in 0..3 {
            let want =
                rotation[i][0] * here[0] + rotation[i][1] * here[1] + rotation[i][2] * here[2];
            assert!((there[i] - want).abs() < 1e-8, "{} != {want}", there[i]);
            largest = largest.max(want.abs());
        }
    }
    assert!(largest > 1e-2);
}

#[test]
fn gradient_bits_do_not_depend_on_the_worker_count() {
    // Water, as the dense proof pins its bits on: the passes are serial, so
    // what a schedule could reach is the fitted reference, whose shell-pair
    // and slab tasks need more than two s-only atoms to be exercised.
    let (mol, basis) = molecule(WATER, 0, "STO-3G");
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let got = gradient(&Ctx::new(), &mol, &basis, DEFAULT_AUXILIARY).unwrap();
                let mut bits: Vec<u64> =
                    got.gradient.iter().flatten().map(|x| x.to_bits()).collect();
                bits.push(got.energy_total.to_bits());
                bits.push(got.metric_floor.to_bits());
                bits
            })
    };
    let single = run(1);
    for threads in [2, 8] {
        assert_eq!(run(threads), single);
    }
}

/// A metric that loses a direction to the fit's threshold is refused before
/// any reference is converged, in the counts the reference's own report then
/// confirms. Two protons 3.5e-4 Å apart keep full overlap rank in STO-3G
/// while their auxiliary functions do not stay independent.
#[test]
fn a_fit_that_dropped_a_metric_direction_is_refused_by_name() {
    let ctx = Ctx::new();
    let (mol, basis) = molecule("2\n\nH 0 0 0\nH 0 0 0.00035\n", 0, "STO-3G");
    let reference = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, fitted_settings()).unwrap();
    assert_eq!(reference.coefficients.cols(), basis.n_functions());
    let fitting = reference.fitting.unwrap();
    // Two directions sit at 8e-11 of the largest diagonal element and the
    // next at 1.9e-10, either side of the fit's 1e-10.
    assert_eq!((fitting.naux, fitting.naux_offered), (34, 36));
    let refused = gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    let text = refused.to_string();
    assert!(text.contains("rank-truncated auxiliary metric"), "{text}");
    // Refused from the metric before any reference, in the counts the
    // reference's own fit then reports.
    let kept = format!(
        "{} of {} directions kept",
        fitting.naux, fitting.naux_offered
    );
    assert!(text.contains(&kept), "{text}");
    assert_eq!(ctx.memory().used(), 0);

    // Before the SCF, not after it: as a triplet the same geometry is one
    // the SCF refuses, and the answer is still the metric's.
    let triplet = parse("2\n\nH 0 0 0\nH 0 0 0.00035\n", Format::Xyz, 0, 3).unwrap();
    let scf = crate::rhf::run(&ctx, &triplet, &basis, &MdEngine, fitted_settings()).unwrap_err();
    assert_eq!(scf.code(), "INVALID_INPUT");
    let refused = gradient(&ctx, &triplet, &basis, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(refused.to_string(), text);

    // The cross-check on a reference's report alone, and its complement.
    let mut report = fitting;
    report.naux = report.naux_offered;
    assert!(require_complete_fit(&report).is_ok());
    report.naux -= 1;
    assert_eq!(
        require_complete_fit(&report).unwrap_err().code(),
        "UNSUPPORTED"
    );

    // A little further apart every direction survives the fit's threshold but
    // not the contraction's conditioning floor, which says so instead.
    let (mol, basis) = molecule("2\n\nH 0 0 0\nH 0 0 0.003\n", 0, "STO-3G");
    let reference = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, fitted_settings()).unwrap();
    let fitting = reference.fitting.unwrap();
    assert_eq!(fitting.naux, fitting.naux_offered);
    let refused = gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    assert!(
        refused.to_string().contains("lowest eigenvalue"),
        "{refused}"
    );
    let triplet = parse("2\n\nH 0 0 0\nH 0 0 0.003\n", Format::Xyz, 0, 3).unwrap();
    let early = gradient(&ctx, &triplet, &basis, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(early.to_string(), refused.to_string());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn references_outside_the_fitted_proof_domain_are_refused_by_name() {
    let ctx = Ctx::new();
    let field = |error: &QError| match error {
        QError::InvalidInput { field, .. } => field.clone(),
        other => panic!("{other}"),
    };
    let (mol, basis) = molecule("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, "STO-3G");

    // Overlap-projected: a repeated orbital shell.
    let mut repeated = basis.clone();
    repeated.shells.push(basis.shells[0].clone());
    let refused = gradient(&ctx, &mol, &repeated, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    assert!(
        refused.to_string().contains("overlap-projected"),
        "{refused}"
    );

    // The orbital domain of the dense proof.
    let mut high = basis.clone();
    high.shells[0].l = 3;
    let refused = gradient(&ctx, &mol, &high, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(field(&refused), "autodiff.reference");

    // Open shells.
    let (atom, atom_basis) = {
        let mol = parse("1\n\nH 0 0 0\n", Format::Xyz, 0, 2).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        (mol, basis)
    };
    let refused = gradient(&ctx, &atom, &atom_basis, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(field(&refused), "mol.multiplicity");

    // An auxiliary set the library does not hold.
    let refused = gradient(&ctx, &mol, &basis, "no-such-JKFIT").unwrap_err();
    assert_eq!(refused.code(), "UNSUPPORTED");
    assert!(refused.to_string().contains("no-such-JKFIT"), "{refused}");

    // The auxiliary cap, before any SCF: 32 hydrogens are inside the orbital
    // domain and offer 576 auxiliary functions.
    let mut xyz = String::from("32\n\n");
    for i in 0..32 {
        use std::fmt::Write as _;
        writeln!(xyz, "H {} {} {}", i / 8, (i / 2) % 4, i % 2).unwrap();
    }
    let (many, many_basis) = molecule(&xyz, 0, "STO-3G");
    assert_eq!(many_basis.n_functions(), 32);
    let offered = BasisSet::build(DEFAULT_AUXILIARY, &many)
        .unwrap()
        .n_functions();
    assert_eq!(offered, 576);
    assert!(offered > MAX_AUXILIARY_FUNCTIONS);
    let refused = gradient(&ctx, &many, &many_basis, DEFAULT_AUXILIARY).unwrap_err();
    assert_eq!(field(&refused), "autodiff.fitted.auxiliary");
    assert!(
        refused.to_string().contains(&format!("got {offered}")),
        "{refused}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_and_memory_refusals_release_the_budget() {
    let (mol, basis) = molecule(HEH, 1, "6-31G");
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);

    // Sixteen helium atoms: the fit and the retained coefficients are each
    // several MiB, and a context that cannot hold them refuses with nothing
    // left charged.
    let mut xyz = String::from("16\n\n");
    for i in 0..16 {
        use std::fmt::Write as _;
        writeln!(
            xyz,
            "He {} {} {}",
            2 * (i / 4),
            2 * ((i / 2) % 2),
            2 * (i % 2)
        )
        .unwrap();
    }
    let (mol, basis) = molecule(&xyz, 0, "6-31G");
    let ctx = Ctx::new().with_memory_limit(2 << 20);
    assert_eq!(
        gradient(&ctx, &mol, &basis, DEFAULT_AUXILIARY)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
