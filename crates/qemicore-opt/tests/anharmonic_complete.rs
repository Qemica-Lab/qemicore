//! The completed anharmonic layer on real surfaces: RHF/STO-3G water and
//! formaldehyde, with the SCF dipole returned at every displaced geometry.
//!
//! What is held here, beyond the unit tests beside each module:
//!
//! - the stencil's dipole first derivatives reproduce the harmonic IR
//!   derivatives of `vibrations::infrared` (the bitwise identity with
//!   `force_field::run` is held on polynomial surfaces in
//!   `anharmonic_stencil.rs`);
//! - GVPT2 with the full resonance treatment, its anharmonic intensities, and
//!   the threshold-free variants, against selected VCI on the same quartic
//!   force field and dipole surface (an independent route: variational
//!   eigenvectors instead of perturbation theory);
//! - selected VCI with a loose threshold against the dense VCI, with its PT2
//!   correction closing most of the gap;
//! - the resonance ensemble, the partitioned force field and the hybrid-level
//!   combination on the same molecule.
//!
//! Numbers measured on the way are printed (`--nocapture`) so the method cards
//! can quote them.

use std::sync::OnceLock;

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::anharmonic::displacements::{self, Assembled, Plan};
use qemicore_opt::anharmonic::duschinsky::State;
use qemicore_opt::anharmonic::{
    ensemble, force_field, gvpt2, hdcpt2, hybrid, intensity, partition, resonance, selected_vci,
    vci, vpt2, watson,
};
use qemicore_opt::vibrations::{self, Vibrations};
use qemicore_opt::{hessian, rfo};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, grad::analytic, rhf};

const CONVERGENCE: f64 = 1e-10;

fn scf(ctx: &Ctx, mol: &Molecule, basis_name: &str) -> Result<(f64, Vec<[f64; 3]>, [f64; 3])> {
    let basis = BasisSet::build(basis_name, mol)?;
    let settings = ScfSettings {
        convergence: CONVERGENCE,
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    };
    let state = rhf::run(ctx, mol, &basis, &MdEngine, settings)?;
    let gradient = analytic::gradient(ctx, mol, &basis, &state)?;
    // μ = Σ Z R − Σ P ⟨μ|r|ν⟩ about the fixed origin of the input frame.
    let mut dipole = [0.0; 3];
    for atom in &mol.atoms {
        let z = f64::from(atom.z);
        dipole[0] += z * atom.position.x;
        dipole[1] += z * atom.position.y;
        dipole[2] += z * atom.position.z;
    }
    for (k, axis) in [Axis::X, Axis::Y, Axis::Z].into_iter().enumerate() {
        let m = MdEngine.one_electron(
            ctx,
            mol,
            &basis,
            OneElectronOperator::Dipole(axis),
            Derivative::Value,
        )?;
        let mut sum = 0.0;
        for i in 0..m.rows() {
            for j in 0..m.cols() {
                sum += state.density.get(i, j) * m.get(i, j);
            }
        }
        dipole[k] -= sum;
    }
    Ok((state.energy_total, gradient, dipole))
}

struct Fixture {
    mol: Molecule,
    vibrations: Vibrations,
    assembled: Assembled,
}

fn prepare(atoms: &[(&str, [f64; 3])], basis: &'static str) -> Fixture {
    let ctx = Ctx::new();
    let start = Molecule::new(
        atoms
            .iter()
            .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
            .collect(),
        0,
        1,
    )
    .expect("molecule");
    let surface = move |ctx: &Ctx, mol: &Molecule| scf(ctx, mol, basis).map(|(e, g, _)| (e, g));
    let settings = rfo::Settings {
        max_force: 1e-6,
        rms_force: 1e-6,
        max_displacement: 1e-5,
        rms_displacement: 1e-5,
        ..rfo::Settings::default()
    };
    let minimum = rfo::run(&ctx, &start, settings, surface).expect("optimization");
    assert!(minimum.converged);
    let h = hessian::build(&ctx, &minimum.molecule, 5e-3, surface).expect("hessian");
    let vibrations = vibrations::run(&ctx, &minimum.molecule, &h.matrix).expect("vibrations");
    let modes = vibrations.wavenumbers.len();
    let plan = Plan::full(modes, force_field::DEFAULT_STEP, false).expect("plan");
    let assembled = displacements::run(
        &ctx,
        &minimum.molecule,
        &vibrations,
        &force_field::Settings::default(),
        &plan,
        move |ctx: &Ctx, mol: &Molecule| {
            scf(ctx, mol, basis).map(|(energy, gradient, dipole)| displacements::Point {
                energy,
                gradient,
                dipole: Some(dipole),
            })
        },
    )
    .expect("force field with dipoles");
    Fixture {
        mol: minimum.molecule,
        vibrations,
        assembled,
    }
}

fn water() -> &'static Fixture {
    static WATER: OnceLock<Fixture> = OnceLock::new();
    WATER.get_or_init(|| {
        let half = (104.0_f64 / 2.0).to_radians();
        let (x, y) = (1.87 * half.sin(), 1.87 * half.cos());
        prepare(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [x, y, 0.0]),
                ("H", [-x, y, 0.0]),
            ],
            "STO-3G",
        )
    })
}

fn formaldehyde() -> &'static Fixture {
    static H2CO: OnceLock<Fixture> = OnceLock::new();
    H2CO.get_or_init(|| {
        prepare(
            &[
                ("C", [0.0, 0.0, 0.0]),
                ("O", [0.0, 0.0, 2.30]),
                ("H", [0.0, 1.78, -1.10]),
                ("H", [0.0, -1.78, -1.10]),
            ],
            "STO-3G",
        )
    })
}

/// The stencil's dipole first derivatives are the harmonic IR derivatives of
/// `vibrations::infrared`, a separate central difference along the modes.
#[test]
fn water_stencil_dipoles_match_the_harmonic_infrared_derivatives() {
    let ctx = Ctx::new();
    let fixture = water();
    let field = &fixture.assembled.field;
    let ir = vibrations::infrared(&ctx, &fixture.mol, &fixture.vibrations, 1e-3, |ctx, mol| {
        scf(ctx, mol, "STO-3G").map(|(_, _, d)| d)
    })
    .expect("harmonic IR");
    let dipole = fixture.assembled.dipole.as_ref().expect("dipole surface");
    let levels = resonance::run(&ctx, &field.constants, &resonance::Settings::default()).unwrap();
    let spectrum = intensity::run(&ctx, dipole, &levels, &intensity::Settings::default()).unwrap();
    for (mode, harmonic) in ir.intensities.iter().enumerate() {
        let harmonic = harmonic.expect("real mode");
        let mut quanta = vec![0; 3];
        quanta[mode] = 1;
        let ours = spectrum.band(&quanta).unwrap().harmonic_intensity.unwrap();
        println!("water mode {mode}: harmonic IR {harmonic:.4} km/mol, from the stencil {ours:.4}");
        assert!(
            (ours - harmonic).abs() < 1e-3 * harmonic.max(1.0),
            "{ours} vs {harmonic}"
        );
    }
}

/// Fundamentals and intensities of GVPT2 against selected VCI on the same
/// surfaces, with the threshold-free variants beside them.
#[test]
fn water_gvpt2_intensities_against_variational_and_threshold_free_levels() {
    let ctx = Ctx::new();
    let fixture = water();
    let field = &fixture.assembled.field.constants;
    let dipole = fixture.assembled.dipole.as_ref().unwrap();
    let plain = vpt2::run(&ctx, field, &vpt2::Settings::default()).unwrap();
    let literature = resonance::run(&ctx, field, &resonance::Settings::literature()).unwrap();
    let spectrum =
        intensity::run(&ctx, dipole, &literature, &intensity::Settings::default()).unwrap();
    let dc = hdcpt2::run(
        &ctx,
        field,
        &hdcpt2::Settings {
            variant: hdcpt2::Variant::Dcpt2,
            ..hdcpt2::Settings::default()
        },
    )
    .unwrap();
    let hd = hdcpt2::run(&ctx, field, &hdcpt2::Settings::default()).unwrap();
    let h = watson::from_force_field(field, &[12, 10, 10]).unwrap();
    let variational = selected_vci::run(
        &ctx,
        &h,
        &selected_vci::Settings {
            states: 10,
            selection_threshold: 0.01,
            pt2_threshold: 0.001,
            ..selected_vci::Settings::default()
        },
    )
    .unwrap();
    let vci_intensities = variational.intensities(dipole).unwrap();
    println!(
        "water ω = {:?}; ZPE VPT2 {:.3}",
        field.harmonic(),
        plain.zero_point_energy
    );
    for mode in 0..3 {
        let mut quanta = vec![0; 3];
        quanta[mode] = 1;
        let band = spectrum.band(&quanta).unwrap();
        let (state, weight) = variational.best_overlap(&quanta).unwrap();
        let vci_value = variational.states[state].excitation;
        println!(
            "water ν{mode}: VPT2 {:.2}  GVPT2 {:.2}  DCPT2 {:.2}  HDCPT2 {:.2}  VCI {:.2} (w {:.3}) | \
             I harmonic {:.3}  GVPT2 {:.3}  VCI {:.3} km/mol",
            plain.fundamentals[mode],
            band.energy,
            dc.fundamentals[mode],
            hd.fundamentals[mode],
            vci_value,
            weight,
            band.harmonic_intensity.unwrap(),
            band.intensity,
            vci_intensities[state],
        );
        // Water's fundamentals are not in resonance at this level: the two
        // routes share no arithmetic past the force field.
        assert!((band.energy - vci_value).abs() < 0.01 * field.harmonic()[mode]);
        let scale = band.intensity.max(vci_intensities[state]).max(0.5);
        assert!(
            (band.intensity - vci_intensities[state]).abs() < 0.25 * scale,
            "intensity of mode {mode}"
        );
    }
    for t in hd.replaced.iter().take(3) {
        println!(
            "HDCPT2 term {:?}/{:?}: Λ = {:e}",
            t.constant, t.denominator_modes, t.lambda
        );
    }
    // The switch's argument √|N|·|D|/2 (N = (N/D)·D): terms far from
    // resonance with large couplings pass β and keep the plain value, the
    // rest take the two-level one, and each fundamental lands between its
    // VPT2 and DCPT2 values.
    let largest = hd
        .replaced
        .iter()
        .map(|t| (t.vpt2 * t.denominator).abs().sqrt() * 0.5 * t.denominator.abs())
        .fold(0.0, f64::max);
    let kept = hd.replaced.iter().filter(|t| t.lambda > 0.5).count();
    println!(
        "water HDCPT2: largest √|N|·|D|/2 = {largest:.4e} cm⁻² against β = {:e}; {kept} of {} \
         terms keep VPT2",
        hdcpt2::DEFAULT_BETA,
        hd.replaced.len()
    );
    assert!(kept > 0 && kept < hd.replaced.len());
    for t in &hd.replaced {
        let (lo, hi) = (t.vpt2.min(t.dcpt2), t.vpt2.max(t.dcpt2));
        assert!(t.used >= lo && t.used <= hi, "{t:?}");
    }
    for mode in 0..3 {
        let (a, b) = (plain.fundamentals[mode], dc.fundamentals[mode]);
        let v = hd.fundamentals[mode];
        assert!(v >= a.min(b) - 1e-9 && v <= a.max(b) + 1e-9, "mode {mode}");
    }
    for overtone in [[2, 0, 0], [0, 2, 0], [1, 1, 0], [1, 0, 1]] {
        let band = spectrum.band(&overtone).unwrap();
        println!(
            "water {overtone:?}: GVPT2 {:.2} cm⁻¹, {:.4} km/mol",
            band.energy, band.intensity
        );
    }
}

/// Selected VCI converges to the dense VCI, and PT2 closes most of the gap.
#[test]
fn water_selected_vci_converges_to_dense_and_pt2_brackets_the_rest() {
    let ctx = Ctx::new();
    let fixture = water();
    let field = &fixture.assembled.field.constants;
    let h = watson::from_force_field(field, &[10, 8, 8]).unwrap();
    let dense = vci::run(
        &ctx,
        &h,
        None,
        &vci::Settings {
            max_total_quanta: 8,
            states: 8,
            convergence_levels: 1,
            ..vci::Settings::default()
        },
    )
    .unwrap();
    for epsilon in [5.0, 1.0, 0.1] {
        let selected = selected_vci::run(
            &ctx,
            &h,
            &selected_vci::Settings {
                states: 8,
                selection_threshold: epsilon,
                pt2_threshold: epsilon / 100.0,
                max_total_quanta: 8,
                ..selected_vci::Settings::default()
            },
        )
        .unwrap();
        let mut worst_var = 0.0_f64;
        let mut worst_pt2 = 0.0_f64;
        for (d, s) in dense.states.iter().zip(&selected.states) {
            let var = s.energy - d.energy;
            assert!(var > -1e-6, "variational bound: {var}");
            worst_var = worst_var.max(var);
            worst_pt2 = worst_pt2.max((s.energy + s.pt2 - d.energy).abs());
        }
        println!(
            "water selected VCI ε₁ = {epsilon}: {} of {} configurations, worst variational \
             error {worst_var:.4} cm⁻¹, after PT2 {worst_pt2:.4} cm⁻¹",
            selected.configurations, dense.configurations
        );
        assert!(worst_pt2 <= worst_var + 1e-6);
    }
}

/// The ensemble reports every fundamental with a spread, and the partitioned
/// and hybrid fields reproduce what they should on the same molecule.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "three checks on one prepared molecule, each printing what the cards quote"
)]
fn water_ensemble_partition_and_hybrid() {
    let ctx = Ctx::new();
    let fixture = water();
    let field = &fixture.assembled.field.constants;
    let dipole = fixture.assembled.dipole.as_ref().unwrap();
    let report = ensemble::run(&ctx, field, Some(dipole), &ensemble::Settings::default()).unwrap();
    for band in &report.bands {
        println!(
            "water ensemble {:?}: {:.2} cm⁻¹ (spread {:.2}, mixing {:.3}, {:?}, residual {:?})",
            band.quanta, band.value, band.spread, band.mixing, band.treatment, band.residual_error
        );
    }
    assert_eq!(report.bands.len(), 3);
    assert!(report.members.iter().filter(|m| m.succeeded).count() > 50);

    // Partition: the stretches primary, auxiliaries chosen automatically.
    let surface = |ctx: &Ctx, mol: &Molecule| {
        scf(ctx, mol, "STO-3G").map(|(energy, gradient, dipole)| displacements::Point {
            energy,
            gradient,
            dipole: Some(dipole),
        })
    };
    let parted = partition::run(
        &ctx,
        &fixture.mol,
        &fixture.vibrations,
        &force_field::Settings::default(),
        &[1, 2],
        &partition::Auxiliary::Automatic(partition::DEFAULT_AUXILIARY_THRESHOLD),
        surface,
    )
    .unwrap();
    let full = resonance::run(&ctx, field, &resonance::Settings::default()).unwrap();
    let reduced = resonance::run(
        &ctx,
        &parted.assembled.field.constants,
        &resonance::Settings::default(),
    )
    .unwrap();
    let ours = partition::fundamentals(&parted.partition, &reduced);
    println!(
        "water partition: auxiliary {:?}, {} evaluations against {}, strengths {:?}, \
         fundamentals {ours:?} vs full {:?}",
        parted.partition.auxiliary(),
        parted.assembled.field.evaluations,
        parted.full_evaluations,
        parted.strengths,
        full.fundamentals
            .iter()
            .map(|l| l.energy)
            .collect::<Vec<_>>()
    );
    for mode in [1, 2] {
        assert!((ours[mode] - full.fundamentals[mode].energy).abs() < 2.0);
    }

    // Hybrid: RHF/6-31G harmonic part, RHF/STO-3G anharmonic constants.
    let surface631 = |ctx: &Ctx, mol: &Molecule| scf(ctx, mol, "6-31G").map(|(e, g, _)| (e, g));
    let settings = rfo::Settings {
        max_force: 1e-6,
        rms_force: 1e-6,
        max_displacement: 1e-5,
        rms_displacement: 1e-5,
        ..rfo::Settings::default()
    };
    let high_min = rfo::run(&ctx, &fixture.mol, settings, surface631).expect("6-31G optimization");
    let hh = hessian::build(&ctx, &high_min.molecule, 5e-3, surface631).expect("hessian");
    let high_modes = vibrations::run(&ctx, &high_min.molecule, &hh.matrix).unwrap();
    let combined = hybrid::run(
        &ctx,
        &State {
            molecule: &high_min.molecule,
            vibrations: &high_modes,
        },
        &State {
            molecule: &fixture.mol,
            vibrations: &fixture.vibrations,
        },
        field,
        Some(dipole),
        &hybrid::Settings::default(),
    )
    .unwrap();
    let hybrid_levels = gvpt2::run(&ctx, &combined.field, &gvpt2::Settings::default()).unwrap();
    println!(
        "water hybrid: mapping {:?}, overlaps {:?}, shifts {:?}, GVPT2 {:?}",
        combined.mapping,
        combined.overlaps,
        combined.frequency_shifts,
        hybrid_levels
            .fundamentals
            .iter()
            .map(|l| l.energy)
            .collect::<Vec<_>>()
    );
    assert_eq!(combined.mapping, vec![0, 1, 2]);
    assert!(combined.overlaps.iter().all(|o| *o > 0.9));
    assert_eq!(combined.field.harmonic(), high_modes.wavenumbers.as_slice());

    // The gate: a "high level" whose two stretches are the 45° mixtures of
    // the low level's has J² ≈ ½ on its best match and is refused.
    let mixed = mix_two_modes(&fixture.mol, &fixture.vibrations, 1, 2);
    let refused = hybrid::run(
        &ctx,
        &State {
            molecule: &fixture.mol,
            vibrations: &mixed,
        },
        &State {
            molecule: &fixture.mol,
            vibrations: &fixture.vibrations,
        },
        field,
        None,
        &hybrid::Settings::default(),
    );
    assert!(
        matches!(refused, Err(qemicore_common::QError::InvalidInput { ref field, .. }) if field == "hybrid.overlap"),
        "{refused:?}"
    );
}

/// `vibrations` with modes `a` and `b` replaced by their normalised sum and
/// difference in mass-weighted coordinates (frequencies kept).
fn mix_two_modes(mol: &Molecule, vibrations: &Vibrations, a: usize, b: usize) -> Vibrations {
    let masses: Vec<f64> = qemicore_mol::molecule::masses_u(mol, None)
        .unwrap()
        .into_iter()
        .map(|m| m * qemicore_common::units::ELECTRON_MASSES_PER_U)
        .collect();
    let weighted = |mode: usize| -> Vec<[f64; 3]> {
        let m = &vibrations.normal_modes[mode];
        m.displacements
            .iter()
            .zip(&masses)
            .map(|(d, mass)| d.map(|x| x * (mass / m.reduced_mass).sqrt()))
            .collect()
    };
    let (la, lb) = (weighted(a), weighted(b));
    let mut out = vibrations.clone();
    for (target, sign) in [(a, 1.0), (b, -1.0)] {
        let l: Vec<[f64; 3]> = la
            .iter()
            .zip(&lb)
            .map(|(x, y)| std::array::from_fn(|k| (x[k] + sign * y[k]) / 2.0_f64.sqrt()))
            .collect();
        let c: Vec<[f64; 3]> = l
            .iter()
            .zip(&masses)
            .map(|(v, mass)| v.map(|x| x / mass.sqrt()))
            .collect();
        let norm = c.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
        out.normal_modes[target].displacements = c.iter().map(|v| v.map(|x| x / norm)).collect();
        out.normal_modes[target].reduced_mass = 1.0 / (norm * norm);
    }
    out
}

/// Formaldehyde's threshold-free levels: each replaced term lies between its
/// VPT2 and DCPT2 values. The fundamentals need not (ν5 sits 0.35 cm⁻¹
/// below DCPT2): terms of both signs enter one level, and the switch moves
/// them separately.
#[test]
#[ignore = "85 SCF points in the fixture; run with --ignored, preferably in release"]
fn formaldehyde_hdcpt2_between_vpt2_and_dcpt2() {
    let ctx = Ctx::new();
    let field = &formaldehyde().assembled.field.constants;
    let plain = vpt2::run(&ctx, field, &vpt2::Settings::default()).unwrap();
    let dc = hdcpt2::run(
        &ctx,
        field,
        &hdcpt2::Settings {
            variant: hdcpt2::Variant::Dcpt2,
            ..hdcpt2::Settings::default()
        },
    )
    .unwrap();
    let hd = hdcpt2::run(&ctx, field, &hdcpt2::Settings::default()).unwrap();
    let largest = hd
        .replaced
        .iter()
        .map(|t| (t.vpt2 * t.denominator).abs().sqrt() * 0.5 * t.denominator.abs())
        .fold(0.0, f64::max);
    let kept = hd.replaced.iter().filter(|t| t.lambda > 0.5).count();
    println!(
        "H2CO HDCPT2: largest √|N|·|D|/2 = {largest:.4e} cm⁻²; {kept} of {} terms keep VPT2",
        hd.replaced.len()
    );
    for mode in 0..6 {
        println!(
            "H2CO ν{mode}: VPT2 {:.2}  DCPT2 {:.2}  HDCPT2 {:.2}",
            plain.fundamentals[mode], dc.fundamentals[mode], hd.fundamentals[mode]
        );
    }
    for t in &hd.replaced {
        let (lo, hi) = (t.vpt2.min(t.dcpt2), t.vpt2.max(t.dcpt2));
        assert!(t.used >= lo && t.used <= hi, "{t:?}");
    }
    assert!(kept > 0 && kept < hd.replaced.len());
}

/// Formaldehyde: six modes, two treated Fermi resonances, the full chain.
#[test]
#[ignore = "about three minutes in debug (85 SCF points and a 2·10⁴-configuration VCI); run with --ignored, preferably in release"]
fn formaldehyde_complete_gvpt2_against_selected_vci() {
    let ctx = Ctx::new();
    let fixture = formaldehyde();
    let field = &fixture.assembled.field.constants;
    let dipole = fixture.assembled.dipole.as_ref().unwrap();
    let plain = vpt2::run(&ctx, field, &vpt2::Settings::default()).unwrap();
    let base = gvpt2::run(&ctx, field, &gvpt2::Settings::default()).unwrap();
    let literature = resonance::run(&ctx, field, &resonance::Settings::literature()).unwrap();
    let vvk = resonance::run(
        &ctx,
        field,
        &resonance::Settings {
            second_order_couplings: true,
            ..resonance::Settings::literature()
        },
    )
    .unwrap();
    let spectrum =
        intensity::run(&ctx, dipole, &literature, &intensity::Settings::default()).unwrap();
    let h = watson::from_force_field(field, &[8; 6]).unwrap();
    let variational = selected_vci::run(
        &ctx,
        &h,
        &selected_vci::Settings {
            states: 6,
            selection_threshold: 0.2,
            pt2_threshold: 0.01,
            symmetry_tolerance: Some(1e-3),
            targets: (0..6)
                .map(|m| {
                    let mut q = vec![0; 6];
                    q[m] = 1;
                    q
                })
                .collect(),
            ..selected_vci::Settings::default()
        },
    )
    .unwrap();
    let vci_intensities = variational.intensities(dipole).unwrap();
    println!(
        "H2CO ω = {:?}; selected VCI {} configurations in {} blocks ({} parities, {} screened \
         terms up to {:.2e})",
        field.harmonic(),
        variational.configurations,
        variational.blocks,
        variational.parities,
        variational.screened_terms,
        variational.largest_screened
    );
    for c in literature.fermi.iter().filter(|c| c.candidate.treated) {
        println!(
            "H2CO treated Fermi {:?}: W/Δ = {:.3}",
            c.candidate.modes, c.coefficient
        );
    }
    for c in &literature.darling_dennison {
        println!(
            "H2CO DD {:?} {:?}: K = {:.2}, Δ = {:.1}, treated {}",
            c.kind, c.modes, c.coupling, c.detuning, c.treated
        );
    }
    for mode in 0..6 {
        let mut quanta = vec![0; 6];
        quanta[mode] = 1;
        let band = spectrum.band(&quanta).unwrap();
        let (state, weight) = variational.best_overlap(&quanta).unwrap();
        let s = &variational.states[state];
        println!(
            "H2CO ν{mode}: VPT2 {:.2}  GVPT2 {:.2}  GVPT2+DD {:.2}  +2nd-order {:.2}  VCI {:.2} \
             (w {weight:.3}, PT2 {:.3}) | I harm {:.3} GVPT2 {:.3} VCI {:.3}",
            plain.fundamentals[mode],
            base.fundamentals[mode].energy,
            band.energy,
            vvk.fundamentals[mode].energy,
            s.excitation,
            s.corrected_excitation - s.excitation,
            band.harmonic_intensity.unwrap(),
            band.intensity,
            vci_intensities[state]
        );
        assert!((band.energy - s.excitation).abs() < 0.01 * field.harmonic()[mode]);
    }
    let report = ensemble::run(&ctx, field, Some(dipole), &ensemble::Settings::default()).unwrap();
    for band in &report.bands {
        println!(
            "H2CO ensemble {:?}: {:.2} (ref {:.2}, spread {:.2}, I {:?}, mixing {:.3}, {:?} {:?}, \
             residual {:?}, local {:?})",
            band.quanta,
            band.value,
            band.reference,
            band.spread,
            band.intensity,
            band.mixing,
            band.treatment,
            band.reasons,
            band.residual_error,
            band.local_modes
        );
    }
}
