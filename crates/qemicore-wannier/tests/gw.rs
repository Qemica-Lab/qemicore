//! Periodic G₀W₀ (research track), checked on tiny systems:
//!
//! - **internal consistency**: the exchange self-energy against
//!   `⟨ψ|V_x|ψ⟩` of the plane-wave engine's own exchange operator
//!   (`qemicore_pw::exchange`) on the same states, to rounding;
//! - **silicon** (2 atoms, 4 Ha, 2³ mesh): G₀W₀@PBE opens the gap by a
//!   fraction of an eV, with quasiparticle weights near 0.8; the
//!   quasiparticle energies against the empty bands and the dielectric
//!   cutoff (ladders);
//! - **the molecular limit**: H₂ in an 8 Bohr box at Γ against
//!   `qemicore_corr::gw` in cc-pVTZ: the same direction and size of the HOMO
//!   shift, with the measured difference stated (different bases,
//!   pseudopotentials and a small box: no tight tolerance is claimed);
//! - refusals, and bitwise determinism across thread counts.
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare exact values and print small tables"
)]

mod common;

use std::sync::OnceLock;

use qemicore_common::{QError, ctx::Ctx, schema::error_term::TermKind, units::Energy};
use qemicore_corr::gw::SelfConsistency;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::{
    exchange::{Exchange, Kernel, Occupied},
    hamiltonian::{KBlock, inner},
    occupations::Occupations,
    scf::{self, Ground, Settings, Spin},
};
use qemicore_wannier::{
    bloch::{self, Bloch},
    gw::{self, Controls, GwResult, Singularity, States},
};

const HARTREE_EV: f64 = 27.211_386_245_988; // CODATA 2018

/// Mesh points of the 2³ mesh of the fcc cell: Γ, L and X.
const GAMMA: usize = 0;
const L_POINT: usize = 1;
const X_POINT: usize = 3;

struct Silicon {
    ground: Ground,
    /// Eleven bands: a band count of ten (four occupied) with the one above
    /// it to check the count against multiplets.
    bloch: Bloch,
}

fn silicon_ground(ctx: &Ctx) -> Ground {
    let crystal = Crystal::new(
        ctx,
        common::fcc(10.26),
        [true; 3],
        vec![
            Site {
                z: 14,
                fractional: [0.0; 3],
            },
            Site {
                z: 14,
                fractional: [0.25; 3],
            },
        ],
    )
    .unwrap();
    let mut settings = Settings::new(Energy::hartree(4.0), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    // Only the fixed potential of the states matters here: a loose run.
    settings.energy_tolerance = 1e-6;
    settings.density_tolerance = 1e-4;
    settings.symmetry = scf::Symmetry::SpaceGroup;
    let ground = scf::run(ctx, &crystal, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    ground
}

fn silicon() -> &'static Silicon {
    static CASE: OnceLock<Silicon> = OnceLock::new();
    CASE.get_or_init(|| {
        let ctx = Ctx::new();
        let ground = silicon_ground(&ctx);
        let bloch = bloch::run(
            &ctx,
            &ground,
            &bloch::Controls {
                mesh: [2; 3],
                bands: 11,
                davidson: None,
            },
        )
        .unwrap();
        Silicon { ground, bloch }
    })
}

fn silicon_controls() -> Controls {
    let mut controls = Controls::new([2; 3], 10, 2.0);
    controls.states = States::Edges(vec![GAMMA, L_POINT, X_POINT]);
    controls
}

/// G₀W₀@PBE of silicon, band edges at Γ, L and X, ten bands, 2 Ha.
fn silicon_result() -> &'static GwResult {
    static CASE: OnceLock<GwResult> = OnceLock::new();
    CASE.get_or_init(|| {
        let case = silicon();
        gw::run_with(&Ctx::new(), &case.ground, &case.bloch, &silicon_controls()).unwrap()
    })
}

fn print(label: &str, result: &GwResult) {
    println!(
        "{label}: {} occupied, {} bands, {} Ha ({} plane waves); KS gap {:.4} eV, QP gap {:?} eV; eps_M {:.3}",
        result.occupied,
        result.bands,
        result.cutoff,
        result.plane_waves,
        result.kohn_sham_gap * HARTREE_EV,
        result.gap.map(|g| g * HARTREE_EV),
        result.macroscopic.principal[0],
    );
    for q in &result.quasiparticles {
        println!(
            "  k {} n {}: eps {:.6} Sx {:.6} (SA) {:.6} (Madelung) vxc {:.6} Sc {:.6} Z {:.4} E {:.6} shift {:+.4} eV, Pade spread {:.1e}",
            q.kpoint,
            q.band,
            q.mean_field,
            q.exchange_truncated,
            q.exchange_madelung,
            q.potential,
            q.correlation,
            q.renormalisation,
            q.energy,
            (q.energy - q.mean_field) * HARTREE_EV,
            q.continuation_spread
        );
    }
}

#[test]
fn the_exchange_self_energy_is_the_plane_wave_exchange_operator_diagonal() {
    let ctx = Ctx::new();
    let case = silicon();
    let result = silicon_result();
    let system = case.ground.system();
    let cell = *system.cell();
    let bloch = &case.bloch;
    // The engine's own operator, built from the same occupied states: every
    // point of a 2³ mesh is its own time-reversal partner, so the full mesh
    // is passed as the reduced one with uniform weights.
    let blocks: Vec<KBlock> = (0..bloch.kpoints())
        .map(|k| {
            KBlock::new(
                &ctx,
                &cell,
                &cell,
                system.grid(),
                bloch.kpoint(k),
                system.cutoff(),
                system.species(),
                system.sites(),
            )
            .unwrap()
        })
        .collect();
    let points: Vec<([f64; 3], f64)> = (0..bloch.kpoints())
        .map(|k| (bloch.kpoint(k), 1.0 / bloch.kpoints() as f64))
        .collect();
    let vectors: Vec<Vec<Vec<Vec<_>>>> = (0..bloch.kpoints())
        .map(|k| {
            vec![
                (0..bloch.bands())
                    .map(|n| bloch.coefficients(k, n).to_vec())
                    .collect(),
            ]
        })
        .collect();
    let occupations: Vec<Vec<Vec<f64>>> = (0..bloch.kpoints())
        .map(|k| vec![bloch.occupations(k).to_vec()])
        .collect();
    let occupied = Occupied::new(
        &ctx,
        system.grid(),
        &points,
        &blocks,
        &vectors,
        &occupations,
    )
    .unwrap();
    let kernel = Kernel::spencer_alavi(&cell, bloch.kpoints()).unwrap();
    assert_eq!(
        kernel,
        Kernel::Truncated {
            radius: result.truncation_radius
        }
    );
    let exchange = Exchange::new(kernel, occupied);
    let mut worst: f64 = 0.0;
    for q in &result.quasiparticles {
        let band = vec![bloch.coefficients(q.kpoint, q.band).to_vec()];
        let image = exchange
            .apply(&ctx, system.grid(), &cell, 0, &blocks[q.kpoint], &band)
            .unwrap();
        let expected = inner(&band[0], &image[0]);
        let difference = (q.exchange_truncated - expected.re).abs();
        println!(
            "k {} n {}: Sigma_x {:.15} <V_x> {:.15} ({difference:.1e}), Madelung {:.6}",
            q.kpoint, q.band, q.exchange_truncated, expected.re, q.exchange_madelung
        );
        assert!(expected.im.abs() < 1e-14);
        assert_eq!(q.exchange, q.exchange_madelung);
        worst = worst.max(difference);
    }
    // Two independent transform paths over the same states: rounding only.
    assert!(worst < 1e-12, "{worst:e}");
}

#[test]
fn g0w0_opens_the_gap_of_silicon() {
    let result = silicon_result();
    print("silicon", result);
    assert_eq!(result.occupied, 4);
    // The Kohn–Sham gap of the computed edges (Γ, L, X), the indirect Γ → X.
    let top = result
        .quasiparticles
        .iter()
        .filter(|q| q.band < 4)
        .map(|q| q.mean_field)
        .fold(f64::MIN, f64::max);
    let bottom = result
        .quasiparticles
        .iter()
        .filter(|q| q.band >= 4)
        .map(|q| q.mean_field)
        .fold(f64::MAX, f64::min);
    let ks = bottom - top;
    assert!((ks - result.kohn_sham_gap).abs() < 1e-12);
    let qp = result.gap.unwrap();
    let opening = (qp - ks) * HARTREE_EV;
    println!(
        "gap: PBE {:.3} eV, G0W0@PBE {:.3} eV, opened by {opening:.3} eV",
        ks * HARTREE_EV,
        qp * HARTREE_EV
    );
    // Direction and order of magnitude: G0W0 opens the semilocal gap of
    // silicon by a fraction of an eV to about one eV.
    assert!(opening > 0.2 && opening < 1.5, "{opening}");
    for q in &result.quasiparticles {
        assert!(
            q.renormalisation > 0.6 && q.renormalisation < 1.0,
            "{}",
            q.renormalisation
        );
        assert!(q.continuation_spread < 1e-3, "{}", q.continuation_spread);
        // Occupied states are pushed up by the correlation, empty ones down;
        // the exchange binds the occupied states more strongly than v_xc.
        if q.band < 4 {
            assert!(q.correlation > 0.0 && q.exchange < q.potential);
        } else {
            assert!(q.correlation < 0.0 && q.exchange > q.potential);
        }
        // The budget names its terms and stays partial.
        let kinds: Vec<TermKind> = q.budget.terms.iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            [TermKind::Method, TermKind::Numeric, TermKind::KPoint]
        );
        assert!(q.budget.total().0.is_nan());
        assert!(
            q.budget
                .omitted
                .iter()
                .any(|o| o.starts_with("empty bands"))
        );
    }
    // A cubic crystal: the macroscopic tensor is isotropic, and on a 2³ mesh
    // far above its converged value near 12 (the direct gap at Γ carries an
    // eighth of the weight).
    let principal = result.macroscopic.principal;
    assert!((principal[2] - principal[0]).abs() < 1e-6 * principal[0]);
    assert!(principal[0] > 20.0 && principal[0] < 60.0, "{principal:?}");
    assert!(result.odd < 1e-6);
}

/// The direct gap at Γ along each ladder of `result`, printed, with the
/// direction and shrinking step measured on this system (not a theorem):
/// down with more empty bands, up with the dielectric cutoff.
fn check_ladders(result: &GwResult) {
    for (name, ladder) in [
        ("bands", &result.band_ladder),
        ("cutoff", &result.cutoff_ladder),
    ] {
        if ladder.is_empty() {
            continue;
        }
        assert_eq!(ladder.len(), 3);
        let gaps: Vec<f64> = ladder
            .iter()
            .map(|rung| (rung.energies[1] - rung.energies[0]) * HARTREE_EV)
            .collect();
        for (rung, gap) in ladder.iter().zip(&gaps) {
            println!(
                "{name}: {} bands, {} Ha: VBM {:.6} CBM {:.6} direct gap at Γ {gap:.4} eV",
                rung.bands, rung.cutoff, rung.energies[0], rung.energies[1]
            );
        }
        let (last, previous) = (gaps[0] - gaps[1], gaps[1] - gaps[2]);
        assert!(last * previous > 0.0, "{gaps:?}");
        assert!(last.abs() < previous.abs(), "{gaps:?}");
        assert_eq!(last > 0.0, name == "cutoff", "{gaps:?}");
    }
    for q in &result.quasiparticles {
        let kinds: Vec<TermKind> = q.budget.terms.iter().map(|t| t.kind).collect();
        let mut expected = vec![TermKind::Method, TermKind::Numeric, TermKind::KPoint];
        if !result.band_ladder.is_empty() {
            expected.push(TermKind::Basis);
        }
        if !result.cutoff_ladder.is_empty() {
            expected.push(TermKind::PlaneWaveCutoff);
        }
        assert_eq!(kinds, expected);
    }
}

#[test]
fn quasiparticle_energies_against_the_dielectric_cutoff() {
    // Leading blocks of one polarisation: cheap. Measured: the direct gap at
    // Γ rises 3.12, 3.20, 3.23 eV for 1, 1.5 and 2 Ha.
    let case = silicon();
    let mut controls = Controls::new([2; 3], 10, 2.0);
    controls.states = States::Edges(vec![GAMMA]);
    controls.continuation.quadrature = 40;
    controls.cutoff_step = Some(0.5);
    let result = gw::run_with(&Ctx::new(), &case.ground, &case.bloch, &controls).unwrap();
    print("silicon, cutoff ladder", &result);
    check_ladders(&result);
}

#[test]
#[ignore = "about 40 s in a debug build: nineteen bands on the 2³ mesh and three polarisations"]
fn quasiparticle_energies_against_empty_bands_and_dielectric_cutoff() {
    let ctx = Ctx::new();
    let case = silicon();
    // Nineteen bands, so that 18, 14 and 10 bands cut no multiplet.
    let bloch = bloch::run(
        &ctx,
        &case.ground,
        &bloch::Controls {
            mesh: [2; 3],
            bands: 19,
            davidson: None,
        },
    )
    .unwrap();
    let mut controls = Controls::new([2; 3], 18, 2.0);
    controls.states = States::Edges(vec![GAMMA]);
    controls.continuation.quadrature = 40;
    controls.band_step = Some(4);
    controls.cutoff_step = Some(0.5);
    let result = gw::run_with(&ctx, &case.ground, &bloch, &controls).unwrap();
    print("silicon, both ladders", &result);
    // Measured: the direct gap at Γ falls 3.23, 3.13, 3.09 eV for 10, 14
    // and 18 bands, and rises 2.95, 3.04, 3.09 eV for 1, 1.5 and 2 Ha.
    check_ladders(&result);
}

/// H₂ (1.4 Bohr) in a cubic box of `l` Bohr at Γ at `cutoff` Hartree.
fn hydrogen_ground(
    ctx: &Ctx,
    (l, cutoff): (f64, f64),
    spin: Spin,
    occupations: Occupations,
) -> Ground {
    let d = 1.4 / l;
    let crystal = Crystal::new(
        ctx,
        common::cubic(l),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.5, 0.5, 0.5 - 0.5 * d],
            },
            Site {
                z: 1,
                fractional: [0.5, 0.5, 0.5 + 0.5 * d],
            },
        ],
    )
    .unwrap();
    let mut settings = Settings::new(Energy::hartree(cutoff), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.energy_tolerance = 1e-7;
    settings.density_tolerance = 1e-5;
    settings.spin = spin;
    settings.occupations = occupations;
    scf::run(ctx, &crystal, &Pbe, &settings).unwrap()
}

/// G₀W₀@PBE of H₂ (1.4 Bohr) in cc-pVTZ over cc-pVTZ-RIFIT, linearised:
/// `(ε_HOMO, E_HOMO)`.
fn molecular_hydrogen() -> (f64, f64) {
    use qemicore_basis::BasisSet;
    use qemicore_corr::gw::{self as mgw, GwSettings, Interaction, Reference, Solution};
    use qemicore_dft::contribution::XcContribution;
    use qemicore_dft::grid::GridSettings;
    use qemicore_ints::{MdEngine, df};
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_scf::ScfSettings;
    use qemicore_scf::fock::{Density, FockContribution};
    use qemicore_scf::rhf;
    use qemicore_scf::stability::StabilityMode;

    let ctx = Ctx::new();
    let molecule = Molecule::new(
        vec![
            Atom::new("H", Point::bohr(0.0, 0.0, -0.7)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 0.0, 0.7)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("cc-pVTZ", &molecule).unwrap();
    let mut settings = ScfSettings {
        convergence: 1e-10,
        max_iterations: 200,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    let xc = XcContribution::new(
        &ctx,
        &molecule,
        &basis,
        Box::new(Pbe),
        GridSettings::default(),
    )
    .unwrap();
    let scf = rhf::run_with(
        &ctx,
        &molecule,
        &basis,
        &MdEngine::new(),
        settings,
        Some(&xc as &dyn FockContribution),
    )
    .unwrap();
    let vxc = xc
        .evaluate(&ctx, &Density::Restricted(&scf.density))
        .unwrap()
        .fock
        .unwrap();
    let potential = mgw::diagonal(vxc.alpha(), &scf.coefficients).unwrap();
    let auxiliary = BasisSet::build("cc-pVTZ-RIFIT", &molecule).unwrap();
    let fitted = df::fit(&ctx, &basis, &auxiliary).unwrap();
    let result = mgw::run(
        &ctx,
        Interaction::fitted(&fitted, "cc-pVTZ-RIFIT"),
        Reference {
            coefficients: &scf.coefficients,
            orbital_energies: &scf.orbital_energies,
            occupied: scf.n_occupied,
            unpaired: 0,
            potential: &potential,
            exchange: None,
        },
        &GwSettings {
            solution: Solution::Linearised,
            ..GwSettings::default()
        },
    )
    .unwrap();
    let homo = result.get(0).unwrap();
    (homo.mean_field, homo.energy)
}

#[test]
fn the_molecular_limit_agrees_in_direction_and_size_with_the_gaussian_g0w0() {
    let ctx = Ctx::new();
    let ground = hydrogen_ground(&ctx, (8.0, 6.0), Spin::Unpolarised, Occupations::Fixed);
    let mut controls = Controls::new([1, 1, 1], 20, 2.0);
    controls.states = States::Listed(vec![(0, 0)]);
    controls.continuation.quadrature = 40;
    let madelung = gw::run(&ctx, &ground, &controls).unwrap();
    controls.singularity = Singularity::SpencerAlavi;
    let truncated = gw::run(&ctx, &ground, &controls).unwrap();
    print("H2 in a box", &madelung);
    let (level, energy) = molecular_hydrogen();
    let molecular = (energy - level) * HARTREE_EV;
    let shift =
        |r: &GwResult| (r.quasiparticles[0].energy - r.quasiparticles[0].mean_field) * HARTREE_EV;
    let (box_truncated, box_madelung) = (shift(&truncated), shift(&madelung));
    println!(
        "HOMO shift: cc-pVTZ {molecular:.3} eV (IP {:.3} eV); plane waves {box_truncated:.3} eV \
         (Spencer–Alavi), {box_madelung:.3} eV (Madelung)",
        -energy * HARTREE_EV
    );
    // Both lower the HOMO by several eV; the box (8 Bohr, 6 Ha, 20 bands,
    // 2 Ha dielectric cutoff) recovers about four fifths of the Gaussian
    // shift — no tighter agreement is claimed between two bases, a
    // pseudopotential and an all-electron Hamiltonian, and a small box.
    assert!(molecular < -4.0 && molecular > -7.0, "{molecular}");
    for value in [box_truncated, box_madelung] {
        assert!(value < 0.0, "{value}");
        let ratio = value / molecular;
        assert!(ratio > 0.6 && ratio < 1.2, "{ratio}");
    }
    // The two singularity treatments differ only through the exchange.
    let (a, b) = (&truncated.quasiparticles[0], &madelung.quasiparticles[0]);
    assert_eq!(a.correlation, b.correlation);
    assert_eq!(a.exchange, a.exchange_truncated);
    assert_eq!(b.exchange, b.exchange_madelung);
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let case = silicon();
    let mut controls = silicon_controls();
    controls.states = States::Edges(vec![L_POINT]);
    controls.continuation.quadrature = 40;
    // The stage after the states (whose own determinism the Bloch tests
    // cover): pairs, polarisations, screens, continuation.
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| gw::run_with(&Ctx::new(), &case.ground, &case.bloch, &controls).unwrap())
    };
    let (one, three) = (run(1), run(3));
    for (a, b) in one.quasiparticles.iter().zip(&three.quasiparticles) {
        for (x, y) in [
            (a.energy, b.energy),
            (a.correlation, b.correlation),
            (a.exchange_truncated, b.exchange_truncated),
            (a.exchange_madelung, b.exchange_madelung),
            (a.potential, b.potential),
            (a.renormalisation, b.renormalisation),
        ] {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }
    assert_eq!(
        one.macroscopic.tensor.map(|r| r.map(f64::to_bits)),
        three.macroscopic.tensor.map(|r| r.map(f64::to_bits))
    );
}

fn unsupported(error: &QError) -> &str {
    match error {
        QError::Unsupported { what, .. } => what,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

#[test]
fn out_of_scope_requests_are_refused_by_name() {
    let ctx = Ctx::new();
    let case = silicon();
    let run =
        |controls: &Controls| gw::run_with(&ctx, &case.ground, &case.bloch, controls).unwrap_err();
    let mut controls = silicon_controls();
    controls.self_consistency = SelfConsistency::Quasiparticle;
    assert!(unsupported(&run(&controls)).contains("qsGW"));
    let mut controls = silicon_controls();
    controls.bands = 9;
    assert!(unsupported(&run(&controls)).contains("splits a degenerate multiplet"));
    let mut controls = silicon_controls();
    controls.cutoff = 5.0;
    assert!(matches!(run(&controls), QError::InvalidInput { .. }));
    let mut controls = silicon_controls();
    controls.bands = 11;
    assert!(matches!(run(&controls), QError::InvalidInput { .. }));
    let mut controls = silicon_controls();
    controls.states = States::Listed(vec![(8, 0)]);
    assert!(matches!(run(&controls), QError::InvalidInput { .. }));
    let mut controls = silicon_controls();
    controls.band_step = Some(3);
    assert!(matches!(run(&controls), QError::InvalidInput { .. }));

    // A smeared (metallic) and a spin-polarised ground state, both refused
    // before any state is computed.
    let controls = Controls::new([1, 1, 1], 4, 2.0);
    let smeared = hydrogen_ground(
        &ctx,
        (6.0, 3.0),
        Spin::Unpolarised,
        Occupations::FermiDirac { width: 0.01 },
    );
    let error = gw::run(&ctx, &smeared, &controls).unwrap_err();
    assert!(unsupported(&error).contains("smeared"));
    let polarised = hydrogen_ground(
        &ctx,
        (6.0, 3.0),
        Spin::Collinear {
            initial_moment: 0.0,
            fixed_moment: None,
        },
        Occupations::FermiDirac { width: 0.01 },
    );
    let error = gw::run(&ctx, &polarised, &controls).unwrap_err();
    assert!(unsupported(&error).contains("spin-polarised"));
}
