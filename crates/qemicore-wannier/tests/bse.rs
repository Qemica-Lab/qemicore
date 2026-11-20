//! Periodic static-screening BSE (research track), checked on tiny systems:
//!
//! - **limits**: without a kernel the spectrum is the independent
//!   transitions to rounding (Tamm–Dancoff and full); with the exchange
//!   term alone the static limit of the full problem is the RPA macroscopic
//!   dielectric constant with local fields of `crpa::macroscopic_dielectric`,
//!   built independently from the polarisation, and without a kernel the
//!   one without local fields;
//! - **structure**: the Hamiltonian Hermitian to rounding, `A` and
//!   `[[A, B], [B*, A*]]` positive definite, Tamm–Dancoff above full;
//! - **silicon** (2 atoms, 4 Ha, 2³ mesh) on G₀W₀@PBE band edges: a small
//!   positive exciton binding and an absorption onset below the
//!   independent-quasiparticle one (direction only: the mesh is far from
//!   converged);
//! - **the molecular limit**: H₂ in an 8 Bohr box at Γ against
//!   `qemicore_corr::bse` in cc-pVTZ on the same PBE levels, the binding of
//!   the lowest singlet compared, the measured difference stated;
//! - refusals, and bitwise determinism across thread counts.
#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare exact values and print small tables"
)]

mod common;

use std::sync::OnceLock;

use qemicore_common::{QError, ctx::Ctx, schema::error_term::TermKind, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Ground, Settings, Spin},
};
use qemicore_wannier::{
    bloch::{self, Bloch},
    bse::{self, BseResult, Controls, Kernel, LevelSource, Levels, Screening},
    crpa, gw, head, polarisation,
};

const HARTREE_EV: f64 = 27.211_386_245_988; // CODATA 2018

/// Mesh points of the 2³ mesh of the fcc cell: Γ, L and X.
const GAMMA: usize = 0;
const L_POINT: usize = 1;
const X_POINT: usize = 3;

struct Silicon {
    ground: Ground,
    /// Eleven bands on the 2³ mesh.
    bloch: Bloch,
    /// Nine bands at Γ alone, for the full problem.
    gamma: Bloch,
}

fn silicon() -> &'static Silicon {
    static CASE: OnceLock<Silicon> = OnceLock::new();
    CASE.get_or_init(|| {
        let ctx = Ctx::new();
        let crystal = Crystal::new(
            &ctx,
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
        let ground = scf::run(&ctx, &crystal, &Pbe, &settings).unwrap();
        assert!(ground.converged);
        let states = |mesh: [usize; 3], bands: usize| {
            bloch::run(
                &ctx,
                &ground,
                &bloch::Controls {
                    mesh,
                    bands,
                    davidson: None,
                },
            )
            .unwrap()
        };
        let bloch = states([2; 3], 11);
        let gamma = states([1; 3], 9);
        Silicon {
            ground,
            bloch,
            gamma,
        }
    })
}

/// Singlets over the four valence and four conduction bands (the smallest
/// window that cuts no multiplet on the 2³ mesh), ten polarisation bands,
/// 2 Ha.
fn silicon_controls() -> Controls {
    Controls::new([2; 3], (4, 4), 10, 2.0)
}

/// The same at Γ alone, with the polarisation of the window's eight bands.
fn gamma_controls() -> Controls {
    let mut controls = Controls::new([1; 3], (4, 4), 8, 2.0);
    controls.kernel_cutoff = Some(2.0);
    controls
}

fn print(label: &str, result: &BseResult) {
    println!(
        "{label}: {:?}, TDA {}, {} transitions, {:?}; QP gap {:.4} eV (KS {:.4}), binding {:.4} eV, xi_eps {:?}, hermiticity {:.1e}, stability {:.4e}",
        result.kernel,
        result.tamm_dancoff,
        result.dimension,
        result.levels,
        result.quasiparticle_gap * HARTREE_EV,
        result.kohn_sham_gap * HARTREE_EV,
        result.binding_energy * HARTREE_EV,
        result.screened_madelung,
        result.hermiticity,
        result.stability,
    );
    for e in &result.excitons {
        println!(
            "  {:.5} eV: k {} {} -> {} ({:.3}), |d|² {:.3e} {:.3e} {:.3e}",
            e.energy * HARTREE_EV,
            e.kpoint,
            e.valence,
            e.conduction,
            e.weight,
            e.dipole[0],
            e.dipole[1],
            e.dipole[2]
        );
    }
}

/// `Σ_a |d_a|²` of an exciton.
fn brightness(dipole: [f64; 3]) -> f64 {
    dipole[0] + dipole[1] + dipole[2]
}

#[test]
fn without_a_kernel_the_spectrum_is_the_independent_transitions() {
    let ctx = Ctx::new();
    let case = silicon();
    let scissor = 0.03;
    for (bloch, mut controls) in [
        (&case.bloch, silicon_controls()),
        (&case.gamma, gamma_controls()),
    ] {
        for tamm_dancoff in [true, false] {
            if !tamm_dancoff && bloch.kpoints() > 1 {
                continue; // the full problem at Γ only: 2N Jacobi sweeps are slow in debug
            }
            controls.kernel = Kernel::Independent;
            controls.tamm_dancoff = tamm_dancoff;
            controls.states = 16 * bloch.kpoints();
            let result = bse::run_with(
                &ctx,
                &case.ground,
                bloch,
                &controls,
                Levels::Scissor(scissor),
            )
            .unwrap();
            assert_eq!(result.dimension, controls.states);
            let mut expected = Vec::new();
            for k in 0..bloch.kpoints() {
                let e = bloch.eigenvalues(k);
                for v in 0..4 {
                    for c in 4..8 {
                        expected.push((e[c] + scissor) - e[v]);
                    }
                }
            }
            expected.sort_by(f64::total_cmp);
            let mut worst: f64 = 0.0;
            for (exciton, gap) in result.excitons.iter().zip(&expected) {
                worst = worst.max((exciton.energy - gap).abs());
            }
            println!(
                "no kernel, {} mesh points, TDA {tamm_dancoff}: worst {worst:e} Ha",
                bloch.kpoints()
            );
            assert!(worst < 1e-14, "{worst:e}");
            assert!(result.binding_energy.abs() < 1e-14);
            let spectrum = result.spectrum.as_ref().unwrap();
            let top = spectrum
                .independent
                .iter()
                .flatten()
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            for (a, b) in spectrum.interacting.iter().zip(&spectrum.independent) {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-12 * top, "{x} {y}");
                }
            }
            for (x, y) in spectrum
                .static_interacting
                .iter()
                .zip(&spectrum.static_independent)
            {
                assert!((x - y).abs() < 1e-12 * y, "{x} {y}");
            }
        }
    }
}

#[test]
fn with_exchange_alone_the_static_limit_is_the_rpa_with_local_fields() {
    let ctx = Ctx::new();
    let case = silicon();
    // The RPA macroscopic tensor of the same eight bands at the same 2 Ha,
    // from the polarisation and its k·p head and wings.
    let pcontrols = polarisation::Controls {
        bands: 8,
        cutoff: 2.0,
        target: Vec::new(),
        elements: polarisation::Elements::Automatic,
    };
    let p = polarisation::run(&ctx, &case.gamma, &pcontrols).unwrap();
    let limit = head::run(
        &ctx,
        &case.gamma,
        &pcontrols,
        head::Velocities::Pseudopotential,
    )
    .unwrap();
    let macroscopic = crpa::macroscopic_dielectric(&ctx, &p.points[0], &limit).unwrap();
    let mut controls = gamma_controls();
    let mut run = |kernel: Kernel, tamm_dancoff: bool| {
        controls.kernel = kernel;
        controls.tamm_dancoff = tamm_dancoff;
        bse::run_with(&ctx, &case.ground, &case.gamma, &controls, Levels::KohnSham).unwrap()
    };
    let exchange = run(Kernel::ExchangeOnly, false);
    let independent = run(Kernel::Independent, false);
    let tamm_dancoff = run(Kernel::ExchangeOnly, true);
    let (s, i, t) = (
        exchange.spectrum.unwrap(),
        independent.spectrum.unwrap(),
        tamm_dancoff.spectrum.unwrap(),
    );
    println!(
        "eps_M: RPA with local fields {:?}, without {:?}; BSE exchange only {:?}, no kernel {:?}; exchange only under Tamm-Dancoff {:?}",
        macroscopic.tensor,
        macroscopic.without_local_fields,
        s.static_interacting,
        i.static_interacting,
        t.static_interacting
    );
    for a in 0..3 {
        let with = macroscopic.tensor[a][a];
        let without = macroscopic.without_local_fields[a][a];
        assert!((s.static_interacting[a] - with).abs() < 1e-9 * with);
        assert!((i.static_interacting[a] - without).abs() < 1e-9 * without);
        assert!((s.static_independent[a] - without).abs() < 1e-9 * without);
        // Local fields lower ε_M; Tamm–Dancoff does not give the RPA.
        assert!(with < without);
        assert!((t.static_interacting[a] - with).abs() > 1e-4 * with);
    }
}

#[test]
fn the_hamiltonian_is_hermitian_and_positive_and_tamm_dancoff_lies_above() {
    let ctx = Ctx::new();
    let case = silicon();
    let mesh = bse::run_with(
        &ctx,
        &case.ground,
        &case.bloch,
        &silicon_controls(),
        Levels::KohnSham,
    )
    .unwrap();
    print("silicon 2^3, Kohn-Sham levels", &mesh);
    assert!(mesh.hermiticity < 1e-12, "{:e}", mesh.hermiticity);
    assert!(mesh.stability > 0.0);
    let mut controls = gamma_controls();
    let tamm_dancoff =
        bse::run_with(&ctx, &case.ground, &case.gamma, &controls, Levels::KohnSham).unwrap();
    controls.tamm_dancoff = false;
    let full = bse::run_with(&ctx, &case.ground, &case.gamma, &controls, Levels::KohnSham).unwrap();
    print("silicon at Gamma, Tamm-Dancoff", &tamm_dancoff);
    print("silicon at Gamma, full", &full);
    for result in [&tamm_dancoff, &full] {
        assert!(result.hermiticity < 1e-12, "{:e}", result.hermiticity);
        assert!(result.stability > 0.0);
    }
    for (a, b) in tamm_dancoff.excitons.iter().zip(&full.excitons) {
        assert!(a.energy >= b.energy - 1e-12, "{} {}", a.energy, b.energy);
    }
}

#[test]
fn silicon_excitons_bind_weakly_and_red_shift_the_absorption_onset() {
    let ctx = Ctx::new();
    let case = silicon();
    let mut gw_controls = gw::Controls::new([2; 3], 10, 2.0);
    gw_controls.states = gw::States::Edges(vec![GAMMA, L_POINT, X_POINT]);
    let edges = gw::run_with(&ctx, &case.ground, &case.bloch, &gw_controls).unwrap();
    let result = bse::run_with(
        &ctx,
        &case.ground,
        &case.bloch,
        &silicon_controls(),
        Levels::Quasiparticles(&edges),
    )
    .unwrap();
    print("silicon 2^3 on G0W0 edges", &result);
    let LevelSource::QuasiparticleShift {
        valence,
        conduction,
    } = result.levels
    else {
        panic!("{:?}", result.levels)
    };
    // G0W0 opens the gap: the window's transitions move up by the difference.
    assert!(conduction > valence);
    assert!(
        (result.quasiparticle_gap - result.kohn_sham_gap - (conduction - valence)).abs() < 1e-12
    );
    // Bound, and weakly: a fraction of an eV on this coarse mesh, whose
    // q = 0 term overbinds.
    let binding = result.binding_energy * HARTREE_EV;
    assert!(binding > 0.0 && binding < 0.6, "{binding}");
    let spectrum = result.spectrum.as_ref().unwrap();
    let onset = spectrum.onset(&spectrum.interacting, 0.05).unwrap();
    let independent_onset = spectrum.onset(&spectrum.independent, 0.05).unwrap();
    println!(
        "binding {binding:.3} eV; eps2 onset (5 % of maximum) {:.3} eV against {:.3} eV independent; static eps1 {:.2} against {:.2}",
        onset * HARTREE_EV,
        independent_onset * HARTREE_EV,
        spectrum.static_interacting[0],
        spectrum.static_independent[0]
    );
    assert!(onset < independent_onset);
    // The lowest bright exciton below the lowest transition.
    let largest = result
        .excitons
        .iter()
        .map(|e| brightness(e.dipole))
        .fold(0.0, f64::max);
    let bright = result
        .excitons
        .iter()
        .find(|e| brightness(e.dipole) > 1e-6 * largest)
        .unwrap();
    assert!(bright.energy < result.quasiparticle_gap);
    for exciton in &result.excitons {
        let kinds: Vec<TermKind> = exciton.budget.terms.iter().map(|t| t.kind).collect();
        assert_eq!(kinds, [TermKind::Method, TermKind::KPoint]);
        assert!(exciton.budget.total().0.is_nan());
        assert!(
            exciton
                .budget
                .omitted
                .iter()
                .any(|o| o.starts_with("transition space"))
        );
    }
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

/// Static-screening BSE of H₂ (1.4 Bohr) in cc-pVTZ over cc-pVTZ-RIFIT on
/// the PBE levels, Tamm–Dancoff singlets: `(ε_LUMO − ε_HOMO, Ω₁)`.
fn molecular_hydrogen() -> (f64, f64) {
    use qemicore_basis::BasisSet;
    use qemicore_corr::bse as mbse;
    use qemicore_corr::gw::Interaction;
    use qemicore_dft::contribution::XcContribution;
    use qemicore_dft::grid::GridSettings;
    use qemicore_ints::{MdEngine, df};
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_scf::ScfSettings;
    use qemicore_scf::fock::FockContribution;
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
    let auxiliary = BasisSet::build("cc-pVTZ-RIFIT", &molecule).unwrap();
    let fitted = df::fit(&ctx, &basis, &auxiliary).unwrap();
    let result = mbse::run(
        &ctx,
        Interaction::fitted(&fitted, "cc-pVTZ-RIFIT"),
        mbse::Reference {
            coefficients: &scf.coefficients,
            orbital_energies: &scf.orbital_energies,
            quasiparticle_energies: &scf.orbital_energies,
            occupied: scf.n_occupied,
            unpaired: 0,
        },
        &mbse::BseSettings {
            tamm_dancoff: true,
            states: 1,
            ..mbse::BseSettings::default()
        },
    )
    .unwrap();
    (result.quasiparticle_gap, result.excitations[0].energy)
}

#[test]
fn the_molecular_limit_binds_like_the_gaussian_bse() {
    let ctx = Ctx::new();
    let ground = hydrogen_ground(&ctx, (8.0, 6.0), Spin::Unpolarised, Occupations::Fixed);
    let bloch = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [1; 3],
            bands: 21,
            davidson: None,
        },
    )
    .unwrap();
    let mut controls = Controls::new([1; 3], (1, 19), 20, 2.0);
    controls.states = 1;
    controls.band_step = true;
    let result = bse::run_with(&ctx, &ground, &bloch, &controls, Levels::KohnSham).unwrap();
    print("H2 in an 8 Bohr box", &result);
    let (gap, lowest) = molecular_hydrogen();
    let molecular = (gap - lowest) * HARTREE_EV;
    let periodic = result.binding_energy * HARTREE_EV;
    println!(
        "H2 lowest singlet on PBE levels: cc-pVTZ gap {:.3} eV, Omega {:.3} eV, binding {molecular:.3} eV; box gap {:.3} eV, Omega {:.3} eV, binding {periodic:.3} eV (ratio {:.3})",
        gap * HARTREE_EV,
        lowest * HARTREE_EV,
        result.quasiparticle_gap * HARTREE_EV,
        result.excitons[0].energy * HARTREE_EV,
        periodic / molecular
    );
    // Both bind the HOMO -> LUMO singlet by several eV (the PBE levels in
    // place of quasiparticle energies make the binding large); the box at Γ
    // agrees with the Gaussian basis to within a few tens of percent — no
    // tighter agreement is claimed between two bases, a pseudopotential and
    // an all-electron Hamiltonian, and an 8 Bohr box.
    assert!(molecular > 3.0 && molecular < 10.0, "{molecular}");
    let ratio = periodic / molecular;
    assert!(ratio > 0.7 && ratio < 1.4, "{ratio}");
    let exciton = &result.excitons[0];
    assert_eq!((exciton.valence, exciton.conduction), (0, 1));
    let kinds: Vec<TermKind> = exciton.budget.terms.iter().map(|t| t.kind).collect();
    assert_eq!(kinds, [TermKind::Method, TermKind::KPoint, TermKind::Basis]);
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let case = silicon();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                bse::run_with(
                    &Ctx::new(),
                    &case.ground,
                    &case.bloch,
                    &silicon_controls(),
                    Levels::Scissor(0.02),
                )
                .unwrap()
            })
    };
    let (one, three) = (run(1), run(3));
    for (a, b) in one.excitons.iter().zip(&three.excitons) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits());
        assert_eq!(a.dipole.map(f64::to_bits), b.dipole.map(f64::to_bits));
    }
    let (a, b) = (one.spectrum.unwrap(), three.spectrum.unwrap());
    for (x, y) in a.interacting.iter().zip(&b.interacting) {
        assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits));
    }
    assert_eq!(
        a.static_interacting.map(f64::to_bits),
        b.static_interacting.map(f64::to_bits)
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
    let run = |controls: &Controls| {
        bse::run_with(&ctx, &case.ground, &case.bloch, controls, Levels::KohnSham).unwrap_err()
    };
    let mut controls = silicon_controls();
    controls.screening = Screening::Dynamical;
    assert!(unsupported(&run(&controls)).contains("dynamically screened"));
    let mut controls = silicon_controls();
    controls.momentum = 1;
    assert!(unsupported(&run(&controls)).contains("finite-momentum"));
    let mut controls = silicon_controls();
    controls.valence = 2;
    assert!(unsupported(&run(&controls)).contains("splits a degenerate multiplet"));
    let mut controls = silicon_controls();
    controls.bands = 9;
    assert!(unsupported(&run(&controls)).contains("splits a degenerate multiplet"));
    let mut controls = silicon_controls();
    controls.kernel_cutoff = Some(1.0);
    assert!(matches!(run(&controls), QError::InvalidInput { .. }));
    let mut controls = silicon_controls();
    controls.valence = 5;
    assert!(matches!(run(&controls), QError::InvalidInput { .. }));
    let mut controls = silicon_controls();
    controls.states = 129;
    assert!(matches!(run(&controls), QError::InvalidInput { .. }));
    let error = bse::run_with(
        &ctx,
        &case.ground,
        &case.bloch,
        &silicon_controls(),
        Levels::Scissor(-1.0),
    )
    .unwrap_err();
    assert!(matches!(error, QError::InvalidInput { .. }));
    // Triplets are dark: no spectrum, and a warning says why.
    let mut controls = silicon_controls();
    controls.kernel = Kernel::Triplet;
    let triplet =
        bse::run_with(&ctx, &case.ground, &case.bloch, &controls, Levels::KohnSham).unwrap();
    assert!(triplet.spectrum.is_none() && !triplet.warnings.is_empty());

    // A smeared (metallic) and a spin-polarised ground state, both refused
    // before any state is computed.
    let controls = Controls::new([1, 1, 1], (1, 1), 4, 2.0);
    let smeared = hydrogen_ground(
        &ctx,
        (6.0, 3.0),
        Spin::Unpolarised,
        Occupations::FermiDirac { width: 0.01 },
    );
    let error = bse::run(&ctx, &smeared, &controls, Levels::KohnSham).unwrap_err();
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
    let error = bse::run(&ctx, &polarised, &controls, Levels::KohnSham).unwrap_err();
    assert!(unsupported(&error).contains("spin-polarised"));
}
