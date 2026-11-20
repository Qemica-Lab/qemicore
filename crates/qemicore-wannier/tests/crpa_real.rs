//! Static constrained RPA on first-principles states, at cutoffs and meshes
//! a test can afford: a half-filled hydrogen chain (a metallic target band in
//! an otherwise gapped spectrum), a dimerised chain (an insulator whose two
//! bands are the target, so that bare, constrained and full RPA all exist),
//! and the valence bands of silicon (a full target: constrained RPA is RPA).
//!
//! Nothing here is converged, and the numbers printed are not literature
//! values. What is asserted is what must hold at any setting — the
//! orderings, the monotone band sequence, the labels — and the measured
//! convergence is printed with the warnings the result carries.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, Site};
use qemicore_pw::{
    occupations::Occupations,
    scf::{self, Settings},
};
use qemicore_wannier::{
    bloch,
    crpa::{self, Screened, Screening},
    frequency,
    head::{self, Velocities},
    interactions::{self, Kind, Rung},
    interpolate, mlwf,
    model::{self, Basis, Inputs, Subspace},
    overlaps::{self, Trial},
    polarisation::{self, Elements},
    spectral,
};

fn hydrogen(z: f64) -> Site {
    Site {
        z: 1,
        fractional: [z, 0.0, 0.0],
    }
}

fn listed(sequence: &[Rung], cutoffs: bool) -> String {
    sequence
        .iter()
        .map(|rung| {
            if cutoffs {
                format!(
                    "{} Ha ({} plane waves): {:.5}",
                    rung.cutoff, rung.largest_matrix, rung.onsite[0]
                )
            } else {
                format!("{} bands: {:.5}", rung.bands, rung.onsite[0])
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// What holds for every screened result: the bare part is the bare module's,
/// the on-site elements are positive and below the bare ones, and they do
/// not rise along the band sequence.
fn common_checks(screened: &Screened, count: usize) {
    let (v, bare) = (&screened.interactions, &screened.bare);
    assert_eq!(bare.kind, Kind::Bare);
    let record = v.screening.as_ref().unwrap();
    assert!(record.smallest_pivot >= 1.0 - 1e-10);
    for i in 0..count {
        let (u, unscreened) = (v.density[i * count + i], bare.density[i * count + i]);
        assert!(0.0 < u && u < unscreened, "{u} {unscreened}");
        let bands: Vec<f64> = record.band_sequence.iter().map(|r| r.onsite[i]).collect();
        assert!(bands[0] >= bands[1] && bands[1] >= bands[2], "{bands:?}");
        assert_eq!(bands[2], u);
        assert_eq!(record.cutoff_sequence[2].onsite[i], u);
    }
    assert!(v.imaginary < 1e-9);
}

#[test]
fn a_half_filled_hydrogen_chain_gets_a_screened_u_with_its_measured_convergence() {
    let ctx = Ctx::new();
    let spacing = 3.5;
    let chain = Crystal::new(
        &ctx,
        common::lattice([[spacing, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]),
        [true; 3],
        vec![hydrogen(0.0)],
    )
    .unwrap();
    let mut settings = Settings::new(Energy::hartree(8.0), [8, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.occupations = Occupations::Gaussian { width: 0.02 };
    let ground = scf::run(&ctx, &chain, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    let bloch = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [8, 1, 1],
            bands: 12,
            davidson: None,
        },
    )
    .unwrap();
    // The target band is metallic — half filled — and the rest is empty.
    let fillings: Vec<f64> = (0..8).map(|k| bloch.occupations(k)[0]).collect();
    assert!(fillings.iter().any(|f| (f - 0.5).abs() < 0.01));
    assert!((0..8).all(|k| bloch.occupations(k)[1] < 1e-8));
    let overlaps = overlaps::run(&ctx, &bloch, 0..1, &[Trial::atomic(0, 0, 0)]).unwrap();
    let wannier = mlwf::run(&ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap();
    assert!(wannier.converged);

    let controls = crpa::Controls {
        screening: Screening::Constrained,
        bands: 12,
        cutoff: 3.0,
        band_step: 3,
        cutoff_step: 1.0,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 1,
            exchange: false,
        },
    };
    let screened = crpa::run(&ctx, &bloch, &wannier, &controls).unwrap();
    common_checks(&screened, 1);
    let (v, bare) = (&screened.interactions, &screened.bare);
    assert_eq!(
        *bare,
        interactions::run(&ctx, &bloch, &wannier, &controls.interactions).unwrap()
    );
    let record = v.screening.as_ref().unwrap();
    assert_eq!(v.kind, Kind::CrpaStatic);
    assert_eq!(record.target, vec![0]);
    assert_eq!(
        (record.bands, record.cutoff, record.mesh),
        (12, 3.0, [8, 1, 1])
    );
    // The intraband transitions of the half-filled band are what is removed.
    assert!(record.removed_transitions > 0 && !record.equals_rpa);
    let (u_bare, u) = (bare.density[0], v.density[0]);
    // The bare value is the one the bare module has always given here.
    assert!((u_bare - 0.598).abs() < 0.002, "{u_bare}");
    assert!(u_bare - u > 0.02 && u_bare - u < 0.2);
    let (v_bare, v_screened) = (bare.intersite[0].values[0], v.intersite[0].values[0]);
    assert!(0.0 < v_screened && v_screened < v_bare && v_screened < u);
    // The cutoff sequence falls, by less at the second step, and its last
    // step is a few mHa; the band sequence falls (it must) but not smoothly:
    // the empty bands of a chain in vacuum arrive in groups.
    let cut: Vec<f64> = record.cutoff_sequence.iter().map(|r| r.onsite[0]).collect();
    assert!(cut[0] > cut[1] && cut[1] > cut[2]);
    assert!(cut[1] - cut[2] < cut[0] - cut[1] && cut[1] - cut[2] < 0.01);
    let band: Vec<f64> = record.band_sequence.iter().map(|r| r.onsite[0]).collect();
    let grows = band[1] - band[2] > band[0] - band[1];
    assert_eq!(
        record
            .warnings
            .iter()
            .any(|w| w.contains("band sequence") && w.contains("grow")),
        grows
    );
    let head = record.head.unwrap();
    assert_eq!(head.points, 2);
    assert!(head.inverse_dielectric > 0.9 && head.inverse_dielectric < 1.0);
    // The Q = 0 term is screened by the k·p limit of the constrained
    // polarisation, nonlocal velocity included: no excess is left to
    // estimate, and the mesh, which samples only wavevectors along the
    // chain, cannot resolve the response across it — which the spread says.
    let limit = record.long_wavelength.unwrap();
    assert_eq!(head.excess, 0.0);
    assert_eq!(
        limit.velocities,
        qemicore_wannier::head::Velocities::Pseudopotential
    );
    assert!(limit.macroscopic.principal[0] >= 1.0);
    assert!((limit.madelung - limit.shift - bare.madelung).abs() < 1e-15);
    assert!(limit.spread.unwrap() > 0.0);
    println!(
        "H chain, 8 points, 8 Ha, 12 bands, E_eps = 3 Ha: U bare {u_bare:.5}, cRPA {u:.5} Ha; V1 bare {v_bare:.5}, cRPA {v_screened:.5} Ha\n\
         \x20  band sequence: {}\n\x20  cutoff sequence: {}\n\
         \x20  head of the inverse dielectric matrix at |q| = {:.4} Bohr⁻¹: {:.5}; limit q → 0: principal values {:.4?} ({:.4?} without local fields); Madelung constant {:.5} Ha, screened {:.5} Ha, spread {:.2e} Ha\n\
         \x20  warnings: {:?}",
        listed(&record.band_sequence, false),
        listed(&record.cutoff_sequence, true),
        head.wavevector,
        head.inverse_dielectric,
        limit.macroscopic.principal,
        limit.macroscopic.principal_without_local_fields,
        bare.madelung,
        limit.madelung,
        limit.spread.unwrap(),
        record.warnings
    );

    // The full RPA of the chain is the response of a metal that conducts
    // along its axis only, whose static limit q → 0 is not computed: refused
    // by name, before anything is summed.
    let refused = crpa::run(
        &ctx,
        &bloch,
        &wannier,
        &crpa::Controls {
            screening: Screening::Full,
            ..controls
        },
    )
    .unwrap_err();
    assert!(
        matches!(&refused, QError::Unsupported { what, .. } if what.starts_with(crpa::METAL_LIMIT) && what.contains("fewer than three directions")),
        "{refused:?}"
    );

    // U(iω) on the same states, the Q = 0 term screened by the limit q → 0
    // at each frequency. Twelve bands cut a degenerate pair of the vacuum
    // states at k = 3/8 (bands 11 and 12): the states kept at k and −k
    // differ, the odd part of the polarisation is 3e-5 of its halves, and
    // the run is refused by name. Ten complete
    // every multiplet; then the static point is the static screen with that
    // limit, bit for bit, U rises toward the bare value, and the odd part —
    // the eigensolver's departure from time-reversal symmetry — is tiny.
    let at = |bands: usize| frequency::Controls {
        screening: Screening::Constrained,
        bands,
        cutoff: 3.0,
        frequencies: vec![0.0, 0.5],
        elements: Elements::Automatic,
        interactions: controls.interactions,
    };
    let split = frequency::run(&ctx, &bloch, &wannier, &at(12)).unwrap_err();
    assert!(
        matches!(&split, QError::Unsupported { what, .. } if what.contains("without time-reversal symmetry")),
        "{split:?}"
    );
    let dynamic = frequency::run(&ctx, &bloch, &wannier, &at(10)).unwrap();
    let sum = polarisation::Controls {
        bands: 10,
        cutoff: 3.0,
        target: vec![0],
        elements: Elements::Automatic,
    };
    let reference = crpa::screen_with_limit(
        &ctx,
        &bloch,
        &wannier,
        &polarisation::run(&ctx, &bloch, &sum).unwrap(),
        &head::run(&ctx, &bloch, &sum, Velocities::Pseudopotential).unwrap(),
        &controls.interactions,
    )
    .unwrap();
    let (still, moving) = (&dynamic.points[0], &dynamic.points[1]);
    assert_eq!(still.interactions.density, reference.interactions.density);
    assert_eq!(
        still.interactions.intersite,
        reference.interactions.intersite
    );
    let u_half = moving.interactions.density[0];
    assert!(still.interactions.density[0] < u_half && u_half < u_bare);
    assert!(moving.odd < 1e-7, "{}", moving.odd);
    assert!(
        moving
            .interactions
            .screening
            .as_ref()
            .unwrap()
            .long_wavelength
            .is_some()
    );
    println!(
        "   U(iω), 10 bands: {:.5} Ha at ω = 0, {u_half:.5} Ha at ω = 0.5 Ha; odd part {:.1e}; discarded imaginary part {:.1e} Ha",
        still.interactions.density[0], moving.odd, dynamic.analytic.imaginary
    );

    // The one-band model with the screened U and its measured terms.
    let tb = interpolate::run(&ctx, &bloch, &wannier).unwrap();
    let subspace = Subspace::Isolated(0..1);
    let downfolded = model::run(
        &ctx,
        &Inputs {
            bloch: &bloch,
            wannier: &wannier,
            tight_binding: &tb,
            interactions: Some(v),
            subspace: &subspace,
            reference: None,
            coarser: None,
        },
    )
    .unwrap();
    assert_eq!(downfolded.hubbard.u.as_ref().unwrap()[0], u);
    assert_eq!(downfolded.warnings, record.warnings);
    let term = |name: &str| downfolded.error(name).unwrap();
    assert_eq!(term("screening.effect").value, Some(u_bare - u));
    assert_eq!(term("screening.bands").value, Some(band[1] - band[2]));
    assert_eq!(term("screening.cutoff").value, Some(cut[1] - cut[2]));
    for name in ["screening.effect", "screening.bands", "screening.cutoff"] {
        assert_eq!(term(name).basis, Basis::Measured);
    }
    assert_eq!(term("screening.head").basis, Basis::Heuristic);
    assert_eq!(term("screening.head").value, limit.spread);
    assert!(term("screening.model").value.is_none());
    println!(
        "   model terms: screening.effect {:.5} Ha, screening.bands {:.2e} Ha, screening.cutoff {:.2e} Ha (Measured); screening.head {:.2e} Ha (Heuristic)",
        u_bare - u,
        band[1] - band[2],
        cut[1] - cut[2],
        limit.spread.unwrap()
    );
}

#[test]
fn a_metallic_hydrogen_chain_at_complex_frequencies_with_its_drude_limit() {
    let ctx = Ctx::new();
    let spacing = 3.5;
    let chain = Crystal::new(
        &ctx,
        common::lattice([[spacing, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]),
        [true; 3],
        vec![hydrogen(0.0)],
    )
    .unwrap();
    let mut settings = Settings::new(Energy::hartree(8.0), [8, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.occupations = Occupations::Gaussian { width: 0.02 };
    let ground = scf::run(&ctx, &chain, &Pbe, &settings).unwrap();
    let bloch = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [8, 1, 1],
            bands: 10,
            davidson: None,
        },
    )
    .unwrap();
    let overlaps = overlaps::run(&ctx, &bloch, 0..1, &[Trial::atomic(0, 0, 0)]).unwrap();
    let wannier = mlwf::run(&ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap();
    let controls =
        |screening: Screening, axis: spectral::Axis, frequencies: &[f64]| spectral::Controls {
            screening,
            bands: 10,
            cutoff: 3.0,
            axis,
            frequencies: frequencies.to_vec(),
            velocities: Some(Velocities::Pseudopotential),
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 1,
                exchange: false,
            },
        };
    // The full RPA of the metal on the imaginary axis: the Drude head
    // 1 + Ω²/ω² along the chain, a real tensor screened exactly.
    let full = spectral::run(
        &ctx,
        &bloch,
        &wannier,
        &controls(Screening::Full, spectral::Axis::Imaginary, &[0.5, 2.0]),
    )
    .unwrap();
    let drude = full.drude.as_ref().unwrap();
    assert!(drude.states > 0);
    // It conducts along the chain only.
    assert!(drude.plasma[0][0] > 1e-3);
    assert!(drude.plasma[1][1].abs() < 1e-9 * drude.plasma[0][0]);
    assert!(drude.plasma[2][2].abs() < 1e-9 * drude.plasma[0][0]);
    for point in &full.points {
        assert_eq!(point.dielectric.treatment, spectral::Treatment::RealTensor);
        let tensor = point.dielectric.tensor.unwrap();
        let drude_part = drude.plasma[0][0] / (point.frequency * point.frequency);
        assert!(tensor[0][0].re > drude_part && tensor[1][1].re >= 1.0);
        assert!(point.odd < 1e-6, "{}", point.odd);
    }
    println!(
        "metallic H chain, full RPA at iω: Ω² = {:.5e} Ha² along the chain (ω_p = {:.4} Ha), U = {:.5} and {:.5} Ha at ω = 0.5 and 2 Ha (bare {:.5}); ε_xx = {:.4} and {:.4}; Madelung constant {:.5}, screened {:.5} and {:.5} Ha",
        drude.plasma[0][0],
        drude.plasma[0][0].sqrt(),
        full.points[0].interactions.density[0],
        full.points[1].interactions.density[0],
        full.bare.density[0],
        full.points[0].dielectric.tensor.unwrap()[0][0].re,
        full.points[1].dielectric.tensor.unwrap()[0][0].re,
        full.bare.madelung,
        full.points[0].dielectric.madelung.re,
        full.points[1].dielectric.madelung.re,
    );
    // On the real axis the chain's Q = 0 term is refused by name: at ω = 0
    // the metal conducts in one direction, at ω > 0 the tensor is
    // anisotropic and complex.
    for (frequency, name) in [
        (0.0, "conducts in fewer than three directions"),
        (0.5, "anisotropic complex macroscopic tensor"),
    ] {
        let refused = spectral::run(
            &ctx,
            &bloch,
            &wannier,
            &controls(
                Screening::Full,
                spectral::Axis::Real { broadening: 0.05 },
                &[frequency],
            ),
        )
        .unwrap_err();
        assert!(
            matches!(&refused, QError::Unsupported { what, .. } if what.contains(name)),
            "{refused:?}"
        );
    }
    // Constrained RPA removes the metallic band's transitions, Fermi surface
    // included: no Drude term. On the imaginary axis it equals the module for
    // time-reversal-symmetric states to the eigensolver's odd part, and the
    // real axis at ω = 0 tends to it as η → 0.
    let constrained = spectral::run(
        &ctx,
        &bloch,
        &wannier,
        &controls(
            Screening::Constrained,
            spectral::Axis::Imaginary,
            &[0.0, 0.5],
        ),
    )
    .unwrap();
    assert_eq!(constrained.drude.as_ref().unwrap().states, 0);
    let reference = frequency::run(
        &ctx,
        &bloch,
        &wannier,
        &frequency::Controls {
            screening: Screening::Constrained,
            bands: 10,
            cutoff: 3.0,
            frequencies: vec![0.0, 0.5],
            elements: Elements::Automatic,
            interactions: interactions::Controls {
                shells: 1,
                exchange: false,
            },
        },
    )
    .unwrap();
    for (a, b) in constrained.points.iter().zip(&reference.points) {
        let difference = (a.interactions.density[0] - b.interactions.density[0]).abs();
        println!(
            "   cRPA at iω = {}: {:.10} Ha, frequency::run {:.10} Ha ({difference:.1e})",
            a.frequency, a.interactions.density[0], b.interactions.density[0]
        );
        assert!(difference < 1e-8, "{difference:e}");
    }
    let real = spectral::run(
        &ctx,
        &bloch,
        &wannier,
        &controls(
            Screening::Constrained,
            spectral::Axis::Real { broadening: 1e-4 },
            &[0.0],
        ),
    )
    .unwrap();
    let difference = (real.points[0].interactions.density[0]
        - reference.points[0].interactions.density[0])
        .abs();
    assert!(difference < 1e-7, "{difference:e}");
}

#[test]
fn a_dimerised_hydrogen_chain_orders_bare_constrained_and_full_rpa() {
    let ctx = Ctx::new();
    // Two atoms 2.8 Bohr apart in a cell of 7: a bonding band, full, and an
    // antibonding band, empty, with a gap at every k.
    let chain = Crystal::new(
        &ctx,
        common::lattice([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]),
        [true; 3],
        vec![hydrogen(0.0), hydrogen(0.4)],
    )
    .unwrap();
    let mut settings = Settings::new(Energy::hartree(5.0), [4, 1, 1]);
    settings.allow_low_cutoff = true;
    let ground = scf::run(&ctx, &chain, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    let bloch = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [4, 1, 1],
            bands: 10,
            davidson: None,
        },
    )
    .unwrap();
    let trials = [Trial::atomic(0, 0, 0), Trial::atomic(1, 0, 0)];
    let overlaps = overlaps::run(&ctx, &bloch, 0..2, &trials).unwrap();
    let wannier = mlwf::run(&ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap();
    assert!(wannier.converged);
    let controls = |screening: Screening| crpa::Controls {
        screening,
        bands: 10,
        cutoff: 3.0,
        band_step: 2,
        cutoff_step: 1.0,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 0,
            exchange: true,
        },
    };
    let constrained = crpa::run(&ctx, &bloch, &wannier, &controls(Screening::Constrained)).unwrap();
    let rpa = crpa::run(&ctx, &bloch, &wannier, &controls(Screening::Full)).unwrap();
    common_checks(&constrained, 2);
    common_checks(&rpa, 2);
    assert_eq!(constrained.bare, rpa.bare);
    let (record, full) = (
        constrained.interactions.screening.as_ref().unwrap(),
        rpa.interactions.screening.as_ref().unwrap(),
    );
    assert_eq!(constrained.interactions.kind, Kind::CrpaStatic);
    assert_eq!(rpa.interactions.kind, Kind::RpaStatic);
    // Bonding to antibonding at 4 × 4 pairs of mesh points is what the
    // constraint removes, and nothing else.
    assert_eq!(record.target, vec![0, 1]);
    assert_eq!(record.removed_transitions, 16);
    assert_eq!(full.kept_transitions, record.kept_transitions + 16);
    let (bare, c, r) = (
        &constrained.bare,
        &constrained.interactions,
        &rpa.interactions,
    );
    for i in [0, 3] {
        assert!(r.density[i] < c.density[i] && c.density[i] < bare.density[i]);
        // Most of the screening of this chain is the transition the model
        // keeps for itself.
        assert!(bare.density[i] - r.density[i] > 2.0 * (bare.density[i] - c.density[i]));
    }
    // The supercell of four cells along the chain is elongated and its
    // Madelung constant negative: screening the Q = 0 term by the limit
    // q → 0 raises it, by much in the RPA, whose bonding-to-antibonding
    // transition makes the response along the chain large; the result says
    // so. The constrained limit lowers it.
    let (c_limit, r_limit) = (
        record.long_wavelength.unwrap(),
        full.long_wavelength.unwrap(),
    );
    assert!(bare.madelung < 0.0);
    assert!(r_limit.shift > 0.1 && c_limit.shift < 0.0);
    assert!(r_limit.macroscopic.principal[2] > c_limit.macroscopic.principal[2]);
    assert!(
        full.warnings
            .iter()
            .any(|w| w.contains("Madelung constant of this supercell is negative"))
    );
    // The two atoms are images of each other under inversion.
    assert!(
        (c.density[0] - c.density[3]).abs() < 1e-4 && (r.density[0] - r.density[3]).abs() < 1e-4
    );
    assert!(
        0.0 <= r.exchange[1] && r.exchange[1] <= c.exchange[1] && c.exchange[1] <= bare.exchange[1]
    );
    // Every setting of both sequences keeps the ordering.
    for (a, b) in record
        .band_sequence
        .iter()
        .chain(&record.cutoff_sequence)
        .zip(full.band_sequence.iter().chain(&full.cutoff_sequence))
    {
        assert_eq!((a.bands, a.cutoff), (b.bands, b.cutoff));
        assert!(b.onsite[0] < a.onsite[0] && a.onsite[0] < bare.density[0]);
    }
    println!(
        "dimerised H chain, 4 points, 5 Ha, 10 bands, E_eps = 3 Ha: U bare {:.5}, cRPA {:.5}, RPA {:.5} Ha; U' {:.5}, {:.5}, {:.5}; J {:.5}, {:.5}, {:.5}\n\
         \x20  cRPA band sequence: {}\n\x20  cRPA cutoff sequence: {}\n\x20  RPA band sequence: {}\n\x20  RPA cutoff sequence: {}\n\
         \x20  head at |q| = {:.4} Bohr⁻¹: cRPA {:.4}, RPA {:.4}; Madelung constant {:.5} Ha\n\x20  warnings: cRPA {:?}, RPA {:?}",
        bare.density[0],
        c.density[0],
        r.density[0],
        bare.density[1],
        c.density[1],
        r.density[1],
        bare.exchange[1],
        c.exchange[1],
        r.exchange[1],
        listed(&record.band_sequence, false),
        listed(&record.cutoff_sequence, true),
        listed(&full.band_sequence, false),
        listed(&full.cutoff_sequence, true),
        record.head.unwrap().wavevector,
        record.head.unwrap().inverse_dielectric,
        full.head.unwrap().inverse_dielectric,
        bare.madelung,
        record.warnings,
        full.warnings
    );
    println!(
        "   limit q → 0: cRPA principal values {:.4?}, ξ_ε {:.5}, shift {:+.5} Ha; RPA principal values {:.4?}, ξ_ε {:.5}, shift {:+.5} Ha",
        c_limit.macroscopic.principal,
        c_limit.madelung,
        c_limit.shift,
        r_limit.macroscopic.principal,
        r_limit.madelung,
        r_limit.shift
    );
}

#[test]
fn silicon_valence_bands_are_a_full_target_so_constrained_rpa_is_the_rpa() {
    let ctx = Ctx::new();
    let silicon = Crystal::new(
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
    let mut settings = Settings::new(Energy::hartree(5.0), [2, 2, 2]);
    settings.allow_low_cutoff = true;
    let ground = scf::run(&ctx, &silicon, &Pbe, &settings).unwrap();
    assert!(ground.converged);
    let bloch = bloch::run(
        &ctx,
        &ground,
        &bloch::Controls {
            mesh: [2; 3],
            bands: 12,
            davidson: None,
        },
    )
    .unwrap();
    let midpoints = [
        [0.125, 0.125, 0.125],
        [-0.375, 0.125, 0.125],
        [0.125, -0.375, 0.125],
        [0.125, 0.125, -0.375],
    ];
    let trials: Vec<Trial> = midpoints
        .iter()
        .map(|c| Trial::gaussian(*c, 0, 0, 1.5))
        .collect();
    let overlaps = overlaps::run(&ctx, &bloch, 0..4, &trials).unwrap();
    let wannier = mlwf::run(&ctx, &bloch, &overlaps, &mlwf::Controls::default()).unwrap();
    assert!(wannier.converged);
    let controls = |screening: Screening| crpa::Controls {
        screening,
        bands: 12,
        cutoff: 3.0,
        band_step: 2,
        cutoff_step: 1.0,
        elements: Elements::Automatic,
        interactions: interactions::Controls {
            shells: 0,
            exchange: true,
        },
    };
    let constrained = crpa::run(&ctx, &bloch, &wannier, &controls(Screening::Constrained)).unwrap();
    let rpa = crpa::run(&ctx, &bloch, &wannier, &controls(Screening::Full)).unwrap();
    common_checks(&constrained, 4);
    let (v, bare) = (&constrained.interactions, &constrained.bare);
    let record = v.screening.as_ref().unwrap();
    // Four full bands: no transition inside the target, nothing removed, and
    // the constrained interaction is the RPA one to the bit — labelled so.
    assert_eq!(record.target, vec![0, 1, 2, 3]);
    assert_eq!(record.removed_transitions, 0);
    assert!(record.equals_rpa);
    assert_eq!(v.kind, Kind::CrpaStatic);
    assert_eq!(v.density, rpa.interactions.density);
    assert_eq!(v.exchange, rpa.interactions.exchange);
    // The bare value is the bare module's on this mesh.
    assert!((bare.density[0] - 0.496).abs() < 0.001);
    for a in 0..4 {
        // Equivalent functions; a band count that cuts a degenerate multiplet
        // leaves them unequal in the fourth digit.
        assert!((v.density[5 * a] - v.density[0]).abs() < 2e-3);
        for b in 0..4 {
            assert!((v.density[4 * a + b] - v.density[4 * b + a]).abs() < 1e-10);
            if a != b {
                // J is a quadratic form: screened below bare, and not negative.
                assert!(
                    0.0 <= v.exchange[4 * a + b]
                        && v.exchange[4 * a + b] <= bare.exchange[4 * a + b]
                );
                assert!(v.density[4 * a + b] < bare.density[4 * a + b]);
            }
        }
    }
    // The dielectric function at the shortest wavevectors of the mesh, with
    // and without local fields. Local fields can only lower it.
    let p = polarisation::run(
        &ctx,
        &bloch,
        &polarisation::Controls {
            bands: 12,
            cutoff: 3.0,
            target: Vec::new(),
            elements: Elements::Automatic,
        },
    )
    .unwrap();
    let head = record.head.unwrap();
    assert_eq!(head.points, 4);
    let mut shortest = Vec::new();
    for point in &p.points[1..] {
        if (point.squares[0].sqrt() - head.wavevector).abs() < 1e-9 {
            let with = crpa::dielectric_function(&ctx, point).unwrap();
            let without =
                1.0 - 4.0 * std::f64::consts::PI / point.squares[0] * point.matrix.get(0, 0).re;
            assert!(with <= without + 1e-12);
            shortest.push((with, without));
        }
    }
    assert_eq!(shortest.len(), 4);
    let (with, without) = shortest[0];
    assert!((1.0 / with - head.inverse_dielectric).abs() < 1e-5);
    // A wide bracket, stated: above the vacuum's 1 by a clear margin, below
    // the q → 0 constant, which ε(q) approaches from below.
    assert!(with > 2.0 && with < 13.0, "{with}");
    // The same polarisation with the Q = 0 term left bare — the earlier
    // treatment, an upper estimate — and screened by the k·p limit, which
    // is what the method returns.
    let settings = controls(Screening::Full).interactions;
    let unscreened = crpa::screen(&ctx, &bloch, &wannier, &p, &settings).unwrap();
    let limit = qemicore_wannier::head::run(
        &ctx,
        &bloch,
        &polarisation::Controls {
            bands: 12,
            cutoff: 3.0,
            target: Vec::new(),
            elements: Elements::Automatic,
        },
        qemicore_wannier::head::Velocities::Pseudopotential,
    )
    .unwrap();
    let screened = crpa::screen_with_limit(&ctx, &bloch, &wannier, &p, &limit, &settings).unwrap();
    // Equal to rounding: the method sums its polarisation and limit by
    // stages of band counts.
    for (a, b) in screened
        .interactions
        .density
        .iter()
        .chain(&screened.interactions.exchange)
        .zip(v.density.iter().chain(&v.exchange))
    {
        assert!((a - b).abs() < 1e-12, "{a} {b}");
    }
    let u_upper = unscreened.interactions.density[0];
    assert!((u_upper - 0.3513).abs() < 2e-4, "{u_upper}");
    let excess = unscreened
        .interactions
        .screening
        .as_ref()
        .unwrap()
        .head
        .unwrap()
        .excess;
    assert!(excess > 0.5 * (bare.density[0] - u_upper));
    let long = record.long_wavelength.unwrap();
    let tensor = long.macroscopic;
    // Cubic: isotropic, local fields lower it, and on this 2³ Γ-centred
    // mesh it is far above the converged constant (about 12 to 14): the
    // small direct gap at Γ carries an eighth of the weight.
    assert!((tensor.principal[2] - tensor.principal[0]).abs() < 1e-6 * tensor.principal[0]);
    assert!(tensor.principal[0] < tensor.principal_without_local_fields[0]);
    assert!(tensor.principal[0] > 20.0 && tensor.principal[0] < 60.0);
    assert!((long.madelung - bare.madelung / tensor.principal[0]).abs() < 1e-6 * bare.madelung);
    assert!(v.density[0] < u_upper - 0.5 * excess);
    // The mesh does not resolve the screening near q = 0, and says so.
    assert!(long.spread.unwrap() > 0.1 * (bare.density[0] - v.density[0]));
    assert!(
        record
            .warnings
            .iter()
            .any(|w| w.contains("the mesh does not resolve how the screening varies"))
    );
    println!(
        "Si valence, 2³ mesh, 5 Ha, 12 bands, E_eps = 3 Ha (cRPA = RPA: the target is full): U bare {:.5}, screened {:.5} Ha; U' {:.5}, {:.5}; J {:.5}, {:.5}\n\
         \x20  band sequence: {}\n\x20  cutoff sequence: {}\n\
         \x20  dielectric function at |q| = {:.4} Bohr⁻¹: {with:.3} with local fields, {without:.3} without. Quoted, not asserted: the RPA constant of silicon from LDA bands is 13.99 without and 12.58 with local fields (J. Yan, J. J. Mortensen, K. W. Jacobsen and K. S. Thygesen, Phys. Rev. B 83, 245122 (2011), Table I: 12³ Monkhorst-Pack mesh, 60 empty bands); the value here is at a finite wavevector, 12 bands and 8 k points, and is not that constant.\n\
         \x20  Madelung constant {:.5} Ha; Q = 0 term left bare (earlier treatment): U {u_upper:.5} Ha with estimate {excess:.4} Ha\n\
         \x20  limit q → 0 (k·p, nonlocal velocity): ε_M {:.3} with local fields, {:.3} without; ξ_ε {:.6} Ha, shift {:+.5} Ha, spread {:.4} Ha\n\x20  warnings: {:?}",
        bare.density[0],
        v.density[0],
        bare.density[1],
        v.density[1],
        bare.exchange[1],
        v.exchange[1],
        listed(&record.band_sequence, false),
        listed(&record.cutoff_sequence, true),
        head.wavevector,
        bare.madelung,
        tensor.principal[0],
        tensor.principal_without_local_fields[0],
        long.madelung,
        long.shift,
        long.spread.unwrap(),
        record.warnings
    );
}
