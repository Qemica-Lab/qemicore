//! Public paired LANL2DZ construction reproduces the retained independent fixture.
//! This is registration/numerical parity, not a new physical-accuracy certificate.
#[path = "../../qemicore-ints/tests/fixtures/lanl2dz.rs"]
mod fixture;

use qemicore_basis::{ecp::SemilocalEcp, ecp_library};
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::Point;
use qemicore_scf::{
    model,
    model::extended::{self, gradient},
    rohf::Convention,
};

const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};

fn settings() -> extended::Settings {
    extended::Settings {
        envelope: ENVELOPE,
        scf: model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..model::Settings::default()
        },
    }
}

fn sites(models: &[SemilocalEcp]) -> Vec<Site<'_>> {
    models
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

#[test]
fn registered_tables_match_every_independently_retained_fixture_coefficient() {
    assert_eq!(ecp_library::license(), fixture::NOTICE);
    assert!(fixture::PROVENANCE.contains(ecp_library::entries()[0].upstream_revision));
    let ctx = Ctx::new();
    for shift in [Point::bohr(0., 0., 0.), Point::bohr(1., -2., 0.5)] {
        let (mol, basis) = fixture::molecule(4.5, shift);
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        assert_eq!(pair.basis().shells, basis.shells);
        assert_eq!(
            pair.potentials(),
            [fixture::potential(11), fixture::potential(17)]
        );
        assert_eq!(pair.occupation().total(), 8);
        assert_eq!(pair.molecule().n_electrons().unwrap(), 28);
    }
    for z in [11, 17] {
        let (mol, basis) = fixture::atom(z);
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        assert_eq!(pair.basis().shells, basis.shells);
        assert_eq!(pair.potentials(), [fixture::potential(z)]);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn paired_nacl_rhf_and_stationary_derivative_preserve_fixture_bits() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(11), fixture::potential(17)];
    let reference = extended::run_rhf(&ctx, &mol, &basis, &sites(&models), settings()).unwrap();
    let quote = ecp_library::workspace_bytes(&ctx, "LANL2DZ", mol.len()).unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let actual = extended::run_rhf(
        &ctx,
        pair.molecule(),
        pair.basis(),
        &sites(pair.potentials()),
        settings(),
    )
    .unwrap();
    assert_eq!(
        actual.result.scf.energy_total.to_bits(),
        reference.result.scf.energy_total.to_bits()
    );
    assert_eq!(
        actual.result.scf.density.as_slice(),
        reference.result.scf.density.as_slice()
    );
    assert_eq!(
        actual.result.model.refinement,
        reference.result.model.refinement
    );
    assert_eq!(
        actual.result.model.hamiltonian.occupation,
        pair.occupation()
    );
    assert_eq!(actual.result.model.hamiltonian.effective_charges, [1, 7]);
    assert_eq!(ctx.memory().used(), quote);
    let control = gradient::Settings {
        envelope: ENVELOPE,
        ..gradient::Settings::default()
    };
    let seed = [[0.; 3], [0., 0., 1.]];
    let expected =
        gradient::rhf_directional(&ctx, &mol, &basis, &sites(&models), &seed, control).unwrap();
    let got = gradient::rhf_directional(
        &ctx,
        pair.molecule(),
        pair.basis(),
        &sites(pair.potentials()),
        &seed,
        control,
    )
    .unwrap();
    assert_eq!(
        got.result.derivative.to_bits(),
        expected.result.derivative.to_bits()
    );
    assert_eq!(
        got.result.reference.scf.energy_total.to_bits(),
        expected.result.reference.scf.energy_total.to_bits()
    );
    assert_eq!(ctx.memory().used(), quote);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn registered_open_shell_atoms_preserve_valence_uhf_and_rohf_references() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for z in [11, 17] {
        let (mol, basis) = fixture::atom(z);
        let models = [fixture::potential(z)];
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        let expected = extended::run_uhf(&ctx, &mol, &basis, &sites(&models), settings()).unwrap();
        let got = extended::run_uhf(
            &ctx,
            pair.molecule(),
            pair.basis(),
            &sites(pair.potentials()),
            settings(),
        )
        .unwrap();
        assert_eq!(
            got.result.energy_total().to_bits(),
            expected.result.energy_total().to_bits()
        );
        assert_eq!(
            got.result.alpha().density.as_slice(),
            expected.result.alpha().density.as_slice()
        );
        assert_eq!(
            got.result.beta().density.as_slice(),
            expected.result.beta().density.as_slice()
        );
        drop(got);
        drop(expected);
        let expected = extended::run_rohf(
            &ctx,
            &mol,
            &basis,
            &sites(&models),
            settings(),
            Convention::Roothaan,
        )
        .unwrap();
        let got = extended::run_rohf(
            &ctx,
            pair.molecule(),
            pair.basis(),
            &sites(pair.potentials()),
            settings(),
            Convention::Roothaan,
        )
        .unwrap();
        assert_eq!(
            got.result.energy_total().to_bits(),
            expected.result.energy_total().to_bits()
        );
        assert_eq!(
            got.result.density_alpha().as_slice(),
            expected.result.density_alpha().as_slice()
        );
        assert_eq!(
            got.result.density_beta().as_slice(),
            expected.result.density_beta().as_slice()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}
