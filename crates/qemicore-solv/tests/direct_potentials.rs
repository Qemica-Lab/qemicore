//! A reaction field that keeps no table of potential integrals
//! (`PotentialStorage::Direct`) is the field that keeps one.
//!
//! The two read the same integrals — `⟨μ| 1/|r − r_k| |ν⟩` at the surface
//! elements — and sum them in different orders: the table's contractions
//! walk a stored triangle, the unstored ones contract the density, or the
//! charges, in the Hermite basis (`qemicore_ints::site_potential`). So the
//! comparison is to rounding, on the term's energy and Fock matrix at a
//! density and on a converged field, for C-PCM, COSMO and both of SMD's
//! electrostatic solvers, with the dense and the iterative surface solver.
//! What the unstored field is for is the last test: under a ceiling the
//! table does not fit, it runs.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::PotentialStorage;
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::ief;
use qemicore_solv::krylov::{KrylovSettings, Solver};
use qemicore_solv::smd::{self, Electrostatics, Solvent};
use qemicore_tensor::dense::Matrix;

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0.0, 0.0, 0.2217)).unwrap(),
            Atom::new("H", Point::bohr(0.0, 1.4309, -0.8867)).unwrap(),
            Atom::new("H", Point::bohr(0.0, -1.4309, -0.8867)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

/// The term's energy and Fock matrix at `density`.
fn evaluated(term: &dyn FockContribution, density: &Matrix<f64>) -> (f64, Matrix<f64>) {
    let found = term
        .evaluate(&Ctx::new(), &Density::Restricted(density))
        .unwrap();
    (found.energy, found.fock.unwrap().alpha().clone())
}

fn same(name: &str, stored: &dyn FockContribution, direct: &dyn FockContribution, p: &Matrix<f64>) {
    let (e_stored, f_stored) = evaluated(stored, p);
    let (e_direct, f_direct) = evaluated(direct, p);
    assert!(e_stored < 0.0, "{name}: {e_stored}");
    assert!(
        (e_stored - e_direct).abs() < 1e-12 * e_stored.abs().max(1.0),
        "{name}: {e_stored} stored, {e_direct} direct"
    );
    // The iterative surface solver stops at a relative residual of 1e-10,
    // so its charges carry the two routes' rounding amplified to 1e-12.
    let difference = f_stored.axpy(-1.0, &f_direct).unwrap().max_abs();
    assert!(
        difference < 1e-11,
        "{name}: Fock matrices differ by {difference:e}"
    );
}

#[test]
fn the_unstored_field_is_the_stored_one_to_rounding() {
    let (ctx, engine, mol) = (Ctx::new(), MdEngine::new(), water());
    let basis = BasisSet::build("6-31G*", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).unwrap();
    let p = &gas.density;

    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let settings = cpcm::Settings {
            screening,
            ..cpcm::Settings::new(78.36)
        };
        for solver in [Solver::Dense, Solver::Krylov(KrylovSettings::default())] {
            let stored =
                cpcm::run_with_solver(&ctx, &mol, &basis, &engine, settings, solver).unwrap();
            let direct = cpcm::run_with_storage(
                &ctx,
                &mol,
                &basis,
                &engine,
                settings,
                solver,
                PotentialStorage::Direct,
            )
            .unwrap();
            same(&format!("{screening:?}/{solver:?}"), &stored, &direct, p);
        }
    }

    for electrostatics in [Electrostatics::Iefpcm, Electrostatics::Cpcm] {
        let settings = smd::Settings {
            electrostatics,
            ..smd::Settings::new(Solvent::Water { epsilon: 78.36 })
        };
        for solver in [Solver::Dense, Solver::Krylov(KrylovSettings::default())] {
            let options = ief::Options {
                solver,
                ..ief::Options::default()
            };
            let stored =
                smd::run_with_options(&ctx, &mol, &basis, &engine, settings, options).unwrap();
            let direct = smd::run_with_storage(
                &ctx,
                &mol,
                &basis,
                &engine,
                settings,
                options,
                PotentialStorage::Direct,
            )
            .unwrap();
            same(
                &format!("smd/{electrostatics:?}/{solver:?}"),
                &stored,
                &direct,
                p,
            );
        }
    }

    // A stored table asked for by name is the constructor that never took
    // the choice, to the bit.
    let settings = cpcm::Settings::new(78.36);
    let plain = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let named = cpcm::run_with_storage(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings,
        Solver::Dense,
        PotentialStorage::Stored,
    )
    .unwrap();
    let (e_plain, f_plain) = evaluated(&plain, p);
    let (e_named, f_named) = evaluated(&named, p);
    assert_eq!(e_plain.to_bits(), e_named.to_bits());
    assert_eq!(f_plain.as_slice(), f_named.as_slice());
}

#[test]
fn a_field_converged_without_the_table_has_the_stored_fields_energy() {
    let (ctx, engine, mol) = (Ctx::new(), MdEngine::new(), water());
    let basis = BasisSet::build("6-31G*", &mol).unwrap();
    let settings = cpcm::Settings::new(78.36);
    let stored = cpcm::run(&ctx, &mol, &basis, &engine, settings).unwrap();
    let direct = cpcm::run_with_storage(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings,
        Solver::Dense,
        PotentialStorage::Direct,
    )
    .unwrap();
    let scf = ScfSettings::default();
    let with_table = rhf::run_with(&ctx, &mol, &basis, &engine, scf, Some(&stored)).unwrap();
    let without = rhf::run_with(&ctx, &mol, &basis, &engine, scf, Some(&direct)).unwrap();
    assert!(
        (with_table.energy_total - without.energy_total).abs() < 1e-10,
        "{} stored, {} direct",
        with_table.energy_total,
        without.energy_total
    );
    assert_eq!(with_table.iterations, without.iterations);
    let stored_report = stored
        .report(&ctx, &Density::Restricted(&with_table.density))
        .unwrap();
    let direct_report = direct
        .report(&ctx, &Density::Restricted(&without.density))
        .unwrap();
    assert!(
        (stored_report.reaction_field_energy - direct_report.reaction_field_energy).abs() < 1e-10
    );
    assert_eq!(stored_report.elements, direct_report.elements);
}

#[test]
fn the_unstored_field_runs_under_a_ceiling_the_table_does_not_fit() {
    // One thread, so that the scratch of a contraction is one task's: on a
    // molecule this small the table is half a megabyte and fourteen threads'
    // scratch would outweigh it, which no molecule worth the choice sees.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let (engine, mol) = (MdEngine::new(), water());
        let basis = BasisSet::build("6-31G*", &mol).unwrap();
        let settings = cpcm::Settings::new(78.36);
        let free = Ctx::new();
        let stored = cpcm::run(&free, &mol, &basis, &engine, settings).unwrap();
        let elements = stored.field().cavity().len();
        let functions = basis.n_functions();
        let surface = (8 * elements * elements) as u64;
        let table = (8 * elements * functions * (functions + 1) / 2) as u64;
        let contraction =
            qemicore_ints::site_potential::workspace_bytes(&basis, elements, 0).unwrap();
        assert!(
            contraction < table,
            "{contraction} against a table of {table}"
        );
        // The surface matrix and one contraction's workspace: the stored
        // field is refused before it builds either, the unstored one holds
        // the first alone and asks for the second at each use.
        let ceiling = surface + contraction;
        let tight = Ctx::new().with_memory_limit(ceiling);
        let refused = cpcm::run(&tight, &mol, &basis, &engine, settings).unwrap_err();
        assert_eq!(refused.code(), "MEM_EXCEEDED", "{refused}");
        assert_eq!(tight.memory().used(), 0);
        let direct = cpcm::run_with_storage(
            &tight,
            &mol,
            &basis,
            &engine,
            settings,
            Solver::Dense,
            PotentialStorage::Direct,
        )
        .unwrap();
        let gas = rhf::run(&free, &mol, &basis, &engine, ScfSettings::default()).unwrap();
        let (energy, _) = evaluated(&direct, &gas.density);
        let (reference, _) = evaluated(&stored, &gas.density);
        assert!((energy - reference).abs() < 1e-12);
        drop(direct);
        assert_eq!(tight.memory().used(), 0);
    });
}
