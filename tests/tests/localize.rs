//! Localized orbitals: the density they leave alone, the functional they
//! raise, and the chemistry they make legible on water.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::Status;
use qemicore::common::units::BOHR_PER_ANGSTROM;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::io::Format;
use qemicore_props::localize::{Scheme, localize};
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";

fn water_orbitals(
    basis: &str,
) -> (
    qemicore_mol::Molecule,
    BasisSet,
    qemicore_scf::rhf::RhfResult,
) {
    let mol = qemicore_mol::io::parse(WATER, Format::Xyz, 0, 1).expect("molecule");
    let basis = BasisSet::build(basis, &mol).expect("basis");
    let scf = rhf::run(
        &Ctx::new(),
        &mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("rhf");
    (mol, basis, scf)
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// **Both schemes leave the density alone and raise their functional.**
/// Rotations within the occupied space change nothing physical: `C Cᵀ` is
/// the same matrix to round-off and the orbitals stay orthonormal in `S`;
/// the functional is larger than at the canonical orbitals; the phases are
/// fixed, so a second run is bit-identical.
#[test]
fn the_density_is_unchanged_and_the_functional_rises() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let (mol, basis, scf) = water_orbitals("6-31G");
    let n = basis.n_functions();
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        let local = localize(
            &ctx,
            &engine,
            &mol,
            &basis,
            &scf.coefficients,
            scf.n_occupied,
            scheme,
        )
        .expect("localize");
        let again = localize(
            &ctx,
            &engine,
            &mol,
            &basis,
            &scf.coefficients,
            scf.n_occupied,
            scheme,
        )
        .expect("localize");
        assert_eq!(
            local.coefficients, again.coefficients,
            "{scheme:?}: not reproducible"
        );
        assert!(
            local.functional_after > local.functional_before + 1e-6,
            "{scheme:?}: {} -> {}",
            local.functional_before,
            local.functional_after
        );
        let c = &local.coefficients;
        let mut worst = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                let mut before = 0.0;
                let mut after = 0.0;
                for i in 0..scf.n_occupied {
                    before += scf.coefficients.get(mu, i) * scf.coefficients.get(nu, i);
                    after += c.get(mu, i) * c.get(nu, i);
                }
                worst = worst.max((before - after).abs());
            }
        }
        assert!(
            worst < 1e-10,
            "{scheme:?}: the density moved by {worst:.2e}"
        );
        let sc = overlap.matmul(c).expect("SC");
        let gram = c.transpose().matmul(&sc).expect("CᵀSC");
        for i in 0..scf.n_occupied {
            for j in 0..scf.n_occupied {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram.get(i, j) - want).abs() < 1e-10,
                    "{scheme:?}: not orthonormal"
                );
            }
        }
        for populations in &local.populations {
            let total: f64 = populations.iter().sum();
            assert!(
                (total - 1.0).abs() < 1e-10,
                "{scheme:?}: populations sum to {total}"
            );
        }
        eprintln!(
            "{scheme:?} water/6-31G: functional {:.4} -> {:.4} in {} sweeps",
            local.functional_before, local.functional_after, local.sweeps
        );
    }
}

/// **Water's five orbitals are a core, two bonds and two lone pairs.** The
/// core sits on the oxygen with the smallest spread; each bond orbital's
/// centroid lies between the oxygen and one hydrogen and its population is
/// shared by exactly those two atoms; the lone pairs sit on the oxygen —
/// Boys puts one on each side of the molecular plane, Pipek–Mezey keeps a
/// σ pair on the axis and a π pair in the plane's mirror.
#[test]
fn water_is_a_core_two_bonds_and_two_lone_pairs() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let (mol, basis, scf) = water_orbitals("6-31G");
    let o = [0.0, 0.0, 0.0];
    let h1 = [0.0, 0.757 * BOHR_PER_ANGSTROM, 0.587 * BOHR_PER_ANGSTROM];
    let h2 = [0.0, -0.757 * BOHR_PER_ANGSTROM, 0.587 * BOHR_PER_ANGSTROM];
    for scheme in [Scheme::Boys, Scheme::PipekMezey] {
        let local = localize(
            &ctx,
            &engine,
            &mol,
            &basis,
            &scf.coefficients,
            scf.n_occupied,
            scheme,
        )
        .expect("localize");
        assert_eq!(local.centroids.len(), 5);
        let mut cores = 0;
        let mut bonds = 0;
        let mut lone = Vec::new();
        for (i, centroid) in local.centroids.iter().enumerate() {
            let pops = &local.populations[i];
            let d_o = distance(*centroid, o);
            let d_h = distance(*centroid, h1).min(distance(*centroid, h2));
            eprintln!(
                "{scheme:?} orbital {i}: centroid ({:.3}, {:.3}, {:.3}) spread {:.3} pops {:.2?}",
                centroid[0], centroid[1], centroid[2], local.spreads[i], pops
            );
            if d_o < 0.15 && local.spreads[i] < 0.2 {
                cores += 1;
                assert!(pops[0] > 0.98, "the core is oxygen's");
            } else if d_h < d_o + 0.3 && pops[1].max(pops[2]) > 0.15 {
                bonds += 1;
                assert!(pops[0] > 0.4, "a bond has most of its population on oxygen");
                assert!(pops[1].min(pops[2]) < 0.1, "a bond belongs to one hydrogen");
            } else {
                lone.push(centroid[0]);
                assert!(pops[0] > 0.9, "a lone pair is oxygen's");
                assert!(d_o < 0.8, "a lone pair sits on the oxygen: {d_o:.3}");
            }
        }
        assert_eq!((cores, bonds, lone.len()), (1, 2, 2), "{scheme:?}");
        match scheme {
            // Boys mixes σ and π into two equivalent "rabbit ears", one on
            // each side of the molecular plane.
            Scheme::Boys => assert!(
                lone[0] * lone[1] < 0.0 && lone[0].abs() > 0.2,
                "Boys: the lone pairs straddle the plane: {lone:?}"
            ),
            // Pipek–Mezey keeps them apart: a σ pair on the C₂ axis and a π
            // pair centred on the oxygen, both in the plane's mirror.
            Scheme::PipekMezey => assert!(
                lone.iter().all(|x| x.abs() < 1e-6),
                "Pipek–Mezey: σ and π lone pairs lie in the mirror plane: {lone:?}"
            ),
        }
    }
}

/// **The job carries it when asked, and only then.** `task.localize` puts a
/// block under `props`, enters the identity, and is refused on an
/// unrestricted reference.
#[test]
fn the_result_carries_the_block_when_asked() {
    let geom = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";
    let run = |task: &str, method: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"{}"}},"task":{{{task}}},"method":{{"method":"{method}","basis":"6-31G"}}}}"#,
            geom.replace('\n', "\\n")
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        workflow::execute(&Ctx::new(), &spec)
    };
    let plain = run("", "RHF").expect("plain");
    assert!(
        plain
            .props
            .as_ref()
            .and_then(|p| p.localized.as_ref())
            .is_none()
    );
    let boys = run(r#""localize":"boys""#, "RHF").expect("boys");
    assert_eq!(boys.status, Status::Ok);
    let block = boys
        .props
        .as_ref()
        .and_then(|p| p.localized.as_ref())
        .expect("localized block");
    assert_eq!(block.scheme, "boys");
    assert_eq!(block.orbitals.len(), 5);
    assert!(block.functional_after > block.functional_before);
    assert_ne!(
        plain.run.id, boys.run.id,
        "the localization is part of the identity"
    );
    assert!(
        (plain.energy.total - boys.energy.total).abs() < 1e-12,
        "the energy is untouched"
    );
    let report = qemicore::common::report::markdown::render(&boys).expect("report");
    assert!(report.contains("Localized orbitals"), "{report}");
    let pm = run(r#""localize":"PM""#, "RHF").expect("pm");
    assert_eq!(
        pm.props
            .as_ref()
            .and_then(|p| p.localized.as_ref())
            .expect("pm")
            .scheme,
        "pipek-mezey"
    );
    let refused = run(r#""localize":"boys""#, "UHF").expect_err("unrestricted");
    assert_eq!(refused.code(), "INVALID_INPUT");
    assert!(refused.to_string().contains("task.localize"), "{refused}");
}
