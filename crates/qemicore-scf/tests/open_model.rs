//! Public native open-shell model references without an external runtime.
use qemicore_basis::{
    BasisSet, Shell,
    ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
};
use qemicore_common::ctx::{Ctx, Detail, Progress, ProgressSink};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator,
    relativistic::{ecp, semilocal::Site},
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{model, rohf::Convention};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn atom() -> (Molecule, BasisSet, SemilocalEcp) {
    let mol = Molecule::new(
        vec![Atom::new("Li", Point::bohr(0., 0., 0.)).unwrap()],
        0,
        2,
    )
    .unwrap();
    let basis = BasisSet {
        name: "synthetic wide atomic spin model".into(),
        shells: vec![Shell::new(0, vec![0.8], &[1.], mol.atoms[0].position, 0).unwrap()],
    };
    let potential = SemilocalEcp::new(
        LocalEcp::new(3, 2, vec![]).unwrap(),
        vec![
            ProjectorChannel::new(0, vec![GaussianTerm::new(-2, 0.8 / 65536., 0.1).unwrap()])
                .unwrap(),
        ],
    )
    .unwrap();
    (mol, basis, potential)
}

#[test]
fn public_atomic_valence_energies_match_exact_native_one_center_values() {
    let (mol, basis, potential) = atom();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &potential).unwrap();
    let kinetic = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )
        .unwrap();
    let overlap = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .unwrap();
    let expected = (kinetic.get(0, 0) + exact.attraction.get(0, 0)) / overlap.get(0, 0);
    let u = model::run_uhf(&ctx, &mol, &basis, &sites, model::Settings::default()).unwrap();
    assert!((u.energy_total() - expected).abs() < 2e-11);
    assert_eq!(u.occupation().alpha, 1);
    assert_eq!(u.occupation().beta, 0);
    assert_eq!(u.model().hamiltonian.removed_core_electrons, 2);
    assert_eq!(u.energy_ion().to_bits(), 0.0_f64.to_bits());
    assert_eq!(mol.n_electrons().unwrap(), 3);
    assert!(u.spin_contamination().abs() < 1e-12);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let r = model::run_rohf(
            &ctx,
            &mol,
            &basis,
            &sites,
            model::Settings::default(),
            convention,
        )
        .unwrap();
        assert!((r.energy_total() - expected).abs() < 2e-11);
        assert_eq!(r.convention(), convention);
        assert_eq!(r.model().refinement, u.model().refinement);
        assert_eq!(r.budget().omitted.len(), 3);
    }
    drop(u);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn projected_energy_references_retain_only_the_admitted_orbital_space() {
    let (mol, mut basis, potential) = atom();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    let ctx = Ctx::new();
    let expected = model::run_uhf(&ctx, &mol, &basis, &sites, model::Settings::default())
        .unwrap()
        .energy_total();
    basis.shells.push(basis.shells[0].clone());
    let u = model::run_uhf(&ctx, &mol, &basis, &sites, model::Settings::default()).unwrap();
    assert_eq!(u.alpha().coefficients.cols(), 1);
    assert_eq!(u.alpha().coefficients.rows(), 2);
    assert!((u.energy_total() - expected).abs() < 2e-11);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let r = model::run_rohf(
            &ctx,
            &mol,
            &basis,
            &sites,
            model::Settings::default(),
            convention,
        )
        .unwrap();
        assert_eq!(r.coefficients().cols(), 1);
        assert!((r.energy_total() - expected).abs() < 2e-11);
    }
}

#[test]
fn live_cancellation_in_each_scf_family_releases_retained_and_temporary_storage() {
    struct Cancel {
        ctx: Ctx,
        iterations: AtomicUsize,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::ScfIteration { .. }) {
                self.iterations.fetch_add(1, Ordering::SeqCst);
                self.ctx.cancel_token().cancel();
            }
        }
    }
    let (mol, basis, potential) = atom();
    let sites = [Site {
        atom: 0,
        potential: &potential,
    }];
    for shared in [None, Some(Convention::Roothaan), Some(Convention::Davidson)] {
        let base = Ctx::new();
        let sink = Arc::new(Cancel {
            ctx: base.clone(),
            iterations: AtomicUsize::new(0),
        });
        let ctx = base.with_progress(sink.clone());
        let err = if let Some(convention) = shared {
            model::run_rohf(
                &ctx,
                &mol,
                &basis,
                &sites,
                model::Settings::default(),
                convention,
            )
            .unwrap_err()
        } else {
            model::run_uhf(&ctx, &mol, &basis, &sites, model::Settings::default()).unwrap_err()
        };
        assert_eq!(err.code(), "CANCELLED");
        assert_eq!(sink.iterations.load(Ordering::SeqCst), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}
