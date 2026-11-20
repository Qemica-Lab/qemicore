use super::*;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_ints::MdEngine;
use qemicore_mol::io::xyz;
use qemicore_scf::{driver::ScfSettings, rhf, uhf};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn grid() -> GridSettings {
    GridSettings {
        radial: 24,
        angular_degree: 11,
        prune: true,
    }
}
fn helium() -> (Molecule, BasisSet, Matrix<f64>) {
    let mol = xyz::parse("1\nhelium\nHe 0 0 0\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    (mol, basis, Matrix::from_col_major(1, 1, vec![2.]).unwrap())
}
fn bits(result: &Hirshfeld) -> (Vec<u64>, u64, u64, usize) {
    assert!(result.cm5.is_none());
    (
        result.charges.iter().map(|v| v.to_bits()).collect(),
        result.electrons.to_bits(),
        result.promolecule_electrons.to_bits(),
        result.points,
    )
}

#[test]
fn native_partition_matches_legacy_on_actual_closed_open_charged_and_pure_references() {
    for (text, charge, mult, name) in [
        ("2\nhydrogen\nH 0 0 0\nH 0 0 0.74\n", 0, 1, "STO-3G"),
        ("2\nradical\nO 0 0 0\nH 0 0 0.97\n", 0, 2, "6-31G"),
        ("2\ncation\nHe 0 0 0\nH 0 0 0.77\n", 1, 1, "STO-3G"),
        (
            "3\nwater\nO 0 0 0\nH 0 0.7572 0.5865\nH 0 -0.7572 0.5865\n",
            0,
            1,
            "cc-pVDZ",
        ),
    ] {
        let ctx = Ctx::new();
        let mol = xyz::parse(text, charge, mult).unwrap();
        let basis = BasisSet::build(name, &mol).unwrap();
        let density = if mult == 1 {
            rhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default())
                .unwrap()
                .density
        } else {
            let state = uhf::run(&ctx, &mol, &basis, &MdEngine, ScfSettings::default()).unwrap();
            state.alpha.density.axpy(1., &state.beta.density).unwrap()
        };
        let expected =
            super::super::charges(&ctx, &MdEngine, &mol, &basis, &density, grid(), false).unwrap();
        let quote = native_workspace_bytes(&ctx, &mol, &basis, grid()).unwrap();
        let owner = Ctx::new().with_memory_limit(quote);
        let actual = charges_native(&owner, &mol, &basis, &density, grid()).unwrap();
        assert_eq!(bits(&actual), bits(&expected), "{name}: {text}");
        assert_eq!(owner.memory().used(), 0);
    }
}

struct Probe {
    owner: Ctx,
    prep: u64,
    total: u64,
    held: u64,
    cancel_at: Option<usize>,
    enters: [AtomicUsize; 3],
}
impl ProgressSink for Probe {
    fn emit(&self, progress: &Progress) {
        if !matches!(progress.detail, Detail::Enter) {
            return;
        }
        let index = if progress.stage.ends_with("hirshfeld-native/prepare") {
            0
        } else if progress.stage.ends_with("hirshfeld-native/evaluate") {
            1
        } else if progress.stage.ends_with("native-spherical-atom/iteration") {
            2
        } else {
            return;
        };
        let expected = if index == 0 { self.prep } else { self.total };
        assert_eq!(self.owner.memory().used(), self.held + expected);
        self.enters[index].fetch_add(1, Ordering::Relaxed);
        if self.cancel_at == Some(index) {
            self.owner.cancel_token().cancel();
        }
    }
}
fn probe(owner: &Ctx, prep: u64, total: u64, held: u64, cancel_at: Option<usize>) -> Arc<Probe> {
    Arc::new(Probe {
        owner: owner.clone(),
        prep,
        total,
        held,
        cancel_at,
        enters: std::array::from_fn(|_| AtomicUsize::new(0)),
    })
}
fn quote_parts(mol: &Molecule, basis: &BasisSet) -> (u64, u64) {
    let ctx = Ctx::new();
    let plan = prepare(&ctx, mol, basis, grid()).unwrap();
    let prep = plan.storage.bytes();
    let total = prep + plan.execution;
    drop(plan);
    assert_eq!(ctx.memory().used(), 0);
    (prep, total)
}

#[test]
fn exact_short_and_occupied_admission_precedes_grid_and_provider_work() {
    let (mol, basis, density) = helium();
    let (prep, total) = quote_parts(&mol, &basis);
    for held in [0, 1 << 20] {
        for available in [prep - 1, total - 1, total] {
            let owner = Ctx::new().with_memory_limit(available + held);
            let prior = Reservation::new(&owner, held).unwrap();
            let observer = probe(&owner, prep, total, held, None);
            let ctx = owner.clone().with_progress(observer.clone());
            let result = charges_native(&ctx, &mol, &basis, &density, grid());
            if available == total {
                assert!(result.is_ok(), "{result:?}");
                assert_eq!(observer.enters[1].load(Ordering::Relaxed), 1);
                assert_eq!(observer.enters[2].load(Ordering::Relaxed), 1);
            } else {
                let error = result.unwrap_err();
                let QError::MemoryExceeded {
                    requested_bytes,
                    available_bytes,
                } = error
                else {
                    panic!("{error:?}");
                };
                assert_eq!(
                    requested_bytes,
                    if available < prep { prep } else { total - prep }
                );
                assert_eq!(available_bytes + 1, requested_bytes);
                assert_eq!(observer.enters[1].load(Ordering::Relaxed), 0);
                assert_eq!(observer.enters[2].load(Ordering::Relaxed), 0);
            }
            assert_eq!(
                observer.enters[0].load(Ordering::Relaxed),
                usize::from(available >= prep)
            );
            assert_eq!(ctx.memory().used(), held);
            drop(prior);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn cancellation_before_preparation_and_at_each_admitted_stage_releases_every_owner() {
    let (mol, basis, density) = helium();
    let (prep, total) = quote_parts(&mol, &basis);
    for cancel_at in [None, Some(0), Some(1), Some(2)] {
        let owner = Ctx::new().with_memory_limit(total);
        let observer = probe(&owner, prep, total, 0, cancel_at);
        let ctx = owner.clone().with_progress(observer.clone());
        if cancel_at.is_none() {
            ctx.cancel_token().cancel();
        }
        assert_eq!(
            charges_native(&ctx, &mol, &basis, &density, grid())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        if let Some(i) = cancel_at {
            assert_eq!(observer.enters[i].load(Ordering::Relaxed), 1);
        } else {
            assert!(
                observer
                    .enters
                    .iter()
                    .all(|n| n.load(Ordering::Relaxed) == 0)
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn repeated_elements_reuse_atomic_references_and_threads_preserve_partition_bits() {
    let mol = xyz::parse(
        "3\nwater\nO 0 0 0\nH 0 0.7572 0.5865\nH 0 -0.7572 0.5865\n",
        0,
        1,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let density = rhf::run(&Ctx::new(), &mol, &basis, &MdEngine, ScfSettings::default())
        .unwrap()
        .density;
    let expected = super::super::charges(
        &Ctx::new(),
        &MdEngine,
        &mol,
        &basis,
        &density,
        grid(),
        false,
    )
    .unwrap();
    for threads in [1, 2, 8] {
        // The atomic dense integrals are priced per worker of the pool that
        // runs them, so the quote is taken inside the same pool.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let (prep, total) = pool.install(|| quote_parts(&mol, &basis));
        let owner = Ctx::new().with_memory_limit(total);
        let observer = probe(&owner, prep, total, 0, None);
        let ctx = owner.clone().with_progress(observer.clone());
        let actual = pool
            .install(|| charges_native(&ctx, &mol, &basis, &density, grid()))
            .unwrap();
        assert_eq!(bits(&actual), bits(&expected));
        assert_eq!(observer.enters[2].load(Ordering::Relaxed), 2);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn peak_covers_preparation_samples_grid_growth_and_pruning_floor() {
    let (mol, basis, density) = helium();
    let ctx = Ctx::new();
    let preparation = BasisSet::build_workspace_bytes(&ctx, &basis.name, 1).unwrap();
    for settings in [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings {
            radial: 1,
            angular_degree: 3,
            prune: true,
        },
    ] {
        let quote = native_workspace_bytes(&ctx, &mol, &basis, settings).unwrap();
        assert_eq!(ctx.memory().used(), 0);
        assert!(quote > preparation + grid_bytes(mol.len(), settings).unwrap());
        let owner = Ctx::new().with_memory_limit(quote);
        let result = charges_native(&owner, &mol, &basis, &density, settings).unwrap();
        assert!(result.points <= settings.max_points(mol.len()).unwrap());
        assert_eq!(owner.memory().used(), 0);
    }
}

#[test]
fn overflowing_partition_returns_no_partial_result_and_releases_both_owners() {
    // One normalized AO with MAX population can still integrate just below
    // MAX on this grid. Two populated centres force the total past the finite
    // range without supplying a nonfinite or asymmetric input matrix.
    let mol = xyz::parse("2\nhelium pair\nHe 0 0 0\nHe 0 0 2\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut density = Matrix::zeros(2, 2);
    density.set(0, 0, f64::MAX);
    density.set(1, 1, f64::MAX);
    let (prep, total) = quote_parts(&mol, &basis);
    let owner = Ctx::new().with_memory_limit(total);
    let observer = probe(&owner, prep, total, 0, None);
    let ctx = owner.clone().with_progress(observer.clone());
    let error = charges_native(&ctx, &mol, &basis, &density, grid()).unwrap_err();
    assert!(matches!(error, QError::Numeric { .. }), "{error:?}");
    assert_eq!(observer.enters[1].load(Ordering::Relaxed), 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_inputs_and_size_overflow_are_refused_without_leaking_preparation() {
    let (mol, basis, density) = helium();
    let ctx = Ctx::new();
    for settings in [
        GridSettings {
            radial: 0,
            ..grid()
        },
        GridSettings {
            radial: usize::MAX,
            ..grid()
        },
        GridSettings {
            angular_degree: 4,
            ..grid()
        },
        GridSettings {
            angular_degree: u32::MAX,
            ..grid()
        },
    ] {
        assert!(native_workspace_bytes(&ctx, &mol, &basis, settings).is_err());
    }
    assert!(grid_bytes(usize::MAX, grid()).is_err());
    assert!(charges_native(&ctx, &mol, &basis, &Matrix::zeros(2, 2), grid()).is_err());
    let mut bad = density.clone();
    bad.set(0, 0, f64::NAN);
    assert!(charges_native(&ctx, &mol, &basis, &bad, grid()).is_err());
    for change in 0..4 {
        let mut bad = basis.clone();
        match change {
            0 => bad.shells[0].atom = 1,
            1 => bad.shells[0].coefficients.clear(),
            2 => bad.name = "not-embedded".into(),
            _ => bad.name = " ".repeat(257),
        }
        assert!(native_workspace_bytes(&ctx, &mol, &bad, grid()).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mol = xyz::parse("2\nhelium pair\nHe 0 0 0\nHe 0 0 2\n", 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let mut asymmetric = Matrix::identity(2);
    asymmetric.set(0, 1, 0.1);
    assert!(charges_native(&ctx, &mol, &basis, &asymmetric, grid()).is_err());
    for x in [0., f64::NAN, f64::INFINITY, 1e308] {
        let mut bad_mol = mol.clone();
        bad_mol.atoms[1].position = qemicore_mol::Point::bohr(x, 0., 0.);
        let mut bad_basis = basis.clone();
        bad_basis.shells[1].center = bad_mol.atoms[1].position;
        assert!(native_workspace_bytes(&ctx, &bad_mol, &bad_basis, grid()).is_err());
    }
    assert_eq!(ctx.memory().used(), 0);
}
