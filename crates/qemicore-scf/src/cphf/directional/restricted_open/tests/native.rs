use super::*;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn molecular_dense_and_direct_response_matches_both_conventions_and_finite_fields() {
    for fock in [
        crate::driver::FockBuild::Dense,
        crate::driver::FockBuild::Direct,
    ] {
        for convention in [
            crate::rohf::Convention::Roothaan,
            crate::rohf::Convention::Davidson,
        ] {
            molecular(fock, convention);
        }
    }
}

fn molecular(fock: crate::driver::FockBuild, convention: crate::rohf::Convention) {
    let mol = Molecule::new(
        vec![
            Atom::new("Li", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(2.138, 0., 2.138)).unwrap(),
        ],
        1,
        2,
    )
    .unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let ctx = Ctx::new();
    let settings = crate::ScfSettings {
        convergence: 1e-12,
        max_iterations: 200,
        fock,
        stability: crate::stability::StabilitySettings {
            mode: crate::stability::StabilityMode::Off,
            ..Default::default()
        },
        ..Default::default()
    };
    let prep = crate::driver::prepare(&ctx, &mol, &basis, &MdEngine, settings, 2).unwrap();
    let state = crate::rohf::run_with(&ctx, &mol, &basis, &MdEngine, settings, convention).unwrap();
    let g = unrestricted::spin_fock(&ctx, &prep.eri, [&state.density_alpha, &state.density_beta])
        .unwrap();
    let f = g.each_ref().map(|g| prep.h_core.axpy(1., g).unwrap());
    let v = MdEngine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Dipole(Axis::Z),
            Derivative::Value,
        )
        .unwrap();
    let zero = Matrix::square(basis.n_functions());
    let reference = Reference {
        overlap: &prep.overlap,
        fock: f.each_ref(),
        coefficients: &state.coefficients,
        occupied: [state.occupation.alpha, state.occupation.beta],
        repulsion: &prep.eri,
    };
    let r = solve(
        &ctx,
        reference,
        Perturbation {
            overlap: &zero,
            fock_explicit: [&v; 2],
        },
    )
    .unwrap();
    let static_response = open_shell::solve_rohf(
        &ctx,
        reference.fock,
        reference.coefficients,
        reference.occupied,
        reference.repulsion,
        std::slice::from_ref(&v),
    )
    .unwrap();
    let total = r.density[0].axpy(1., &r.density[1]).unwrap();
    assert!((-trace_product(&total, &v) - static_response.tensor[0][0]).abs() < 2e-9);
    for step in [2e-4, 1e-4] {
        let side = |field| {
            crate::rohf::run_with(
                &ctx,
                &mol,
                &basis,
                &MdEngine,
                crate::ScfSettings {
                    electric_field: [0., 0., field],
                    ..settings
                },
                convention,
            )
            .unwrap()
        };
        let plus = side(step);
        let minus = side(-step);
        for (spin, (p, m)) in [
            (&plus.density_alpha, &minus.density_alpha),
            (&plus.density_beta, &minus.density_beta),
        ]
        .into_iter()
        .enumerate()
        {
            near(
                &r.density[spin],
                &soscf::scaled(&p.axpy(-1., m).unwrap(), 0.5 / step),
                2e-6,
            );
        }
    }
}

struct Sink {
    watcher: Ctx,
    scf: AtomicUsize,
    entered: AtomicUsize,
}
impl ProgressSink for Sink {
    fn emit(&self, p: &Progress) {
        if matches!(p.detail, Detail::ScfIteration { .. }) {
            self.scf.fetch_add(1, Ordering::Relaxed);
        }
        if p.stage.ends_with("cphf/directional/rohf") {
            self.entered.fetch_add(1, Ordering::Relaxed);
            self.watcher.cancel_token().cancel();
        }
    }
}
#[test]
fn stage_cancellation_releases_output_without_an_scf() {
    let base = Ctx::new();
    let sink = Arc::new(Sink {
        watcher: base.clone(),
        scf: AtomicUsize::new(0),
        entered: AtomicUsize::new(0),
    });
    let ctx = base.with_progress(sink.clone());
    let f = Fixture::new();
    assert!(solve(&ctx, f.reference(), f.perturbation()).is_err());
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(sink.scf.load(Ordering::Relaxed), 0);
    assert!(sink.entered.load(Ordering::Relaxed) > 0);
}
