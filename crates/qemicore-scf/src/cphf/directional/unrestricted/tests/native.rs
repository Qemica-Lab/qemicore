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
fn dense_molecular_response_matches_finite_fields_and_existing_static_response() {
    molecular(crate::driver::FockBuild::Dense);
}

#[test]
fn direct_molecular_response_matches_finite_fields_and_existing_static_response() {
    molecular(crate::driver::FockBuild::Direct);
}

fn molecular(fock: crate::driver::FockBuild) {
    let ctx = Ctx::new();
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
    let state = crate::uhf::run(&ctx, &mol, &basis, &MdEngine, settings).unwrap();
    let g = spin_fock(&ctx, &prep.eri, [&state.alpha.density, &state.beta.density]).unwrap();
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
    let zero = Matrix::zeros(prep.nbf, prep.nbf);
    let reference = Reference {
        overlap: &prep.overlap,
        fock: f.each_ref(),
        coefficients: [&state.alpha.coefficients, &state.beta.coefficients],
        occupied: [state.alpha.n_occupied, state.beta.n_occupied],
        repulsion: &prep.eri,
    };
    let response = solve(
        &ctx,
        reference,
        Perturbation {
            overlap: &zero,
            fock_explicit: [&v; 2],
        },
    )
    .unwrap();
    let static_response = open_shell::solve_uhf(
        &ctx,
        reference.fock,
        reference.coefficients,
        reference.occupied,
        reference.repulsion,
        std::slice::from_ref(&v),
    )
    .unwrap();
    let total = response.spin[0]
        .density
        .axpy(1., &response.spin[1].density)
        .unwrap();
    assert!((-trace_product(&total, &v) - static_response.tensor[0][0]).abs() < 2e-9);
    for step in [2e-4, 1e-4] {
        let side = |field| {
            crate::uhf::run(
                &ctx,
                &mol,
                &basis,
                &MdEngine,
                crate::ScfSettings {
                    electric_field: [0., 0., field],
                    ..settings
                },
            )
            .unwrap()
        };
        let plus = side(step);
        let minus = side(-step);
        for (spin, (p, m)) in [
            (&plus.alpha.density, &minus.alpha.density),
            (&plus.beta.density, &minus.beta.density),
        ]
        .into_iter()
        .enumerate()
        {
            near(
                &response.spin[spin].density,
                &soscf::scaled(&p.axpy(-1., m).unwrap(), 0.5 / step),
                2e-5,
            );
        }
    }
}

struct Sink {
    watcher: Ctx,
    scf: AtomicUsize,
    enters: AtomicUsize,
}
impl ProgressSink for Sink {
    fn emit(&self, event: &Progress) {
        if matches!(event.detail, Detail::ScfIteration { .. }) {
            self.scf.fetch_add(1, Ordering::Relaxed);
        }
        if event.stage.ends_with("cphf/directional/uhf") && matches!(event.detail, Detail::Enter) {
            self.enters.fetch_add(1, Ordering::Relaxed);
            self.watcher.cancel_token().cancel();
        }
    }
}

#[test]
fn cancellation_after_admission_returns_no_partial_response_or_scf_iterations() {
    let fixture = Fixture::new();
    let base = Ctx::new();
    let sink = Arc::new(Sink {
        watcher: base.clone(),
        scf: AtomicUsize::new(0),
        enters: AtomicUsize::new(0),
    });
    let ctx = base.with_progress(sink.clone());
    assert_eq!(
        solve(&ctx, fixture.reference(), fixture.perturbation())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(sink.enters.load(Ordering::Relaxed), 1);
    assert_eq!(sink.scf.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), 0);
}
