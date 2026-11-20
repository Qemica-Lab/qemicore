//! Hartree–Fock on ethanol four ways: the dense array, stored RI-JK, and the
//! RI-J + COSX route with each kernel and with a grid schedule. Wall time,
//! iteration count and energy against the dense run.
//!
//! ```text
//! cargo run --release -p qemicore-scf --example rijcosx_scf_timing
//! ```
//!
//! Anti-ethanol in cc-pVDZ over def2-universal-JKFIT. The exchange grids are
//! the fixtures' atom-centred quadratures (`qemicore-ints`,
//! `tests/seminumerical_support`): 16 radial shells of angular degree 9 for
//! the iterations and 24 of degree 13 for the final energy. They are not the
//! production grid levels, which belong to `qemicore_dft::cosx`; the errors
//! printed are these grids'. The stability analysis is off in every run. A
//! route's time includes its set-up: the fit, the grids and the basis on them.

#[path = "../../qemicore-ints/tests/seminumerical_support/mod.rs"]
mod seminumerical_support;

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::seminumerical_k::batched::Options;
use qemicore_ints::seminumerical_k::exchange::{Exchange, Fitting, Kernel, Settings};
use qemicore_ints::seminumerical_k::route::Coulomb;
use qemicore_ints::{MdEngine, Repulsion, df};
use qemicore_mol::Molecule;
use qemicore_scf::driver::{FockBuild, ScfSettings};
use qemicore_scf::provider::rijcosx::{self, Route};
use qemicore_scf::rhf;
use qemicore_scf::stability::StabilityMode;
use qemicore_tensor::dense::Matrix;
use seminumerical_support::{Grid, ethanol, overlap};

const AUXILIARY: &str = "def2-universal-JKFIT";
const SMALL: (usize, usize) = (16, 9);
const LARGE: (usize, usize) = (24, 13);

struct Case {
    mol: Molecule,
    basis: BasisSet,
    overlap: Matrix<f64>,
    settings: ScfSettings,
    /// The dense run's energy: what every other run is printed against.
    reference: f64,
}

impl Case {
    fn exchange(&self, (radial, degree): (usize, usize), kernel: Kernel) -> Exchange {
        let ctx = Ctx::new();
        let grid = Grid::new(&ctx, &self.mol, &self.basis, radial, degree);
        Exchange::new(
            &ctx,
            &self.basis,
            grid.quadrature(),
            &self.overlap,
            Settings {
                fitting: Fitting::Overlap,
                screening: PairScreening::default(),
                kernel,
            },
            &format!("fixture grid, {radial} shells of degree {degree}"),
        )
        .expect("exchange")
    }

    fn per_atom(&self, energy: f64) -> f64 {
        (energy - self.reference) * 1e6 / self.mol.atoms.len() as f64
    }

    fn report(&self, label: &str, seconds: f64, iterations: u32, energy: f64) {
        println!(
            "{label:<36} {seconds:8.2} s  {iterations:2} iterations  E - dense = {:+9.2} µEh/atom",
            self.per_atom(energy)
        );
    }

    /// The route on the stored fit: `small` grid for the iterations when
    /// given, the large one for the energy.
    fn route(
        &self,
        label: &str,
        stored: &Repulsion,
        fit_seconds: f64,
        kernel: Kernel,
        small: bool,
    ) {
        let start = Instant::now();
        let last = self.exchange(LARGE, kernel);
        let first = small.then(|| self.exchange(SMALL, kernel));
        let route = Route {
            coulomb: Coulomb::Stored(stored),
            coulomb_label: AUXILIARY,
            iterations: first.as_ref().unwrap_or(&last),
            last: first.as_ref().map(|_| &last),
        };
        let run = rijcosx::run_rhf(
            &Ctx::new(),
            &self.mol,
            &self.basis,
            &MdEngine::new(),
            self.settings,
            route,
            None,
        )
        .expect("route");
        self.report(
            label,
            start.elapsed().as_secs_f64() + fit_seconds,
            run.outcome.scf.iterations,
            run.outcome.scf.energy_total,
        );
        if let Some(schedule) = &run.schedule {
            println!(
                "    iteration grid {} points: {:+.2} µEh/atom; final grid {} points",
                schedule.points_iterations,
                self.per_atom(schedule.energy_iterations),
                schedule.points_final
            );
        }
    }
}

fn main() {
    let ctx = Ctx::new();
    let engine = MdEngine::new();
    let mol = ethanol();
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let mut settings = ScfSettings::default();
    settings.stability.mode = StabilityMode::Off;
    println!(
        "ethanol / cc-pVDZ, {} functions, {} threads",
        basis.n_functions(),
        rayon::current_num_threads()
    );

    let start = Instant::now();
    let dense = rhf::run(&ctx, &mol, &basis, &engine, settings).expect("dense");
    println!(
        "{:<36} {:8.2} s  {:2} iterations  E = {:.8}",
        "dense",
        start.elapsed().as_secs_f64(),
        dense.iterations,
        dense.energy_total
    );
    let case = Case {
        overlap: overlap(&ctx, &mol, &basis),
        mol,
        basis,
        settings,
        reference: dense.energy_total,
    };

    let start = Instant::now();
    let fitted = rhf::run(
        &ctx,
        &case.mol,
        &case.basis,
        &engine,
        ScfSettings {
            fock: FockBuild::DensityFitted {
                auxiliary: AUXILIARY,
            },
            ..settings
        },
    )
    .expect("RI-JK");
    case.report(
        "stored RI-JK",
        start.elapsed().as_secs_f64(),
        fitted.iterations,
        fitted.energy_total,
    );

    let start = Instant::now();
    let auxiliary = BasisSet::build(AUXILIARY, &case.mol).expect("auxiliary");
    let stored = Repulsion::Fitted(df::fit(&ctx, &case.basis, &auxiliary).expect("fit"));
    let fit_seconds = start.elapsed().as_secs_f64();
    let batched = Kernel::Batched(Options::default());
    case.route(
        "RI-J + COSX, per-point, large grid",
        &stored,
        fit_seconds,
        Kernel::PerPoint,
        false,
    );
    case.route(
        "RI-J + COSX, batched, large grid",
        &stored,
        fit_seconds,
        batched,
        false,
    );
    case.route(
        "RI-J + COSX, batched, small → large",
        &stored,
        fit_seconds,
        batched,
        true,
    );
}
