//! Native moving-grid valence gradients; no external chemistry reference.
use qemicore_basis::{ecp::SemilocalEcp, ecp_library};
use qemicore_common::ctx::Ctx;
use qemicore_dft::{
    ecp::{self, Spin, gradient},
    functional::{
        Density, Functional, Value,
        b3lyp::B3lyp,
        lda::Svwn,
        mixture::Mixture,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::relativistic::semilocal::Site;
use qemicore_mol::{Atom, Molecule, Point};

#[path = "ecp_gradient/guards.rs"]
mod guards;

fn molecule(charge: i32, mult: u32) -> Molecule {
    Molecule::new(
        vec![
            Atom::new("Na", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(3.5, 0.2, -0.1)).unwrap(),
        ],
        charge,
        mult,
    )
    .unwrap()
}
fn sites(potentials: &[SemilocalEcp]) -> Vec<Site<'_>> {
    potentials
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}
fn controls() -> gradient::Settings {
    let mut controls = gradient::Settings::default();
    controls.energy.model.envelope.exponent_ratio = 65536;
    controls.energy.model.envelope.scaled_displacement = 256;
    controls
}
// This wrapper deliberately provides only first derivatives. A nuclear energy
// gradient must not call Functional::linearize or rebuild PBE from its label.
struct FirstOnly;
impl Functional for FirstOnly {
    fn name(&self) -> &'static str {
        "first-only-custom"
    }
    fn needs_gradient(&self) -> bool {
        true
    }
    fn exact_exchange(&self) -> f64 {
        0.25
    }
    fn evaluate(&self, d: &Density) -> Value {
        Pbe0.evaluate(d)
    }
}
fn functional(which: usize) -> Box<dyn Functional> {
    match which {
        0 => Box::new(Svwn),
        1 => Box::new(Pbe),
        2 => Box::new(Pbe0),
        3 => Box::new(B3lyp),
        4 => Box::new(FirstOnly),
        _ => Box::new(Mixture::new("PBE0", 0.37, &[(0.63, "pbe-x"), (0.81, "pbe-c")]).unwrap()),
    }
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} != {b}, tolerance={tol}");
}
fn energy(ctx: &Ctx, mol: &Molecule, which: usize, spin: Spin) -> f64 {
    let pair = ecp_library::build(ctx, "LANL2DZ+6-31G", mol).unwrap();
    ecp::run(
        ctx,
        mol,
        pair.basis(),
        &sites(pair.potentials()),
        controls().energy,
        spin,
        functional(which),
        GridSettings::coarse(),
    )
    .unwrap()
    .state
    .energy_total()
}

#[test]
fn native_and_custom_gradients_match_two_reconverged_displacements() {
    let ctx = Ctx::new();
    for (which, charge, mult, spin) in [
        (0, 0, 1, Spin::Restricted),
        (1, 0, 1, Spin::Restricted),
        (2, 0, 1, Spin::Restricted),
        (3, 0, 1, Spin::Restricted),
        (4, 0, 1, Spin::Restricted),
        (5, 0, 1, Spin::Restricted),
        (1, -1, 2, Spin::Unrestricted),
        (2, 1, 2, Spin::Unrestricted),
    ] {
        let mol = molecule(charge, mult);
        let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
        let got = gradient::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites(pair.potentials()),
            controls(),
            spin,
            functional(which),
            GridSettings::coarse(),
        )
        .unwrap_or_else(|err| panic!("functional={which}, charge={charge}: {err}"));
        close(
            got.state.reference.energy_total(),
            energy(&ctx, &mol, which, spin),
            1e-8,
        );
        assert_eq!(got.density_model, ecp::DENSITY_MODEL);
        assert_eq!(got.uncertainty_omission, ecp::OMISSION);
        assert!(got.points > 0 && got.xc_energy.is_finite());
        assert!(got.integrated_electrons > 0.);
        assert_ne!(
            got.integrated_electrons.to_bits(),
            f64::from(2 - charge).to_bits()
        );
        if charge == 1 {
            assert!(
                got.state
                    .reference
                    .beta()
                    .density
                    .as_slice()
                    .iter()
                    .all(|v| *v == 0.)
            );
        }
        // Three independent components move both basis and atom-owned quadrature.
        for axis in 0..3 {
            for step in [2e-4, 1e-4] {
                let displaced = |h| {
                    let mut moved = mol.clone();
                    let p = moved.atoms[1].position;
                    let mut xyz = [p.x, p.y, p.z];
                    xyz[axis] += h;
                    moved.atoms[1].position = Point::bohr(xyz[0], xyz[1], xyz[2]);
                    energy(&ctx, &moved, which, spin)
                };
                let fd = (displaced(step) - displaced(-step)) / (2. * step);
                close(got.state.gradient[1][axis], fd, 2e-6);
            }
            close(
                got.state.gradient[0][axis] + got.state.gradient[1][axis],
                0.,
                1e-10,
            );
            assert_eq!(
                got.state.forces()[1][axis].to_bits(),
                (-got.state.gradient[1][axis]).to_bits()
            );
        }
        drop(got);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn exact_short_occupied_and_ancestor_admission_refund_all_but_native_output() {
    let input = Ctx::new();
    let mol = molecule(0, 1);
    let pair = ecp_library::build(&input, "LANL2DZ+6-31G", &mol).unwrap();
    let sites = sites(pair.potentials());
    let grid = GridSettings::coarse();
    let plan = gradient::work_plan(
        &input,
        &mol,
        pair.basis(),
        &sites,
        controls(),
        Spin::Restricted,
        grid,
    )
    .unwrap();
    assert_eq!(
        plan.memory_bytes,
        plan.construction_bytes.max(plan.gradient_bytes)
    );
    assert_eq!(
        plan.gradient_bytes,
        plan.retained_bytes + plan.native.memory_bytes
    );
    for which in [0, 2] {
        for shortage in [0, 1] {
            let ctx = Ctx::new().with_memory_limit(plan.memory_bytes - shortage);
            let got = gradient::run(
                &ctx,
                &mol,
                pair.basis(),
                &sites,
                controls(),
                Spin::Restricted,
                functional(which),
                grid,
            );
            if shortage == 0 {
                let got = got.unwrap();
                assert_eq!(ctx.memory().used(), 16 << 20);
                drop(got);
            } else {
                assert_eq!(got.unwrap_err().code(), "MEM_EXCEEDED");
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    let parent = Ctx::new().with_memory_limit(plan.memory_bytes);
    let held = parent.reserve_memory(1).unwrap();
    assert_eq!(
        gradient::run(
            &parent,
            &mol,
            pair.basis(),
            &sites,
            controls(),
            Spin::Restricted,
            functional(2),
            grid
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let observer = parent.clone();
    let work = parent.reserve_memory(plan.memory_bytes).unwrap();
    drop(parent);
    let got = gradient::run(
        &work,
        &mol,
        pair.basis(),
        &sites,
        controls(),
        Spin::Restricted,
        functional(2),
        grid,
    )
    .unwrap();
    assert_eq!(observer.memory().used(), plan.memory_bytes);
    assert_eq!(work.memory().used(), 16 << 20);
    drop(got);
    assert_eq!(work.memory().used(), 0);
    drop(work);
    assert_eq!(observer.memory().used(), 0);
}

#[test]
fn worker_counts_and_first_derivative_only_functionals_preserve_bits() {
    let mut expected = None;
    for workers in [1, 2, 8] {
        let bits = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let mol = molecule(0, 1);
                let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
                let get = |which| {
                    let got = gradient::run(
                        &ctx,
                        &mol,
                        pair.basis(),
                        &sites(pair.potentials()),
                        controls(),
                        Spin::Restricted,
                        functional(which),
                        GridSettings::coarse(),
                    )
                    .unwrap();
                    let mut bits = vec![
                        got.state.reference.energy_total().to_bits(),
                        got.xc_energy.to_bits(),
                        got.integrated_electrons.to_bits(),
                    ];
                    bits.extend(got.state.gradient.iter().flatten().map(|v| v.to_bits()));
                    bits
                };
                let native = get(2);
                assert_eq!(native, get(4));
                native
            });
        if let Some(want) = &expected {
            assert_eq!(&bits, want);
        } else {
            expected = Some(bits);
        }
    }
}

struct ZeroSigmaLda;
impl Functional for ZeroSigmaLda {
    fn name(&self) -> &'static str {
        "zero-sigma-LDA"
    }
    fn evaluate(&self, d: &Density) -> Value {
        assert_eq!(
            [d.sigma_aa, d.sigma_ab, d.sigma_bb].map(f64::to_bits),
            [0; 3]
        );
        Svwn.evaluate(d)
    }
}

#[test]
fn lda_spatial_tables_keep_zero_sigma_and_closed_spin_shift_agreement() {
    let ctx = Ctx::new();
    let mol = molecule(0, 1);
    let pair = ecp_library::build(&ctx, "LANL2DZ+6-31G", &mol).unwrap();
    let sites = sites(pair.potentials());
    let reference = gradient::run(
        &ctx,
        &mol,
        pair.basis(),
        &sites,
        controls(),
        Spin::Restricted,
        Box::new(Svwn),
        GridSettings::coarse(),
    )
    .unwrap();
    for (spin, shift) in [
        (Spin::Restricted, 0.),
        (Spin::Unrestricted, 0.),
        (Spin::Restricted, 0.3),
    ] {
        let mut settings = controls();
        settings.energy.level_shift = shift;
        let got = gradient::run(
            &ctx,
            &mol,
            pair.basis(),
            &sites,
            settings,
            spin,
            Box::new(ZeroSigmaLda),
            GridSettings::coarse(),
        )
        .unwrap();
        close(
            got.state.reference.energy_total(),
            reference.state.reference.energy_total(),
            1e-9,
        );
        for (a, b) in got
            .state
            .gradient
            .iter()
            .flatten()
            .zip(reference.state.gradient.iter().flatten())
        {
            close(*a, *b, 1e-7);
        }
    }
}
