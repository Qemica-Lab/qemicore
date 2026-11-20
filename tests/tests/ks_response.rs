//! Native supplied-reference RKS/UKS response, independent finite-field SCF.

use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_dft::{
    contribution::XcContribution,
    functional::{
        Functional,
        b3lyp::B3lyp,
        lda::Svwn,
        mixture::Mixture,
        pbe::{Pbe, Pbe0},
    },
    grid::GridSettings,
};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{
    ScfSettings, cpks,
    driver::{self, FockBuild},
    fock::{Density, FockContribution},
    rhf,
    stability::StabilityMode,
    uhf,
};
use qemicore_tensor::dense::Matrix;

#[path = "ks_response/moving_metric.rs"]
mod moving_metric;

struct Reference {
    coefficients: [Matrix<f64>; 2],
    density: [Matrix<f64>; 2],
    occupied: [usize; 2],
}

fn molecule(open: bool) -> Molecule {
    if open {
        Molecule::new(
            vec![
                Atom::new("Li", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(1.2, 0.3, 2.7)).unwrap(),
            ],
            1,
            2,
        )
        .unwrap()
    } else {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(-0.3, -0.2, -0.6)).unwrap(),
                Atom::new("H", Point::bohr(0.3, 0.2, 0.6)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap()
    }
}

fn settings(fock: FockBuild) -> ScfSettings {
    let mut settings = ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        fock,
        ..ScfSettings::default()
    };
    settings.stability.mode = StabilityMode::Off;
    settings
}

fn scf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    xc: &XcContribution,
    settings: ScfSettings,
    open: bool,
) -> Result<Reference> {
    if open {
        let r = uhf::run_with(ctx, mol, basis, &MdEngine::new(), settings, Some(xc))?;
        Ok(Reference {
            coefficients: [r.alpha.coefficients, r.beta.coefficients],
            density: [r.alpha.density, r.beta.density],
            occupied: [r.alpha.n_occupied, r.beta.n_occupied],
        })
    } else {
        let r = rhf::run_with(ctx, mol, basis, &MdEngine::new(), settings, Some(xc))?;
        let half = r.density.axpy(-0.5, &r.density)?;
        Ok(Reference {
            coefficients: [r.coefficients.clone(), r.coefficients],
            density: [half.clone(), half],
            occupied: [mol.occupation()?.alpha; 2],
        })
    }
}

fn solve(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    xc: &XcContribution,
    reference: &Reference,
    settings: ScfSettings,
    open: bool,
) -> Result<cpks::Response> {
    let engine = MdEngine::new();
    let prep = driver::prepare(
        ctx,
        mol,
        basis,
        &engine,
        settings,
        reference.occupied[0].max(reference.occupied[1]),
    )?;
    assert!(matches!(
        (&prep.eri, settings.fock),
        (
            qemicore_ints::Repulsion::Dense(_) | qemicore_ints::Repulsion::Packed(_),
            FockBuild::Dense
        ) | (qemicore_ints::Repulsion::Direct(_), FockBuild::Direct)
            | (
                qemicore_ints::Repulsion::FittedPacked(_),
                FockBuild::DensityFitted { .. }
            )
    ));
    let [a, b] = &reference.density;
    let (ja, ka, jb, kb) = if open {
        prep.eri.build_jk_pair(ctx, a, b)?
    } else {
        // RKS screens the total density, unlike the paired one-spin UKS build.
        let total = a.axpy(1.0, b)?;
        let (j, k) = prep.eri.build_jk(ctx, &total)?;
        let j = j.axpy(-0.5, &j)?;
        let k = k.axpy(-0.5, &k)?;
        (j.clone(), k.clone(), j, k)
    };
    let core = prep.h_core.axpy(1.0, &ja.axpy(1.0, &jb)?)?;
    let potential = xc
        .evaluate(ctx, &Density::Unrestricted { alpha: a, beta: b })?
        .fock
        .unwrap();
    let fock = [
        core.axpy(-xc.exact_exchange(), &ka)?
            .axpy(1.0, potential.alpha())?,
        core.axpy(-xc.exact_exchange(), &kb)?
            .axpy(1.0, potential.beta())?,
    ];
    let perturbations = Axis::ALL
        .into_iter()
        .map(|axis| {
            engine.one_electron(
                ctx,
                mol,
                basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let response = if open {
        cpks::solve_uks(
            ctx,
            [&fock[0], &fock[1]],
            [&reference.coefficients[0], &reference.coefficients[1]],
            reference.occupied,
            &prep.eri,
            &perturbations,
            xc,
        )
    } else {
        cpks::solve_rks(
            ctx,
            &fock[0],
            &reference.coefficients[0],
            reference.occupied[0],
            &prep.eri,
            &perturbations,
            xc,
        )
    }?;
    moving_metric::check(
        ctx,
        &prep,
        xc,
        reference,
        &fock,
        &perturbations,
        (&response, open),
    )?;
    Ok(response)
}

fn compare_fields(functional: Box<dyn Functional>, fock: FockBuild, open: bool) {
    let ctx = Ctx::new();
    let mol = molecule(open);
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let xc = XcContribution::new(&ctx, &mol, &basis, functional, GridSettings::coarse()).unwrap();
    let settings = settings(fock);
    let reference = scf(&ctx, &mol, &basis, &xc, settings, open).unwrap();
    let analytic = solve(&ctx, &mol, &basis, &xc, &reference, settings, open).unwrap();
    assert!(analytic.residual <= cpks::TOLERANCE);
    // Gate fixed before the first comparison. Fields and SCF, not a response
    // kernel, produce the independent dipole derivative.
    // Two resolved steps check finite-field convergence without relaxing the
    // gate: the open-shell PBE reference has appreciable curvature at 1e-4.
    let errors = [1e-5, 5e-6].map(|h| {
        let mut maximum = 0.0_f64;
        for axis in 0..3 {
            let values = [-h, h].map(|field| {
                let mut displaced = settings;
                displaced.electric_field[axis] = field;
                let state = scf(&ctx, &mol, &basis, &xc, displaced, open).unwrap();
                let total = state.density[0].axpy(1.0, &state.density[1]).unwrap();
                qemicore_props::dipole::dipole(&ctx, &MdEngine::new(), &mol, &basis, &total)
                    .unwrap()
                    .au
            });
            for (component, &actual) in analytic.tensor[axis].iter().enumerate() {
                let numeric = (values[1][component] - values[0][component]) / (2.0 * h);
                maximum = maximum.max(
                    (actual - numeric).abs() / (3e-5 + 1e-6 * actual.abs().max(numeric.abs())),
                );
            }
        }
        maximum
    });
    assert!(
        errors.iter().all(|&error| error <= 1.0),
        "{} {fock:?} open={open}: {errors:?}",
        xc.name()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn restricted_native_functionals_match_finite_fields() {
    for functional in [
        Box::new(Svwn) as Box<dyn Functional>,
        Box::new(Pbe),
        Box::new(Pbe0),
        Box::new(B3lyp),
    ] {
        compare_fields(functional, FockBuild::Dense, false);
    }
}

#[test]
fn unrestricted_native_functionals_match_finite_fields() {
    for functional in [
        Box::new(Svwn) as Box<dyn Functional>,
        Box::new(Pbe),
        Box::new(Pbe0),
        Box::new(B3lyp),
    ] {
        compare_fields(functional, FockBuild::Dense, true);
    }
}

#[test]
fn hybrid_response_preserves_direct_and_fitted_references() {
    for fock in [
        FockBuild::Direct,
        FockBuild::DensityFitted {
            auxiliary: driver::DEFAULT_AUXILIARY,
        },
    ] {
        for open in [false, true] {
            compare_fields(Box::new(Pbe0), fock, open);
        }
    }
}

#[test]
fn mixture_and_named_hybrid_response_have_identical_thread_bytes() {
    let mol = molecule(false);
    let basis = BasisSet::build("6-31G", &mol).unwrap();
    let ctx = Ctx::new();
    let xc =
        XcContribution::new(&ctx, &mol, &basis, Box::new(Pbe0), GridSettings::coarse()).unwrap();
    let mixture = XcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(Mixture::new("PBE0", 0.25, &[(0.75, "pbe-x"), (1.0, "pbe-c")]).unwrap()),
        GridSettings::coarse(),
    )
    .unwrap();
    let settings = settings(FockBuild::Dense);
    let reference = scf(&ctx, &mol, &basis, &xc, settings, false).unwrap();
    let mut previous = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let response =
            pool.install(|| solve(&ctx, &mol, &basis, &xc, &reference, settings, false).unwrap());
        let bits: Vec<_> = response
            .tensor
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .chain([response.residual.to_bits()])
            .chain(response.iterations.iter().map(|&v| v as u64))
            .collect();
        if let Some(old) = &previous {
            assert_eq!(&bits, old);
        }
        previous = Some(bits);
        let mixed = pool
            .install(|| solve(&ctx, &mol, &basis, &mixture, &reference, settings, false).unwrap());
        for (a, b) in response
            .tensor
            .iter()
            .flatten()
            .zip(mixed.tensor.iter().flatten())
        {
            assert!((a - b).abs() < 1e-10);
        }
    }
}
