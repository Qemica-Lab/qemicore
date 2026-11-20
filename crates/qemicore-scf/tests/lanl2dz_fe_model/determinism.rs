use super::{
    BasisSet, Convention, Ctx, Matrix, Molecule, Point, SemilocalEcp, analytic, extended, fixture,
    settings, sites,
};

#[derive(Debug, PartialEq)]
struct Snapshot {
    energy: u64,
    residual: u64,
    iterations: u32,
    alpha: Vec<u64>,
    beta: Vec<u64>,
    attraction: Vec<u64>,
    refinement: Vec<analytic::Refinement>,
}

fn snapshot(
    energy: f64,
    residual: f64,
    iterations: u32,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    model: &analytic::Terms,
) -> Snapshot {
    let bits = |m: &Matrix<f64>| m.as_slice().iter().map(|x| x.to_bits()).collect();
    Snapshot {
        energy: energy.to_bits(),
        residual: residual.to_bits(),
        iterations,
        alpha: bits(alpha),
        beta: bits(beta),
        attraction: bits(&model.hamiltonian.attraction),
        refinement: model.refinement.clone(),
    }
}

fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    models: &[SemilocalEcp],
    convention: Option<Convention>,
    reverse: bool,
) -> Snapshot {
    let mut sites = sites(models);
    if reverse {
        sites.reverse();
    }
    if let Some(convention) = convention {
        let r = extended::run_rohf(ctx, mol, basis, &sites, settings(), convention)
            .unwrap()
            .result;
        snapshot(
            r.energy_total(),
            r.residual(),
            r.iterations(),
            r.density_alpha(),
            r.density_beta(),
            r.model(),
        )
    } else {
        let u = extended::run_uhf(ctx, mol, basis, &sites, settings())
            .unwrap()
            .result;
        snapshot(
            u.energy_total(),
            u.residual(),
            u.iterations(),
            &u.alpha().density,
            &u.beta().density,
            u.model(),
        )
    }
}

#[test]
fn all_fecl_spin_families_preserve_complete_reference_bits_across_workers_and_site_order() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::molecule(4.5, Point::bohr(0., 0., 0.));
    let models = [fixture::potential(26), fixture::potential(17)];
    for convention in [None, Some(Convention::Roothaan), Some(Convention::Davidson)] {
        let mut expected = None;
        for workers in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| run(&ctx, &mol, &basis, &models, convention, workers != 1));
            assert_eq!(ctx.memory().used(), 0);
            if let Some(expected) = &expected {
                assert_eq!(&got, expected);
            } else {
                expected = Some(got);
            }
        }
    }
}
