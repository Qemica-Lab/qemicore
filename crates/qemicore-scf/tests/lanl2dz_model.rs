//! Native ECP numerical checks and a bounded, observable-matched benchmark.
#[path = "../../qemicore-ints/tests/fixtures/lanl2dz.rs"]
mod fixture;
#[path = "lanl2dz_model/spectroscopy.rs"]
mod spectroscopy;
#[path = "lanl2dz_model/vibration.rs"]
mod vibration;

use qemicore_basis::{BasisSet, ecp::SemilocalEcp};
use qemicore_common::{ctx::Ctx, schema::error_term::ConfidenceBasis};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening,
    relativistic::{ecp, semilocal::Site},
};
use qemicore_mol::{Molecule, Point};
use qemicore_scf::{
    model::{
        self,
        extended::{self, gradient},
    },
    rhf::analytic_model::ModelRhfResult,
    rohf::Convention,
};
use qemicore_tensor::dense::Matrix;

const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};

fn settings() -> extended::Settings {
    extended::Settings {
        envelope: ENVELOPE,
        scf: model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..model::Settings::default()
        },
    }
}

fn gradient_settings() -> gradient::Settings {
    gradient::Settings {
        envelope: ENVELOPE,
        ..gradient::Settings::default()
    }
}

fn molecule(distance: f64) -> (Molecule, BasisSet) {
    fixture::molecule(distance, Point::bohr(0., 0., 0.))
}

fn models() -> [SemilocalEcp; 2] {
    [fixture::potential(11), fixture::potential(17)]
}

fn sites(models: &[SemilocalEcp]) -> Vec<Site<'_>> {
    models
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

fn run(ctx: &Ctx, distance: f64) -> ModelRhfResult {
    let (mol, basis) = molecule(distance);
    let models = models();
    let result = extended::run_rhf(ctx, &mol, &basis, &sites(&models), settings()).unwrap();
    assert_eq!(result.envelope, ENVELOPE);
    result.result
}

fn one(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, op: OneElectronOperator) -> Matrix<f64> {
    MdEngine
        .one_electron(ctx, mol, basis, op, Derivative::Value)
        .unwrap()
}

fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    (0..a.rows())
        .flat_map(|i| (0..a.cols()).map(move |j| a.get(i, j) * b.get(j, i)))
        .sum()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:e} != {b:e}; tolerance {tolerance:e}"
    );
}

fn density(p: &Matrix<f64>, s: &Matrix<f64>, electrons: f64, weight: f64) {
    close(trace(p, s), electrons, 1e-9);
    let psp = p.matmul(s).unwrap().matmul(p).unwrap();
    assert!(psp.axpy(-weight, p).unwrap().norm() < 1e-8);
}

fn reconstructed_energy(
    ctx: &Ctx,
    basis: &BasisSet,
    h: &Matrix<f64>,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    ions: f64,
) -> f64 {
    let p = alpha.axpy(1., beta).unwrap();
    let eri = MdEngine
        .eri_dense(ctx, basis, Screening::default(), Derivative::Value)
        .unwrap();
    let n = basis.n_functions();
    let mut energy = ions + trace(&p, h);
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                for d in 0..n {
                    energy += 0.5
                        * (p.get(a, b) * p.get(c, d)
                            - alpha.get(a, c) * alpha.get(b, d)
                            - beta.get(a, c) * beta.get(b, d))
                        * eri[((a * n + b) * n + c) * n + d];
                }
            }
        }
    }
    energy
}

#[test]
fn nacl_rhf_curve_reconstructs_valence_density_and_total_energy() {
    assert!(fixture::NOTICE.contains("POSSIBILITY OF SUCH DAMAGE."));
    assert!(fixture::PROVENANCE.contains("10.1063/1.448800"));
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    for distance in [4., 4.5, 5.] {
        let (mol, basis) = molecule(distance);
        let got = run(&ctx, distance);
        let s = one(&ctx, &mol, &basis, OneElectronOperator::Overlap);
        let h = one(&ctx, &mol, &basis, OneElectronOperator::Kinetic)
            .axpy(1., &got.model.hamiltonian.attraction)
            .unwrap();
        density(&got.scf.density, &s, 8., 2.);
        let half = got.scf.density.axpy(-0.5, &got.scf.density).unwrap();
        close(
            reconstructed_energy(&ctx, &basis, &h, &half, &half, 7. / distance),
            got.scf.energy_total,
            1e-9,
        );
        assert_eq!(got.scf.n_occupied, 4);
        assert_eq!(got.scf.coefficients.cols(), 16);
        assert!(got.scf.residual < 1e-11);
        assert_eq!(got.model.hamiltonian.effective_charges, [1, 7]);
        assert_eq!(got.model.hamiltonian.removed_core_electrons, 20);
        assert_eq!(mol.n_electrons().unwrap(), 28);
        assert!(got.scf.stability.is_none());
        assert_eq!(got.scf.budget.basis(), Some(ConfidenceBasis::Heuristic));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn nacl_rhf_stationary_gradient_matches_two_step_energy_differences() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mol, basis) = molecule(4.5);
    let models = models();
    let sites = sites(&models);
    let full = gradient::rhf(&ctx, &mol, &basis, &sites, gradient_settings()).unwrap();
    assert_eq!(full.envelope, ENVELOPE);
    let full = full.result;
    close(
        full.reference.scf.energy_total,
        run(&ctx, 4.5).scf.energy_total,
        1e-9,
    );
    for step in [4e-4, 2e-4] {
        let fd = (run(&ctx, 4.5 + step).scf.energy_total - run(&ctx, 4.5 - step).scf.energy_total)
            / (2. * step);
        close(fd, full.gradient[1][2], 1e-6);
    }
    for axis in 0..3 {
        close(full.gradient[0][axis] + full.gradient[1][axis], 0., 1e-10);
    }
    assert!(full.gradient[1][2].abs() > 1e-4);
    assert!(
        full.energy_consistency_change
            .iter()
            .flatten()
            .all(|&x| x < 1e-9)
    );
    let along = gradient::rhf_directional(
        &ctx,
        &mol,
        &basis,
        &sites,
        &[[0.; 3], [0., 0., 1.]],
        gradient_settings(),
    )
    .unwrap();
    close(along.result.derivative, full.gradient[1][2], 1e-9);
    let (moved, moved_basis) = fixture::molecule(4.5, Point::bohr(1., -2., 0.5));
    let shifted = gradient::rhf_directional(
        &ctx,
        &moved,
        &moved_basis,
        &sites,
        &[[0.; 3], [0., 0., 1.]],
        gradient_settings(),
    )
    .unwrap();
    close(
        shifted.result.reference.scf.energy_total,
        full.reference.scf.energy_total,
        1e-10,
    );
    close(shifted.result.derivative, along.result.derivative, 1e-10);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nacl_closed_shell_spin_families_match_rhf_energy_density_and_derivative() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mol, basis) = molecule(4.5);
    let models = models();
    let sites = sites(&models);
    let direction = [[0.; 3], [0., 0., 1.]];
    let rhf =
        gradient::rhf_directional(&ctx, &mol, &basis, &sites, &direction, gradient_settings())
            .unwrap()
            .result;
    let s = one(&ctx, &mol, &basis, OneElectronOperator::Overlap);
    let uhf =
        gradient::uhf_directional(&ctx, &mol, &basis, &sites, &direction, gradient_settings())
            .unwrap()
            .result;
    close(
        uhf.reference.energy_total(),
        rhf.reference.scf.energy_total,
        1e-9,
    );
    close(uhf.derivative, rhf.derivative, 1e-8);
    density(&uhf.reference.alpha().density, &s, 4., 1.);
    density(&uhf.reference.beta().density, &s, 4., 1.);
    assert!(
        uhf.reference
            .alpha()
            .density
            .axpy(1., &uhf.reference.beta().density)
            .unwrap()
            .axpy(-1., &rhf.reference.scf.density)
            .unwrap()
            .norm()
            < 1e-8
    );
    close(uhf.reference.s_squared(), 0., 1e-9);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let rohf = gradient::rohf_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &direction,
            gradient_settings(),
            convention,
        )
        .unwrap()
        .result;
        close(
            rohf.reference.energy_total(),
            rhf.reference.scf.energy_total,
            1e-9,
        );
        close(rohf.derivative, rhf.derivative, 1e-8);
        density(rohf.reference.density_alpha(), &s, 4., 1.);
        density(rohf.reference.density_beta(), &s, 4., 1.);
        assert!(
            rohf.reference
                .density_alpha()
                .axpy(1., rohf.reference.density_beta())
                .unwrap()
                .axpy(-1., &rhf.reference.scf.density)
                .unwrap()
                .norm()
                < 1e-8
        );
        assert_eq!(rohf.reference.convention(), convention);
    }
    assert!(ctx.memory().used() > 0);
    drop(uhf);
    assert_eq!(ctx.memory().used(), 0);
}

// Independent 2x2 generalized secular equation, not the SCF eigensolver.
fn lowest(h: &Matrix<f64>, s: &Matrix<f64>, i: usize, j: usize) -> f64 {
    let a = s.get(i, i) * s.get(j, j) - s.get(i, j).powi(2);
    let b =
        -(h.get(i, i) * s.get(j, j) + h.get(j, j) * s.get(i, i) - 2. * h.get(i, j) * s.get(i, j));
    let c = h.get(i, i) * h.get(j, j) - h.get(i, j).powi(2);
    assert!(a > 0.);
    (-b - (b * b - 4. * a * c).sqrt()) / (2. * a)
}

#[test]
fn sodium_one_electron_spin_states_match_exact_atomic_secular_equation() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mol, basis) = fixture::atom(11);
    let model = fixture::potential(11);
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    let h = one(&ctx, &mol, &basis, OneElectronOperator::Kinetic)
        .axpy(1., &exact.attraction)
        .unwrap();
    let s = one(&ctx, &mol, &basis, OneElectronOperator::Overlap);
    let expected = lowest(&h, &s, 0, 1);
    assert!(lowest(&h, &s, 2, 5) > expected + 1e-3);
    let sites = [Site {
        atom: 0,
        potential: &model,
    }];
    let u = gradient::uhf(&ctx, &mol, &basis, &sites, gradient_settings())
        .unwrap()
        .result;
    close(u.reference.energy_total(), expected, 2e-10);
    density(&u.reference.alpha().density, &s, 1., 1.);
    close(u.reference.beta().density.norm(), 0., 1e-12);
    assert!(u.gradient[0].iter().all(|x| x.abs() < 1e-11));
    close(u.reference.s_squared(), 0.75, 1e-10);
    for convention in [Convention::Roothaan, Convention::Davidson] {
        let r = gradient::rohf(&ctx, &mol, &basis, &sites, gradient_settings(), convention)
            .unwrap()
            .result;
        close(r.reference.energy_total(), expected, 2e-10);
        assert_eq!(
            (
                r.reference.occupation().alpha,
                r.reference.occupation().beta
            ),
            (1, 0)
        );
        density(r.reference.density_alpha(), &s, 1., 1.);
        assert!(r.gradient[0].iter().all(|x| x.abs() < 1e-11));
    }
    drop(u);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nacl_worker_and_site_order_preserve_rhf_matrices_and_energy() {
    let ctx = Ctx::new();
    let reference = run(&ctx, 4.5);
    let (mol, basis) = molecule(4.5);
    let models = models();
    let mut sites = sites(&models);
    sites.reverse();
    for workers in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                extended::run_rhf(&ctx, &mol, &basis, &sites, settings())
                    .unwrap()
                    .result
            });
        assert_eq!(
            got.scf.energy_total.to_bits(),
            reference.scf.energy_total.to_bits()
        );
        assert_eq!(got.scf.residual.to_bits(), reference.scf.residual.to_bits());
        assert_eq!(got.scf.iterations, reference.scf.iterations);
        assert_eq!(
            got.scf.energy_electronic.to_bits(),
            reference.scf.energy_electronic.to_bits()
        );
        assert_eq!(
            got.scf.energy_nuclear.to_bits(),
            reference.scf.energy_nuclear.to_bits()
        );
        assert_eq!(
            got.scf
                .orbital_energies
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            reference
                .scf
                .orbital_energies
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(got.model.refinement, reference.model.refinement);
        for (a, b) in [
            (&got.scf.density, &reference.scf.density),
            (&got.scf.coefficients, &reference.scf.coefficients),
            (
                &got.model.hamiltonian.attraction,
                &reference.model.hamiltonian.attraction,
            ),
        ] {
            assert_eq!(
                a.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nacl_keeps_domain_occupation_nonconvergence_and_resource_refusals() {
    let (mol, basis) = molecule(4.5);
    let models = models();
    let sites = sites(&models);
    let ctx = Ctx::new();
    let mut short = settings();
    short.scf.max_iterations = 1;
    assert_eq!(
        extended::run_rhf(&ctx, &mol, &basis, &sites, short)
            .unwrap_err()
            .code(),
        "SCF_NO_CONV"
    );
    let mut narrow = settings();
    narrow.envelope.scaled_displacement = 128;
    assert_eq!(
        extended::run_rhf(&ctx, &mol, &basis, &sites, narrow)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let (open, open_basis) = cation(4.5);
    assert_eq!(
        extended::run_rhf(&ctx, &open, &open_basis, &sites, settings())
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let low = Ctx::new().with_memory_limit(1);
    assert_eq!(
        gradient::rhf(&low, &mol, &basis, &sites, gradient_settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        gradient::uhf(&ctx, &mol, &basis, &sites, gradient_settings())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(low.memory().used(), 0);
}

fn cation(distance: f64) -> (Molecule, BasisSet) {
    let (mol, basis) = molecule(distance);
    (Molecule::new(mol.atoms, 1, 2).unwrap(), basis)
}

fn cation_energy(ctx: &Ctx, distance: f64, convention: Option<Convention>) -> f64 {
    let (mol, basis) = cation(distance);
    let models = models();
    let sites = sites(&models);
    if let Some(convention) = convention {
        extended::run_rohf(ctx, &mol, &basis, &sites, settings(), convention)
            .unwrap()
            .result
            .energy_total()
    } else {
        extended::run_uhf(ctx, &mol, &basis, &sites, settings())
            .unwrap()
            .result
            .energy_total()
    }
}

fn check_open_state(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    terms: &qemicore_ints::relativistic::semilocal::analytic::Terms,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    energy: f64,
) {
    let s = one(ctx, mol, basis, OneElectronOperator::Overlap);
    density(alpha, &s, 4., 1.);
    density(beta, &s, 3., 1.);
    let h = one(ctx, mol, basis, OneElectronOperator::Kinetic)
        .axpy(1., &terms.hamiltonian.attraction)
        .unwrap();
    close(
        reconstructed_energy(
            ctx,
            basis,
            &h,
            alpha,
            beta,
            terms.hamiltonian.nuclear_repulsion,
        ),
        energy,
        1e-9,
    );
    assert_eq!(
        (
            terms.hamiltonian.occupation.alpha,
            terms.hamiltonian.occupation.beta
        ),
        (4, 3)
    );
    assert_eq!(mol.n_electrons().unwrap(), 27);
}

#[test]
fn nacl_cation_open_shell_states_and_stationary_derivatives_are_consistent() {
    let ctx = Ctx::new().with_memory_limit(128 << 20);
    let (mol, basis) = cation(4.5);
    let models = models();
    let sites = sites(&models);
    for convention in [None, Some(Convention::Roothaan), Some(Convention::Davidson)] {
        let (energy, derivative) = if let Some(convention) = convention {
            let got = gradient::rohf(&ctx, &mol, &basis, &sites, gradient_settings(), convention)
                .unwrap()
                .result;
            let r = &got.reference;
            check_open_state(
                &ctx,
                &mol,
                &basis,
                r.model(),
                r.density_alpha(),
                r.density_beta(),
                r.energy_total(),
            );
            assert_eq!(r.convention(), convention);
            translated_gradient(&got.gradient, &got.energy_consistency_change);
            (r.energy_total(), got.gradient[1][2])
        } else {
            let got = gradient::uhf(&ctx, &mol, &basis, &sites, gradient_settings())
                .unwrap()
                .result;
            let r = &got.reference;
            check_open_state(
                &ctx,
                &mol,
                &basis,
                r.model(),
                &r.alpha().density,
                &r.beta().density,
                r.energy_total(),
            );
            translated_gradient(&got.gradient, &got.energy_consistency_change);
            (r.energy_total(), got.gradient[1][2])
        };
        close(energy, cation_energy(&ctx, 4.5, convention), 1e-9);
        assert!(derivative.abs() > 1e-4);
        for step in [4e-4, 2e-4] {
            let fd = (cation_energy(&ctx, 4.5 + step, convention)
                - cation_energy(&ctx, 4.5 - step, convention))
                / (2. * step);
            close(fd, derivative, 1e-6);
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn translated_gradient(gradient: &[[f64; 3]], consistency: &[[f64; 3]]) {
    assert_eq!(gradient.len(), 2);
    for (&a, &b) in gradient[0].iter().zip(&gradient[1]) {
        close(a + b, 0., 1e-10);
    }
    assert!(consistency.iter().flatten().all(|&x| x < 1e-9));
}

fn bond_state(ctx: &Ctx, distance: f64, envelope: extended::Envelope) -> (f64, f64) {
    let (mol, basis) = molecule(distance);
    let models = models();
    let got = gradient::rhf_directional(
        ctx,
        &mol,
        &basis,
        &sites(&models),
        &[[0.; 3], [0., 0., 1.]],
        gradient::Settings {
            envelope,
            ..gradient_settings()
        },
    )
    .unwrap();
    assert_eq!(got.envelope, envelope);
    assert!(got.result.energy_consistency_change < 1e-9);
    let state = (got.result.reference.scf.energy_total, got.result.derivative);
    assert!(state.0.is_finite() && state.1.is_finite());
    assert_eq!(ctx.memory().used(), 0);
    state
}

#[test]
fn nacl_local_bond_minimum_and_isotope_harmonics_are_numerically_resolved() {
    use qemicore_common::units::{
        BOHR_PER_ANGSTROM, ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE,
    };
    use qemicore_mol::isotope;

    let ctx = Ctx::new().with_memory_limit(128 << 20);
    // This bracket and every numerical gate are declared before evaluation.
    // Failure is not permission to widen coverage or relabel a cycle limit.
    let (mut left, mut right) = (4., 5.);
    let (left_energy, left_force) = bond_state(&ctx, left, ENVELOPE);
    let (right_energy, right_force) = bond_state(&ctx, right, ENVELOPE);
    assert!(left_force < 0. && right_force > 0.);
    for _ in 0..20 {
        let middle = 0.5 * (left + right);
        let (_, derivative) = bond_state(&ctx, middle, ENVELOPE);
        if derivative < 0. {
            left = middle;
        } else {
            right = middle;
        }
    }
    assert!(right - left < 1e-6);
    let distance = 0.5 * (left + right);
    let (energy, derivative) = bond_state(&ctx, distance, ENVELOPE);
    assert!(derivative.abs() < 2e-7);
    assert!(energy < left_energy && energy < right_energy);
    // The value-only solver is independent of derivative-mesh assembly.
    let value_energy = run(&ctx, distance).scf.energy_total;
    close(energy, value_energy, 1e-9);
    let larger = extended::Envelope {
        scaled_displacement: 512,
        ..ENVELOPE
    };
    // The doubled panel envelope requires more admitted workspace; do not
    // change or bypass the production admission check to fit the base budget.
    let larger_ctx = Ctx::new().with_memory_limit(256 << 20);
    let (larger_energy, larger_derivative) = bond_state(&larger_ctx, distance, larger);
    close(larger_energy, energy, 1e-9);
    close(larger_derivative, derivative, 1e-9);

    let mut curvatures = [0.; 2];
    for (curvature, step) in curvatures.iter_mut().zip([4e-3, 2e-3]) {
        let (_, minus) = bond_state(&ctx, distance - step, ENVELOPE);
        let (_, plus) = bond_state(&ctx, distance + step, ENVELOPE);
        *curvature = (plus - minus) / (2. * step);
        assert!(curvature.is_finite() && *curvature > 0.);
    }
    close(curvatures[0], curvatures[1], 2e-6);
    for step in [1e-2, 5e-3] {
        let minus = run(&ctx, distance - step).scf.energy_total;
        let plus = run(&ctx, distance + step).scf.energy_total;
        assert!(minus > value_energy && plus > value_energy);
        let energy_curvature = (plus - 2. * value_energy + minus) / (step * step);
        close(energy_curvature, curvatures[1], 5e-6);
    }

    // Reuse licensed neutral-atom masses, not mass numbers or average chlorine.
    // This BO harmonic estimate is not an observed anharmonic fundamental.
    assert!(isotope::NOTICE.contains("10.1088/1674-1137/abddaf"));
    let sodium = isotope::lookup(11, 23).unwrap().mass_u;
    let mut frequencies = [0.; 2];
    let mut reduced_masses = [0.; 2];
    for (index, mass_number) in [35, 37].into_iter().enumerate() {
        let chlorine = isotope::lookup(17, mass_number).unwrap().mass_u;
        let reduced_mass = sodium * chlorine / (sodium + chlorine) * ELECTRON_MASSES_PER_U;
        reduced_masses[index] = reduced_mass;
        let frequency = (curvatures[1] / reduced_mass).sqrt() * WAVENUMBERS_PER_HARTREE;
        let coarse = (curvatures[0] / reduced_mass).sqrt() * WAVENUMBERS_PER_HARTREE;
        assert!(frequency.is_finite() && frequency > 0.);
        close(coarse, frequency, 0.02);
        frequencies[index] = frequency;
        println!(
            "native RHF/LANL2DZ Na-23/Cl-{mass_number}: r={:.9} bohr ({:.9} A), \
             bracket_width={:.3e} bohr, E={energy:.12} Ha, dE/dr={derivative:.3e} Ha/bohr, \
             curvature={:.9} Ha/bohr^2, curvature_step_change={:.3e}, \
             harmonic={frequency:.6} cm^-1; numerical characterization, not a physical accuracy certificate",
            distance,
            distance / BOHR_PER_ANGSTROM,
            right - left,
            curvatures[1],
            (curvatures[1] - curvatures[0]).abs(),
        );
    }
    assert!(frequencies[1] < frequencies[0]);
    close(
        frequencies[1] / frequencies[0],
        (reduced_masses[0] / reduced_masses[1]).sqrt(),
        1e-14,
    );
    // Different observables: do not subtract or fit an accuracy tolerance.
    println!(
        "separate archived ExoMol/Barton 23Na35Cl J=0 v=1-minus-v=0 \
         anharmonic term difference={:.6} cm^-1 (DOI 10.5281/zenodo.5717023); \
         not a harmonic curvature target or an allowed J=0-to-J=0 dipole line",
        spectroscopy::fundamental_cm(),
    );
    assert_eq!(ctx.memory().used(), 0);
}
