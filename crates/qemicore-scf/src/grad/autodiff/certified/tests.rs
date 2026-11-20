use super::*;
use qemicore_ints::Screening;
use qemicore_mol::io::{Format, parse};

const WATER: &str = "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";
/// The floor every passing test asks for: three orders above [`MIN_FLOOR`] and
/// well below the smallest eigenvalue of any fixture here.
const FLOOR: f64 = 1e-3;

fn molecule(xyz: &str, charge: i32, basis: &str) -> (Molecule, BasisSet) {
    let mol = parse(xyz, Format::Xyz, charge, 1).unwrap();
    let basis = BasisSet::build(basis, &mol).unwrap();
    (mol, basis)
}

/// The three fixtures of the differences test: neutral and charged diatomics
/// with three rotations each, and water with ten.
fn fixtures() -> [(Molecule, BasisSet); 3] {
    [
        molecule("2\n\nH 0 0 0\nH 0.2 0.1 0.74\n", 0, "6-31G"),
        molecule("2\n\nHe 0 0 0\nH 0.1 0.2 0.85\n", 1, "6-31G"),
        molecule(WATER, 0, "STO-3G"),
    ]
}

/// The RHF energy as a function of the orbital rotation, written from the
/// integrals alone. Nothing here calls the second-order module: the energy is
/// two brute-force four-index sums over an unscreened array, and its curvature
/// is taken by differences.
struct Functional {
    n: usize,
    occupied: usize,
    core: Matrix<f64>,
    eri: Vec<f64>,
    orbitals: Matrix<f64>,
}

impl Functional {
    fn new(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Self {
        let reference =
            crate::rhf::run(ctx, mol, basis, &MdEngine, super::super::settings()).unwrap();
        let one = |operator| {
            MdEngine
                .one_electron(ctx, mol, basis, operator, Derivative::Value)
                .unwrap()
        };
        Self {
            n: basis.n_functions(),
            occupied: reference.n_occupied,
            core: one(OneElectronOperator::Kinetic)
                .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
                .unwrap(),
            eri: MdEngine
                .eri_dense(ctx, basis, Screening { threshold: 0.0 }, Derivative::Value)
                .unwrap(),
            orbitals: reference.coefficients,
        }
    }

    fn rotations(&self) -> usize {
        self.occupied * (self.n - self.occupied)
    }

    /// `G(P) = J(P) − K(P)/2` from `(μν|λσ)` at `((μ·n + ν)·n + λ)·n + σ`.
    fn two_electron(&self, density: &Matrix<f64>) -> Matrix<f64> {
        let n = self.n;
        let at = |p: usize, q: usize, r: usize, s: usize| self.eri[((p * n + q) * n + r) * n + s];
        let mut g = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..n {
                let mut sum = 0.0;
                for r in 0..n {
                    for s in 0..n {
                        sum += density.get(r, s) * (at(p, q, r, s) - 0.5 * at(p, r, q, s));
                    }
                }
                g.set(p, q, sum);
            }
        }
        g
    }

    fn density(&self, orbitals: &Matrix<f64>) -> Matrix<f64> {
        let mut density = Matrix::zeros(self.n, self.n);
        for p in 0..self.n {
            for q in 0..self.n {
                let mut sum = 0.0;
                for i in 0..self.occupied {
                    sum += orbitals.get(p, i) * orbitals.get(q, i);
                }
                density.set(p, q, 2.0 * sum);
            }
        }
        density
    }

    /// Electronic energy of `C exp(K)`, `K_ai = κ_ai = −K_ia`, with `κ` in the
    /// column-major order of the `n_virtual × n_occupied` block.
    fn energy(&self, kappa: &[f64]) -> f64 {
        let n_virtual = self.n - self.occupied;
        let mut generator = Matrix::zeros(self.n, self.n);
        for (index, &value) in kappa.iter().enumerate() {
            let (a, i) = (self.occupied + index % n_virtual, index / n_virtual);
            generator.set(a, i, value);
            generator.set(i, a, -value);
        }
        let rotated = self
            .orbitals
            .matmul(&linalg::expm_skew(&generator).unwrap())
            .unwrap();
        let density = self.density(&rotated);
        let g = self.two_electron(&density);
        let mut energy = 0.0;
        for p in 0..self.n {
            for q in 0..self.n {
                energy += density.get(p, q) * (self.core.get(p, q) + 0.5 * g.get(p, q));
            }
        }
        energy
    }

    /// The Hessian by second central differences at one step.
    fn differences(&self, step: f64) -> Matrix<f64> {
        let d = self.rotations();
        let at = |shifts: &[(usize, f64)]| {
            let mut kappa = vec![0.0; d];
            for &(index, sign) in shifts {
                kappa[index] += sign * step;
            }
            self.energy(&kappa)
        };
        let centre = at(&[]);
        let mut hessian = Matrix::zeros(d, d);
        for p in 0..d {
            let diagonal = (at(&[(p, 1.0)]) - 2.0 * centre + at(&[(p, -1.0)])) / (step * step);
            hessian.set(p, p, diagonal);
            for q in 0..p {
                let mixed = (at(&[(p, 1.0), (q, 1.0)])
                    - at(&[(p, 1.0), (q, -1.0)])
                    - at(&[(p, -1.0), (q, 1.0)])
                    + at(&[(p, -1.0), (q, -1.0)]))
                    / (4.0 * step * step);
                hessian.set(p, q, mixed);
                hessian.set(q, p, mixed);
            }
        }
        hessian
    }

    /// The iterative solver, tightened until it is not merely a bound, on a
    /// Fock matrix rebuilt here from the unscreened array. It applies the same
    /// Hessian action as the code under test: agreement with it checks the
    /// dense materialization and eigensolver, not the action.
    fn davidson(&self, ctx: &Ctx, tolerance: f64) -> crate::stability::Mode {
        let density = self.density(&self.orbitals);
        let fock = self.core.axpy(1.0, &self.two_electron(&density)).unwrap();
        let eri = Repulsion::Dense(self.eri.clone());
        let problem = soscf::Rhf::new(ctx, &fock, &self.orbitals, self.occupied, &eri).unwrap();
        let mode = crate::stability::lowest_mode(ctx, &problem, 200, tolerance).unwrap();
        assert!(mode.converged, "{} iterations", mode.iterations);
        mode
    }

    /// Curvature of the energy along one unit rotation, by Richardson-
    /// extrapolated second central differences: five brute-force energies and
    /// no Hessian action. For any unit direction this is a Rayleigh quotient of
    /// the true Hessian, so it bounds the true lowest eigenvalue from above.
    fn curvature_along(&self, direction: &[f64], step: f64) -> f64 {
        assert_eq!(direction.len(), self.rotations());
        let norm: f64 = direction.iter().map(|x| x * x).sum();
        assert!((norm - 1.0).abs() < 1e-12, "{norm}");
        let at = |scale: f64| {
            let kappa: Vec<f64> = direction.iter().map(|x| scale * x).collect();
            self.energy(&kappa)
        };
        let centre = at(0.0);
        let second = |h: f64| (at(h) - 2.0 * centre + at(-h)) / (h * h);
        (4.0 * second(step) - second(2.0 * step)) / 3.0
    }

    /// Lowest eigenvalue of the Richardson-extrapolated difference Hessian.
    fn lowest_by_differences(&self, ctx: &Ctx, step: f64) -> f64 {
        let (fine, coarse) = (self.differences(step), self.differences(2.0 * step));
        let d = self.rotations();
        let mut hessian = Matrix::zeros(d, d);
        for p in 0..d {
            for q in 0..d {
                hessian.set(p, q, (4.0 * fine.get(p, q) - coarse.get(p, q)) / 3.0);
            }
        }
        linalg::eigh(ctx, &hessian).unwrap().0[0]
    }
}

#[test]
fn lowest_eigenvalue_matches_energy_second_differences_and_davidson() {
    let ctx = Ctx::new();
    for (mol, basis) in fixtures() {
        let got = gradient(&ctx, &mol, &basis, Controls { floor: FLOOR }).unwrap();
        let certificate = got.certificate;
        let functional = Functional::new(&ctx, &mol, &basis);
        assert_eq!(certificate.rotations, functional.rotations());
        assert_eq!(certificate.floor.to_bits(), FLOOR.to_bits());
        assert!(certificate.lowest_internal > FLOOR);
        assert!(certificate.residual < 1e-11);
        // The exact Hessian is symmetric; what is measured is rounding.
        assert!(certificate.asymmetry < 1e-12, "{}", certificate.asymmetry);
        // Gate 1e-7 Ha/rad². At steps 4e-3 and 8e-3 rad the extrapolated
        // remainder is fourth order in the step, and the rounding of an energy
        // below 100 Ha divided by the squared step is under 1e-8; the measured
        // agreement is 1e-10 to 8e-9. Unextrapolated differences at 4e-3 miss
        // by 1e-5, and a wrong factor of two anywhere in the scale convention
        // of the rotation parameters is an error of order one.
        let want = functional.lowest_by_differences(&ctx, 4e-3);
        assert!(
            (certificate.lowest_internal - want).abs() < 1e-7,
            "dense {} vs differences {want}",
            certificate.lowest_internal
        );

        let davidson = functional.davidson(&ctx, 1e-10).eigenvalue;
        assert!(
            (certificate.lowest_internal - davidson).abs() < 1e-8,
            "dense {} vs Davidson {davidson}",
            certificate.lowest_internal
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn a_real_hessian_past_the_jacobi_limit_agrees_inside_an_accounted_quota() {
    // Water/6-31G*: enough rotations for the tridiagonal eigensolver on a real
    // spectrum spanning core and valence curvatures, and enough integrals for
    // the certificate's reservation to be charged rather than waived.
    let (mol, basis) = molecule(WATER, 0, "6-31G*");
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let work = ctx.reserve_memory(WORKSPACE_BYTES).unwrap();
    let mut reference = crate::rhf::run(
        &work,
        &mol,
        &basis,
        &MdEngine,
        crate::ScfSettings {
            keep_integrals: true,
            ..super::super::settings()
        },
    )
    .unwrap();
    let certificate = certify(&work, &mol, &basis, &mut reference, FLOOR).unwrap();
    assert!(reference.eri.is_none());
    assert!(certificate.rotations > 32 && certificate.rotations <= MAX_ROTATIONS);
    assert!(
        certificate_bytes(basis.n_functions(), certificate.rotations)
            >= qemicore_common::ctx::MemoryBudget::THRESHOLD
    );
    assert!(certificate.asymmetry < 1e-12, "{}", certificate.asymmetry);
    // The reference is rebuilt under its own budget: this one is fully held.
    // At seventy rotations the iterative solver stops extending its subspace
    // near a residual of 1e-6, so that is the tolerance it is asked for; its
    // value is then a Ritz value a few 1e-13 above the dense one.
    let free = Ctx::new();
    let functional = Functional::new(&free, &mol, &basis);
    let mode = functional.davidson(&free, 1e-6);
    let davidson = mode.eigenvalue;
    assert!(
        (certificate.lowest_internal - davidson).abs() < 1e-8,
        "dense {} vs Davidson {davidson}",
        certificate.lowest_internal
    );
    // A Ritz value bounds the lowest eigenvalue from above.
    assert!(certificate.lowest_internal <= davidson + 1e-10);
    // The comparison above shares the Hessian action with the code under test.
    // This one does not: the brute-force energy must have the certified
    // curvature along the mode the action calls lowest. A Ritz vector with
    // residual 1e-6 has a Rayleigh quotient within 1e-12 of its eigenvalue, so
    // the 1e-7 gate of the difference test applies. It is one direction, not a
    // spectrum: a lower mode of the true Hessian that the action did not
    // contain would not show here. Full difference Hessians stop at the 21
    // rotations of the saddle test.
    let curvature = functional.curvature_along(mode.direction[0].as_slice(), 4e-3);
    assert!(
        (certificate.lowest_internal - curvature).abs() < 1e-7,
        "dense {} vs energy curvature {curvature}",
        certificate.lowest_internal
    );
    assert_eq!(work.memory().used(), 0);
    drop(work);
    assert_eq!(ctx.memory().used(), 0);
}

/// Sixteen helium atoms on a slightly perturbed 4×2×2 grid, in Å. In 6-31G
/// that is every bound of the proof domain at once: 32 AOs in 32 shells, 16
/// occupied and 16 virtual orbitals, so exactly [`MAX_ROTATIONS`] rotations.
fn helium_cluster() -> (Molecule, BasisSet) {
    use std::fmt::Write as _;
    let mut xyz = String::from("16\n\n");
    for k in 0..16_usize {
        let shift = |axis: usize| 0.01 * ((k * 7 + axis * 3) % 5) as f64 - 0.02;
        let x = 2.1 * (k % 4) as f64 + shift(0);
        let y = 2.3 * ((k / 4) % 2) as f64 + shift(1);
        let z = 2.0 * (k / 8) as f64 + shift(2);
        writeln!(xyz, "He {x} {y} {z}").unwrap();
    }
    molecule(&xyz, 0, "6-31G")
}

#[test]
fn the_largest_admitted_layout_certifies_inside_one_workspace() {
    let (mol, basis) = helium_cluster();
    assert_eq!(mol.len(), 16);
    assert_eq!(basis.n_functions(), 32);
    assert_eq!(basis.shells.len(), 32);
    qemicore_ints::autodiff::validate(&mol, &basis).unwrap();
    // The caller's whole budget is the one workspace, as in `gradient`.
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let work = ctx.reserve_memory(WORKSPACE_BYTES).unwrap();
    let mut reference = crate::rhf::run(
        &work,
        &mol,
        &basis,
        &MdEngine,
        crate::ScfSettings {
            keep_integrals: true,
            ..super::super::settings()
        },
    )
    .unwrap();
    super::super::require_full_rank(&reference, &basis).unwrap();
    let certificate = certify(&work, &mol, &basis, &mut reference, FLOOR).unwrap();
    assert!(reference.eri.is_none());
    assert_eq!(certificate.rotations, MAX_ROTATIONS);
    assert_eq!(
        certificate_bytes(basis.n_functions(), certificate.rotations),
        11_665_408
    );
    assert!(certificate.lowest_internal.is_finite() && certificate.lowest_internal > FLOOR);
    assert!(certificate.asymmetry < 1e-12, "{}", certificate.asymmetry);
    assert_eq!(work.memory().used(), 0);

    // The third phase at this layout: one of the 48 dual passes `contract`
    // would make, through the same call and in the same workspace, against
    // the analytic gradient at the neighbouring water gate. Every pass
    // reserves the same 16 MiB whatever its direction; all 48 take minutes
    // and are not run here.
    let w = super::super::super::analytic::energy_weighted_density(&reference);
    let (atom, axis) = (5, 0);
    let mut direction = vec![[0.0; 3]; mol.len()];
    direction[atom][axis] = 1.0;
    let pass = qemicore_ints::autodiff::rhf_lagrangian(
        &work,
        &mol,
        &basis,
        &reference.density,
        &w,
        &direction,
    )
    .unwrap();
    assert_eq!(work.memory().used(), 0);
    drop(work);
    assert_eq!(ctx.memory().used(), 0);
    let free = Ctx::new();
    let analytic =
        super::super::super::analytic::gradient(&free, &mol, &basis, &reference).unwrap();
    // Not a component that vanishes by symmetry on the perturbed grid.
    assert!(
        analytic[atom][axis].abs() > 1e-4,
        "{}",
        analytic[atom][axis]
    );
    assert!(
        (pass.derivative - analytic[atom][axis]).abs() < 1e-8,
        "AD={}, analytic={}",
        pass.derivative,
        analytic[atom][axis]
    );

    // As for water/6-31G*: the Davidson value shares the Hessian action, the
    // energy curvature along its mode does not, and it is one direction of 256.
    let functional = Functional::new(&free, &mol, &basis);
    assert_eq!(functional.rotations(), MAX_ROTATIONS);
    let mode = functional.davidson(&free, 1e-6);
    assert!(
        (certificate.lowest_internal - mode.eigenvalue).abs() < 1e-8,
        "dense {} vs Davidson {}",
        certificate.lowest_internal,
        mode.eigenvalue
    );
    let curvature = functional.curvature_along(mode.direction[0].as_slice(), 4e-3);
    assert!(
        (certificate.lowest_internal - curvature).abs() < 1e-7,
        "dense {} vs energy curvature {curvature}",
        certificate.lowest_internal
    );
}

#[test]
fn stretched_hydrogen_is_spin_unstable_yet_a_certified_differentiable_root() {
    // 2 Å is far past the Coulson–Fischer point: a UHF solution lies below, but
    // the RHF root is still a strict minimum among real closed-shell rotations.
    let ctx = Ctx::new();
    let (mol, basis) = molecule("2\n\nH 0 0 0\nH 0.3 -0.2 2.0\n", 0, "6-31G");
    let got = gradient(&ctx, &mol, &basis, Controls { floor: FLOOR }).unwrap();
    let certificate = got.certificate;
    assert!(certificate.diagnostics_converged);
    assert!(certificate.spin.unwrap() < -1e-2, "{:?}", certificate.spin);
    assert!(certificate.lowest_internal > FLOOR);
    let functional = Functional::new(&ctx, &mol, &basis);
    assert!(
        (certificate.lowest_internal - functional.lowest_by_differences(&ctx, 4e-3)).abs() < 1e-7
    );
    let numerical =
        super::super::super::numerical::numerical_gradient(&ctx, &mol, 5e-4, &|ctx, mol| {
            let basis = BasisSet::build("6-31G", mol)?;
            Ok(
                crate::rhf::run(ctx, mol, &basis, &MdEngine, super::super::settings())?
                    .energy_total,
            )
        })
        .unwrap();
    for atom in 0..mol.len() {
        for axis in 0..3 {
            assert!(
                (got.gradient[atom][axis] - numerical.components[atom][axis]).abs() < 1e-6,
                "atom={atom}, axis={axis}: AD={}, FD={}",
                got.gradient[atom][axis],
                numerical.components[atom][axis]
            );
        }
    }
}

#[test]
fn a_converged_saddle_is_refused_where_the_uncertified_proof_differentiates_it() {
    // N2/STO-3G from the core guess converges cleanly, 0.65 Ha above the ground
    // state, onto a root that is not a minimum even among closed-shell
    // rotations. Nothing in the SCF residual says so.
    let ctx = Ctx::new();
    let (mol, basis) = molecule("2\n\nN 0 0 0\nN 0 0 1.0977\n", 0, "STO-3G");
    let functional = Functional::new(&ctx, &mol, &basis);
    assert_eq!(functional.rotations(), 21);
    let want = functional.lowest_by_differences(&ctx, 4e-3);
    assert!(want < -1.0, "{want}");
    let error = gradient(&ctx, &mol, &basis, Controls { floor: FLOOR }).unwrap_err();
    let QError::Unsupported { what, .. } = &error else {
        panic!("{error}");
    };
    assert!(what.contains("does not exceed the floor"), "{what}");
    // The refusal names the eigenvalue it measured.
    let reported: f64 = what
        .split_whitespace()
        .find_map(|word| word.parse().ok())
        .unwrap();
    assert!((reported - want).abs() < 1e-7, "{reported} vs {want}");
    assert_eq!(ctx.memory().used(), 0);
    // The assumption this module removes: the plain proof returns a finite
    // gradient of the same saddle without complaint.
    let plain = super::super::gradient(&ctx, &mol, &basis).unwrap();
    assert!(plain.iter().flatten().all(|x| x.is_finite()));
    assert!(plain[0][2].abs() > 1e-3);
}

#[test]
fn a_floor_at_or_above_the_measured_eigenvalue_refuses_without_a_gradient() {
    let ctx = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let (mol, basis) = molecule("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, "STO-3G");
    let measured = gradient(&ctx, &mol, &basis, Controls { floor: FLOOR })
        .unwrap()
        .certificate
        .lowest_internal;
    for floor in [measured, measured + 1e-3, 10.0 * measured] {
        let error = gradient(&ctx, &mol, &basis, Controls { floor }).unwrap_err();
        assert!(
            matches!(&error, QError::Unsupported { what, .. } if what.contains("does not exceed the floor")),
            "{error}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    // Just below the measured value the same root is admitted, with the same
    // eigenvalue: the floor is a comparison, not an input to the measurement.
    let below = gradient(
        &ctx,
        &mol,
        &basis,
        Controls {
            floor: measured * (1.0 - 1e-9),
        },
    )
    .unwrap();
    assert_eq!(
        below.certificate.lowest_internal.to_bits(),
        measured.to_bits()
    );
    for floor in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        0.0,
        MIN_FLOOR * 0.999,
    ] {
        assert!(
            matches!(
                gradient(&ctx, &mol, &basis, Controls { floor }),
                Err(QError::InvalidInput { field, .. }) if field == "autodiff.certified.floor"
            ),
            "floor {floor}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(
        MIN_FLOOR.to_bits(),
        crate::stability::DEFAULT_THRESHOLD.to_bits()
    );
}

#[test]
fn water_bits_equal_the_uncertified_proof_at_one_two_and_eight_threads() {
    let (mol, basis) = molecule(WATER, 0, "STO-3G");
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let got = gradient(&Ctx::new(), &mol, &basis, Controls { floor: FLOOR }).unwrap();
                let c = got.certificate;
                let mut bits: Vec<u64> =
                    got.gradient.iter().flatten().map(|x| x.to_bits()).collect();
                bits.extend(
                    [
                        c.lowest_internal,
                        c.asymmetry,
                        c.residual,
                        c.spin.unwrap(),
                        c.complex.unwrap(),
                        c.spin_flip.unwrap(),
                    ]
                    .map(f64::to_bits),
                );
                bits
            })
    };
    let single = run(1);
    for threads in [2, 8] {
        assert_eq!(run(threads), single);
    }
    let plain: Vec<u64> = super::super::gradient(&Ctx::new(), &mol, &basis)
        .unwrap()
        .iter()
        .flatten()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(single[..plain.len()], plain[..]);
}

#[test]
fn admission_is_exact_and_every_refusal_releases_the_workspace() {
    let (mol, basis) = molecule("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, "STO-3G");
    let controls = Controls { floor: FLOOR };
    let exact = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    gradient(&exact, &mol, &basis, controls).unwrap();
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(WORKSPACE_BYTES - 1);
    assert!(matches!(
        gradient(&short, &mol, &basis, controls),
        Err(QError::MemoryExceeded { requested_bytes, .. }) if requested_bytes == WORKSPACE_BYTES
    ));
    assert_eq!(short.memory().used(), 0);
    // The quota is charged to the caller, not started as a separate budget.
    let held = Ctx::new().with_memory_limit(WORKSPACE_BYTES + (1 << 20));
    let _other = Reservation::new(&held, (1 << 20) + 1).unwrap();
    assert_eq!(
        gradient(&held, &mol, &basis, controls).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(held.memory().used(), (1 << 20) + 1);

    // The quote at the largest admitted layout, by arithmetic; the helium
    // cluster test runs it. 8 MiB of integrals, sixteen 32² matrices and six
    // 256² ones.
    // The three phases are never held together. The SCF admits one 8 MiB
    // integral array against an empty workspace; the certificate holds its
    // quote plus small nested matrices; the contraction reserves 16 MiB.
    assert_eq!(certificate_bytes(32, MAX_ROTATIONS), 11_665_408);
    const { assert!(11_665_408 + (4 << 20) <= WORKSPACE_BYTES) };
    const { assert!((16 << 20) + (8 << 20) <= WORKSPACE_BYTES) };
    assert_eq!(certificate_bytes(2, 1), 8 * (16 + 64 + 6));

    let mut rank = basis.clone();
    rank.shells.push(rank.shells[0].clone());
    assert_eq!(
        gradient(&exact, &mol, &rank, controls).unwrap_err().code(),
        "UNSUPPORTED"
    );
    assert_eq!(exact.memory().used(), 0);
    let (atom, atom_basis) = {
        let atom = parse("1\n\nH 0 0 0\n", Format::Xyz, 0, 2).unwrap();
        let basis = BasisSet::build("STO-3G", &atom).unwrap();
        (atom, basis)
    };
    assert!(matches!(
        gradient(&exact, &atom, &atom_basis, controls),
        Err(QError::InvalidInput { field, .. }) if field == "mol.multiplicity"
    ));
    assert_eq!(exact.memory().used(), 0);
    let mut high = basis.clone();
    high.shells[0].l = 3;
    assert_eq!(
        gradient(&exact, &mol, &high, controls).unwrap_err().code(),
        "INVALID_INPUT"
    );
    exact.cancel_token().cancel();
    assert_eq!(
        gradient(&exact, &mol, &basis, controls).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn cancellation_between_hessian_columns_is_reported_from_the_hessian_stage() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Sink {
        watcher: Ctx,
        columns: AtomicUsize,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("ad-root-certificate/orbital-hessian") {
                // Cancel as the third of ten columns reports.
                if self.columns.fetch_add(1, Ordering::Relaxed) + 1 == 3 {
                    self.watcher.cancel_token().cancel();
                }
            }
        }
    }
    let (mol, basis) = molecule(WATER, 0, "STO-3G");
    let base = Ctx::new().with_memory_limit(WORKSPACE_BYTES);
    let sink = Arc::new(Sink {
        watcher: base.clone(),
        columns: AtomicUsize::new(0),
    });
    let ctx = base.with_progress(sink.clone());
    let error = gradient(&ctx, &mol, &basis, Controls { floor: FLOOR }).unwrap_err();
    assert!(
        matches!(&error, QError::Cancelled { stage } if stage.ends_with("orbital-hessian")),
        "{error}"
    );
    assert_eq!(sink.columns.load(Ordering::Relaxed), 3);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_full_orbital_space_has_nothing_to_vary_and_a_zero_gradient() {
    // One doubly occupied function: no rotation exists, and translation
    // invariance fixes the gradient of an isolated atom at zero.
    let ctx = Ctx::new();
    let (mol, basis) = molecule("1\n\nHe 0.3 -0.2 0.5\n", 0, "STO-3G");
    let got = gradient(&ctx, &mol, &basis, Controls { floor: 1e6 }).unwrap();
    assert_eq!(got.certificate.rotations, 0);
    assert_eq!(
        got.certificate.lowest_internal.to_bits(),
        f64::INFINITY.to_bits()
    );
    assert_eq!(got.certificate.asymmetry.to_bits(), 0.0_f64.to_bits());
    for component in got.gradient[0] {
        assert!(component.abs() < 1e-10, "{component}");
    }
}

/// `Q D Q` with `Q = 1 − 2vvᵀ` a reflector: a dense symmetric operator whose
/// spectrum is `D` exactly, plus an optional skew part and one poisoned entry.
/// Its lowest eigenvalue is known in closed form, not computed by any solver.
struct Reflected {
    n_virtual: usize,
    n_occupied: usize,
    spectrum: Vec<f64>,
    skew: f64,
    poison: Option<f64>,
    blocks: usize,
}

impl Reflected {
    fn new(n_virtual: usize, n_occupied: usize, lowest: f64) -> Self {
        let d = n_virtual * n_occupied;
        // Distinct, irregularly ordered, with the lowest in the interior.
        let mut spectrum: Vec<f64> = (0..d).map(|k| 0.5 + ((k * 37) % d) as f64 * 0.01).collect();
        spectrum[d / 3] = lowest;
        Self {
            n_virtual,
            n_occupied,
            spectrum,
            skew: 0.0,
            poison: None,
            blocks: 1,
        }
    }

    fn reflect(x: &[f64]) -> Vec<f64> {
        let d = x.len();
        let v: Vec<f64> = (0..d).map(|k| 1.0 + (k % 5) as f64).collect();
        let norm: f64 = v.iter().map(|a| a * a).sum();
        let dot: f64 = v.iter().zip(x).map(|(a, b)| a * b).sum();
        x.iter()
            .zip(&v)
            .map(|(a, b)| a - 2.0 * dot / norm * b)
            .collect()
    }
}

impl SecondOrder for Reflected {
    fn gradient(&self) -> Result<Rotation> {
        Ok(vec![Matrix::zeros(self.n_virtual, self.n_occupied)])
    }

    fn hessian_vector(&self, kappa: &Rotation) -> Result<Rotation> {
        let x = kappa[0].as_slice();
        let scaled: Vec<f64> = Self::reflect(x)
            .iter()
            .zip(&self.spectrum)
            .map(|(a, b)| a * b)
            .collect();
        let mut y = Self::reflect(&scaled);
        // An antisymmetric addition: a symmetry defect of `2·skew` in every
        // off-diagonal pair and no change to the symmetric part.
        for (p, image) in y.iter_mut().enumerate() {
            for (q, &input) in x.iter().enumerate() {
                if p != q {
                    *image += if q > p { self.skew } else { -self.skew } * input;
                }
            }
        }
        if let Some(value) = self.poison {
            y[0] = value;
        }
        let block = Matrix::from_col_major(self.n_virtual, self.n_occupied, y)?;
        Ok(vec![block; self.blocks])
    }

    fn preconditioner(&self) -> Rotation {
        vec![Matrix::zeros(self.n_virtual, self.n_occupied)]
    }
}

#[test]
fn dense_spectrum_recovers_known_eigenvalues_at_the_largest_dimension() {
    let ctx = Ctx::new();
    // 256 rotations takes the tridiagonal path of the eigensolver; 12 the
    // Jacobi one. Both a strict minimum and a saddle are measured, not assumed.
    for (n_virtual, n_occupied) in [(16, 16), (4, 3)] {
        for lowest in [0.125, -0.375] {
            let problem = Reflected::new(n_virtual, n_occupied, lowest);
            let got = dense_spectrum(&ctx, &problem, n_virtual, n_occupied).unwrap();
            assert!((got.lowest - lowest).abs() < 1e-12, "{}", got.lowest);
            assert!(got.asymmetry < 1e-13);
            assert!(got.scale >= 1.0);
        }
    }
    // Only the symmetric part decides definiteness: an admitted skew defect is
    // measured and leaves the eigenvalue where it was.
    let mut problem = Reflected::new(4, 3, 0.125);
    problem.skew = 2e-10;
    let got = dense_spectrum(&ctx, &problem, 4, 3).unwrap();
    assert!((got.asymmetry - 4e-10).abs() < 1e-15);
    assert!((got.lowest - 0.125).abs() < 1e-12);
}

#[test]
fn dense_spectrum_refuses_inconsistent_operators() {
    let ctx = Ctx::new();
    let mut problem = Reflected::new(4, 3, 0.125);
    problem.skew = 1e-6;
    assert!(matches!(
        dense_spectrum(&ctx, &problem, 4, 3),
        Err(QError::Unsupported { what, .. }) if what.contains("symmetry defect")
    ));
    problem.skew = 0.0;
    for value in [f64::NAN, f64::INFINITY] {
        problem.poison = Some(value);
        assert_eq!(
            dense_spectrum(&ctx, &problem, 4, 3).unwrap_err().code(),
            "NUMERIC"
        );
    }
    problem.poison = None;
    for blocks in [0, 2] {
        problem.blocks = blocks;
        assert_eq!(
            dense_spectrum(&ctx, &problem, 4, 3).unwrap_err().code(),
            "NUMERIC"
        );
    }
    problem.blocks = 1;
    // A block of the wrong shape is refused rather than scattered.
    assert_eq!(
        dense_spectrum(&ctx, &problem, 3, 4).unwrap_err().code(),
        "NUMERIC"
    );
    assert_eq!(
        dense_spectrum(&ctx, &Reflected::new(1, 1, 1.0), 17, 16)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let empty = dense_spectrum(&ctx, &problem, 0, 5).unwrap();
    assert_eq!(empty.lowest.to_bits(), f64::INFINITY.to_bits());
    ctx.cancel_token().cancel();
    assert_eq!(
        dense_spectrum(&ctx, &problem, 4, 3).unwrap_err().code(),
        "CANCELLED"
    );
}
