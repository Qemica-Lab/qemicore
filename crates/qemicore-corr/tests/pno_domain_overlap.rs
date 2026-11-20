//! The differential-overlap domain criterion: the quadrature against the
//! closed form for s functions, its symmetry and Cauchy–Schwarz bound, its
//! convergence with the DFT grid, the domains it selects against a
//! re-derivation from PAOs built here, the complete-domain limit against the
//! Mulliken path bit for bit, and the refusals, memory admission,
//! cancellation and thread independence the entry points promise.

mod cc_support;
mod pno_support;

use cc_support::{Molecular, molecule};
use pno_support::{Local, converged, local, water_atoms};
use qemicore_basis::BasisSet;
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_corr::cc::factorized::{self, Factors, MeanField};
use qemicore_corr::cc::pno::domain::{
    self, DomainCriterion, DomainCriterionKind, DomainResult, DomainSettings, FittedReference,
    LocalData, QuadratureGrid,
};
use qemicore_corr::cc::pno::{PnoSettings, Preset, Triples};
use qemicore_dft::basis_eval;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::cholesky::{self, Cholesky};
use qemicore_ints::df::{self, ThreeCentre};
use qemicore_mol::Molecule;
use qemicore_tensor::basis::BasisValues;
use qemicore_tensor::dense::Matrix;

/// A grid and the basis values on it.
struct Grid {
    weights: Vec<f64>,
    values: BasisValues,
}

impl Grid {
    fn build(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, settings: GridSettings) -> Self {
        let grid = MolecularGrid::build(ctx, mol, settings).expect("grid");
        let values = basis_eval::evaluate(ctx, basis, &grid.points, false).expect("values");
        Self {
            weights: grid.weights,
            values,
        }
    }

    fn view(&self) -> QuadratureGrid<'_> {
        QuadratureGrid {
            weights: &self.weights,
            values: &self.values,
        }
    }
}

/// A system with its molecule, basis and Cholesky factors.
struct System {
    local: Local,
    mol: Molecule,
    basis: BasisSet,
    cholesky: Cholesky,
}

fn system(ctx: &Ctx, atoms: &[(&'static str, [f64; 3])], basis: &str) -> System {
    let mol = molecule(atoms, 0);
    let local = local(ctx, &mol, basis);
    let cholesky =
        cholesky::decompose(ctx, &local.mol.eri, local.mol.coefficients.rows(), CHOLESKY)
            .expect("cholesky");
    System {
        basis: BasisSet::build(basis, &mol).expect("basis"),
        mol,
        local,
        cholesky,
    }
}

/// Cholesky threshold at which the factors are the integrals to rounding.
const CHOLESKY: f64 = 1e-12;

fn factorised<'a>(mol: &'a Molecular, factors: &'a Cholesky) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        factors: Factors::from_cholesky(factors, CHOLESKY),
        mean_field: MeanField::Canonical {
            orbital_energies: &mol.orbital_energies,
        },
        coefficients: &mol.coefficients,
        alpha: mol.occupied,
        beta: mol.occupied,
    }
}

fn local_data(system: &Local) -> LocalData<'_> {
    LocalData {
        atom_of_function: &system.atoms,
        dipole: [&system.dipole[0], &system.dipole[1], &system.dipole[2]],
    }
}

fn run(
    ctx: &Ctx,
    system: &System,
    settings: &DomainSettings,
    criterion: &DomainCriterion<'_>,
) -> qemicore_common::Result<DomainResult> {
    domain::run_with_criterion(
        ctx,
        &factorised(&system.local.mol, &system.cholesky),
        &system.local.foster_boys(),
        &local_data(&system.local),
        settings,
        criterion,
    )
}

/// Normal thresholds with (T0), tightly converged.
fn normal() -> DomainSettings {
    DomainSettings {
        pno: converged(PnoSettings {
            triples: Triples::SemicanonicalTno,
            ..PnoSettings::preset(Preset::Normal)
        }),
        ..DomainSettings::preset(Preset::Normal)
    }
}

fn chain(count: usize, spacing: f64) -> Vec<(&'static str, [f64; 3])> {
    let mut atoms = Vec::new();
    for n in 0..count {
        let x = spacing * n as f64;
        atoms.push(("H", [x, 0.0, -0.7]));
        atoms.push(("H", [x, 0.0, 0.7]));
    }
    atoms
}

/// `∫ (Σ_p c_p e^{-α_p |r-A|²})^k (Σ_q d_q e^{-β_q |r-B|²})^l` for `k, l`
/// in `{1, 2}`: products of s Gaussians are s Gaussians.
fn s_integral(a: (&[f64], &[f64]), b: (&[f64], &[f64]), r2: f64, squared: bool) -> f64 {
    let pairs = |(c, e): (&[f64], &[f64]), squared: bool| -> Vec<(f64, f64)> {
        if squared {
            let mut out = Vec::new();
            for p in 0..c.len() {
                for q in 0..c.len() {
                    out.push((c[p] * c[q], e[p] + e[q]));
                }
            }
            out
        } else {
            c.iter().copied().zip(e.iter().copied()).collect()
        }
    };
    let mut total = 0.0;
    for (ca, ea) in pairs(a, squared) {
        for (cb, eb) in pairs(b, squared) {
            let s = ea + eb;
            total += ca * cb * (std::f64::consts::PI / s).powf(1.5) * (-ea * eb / s * r2).exp();
        }
    }
    total
}

/// Unit coefficient vectors for the listed basis functions.
fn unit_columns(nbf: usize, functions: &[usize]) -> Matrix<f64> {
    let mut m = Matrix::zeros(nbf, functions.len());
    for (p, &mu) in functions.iter().enumerate() {
        m.set(mu, p, 1.0);
    }
    m
}

/// On H2 in 6-31G every function is a contracted s Gaussian, so `∫χ²χ'²` has
/// a closed form; the quadrature on the DFT grids converges to it. The
/// closed form's coefficient convention is first checked against the
/// analytic overlap matrix.
#[test]
fn quadrature_converges_to_the_closed_form_for_s_functions() {
    let ctx = Ctx::new();
    let atoms = [("H", [0.0, 0.0, -0.7]), ("H", [0.0, 0.0, 0.7])];
    let mol = molecule(&atoms, 0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let overlap = cc_support::molecular(&ctx, &mol, "6-31G").overlap;
    assert!(basis.shells.iter().all(|s| s.l == 0));
    let nbf = basis.n_functions();
    let shell = |mu: usize| &basis.shells[mu];
    let distance2 = |p: usize, q: usize| {
        let (a, b) = (shell(p).center, shell(q).center);
        (a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)
    };
    let closed = |p: usize, q: usize, squared: bool| {
        s_integral(
            (&shell(p).coefficients, &shell(p).exponents),
            (&shell(q).coefficients, &shell(q).exponents),
            distance2(p, q),
            squared,
        )
    };
    for p in 0..nbf {
        for q in 0..nbf {
            assert!((closed(p, q, false) - overlap.get(p, q)).abs() < 1e-12);
        }
    }
    let all: Vec<usize> = (0..nbf).collect();
    let unit = unit_columns(nbf, &all);
    let mut errors = Vec::new();
    for settings in [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings::fine(),
    ] {
        let grid = Grid::build(&ctx, &mol, &basis, settings);
        let doi = domain::differential_overlap(&ctx, &grid.view(), &unit, &unit).expect("doi");
        let mut worst = 0.0_f64;
        for p in 0..nbf {
            for q in 0..nbf {
                let exact = closed(p, q, true).sqrt();
                worst = worst.max((doi.get(p, q) - exact).abs() / exact);
            }
        }
        errors.push((grid.weights.len(), worst));
    }
    println!("largest relative DOI error against the closed form (points, error): {errors:?}");
    // Measured: 5.7e-5, 2.8e-7 and 7.3e-9 at coarse (4518 points), medium
    // (20320) and fine (60438).
    assert!(errors[0].1 < 2e-4);
    assert!(errors[1].1 < 1e-6);
    assert!(errors[2].1 < 3e-8);
}

/// The discrete differential overlap is an inner product of squares with
/// non-negative weights: symmetric, non-negative and bounded by
/// Cauchy–Schwarz on any grid, here the coarse one on water's canonical
/// orbitals against its basis functions.
#[test]
fn differential_overlap_is_symmetric_and_bounded() {
    let ctx = Ctx::new();
    let mol = molecule(&water_atoms([0.0; 3]), 0);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let molecular = cc_support::molecular(&ctx, &mol, "6-31G");
    let grid = Grid::build(&ctx, &mol, &basis, GridSettings::coarse());
    let orbitals = &molecular.coefficients;
    let functions = unit_columns(
        basis.n_functions(),
        &(0..basis.n_functions()).collect::<Vec<_>>(),
    );
    let view = grid.view();
    let cross = domain::differential_overlap(&ctx, &view, orbitals, &functions).expect("doi");
    let back = domain::differential_overlap(&ctx, &view, &functions, orbitals).expect("doi");
    let oo = domain::differential_overlap(&ctx, &view, orbitals, orbitals).expect("doi");
    let ff = domain::differential_overlap(&ctx, &view, &functions, &functions).expect("doi");
    for p in 0..cross.rows() {
        for q in 0..cross.cols() {
            let d = cross.get(p, q);
            assert!(d >= 0.0);
            assert!((d - back.get(q, p)).abs() <= 1e-14 * d.max(1.0));
            assert!(d * d <= oo.get(p, p) * ff.get(q, q) * (1.0 + 1e-12));
        }
    }
    for p in 0..oo.rows() {
        for q in 0..oo.cols() {
            assert!((oo.get(p, q) - oo.get(q, p)).abs() <= 1e-14 * oo.get(p, q).max(1.0));
        }
    }
}

/// PAOs built here, independently of the method: `P̃ = 1 − D S` over every
/// occupied orbital, each column normalised in the overlap metric.
fn normalised_paos(mol: &Molecular) -> Matrix<f64> {
    let nbf = mol.overlap.rows();
    let mut density = Matrix::zeros(nbf, nbf);
    for mu in 0..nbf {
        for nu in 0..nbf {
            let mut d = 0.0;
            for k in 0..mol.occupied {
                d += mol.coefficients.get(mu, k) * mol.coefficients.get(nu, k);
            }
            density.set(mu, nu, d);
        }
    }
    let ds = density.matmul(&mol.overlap).expect("DS");
    let mut paos = Matrix::identity(nbf).axpy(-1.0, &ds).expect("1 - DS");
    let sp = mol.overlap.matmul(&paos).expect("SP");
    for mu in 0..nbf {
        let mut norm = 0.0;
        for sigma in 0..nbf {
            norm += paos.get(sigma, mu) * sp.get(sigma, mu);
        }
        for sigma in 0..nbf {
            paos.set(sigma, mu, paos.get(sigma, mu) / norm.sqrt());
        }
    }
    paos
}

/// The atom domains a differential-overlap threshold gives, derived here
/// from [`domain::differential_overlap`] on the method's localised orbitals
/// and PAOs built by [`normalised_paos`].
fn derived_domains(
    ctx: &Ctx,
    system: &System,
    grid: &QuadratureGrid<'_>,
    result: &DomainResult,
    cut: f64,
) -> Vec<Vec<usize>> {
    let mol = &system.local.mol;
    let nbf = mol.overlap.rows();
    let columns = result.frozen_core..mol.occupied;
    let mut lmos = Matrix::zeros(nbf, columns.len());
    for (p, k) in columns.enumerate() {
        for mu in 0..nbf {
            lmos.set(mu, p, result.localized_coefficients.get(mu, k));
        }
    }
    let doi = domain::differential_overlap(ctx, grid, &lmos, &normalised_paos(mol)).expect("doi");
    let atoms = system.local.atoms.iter().max().map_or(0, |a| a + 1);
    (0..lmos.cols())
        .map(|i| {
            (0..atoms)
                .filter(|&a| {
                    (0..nbf).any(|mu| system.local.atoms[mu] == a && doi.get(i, mu) >= cut)
                })
                .collect()
        })
        .collect()
}

/// On three H2 molecules 4.5 bohr apart, `T_CutDO = 1e-2` gives local
/// domains; they are the domains re-derived here, the result's report
/// brackets the threshold, and the energy stays within the reported domain
/// probe of the complete-domain energy's order. Coarse to fine grids move
/// the differential overlaps by a stated amount and leave the domains alone.
#[test]
fn differential_overlap_domains_are_the_rederived_ones_and_grid_stable() {
    let ctx = Ctx::new();
    let system = system(&ctx, &chain(3, 4.5), "6-31G");
    let settings = normal();
    let cut = domain::default_cut_differential_overlap(Preset::Normal);
    let mut domains = Vec::new();
    for grid_settings in [
        GridSettings::coarse(),
        GridSettings::medium(),
        GridSettings::fine(),
    ] {
        let grid = Grid::build(&ctx, &system.mol, &system.basis, grid_settings);
        let criterion = DomainCriterion::DifferentialOverlap {
            grid: grid.view(),
            cut,
        };
        let result = run(&ctx, &system, &settings, &criterion).expect("doi domains");
        let report = result.criterion;
        assert_eq!(report.kind, DomainCriterionKind::DifferentialOverlap);
        assert_eq!(report.grid_points, grid.weights.len());
        assert!(report.smallest_included >= cut && report.largest_excluded < cut);
        // Measured: 2.9e-5 on the coarse grid.
        assert!(report.norm_deviation < 1e-4);
        assert_eq!(
            result.orbital_domains,
            derived_domains(&ctx, &system, &grid.view(), &result, cut)
        );
        println!(
            "{} points: domains {:?}, smallest kept {:.6e}, largest left out {:.6e}, norm \
             departure {:.1e}, correlation {:.10}",
            report.grid_points,
            result.orbital_domains,
            report.smallest_included,
            report.largest_excluded,
            report.norm_deviation,
            result.correlation
        );
        domains.push((result.orbital_domains.clone(), report, result.correlation));
    }
    // Local: the end molecules' orbitals reach their neighbour and no
    // further (domains of four atoms), the middle one's both neighbours.
    assert_eq!(domains[0].0.iter().filter(|d| d.len() == 4).count(), 2);
    // The domains do not move with the grid, and the decision margins move
    // by less than 1e-6 between the medium and fine grids (measured 1e-8).
    assert!(domains.iter().all(|d| d.0 == domains[0].0));
    assert!((domains[1].1.smallest_included - domains[2].1.smallest_included).abs() < 1e-6);
    assert!((domains[1].1.largest_excluded - domains[2].1.largest_excluded).abs() < 1e-6);
    assert!(
        domains
            .iter()
            .all(|d| d.2.to_bits() == domains[0].2.to_bits())
    );
}

/// With every atom in every domain the criterion is irrelevant: zero
/// thresholds, and a non-zero `T_CutDO` below every score so that the probe
/// domains are complete too, give the Mulliken path's result bit for bit on
/// the factorised and the local-fit paths; and `run` is
/// `run_with_criterion` with Mulliken populations.
#[test]
fn complete_domains_equal_the_mulliken_path_bit_for_bit() {
    let ctx = Ctx::new();
    let system = system(&ctx, &water_atoms([0.0; 3]), "6-31G");
    let grid = Grid::build(&ctx, &system.mol, &system.basis, GridSettings::coarse());
    let complete = DomainSettings {
        cut_mulliken: 0.0,
        ..normal()
    };
    let mulliken = run(&ctx, &system, &complete, &DomainCriterion::Mulliken).expect("mulliken");
    let zero = run(
        &ctx,
        &system,
        &complete,
        &DomainCriterion::DifferentialOverlap {
            grid: grid.view(),
            cut: 0.0,
        },
    )
    .expect("doi zero");
    let below = run(
        &ctx,
        &system,
        &complete,
        &DomainCriterion::DifferentialOverlap {
            grid: grid.view(),
            cut: 0.5 * zero.criterion.smallest_included,
        },
    )
    .expect("doi below");
    assert!(zero.criterion.smallest_included > 0.0);
    for other in [&zero, &below] {
        assert_eq!(other.orbital_domains, mulliken.orbital_domains);
        assert_same(other, &mulliken);
    }
    // The default entry point is the Mulliken criterion, at standard
    // thresholds where the domains are not complete.
    let settings = normal();
    let plain = domain::run(
        &ctx,
        &factorised(&system.local.mol, &system.cholesky),
        &system.local.foster_boys(),
        &local_data(&system.local),
        &settings,
    )
    .expect("run");
    let named = run(&ctx, &system, &settings, &DomainCriterion::Mulliken).expect("mulliken");
    assert_same(&plain, &named);
    assert_eq!(plain.criterion, named.criterion);
    assert_eq!(plain.criterion.kind, DomainCriterionKind::Mulliken);

    // The local-fit path.
    let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &system.mol).expect("auxiliary");
    let raw: ThreeCentre = df::three_centre(&ctx, &system.basis, &auxiliary).expect("raw");
    let mol = &system.local.mol;
    let fitted = FittedReference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        coefficients: &mol.coefficients,
        orbital_energies: &mol.orbital_energies,
        alpha: mol.occupied,
        beta: mol.occupied,
        three_centre: &raw.three,
        metric: &raw.metric,
        auxiliary_atoms: &raw.auxiliary_atoms,
        auxiliary: "cc-pVDZ-RIFIT",
    };
    let fit = |criterion: &DomainCriterion<'_>| {
        domain::run_local_fit_with_criterion(
            &ctx,
            &fitted,
            &system.local.foster_boys(),
            &local_data(&system.local),
            &complete,
            criterion,
        )
        .expect("local fit")
    };
    let a = fit(&DomainCriterion::Mulliken);
    let b = fit(&DomainCriterion::DifferentialOverlap {
        grid: grid.view(),
        cut: 0.0,
    });
    assert_same(&a, &b);
    assert_eq!(ctx.memory().used(), 0);
}

/// Every energy and pair quantity equal to the bit.
fn assert_same(a: &DomainResult, b: &DomainResult) {
    let bits = |x: f64| x.to_bits();
    assert_eq!(bits(a.correlation), bits(b.correlation));
    assert_eq!(bits(a.ccsd_correlation), bits(b.ccsd_correlation));
    assert_eq!(bits(a.pno_correction), bits(b.pno_correction));
    assert_eq!(
        a.triples.map(|t| bits(t.correction)),
        b.triples.map(|t| bits(t.correction))
    );
    assert_eq!(a.pairs.len(), b.pairs.len());
    for (p, q) in a.pairs.iter().zip(&b.pairs) {
        assert_eq!(p.ccsd.map(bits), q.ccsd.map(bits));
        assert_eq!(p.semicanonical.map(bits), q.semicanonical.map(bits));
        assert_eq!(
            p.probe_semicanonical.map(bits),
            q.probe_semicanonical.map(bits)
        );
        assert_eq!(p.pnos, q.pnos);
    }
}

/// Malformed thresholds and grids, a grid built for another geometry, and a
/// threshold that empties a domain are refused by name; nothing is left
/// reserved.
#[test]
fn malformed_criteria_and_grids_are_refused() {
    let ctx = Ctx::new();
    let system = system(&ctx, &water_atoms([0.0; 3]), "6-31G");
    let grid = Grid::build(&ctx, &system.mol, &system.basis, GridSettings::coarse());
    let settings = normal();
    let field_of = |criterion: &DomainCriterion<'_>| match run(&ctx, &system, &settings, criterion)
    {
        Err(QError::InvalidInput { field, .. }) => field,
        other => panic!("expected a refusal, got {:?}", other.map(|r| r.correlation)),
    };
    for cut in [-1e-3, f64::NAN, f64::INFINITY] {
        let criterion = DomainCriterion::DifferentialOverlap {
            grid: grid.view(),
            cut,
        };
        assert_eq!(
            field_of(&criterion),
            "corr.pno.domain.cut_differential_overlap"
        );
    }
    // A threshold above every differential overlap leaves an orbital on no
    // atom.
    let criterion = DomainCriterion::DifferentialOverlap {
        grid: grid.view(),
        cut: 1e3,
    };
    assert_eq!(
        field_of(&criterion),
        "corr.pno.domain.cut_differential_overlap"
    );
    // Weights that do not match the values, a negative weight, values over
    // another basis, and a grid around a displaced molecule.
    let short = QuadratureGrid {
        weights: &grid.weights[1..],
        values: &grid.values,
    };
    let mut negative = grid.weights.clone();
    negative[0] = -1e-3;
    let negative_grid = QuadratureGrid {
        weights: &negative,
        values: &grid.values,
    };
    let other_basis = BasisSet::build("STO-3G", &system.mol).expect("basis");
    let other = Grid::build(&ctx, &system.mol, &other_basis, GridSettings::coarse());
    let displaced_mol = molecule(&water_atoms([0.0, 0.0, 6.0]), 0);
    let displaced = Grid::build(&ctx, &displaced_mol, &system.basis, GridSettings::coarse());
    for grid in [short, negative_grid, other.view(), displaced.view()] {
        let criterion = DomainCriterion::DifferentialOverlap { grid, cut: 1e-2 };
        assert_eq!(field_of(&criterion), "corr.pno.domain.grid");
    }
    let unit = unit_columns(3, &[0]);
    let wrong_rows = domain::differential_overlap(&ctx, &grid.view(), &unit, &unit);
    assert!(matches!(wrong_rows, Err(QError::InvalidInput { .. })));
    assert_eq!(ctx.memory().used(), 0);
}

/// The quadrature pass is admitted against the budget and stops on
/// cancellation; 1, 2 and 8 threads give the same bits, for the
/// differential overlaps and for a calculation with incomplete domains.
#[test]
fn memory_cancellation_and_threads() {
    let ctx = Ctx::new();
    let system = system(&ctx, &chain(2, 6.0), "6-31G");
    let grid = Grid::build(&ctx, &system.mol, &system.basis, GridSettings::coarse());
    let coefficients = &system.local.mol.coefficients;
    let tight = Ctx::new().with_memory_limit(1 << 19);
    assert!(matches!(
        domain::differential_overlap(&tight, &grid.view(), coefficients, coefficients),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(tight.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        domain::differential_overlap(&cancelled, &grid.view(), coefficients, coefficients),
        Err(QError::Cancelled { .. })
    ));
    let criterion = DomainCriterion::DifferentialOverlap {
        grid: grid.view(),
        cut: 1e-2,
    };
    assert!(matches!(
        run(&cancelled, &system, &normal(), &criterion),
        Err(QError::Cancelled { .. })
    ));
    let mut seen = Vec::new();
    for threads in [1, 2, 8] {
        let (doi, result) = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                (
                    domain::differential_overlap(&ctx, &grid.view(), coefficients, coefficients)
                        .expect("doi"),
                    run(&ctx, &system, &normal(), &criterion).expect("run"),
                )
            });
        let bits: Vec<u64> = doi.as_slice().iter().map(|x| x.to_bits()).collect();
        seen.push((bits, result.correlation.to_bits(), result.orbital_domains));
    }
    assert!(seen.iter().all(|s| *s == seen[0]));
    assert!(seen[0].2.iter().all(|d| d.len() < 4));
    assert_eq!(ctx.memory().used(), 0);
}
