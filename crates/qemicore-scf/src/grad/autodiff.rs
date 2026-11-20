//! End-to-end native RHF forward-AD gradient proof.
//!
//! At the converged fixed point, stationarity removes the orbital-rotation
//! response from the first energy derivative. Differentiating `CᵀSC=I` leaves
//! the constraint contribution `−W:S'`. We therefore differentiate the scalar
//! Lagrangian `E(P,R)−W:S(R)` with converged `P,W` held fixed. This is the
//! first-energy-derivative specialization of implicit SCF differentiation,
//! not differentiation through DIIS iterations or an eigensolver.
//!
//! Orbital/property derivatives require a coupled response solve; second
//! derivatives require differentiating the stationary weights as well. Neither
//! is provided here. A smooth isolated stationary branch and constant overlap
//! rank are assumed; no claim is made across a root switch or a rank threshold.
//! [`certified`] measures the local part of the branch assumption, at the one
//! geometry differentiated, before it contracts the same gradient.
//! [`fitted`] is the same argument for a density-fitted reference, with the
//! fit coefficients held fixed beside `P,W`.
//! The ordinary analytic gradient remains the workflow default.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::relativistic::semilocal;
use qemicore_mol::Molecule;

const MODEL_GRADIENT_WORKSPACE_BYTES: u64 = 8 << 20;

pub mod analytic_model;
pub mod certified;
pub mod fitted;

/// Full Cartesian model gradient from one native SCF reference and one mesh.
#[derive(Debug)]
pub struct ModelGradient {
    /// Valence state and common value-refinement reports. Not a physical
    /// ECP/basis validation or a ground-state stability certificate.
    pub reference: crate::rhf::ModelRhfResult,
    /// `dE/dR` in Ha/Bohr, atom order and x/y/z order within each atom.
    pub gradient: Vec<[f64; 3]>,
    /// Derivative refinement reports per atom/axis, each in ECP-site order.
    /// Common value reports are stored once in `reference.model.refinement`.
    /// These measured changes are not certified derivative error bars.
    pub refinement: Vec<[Vec<semilocal::Refinement>; 3]>,
    /// Energy-reconstruction discrepancy in Ha for each component.
    pub energy_consistency_change: Vec<[f64; 3]>,
}

impl ModelGradient {
    /// Forces in Ha/Bohr, exactly the negative Cartesian energy gradient.
    #[must_use]
    pub fn forces(&self) -> Vec<[f64; 3]> {
        self.gradient.iter().map(|g| g.map(|x| -x)).collect()
    }
}

/// Compute all Cartesian model energy derivatives with a single RHF solve.
///
/// Uses [`semilocal::directional_terms_on_finest_mesh`] for every component:
/// `max_rounds=1` fixes orders `(96,24,48)`, while `2` fixes `(192,48,96)`.
/// Sites with exponent spread >16 instead use 128/256 radial nodes; this
/// selection depends on fixed exponents, never the Cartesian derivative seed.
/// Every value and derivative must pass the ordinary independent refinement
/// checks. Components are streamed, not retained as `3N` Hamiltonian matrices.
/// Matching Hamiltonian values and mesh reports are checked exactly before
/// each contraction. No independently adapted SCF states are stitched together.
///
/// Inherits the smooth stationary-branch, fixed full-rank, bounded synthetic
/// model assumptions of [`model_directional`]. This exposes model forces, not
/// validated physical ECP chemistry or a production optimization workflow.
///
/// # Errors
/// Inherits [`model_directional`] refusals; additionally refuses inconsistent
/// component Hamiltonians/meshes. Failure returns no partial vector. An 8 MiB
/// retained-state/report reservation is additional to temporary model/SCF/dual
/// workspaces; a 32 MiB context admits the bounded layout. No error bound is
/// inferred from successful admission, refinement or energy reconstruction.
pub fn model_gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[semilocal::Site<'_>],
    settings: semilocal::DirectionalSettings,
) -> Result<ModelGradient> {
    let ctx = ctx.child("scf/model-gradient");
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let _memory =
        qemicore_tensor::workspace::Reservation::new(&ctx, MODEL_GRADIENT_WORKSPACE_BYTES)?;
    let mut direction = vec![[0.0; 3]; mol.len()];
    direction[0][0] = 1.0;
    let first =
        semilocal::directional_terms_on_finest_mesh(&ctx, mol, basis, sites, &direction, settings)?;
    let reference = model_reference(&ctx, mol, basis, &first, settings)?;
    let mut first = Some(first);
    let mut gradient = vec![[0.0; 3]; mol.len()];
    let mut refinement = Vec::with_capacity(mol.len());
    let mut energy_consistency_change = vec![[0.0; 3]; mol.len()];
    direction[0][0] = 0.0;
    for atom in 0..mol.len() {
        let mut reports = std::array::from_fn(|_| Vec::new());
        for axis in 0..3 {
            ctx.check_cancelled()?;
            direction[atom][axis] = 1.0;
            let differential = if let Some(first) = first.take() {
                first
            } else {
                semilocal::directional_terms_on_finest_mesh(
                    &ctx, mol, basis, sites, &direction, settings,
                )?
            };
            (gradient[atom][axis], energy_consistency_change[atom][axis]) =
                contract_model_derivative(&ctx, mol, basis, &reference, &direction, &differential)?;
            reports[axis] = differential
                .refinement
                .into_iter()
                .map(|r| r.derivative)
                .collect();
            direction[atom][axis] = 0.0;
        }
        refinement.push(reports);
    }
    ctx.check_cancelled()?;
    Ok(ModelGradient {
        reference,
        gradient,
        refinement,
        energy_consistency_change,
    })
}

/// A bounded model energy derivative with its own consistent SCF reference.
#[derive(Debug)]
pub struct ModelDirectionalDerivative {
    /// Valence RHF solved on the exact mesh used by the derivative. Its
    /// residual budget is heuristic; physical ECP accuracy is not certified.
    pub reference: crate::rhf::ModelRhfResult,
    /// `dE/dt` in Ha/Bohr for the supplied dimensionless Cartesian direction.
    /// A force component has the opposite sign.
    pub derivative: f64,
    /// Value and derivative mesh diagnostics, not certified error bars.
    pub refinement: Vec<qemicore_ints::relativistic::semilocal::DirectionalRefinement>,
    /// Absolute difference in Ha between the unscreened contraction's energy
    /// and the screened SCF energy; values above `1e-8` are refused. This
    /// consistency check is not an energy or derivative error bound.
    pub energy_consistency_change: f64,
}

/// Native first energy derivative of a bounded closed-shell ECP model.
///
/// First refines complete attraction values AND derivatives, then solves a
/// tight native model RHF reference on that exact accepted mesh. Stationary
/// density and energy-weighted density contract kinetic, ERI, attraction and
/// effective-charge ion derivatives, including `−W:S'` (Pulay response).
/// No finite differences or differentiation through DIIS/eigensolvers occurs.
///
/// Seeds and model bounds follow [`qemicore_ints::relativistic::semilocal::directional_terms`].
/// Each call solves its own SCF: different directions can select different
/// meshes. A smooth stationary branch, fixed full overlap rank and fixed
/// quadrature choices are assumed. This is not a production force/optimization
/// workflow, physical ECP validation or a ground-state stability certificate.
///
/// # Errors
/// Propagates input/domain, refinement, SCF, numeric, cancellation and memory
/// failures. Refuses overlap-projected references and a reconstructed energy
/// differing from SCF by more than `1e-8` Ha. SCF uses convergence `1e-11`, at
/// most 200 DIIS iterations, and default `1e-12` ERI screening; the derivative
/// contraction is unscreened. A 1 MiB retained-state reservation is additional
/// to temporary model, SCF and 16 MiB dual-contraction reservations; a 32 MiB
/// context admits the bounded layout. No error bound is inferred from these checks.
pub fn model_directional(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[qemicore_ints::relativistic::semilocal::Site<'_>],
    direction: &[[f64; 3]],
    settings: qemicore_ints::relativistic::semilocal::DirectionalSettings,
) -> Result<ModelDirectionalDerivative> {
    let ctx = ctx.child("scf/model-directional");
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let _memory = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20)?;
    let differential = semilocal::directional_terms(&ctx, mol, basis, sites, direction, settings)?;
    let reference = model_reference(&ctx, mol, basis, &differential, settings)?;
    let (derivative, energy_consistency_change) =
        contract_model_derivative(&ctx, mol, basis, &reference, direction, &differential)?;
    ctx.check_cancelled()?;
    Ok(ModelDirectionalDerivative {
        reference,
        derivative,
        refinement: differential.refinement,
        energy_consistency_change,
    })
}

fn model_reference(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    differential: &semilocal::DirectionalTerms,
    settings: semilocal::DirectionalSettings,
) -> Result<crate::rhf::ModelRhfResult> {
    let model = semilocal::Terms {
        hamiltonian: differential.hamiltonian.hamiltonian.clone(),
        refinement: differential
            .refinement
            .iter()
            .map(|r| r.value.clone())
            .collect(),
    };
    let reference = crate::rhf::solve_model(
        ctx,
        mol,
        basis,
        model,
        crate::rhf::ModelSettings {
            convergence: 1e-11,
            max_iterations: 200,
            quadrature: settings.value,
            ..crate::rhf::ModelSettings::default()
        },
    )?;
    if reference.scf.coefficients.cols() != basis.n_functions() {
        return Err(QError::Unsupported {
            what: "model derivative on an overlap-projected reference".into(),
            hint: Some(
                "use a linearly independent basis; projected-subspace response is not implemented"
                    .into(),
            ),
        });
    }
    Ok(reference)
}

fn contract_model_derivative(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &crate::rhf::ModelRhfResult,
    direction: &[[f64; 3]],
    differential: &semilocal::DirectionalTerms,
) -> Result<(f64, f64)> {
    if reference.model.refinement.len() != differential.refinement.len()
        || !reference
            .model
            .refinement
            .iter()
            .zip(&differential.refinement)
            .all(|(a, b)| *a == b.value)
    {
        return Err(model_component_mismatch());
    }
    contract_model_hamiltonian(
        ctx,
        mol,
        basis,
        &reference.scf,
        &reference.model.hamiltonian,
        direction,
        &differential.hamiltonian,
    )
}

fn model_component_mismatch() -> QError {
    QError::Numeric {
        operation: "model RHF component consistency".into(),
        message: "component Hamiltonian or mesh differs from the shared reference".into(),
    }
}

fn contract_model_hamiltonian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &crate::rhf::RhfResult,
    expected: &qemicore_ints::relativistic::ecp::LocalTerms,
    direction: &[[f64; 3]],
    differential: &qemicore_ints::relativistic::ecp::LocalDirectionalTerms,
) -> Result<(f64, f64)> {
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    let actual = &differential.hamiltonian;
    if expected.attraction.rows() != actual.attraction.rows()
        || expected.attraction.cols() != actual.attraction.cols()
        || !expected
            .attraction
            .as_slice()
            .iter()
            .zip(actual.attraction.as_slice())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        || expected.nuclear_repulsion.to_bits() != actual.nuclear_repulsion.to_bits()
        || expected.effective_charges != actual.effective_charges
        || expected.removed_core_electrons != actual.removed_core_electrons
        || expected.occupation.alpha != actual.occupation.alpha
        || expected.occupation.beta != actual.occupation.beta
    {
        return Err(model_component_mismatch());
    }
    let w = super::analytic::energy_weighted_density(reference);
    let contraction = qemicore_ints::autodiff::rhf_model_lagrangian(
        ctx,
        mol,
        basis,
        &reference.density,
        &w,
        direction,
        differential,
    )?;
    let overlap = MdEngine.one_electron(
        ctx,
        mol,
        basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let reconstructed = contraction.value + crate::driver::trace_product(&w, &overlap);
    let energy_consistency_change = (reconstructed - reference.energy_total).abs();
    if !energy_consistency_change.is_finite() || energy_consistency_change > 1e-8 {
        return Err(QError::Numeric {
            operation: "model RHF derivative energy consistency".into(),
            message: format!(
                "unscreened contraction differs from SCF by {energy_consistency_change:e} Ha"
            ),
        });
    }
    ctx.check_cancelled()?;
    Ok((contraction.derivative, energy_consistency_change))
}

/// Compute a small-system closed-shell RHF gradient using native dual kernels.
///
/// Runs its own tight, zero-field, core-guess, dense native RHF reference so a
/// fitted, DFT, field-perturbed or foreign-engine reference cannot accidentally
/// be differentiated as exact RHF. One dual pass per nuclear coordinate;
/// output is `dE/dR`, in Ha/Bohr, in atom order. This proof path is intentionally
/// more expensive than [`super::analytic::gradient`].
/// The SCF uses the native default `1e-12` Schwarz threshold; the dual
/// contraction is unscreened, so comparisons inherit that screening floor.
///
/// # Errors
/// Propagates SCF/contraction failures, cancellation and memory admission;
/// refuses the domains outside [`qemicore_ints::autodiff::validate`] and an
/// overlap-projected reference. It does not certify RHF stability;
/// [`certified::gradient`] measures the local part of that assumption first.
pub fn gradient(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<Vec<[f64; 3]>> {
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let reference = crate::rhf::run(ctx, mol, basis, &qemicore_ints::MdEngine, settings())?;
    require_full_rank(&reference, basis)?;
    contract(ctx, mol, basis, &reference)
}

// Shared with the certified path so both refuse the same projected references.
fn require_full_rank(reference: &crate::rhf::RhfResult, basis: &BasisSet) -> Result<()> {
    if reference.coefficients.cols() != basis.n_functions() {
        return Err(QError::Unsupported {
            what: "AD proof on an overlap-projected reference".into(),
            hint: Some(
                "use a linearly independent basis; rank-changing derivatives are not defined here"
                    .into(),
            ),
        });
    }
    Ok(())
}

// One dual pass per nuclear coordinate against fixed converged `P,W`. Shared
// with the certified path, which must return these bits and no others.
fn contract(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &crate::rhf::RhfResult,
) -> Result<Vec<[f64; 3]>> {
    let w = super::analytic::energy_weighted_density(reference);
    let mut direction = vec![[0.0; 3]; mol.len()];
    let mut out = vec![[0.0; 3]; mol.len()];
    for (atom, components) in out.iter_mut().enumerate() {
        for (axis, component) in components.iter_mut().enumerate() {
            direction[atom][axis] = 1.0;
            *component = qemicore_ints::autodiff::rhf_lagrangian(
                ctx,
                mol,
                basis,
                &reference.density,
                &w,
                &direction,
            )?
            .derivative;
            direction[atom][axis] = 0.0;
        }
    }
    Ok(out)
}

fn settings() -> crate::ScfSettings {
    crate::ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        // Use the supplied basis itself, not atomic SAD blocks rebuilt from
        // its library name. Custom/reordered shells must reach a structured
        // rank refusal rather than an atomic-block width assertion.
        guess: crate::guess::InitialGuess::Core,
        ..crate::ScfSettings::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ints::relativistic::semilocal::DirectionalSettings;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
    use qemicore_mol::io::{Format, parse};
    use qemicore_tensor::dense::Matrix;

    const WATER: &str = "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";

    pub(super) fn model_fixture() -> (Molecule, BasisSet, qemicore_basis::ecp::SemilocalEcp) {
        use qemicore_basis::{
            Shell,
            ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
        };
        use qemicore_mol::{Atom, Point};
        let mol = Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(0.5, -0.3, 1.4)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet {
            name: "synthetic model derivative".into(),
            shells: (0..2)
                .map(|atom| {
                    Shell::new(
                        0,
                        vec![0.8, 0.4],
                        &[0.7, 0.3],
                        mol.atoms[atom].position,
                        atom,
                    )
                    .unwrap()
                })
                .collect(),
        };
        let potential = SemilocalEcp::new(
            LocalEcp::new(11, 10, vec![GaussianTerm::new(0, 0.6, -0.15).unwrap()]).unwrap(),
            (0..=2)
                .map(|l| {
                    ProjectorChannel::new(
                        l,
                        [-2, -1, 0, 2]
                            .map(|p| GaussianTerm::new(p, 0.6, 0.03).unwrap())
                            .to_vec(),
                    )
                    .unwrap()
                })
                .collect(),
        )
        .unwrap();
        (mol, basis, potential)
    }

    pub(super) fn move_model(
        mol: &Molecule,
        basis: &BasisSet,
        direction: &[[f64; 3]],
        step: f64,
    ) -> (Molecule, BasisSet) {
        let mut mol = mol.clone();
        let mut basis = basis.clone();
        for (atom, seed) in mol.atoms.iter_mut().zip(direction) {
            atom.position.x += step * seed[0];
            atom.position.y += step * seed[1];
            atom.position.z += step * seed[2];
        }
        for shell in &mut basis.shells {
            shell.center = mol.atoms[shell.atom].position;
        }
        (mol, basis)
    }

    #[test]
    fn model_gradient_matches_all_cartesian_energy_differences_and_force_signs() {
        let (mol, basis, potential) = model_fixture();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let controls = DirectionalSettings::default();
        let got = model_gradient(&ctx, &mol, &basis, &sites, controls).unwrap();
        let forces = got.forces();
        let scf = crate::rhf::ModelSettings {
            convergence: 1e-11,
            max_iterations: 200,
            ..crate::rhf::ModelSettings::default()
        };
        let h = 2e-4;
        for atom in 0..mol.len() {
            for axis in 0..3 {
                let mut direction = vec![[0.0; 3]; mol.len()];
                direction[atom][axis] = 1.0;
                let (mp, bp) = move_model(&mol, &basis, &direction, h);
                let (mm, bm) = move_model(&mol, &basis, &direction, -h);
                let plus = crate::rhf::run_model(&ctx, &mp, &bp, &sites, scf).unwrap();
                let minus = crate::rhf::run_model(&ctx, &mm, &bm, &sites, scf).unwrap();
                let fd = (plus.scf.energy_total - minus.scf.energy_total) / (2.0 * h);
                assert!(
                    (got.gradient[atom][axis] - fd).abs() < 1e-6,
                    "({atom},{axis}): gradient={}, FD={fd}",
                    got.gradient[atom][axis]
                );
                assert_eq!(
                    forces[atom][axis].to_bits(),
                    (-got.gradient[atom][axis]).to_bits()
                );
                assert!(got.energy_consistency_change[atom][axis] < 1e-9);
                assert_eq!(got.refinement[atom][axis][0].radial_order, 192);
                assert_eq!(got.refinement[atom][axis][0].polar_order, 48);
            }
        }
        for axis in 0..3 {
            assert!((got.gradient[0][axis] + got.gradient[1][axis]).abs() < 1e-10);
        }
        let r = mol.atoms[1].position;
        let g = got.gradient[1];
        for torque in [
            r.y * g[2] - r.z * g[1],
            r.z * g[0] - r.x * g[2],
            r.x * g[1] - r.y * g[0],
        ] {
            assert!(torque.abs() < 1e-9);
        }
        assert_eq!(got.reference.model.refinement[0].radial_order, 192);
        assert_eq!(got.reference.scf.n_occupied, 1);
        assert_eq!(
            got.reference.model.hamiltonian.effective_charges,
            vec![1, 1]
        );
        assert_eq!(got.reference.model.hamiltonian.removed_core_electrons, 10);
        assert_eq!(mol.atoms[0].z, 11);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_gradient_empty_model_matches_water_analytic_gradient() {
        let mol = parse(WATER, Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let ctx = Ctx::new();
        let got = model_gradient(&ctx, &mol, &basis, &[], DirectionalSettings::default()).unwrap();
        let expected =
            super::super::analytic::gradient(&ctx, &mol, &basis, &got.reference.scf).unwrap();
        for (g, a) in got.gradient.iter().flatten().zip(expected.iter().flatten()) {
            assert!((g - a).abs() < 1e-8);
        }
        assert!(got.refinement.iter().flatten().all(Vec::is_empty));
        assert!(got.reference.model.refinement.is_empty());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_gradient_threads_and_directional_contraction_agree() {
        let (mol, basis, potential) = model_fixture();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let settings = DirectionalSettings {
            value: semilocal::Settings {
                max_rounds: 1,
                ..semilocal::Settings::default()
            },
            ..DirectionalSettings::default()
        };
        let eval = || model_gradient(&Ctx::new(), &mol, &basis, &sites, settings).unwrap();
        let want = eval();
        for threads in [1, 2, 4] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(eval);
            for (a, b) in got
                .gradient
                .iter()
                .flatten()
                .zip(want.gradient.iter().flatten())
            {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            assert_eq!(
                got.reference.scf.energy_total.to_bits(),
                want.reference.scf.energy_total.to_bits()
            );
            assert_eq!(got.refinement, want.refinement);
            assert_eq!(
                got.reference.model.refinement,
                want.reference.model.refinement
            );
        }
        let direction = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
        let tangent =
            model_directional(&Ctx::new(), &mol, &basis, &sites, &direction, settings).unwrap();
        let projected = qemicore_tensor::reduce::sum(
            &want
                .gradient
                .iter()
                .flatten()
                .zip(direction.iter().flatten())
                .map(|(g, d)| g * d)
                .collect::<Vec<_>>(),
        );
        assert!((projected - tangent.derivative).abs() < 1e-9);
        assert_eq!(
            want.reference.scf.energy_total.to_bits(),
            tangent.reference.scf.energy_total.to_bits()
        );
    }

    #[test]
    fn model_gradient_refuses_invalid_rank_settings_ranges_and_resources() {
        let (mol, basis, potential) = model_fixture();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let settings = DirectionalSettings::default();
        for rounds in [0, 3, usize::MAX] {
            let mut bad = settings;
            bad.value.max_rounds = rounds;
            assert_eq!(
                model_gradient(&ctx, &mol, &basis, &sites, bad)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        for alpha in [1e300, 1e-300] {
            let mut bad = basis.clone();
            bad.shells[0].exponents[0] = alpha;
            assert_eq!(
                model_gradient(&ctx, &mol, &bad, &sites, settings)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut rank = basis.clone();
        rank.shells[1] = rank.shells[0].clone();
        assert_eq!(
            model_gradient(&ctx, &mol, &rank, &sites, settings)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let mut open = mol.clone();
        open.multiplicity = 3;
        assert_eq!(
            model_gradient(&ctx, &open, &basis, &sites, settings)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        for limit in [1, 8 << 20, 24 << 20, 28 << 20] {
            let limited = Ctx::new().with_memory_limit(limit);
            assert_eq!(
                model_gradient(&limited, &mol, &basis, &sites, settings)
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(limited.memory().used(), 0);
        }
        ctx.cancel_token().cancel();
        assert_eq!(
            model_gradient(&ctx, &mol, &basis, &sites, settings)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_gradient_later_component_refinement_failure_returns_no_partial_vector() {
        use qemicore_basis::ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp};
        let (mut mol, _, _) = model_fixture();
        mol.atoms[1].position = qemicore_mol::Point::bohr(0.0, 4.0 / 1.6_f64.sqrt(), 0.0);
        let basis = BasisSet {
            name: "one-orbital full-gradient refinement".into(),
            shells: vec![
                qemicore_basis::Shell::new(
                    0,
                    vec![1.6, 0.1],
                    &[0.7, 0.3],
                    mol.atoms[1].position,
                    1,
                )
                .unwrap(),
            ],
        };
        let potential = SemilocalEcp::new(
            LocalEcp::new(11, 10, vec![]).unwrap(),
            vec![ProjectorChannel::new(2, vec![GaussianTerm::new(-2, 0.6, 0.7).unwrap()]).unwrap()],
        )
        .unwrap();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        let mut settings = DirectionalSettings {
            value: semilocal::Settings {
                tolerance: 1e-6,
                max_rounds: 1,
            },
            derivative_tolerance: 1e-13,
        };
        // The first (x) component succeeds; y requires the second mesh.
        model_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[1.0, 0.0, 0.0], [0.0; 3]],
            settings,
        )
        .unwrap();
        assert!(
            matches!(model_gradient(&ctx, &mol, &basis, &sites, settings),
            Err(QError::Numeric { message, .. }) if message.contains("failed directional refinement"))
        );
        assert_eq!(ctx.memory().used(), 0);
        settings.value.max_rounds = 2;
        let got = model_gradient(&ctx, &mol, &basis, &sites, settings).unwrap();
        for report in got.refinement.iter().flatten().flatten() {
            assert_eq!(report.radial_order, 192);
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_gradient_component_guard_rejects_stale_terms_and_energy() {
        let (mol, basis, potential) = model_fixture();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new();
        let settings = DirectionalSettings::default();
        let direction = [[1.0, 0.0, 0.0], [0.0; 3]];
        let terms = semilocal::directional_terms_on_finest_mesh(
            &ctx, &mol, &basis, &sites, &direction, settings,
        )
        .unwrap();
        let mut reference = model_reference(&ctx, &mol, &basis, &terms, settings).unwrap();
        for mutation in 0..5 {
            let saved = reference.model.hamiltonian.clone();
            let reports = reference.model.refinement.clone();
            match mutation {
                0 => reference.model.hamiltonian.attraction.set(0, 0, 0.0),
                1 => reference.model.hamiltonian.nuclear_repulsion += 1.0,
                2 => reference.model.hamiltonian.occupation.alpha += 1,
                3 => reference.model.hamiltonian.removed_core_electrons = 0,
                _ => reference.model.refinement[0].radial_order = 96,
            }
            assert!(
                matches!(contract_model_derivative(&ctx, &mol, &basis, &reference, &direction, &terms),
                Err(QError::Numeric { operation, .. }) if operation == "model RHF component consistency")
            );
            reference.model.hamiltonian = saved;
            reference.model.refinement = reports;
        }
        reference.scf.energy_total += 1.0;
        assert!(
            matches!(contract_model_derivative(&ctx, &mol, &basis, &reference, &direction, &terms),
            Err(QError::Numeric { operation, .. }) if operation == "model RHF derivative energy consistency")
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_gradient_maximal_retained_layout_fits_reservation() {
        use std::mem::size_of;
        // 96 components, 32 sites, 48 radial terms/site. Retain only derivative
        // reports per component, plus common values and one streamed dual set.
        let report =
            size_of::<semilocal::Refinement>() + 48 * size_of::<semilocal::TermRefinement>();
        let reports = (96 * 32 + 3 * 32) * report;
        let matrices = 12 * 32 * 32 * size_of::<f64>();
        let containers_and_small_state = 1 << 20;
        assert!(
            reports + matrices + containers_and_small_state
                < usize::try_from(MODEL_GRADIENT_WORKSPACE_BYTES).unwrap()
        );
        // Existing model solve: 16 MiB plus temporary dense integral admission.
        const { assert!(MODEL_GRADIENT_WORKSPACE_BYTES + (16 << 20) + (8 << 20) <= 32 << 20) };
    }

    #[test]
    fn model_directional_matches_reconverged_spd_energy_differences_and_needs_pulay() {
        use qemicore_ints::relativistic::semilocal;
        let (mol, base, potential) = model_fixture();
        let direction = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let controls = semilocal::DirectionalSettings::default();
        for pure in [false, true] {
            let mut basis = base.clone();
            for l in [1, 2] {
                let mut shell =
                    qemicore_basis::Shell::new(l, vec![0.6], &[1.0], mol.atoms[1].position, 1)
                        .unwrap();
                shell.pure = pure;
                basis.shells.push(shell);
            }
            let ctx = Ctx::new().with_memory_limit(32 << 20);
            let got = model_directional(&ctx, &mol, &basis, &sites, &direction, controls).unwrap();
            let settings = crate::rhf::ModelSettings {
                convergence: 1e-11,
                max_iterations: 200,
                quadrature: controls.value,
                ..crate::rhf::ModelSettings::default()
            };
            let h = 2e-4;
            let (mp, bp) = move_model(&mol, &basis, &direction, h);
            let (mm, bm) = move_model(&mol, &basis, &direction, -h);
            let plus = crate::rhf::run_model(&ctx, &mp, &bp, &sites, settings).unwrap();
            let minus = crate::rhf::run_model(&ctx, &mm, &bm, &sites, settings).unwrap();
            let fd = (plus.scf.energy_total - minus.scf.energy_total) / (2.0 * h);
            assert!(
                (got.derivative - fd).abs() < 1e-6,
                "pure={pure}: AD={}, FD={fd}",
                got.derivative
            );
            let terms =
                semilocal::directional_terms(&ctx, &mol, &basis, &sites, &direction, controls)
                    .unwrap();
            let zero = Matrix::zeros(basis.n_functions(), basis.n_functions());
            let without_pulay = qemicore_ints::autodiff::rhf_model_lagrangian(
                &ctx,
                &mol,
                &basis,
                &got.reference.scf.density,
                &zero,
                &direction,
                &terms.hamiltonian,
            )
            .unwrap();
            assert!(
                (without_pulay.derivative - got.derivative).abs() > 1e-4,
                "Pulay omission must be detectably wrong"
            );
            assert!(got.energy_consistency_change < 1e-9);
            assert_eq!(got.reference.scf.n_occupied, 1);
            assert_eq!(
                got.reference.model.hamiltonian.effective_charges,
                vec![1, 1]
            );
            assert_eq!(got.reference.model.hamiltonian.removed_core_electrons, 10);
            assert_eq!(mol.atoms[0].z, 11);
            assert_eq!(mol.n_electrons().unwrap(), 12);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn model_directional_empty_sites_match_ordinary_analytic_gradient() {
        let mol = parse("2\n\nH 0 0 0\nH 0.2 0.1 0.74\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("6-31G", &mol).unwrap();
        let direction = [[0.2, -0.1, 0.3], [-0.3, 0.4, -0.2]];
        let got = model_directional(
            &Ctx::new(),
            &mol,
            &basis,
            &[],
            &direction,
            DirectionalSettings::default(),
        )
        .unwrap();
        let analytic =
            super::super::analytic::gradient(&Ctx::new(), &mol, &basis, &got.reference.scf)
                .unwrap();
        let expected = qemicore_tensor::reduce::sum(
            &analytic
                .iter()
                .flatten()
                .zip(direction.iter().flatten())
                .map(|(g, d)| g * d)
                .collect::<Vec<_>>(),
        );
        assert!((got.derivative - expected).abs() < 1e-8);
        assert!(got.refinement.is_empty());
    }

    #[test]
    fn model_directional_solves_on_derivative_mesh_not_the_coarser_value_mesh() {
        use qemicore_basis::ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp};
        use qemicore_ints::relativistic::semilocal;
        let (mut mol, _, _) = model_fixture();
        mol.atoms[1].position = qemicore_mol::Point::bohr(4.0 / 1.6_f64.sqrt(), 0.0, 0.0);
        // One AO on the unassigned atom makes the SCF solution analytic while
        // still exercising a displaced nonlocal projector and its refinement.
        let basis = BasisSet {
            name: "one-orbital mesh consistency".into(),
            shells: vec![
                qemicore_basis::Shell::new(
                    0,
                    vec![1.6, 0.1],
                    &[0.7, 0.3],
                    mol.atoms[1].position,
                    1,
                )
                .unwrap(),
            ],
        };
        let potential = SemilocalEcp::new(
            LocalEcp::new(11, 10, vec![]).unwrap(),
            vec![ProjectorChannel::new(2, vec![GaussianTerm::new(-2, 0.6, 0.7).unwrap()]).unwrap()],
        )
        .unwrap();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let settings = semilocal::DirectionalSettings {
            value: semilocal::Settings {
                tolerance: 1e-6,
                max_rounds: 2,
            },
            derivative_tolerance: 1e-13,
        };
        let ctx = Ctx::new();
        let coarse = semilocal::terms(&ctx, &mol, &basis, &sites, settings.value).unwrap();
        assert_eq!(coarse.refinement[0].radial_order, 96);
        let got = model_directional(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[0.0; 3], [1.0, 0.0, 0.0]],
            settings,
        )
        .unwrap();
        assert_eq!(got.refinement[0].derivative.radial_order, 192);
        assert_eq!(got.reference.model.refinement[0], got.refinement[0].value);
        let exact = semilocal::directional_terms(
            &ctx,
            &mol,
            &basis,
            &sites,
            &[[0.0; 3], [1.0, 0.0, 0.0]],
            settings,
        )
        .unwrap();
        assert_eq!(
            got.reference
                .model
                .hamiltonian
                .attraction
                .get(0, 0)
                .to_bits(),
            exact.hamiltonian.hamiltonian.attraction.get(0, 0).to_bits()
        );
    }

    #[test]
    fn model_directional_translation_linearity_and_threads_are_consistent() {
        use qemicore_ints::relativistic::semilocal;
        let (mol, basis, potential) = model_fixture();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let a = [[0.2, -0.1, 0.3], [0.0; 3]];
        let b = [[0.0; 3], [-0.3, 0.4, -0.2]];
        let ab = [a[0], b[1]];
        let eval = |d: &[[f64; 3]]| {
            model_directional(
                &Ctx::new(),
                &mol,
                &basis,
                &sites,
                d,
                DirectionalSettings::default(),
            )
            .unwrap()
        };
        let (ra, rb, rab) = (eval(&a), eval(&b), eval(&ab));
        assert!((ra.derivative + rb.derivative - rab.derivative).abs() < 1e-9);
        assert!(eval(&[[0.2, -0.3, 0.4]; 2]).derivative.abs() < 1e-10);
        assert_eq!(eval(&[[0.0; 3]; 2]).derivative.abs().to_bits(), 0);
        for threads in [1, 2, 4] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| eval(&ab));
            assert_eq!(got.derivative.to_bits(), rab.derivative.to_bits());
            assert_eq!(
                got.reference.scf.energy_total.to_bits(),
                rab.reference.scf.energy_total.to_bits()
            );
            assert_eq!(got.refinement, rab.refinement);
        }
    }

    #[test]
    fn model_directional_refuses_bad_directions_projected_references_and_resources() {
        use qemicore_ints::relativistic::semilocal;
        let (mol, basis, potential) = model_fixture();
        let sites = [semilocal::Site {
            atom: 0,
            potential: &potential,
        }];
        let ctx = Ctx::new().with_memory_limit(32 << 20);
        for direction in [
            vec![],
            vec![[f64::NAN, 0.0, 0.0]; 2],
            vec![[1.1, 0.0, 0.0]; 2],
        ] {
            assert_eq!(
                model_directional(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    &direction,
                    DirectionalSettings::default()
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let mut rank = basis.clone();
        rank.shells[1] = rank.shells[0].clone();
        assert_eq!(
            model_directional(
                &ctx,
                &mol,
                &rank,
                &sites,
                &[[0.0; 3]; 2],
                DirectionalSettings::default()
            )
            .unwrap_err()
            .code(),
            "UNSUPPORTED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let mut open = mol.clone();
        open.multiplicity = 3;
        assert_eq!(
            model_directional(
                &ctx,
                &open,
                &basis,
                &sites,
                &[[0.0; 3]; 2],
                DirectionalSettings::default()
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        for limit in [1, 16 << 20, 21 << 20] {
            let ctx = Ctx::new().with_memory_limit(limit);
            assert_eq!(
                model_directional(
                    &ctx,
                    &mol,
                    &basis,
                    &sites,
                    &[[0.0; 3]; 2],
                    DirectionalSettings::default()
                )
                .unwrap_err()
                .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        ctx.cancel_token().cancel();
        assert_eq!(
            model_directional(
                &ctx,
                &mol,
                &basis,
                &sites,
                &[[0.0; 3]; 2],
                DirectionalSettings::default()
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn water_ad_matches_analytic_and_reconverged_finite_differences() {
        let ctx = Ctx::new();
        let mol = parse(WATER, Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let reference = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, settings()).unwrap();
        let analytic = super::super::analytic::gradient(&ctx, &mol, &basis, &reference).unwrap();
        let ad = gradient(&ctx, &mol, &basis).unwrap();
        let numerical =
            super::super::numerical::numerical_gradient(&ctx, &mol, 5e-4, &|ctx, mol| {
                let basis = BasisSet::build("STO-3G", mol)?;
                Ok(crate::rhf::run(ctx, mol, &basis, &MdEngine, settings())?.energy_total)
            })
            .unwrap();
        for atom in 0..mol.len() {
            for axis in 0..3 {
                assert!(
                    (ad[atom][axis] - analytic[atom][axis]).abs() < 1e-8,
                    "atom={atom}, axis={axis}: AD={}, analytic={}",
                    ad[atom][axis],
                    analytic[atom][axis]
                );
                assert!(
                    (ad[atom][axis] - numerical.components[atom][axis]).abs() < 1e-6,
                    "atom={atom}, axis={axis}: AD={}, FD={}",
                    ad[atom][axis],
                    numerical.components[atom][axis]
                );
            }
        }
        for axis in 0..3 {
            assert!(ad.iter().map(|g| g[axis]).sum::<f64>().abs() < 1e-10);
        }
    }

    #[test]
    fn lagrangian_value_pulay_term_and_directional_linearity_are_explicit() {
        let ctx = Ctx::new();
        for (xyz, charge) in [
            ("2\n\nH 0 0 0\nH 0.2 0.1 0.74\n", 0),
            ("2\n\nHe 0 0 0\nH 0.1 0.2 0.85\n", 1),
        ] {
            let mol = parse(xyz, Format::Xyz, charge, 1).unwrap();
            let basis = BasisSet::build("6-31G", &mol).unwrap();
            let reference = crate::rhf::run(&ctx, &mol, &basis, &MdEngine, settings()).unwrap();
            let w = super::super::analytic::energy_weighted_density(&reference);
            let s = MdEngine
                .one_electron(
                    &ctx,
                    &mol,
                    &basis,
                    OneElectronOperator::Overlap,
                    Derivative::Value,
                )
                .unwrap();
            let direction = [[0.1, -0.2, 0.3], [-0.3, 0.5, 0.7]];
            let contract = |w: &Matrix<f64>, d: &[[f64; 3]]| {
                qemicore_ints::autodiff::rhf_lagrangian(
                    &ctx,
                    &mol,
                    &basis,
                    &reference.density,
                    w,
                    d,
                )
                .unwrap()
            };
            let l = contract(&w, &direction);
            let trace = crate::driver::trace_product(&w, &s);
            assert!((l.value + trace - reference.energy_total).abs() < 1e-10);
            let analytic =
                super::super::analytic::gradient(&ctx, &mol, &basis, &reference).unwrap();
            let want: f64 = analytic
                .iter()
                .flatten()
                .zip(direction.iter().flatten())
                .map(|(a, b)| a * b)
                .sum();
            assert!((l.derivative - want).abs() < 1e-8);
            let doubled = direction.map(|p| p.map(|x| 2.0 * x));
            assert!((contract(&w, &doubled).derivative - 2.0 * l.derivative).abs() < 1e-12);
            assert!(contract(&w, &[[1.0, 0.2, -0.3]; 2]).derivative.abs() < 1e-12);
            let zero = Matrix::zeros(basis.n_functions(), basis.n_functions());
            assert!(
                (contract(&zero, &direction).derivative - l.derivative).abs() > 1e-3,
                "omitting Pulay must be detectably wrong"
            );
        }
    }

    #[test]
    fn water_gradient_is_bitwise_independent_of_thread_count() {
        let mol = parse(WATER, Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    gradient(&Ctx::new(), &mol, &basis)
                        .unwrap()
                        .into_iter()
                        .flatten()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>()
                })
        };
        let single = run(1);
        for threads in [2, 4] {
            assert_eq!(run(threads), single);
        }
    }

    #[test]
    fn invalid_inputs_cancellation_and_memory_refusals_release_the_budget() {
        let mol = parse("2\n\nH 0 0 0\nH 0 0 0.74\n", Format::Xyz, 0, 1).unwrap();
        let basis = BasisSet::build("STO-3G", &mol).unwrap();
        let p = Matrix::zeros(2, 2);
        let direction = [[0.0; 3]; 2];
        let run = |ctx: &Ctx, b: &BasisSet, d: &[[f64; 3]]| {
            qemicore_ints::autodiff::rhf_lagrangian(ctx, &mol, b, &p, &p, d)
        };
        let ctx = Ctx::new().with_memory_limit(1 << 20);
        assert_eq!(
            run(&ctx, &basis, &direction).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert!(run(&Ctx::new(), &basis, &[]).is_err());
        assert!(run(&Ctx::new(), &basis, &[[f64::NAN; 3]; 2]).is_err());
        let mut bad = basis.clone();
        bad.shells[0].center.x += 1.0;
        assert!(run(&Ctx::new(), &bad, &direction).is_err());
        bad = basis.clone();
        bad.shells[0].l = 3;
        assert!(run(&Ctx::new(), &bad, &direction).is_err());
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            gradient(&ctx, &mol, &basis).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
        let ctx = Ctx::new().with_memory_limit(16 << 20);
        run(&ctx, &basis, &direction).unwrap();
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn rank_projected_and_open_shell_references_are_refused() {
        let ctx = Ctx::new();
        let mol = parse("2\n\nH 0 0 0\nH 0 0 0.74\n", Format::Xyz, 0, 1).unwrap();
        let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
        basis.shells.push(basis.shells[0].clone());
        assert!(matches!(
            gradient(&ctx, &mol, &basis),
            Err(QError::Unsupported { .. })
        ));
        let atom = parse("1\n\nH 0 0 0\n", Format::Xyz, 0, 2).unwrap();
        let basis = BasisSet::build("STO-3G", &atom).unwrap();
        assert!(gradient(&ctx, &atom, &basis).is_err());
    }
}
