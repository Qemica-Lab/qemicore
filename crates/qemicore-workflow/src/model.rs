//! Bounded native ECP-model geometry evaluation and optimization.
//!
//! This explicit Rust-only adapter is separate from `JobSpec` execution: no
//! physical ECP job, cache identity, serialized result or coverage claim is
//! registered. It owns a fixed basis/model definition and moves only attached
//! AO centres when the molecule moves. It never rebuilds a custom basis by
//! its descriptive name or applies an all-electron gradient to a model state.
//!
//! The surface uses one fixed configured quadrature mesh and a tight fresh
//! model RHF reference at each geometry. Smooth stationary branches and fixed
//! full overlap rank are assumed, not certified. Leaving the bounded integral
//! domain or failing any refinement/SCF check aborts the optimization; it does
//! not silently extrapolate, loosen controls or return a partial success.

use qemicore_basis::{BasisSet, ecp::SemilocalEcp};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{self, DirectionalSettings, Site};
use qemicore_mol::Molecule;
use qemicore_opt::{Constraint, Constraints, Optimized, Settings};
use qemicore_scf::grad::autodiff::{ModelGradient, model_gradient};
use qemicore_tensor::workspace::Reservation;

const SURFACE_WORKSPACE_BYTES: u64 = 1 << 20;
const OPTIMIZER_WORKSPACE_BYTES: u64 = 4 << 20;

pub mod analytic;
pub mod extended;
pub mod spin;

/// Immutable, explicitly unvalidated physical model and attached basis.
#[derive(Debug, Clone)]
pub struct Surface {
    definition: Definition,
    quadrature: DirectionalSettings,
}

#[derive(Debug, Clone)]
struct Definition {
    initial: Molecule,
    basis: BasisSet,
    models: Vec<(usize, SemilocalEcp)>,
}

/// An optimizer outcome with a freshly verified model state at its geometry.
#[derive(Debug)]
pub struct ModelOptimization {
    /// Accepted trajectory and geometry. Inspect `converged`: a cycle ceiling
    /// returns `false`, not a fabricated successful optimization.
    pub optimization: Optimized,
    /// Fresh native model reference, gradient/forces and mesh diagnostics.
    /// Its energy and gradient match the optimizer's final values exactly.
    pub final_state: ModelGradient,
}

impl Surface {
    /// Copy and validate a fixed model definition at its starting geometry.
    ///
    /// Validates native integral bounds and positive equal valence occupations
    /// using a zero-seed fixed-mesh assembly. This is not an SCF solve or a
    /// physical ECP/basis-pair certificate; derivative checks occur on evaluation.
    /// No filesystem or network resources are read. Models are kept in atom order.
    ///
    /// # Errors
    /// Propagates model/domain/settings, cancellation and memory refusals.
    pub fn new(
        ctx: &Ctx,
        initial: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        quadrature: DirectionalSettings,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        qemicore_ints::autodiff::validate(initial, basis)?;
        let _memory = Reservation::new(ctx, SURFACE_WORKSPACE_BYTES)?;
        let seed = vec![[0.0; 3]; initial.len()];
        let terms = semilocal::directional_terms_on_finest_mesh(
            ctx, initial, basis, sites, &seed, quadrature,
        )?;
        let occupation = terms.hamiltonian.hamiltonian.occupation;
        if occupation.alpha == 0 || occupation.alpha != occupation.beta {
            return Err(invalid(
                "model RHF requires positive equal valence occupations",
            ));
        }
        ctx.check_cancelled()?;
        Ok(Self {
            definition: Definition::capture(initial, basis, sites),
            quadrature,
        })
    }

    /// Evaluate the same model at new coordinates, in Bohr.
    ///
    /// Physical atom numbers/order, charge and multiplicity must remain fixed.
    /// Shell order, normalization, exponents, coefficients and pure/Cartesian
    /// conventions are copied unchanged; only their atom-attached centres move.
    ///
    /// # Errors
    /// Refuses identity changes and propagates [`model_gradient`] failures.
    /// A 1 MiB surface reservation is additional to the gradient workspaces;
    /// a 48 MiB context admits the bounded evaluation and optimization layouts.
    pub fn evaluate(&self, ctx: &Ctx, molecule: &Molecule) -> Result<ModelGradient> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, SURFACE_WORKSPACE_BYTES)?;
        let basis = self.basis_at(molecule)?;
        let sites = self.definition.sites();
        model_gradient(ctx, molecule, &basis, &sites, self.quadrature)
    }

    /// Optimize this model from the supplied same-identity geometry.
    ///
    /// Reuses the native constrained RFO/BFGS optimizer and its convergence
    /// criteria. Constraints use zero-based atom indices, Bohr and radians.
    /// They are rebuilt/validated against this start, so a constraint validated
    /// for another molecule cannot reach unchecked coordinate indexing.
    /// Every trial gets a fresh co-moving basis, fixed-mesh gradient and SCF.
    /// One final reevaluation verifies the returned energy and gradient exactly.
    ///
    /// `optimization.converged=false` preserves the cycle-limited trajectory;
    /// the final SCF can be converged even when geometry optimization is not.
    /// The residual-energy estimate is heuristic, not a physical accuracy bound
    /// or proof of a minimum. No frequencies or stability verification are added.
    ///
    /// # Errors
    /// Propagates evaluation/optimizer/constraint failures without a partial
    /// result. Limits cycles to 256 and constraints to `3N` before allocation.
    /// Reserves 4 MiB for bounded optimizer arrays/trajectory, in addition to
    /// temporary surface/gradient workspaces. Cancellation releases reservations.
    pub fn optimize(
        &self,
        ctx: &Ctx,
        start: &Molecule,
        settings: Settings,
        constraints: &[Constraint],
    ) -> Result<ModelOptimization> {
        let (optimization, final_state) =
            self.definition
                .optimize(ctx, start, settings, constraints, |ctx, geometry| {
                    self.evaluate(ctx, geometry)
                })?;
        Ok(ModelOptimization {
            optimization,
            final_state,
        })
    }

    fn basis_at(&self, molecule: &Molecule) -> Result<BasisSet> {
        self.definition.basis_at(molecule)
    }
}

impl Definition {
    // Call only after native assembly has validated all identities and bounds.
    fn capture(initial: &Molecule, basis: &BasisSet, sites: &[Site<'_>]) -> Self {
        let mut models: Vec<_> = sites
            .iter()
            .map(|s| (s.atom, s.potential.clone()))
            .collect();
        models.sort_by_key(|s| s.0);
        Self {
            initial: initial.clone(),
            basis: basis.clone(),
            models,
        }
    }

    fn sites(&self) -> Vec<Site<'_>> {
        self.models
            .iter()
            .map(|(atom, potential)| Site {
                atom: *atom,
                potential,
            })
            .collect()
    }

    fn optimize<G: State>(
        &self,
        ctx: &Ctx,
        start: &Molecule,
        settings: Settings,
        constraints: &[Constraint],
        evaluate: impl Fn(&Ctx, &Molecule) -> Result<G>,
    ) -> Result<(Optimized, G)> {
        self.optimize_with(
            ctx,
            start,
            settings,
            constraints,
            |ctx, geometry| Ok(evaluate(ctx, geometry)?.into_energy_gradient()),
            |ctx, geometry| evaluate(ctx, geometry),
        )
    }

    // Separate trial ownership from the returned state's lifetime. The legacy
    // wrapper evaluates both on the child; borrowed spin states finalize on
    // their caller context while this reservation remains held.
    fn optimize_with<G: State>(
        &self,
        ctx: &Ctx,
        start: &Molecule,
        settings: Settings,
        constraints: &[Constraint],
        evaluate: impl Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
        finalize: impl FnOnce(&Ctx, &Molecule) -> Result<G>,
    ) -> Result<(Optimized, G)> {
        let ctx = ctx.child("model/optimize");
        ctx.check_cancelled()?;
        self.basis_at(start)?;
        settings.validate()?;
        if settings.max_cycles > 256 || constraints.len() > 3 * start.len() {
            return Err(invalid(
                "bounded model optimization allows at most 256 cycles and 3N constraints",
            ));
        }
        let _memory = Reservation::new(&ctx, OPTIMIZER_WORKSPACE_BYTES)?;
        let constraints = Constraints::new(constraints.to_vec(), start)?;
        let optimization =
            qemicore_opt::run_constrained(&ctx, start, settings, &constraints, evaluate)?;
        let final_state = finalize(&ctx, &optimization.molecule)?;
        verify_final(&optimization, &final_state)?;
        ctx.check_cancelled()?;
        Ok((optimization, final_state))
    }

    fn check_identity(&self, molecule: &Molecule) -> Result<()> {
        if molecule.len() != self.initial.len()
            || molecule.charge != self.initial.charge
            || molecule.multiplicity != self.initial.multiplicity
            || !molecule
                .atoms
                .iter()
                .zip(&self.initial.atoms)
                .all(|(a, b)| a.z == b.z)
        {
            return Err(invalid(
                "model surface requires unchanged atom identities/order, charge and multiplicity",
            ));
        }
        // Check before any optimizer geometry/model-Hessian arithmetic.
        if molecule.atoms.iter().any(|a| {
            ![a.position.x, a.position.y, a.position.z]
                .iter()
                .all(|x| x.is_finite())
        }) {
            return Err(invalid("model surface requires finite coordinates"));
        }
        molecule.nuclear_repulsion()?;
        Ok(())
    }

    fn basis_at(&self, molecule: &Molecule) -> Result<BasisSet> {
        self.check_identity(molecule)?;
        let mut basis = self.basis.clone();
        for shell in &mut basis.shells {
            shell.center = molecule.atoms[shell.atom].position;
        }
        qemicore_ints::autodiff::validate(molecule, &basis)?;
        Ok(basis)
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "model.surface".into(),
        message: message.into(),
    }
}

trait State {
    fn energy(&self) -> f64;
    fn gradient(&self) -> &[[f64; 3]];
    fn into_energy_gradient(self) -> (f64, Vec<[f64; 3]>);
}

impl State for ModelGradient {
    fn energy(&self) -> f64 {
        self.reference.scf.energy_total
    }
    fn gradient(&self) -> &[[f64; 3]] {
        &self.gradient
    }
    fn into_energy_gradient(self) -> (f64, Vec<[f64; 3]>) {
        (self.reference.scf.energy_total, self.gradient)
    }
}

fn verify_final(optimized: &Optimized, state: &impl State) -> Result<()> {
    if optimized.energy.to_bits() != state.energy().to_bits()
        || optimized.gradient.len() != state.gradient().len()
        || !optimized
            .gradient
            .iter()
            .flatten()
            .zip(state.gradient().iter().flatten())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    {
        return Err(QError::Numeric {
            operation: "model optimization final-state verification".into(),
            message: "fresh model energy/gradient differs from the optimizer's final state".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::{
        Shell,
        ecp::{GaussianTerm, LocalEcp, ProjectorChannel},
    };
    use qemicore_mol::{Atom, Point};

    pub(super) fn fixture(nonlocal: bool) -> (Molecule, BasisSet, SemilocalEcp) {
        let molecule = Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(0.0, 0.0, 2.2)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet {
            name: "unregistered synthetic moving basis".into(),
            shells: (0..2)
                .map(|atom| {
                    Shell::new(
                        0,
                        vec![0.8, 0.4],
                        &[0.7, 0.3],
                        molecule.atoms[atom].position,
                        atom,
                    )
                    .unwrap()
                })
                .collect(),
        };
        let channels = if nonlocal {
            vec![ProjectorChannel::new(1, vec![GaussianTerm::new(0, 0.6, 0.02).unwrap()]).unwrap()]
        } else {
            vec![]
        };
        let potential =
            SemilocalEcp::new(LocalEcp::new(11, 10, vec![]).unwrap(), channels).unwrap();
        (molecule, basis, potential)
    }

    fn surface(
        ctx: &Ctx,
        molecule: &Molecule,
        basis: &BasisSet,
        potential: &SemilocalEcp,
    ) -> Surface {
        Surface::new(
            ctx,
            molecule,
            basis,
            &[Site { atom: 0, potential }],
            DirectionalSettings {
                value: semilocal::Settings {
                    max_rounds: 1,
                    ..semilocal::Settings::default()
                },
                ..DirectionalSettings::default()
            },
        )
        .unwrap()
    }

    fn distance(molecule: &Molecule) -> f64 {
        Constraint::Bond {
            atoms: [0, 1],
            target: 1.0,
        }
        .value(molecule)
    }

    #[test]
    fn surface_moves_owned_custom_shells_without_renormalizing_or_reordering() {
        let (mut molecule, mut basis, potential) = fixture(false);
        for (atom, l, pure) in [(1, 1, false), (0, 2, true), (1, 2, false)] {
            let mut shell =
                Shell::new(l, vec![0.7], &[1.0], molecule.atoms[atom].position, atom).unwrap();
            shell.pure = pure;
            basis.shells.push(shell);
        }
        basis.shells.reverse();
        let original = basis.clone();
        let s = surface(&Ctx::new(), &molecule, &basis, &potential);
        // Caller mutations cannot change the captured definition.
        basis.shells[0].coefficients[0] = 100.0;
        molecule.atoms[1].position = Point::bohr(0.2, -0.3, 1.8);
        let moved = s.basis_at(&molecule).unwrap();
        assert_eq!(moved.name, original.name);
        for (a, b) in moved.shells.iter().zip(&original.shells) {
            assert_eq!(a.atom, b.atom);
            assert_eq!(a.l, b.l);
            assert_eq!(a.pure, b.pure);
            assert_eq!(a.exponents, b.exponents);
            assert_eq!(a.coefficients, b.coefficients);
            assert_eq!(a.center, molecule.atoms[a.atom].position);
        }
    }

    #[test]
    fn displaced_surface_evaluation_matches_explicit_native_model() {
        let (mut molecule, mut basis, potential) = fixture(true);
        let ctx = Ctx::new().with_memory_limit(48 << 20);
        let s = surface(&ctx, &molecule, &basis, &potential);
        let before = s.evaluate(&ctx, &molecule).unwrap();
        molecule.atoms[1].position = Point::bohr(0.2, -0.1, 1.7);
        for shell in &mut basis.shells {
            shell.center = molecule.atoms[shell.atom].position;
        }
        let got = s.evaluate(&ctx, &molecule).unwrap();
        let expected = model_gradient(
            &ctx,
            &molecule,
            &basis,
            &[Site {
                atom: 0,
                potential: &potential,
            }],
            s.quadrature,
        )
        .unwrap();
        assert_eq!(
            got.reference.scf.energy_total.to_bits(),
            expected.reference.scf.energy_total.to_bits()
        );
        assert!((got.reference.scf.energy_total - before.reference.scf.energy_total).abs() > 1e-3);
        for (a, b) in got
            .gradient
            .iter()
            .flatten()
            .zip(expected.gradient.iter().flatten())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(got.refinement, expected.refinement);
        assert_eq!(
            got.reference.model.hamiltonian.effective_charges,
            vec![1, 1]
        );
        assert_eq!(got.reference.model.hamiltonian.removed_core_electrons, 10);
        assert_eq!(molecule.atoms[0].z, 11);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn effective_charge_model_optimizes_to_independent_all_electron_minimum() {
        let (molecule, basis, potential) = fixture(false);
        let ctx = Ctx::new().with_memory_limit(48 << 20);
        let s = surface(&ctx, &molecule, &basis, &potential);
        let initial = s
            .evaluate(&ctx, &molecule)
            .unwrap()
            .reference
            .scf
            .energy_total;
        let settings = Settings {
            max_force: 1e-6,
            rms_force: 1e-6,
            max_displacement: 1e-5,
            rms_displacement: 1e-5,
            ..Settings::default()
        };
        let got = s.optimize(&ctx, &molecule, settings, &[]).unwrap();
        assert!(got.optimization.converged);
        assert!(!got.optimization.cycles.is_empty());
        assert!(got.optimization.energy < initial - 1e-3);
        let mut hydrogen = molecule.clone();
        hydrogen.atoms[0].z = 1;
        let reference = qemicore_opt::run(&ctx, &hydrogen, settings, |ctx, geometry| {
            let mut b = basis.clone();
            for shell in &mut b.shells {
                shell.center = geometry.atoms[shell.atom].position;
            }
            let scf = qemicore_scf::rhf::run(
                ctx,
                geometry,
                &b,
                &qemicore_ints::MdEngine,
                qemicore_scf::ScfSettings {
                    convergence: 1e-11,
                    guess: qemicore_scf::guess::InitialGuess::Core,
                    ..qemicore_scf::ScfSettings::default()
                },
            )?;
            let gradient = qemicore_scf::grad::analytic::gradient(ctx, geometry, &b, &scf)?;
            Ok((scf.energy_total, gradient))
        })
        .unwrap();
        assert!(reference.converged);
        assert!(
            (distance(&got.optimization.molecule) - distance(&reference.molecule)).abs() < 1e-4
        );
        assert!((got.optimization.energy - reference.energy).abs() < 1e-9);
        assert_eq!(got.optimization.molecule.atoms[0].z, 11);
        assert_eq!(got.final_state.reference.scf.n_occupied, 1);
        verify_final(&got.optimization, &got.final_state).unwrap();
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn semilocal_constraint_is_enforced_and_raw_force_is_retained() {
        let (molecule, basis, potential) = fixture(true);
        let ctx = Ctx::new().with_memory_limit(48 << 20);
        let s = surface(&ctx, &molecule, &basis, &potential);
        let constraints = [Constraint::Bond {
            atoms: [0, 1],
            target: 1.8,
        }];
        let got = s
            .optimize(&ctx, &molecule, Settings::default(), &constraints)
            .unwrap();
        assert!(got.optimization.converged);
        assert!((distance(&got.optimization.molecule) - 1.8).abs() < 1e-10);
        assert!(got.optimization.max_force < 1e-10);
        assert!(
            got.final_state
                .gradient
                .iter()
                .flatten()
                .any(|g| g.abs() > 1e-3)
        );
        assert_eq!(
            got.final_state.reference.model.refinement[0].radial_order,
            96
        );
        let repeat = s
            .optimize(&ctx, &molecule, Settings::default(), &constraints)
            .unwrap();
        assert_eq!(
            got.optimization.energy.to_bits(),
            repeat.optimization.energy.to_bits()
        );
        assert_eq!(got.optimization.molecule, repeat.optimization.molecule);
        assert_eq!(got.final_state.refinement, repeat.final_state.refinement);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn cycle_limited_model_result_can_restart_without_claiming_convergence() {
        let (molecule, basis, potential) = fixture(false);
        let ctx = Ctx::new();
        let s = surface(&ctx, &molecule, &basis, &potential);
        let got = s
            .optimize(
                &ctx,
                &molecule,
                Settings {
                    max_cycles: 1,
                    ..Settings::default()
                },
                &[],
            )
            .unwrap();
        assert!(!got.optimization.converged);
        assert_eq!(got.optimization.cycles.len(), 1);
        verify_final(&got.optimization, &got.final_state).unwrap();
        let resumed = s
            .optimize(&ctx, &got.optimization.molecule, Settings::default(), &[])
            .unwrap();
        assert!(resumed.optimization.converged);
        assert!(resumed.optimization.energy < got.optimization.energy);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn surface_refuses_identity_domain_settings_and_constraint_changes() {
        let (molecule, basis, potential) = fixture(true);
        let ctx = Ctx::new();
        let s = surface(&ctx, &molecule, &basis, &potential);
        for mutation in 0..7 {
            let mut bad = molecule.clone();
            match mutation {
                0 => bad.atoms.clear(),
                1 => bad.atoms[0].z = 1,
                2 => bad.charge = 2,
                3 => bad.multiplicity = 3,
                4 => bad.atoms[0].position.x = f64::NAN,
                5 => bad.atoms[0].position.x = 1e300,
                _ => bad.atoms[1].position = bad.atoms[0].position,
            }
            assert!(s.evaluate(&ctx, &bad).is_err());
            assert!(s.optimize(&ctx, &bad, Settings::default(), &[]).is_err());
            assert_eq!(ctx.memory().used(), 0);
        }
        for cycles in [0, 257, usize::MAX] {
            assert_eq!(
                s.optimize(
                    &ctx,
                    &molecule,
                    Settings {
                        max_cycles: cycles,
                        ..Settings::default()
                    },
                    &[]
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        for constraints in [
            vec![Constraint::Bond {
                atoms: [0, 2],
                target: 1.5,
            }],
            vec![
                Constraint::Bond {
                    atoms: [0, 1],
                    target: 1.5
                };
                7
            ],
        ] {
            assert_eq!(
                s.optimize(&ctx, &molecule, Settings::default(), &constraints)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut outside = molecule.clone();
        outside.atoms[1].position.z = 10.0;
        assert_eq!(
            s.evaluate(&ctx, &outside).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            s.optimize(&ctx, &outside, Settings::default(), &[])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let mut bad_basis = basis.clone();
        bad_basis.shells[0].center.z += 1.0;
        assert!(Surface::new(&ctx, &molecule, &bad_basis, &[], s.quadrature).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn surface_memory_and_mid_optimization_cancellation_release_reservations() {
        use qemicore_common::ctx::{Detail, Progress, ProgressSink};
        use std::sync::Arc;
        struct CancelAfterCycle(Ctx);
        impl ProgressSink for CancelAfterCycle {
            fn emit(&self, event: &Progress) {
                if matches!(event.detail, Detail::OptCycle { .. }) {
                    self.0.cancel_token().cancel();
                }
            }
        }
        let (molecule, basis, potential) = fixture(false);
        let s = surface(&Ctx::new(), &molecule, &basis, &potential);
        for limit in [1, 4 << 20, 16 << 20, 32 << 20] {
            let ctx = Ctx::new().with_memory_limit(limit);
            assert_eq!(
                s.optimize(&ctx, &molecule, Settings::default(), &[])
                    .unwrap_err()
                    .code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(ctx.memory().used(), 0);
        }
        let ctx = Ctx::new().with_memory_limit(48 << 20);
        let ctx = ctx.clone().with_progress(Arc::new(CancelAfterCycle(ctx)));
        assert_eq!(
            s.optimize(&ctx, &molecule, Settings::default(), &[])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert!(ctx.cancel_token().is_cancelled());
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(s.evaluate(&ctx, &molecule).unwrap_err().code(), "CANCELLED");
        assert_eq!(
            Surface::new(&ctx, &molecule, &basis, &[], s.quadrature)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn final_model_verification_rejects_stale_energy_and_gradient() {
        let (molecule, basis, potential) = fixture(false);
        let ctx = Ctx::new();
        let s = surface(&ctx, &molecule, &basis, &potential);
        let mut got = s
            .optimize(
                &ctx,
                &molecule,
                Settings::default(),
                &[Constraint::Bond {
                    atoms: [0, 1],
                    target: 1.8,
                }],
            )
            .unwrap();
        let energy = got.optimization.energy;
        got.optimization.energy += 1.0;
        assert_eq!(
            verify_final(&got.optimization, &got.final_state)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        got.optimization.energy = energy;
        got.optimization.gradient[0][0] += 1.0;
        assert_eq!(
            verify_final(&got.optimization, &got.final_state)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        got.optimization.gradient.clear();
        assert_eq!(
            verify_final(&got.optimization, &got.final_state)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }

    #[test]
    fn model_optimizer_maximal_layout_fits_reserved_workspace() {
        // Conservative simultaneous 3N matrix/projector/BFGS/eigensolver and
        // 3N-constraint Newton scratch; 256 accepted cycles plus vector slack.
        let matrices = 40 * 97 * 97 * std::mem::size_of::<f64>();
        let cycles = 256 * std::mem::size_of::<qemicore_opt::Cycle>();
        let vectors_and_metadata = 512 << 10;
        assert!(
            matrices + cycles + vectors_and_metadata
                < usize::try_from(OPTIMIZER_WORKSPACE_BYTES).unwrap()
        );
        const { assert!(OPTIMIZER_WORKSPACE_BYTES + SURFACE_WORKSPACE_BYTES + (32 << 20) < 48 << 20) };
    }
}
