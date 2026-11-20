//! Optimization of logical circuits: a pass pipeline and a Clifford+T count.
//!
//! # What a pass is
//!
//! A [`Pass`] maps a circuit to a circuit with the same unitary, global phase
//! included — a rewrite is used inside controlled blocks, where a lost phase
//! is a wrong relative phase. The passes are in [`passes`]:
//!
//! - [`passes::CancelInverses`] — a gate directly followed by its inverse;
//! - [`passes::MergeRotations`] — two rotations about one axis in a row;
//! - [`passes::CommuteCancel`] — both of those across gates that commute with
//!   the first: `Z`-type gates through the control of a `CX`, `X`-type gates
//!   through its target, and the rest of the rule stated in [`passes`];
//! - [`passes::CanonicalizeRotations`] — identity rotations removed and
//!   rotations at named angles turned into `T`, `S`, `Z`, `Sx`, `X`, `Y`,
//!   within a stated tolerance;
//! - [`passes::ResynthesizeRuns`] — a run of one-qubit gates as three Euler
//!   rotations, verified before it is accepted; not in the standard pipeline.
//!
//! All but the canonicalization are exact, to the rounding of the additions
//! they make. That one drops an angle of at most
//! [`Options::angle_tolerance`] per rotation it touches, and the sum of what
//! it dropped is reported as [`Optimized::discarded_angle`]: the optimized
//! unitary is within half that sum of the original in operator norm, because
//! `‖R(δ) - 1‖ = 2|sin(δ/4)| ≤ |δ|/2`.
//!
//! # The pipeline
//!
//! [`Pipeline::standard`] runs cancel, merge, commute-cancel and canonicalize
//! in that order, and repeats the round until a round returns the circuit it
//! was given or [`Options::max_rounds`] is reached. Every pass is a serial
//! scan in instruction order with no hashing and no randomness, so the result
//! is a function of the input circuit alone.
//!
//! No pass claims optimality. The report says what the circuit cost before
//! and after, in the terms a fault-tolerant estimate is made in.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::circuit::{Circuit, Gate};
use crate::program::INSTRUCTION_BYTES;

pub mod passes;

/// Largest angle tolerance accepted: above it the canonicalization would be
/// an approximation of the circuit and not a clean-up of rounding.
pub const MAX_ANGLE_TOLERANCE: f64 = 1e-8;

/// A circuit-to-circuit rewrite that preserves the unitary.
pub trait Pass: std::fmt::Debug {
    /// A short name for reports.
    fn name(&self) -> &'static str;

    /// Rewrite `circuit`.
    ///
    /// # Errors
    /// [`QError::Cancelled`], and [`QError::InvalidInput`] for a pass whose
    /// own parameters are malformed.
    fn apply(&self, ctx: &Ctx, circuit: &Circuit) -> Result<Rewrite>;
}

/// What one pass returned.
#[derive(Debug, Clone, PartialEq)]
pub struct Rewrite {
    /// The rewritten circuit.
    pub circuit: Circuit,
    /// Sum of the rotation angles, in radians, the pass treated as zero.
    pub discarded_angle: f64,
}

/// What a circuit costs, counted the way a Clifford+T estimate counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GateCounts {
    /// All gates.
    pub gates: usize,
    /// `T` and `T†`.
    pub t: usize,
    /// `CCX` and `CCZ`.
    pub toffoli: usize,
    /// `CX`.
    pub cx: usize,
    /// All two-qubit gates, `CX` included.
    pub two_qubit: usize,
    /// Gates that are Clifford by construction.
    pub clifford: usize,
    /// `Rx`, `Ry`, `Rz` and `Phase`: arbitrary angles, each of which a
    /// Clifford+T machine must synthesise.
    pub rotations: usize,
    /// Circuit depth.
    pub depth: usize,
}

/// Count the gates of a circuit.
#[must_use]
pub fn gate_counts(circuit: &Circuit) -> GateCounts {
    GateCounts {
        gates: circuit.count(|_| true),
        t: circuit.count(|g| matches!(g, Gate::T | Gate::Tdg)),
        toffoli: circuit.count(|g| g.arity() == 3),
        cx: circuit.count(|g| g == Gate::Cx),
        two_qubit: circuit.count(|g| g.arity() == 2),
        clifford: circuit.count(Gate::is_clifford),
        rotations: circuit.count(|g| g.angle().is_some()),
        depth: circuit.depth(),
    }
}

/// How the standard pipeline runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// How close, in radians, a rotation angle must be to zero to be removed
    /// or to a named angle to be named.
    pub angle_tolerance: f64,
    /// Most rounds of the pipeline.
    pub max_rounds: u32,
    /// Whether to resynthesise runs of one-qubit gates into Euler rotations.
    pub resynthesize: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            angle_tolerance: 1e-13,
            max_rounds: 8,
            resynthesize: false,
        }
    }
}

/// An ordered list of passes, run in rounds to a fixed point.
#[derive(Debug)]
pub struct Pipeline {
    passes: Vec<Box<dyn Pass>>,
    max_rounds: u32,
}

/// A circuit after optimization, and what the optimization did.
#[derive(Debug, Clone, PartialEq)]
pub struct Optimized {
    /// The optimized circuit: the same unitary as the input, up to the
    /// discarded angle.
    pub circuit: Circuit,
    /// The counts of the input.
    pub before: GateCounts,
    /// The counts of the output.
    pub after: GateCounts,
    /// Rounds of the pipeline that were run.
    pub rounds: u32,
    /// Whether the last round returned the circuit it was given. `false`
    /// means the round limit stopped the pipeline first.
    pub converged: bool,
    /// Sum of the rotation angles, in radians, treated as zero or as a named
    /// angle. The output unitary is within half of this of the input's in
    /// operator norm.
    pub discarded_angle: f64,
}

impl Pipeline {
    /// An empty pipeline that runs at most `max_rounds` rounds.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for zero rounds.
    pub fn new(max_rounds: u32) -> Result<Self> {
        if max_rounds == 0 {
            return Err(QError::InvalidInput {
                field: "optimize.max_rounds".into(),
                message: "a pipeline runs at least one round".into(),
            });
        }
        Ok(Self {
            passes: Vec::new(),
            max_rounds,
        })
    }

    /// Add a pass to the end of the round.
    #[must_use]
    pub fn with(mut self, pass: impl Pass + 'static) -> Self {
        self.passes.push(Box::new(pass));
        self
    }

    /// The standard pipeline: cancel, merge, commute-cancel, optionally
    /// resynthesise, canonicalize.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for zero rounds or an angle tolerance that is
    /// negative, not finite or above [`MAX_ANGLE_TOLERANCE`].
    pub fn standard(options: Options) -> Result<Self> {
        let tolerance = options.angle_tolerance;
        if !(tolerance.is_finite() && (0.0..=MAX_ANGLE_TOLERANCE).contains(&tolerance)) {
            return Err(QError::InvalidInput {
                field: "optimize.angle_tolerance".into(),
                message: format!(
                    "{tolerance} is not an angle between 0 and {MAX_ANGLE_TOLERANCE:e}"
                ),
            });
        }
        let mut pipeline = Self::new(options.max_rounds)?
            .with(passes::CancelInverses)
            .with(passes::MergeRotations)
            .with(passes::CommuteCancel);
        if options.resynthesize {
            pipeline = pipeline.with(passes::ResynthesizeRuns { tolerance });
        }
        Ok(pipeline.with(passes::CanonicalizeRotations { tolerance }))
    }

    /// The names of the passes, in the order they run.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.passes.iter().map(|p| p.name()).collect()
    }

    /// Run the pipeline on `circuit`.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`] when two copies of the circuit do not fit
    /// the budget; [`QError::Cancelled`]; and what a pass returns.
    pub fn run(&self, ctx: &Ctx, circuit: &Circuit) -> Result<Optimized> {
        ctx.memory()
            .check(2 * (circuit.len() as u64).saturating_mul(INSTRUCTION_BYTES))?;
        let before = gate_counts(circuit);
        let mut current = circuit.clone();
        let mut discarded_angle = 0.0;
        let mut rounds = 0;
        let mut converged = false;
        while rounds < self.max_rounds && !converged {
            ctx.check_cancelled()?;
            let mut stage: Option<Circuit> = None;
            for pass in &self.passes {
                let rewrite = pass.apply(ctx, stage.as_ref().unwrap_or(&current))?;
                discarded_angle += rewrite.discarded_angle;
                stage = Some(rewrite.circuit);
            }
            rounds += 1;
            match stage {
                Some(next) if next != current => current = next,
                _ => converged = true,
            }
        }
        Ok(Optimized {
            before,
            after: gate_counts(&current),
            circuit: current,
            rounds,
            converged,
            discarded_angle,
        })
    }
}

/// Optimize `circuit` with the standard pipeline.
///
/// # Errors
/// As [`Pipeline::standard`] and [`Pipeline::run`].
pub fn run(ctx: &Ctx, circuit: &Circuit, options: Options) -> Result<Optimized> {
    Pipeline::standard(options)?.run(ctx, circuit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_read_off_the_gates() {
        let mut c = Circuit::new(3, 1).unwrap();
        c.gate(Gate::T, &[0]).unwrap();
        c.gate(Gate::Tdg, &[1]).unwrap();
        c.gate(Gate::Cx, &[0, 1]).unwrap();
        c.gate(Gate::Cz, &[1, 2]).unwrap();
        c.gate(Gate::Ccx, &[0, 1, 2]).unwrap();
        c.gate(Gate::Ccz, &[0, 1, 2]).unwrap();
        c.gate(Gate::Rz(0.1), &[2]).unwrap();
        c.gate(Gate::H, &[0]).unwrap();
        c.measure(0, 0).unwrap();
        let counts = gate_counts(&c);
        assert_eq!(counts.gates, 8);
        assert_eq!(counts.t, 2);
        assert_eq!(counts.toffoli, 2);
        assert_eq!(counts.cx, 1);
        assert_eq!(counts.two_qubit, 2);
        assert_eq!(counts.clifford, 3);
        assert_eq!(counts.rotations, 1);
        assert_eq!(counts.depth, c.depth());
    }

    #[test]
    fn the_standard_pipeline_is_the_documented_one() {
        let standard = Pipeline::standard(Options::default()).unwrap();
        assert_eq!(
            standard.names(),
            [
                "cancel-inverses",
                "merge-rotations",
                "commute-cancel",
                "canonicalize-rotations"
            ]
        );
        let with_runs = Pipeline::standard(Options {
            resynthesize: true,
            ..Options::default()
        })
        .unwrap();
        assert_eq!(with_runs.names()[3], "resynthesize-runs");
    }

    #[test]
    fn malformed_options_are_refused() {
        let bad = |angle_tolerance, max_rounds| {
            Pipeline::standard(Options {
                angle_tolerance,
                max_rounds,
                resynthesize: false,
            })
            .is_err()
        };
        assert!(bad(-1e-15, 4));
        assert!(bad(f64::NAN, 4));
        assert!(bad(1e-6, 4));
        assert!(bad(1e-13, 0));
        assert!(!bad(0.0, 1));
        let pass = passes::CanonicalizeRotations { tolerance: -1.0 };
        assert!(
            pass.apply(&Ctx::new(), &Circuit::new(1, 0).unwrap())
                .is_err()
        );
    }

    #[test]
    fn the_budget_and_a_cancellation_are_honoured() {
        let mut c = Circuit::new(1, 0).unwrap();
        for _ in 0..64 {
            c.gate(Gate::H, &[0]).unwrap();
        }
        let small = Ctx::new().with_memory_limit(1024);
        assert!(matches!(
            run(&small, &c, Options::default()),
            Err(QError::MemoryExceeded { .. })
        ));
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, &c, Options::default()),
            Err(QError::Cancelled { .. })
        ));
    }

    #[test]
    fn a_round_limit_that_stops_the_pipeline_early_is_reported() {
        // H H H H on one wire: one round removes two pairs at once, the second
        // confirms the fixed point.
        let mut c = Circuit::new(1, 0).unwrap();
        for _ in 0..4 {
            c.gate(Gate::H, &[0]).unwrap();
        }
        let ctx = Ctx::new();
        let one = run(
            &ctx,
            &c,
            Options {
                max_rounds: 1,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(one.rounds, 1);
        assert!(!one.converged);
        let full = run(&ctx, &c, Options::default()).unwrap();
        assert!(full.converged);
        assert!(full.circuit.is_empty());
        assert_eq!(full.before.gates, 4);
        assert_eq!(full.after.gates, 0);
    }
}
