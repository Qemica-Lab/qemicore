//! The rewrite passes.
//!
//! Every pass is an identity of operators: the circuit it returns has the
//! same unitary as the one it was given, global phase included, and where a
//! rule is exact only up to a phase the phase is moved into the circuit's
//! global phase. Measurements, resets and classically conditioned gates are
//! never rewritten and never crossed on a qubit they touch.
//!
//! # The one-qubit axis families
//!
//! A one-qubit gate other than `H` is a rotation about one axis times a phase,
//! `e^{iφ} R_P(θ)` with `R_P(θ) = exp(-iθP/2)`:
//!
//! | axis | gates |
//! |---|---|
//! | Z | `Z = e^{iπ/2}Rz(π)`, `S = e^{iπ/4}Rz(π/2)`, `T = e^{iπ/8}Rz(π/4)`, their adjoints, `Rz(θ)`, `Phase(θ) = e^{iθ/2}Rz(θ)` |
//! | X | `X = e^{iπ/2}Rx(π)`, `Sx = e^{iπ/4}Rx(π/2)`, its adjoint, `Rx(θ)` |
//! | Y | `Y = e^{iπ/2}Ry(π)`, `Ry(θ)` |
//!
//! Two gates of one family on one qubit merge by adding angles and phases.
//!
//! # The commutation rule
//!
//! Every gate of the set except `H` and `Swap` is diagonal in a product
//! basis: each operand is read in the eigenbasis of one Pauli — `Z` for a
//! control and for either end of `CZ`/`CCZ`, `X` for the target of
//! `CX`/`CCX`, `Y` for the target of `CY`, the axis for a one-qubit gate. Two
//! gates that read every qubit they share in the same basis are diagonal
//! together on those qubits and act on disjoint qubits otherwise, so they
//! commute. That is the only commutation these passes use; it is sufficient
//! and not necessary, so a pass may miss a cancellation but cannot make a
//! wrong one.

use std::f64::consts::{FRAC_PI_4, PI, TAU};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;

use crate::circuit::{Circuit, Gate, Instruction};

use super::{Pass, Rewrite};

/// Largest entrywise deviation a resynthesised run may show from the run it
/// replaces; above it the run is left as it was.
pub const RESYNTHESIS_TOLERANCE: f64 = 1e-13;

/// Instructions between two cancellation checks.
const CHECK_EVERY: usize = 1024;

/// The Pauli eigenbasis a gate reads one of its operands in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Basis {
    X,
    Y,
    Z,
}

/// A one-qubit gate as `e^{i·phase} R_axis(angle)`; `None` for `H` and for a
/// gate on more than one qubit.
fn axis_angle(gate: Gate) -> Option<(Basis, f64, f64)> {
    Some(match gate {
        Gate::Z => (Basis::Z, PI, PI / 2.0),
        Gate::S => (Basis::Z, PI / 2.0, PI / 4.0),
        Gate::Sdg => (Basis::Z, -PI / 2.0, -PI / 4.0),
        Gate::T => (Basis::Z, PI / 4.0, PI / 8.0),
        Gate::Tdg => (Basis::Z, -PI / 4.0, -PI / 8.0),
        Gate::Rz(t) => (Basis::Z, t, 0.0),
        Gate::Phase(t) => (Basis::Z, t, t / 2.0),
        Gate::X => (Basis::X, PI, PI / 2.0),
        Gate::Sx => (Basis::X, PI / 2.0, PI / 4.0),
        Gate::Sxdg => (Basis::X, -PI / 2.0, -PI / 4.0),
        Gate::Rx(t) => (Basis::X, t, 0.0),
        Gate::Y => (Basis::Y, PI, PI / 2.0),
        Gate::Ry(t) => (Basis::Y, t, 0.0),
        _ => return None,
    })
}

fn rotation(axis: Basis, angle: f64) -> Gate {
    match axis {
        Basis::X => Gate::Rx(angle),
        Basis::Y => Gate::Ry(angle),
        Basis::Z => Gate::Rz(angle),
    }
}

/// The basis `gate` reads its operand number `operand` in.
fn basis(gate: Gate, operand: usize) -> Option<Basis> {
    match gate {
        Gate::H | Gate::Swap => None,
        Gate::Cz | Gate::Ccz => Some(Basis::Z),
        Gate::Cx => Some(if operand == 0 { Basis::Z } else { Basis::X }),
        Gate::Cy => Some(if operand == 0 { Basis::Z } else { Basis::Y }),
        Gate::Ccx => Some(if operand < 2 { Basis::Z } else { Basis::X }),
        other => axis_angle(other).map(|(axis, _, _)| axis),
    }
}

/// Whether two gates commute by the rule of the module documentation.
fn commutes(a: Gate, qa: &[usize], b: Gate, qb: &[usize]) -> bool {
    qa.iter().enumerate().all(|(ia, q)| {
        qb.iter()
            .position(|other| other == q)
            .is_none_or(|ib| matches!((basis(a, ia), basis(b, ib)), (Some(x), Some(y)) if x == y))
    })
}

/// Whether two operand lists name the same application of `gate`, allowing
/// for the operands the gate is symmetric in.
fn same_operands(gate: Gate, qa: &[usize], qb: &[usize]) -> bool {
    match gate {
        Gate::Cz | Gate::Swap => qa == qb || (qa[0] == qb[1] && qa[1] == qb[0]),
        Gate::Ccx => qa[2] == qb[2] && (qa[..2] == qb[..2] || (qa[0] == qb[1] && qa[1] == qb[0])),
        Gate::Ccz => {
            let (mut a, mut b) = ([qa[0], qa[1], qa[2]], [qb[0], qb[1], qb[2]]);
            a.sort_unstable();
            b.sort_unstable();
            a == b
        }
        _ => qa == qb,
    }
}

/// Most full turns an angle is reduced by.
///
/// `2π` is not a double, so taking `k` turns off an angle moves it by about
/// `k × 2.4e-16` radians. Up to this many turns that stays at rounding level;
/// a rotation by more is left exactly as it is, unreduced and unnamed, since
/// reducing it would change the gate by more than rounding.
const MAX_REDUCED_TURNS: f64 = 16.0;

/// `R_axis(angle)` in named gates where the angle allows it.
///
/// The angle is first reduced to `[-π, π]` — a full turn is the global phase
/// `π`. If it is then within `tolerance` of a multiple of `π/4` that has a
/// name on this axis, the named gates are returned (none at all for the
/// identity) with the phase that makes the replacement exact at that
/// multiple, and the distance to the multiple as the angle discarded.
/// Otherwise the reduced rotation is returned as it is. An angle of more than
/// [`MAX_REDUCED_TURNS`] turns is returned untouched.
fn canonical(axis: Basis, angle: f64, tolerance: f64) -> (Vec<Gate>, f64, f64) {
    let turns = (angle / TAU).round();
    if turns.abs() > MAX_REDUCED_TURNS {
        return (vec![rotation(axis, angle)], 0.0, 0.0);
    }
    let reduced = angle - turns * TAU;
    let mut phase = if turns.rem_euclid(2.0) > 0.5 { PI } else { 0.0 };
    let eighth = (reduced / FRAC_PI_4).round();
    let residual = reduced - eighth * FRAC_PI_4;
    if residual.abs() <= tolerance {
        // `eighth` is an integer in -4..=4, so the cast is exact.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = eighth.rem_euclid(8.0) as usize;
        let named: Option<&[Gate]> = match (axis, index) {
            (_, 0) => Some(&[]),
            (Basis::Z, 1) => Some(&[Gate::T]),
            (Basis::Z, 2) => Some(&[Gate::S]),
            (Basis::Z, 3) => Some(&[Gate::S, Gate::T]),
            (Basis::Z, 4) => Some(&[Gate::Z]),
            (Basis::Z, 5) => Some(&[Gate::Z, Gate::T]),
            (Basis::Z, 6) => Some(&[Gate::Sdg]),
            (Basis::Z, 7) => Some(&[Gate::Tdg]),
            (Basis::X, 2) => Some(&[Gate::Sx]),
            (Basis::X, 4) => Some(&[Gate::X]),
            (Basis::X, 6) => Some(&[Gate::Sxdg]),
            (Basis::Y, 4) => Some(&[Gate::Y]),
            _ => None,
        };
        if let Some(gates) = named {
            // R(qπ/4) = e^{-iqπ/8} · (the named gates), on every axis.
            phase -= eighth * PI / 8.0;
            return (gates.to_vec(), phase, residual.abs());
        }
    }
    (vec![rotation(axis, reduced)], phase, 0.0)
}

/// One instruction of a circuit being rewritten.
#[derive(Debug, Clone)]
enum Slot {
    /// An unconditioned gate, open to rewriting.
    Gate(Gate, Vec<usize>),
    /// A measurement, a reset or a conditioned gate: kept, never crossed.
    Fixed(Instruction),
    /// Removed.
    Dead,
}

/// "No slot": the end of a wire.
const NONE: usize = usize::MAX;

/// A circuit opened up for rewriting: its instructions as slots, threaded
/// into one doubly linked list per qubit so that the instruction before or
/// after a slot on any of its qubits is one step away and a removed slot is
/// never met again.
struct Work {
    qubits: usize,
    clbits: usize,
    phase: f64,
    slots: Vec<Slot>,
    /// First slot on each qubit.
    heads: Vec<usize>,
    /// For each slot and each of its operands, the next slot on that qubit.
    next: Vec<[usize; 3]>,
    /// For each slot and each of its operands, the previous slot on that qubit.
    prev: Vec<[usize; 3]>,
}

impl Work {
    fn open(circuit: &Circuit) -> Self {
        let count = circuit.len();
        let mut work = Self {
            qubits: circuit.qubits(),
            clbits: circuit.clbits(),
            phase: circuit.global_phase(),
            slots: Vec::with_capacity(count),
            heads: vec![NONE; circuit.qubits()],
            next: vec![[NONE; 3]; count],
            prev: vec![[NONE; 3]; count],
        };
        // The last slot seen on each qubit, and which of its operands that is.
        let mut tails = vec![(NONE, 0usize); circuit.qubits()];
        for (index, instruction) in circuit.instructions().iter().enumerate() {
            for (operand, &q) in instruction.qubits().iter().enumerate() {
                let (before, at) = tails[q];
                if before == NONE {
                    work.heads[q] = index;
                } else {
                    work.next[before][at] = index;
                    work.prev[index][operand] = before;
                }
                tails[q] = (index, operand);
            }
            work.slots.push(match instruction {
                Instruction::Gate {
                    gate,
                    qubits,
                    condition: None,
                } => Slot::Gate(*gate, qubits.clone()),
                other => Slot::Fixed(other.clone()),
            });
        }
        work
    }

    /// The qubits a slot touches.
    fn operands(&self, slot: usize) -> &[usize] {
        match &self.slots[slot] {
            Slot::Gate(_, qubits) => qubits,
            Slot::Fixed(instruction) => instruction.qubits(),
            Slot::Dead => &[],
        }
    }

    /// Which operand of `slot` the qubit `q` is.
    fn operand_of(&self, slot: usize, q: usize) -> Option<usize> {
        self.operands(slot).iter().position(|&other| other == q)
    }

    /// The slots on one qubit, in order.
    fn wire(&self, q: usize) -> Vec<usize> {
        let mut slots = Vec::new();
        let mut slot = self.heads[q];
        while slot != NONE {
            slots.push(slot);
            slot = self
                .operand_of(slot, q)
                .map_or(NONE, |operand| self.next[slot][operand]);
        }
        slots
    }

    /// Take a slot out of the circuit and out of the wires through it.
    fn remove(&mut self, slot: usize) {
        let qubits = self.operands(slot).to_vec();
        for (operand, &q) in qubits.iter().enumerate() {
            let (before, after) = (self.prev[slot][operand], self.next[slot][operand]);
            if before == NONE {
                self.heads[q] = after;
            } else if let Some(at) = self.operand_of(before, q) {
                self.next[before][at] = after;
            }
            if after != NONE
                && let Some(at) = self.operand_of(after, q)
            {
                self.prev[after][at] = before;
            }
        }
        self.slots[slot] = Slot::Dead;
    }

    fn close(self) -> Result<Circuit> {
        let mut circuit = Circuit::new(self.qubits, self.clbits)?;
        circuit.add_global_phase(self.phase)?;
        for slot in self.slots {
            match slot {
                Slot::Dead => {}
                Slot::Gate(gate, qubits) => {
                    circuit.gate(gate, &qubits)?;
                }
                Slot::Fixed(instruction) => push_fixed(&mut circuit, &instruction)?,
            }
        }
        Ok(circuit)
    }
}

fn push_fixed(circuit: &mut Circuit, instruction: &Instruction) -> Result<()> {
    match instruction {
        Instruction::Gate {
            gate,
            qubits,
            condition: Some(clbit),
        } => {
            circuit.gate_if(*clbit, *gate, qubits)?;
        }
        Instruction::Gate {
            gate,
            qubits,
            condition: None,
        } => {
            circuit.gate(*gate, qubits)?;
        }
        Instruction::Measure { qubit, clbit } => {
            circuit.measure(*qubit, *clbit)?;
        }
        Instruction::Reset { qubit } => {
            circuit.reset(*qubit)?;
        }
    }
    Ok(())
}

/// Which rewrites a scan may make.
#[derive(Debug, Clone, Copy)]
struct Rules {
    /// Remove a gate and its inverse.
    inverses: bool,
    /// Merge two rotations about one axis.
    merges: bool,
    /// Look past gates the first one commutes with.
    commute: bool,
}

/// What two gates on the same qubits become together: nothing or one gate,
/// and the phase that goes to the circuit.
enum Combined {
    Nothing(f64),
    Gate(Gate, f64),
}

/// How far the sum of two named angles may sit from the multiple of `π/4` it
/// is. The sum of two exact multiples is an exact multiple; this only absorbs
/// the rounding of the addition, so nothing is discarded by it.
const NAMED_SUM_TOLERANCE: f64 = 1e-12;

fn combine(rules: Rules, a: Gate, qa: &[usize], b: Gate, qb: &[usize]) -> Option<Combined> {
    if rules.inverses && b == a.adjoint() && qa.len() == qb.len() && same_operands(a, qa, qb) {
        return Some(Combined::Nothing(0.0));
    }
    if rules.merges
        && qa == qb
        && let (Some((axis, t1, p1)), Some((other, t2, p2))) = (axis_angle(a), axis_angle(b))
        && axis == other
    {
        if a.angle().is_some() || b.angle().is_some() {
            return Some(Combined::Gate(rotation(axis, t1 + t2), p1 + p2));
        }
        // Two named gates: their product is named too. Take it when it is
        // shorter than the pair, and leave a pair such as `S·T` alone — to
        // merge it into a rotation would only have it named back.
        let (gates, phase, _) = canonical(axis, t1 + t2, NAMED_SUM_TOLERANCE);
        return match gates[..] {
            [] => Some(Combined::Nothing(p1 + p2 + phase)),
            [one] => Some(Combined::Gate(one, p1 + p2 + phase)),
            _ => None,
        };
    }
    None
}

/// Look forward from slot `i` along its qubits for a gate to combine it
/// with, and combine them there. With `rules.commute` the search passes over
/// gates the first one commutes with; without it, it stops at the first gate
/// that shares a qubit. Returns whether slot `i` was combined away.
fn attempt(work: &mut Work, rules: Rules, i: usize) -> bool {
    let Slot::Gate(gate, qubits) = &work.slots[i] else {
        return false;
    };
    let (gate, qubits) = (*gate, qubits.clone());
    // One cursor per operand: the next slot on that qubit not yet passed.
    let mut cursors: Vec<usize> = (0..qubits.len()).map(|k| work.next[i][k]).collect();
    loop {
        let j = cursors.iter().copied().min().unwrap_or(NONE);
        if j == NONE {
            return false;
        }
        let Slot::Gate(other, other_qubits) = &work.slots[j] else {
            return false;
        };
        let (other, other_qubits) = (*other, other_qubits.clone());
        match combine(rules, gate, &qubits, other, &other_qubits) {
            Some(Combined::Nothing(phase)) => {
                work.remove(i);
                work.remove(j);
                work.phase += phase;
                return true;
            }
            Some(Combined::Gate(merged, phase)) => {
                work.remove(i);
                work.slots[j] = Slot::Gate(merged, other_qubits);
                work.phase += phase;
                return true;
            }
            None => {}
        }
        if !(rules.commute && commutes(gate, &qubits, other, &other_qubits)) {
            return false;
        }
        for (cursor, q) in cursors.iter_mut().zip(&qubits) {
            if *cursor == j {
                *cursor = work
                    .operand_of(j, *q)
                    .map_or(NONE, |operand| work.next[j][operand]);
            }
        }
    }
}

/// Try every gate in instruction order. When one is combined away, the gates
/// just before it on its qubits have a new neighbour and are tried again, so
/// a nest of pairs — `H CX CX H` — unwinds in one scan.
fn scan(ctx: &Ctx, work: &mut Work, rules: Rules) -> Result<()> {
    let mut pending = Vec::new();
    for start in 0..work.slots.len() {
        if start % CHECK_EVERY == 0 {
            ctx.check_cancelled()?;
        }
        pending.push(start);
        while let Some(i) = pending.pop() {
            let arity = work.operands(i).len();
            let before = work.prev[i];
            if attempt(work, rules, i) {
                pending.extend(before[..arity].iter().copied().filter(|&p| p != NONE));
            }
        }
    }
    Ok(())
}

fn scanned(ctx: &Ctx, circuit: &Circuit, rules: Rules) -> Result<Rewrite> {
    let mut work = Work::open(circuit);
    scan(ctx, &mut work, rules)?;
    Ok(Rewrite {
        circuit: work.close()?,
        discarded_angle: 0.0,
    })
}

/// Remove a gate directly followed, on all of its qubits, by its inverse.
///
/// The operands must name the same application: any order for the two ends of
/// `CZ` and `Swap`, the controls of `CCX` and all three of `CCZ`, the same
/// order otherwise. Rotations cancel only at exactly opposite angles; the
/// pass uses no tolerance. A pair that becomes adjacent because the pair
/// between it was removed is removed in the same pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct CancelInverses;

impl Pass for CancelInverses {
    fn name(&self) -> &'static str {
        "cancel-inverses"
    }

    fn apply(&self, ctx: &Ctx, circuit: &Circuit) -> Result<Rewrite> {
        let rules = Rules {
            inverses: true,
            merges: false,
            commute: false,
        };
        scanned(ctx, circuit, rules)
    }
}

/// Merge two gates of one axis family that follow one another on a qubit.
///
/// When either is a rotation the result is one rotation about that axis with
/// the summed angle, and the summed phases go to the global phase; it is left
/// as a rotation even when its angle has a name, and
/// [`CanonicalizeRotations`] names it. Two named gates merge into the named
/// gate their product is — `T·T` into `S`, `S·S` into `Z`, `Sx·X` into `Sx†`
/// — or into nothing, and are left alone when the product takes two gates to
/// name, as `S·T` does.
#[derive(Debug, Clone, Copy, Default)]
pub struct MergeRotations;

impl Pass for MergeRotations {
    fn name(&self) -> &'static str {
        "merge-rotations"
    }

    fn apply(&self, ctx: &Ctx, circuit: &Circuit) -> Result<Rewrite> {
        let rules = Rules {
            inverses: false,
            merges: true,
            commute: false,
        };
        scanned(ctx, circuit, rules)
    }
}

/// Cancel inverse pairs and merge rotations that are separated only by gates
/// they commute with.
///
/// The commutation is the rule of the module documentation: a `Z`-axis gate
/// passes the control of a `CX` and an `X`-axis gate its target, a `CX`
/// passes another that shares its control or its target, and so on.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommuteCancel;

impl Pass for CommuteCancel {
    fn name(&self) -> &'static str {
        "commute-cancel"
    }

    fn apply(&self, ctx: &Ctx, circuit: &Circuit) -> Result<Rewrite> {
        let rules = Rules {
            inverses: true,
            merges: true,
            commute: true,
        };
        scanned(ctx, circuit, rules)
    }
}

/// Remove identity rotations and name the rotations that have names.
///
/// Every `Rx`, `Ry`, `Rz` and `Phase` is reduced to an angle in `[-π, π]`,
/// full turns going to the global phase. A reduced angle within `tolerance`
/// of zero is removed; one within `tolerance` of another multiple of `π/4`
/// (Z axis: `T`, `S`, `S·T`, `Z`, `Z·T`, `S†`, `T†`), of `π/2` (X axis: `Sx`,
/// `X`, `Sx†`) or of `π` (Y axis: `Y`) becomes those gates. This is the one
/// pass that is not exact: each replacement is exact at the multiple and off
/// by the distance to it, and those distances are summed into
/// [`Rewrite::discarded_angle`].
#[derive(Debug, Clone, Copy)]
pub struct CanonicalizeRotations {
    /// How close, in radians, an angle must be to a named multiple.
    pub tolerance: f64,
}

impl Pass for CanonicalizeRotations {
    fn name(&self) -> &'static str {
        "canonicalize-rotations"
    }

    fn apply(&self, ctx: &Ctx, circuit: &Circuit) -> Result<Rewrite> {
        check_tolerance(self.tolerance)?;
        let mut out = Circuit::new(circuit.qubits(), circuit.clbits())?;
        out.add_global_phase(circuit.global_phase())?;
        let mut discarded = 0.0;
        for (index, instruction) in circuit.instructions().iter().enumerate() {
            if index % CHECK_EVERY == 0 {
                ctx.check_cancelled()?;
            }
            let rotation = match instruction {
                Instruction::Gate {
                    gate: gate @ (Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) | Gate::Phase(_)),
                    qubits,
                    condition: None,
                } => axis_angle(*gate).map(|parts| (parts, qubits)),
                _ => None,
            };
            let Some(((axis, angle, phase), qubits)) = rotation else {
                push_fixed(&mut out, instruction)?;
                continue;
            };
            let (gates, extra, residual) = canonical(axis, angle, self.tolerance);
            for gate in gates {
                out.gate(gate, qubits)?;
            }
            out.add_global_phase(phase + extra)?;
            discarded += residual;
        }
        Ok(Rewrite {
            circuit: out,
            discarded_angle: discarded,
        })
    }
}

fn check_tolerance(tolerance: f64) -> Result<()> {
    if tolerance.is_finite() && tolerance >= 0.0 {
        return Ok(());
    }
    Err(QError::InvalidInput {
        field: "optimize.angle_tolerance".into(),
        message: format!("{tolerance} is not a non-negative angle"),
    })
}

type Matrix2 = [Complex; 4];

fn multiply(a: &Matrix2, b: &Matrix2) -> Matrix2 {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

fn argument(z: Complex) -> f64 {
    z.im.atan2(z.re)
}

/// `u = e^{iα} Rz(β) Ry(γ) Rz(δ)`: the gates in circuit order, zero angles
/// left out, and `α` — or `None` when the decomposition does not reproduce
/// `u` to [`RESYNTHESIS_TOLERANCE`].
fn euler_zyz(u: &Matrix2) -> Option<(Vec<Gate>, f64)> {
    let determinant = u[0] * u[3] - u[1] * u[2];
    let alpha = argument(determinant) / 2.0;
    let unphase = Complex::new(alpha.cos(), -alpha.sin());
    let v = [
        u[0] * unphase,
        u[1] * unphase,
        u[2] * unphase,
        u[3] * unphase,
    ];
    let gamma = 2.0 * v[2].abs().atan2(v[0].abs());
    let sum = 2.0 * argument(v[3]);
    let difference = 2.0 * argument(v[2]);
    let (beta, delta) = (
        f64::midpoint(sum, difference),
        f64::midpoint(sum, -difference),
    );
    let gates: Vec<Gate> = [Gate::Rz(delta), Gate::Ry(gamma), Gate::Rz(beta)]
        .into_iter()
        .filter(|g| g.angle().is_some_and(|t| t.abs() > 0.0))
        .collect();
    let mut product = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
    for gate in &gates {
        product = multiply(&gate.matrix()?, &product);
    }
    let phase = Complex::new(alpha.cos(), alpha.sin());
    let exact = product
        .iter()
        .zip(u)
        .all(|(p, want)| (*p * phase - *want).abs() <= RESYNTHESIS_TOLERANCE);
    exact.then_some((gates, alpha))
}

/// Replace a run of one-qubit gates by at most three rotations.
///
/// A run is a maximal sequence of unconditioned one-qubit gates on one qubit
/// with nothing else on that qubit between them. Its 2×2 matrix is multiplied
/// out and written as `e^{iα} Rz(β) Ry(γ) Rz(δ)`; the three rotations are
/// multiplied back and must equal the run's matrix entry by entry within
/// [`RESYNTHESIS_TOLERANCE`], or the run is left exactly as it was. Each
/// rotation is then put in the canonical form of [`CanonicalizeRotations`]
/// at this pass's `tolerance`, and the run is replaced only when the result
/// is strictly shorter than the run.
///
/// The replacement is mostly in rotations, so it trades named Clifford and
/// `T` gates for arbitrary angles. It is not part of the standard pipeline
/// unless asked for, and is for circuits already dominated by rotations.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResynthesizeRuns {
    /// How close, in radians, an Euler angle must be to a named multiple to
    /// be named; as [`CanonicalizeRotations::tolerance`].
    pub tolerance: f64,
}

impl Pass for ResynthesizeRuns {
    fn name(&self) -> &'static str {
        "resynthesize-runs"
    }

    fn apply(&self, ctx: &Ctx, circuit: &Circuit) -> Result<Rewrite> {
        check_tolerance(self.tolerance)?;
        let mut work = Work::open(circuit);
        let mut discarded = 0.0;
        for q in 0..work.qubits {
            ctx.check_cancelled()?;
            let wire = work.wire(q);
            let mut run: Vec<usize> = Vec::new();
            // One past the end, so the last run is closed like any other.
            for position in 0..=wire.len() {
                let single = wire
                    .get(position)
                    .and_then(|&slot| match &work.slots[slot] {
                        Slot::Gate(gate, _) if gate.arity() == 1 => Some(slot),
                        _ => None,
                    });
                if let Some(slot) = single {
                    run.push(slot);
                    continue;
                }
                discarded += resynthesize(&mut work, q, &run, self.tolerance);
                run.clear();
            }
        }
        Ok(Rewrite {
            circuit: work.close()?,
            discarded_angle: discarded,
        })
    }
}

/// Resynthesise one run in place; returns the angle discarded in naming.
fn resynthesize(work: &mut Work, qubit: usize, run: &[usize], tolerance: f64) -> f64 {
    if run.len() < 2 {
        return 0.0;
    }
    let mut product = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
    for &slot in run {
        let Slot::Gate(gate, _) = &work.slots[slot] else {
            return 0.0;
        };
        let Some(matrix) = gate.matrix() else {
            return 0.0;
        };
        product = multiply(&matrix, &product);
    }
    let Some((rotations, alpha)) = euler_zyz(&product) else {
        return 0.0;
    };
    let mut gates = Vec::with_capacity(4);
    let (mut phase, mut discarded) = (alpha, 0.0);
    for gate in rotations {
        let Some((axis, angle, _)) = axis_angle(gate) else {
            return 0.0;
        };
        let (named, extra, residual) = canonical(axis, angle, tolerance);
        gates.extend(named);
        phase += extra;
        discarded += residual;
    }
    if gates.len() >= run.len() {
        return 0.0;
    }
    // The run's slots are consecutive on this wire and touch no other, so
    // the new gates can sit in the first of them and the rest be dropped.
    for (index, &slot) in run.iter().enumerate() {
        work.slots[slot] = gates
            .get(index)
            .map_or(Slot::Dead, |gate| Slot::Gate(*gate, vec![qubit]));
    }
    work.phase += phase;
    discarded
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE_QUBIT: [Gate; 14] = [
        Gate::H,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::S,
        Gate::Sdg,
        Gate::Sx,
        Gate::Sxdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx(0.37),
        Gate::Ry(-1.2),
        Gate::Rz(2.9),
        Gate::Phase(0.61),
    ];

    fn close(a: &Matrix2, b: &Matrix2, phase: f64) -> bool {
        let factor = Complex::new(phase.cos(), phase.sin());
        a.iter()
            .zip(b)
            .all(|(x, y)| (*x * factor - *y).abs() < 1e-14)
    }

    /// The table the merge rule rests on, against the gate matrices.
    #[test]
    fn every_axis_gate_is_the_stated_phase_times_the_stated_rotation() {
        for gate in ONE_QUBIT {
            let Some((axis, angle, phase)) = axis_angle(gate) else {
                assert_eq!(gate, Gate::H);
                continue;
            };
            let rotated = rotation(axis, angle).matrix().unwrap();
            assert!(close(&rotated, &gate.matrix().unwrap(), phase), "{gate:?}");
        }
    }

    /// Canonical form at every multiple of π/4 on every axis, and at angles
    /// that have no name, against the rotation it replaces.
    #[test]
    fn the_canonical_form_of_a_rotation_is_the_rotation() {
        for axis in [Basis::X, Basis::Y, Basis::Z] {
            for k in -17..=17 {
                for offset in [0.0, 0.123] {
                    let angle = f64::from(k) * FRAC_PI_4 + offset;
                    let (gates, phase, residual) = canonical(axis, angle, 1e-13);
                    let mut product = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
                    for gate in &gates {
                        product = multiply(&gate.matrix().unwrap(), &product);
                    }
                    let want = rotation(axis, angle).matrix().unwrap();
                    assert!(close(&product, &want, phase), "{axis:?} {angle}");
                    assert!(residual < 1e-13);
                    if offset == 0.0 && axis == Basis::Z {
                        assert!(gates.iter().all(|g| g.angle().is_none()), "{k}");
                    }
                }
            }
        }
    }

    /// `2π` is not a double: an angle of many turns cannot be reduced
    /// without moving the gate, so it is left alone.
    #[test]
    fn an_angle_of_very_many_turns_is_not_reduced() {
        for angle in [1e15, -3.7e9, 17.0 * TAU] {
            let (gates, phase, residual) = canonical(Basis::Z, angle, 1e-13);
            assert_eq!(gates, vec![Gate::Rz(angle)]);
            assert!(phase.abs() < 1e-300 && residual.abs() < 1e-300);
        }
        // Sixteen turns are still reduced, and still to the same gate.
        let angle = 16.0 * TAU + 0.3;
        let (gates, phase, _) = canonical(Basis::X, angle, 1e-13);
        let reduced = gates[0].matrix().unwrap();
        assert!(matches!(gates[..], [Gate::Rx(t)] if (t - 0.3).abs() < 1e-13));
        assert!(close(&reduced, &Gate::Rx(angle).matrix().unwrap(), phase));
    }

    #[test]
    fn a_rotation_just_off_a_name_is_snapped_and_the_distance_reported() {
        let (gates, _, residual) = canonical(Basis::Z, FRAC_PI_4 + 3e-14, 1e-13);
        assert_eq!(gates, vec![Gate::T]);
        assert!((residual - 3e-14).abs() < 1e-15);
        let (gates, _, residual) = canonical(Basis::Z, FRAC_PI_4 + 3e-12, 1e-13);
        assert!(matches!(gates[..], [Gate::Rz(_)]));
        assert!(residual.abs() < 1e-300);
        let (gates, _, _) = canonical(Basis::X, 2e-14, 1e-13);
        assert!(gates.is_empty());
    }

    /// The commutation rule against the matrices: wherever the rule says two
    /// gates commute, their 2- or 3-qubit matrices do.
    #[test]
    fn gates_the_rule_calls_commuting_commute_as_matrices() {
        use crate::unitary;
        let ctx = Ctx::new();
        let singles = [
            Gate::H,
            Gate::X,
            Gate::Y,
            Gate::T,
            Gate::Sx,
            Gate::Rx(0.3),
            Gate::Ry(0.4),
            Gate::Rz(0.5),
        ];
        let mut placed: Vec<(Gate, Vec<usize>)> = Vec::new();
        for q in 0..3 {
            placed.extend(singles.iter().map(|g| (*g, vec![q])));
        }
        for pair in [[0, 1], [1, 0], [1, 2], [2, 0]] {
            for gate in [Gate::Cx, Gate::Cy, Gate::Cz, Gate::Swap] {
                placed.push((gate, pair.to_vec()));
            }
        }
        for triple in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            placed.push((Gate::Ccx, triple.to_vec()));
            placed.push((Gate::Ccz, triple.to_vec()));
        }
        let mut claimed = 0;
        for (a, qa) in &placed {
            for (b, qb) in &placed {
                if !qa.iter().any(|q| qb.contains(q)) || !commutes(*a, qa, *b, qb) {
                    continue;
                }
                claimed += 1;
                let mut ab = Circuit::new(3, 0).unwrap();
                ab.gate(*a, qa).unwrap().gate(*b, qb).unwrap();
                let mut ba = Circuit::new(3, 0).unwrap();
                ba.gate(*b, qb).unwrap().gate(*a, qa).unwrap();
                let (m, n) = (
                    unitary::matrix(&ctx, &ab).unwrap(),
                    unitary::matrix(&ctx, &ba).unwrap(),
                );
                let worst = m
                    .as_slice()
                    .iter()
                    .zip(n.as_slice())
                    .map(|(x, y)| (*x - *y).abs())
                    .fold(0.0, f64::max);
                assert!(worst < 1e-14, "{a:?}{qa:?} and {b:?}{qb:?}: {worst}");
            }
        }
        // The rule is not vacuous on this set.
        assert!(claimed > 200, "{claimed}");
    }

    #[test]
    fn the_euler_decomposition_reproduces_products_of_the_gate_set() {
        let mut product = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
        for (index, gate) in ONE_QUBIT.iter().cycle().take(60).enumerate() {
            product = multiply(&gate.matrix().unwrap(), &product);
            let (gates, alpha) = euler_zyz(&product).unwrap();
            assert!(gates.len() <= 3);
            let mut rebuilt = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
            for g in &gates {
                rebuilt = multiply(&g.matrix().unwrap(), &rebuilt);
            }
            assert!(close(&rebuilt, &product, alpha), "after {index} gates");
        }
        // Diagonal and anti-diagonal matrices are the degenerate cases.
        for gate in [Gate::Z, Gate::T, Gate::X, Gate::Y] {
            let (gates, alpha) = euler_zyz(&gate.matrix().unwrap()).unwrap();
            let mut rebuilt = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
            for g in &gates {
                rebuilt = multiply(&g.matrix().unwrap(), &rebuilt);
            }
            assert!(close(&rebuilt, &gate.matrix().unwrap(), alpha), "{gate:?}");
        }
    }

    #[test]
    fn symmetric_operands_are_recognised_and_asymmetric_ones_are_not() {
        assert!(same_operands(Gate::Cz, &[0, 1], &[1, 0]));
        assert!(same_operands(Gate::Swap, &[0, 1], &[1, 0]));
        assert!(!same_operands(Gate::Cx, &[0, 1], &[1, 0]));
        assert!(same_operands(Gate::Ccx, &[0, 1, 2], &[1, 0, 2]));
        assert!(!same_operands(Gate::Ccx, &[0, 1, 2], &[0, 2, 1]));
        assert!(same_operands(Gate::Ccz, &[0, 1, 2], &[2, 0, 1]));
        assert!(!same_operands(Gate::Ccz, &[0, 1, 2], &[0, 1, 3]));
    }
}
