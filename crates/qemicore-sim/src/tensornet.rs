//! General tensor-network contraction of a circuit.
//!
//! A unitary circuit is a network of small tensors: one vector `|0⟩` per
//! qubit, one tensor of rank `2k` per `k`-qubit gate, and whatever closes the
//! network — a basis bra `⟨x_q|` per qubit for an amplitude `⟨x|U|0⟩`, or a
//! Pauli factor joined to a mirrored, complex-conjugated copy of the circuit
//! for an expectation value `⟨0|U†PU|0⟩`. Contracting the network pair by
//! pair gives the number without ever holding the `2^n` amplitudes, so a
//! shallow circuit on many qubits, or one whose gates join distant qubits in
//! a way a chain cannot follow, costs what its *contraction* costs and not
//! what its register costs (Markov and Shi). Unlike the matrix-product
//! backend this is exact: nothing is truncated, so there is no error to
//! report, and the price is paid in the size of the intermediate tensors
//! instead, which is bounded and admitted before any arithmetic is done.
//!
//! # Conventions
//!
//! Every index of the network is a qubit wire of dimension two, identified by
//! an integer label. A tensor of rank `r` holds `2^r` amplitudes, and bit `k`
//! of the position of an entry is the value of the tensor's `k`-th label —
//! least significant first, as qubit `j` is bit `j` of a basis-state index in
//! the rest of this crate. A gate on operands `q₀ … q_{k−1}` has labels
//! `(in₀ … in_{k−1}, out₀ … out_{k−1})` and holds `⟨out|G|in⟩`, with operand
//! `j` as bit `j` of both `in` and `out`. The circuit's global phase is
//! applied to amplitudes and cancels from expectation values.
//!
//! # The contraction order, and its cost model
//!
//! The order is chosen before anything is computed, from the labels alone, by
//! a deterministic greedy rule. Among all pairs of tensors that share at
//! least one label, the pair contracted next is the one that minimises, in
//! order:
//!
//! 1. `2^{|r|} − 2^{|a|} − 2^{|b|}`, the change in the number of stored
//!    entries, with `|a|`, `|b|` the ranks of the pair and `|r|` the rank of
//!    the result (the labels of either that the other lacks);
//! 2. `2^{|a ∪ b|}`, the multiply-adds the contraction costs;
//! 3. the pair's identifiers, the smaller first: original tensors are
//!    numbered in network order and each result takes the next number.
//!
//! When no two tensors share a label the network has come apart into pieces,
//! and the two of lowest rank (then lowest identifier) are joined by an outer
//! product. The rule is a heuristic: it finds a good order on circuits of
//! modest width and depth, not the optimal one, and the cost of the order it
//! found — the largest intermediate rank and the summed multiply-adds — is
//! reported with every result. Nothing about the order depends on the thread
//! count or on the memory available.
//! Because the order is fixed by the labels, the cost is known before any
//! arithmetic: [`plan`] (and [`plan_expectation`] for one Pauli string)
//! builds the same networks, orders them by the same rule and returns the
//! cost [`run`] would report, so a caller can price a request, and refuse it,
//! before contracting anything.
//!
//! An expectation value first discards the gates outside the backward light
//! cone of the Pauli string: walking the circuit from its end with the set of
//! qubits the string touches, a gate on none of them commutes with the string
//! and with every gate kept after it, so it meets its own adjoint in the
//! mirrored copy and cancels exactly; a gate on any of them is kept and its
//! qubits join the set. Qubits outside the final set contribute `⟨0|0⟩ = 1`
//! and are dropped too.
//!
//! # One pairwise contraction
//!
//! The two tensors are copied into the layouts `(free, shared)` and
//! `(shared, free)` and multiplied as matrices. Each entry of the result is a
//! sum over the shared indices taken in ascending order. At and above
//! [`Options::parallel_threshold_rank`] the result is cut into grains of a
//! fixed size handed to rayon; every entry is still written by one task with
//! the same sequence of operations, so the result is bitwise the same at every
//! thread count and on the serial path.
//!
//! # Limits
//!
//! The plan is checked before anything is allocated. The largest tensor it
//! would create may have rank at most [`Options::max_rank`] (at most
//! [`MAX_RANK`], `2^30` entries, 16 GiB), and the peak of every tensor alive
//! at one step — the network, the two copies the step makes and its result —
//! is reserved against the context's memory budget for the duration of the
//! contraction. Circuits must be unitary: a measurement, reset or classically
//! conditioned gate has no place in a closed network and is refused.

use std::borrow::Cow;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

/// Largest rank any tensor of a plan may reach: `2^30` entries, 16 GiB.
pub const MAX_RANK: usize = 30;

/// Results of at least this rank are computed through rayon by default.
pub const PARALLEL_THRESHOLD_RANK: usize = 14;

/// Entries of a result per parallel task. A constant, never derived from the
/// thread count.
const GRAIN: usize = 1 << 12;

/// Bytes of one entry.
const ENTRY: u64 = 16;

/// How a contraction is bounded and scheduled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Largest rank an intermediate tensor may reach, `1..=MAX_RANK`.
    pub max_rank: usize,
    /// Results of at least this rank are computed in parallel. `usize::MAX`
    /// forces the serial path and `0` the parallel one; the numbers are
    /// bitwise the same either way.
    pub parallel_threshold_rank: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_rank: MAX_RANK,
            parallel_threshold_rank: PARALLEL_THRESHOLD_RANK,
        }
    }
}

/// What a contraction cost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cost {
    /// Tensors in the network before contraction.
    pub tensors: usize,
    /// Pairwise contractions performed.
    pub steps: usize,
    /// Largest rank of any tensor the contraction held.
    pub largest_rank: usize,
    /// Complex multiply-adds, `Σ 2^{|a ∪ b|}` over the steps, saturating.
    pub multiply_adds: u64,
    /// Peak bytes reserved against the budget.
    pub peak_bytes: u64,
}

impl Cost {
    /// The larger of each extent and the sum of each total.
    #[must_use]
    pub fn combine(self, other: Self) -> Self {
        Self {
            tensors: self.tensors.saturating_add(other.tensors),
            steps: self.steps.saturating_add(other.steps),
            largest_rank: self.largest_rank.max(other.largest_rank),
            multiply_adds: self.multiply_adds.saturating_add(other.multiply_adds),
            peak_bytes: self.peak_bytes.max(other.peak_bytes),
        }
    }
}

/// What [`run`] is asked for.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Request {
    /// Basis states whose amplitudes `⟨x|U|0⟩` are wanted, each one bit per
    /// qubit, qubit `j` at position `j`.
    pub basis_states: Vec<Vec<bool>>,
    /// Whether to contract the network with its outputs open and return all
    /// `2^n` amplitudes.
    pub state: bool,
    /// An observable whose expectation value `⟨0|U†HU|0⟩` is wanted, one
    /// contraction per Pauli string.
    pub observable: Option<PauliSum>,
}

/// What [`run`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// One amplitude per requested basis state, in request order.
    pub amplitudes: Vec<Complex>,
    /// All amplitudes, indexed by basis state, when asked for.
    pub state: Option<Vec<Complex>>,
    /// `Σ c_k ⟨P_k⟩`, terms in the sum's canonical order, when asked for.
    pub expectation: Option<Complex>,
    /// The cost of every contraction together: extents are maxima, counts
    /// and multiply-adds are sums.
    pub cost: Cost,
}

/// One tensor: bit `k` of a position is the value of `labels[k]`.
#[derive(Debug, Clone)]
struct Node {
    labels: Vec<u32>,
    data: Vec<Complex>,
}

/// A network under construction, with the open wire of each qubit.
struct Builder {
    nodes: Vec<Node>,
    next_label: u32,
}

impl Builder {
    const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            next_label: 0,
        }
    }

    fn label(&mut self) -> Result<u32> {
        let label = self.next_label;
        self.next_label = label.checked_add(1).ok_or_else(|| QError::Unsupported {
            what: "a tensor network with more than 2^32 wires".into(),
            hint: None,
        })?;
        Ok(label)
    }

    /// `|0⟩` on a new wire; returns the wire.
    fn zero(&mut self) -> Result<u32> {
        let wire = self.label()?;
        self.nodes.push(Node {
            labels: vec![wire],
            data: vec![Complex::ONE, Complex::ZERO],
        });
        Ok(wire)
    }

    /// Append `gate` on `operands`, conjugated when `conjugate`, advancing the
    /// operands' wires.
    fn gate(
        &mut self,
        gate: Gate,
        operands: &[usize],
        wires: &mut [u32],
        conjugate: bool,
    ) -> Result<()> {
        let mut data = gate_tensor(gate)?;
        if conjugate {
            for z in &mut data {
                *z = z.conj();
            }
        }
        let mut labels: Vec<u32> = operands.iter().map(|&q| wires[q]).collect();
        for &q in operands {
            let out = self.label()?;
            labels.push(out);
            wires[q] = out;
        }
        self.nodes.push(Node { labels, data });
        Ok(())
    }

    /// A tensor of rank one or two on existing wires.
    fn cap(&mut self, labels: Vec<u32>, data: Vec<Complex>) {
        self.nodes.push(Node { labels, data });
    }
}

/// `⟨out|G|in⟩` at position `in | out << k` for a gate on `k` qubits.
fn gate_tensor(gate: Gate) -> Result<Vec<Complex>> {
    let one_qubit = |g: Gate| {
        g.matrix().ok_or_else(|| QError::Internal {
            location: "qemicore_sim::tensornet::gate_tensor".into(),
            message: format!("{} has no one-qubit matrix", g.name()),
        })
    };
    if gate == Gate::Swap {
        let mut data = vec![Complex::ZERO; 16];
        for input in 0..4usize {
            let out = ((input & 1) << 1) | (input >> 1);
            data[input | (out << 2)] = Complex::ONE;
        }
        return Ok(data);
    }
    // A gate with `controls` leading control operands and a one-qubit
    // operator on its last operand.
    let (controls, u) = match gate {
        Gate::Cx => (1, one_qubit(Gate::X)?),
        Gate::Cy => (1, one_qubit(Gate::Y)?),
        Gate::Cz => (1, one_qubit(Gate::Z)?),
        Gate::Ccx => (2, one_qubit(Gate::X)?),
        Gate::Ccz => (2, one_qubit(Gate::Z)?),
        other => (0, one_qubit(other)?),
    };
    let k = controls + 1;
    let dim = 1usize << k;
    let mask = (1usize << controls) - 1;
    let mut data = vec![Complex::ZERO; dim * dim];
    for input in 0..dim {
        if input & mask == mask {
            let target_in = input >> controls;
            for target_out in 0..2 {
                let out = mask | (target_out << controls);
                data[input | (out << k)] = u[target_out * 2 + target_in];
            }
        } else {
            data[input | (input << k)] = Complex::ONE;
        }
    }
    Ok(data)
}

/// The 2×2 matrix of a Pauli factor, at position `x | y << 1` for `⟨y|P|x⟩`.
fn pauli_tensor(p: Pauli) -> Vec<Complex> {
    let (o, z, i) = (Complex::ONE, Complex::ZERO, Complex::I);
    match p {
        Pauli::I => vec![o, z, z, o],
        Pauli::X => vec![z, o, o, z],
        // ⟨1|Y|0⟩ = i at position 0 | 1 << 1, ⟨0|Y|1⟩ = −i at position 1.
        Pauli::Y => vec![z, -i, i, z],
        Pauli::Z => vec![o, z, z, -o],
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The gates of `circuit`, refusing anything that is not one.
fn gates_of(circuit: &Circuit) -> Result<Vec<(Gate, &[usize])>> {
    let mut gates = Vec::with_capacity(circuit.len());
    for (position, instruction) in circuit.instructions().iter().enumerate() {
        match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition: None,
            } => {
                if gate.angle().is_some_and(|t| !t.is_finite()) {
                    return Err(invalid(
                        "tensornet.circuit",
                        format!(
                            "{} at position {position} has a non-finite angle",
                            gate.name()
                        ),
                    ));
                }
                gates.push((*gate, qubits.as_slice()));
            }
            _ => {
                return Err(QError::Unsupported {
                    what: format!(
                        "instruction {position} of a circuit given to the tensor-network backend"
                    ),
                    hint: Some(
                        "a closed network describes one unitary: measurements, resets and \
                         classically conditioned gates belong on the statevector or \
                         matrix-product backend"
                            .into(),
                    ),
                });
            }
        }
    }
    Ok(gates)
}

/// The network of `U|0⟩` on every qubit; returns the open output wires.
fn ket(builder: &mut Builder, qubits: usize, gates: &[(Gate, &[usize])]) -> Result<Vec<u32>> {
    let mut wires = (0..qubits)
        .map(|_| builder.zero())
        .collect::<Result<Vec<_>>>()?;
    for &(gate, operands) in gates {
        builder.gate(gate, operands, &mut wires, false)?;
    }
    Ok(wires)
}

/// The global phase as a factor.
fn phase_factor(circuit: &Circuit) -> Complex {
    let (s, c) = circuit.global_phase().sin_cos();
    Complex::new(c, s)
}

/// A contraction order and what it will cost.
struct Plan {
    steps: Vec<(usize, usize)>,
    cost: Cost,
}

/// Saturating `2^rank`.
fn pow2(rank: usize) -> u64 {
    u32::try_from(rank)
        .ok()
        .and_then(|r| 1u64.checked_shl(r))
        .unwrap_or(u64::MAX)
}

/// `(labels of the result, |a ∪ b|)` for contracting `a` with `b`.
fn result_labels(a: &[u32], b: &[u32]) -> (Vec<u32>, usize) {
    let mut out: Vec<u32> = a.iter().copied().filter(|l| !b.contains(l)).collect();
    let shared = a.len() - out.len();
    out.extend(b.iter().copied().filter(|l| !a.contains(l)));
    let union = out.len() + shared;
    (out, union)
}

/// The pair the greedy rule contracts next among the live tensors `labels`,
/// `holders` giving the tensors on each wire.
fn next_pair(labels: &[Option<Vec<u32>>], holders: &[Vec<usize>]) -> (usize, usize) {
    // (size change, multiply-adds, a, b) of the best pair so far.
    let mut best: Option<(i128, u64, usize, usize)> = None;
    for (a, la) in labels.iter().enumerate() {
        let Some(la) = la else { continue };
        for &l in la {
            for &b in &holders[l as usize] {
                let Some(lb) = labels[b].as_ref().filter(|_| b > a) else {
                    continue;
                };
                let (lr, union) = result_labels(la, lb);
                let change = i128::from(pow2(lr.len()))
                    - i128::from(pow2(la.len()))
                    - i128::from(pow2(lb.len()));
                let key = (change, pow2(union), a, b);
                if best.is_none_or(|current| key < current) {
                    best = Some(key);
                }
            }
        }
    }
    if let Some((_, _, a, b)) = best {
        return (a, b);
    }
    // Disconnected pieces: join the two of lowest rank.
    let mut ranked: Vec<(usize, usize)> = labels
        .iter()
        .enumerate()
        .filter_map(|(id, l)| l.as_ref().map(|l| (l.len(), id)))
        .collect();
    ranked.sort_unstable();
    let (x, y) = (ranked[0].1, ranked[1].1);
    (x.min(y), x.max(y))
}

/// The greedy order of the module documentation, and its cost.
fn schedule(ctx: &Ctx, nodes: &[Node], open: usize, options: &Options) -> Result<Plan> {
    let mut labels: Vec<Option<Vec<u32>>> = nodes.iter().map(|n| Some(n.labels.clone())).collect();
    let wires = nodes
        .iter()
        .flat_map(|n| n.labels.iter())
        .map(|&l| l as usize + 1)
        .max()
        .unwrap_or(0);
    // The tensors that hold each wire: two for an internal wire, one for an
    // open one.
    let mut holders: Vec<Vec<usize>> = vec![Vec::new(); wires];
    for (id, node) in nodes.iter().enumerate() {
        for &l in &node.labels {
            holders[l as usize].push(id);
        }
    }
    let bytes = |rank: usize| pow2(rank).saturating_mul(ENTRY);
    let mut live: u64 = nodes
        .iter()
        .fold(0u64, |acc, n| acc.saturating_add(bytes(n.labels.len())));
    let mut cost = Cost {
        tensors: nodes.len(),
        largest_rank: nodes.iter().map(|n| n.labels.len()).max().unwrap_or(0),
        peak_bytes: live,
        ..Cost::default()
    };
    let mut steps = Vec::new();
    let mut alive = nodes.len();
    while alive > 1 {
        ctx.check_cancelled()?;
        let (a, b) = next_pair(&labels, &holders);
        let la = labels[a].take().unwrap_or_default();
        let lb = labels[b].take().unwrap_or_default();
        let (lr, union) = result_labels(&la, &lb);
        if lr.len() > options.max_rank {
            return Err(QError::Unsupported {
                what: format!(
                    "a contraction whose intermediate tensor has rank {} ({} bytes)",
                    lr.len(),
                    bytes(lr.len())
                ),
                hint: Some(format!(
                    "the greedy order found for this network needs a tensor of rank {} and \
                     the ceiling is {}; the circuit is too wide or too deep for this backend — \
                     the statevector backend holds up to 30 qubits outright",
                    lr.len(),
                    options.max_rank
                )),
            });
        }
        let id = labels.len();
        for &l in &lr {
            for h in &mut holders[l as usize] {
                if *h == a || *h == b {
                    *h = id;
                }
            }
        }
        let (ba, bb, br) = (bytes(la.len()), bytes(lb.len()), bytes(lr.len()));
        // The step holds the network, a copy of each input and its result.
        let during = live
            .saturating_add(ba)
            .saturating_add(bb)
            .saturating_add(br);
        cost.peak_bytes = cost.peak_bytes.max(during);
        live = live
            .saturating_sub(ba)
            .saturating_sub(bb)
            .saturating_add(br);
        cost.largest_rank = cost.largest_rank.max(lr.len());
        cost.multiply_adds = cost.multiply_adds.saturating_add(pow2(union));
        labels.push(Some(lr));
        steps.push((a, b));
        alive -= 1;
    }
    // The open result is copied once more into qubit order.
    cost.peak_bytes = cost.peak_bytes.max(live.saturating_add(bytes(open)));
    cost.steps = steps.len();
    Ok(Plan { steps, cost })
}

/// `node`'s entries with its labels in the order `order`, borrowed when the
/// order is already the node's.
fn permute<'a>(node: &'a Node, order: &[u32]) -> Cow<'a, [Complex]> {
    if node.labels == order {
        return Cow::Borrowed(&node.data);
    }
    let source: Vec<usize> = order
        .iter()
        .map(|l| node.labels.iter().position(|m| m == l).unwrap_or(0))
        .collect();
    let mut out = vec![Complex::ZERO; node.data.len()];
    for (position, slot) in out.iter_mut().enumerate() {
        let mut from = 0;
        for (k, &bit) in source.iter().enumerate() {
            from |= ((position >> k) & 1) << bit;
        }
        *slot = node.data[from];
    }
    Cow::Owned(out)
}

/// Entries `start .. start + out.len()` of `C[fb][fa] = Σ_s B[fb][s]·A[s][fa]`,
/// `A` with `columns` columns and `B` with `inner` columns; the sum over `s`
/// is taken in ascending order for every entry.
fn fill(
    out: &mut [Complex],
    start: usize,
    a: &[Complex],
    b: &[Complex],
    columns: usize,
    inner: usize,
) {
    let mut done = 0;
    while done < out.len() {
        let index = start + done;
        let (row, column) = (index / columns, index % columns);
        let len = (columns - column).min(out.len() - done);
        let target = &mut out[done..done + len];
        let b_row = &b[row * inner..(row + 1) * inner];
        for (s, &factor) in b_row.iter().enumerate() {
            let a_row = &a[s * columns + column..s * columns + column + len];
            for (t, &x) in target.iter_mut().zip(a_row) {
                *t += factor * x;
            }
        }
        done += len;
    }
}

/// Contract two tensors over the labels they share.
fn contract(a: &Node, b: &Node, options: &Options) -> Node {
    let shared: Vec<u32> = a
        .labels
        .iter()
        .copied()
        .filter(|l| b.labels.contains(l))
        .collect();
    let free_a: Vec<u32> = a
        .labels
        .iter()
        .copied()
        .filter(|l| !shared.contains(l))
        .collect();
    let free_b: Vec<u32> = b
        .labels
        .iter()
        .copied()
        .filter(|l| !shared.contains(l))
        .collect();
    let a_order: Vec<u32> = free_a.iter().chain(&shared).copied().collect();
    let b_order: Vec<u32> = shared.iter().chain(&free_b).copied().collect();
    let left = permute(a, &a_order);
    let right = permute(b, &b_order);
    let columns = 1usize << free_a.len();
    let inner = 1usize << shared.len();
    let rank = free_a.len() + free_b.len();
    let mut data = vec![Complex::ZERO; 1usize << rank];
    if rank >= options.parallel_threshold_rank {
        data.par_chunks_mut(GRAIN)
            .enumerate()
            .for_each(|(g, chunk)| fill(chunk, g * GRAIN, &left, &right, columns, inner));
    } else {
        fill(&mut data, 0, &left, &right, columns, inner);
    }
    let mut labels = free_a;
    labels.extend(free_b);
    Node { labels, data }
}

fn check_options(options: &Options) -> Result<()> {
    if options.max_rank == 0 || options.max_rank > MAX_RANK {
        return Err(invalid(
            "tensornet.max_rank",
            format!("{} is not in 1..={MAX_RANK}", options.max_rank),
        ));
    }
    Ok(())
}

/// Contract `nodes` completely, leaving `open` labels in that order.
fn contract_all(
    ctx: &Ctx,
    nodes: Vec<Node>,
    open: &[u32],
    options: &Options,
) -> Result<(Vec<Complex>, Cost)> {
    check_options(options)?;
    if nodes.is_empty() {
        return Ok((vec![Complex::ONE], Cost::default()));
    }
    let plan = schedule(ctx, &nodes, open.len(), options)?;
    let _memory = Reservation::new(ctx, plan.cost.peak_bytes)?;
    let mut nodes: Vec<Option<Node>> = nodes.into_iter().map(Some).collect();
    for &(a, b) in &plan.steps {
        ctx.check_cancelled()?;
        let (Some(left), Some(right)) = (nodes[a].take(), nodes[b].take()) else {
            return Err(QError::Internal {
                location: "qemicore_sim::tensornet::contract_all".into(),
                message: format!("the plan contracts tensor {a} or {b} twice"),
            });
        };
        nodes.push(Some(contract(&left, &right, options)));
    }
    let last = nodes.pop().flatten().ok_or_else(|| QError::Internal {
        location: "qemicore_sim::tensornet::contract_all".into(),
        message: "the contraction left no tensor".into(),
    })?;
    let data = permute(&last, open).into_owned();
    Ok((data, plan.cost))
}

fn check_register(circuit: &Circuit, bits: &[bool]) -> Result<()> {
    if bits.len() != circuit.qubits() {
        return Err(invalid(
            "tensornet.basis_state",
            format!(
                "a basis state of {} bits for a circuit on {} qubits",
                bits.len(),
                circuit.qubits()
            ),
        ));
    }
    Ok(())
}

/// `⟨x|U|0⟩` for the basis state `bits`, qubit `j` at position `j`.
///
/// # Errors
/// [`QError::InvalidInput`] for a basis state of the wrong length or an
/// invalid option; [`QError::Unsupported`] for a circuit that is not unitary
/// or a plan above the rank ceiling; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn amplitude(
    ctx: &Ctx,
    circuit: &Circuit,
    bits: &[bool],
    options: &Options,
) -> Result<(Complex, Cost)> {
    ctx.check_cancelled()?;
    let nodes = amplitude_network(circuit, bits)?;
    let (value, cost) = contract_all(ctx, nodes, &[], options)?;
    Ok((phase_factor(circuit) * value[0], cost))
}

/// The closed network of `⟨x|U|0⟩` for the basis state `bits`.
fn amplitude_network(circuit: &Circuit, bits: &[bool]) -> Result<Vec<Node>> {
    check_register(circuit, bits)?;
    let gates = gates_of(circuit)?;
    let mut builder = Builder::new();
    let wires = ket(&mut builder, circuit.qubits(), &gates)?;
    for (&wire, &bit) in wires.iter().zip(bits) {
        let bra = if bit {
            vec![Complex::ZERO, Complex::ONE]
        } else {
            vec![Complex::ONE, Complex::ZERO]
        };
        builder.cap(vec![wire], bra);
    }
    Ok(builder.nodes)
}

/// The network of `U|0⟩` with its output wires open, and those wires.
fn state_network(circuit: &Circuit) -> Result<(Vec<Node>, Vec<u32>)> {
    let gates = gates_of(circuit)?;
    let mut builder = Builder::new();
    let wires = ket(&mut builder, circuit.qubits(), &gates)?;
    Ok((builder.nodes, wires))
}

/// All `2^n` amplitudes, by contracting the network with its outputs open.
///
/// # Errors
/// As [`amplitude`]; a register wider than the rank ceiling is refused by the
/// plan, since the result itself has rank `n`.
pub fn amplitudes(ctx: &Ctx, circuit: &Circuit, options: &Options) -> Result<(Vec<Complex>, Cost)> {
    ctx.check_cancelled()?;
    let (nodes, wires) = state_network(circuit)?;
    let (mut data, cost) = contract_all(ctx, nodes, &wires, options)?;
    let phase = phase_factor(circuit);
    for z in &mut data {
        *z = phase * *z;
    }
    Ok((data, cost))
}

/// `⟨0|U†PU|0⟩` for one Pauli string, as a complex number before the
/// imaginary rounding residue is dropped.
///
/// # Errors
/// As [`amplitude`], and [`QError::InvalidInput`] for a string acting outside
/// the register.
pub fn expectation(
    ctx: &Ctx,
    circuit: &Circuit,
    string: &PauliString,
    options: &Options,
) -> Result<(Complex, Cost)> {
    ctx.check_cancelled()?;
    let nodes = expectation_network(circuit, string)?;
    let (value, cost) = contract_all(ctx, nodes, &[], options)?;
    Ok((value[0], cost))
}

/// The closed network of `⟨0|U†PU|0⟩`, the gates outside the string's
/// backward light cone dropped.
fn expectation_network(circuit: &Circuit, string: &PauliString) -> Result<Vec<Node>> {
    let n = circuit.qubits();
    if n < 64 && (string.x | string.z) >> n != 0 {
        return Err(invalid(
            "tensornet.pauli",
            format!("the Pauli string acts outside a register of {n} qubits"),
        ));
    }
    let gates = gates_of(circuit)?;
    // The backward light cone of the string.
    let mut cone: Vec<bool> = (0..n).map(|q| q < 64 && string.at(q) != Pauli::I).collect();
    let mut kept: Vec<(Gate, &[usize])> = Vec::new();
    for &(gate, operands) in gates.iter().rev() {
        if operands.iter().any(|&q| cone[q]) {
            for &q in operands {
                cone[q] = true;
            }
            kept.push((gate, operands));
        }
    }
    kept.reverse();
    let active: Vec<usize> = (0..n).filter(|&q| cone[q]).collect();
    let mut builder = Builder::new();
    let mut ket_wires = vec![0u32; n];
    let mut bra_wires = vec![0u32; n];
    for &q in &active {
        ket_wires[q] = builder.zero()?;
    }
    for &(gate, operands) in &kept {
        builder.gate(gate, operands, &mut ket_wires, false)?;
    }
    for &q in &active {
        bra_wires[q] = builder.zero()?;
    }
    for &(gate, operands) in &kept {
        builder.gate(gate, operands, &mut bra_wires, true)?;
    }
    for &q in &active {
        builder.cap(vec![ket_wires[q], bra_wires[q]], pauli_tensor(string.at(q)));
    }
    Ok(builder.nodes)
}

/// The cost [`contract_all`] would report for `nodes`, without contracting.
fn planned(ctx: &Ctx, nodes: &[Node], open: usize, options: &Options) -> Result<Cost> {
    check_options(options)?;
    if nodes.is_empty() {
        return Ok(Cost::default());
    }
    Ok(schedule(ctx, nodes, open, options)?.cost)
}

/// What [`run`] would cost for `request`, found before any contraction: the
/// networks are built and ordered by the same greedy rule, and nothing is
/// multiplied or reserved. The cost is combined over the contractions exactly
/// as [`run`] combines it, so it equals [`Output::cost`] of the same call.
///
/// # Errors
/// As [`run`], except [`QError::MemoryExceeded`]: the peak is reported, not
/// reserved — a caller admits [`Cost::peak_bytes`] against its budget.
pub fn plan(ctx: &Ctx, circuit: &Circuit, request: &Request, options: &Options) -> Result<Cost> {
    ctx.check_cancelled()?;
    check_options(options)?;
    gates_of(circuit)?;
    let mut cost = Cost::default();
    for bits in &request.basis_states {
        let nodes = amplitude_network(circuit, bits)?;
        cost = cost.combine(planned(ctx, &nodes, 0, options)?);
    }
    if request.state {
        let (nodes, wires) = state_network(circuit)?;
        cost = cost.combine(planned(ctx, &nodes, wires.len(), options)?);
    }
    if let Some(sum) = &request.observable {
        check_observable(circuit, sum)?;
        for (string, _) in sum.terms() {
            cost = cost.combine(plan_expectation(ctx, circuit, string, options)?);
        }
    }
    Ok(cost)
}

/// What [`expectation`] would cost for one Pauli string, found before any
/// contraction, as [`plan`] finds it.
///
/// # Errors
/// As [`expectation`], except [`QError::MemoryExceeded`].
pub fn plan_expectation(
    ctx: &Ctx,
    circuit: &Circuit,
    string: &PauliString,
    options: &Options,
) -> Result<Cost> {
    ctx.check_cancelled()?;
    let nodes = expectation_network(circuit, string)?;
    planned(ctx, &nodes, 0, options)
}

/// Refuse an observable declared on another register than the circuit's.
fn check_observable(circuit: &Circuit, sum: &PauliSum) -> Result<()> {
    if sum.qubits() != circuit.qubits() {
        return Err(invalid(
            "tensornet.observable",
            format!(
                "the operator is declared on {} qubits and the circuit on {}",
                sum.qubits(),
                circuit.qubits()
            ),
        ));
    }
    Ok(())
}

/// Contract `circuit` for the amplitudes, state and expectation value
/// `request` asks for.
///
/// # Errors
/// As [`amplitude`], [`amplitudes`] and [`expectation`]; and
/// [`QError::InvalidInput`] for an observable declared on a different number
/// of qubits.
pub fn run(ctx: &Ctx, circuit: &Circuit, request: &Request, options: &Options) -> Result<Output> {
    ctx.check_cancelled()?;
    check_options(options)?;
    gates_of(circuit)?;
    let mut cost = Cost::default();
    let mut values = Vec::with_capacity(request.basis_states.len());
    for bits in &request.basis_states {
        let (value, c) = amplitude(ctx, circuit, bits, options)?;
        values.push(value);
        cost = cost.combine(c);
    }
    let state = if request.state {
        let (data, c) = amplitudes(ctx, circuit, options)?;
        cost = cost.combine(c);
        Some(data)
    } else {
        None
    };
    let expectation = match &request.observable {
        None => None,
        Some(sum) => {
            check_observable(circuit, sum)?;
            let mut total = Complex::ZERO;
            for (string, coefficient) in sum.terms() {
                let (value, c) = self::expectation(ctx, circuit, string, options)?;
                cost = cost.combine(c);
                total += *coefficient * Complex::real(value.re);
            }
            Some(total)
        }
    };
    Ok(Output {
        amplitudes: values,
        state,
        expectation,
        cost,
    })
}
