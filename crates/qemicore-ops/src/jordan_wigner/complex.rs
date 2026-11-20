//! Native complex electronic Hamiltonians, retaining all coefficient channels.
//! This explicit Pauli reference is not a circuit compiler or complex resource
//! cost model. No coefficient threshold is applied; roundoff is not enclosed.
use super::{Complex as C, PauliString, PauliSum, ladder};
use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, hermitian, mean_field};

/// A read-only Pauli Hamiltonian whose conservative output charge lasts to drop.
#[derive(Debug)]
pub struct Mapped {
    value: PauliSum,
    _storage: Ctx,
}
impl Mapped {
    /// Borrow the native complex Pauli sum, including the supplied scalar offset.
    pub fn view(&self) -> &PauliSum {
        &self.value
    }
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "jordan_wigner.complex".into(),
        message: message.into(),
    }
}
/// Conservative output charge: at most 8 n² + 64 n⁴ + 1 ladder-product entries,
/// at 128 bytes per tree entry plus overhead, rounded to a MiB. Deliberately
/// budgets duplicate entries independently, not a claim of compact scaling.
///
/// # Errors
/// Refuses more than 32 spatial orbitals or byte overflow.
pub fn output_bytes(n: usize) -> Result<u64> {
    if n > 32 {
        return Err(invalid("at most 32 spatial orbitals are supported"));
    }
    let n = n as u64;
    (8 * n * n + 64 * n.pow(4) + 1)
        .checked_mul(128)
        .and_then(|v| v.checked_add(4096 + (1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("Pauli storage overflow"))
}
/// Combined retained-output and one-MiB temporary ladder/product storage.
/// Inputs are caller-accounted; no dense Fock matrix is constructed here.
///
/// # Errors
/// As [`output_bytes`].
pub fn workspace_bytes(n: usize) -> Result<u64> {
    output_bytes(n)?
        .checked_add(1 << 20)
        .ok_or_else(|| invalid("Pauli workspace overflow"))
}
/// Map a complex spin-independent Hamiltonian with interleaved alpha/beta order.
/// Requires exact Hermitian h and complex chemists' g symmetries (relative
/// tolerance 1e-10). The supplied constant is included exactly once. Uses native
/// `a†pσ a†rτ asτ aqσ` products with the two-body factor 1/2, with no pruning.
/// Existing real mapping arithmetic and thresholds remain unchanged.
///
/// # Errors
/// Refuses invalid/nonfinite arrays, symmetry violations, more than 32 spatial
/// orbitals, nonfinite mapped coefficients, memory exhaustion or cancellation.
pub fn hamiltonian(
    ctx: &Ctx,
    one_body: &Matrix<C>,
    two_body: &[C],
    constant: Energy,
) -> Result<Mapped> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    let bytes = workspace_bytes(n)?;
    hermitian::validate(ctx, one_body)?;
    mean_field::validate_complex_integrals(ctx, n, two_body)?;
    if !constant.as_hartree().is_finite() {
        return Err(invalid("finite scalar offset required"));
    }
    ctx.memory().check(bytes)?;
    let storage = ctx
        .child("jordan-wigner/complex/output")
        .reserve_memory(output_bytes(n)?)?;
    let work = ctx
        .child("jordan-wigner/complex/scratch")
        .reserve_memory(1 << 20)?;
    let qubits = 2 * n;
    let mut value = PauliSum::new(qubits)?;
    value.add(PauliString::IDENTITY, C::real(constant.as_hartree()));
    let create = (0..qubits)
        .map(|j| ladder(qubits, j, true))
        .collect::<Result<Vec<_>>>()?;
    let destroy = (0..qubits)
        .map(|j| ladder(qubits, j, false))
        .collect::<Result<Vec<_>>>()?;
    for p in 0..n {
        for q in 0..n {
            work.check_cancelled()?;
            let hpq = one_body.get(p, q);
            if hpq != C::ZERO {
                for spin in 0..2 {
                    let mut term = create[2 * p + spin].mul(&destroy[2 * q + spin]);
                    term.scale(hpq);
                    value.add_sum(&term);
                }
            }
            for r in 0..n {
                for s in 0..n {
                    work.check_cancelled()?;
                    let v = two_body[((p * n + q) * n + r) * n + s];
                    if v == C::ZERO {
                        continue;
                    }
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            let mut term = create[2 * p + sigma]
                                .mul(&create[2 * r + tau])
                                .mul(&destroy[2 * s + tau])
                                .mul(&destroy[2 * q + sigma]);
                            term.scale(v.scale(0.5));
                            value.add_sum(&term);
                        }
                    }
                }
            }
        }
    }
    for (_, z) in value.terms() {
        ctx.check_cancelled()?;
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(invalid("nonfinite mapped Pauli coefficient"));
        }
    }
    ctx.check_cancelled()?;
    Ok(Mapped {
        value,
        _storage: storage,
    })
}
