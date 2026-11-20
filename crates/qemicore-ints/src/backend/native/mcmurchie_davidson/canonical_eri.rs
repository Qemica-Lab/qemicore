//! Bounded streamed values with the dense MD tensor's exact scatter convention.
use super::{BasisSet, Ctx, QError, Result, Screening, eri_block, workspace};

/// Version of screened canonical-shell and last-local-writer source identity.
pub const METHOD: &str = "native-md-canonical-eri-stream/1";

/// Borrowed basis with admitted Schwarz metadata and one retained quartet block.
/// Constructed only inside [`run`]; provider storage is released after its callback.
pub struct Source<'a> {
    basis: &'a BasisSet,
    work: Ctx,
    screening: Screening,
    functions: Vec<(usize, usize)>,
    bounds: Vec<f64>,
    cached: Option<([usize; 4], Vec<f64>)>,
}

/// Conservative provider-lifetime storage, including one serial kernel peak.
///
/// Includes all Schwarz bounds, function maps, cached block, Cartesian/pure
/// transforms, recurrence buffers and cold Boys-table initialization. Uses a
/// four-worst-shell dominating profile; no full AO tensor is assembled.
/// Borrowed basis and consumer work/storage are additional. Not a process RSS
/// bound or a minimum-memory estimate.
/// # Errors
/// Refuses malformed bases, unsupported angular momentum, more than 32 AOs,
/// checked size overflow or cancellation.
pub fn workspace_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
    workspace::stream_bytes(ctx, basis)
}

/// Consume a native AO source identical to the screened dense MD value tensor.
///
/// Bounds are evaluated serially with the dense engine's self-pair kernel and
/// max-absolute/square-root rule. Every requested quartet uses canonical shell
/// ordering and the last local block entry written by the dense symmetry scatter.
/// This is not arbitrary-permutation reevaluation or a symmetry average. Source
/// values include the ordinary kernel's rounding and screening; neither their
/// physical accuracy nor a generator-rounding enclosure is certified.
///
/// The callback may request values in any order. One block is retained and
/// replaced on a cache miss; no full AO tensor is assembled. One raw shell
/// block may itself span a single-shell basis. Callback work/storage is
/// additional to the retained provider quote. Native source state cannot escape
/// the callback; its returned result is checked for cancellation before release.
/// # Errors
/// As [`workspace_bytes`], plus nonfinite/negative screening, nonfinite native
/// blocks/bounds, insufficient memory or cancellation. Callback errors propagate.
pub fn run<T>(
    ctx: &Ctx,
    basis: &BasisSet,
    screening: Screening,
    consume: impl FnOnce(&mut Source<'_>) -> Result<T>,
) -> Result<T> {
    ctx.check_cancelled()?;
    if !screening.threshold.is_finite() || screening.threshold < 0. {
        return Err(invalid("screening must be finite and nonnegative"));
    }
    let work = ctx.reserve_memory(workspace_bytes(ctx, basis)?)?;
    let ns = basis.shells.len();
    let mut bounds = vec![0.; ns * ns];
    for i in 0..ns {
        for j in 0..=i {
            work.child("ao_eri_source_bounds")
                .progress(Some(i as u64), None, None);
            work.check_cancelled()?;
            let block = eri_block(
                &basis.shells[i],
                &basis.shells[j],
                &basis.shells[i],
                &basis.shells[j],
            );
            finite(&block)?;
            let value = block.iter().fold(0_f64, |m, v| m.max(v.abs())).sqrt();
            bounds[i * ns + j] = value;
            bounds[j * ns + i] = value;
        }
    }
    let functions = basis
        .shells
        .iter()
        .enumerate()
        .flat_map(|(s, shell)| (0..shell.size()).map(move |i| (s, i)))
        .collect();
    let mut source = Source {
        basis,
        work,
        screening,
        functions,
        bounds,
        cached: None,
    };
    let result = consume(&mut source)?;
    source
        .work
        .child("ao_eri_source_publish")
        .progress(None, None, Some(1.));
    source.work.check_cancelled()?;
    Ok(result)
}

impl Source<'_> {
    /// Ordered AO function count.
    pub fn ao_functions(&self) -> usize {
        self.functions.len()
    }

    /// Read a row-major chemists' quartet `((p*A+q)*A+r)*A+s`.
    ///
    /// Exact eightfold symmetry follows from selecting the dense scatter's
    /// last writer. Reverse or repeated access returns the same bit pattern.
    /// # Errors
    /// Refuses out-of-range indices, nonfinite evaluation and cancellation.
    pub fn get(&mut self, index: usize) -> Result<f64> {
        self.work.check_cancelled()?;
        let n = self.functions.len();
        if index >= n.pow(4) {
            return Err(invalid("quartet index outside source"));
        }
        let tuple = [
            index / n.pow(3),
            index / n.pow(2) % n,
            index / n % n,
            index % n,
        ];
        let mut selected = None;
        for image in images(tuple) {
            let shells = image.map(|i| self.functions[i].0);
            let [i, j, k, l] = shells;
            if i >= j
                && k >= l
                && (i > k || (i == k && j >= l))
                && selected.is_none_or(|old| image > old)
            {
                selected = Some(image);
            }
        }
        let tuple = selected.ok_or_else(|| invalid("missing canonical quartet image"))?;
        let shells = tuple.map(|p| self.functions[p].0);
        let [i, j, k, l] = shells;
        let ns = self.basis.shells.len();
        let screen = self.bounds[i * ns + j] * self.bounds[k * ns + l];
        if !screen.is_finite() {
            return Err(invalid("nonfinite source screening product"));
        }
        if screen < self.screening.threshold {
            return Ok(0.);
        }
        if self.cached.as_ref().is_none_or(|(key, _)| *key != shells) {
            self.cached = None;
            self.work
                .child("ao_eri_source_quartet")
                .progress(Some(index as u64), None, None);
            self.work.check_cancelled()?;
            let block = eri_block(
                &self.basis.shells[i],
                &self.basis.shells[j],
                &self.basis.shells[k],
                &self.basis.shells[l],
            );
            finite(&block)?;
            self.cached = Some((shells, block));
        }
        let offset = tuple.into_iter().fold(0, |offset, p| {
            let (shell, local) = self.functions[p];
            offset * self.basis.shells[shell].size() + local
        });
        self.work.check_cancelled()?;
        Ok(self
            .cached
            .as_ref()
            .ok_or_else(|| invalid("missing source block"))?
            .1[offset])
    }
}

fn images([p, q, r, s]: [usize; 4]) -> [[usize; 4]; 8] {
    [
        [p, q, r, s],
        [q, p, r, s],
        [p, q, s, r],
        [q, p, s, r],
        [r, s, p, q],
        [s, r, p, q],
        [r, s, q, p],
        [s, r, q, p],
    ]
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "integrals.canonical_eri".into(),
        message: message.into(),
    }
}
fn finite(block: &[f64]) -> Result<()> {
    if block.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite native source block"));
    }
    Ok(())
}
