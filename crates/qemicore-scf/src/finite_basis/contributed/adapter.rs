//! Validate callback values before the shared loop consumes them.
use super::Metadata;
use crate::fock::{Contribution, Density, Evaluated, FockContribution, FockResponse};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;

pub(crate) fn metadata(term: &dyn FockContribution) -> Result<Metadata> {
    let name = term.name();
    let exact_exchange = term.exact_exchange();
    if name.trim().is_empty()
        || !exact_exchange.is_finite()
        || !(0. ..=1.).contains(&exact_exchange)
    {
        return Err(super::validate::invalid(
            "contribution requires a nonempty name and finite exact-exchange fraction in [0,1]",
        ));
    }
    Ok(Metadata {
        name,
        exact_exchange,
    })
}

pub(crate) struct Checked<'a> {
    inner: &'a dyn FockContribution,
    ctx: Ctx,
    metadata: Metadata,
    n: usize,
    restricted: bool,
}

impl<'a> Checked<'a> {
    pub(crate) fn new(
        inner: &'a dyn FockContribution,
        ctx: Ctx,
        metadata: Metadata,
        n: usize,
        restricted: bool,
    ) -> Self {
        Self {
            inner,
            ctx,
            metadata,
            n,
            restricted,
        }
    }

    pub(super) fn metadata(&self) -> Metadata {
        self.metadata
    }

    fn matrix(&self, m: &Matrix<f64>) -> Result<()> {
        if m.rows() != self.n || m.cols() != self.n || !m.all_finite() {
            return Err(invalid(
                "potential must be finite and square in the supplied basis",
            ));
        }
        let tolerance = 1e-12 * m.max_abs().max(1.);
        for i in 0..self.n {
            self.ctx.check_cancelled()?;
            for j in 0..i {
                if (m.get(i, j) - m.get(j, i)).abs() > tolerance {
                    return Err(invalid("potential must be symmetric"));
                }
            }
        }
        Ok(())
    }
}

impl FockContribution for Checked<'_> {
    fn name(&self) -> &'static str {
        self.metadata.name
    }

    fn exact_exchange(&self) -> f64 {
        self.metadata.exact_exchange
    }

    /// The inner term's kernel, unwrapped: a second-order step needs the
    /// functional's real second derivative, and hiding it behind the
    /// validating wrapper left the Newton rescue on the Hartree–Fock surface.
    fn density_kernel(&self) -> Option<&dyn FockResponse> {
        self.inner.density_kernel()
    }

    fn evaluate(&self, caller: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        caller.check_cancelled()?;
        self.ctx.check_cancelled()?;
        let result = self.inner.evaluate(&self.ctx, density)?;
        caller.check_cancelled()?;
        self.ctx.check_cancelled()?;
        if !result.energy.is_finite() {
            return Err(invalid("energy must be finite"));
        }
        if let Some(extra) = &result.fock {
            self.matrix(extra.alpha())?;
            if let Contribution::Unrestricted { alpha, beta } = extra {
                self.matrix(beta)?;
                if self.restricted && alpha.as_slice() != beta.as_slice() {
                    return Err(invalid(
                        "restricted SCF requires equal alpha and beta potentials",
                    ));
                }
            }
        }
        Ok(result)
    }
}

fn invalid(message: &str) -> QError {
    QError::Numeric {
        operation: "finite-basis/contribution".into(),
        message: message.into(),
    }
}
