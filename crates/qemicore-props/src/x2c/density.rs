//! Fixed-decoupling scalar RKB density in real space, in electrons/Bohr³.
//!
//! With primitive maps L=RC, K=XRC and contracted density P, sample
//! `a=L^T phi`, `b_d=K^T partial_d phi`, then
//! `rho=a^T P a + sum_d b_d^T P b_d/(4c²)`.
//! These are four incoherent channels, not a sum of scalar basis functions.
//! This is the local multiplicative-operator form of the same picture change
//! used by the native position and second-moment operators; see
//! <https://www.diracprogram.org/doc/release-13/tutorials/two_component_hamiltonians/x2c_mol_loc.html>.
//! No spin-orbit, two-electron picture change, response or XC-model change is
//! supplied. In particular an alpha-minus-beta input is a signed scalar channel,
//! not a picture-changed four-component spin observable.

use qemicore_basis::view::GaussianBasis;
use qemicore_common::{QError, Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_ints::relativistic::x2c::{MAX_AOS, MolecularHamiltonian};
use qemicore_tensor::{
    basis::{Basis, Position},
    dense::Matrix,
    workspace::Reservation,
};

/// Versioned scalar, fixed-decoupling real-space convention.
pub const METHOD: &str = "sf-x2c-rkb-scalar-density/1";
/// Sampling scratch, excluding caller-owned output, reference and provider work.
/// Eight rows of at most 128 f64 values plus vector overhead fit below this
/// explicit minimum accounting class. No point-count-sized temporary is built.
pub const WORKSPACE_BYTES: u64 = 1024 * 1024;

/// Validated borrowed scalar density and immutable primitive sampling provider.
/// No matrices or basis shells are copied and no reservation is retained.
/// The provider must truthfully implement the Basis identity/sampling contract;
/// matching hashes do not attest arbitrary third-party provider code. Likewise,
/// public Hamiltonian fields are checked structurally, not physically attested.
pub struct Density<'a, B: Basis<Value = f64> + ?Sized> {
    basis: &'a B,
    large: &'a Matrix<f64>,
    small: &'a Matrix<f64>,
    matrix: &'a Matrix<f64>,
    electrons: f64,
}

impl<'a, B: Basis<Value = f64> + ?Sized> Density<'a, B> {
    /// Bind a real symmetric density to the Hamiltonian's ordered primitive basis.
    /// Use a native Gaussian sampling view of `h.expansion.basis()`, not the
    /// contracted input basis. Both dimensions are bounded by native MAX_AOS.
    /// Zero and signed densities are accepted, without normalization, positivity
    /// inference, spin interpretation or a molecular electron-count requirement.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite/asymmetric matrices, wrong basis identity,
    /// nonnative angular momentum, numeric overflow and cancellation. Identity
    /// preparation uses the existing source-sized Gaussian hash admission and
    /// the provider's own hash workspace; these execute sequentially. Sampling
    /// subsequently needs only WORKSPACE_BYTES plus provider-internal work.
    pub fn new(
        ctx: &Ctx,
        h: &'a MolecularHamiltonian<'_>,
        basis: &'a B,
        density: &'a Matrix<f64>,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let primitive = GaussianBasis::new(ctx, h.expansion.basis())?;
        let (nu, nc) = (primitive.dimension(), h.overlap.rows());
        if !(1..=MAX_AOS).contains(&nu)
            || !(1..=MAX_AOS).contains(&nc)
            || primitive.shells().iter().any(|s| s.l > 2)
            || basis.dimension() != nu
            || [&h.large_component, &h.small_component]
                .iter()
                .any(|m| m.rows() != nu || m.cols() != nc || !m.all_finite())
            || h.overlap.cols() != nc
            || !h.overlap.all_finite()
            || !h.overlap.is_symmetric(1e-12 * h.overlap.max_abs().max(1.))
            || density.rows() != nc
            || density.cols() != nc
            || !density.all_finite()
            || !density.is_symmetric(0.)
        {
            return Err(invalid(
                "requires matching native finite lifts, metric and exactly symmetric density",
            ));
        }
        if primitive.content_hash(ctx)? != basis.content_hash(ctx)? {
            return Err(invalid(
                "provider must sample the Hamiltonian's ordered primitive Gaussian basis",
            ));
        }
        let electrons = crate::expectation::density_matrix(ctx, density, &h.overlap)?;
        ctx.check_cancelled()?;
        Ok(Self {
            basis,
            large: &h.large_component,
            small: &h.small_component,
            matrix: density,
            electrons,
        })
    }

    /// Analytic `Tr(P S)` of the supplied state, not a grid-normalization target
    /// imposed on samples or a numerical quadrature/physical-accuracy certificate.
    #[must_use]
    pub fn electron_count(&self) -> f64 {
        self.electrons
    }

    /// Sample total scalar density at typed Cartesian points, in input order.
    /// Each point uses a fixed serial contraction order, independent of workers
    /// or caller chunking. No clipping, normalization or cross-channel terms.
    /// Provider gradients are derivatives of primitive functions per Bohr.
    ///
    /// # Errors
    /// Refuses length mismatch, nonfinite coordinates/provider values/lifted
    /// channels/output, insufficient available memory and cancellation. Caller
    /// must discard output contents on any error, including provider failures.
    pub fn density_into<P: Position>(
        &self,
        ctx: &Ctx,
        points: &[P],
        output: &mut [f64],
    ) -> Result<()> {
        ctx.check_cancelled()?;
        if points.len() != output.len() {
            return Err(invalid("one output slot is required per point"));
        }
        let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
        let (nu, nc) = (self.large.rows(), self.large.cols());
        let mut phi = vec![0.; nu];
        let mut gradient = vec![0.; 3 * nu];
        let mut channels = vec![[0.; 4]; nc];
        for (point, out) in points.iter().zip(output) {
            ctx.check_cancelled()?;
            let point = point.coordinates();
            if point.iter().any(|v| !v.as_bohr().is_finite()) {
                return Err(invalid("sample coordinates must be finite"));
            }
            self.basis
                .evaluate_point(ctx, point, &mut phi, Some(&mut gradient))?;
            if phi.iter().chain(&gradient).any(|v| !v.is_finite()) {
                return Err(numeric("nonfinite primitive values or gradients"));
            }
            for (j, row) in channels.iter_mut().enumerate() {
                *row = [0.; 4];
                for (i, &value) in phi.iter().enumerate() {
                    row[0] += self.large.get(i, j) * value;
                    for d in 0..3 {
                        row[d + 1] += self.small.get(i, j) * gradient[3 * i + d];
                    }
                }
            }
            if channels.iter().flatten().any(|v| !v.is_finite()) {
                return Err(numeric("nonfinite lifted density channel"));
            }
            let mut terms = [0.; 4];
            for (i, a) in channels.iter().enumerate() {
                for (j, b) in channels.iter().enumerate() {
                    for d in 0..4 {
                        terms[d] += self.matrix.get(i, j) * a[d] * b[d];
                    }
                }
            }
            let value =
                terms[0] + (terms[1] + terms[2] + terms[3]) / (4. * SPEED_OF_LIGHT_AU.powi(2));
            if terms.iter().any(|v| !v.is_finite()) || !value.is_finite() {
                return Err(numeric("nonfinite picture-changed scalar density"));
            }
            *out = value;
        }
        ctx.check_cancelled()
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "x2c.density".into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "X2C scalar density sampling".into(),
        message: message.into(),
    }
}
