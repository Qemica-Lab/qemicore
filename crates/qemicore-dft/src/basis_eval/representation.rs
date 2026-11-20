//! Validated Gaussian implementation of the common sampling contract.

use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash, units::Length};
use qemicore_mol::Point;
use qemicore_tensor::basis::Basis;

mod direction;
pub use direction::GaussianDirection;

/// Borrowed, validated molecular Gaussian representation. Does not copy shells,
/// change AO conventions or hold an integral engine. Aliases are not identities.
#[derive(Debug)]
pub struct Gaussian<'a> {
    basis: GaussianBasis<'a>,
}

impl<'a> Gaussian<'a> {
    /// Validate public mutable shell fields before the fixed-array evaluator.
    /// Supports the existing Cartesian/pure s through i (`l <= 6`) domain.
    ///
    /// # Errors
    /// Refuses empty bases, unsupported angular momentum, malformed primitive
    /// arrays, nonfinite/nonpositive exponents and nonfinite coefficients/centers.
    /// Propagates cancellation and checked size-overflow failures.
    ///
    /// ```
    /// use qemicore_basis::BasisSet;
    /// use qemicore_common::ctx::Ctx;
    /// use qemicore_dft::basis_eval::Gaussian;
    /// use qemicore_mol::{Point, io::xyz};
    /// use qemicore_tensor::basis;
    /// # fn main() -> qemicore_common::Result<()> {
    /// let ctx = Ctx::new();
    /// let mol = xyz::parse("1\nhelium\nHe 0 0 0\n", 0, 1)?;
    /// let shells = BasisSet::build("STO-3G", &mol)?;
    /// let gaussian = Gaussian::new(&ctx, &shells)?;
    /// let table = basis::evaluate(&ctx, &gaussian, &[Point::bohr(0.,0.,0.)], true)?;
    /// assert_eq!(table.nbf, 1);
    /// assert_eq!(table.gradient(0, 0), [0.; 3]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn new(ctx: &Ctx, basis: &'a BasisSet) -> Result<Self> {
        Ok(Self {
            basis: GaussianBasis::new(ctx, basis)?,
        })
    }
}

impl Basis for Gaussian<'_> {
    type Value = f64;

    fn dimension(&self) -> usize {
        self.basis.dimension()
    }

    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        self.basis.content_hash(ctx)
    }

    fn evaluate_point(
        &self,
        ctx: &Ctx,
        point: [Length; 3],
        values: &mut [f64],
        mut gradients: Option<&mut [f64]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        if values.len() != self.dimension()
            || gradients
                .as_ref()
                .is_some_and(|g| g.len() / 3 != self.dimension() || g.len() % 3 != 0)
        {
            return Err(invalid(
                "sample buffers must match the representation dimension",
            ));
        }
        let p = point.map(Length::as_bohr);
        if p.iter().any(|x| !x.is_finite()) {
            return Err(invalid("sample position must be finite"));
        }
        let point = Point::bohr(p[0], p[1], p[2]);
        let mut mu = 0;
        for shell in self.basis.shells() {
            mu += super::evaluate_shell(
                shell,
                point,
                &mut values[mu..],
                gradients.as_deref_mut().map(|g| &mut g[mu * 3..]),
            );
        }
        if values.iter().any(|x| !x.is_finite())
            || gradients
                .as_ref()
                .is_some_and(|g| g.iter().any(|x| !x.is_finite()))
        {
            return Err(QError::Numeric {
                operation: "Gaussian basis sampling".into(),
                message: "nonfinite values or gradients".into(),
            });
        }
        Ok(())
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.representation".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::Shell;
    use qemicore_tensor::basis;

    fn mixed() -> BasisSet {
        let mut shells = Vec::new();
        for l in 0..=6 {
            for pure in [false, true] {
                let center = Point::bohr(0.1 * f64::from(l), -0.2, 0.3);
                let shell = if pure {
                    Shell::new_pure(l, vec![1.3, 0.4], &[0.7, -0.2], center, l as usize)
                } else {
                    Shell::new(l, vec![1.3, 0.4], &[0.7, -0.2], center, l as usize)
                };
                shells.push(shell.unwrap());
            }
        }
        BasisSet {
            name: "mixed sampling fixture".into(),
            shells,
        }
    }

    #[test]
    fn shared_gaussian_sampling_preserves_existing_shell_value_and_gradient_bits() {
        let ctx = Ctx::new();
        let basis_set = mixed();
        let gaussian = Gaussian::new(&ctx, &basis_set).unwrap();
        let points = [
            Point::bohr(0.31, -0.17, 0.49),
            Point::bohr(-0.63, 0.21, -0.37),
        ];
        let erased: &dyn Basis<Value = f64> = &gaussian;
        for gradients in [false, true] {
            let actual = basis::evaluate(&ctx, erased, &points, gradients).unwrap();
            for (p, &point) in points.iter().enumerate() {
                let mut expected = vec![0.; gaussian.dimension()];
                let mut expected_grad = vec![0.; gaussian.dimension() * 3];
                let mut mu = 0;
                for shell in &basis_set.shells {
                    mu += super::super::evaluate_shell(
                        shell,
                        point,
                        &mut expected[mu..],
                        gradients.then_some(&mut expected_grad[mu * 3..]),
                    );
                }
                assert_eq!(
                    actual
                        .row(p)
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                if gradients {
                    assert_eq!(
                        actual
                            .gradients_at(p)
                            .unwrap()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>(),
                        expected_grad
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>()
                    );
                }
            }
            let legacy = super::super::evaluate(&ctx, &basis_set, &points, gradients).unwrap();
            assert_eq!(actual.values, legacy.values);
            assert_eq!(actual.gradients, legacy.gradients);
        }
    }

    #[test]
    fn representation_identity_tracks_effective_functions_not_display_names() {
        let ctx = Ctx::new();
        let basis_set = mixed();
        let hash = Gaussian::new(&ctx, &basis_set)
            .unwrap()
            .content_hash(&ctx)
            .unwrap();
        let mut changed = basis_set.clone();
        changed.name = "display alias".into();
        assert_eq!(
            Gaussian::new(&ctx, &changed)
                .unwrap()
                .content_hash(&ctx)
                .unwrap(),
            hash
        );
        changed.shells.swap(0, 1);
        assert_ne!(
            Gaussian::new(&ctx, &changed)
                .unwrap()
                .content_hash(&ctx)
                .unwrap(),
            hash
        );
        changed = basis_set.clone();
        changed.shells[0].coefficients[0] *= 1.01;
        assert_ne!(
            Gaussian::new(&ctx, &changed)
                .unwrap()
                .content_hash(&ctx)
                .unwrap(),
            hash
        );
        changed = basis_set.clone();
        changed.shells[0].center.x += 0.01;
        assert_ne!(
            Gaussian::new(&ctx, &changed)
                .unwrap()
                .content_hash(&ctx)
                .unwrap(),
            hash
        );
        let zero = Ctx::new().with_memory_limit(0);
        assert_eq!(
            Gaussian::new(&zero, &basis_set)
                .unwrap()
                .content_hash(&zero)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(zero.memory().used(), 0);
    }

    #[test]
    fn malformed_mutable_shell_data_is_refused_before_fixed_array_evaluation() {
        let ctx = Ctx::new();
        let basis_set = mixed();
        for case in 0..7 {
            let mut bad = basis_set.clone();
            match case {
                0 => bad.shells.clear(),
                1 => bad.shells[0].l = u32::MAX,
                2 => bad.shells[0].exponents.clear(),
                3 => bad.shells[0].coefficients.clear(),
                4 => bad.shells[0].exponents[0] = -1.,
                5 => bad.shells[0].coefficients[0] = f64::NAN,
                _ => bad.shells[0].center.x = f64::INFINITY,
            }
            assert_eq!(
                Gaussian::new(&ctx, &bad).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        let g = Gaussian::new(&ctx, &basis_set).unwrap();
        assert_eq!(
            g.evaluate_point(&ctx, [Length::bohr(0.); 3], &mut [], None)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let mut values = vec![0.; g.dimension()];
        assert_eq!(
            g.evaluate_point(&ctx, [Length::bohr(0.); 3], &mut values, Some(&mut []))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            g.evaluate_point(&ctx, [Length::bohr(f64::NAN); 3], &mut values, None)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            Gaussian::new(&ctx, &basis_set).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(g.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
    }

    #[test]
    fn gaussian_tables_and_identity_are_bitwise_repeatable_across_thread_counts() {
        let ctx = Ctx::new();
        let basis_set = mixed();
        let g = Gaussian::new(&ctx, &basis_set).unwrap();
        let points: Vec<_> = (0..517)
            .map(|i| Point::bohr(f64::from(i) / 700., -0.21, 0.37))
            .collect();
        let bits = |v: basis::BasisValues| {
            v.values
                .into_iter()
                .chain(v.gradients.unwrap())
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        let reference = bits(basis::evaluate(&ctx, &g, &points, true).unwrap());
        let hash = g.content_hash(&ctx).unwrap();
        for threads in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                assert_eq!(
                    bits(basis::evaluate(&ctx, &g, &points, true).unwrap()),
                    reference
                );
                assert_eq!(g.content_hash(&ctx).unwrap(), hash);
            });
        }
    }
}
