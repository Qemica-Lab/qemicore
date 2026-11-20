//! Native geometry perturbations with fixed contractions and nuclear radii.
use super::super::{
    MolecularHamiltonian, NuclearModel, congruence, gaussian_nuclear_integrals, integrals, invalid,
    numeric, point_nuclear_integrals,
};
use super::{OUTPUT_BYTES, Reference};
use crate::backend::native::mcmurchie_davidson as md;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{
    basis::SampleScalar,
    dense::Matrix,
    dual::{Dual, Real},
    workspace::Reservation,
};

mod mixed;
mod position;
pub use mixed::{MOLECULAR_MIXED_BYTES, MolecularMixed};
pub use position::{MolecularPosition, POSITION_DIRECTION_BYTES};

/// Peak preparation, excluding the caller's live molecular Hamiltonian.
pub const MOLECULAR_PREPARE_BYTES: u64 = super::PREPARE_BYTES + (1 << 20);
/// Per-direction peak, excluding the 9 MiB reference and caller's Hamiltonian.
pub const MOLECULAR_DIRECTION_BYTES: u64 = super::DIRECTION_BYTES + (5 << 20);

/// Reusable geometry response tied immutably to one molecule and Hamiltonian.
#[derive(Debug)]
pub struct Molecular<'a, 'h, 'ctx> {
    mol: &'a Molecule,
    h: &'a MolecularHamiltonian<'h>,
    reference: Reference<'ctx>,
}

/// Recontracted molecular values and first nuclear-direction derivatives.
#[derive(Debug)]
pub struct MolecularDirection<'ctx> {
    /// Original contracted scalar two-component core, including full response.
    pub hcore: Matrix<Dual>,
    /// Original contracted overlap and Pulay metric derivative.
    pub overlap: Matrix<Dual>,
    /// Physical nuclear pair energy and derivative; excludes self energies.
    pub nuclear: Dual,
    /// Derivative of the primitive large-component lift into contracted AOs.
    pub large_component: Matrix<f64>,
    /// Derivative of the primitive small-RKB coefficient lift.
    pub small_component: Matrix<f64>,
    /// Differentiated primitive metric residual, not a physical error bar.
    pub metric_residual: f64,
    _memory: Reservation<'ctx>,
}

impl<'a, 'h, 'ctx> Molecular<'a, 'h, 'ctx> {
    /// Prepare geometry response of the supplied native molecular Hamiltonian.
    ///
    /// Reassembles the primitive integrals once and verifies the supplied core,
    /// overlap and component lifts. Exponents, contractions, primitive sharing,
    /// AO order and Gaussian RMS radii are held fixed under displacements.
    ///
    /// # Errors
    /// Inherits the 128-AO native Cartesian/pure s/p/d domain, numerical guards,
    /// cancellation and memory admission. Refuses inconsistent public Hamiltonian
    /// fields or a molecule different from the one that generated the reference.
    pub fn new(ctx: &'ctx Ctx, mol: &'a Molecule, h: &'a MolecularHamiltonian<'h>) -> Result<Self> {
        ctx.check_cancelled()?;
        integrals::validate(mol, h.expansion.basis())?;
        ctx.memory().check(MOLECULAR_PREPARE_BYTES)?;
        let integrals = match &h.nuclear_model {
            NuclearModel::Point => point_nuclear_integrals(ctx, mol, h.expansion.basis())?,
            NuclearModel::Gaussian(nuclei) => {
                gaussian_nuclear_integrals(ctx, mol, h.expansion.basis(), nuclei)?
            }
        };
        let reference = Reference::new(
            ctx,
            &integrals.overlap,
            &integrals.kinetic,
            &integrals.potential,
            &integrals.momentum_potential,
        )?;
        let primitive = reference.hamiltonian();
        let c = h.expansion.transformation();
        for (given, rebuilt) in [
            (&h.primitive.overlap, integrals.overlap.clone()),
            (&h.primitive.hcore, primitive.hcore.clone()),
            (&h.overlap, congruence(c, &integrals.overlap)?),
            (&h.hcore, congruence(c, &primitive.hcore)?),
            (&h.large_component, primitive.renormalization.matmul(c)?),
            (
                &h.small_component,
                primitive
                    .decoupling
                    .matmul(&primitive.renormalization)?
                    .matmul(c)?,
            ),
        ] {
            if given.rows() != rebuilt.rows()
                || given.cols() != rebuilt.cols()
                || !given.all_finite()
                || given.axpy(-1., &rebuilt)?.max_abs() > 1e-10 * rebuilt.max_abs().max(1.)
            {
                return Err(invalid(
                    "molecular response requires the matching unmodified native Hamiltonian",
                ));
            }
        }
        ctx.check_cancelled()?;
        Ok(Self { mol, h, reference })
    }

    /// Differentiate along one dimensionless Cartesian seed per atom (Ha/Bohr).
    /// No displaced geometry, SCF solve or ordinary-gradient fallback is used.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite seeds or arithmetic, unresolved matrix
    /// response, cancellation and insufficient workspace. Retains 1 MiB.
    pub fn directional<'out>(
        &self,
        ctx: &'out Ctx,
        direction: &[[f64; 3]],
    ) -> Result<MolecularDirection<'out>> {
        ctx.check_cancelled()?;
        if direction.len() != self.mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid(
                "molecular X2C response needs one finite Cartesian seed per atom",
            ));
        }
        ctx.memory().check(MOLECULAR_DIRECTION_BYTES)?;
        let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
        let _assembly = Reservation::new(ctx, 4 << 20)?;
        let positions: Vec<_> = self
            .mol
            .atoms
            .iter()
            .zip(direction)
            .map(|(atom, seed)| {
                let p = [atom.position.x, atom.position.y, atom.position.z];
                std::array::from_fn(|d| Dual {
                    value: p[d],
                    derivative: seed[d],
                })
            })
            .collect();
        let matrices = assemble(
            ctx,
            self.mol,
            self.h.expansion.basis(),
            &self.h.nuclear_model,
            &positions,
        )?;
        let derivatives = matrices.each_ref().map(|m| {
            let mut out = Matrix::square(m.rows());
            for i in 0..m.rows() {
                for j in 0..m.cols() {
                    out.set(i, j, m.get(i, j).derivative);
                }
            }
            out
        });
        let got = self.reference.directional(
            ctx,
            &derivatives[0],
            &derivatives[1],
            &derivatives[2],
            &derivatives[3],
        )?;
        let c = self.h.expansion.transformation();
        let dh = congruence(c, &got.hcore)?;
        let ds = congruence(c, &got.overlap)?;
        let hcore = combine(&self.h.hcore, &dh);
        let overlap = combine(&self.h.overlap, &ds);
        let nuclear = match &self.h.nuclear_model {
            NuclearModel::Gaussian(model) => model.repulsion_at(ctx, self.mol, &positions)?,
            NuclearModel::Point => point_repulsion(self.mol, &positions),
        };
        if !nuclear.value.is_finite() || !nuclear.derivative.is_finite() {
            return Err(numeric("nonfinite nuclear pair response"));
        }
        let large_component = got.large_component.matmul(c)?;
        let small_component = got.small_component.matmul(c)?;
        if [&large_component, &small_component, &dh, &ds]
            .iter()
            .any(|m| !m.all_finite())
        {
            return Err(numeric("nonfinite recontracted X2C response"));
        }
        ctx.check_cancelled()?;
        Ok(MolecularDirection {
            hcore,
            overlap,
            nuclear,
            large_component,
            small_component,
            metric_residual: got.metric_residual,
            _memory: memory,
        })
    }
}

fn combine(value: &Matrix<f64>, derivative: &Matrix<f64>) -> Matrix<Dual> {
    let mut out = Matrix::square(value.rows());
    for i in 0..value.rows() {
        for j in 0..value.cols() {
            out.set(
                i,
                j,
                Dual {
                    value: value.get(i, j),
                    derivative: derivative.get(i, j),
                },
            );
        }
    }
    out
}

fn point_repulsion<R: Real>(mol: &Molecule, positions: &[[R; 3]]) -> R {
    let mut value = R::ZERO;
    for (i, a) in mol.atoms.iter().enumerate() {
        for (j, b) in mol.atoms[..i].iter().enumerate() {
            let mut r2 = R::ZERO;
            for (&a, &b) in positions[i].iter().zip(&positions[j]) {
                r2 += (a - b).powi(2);
            }
            value += R::from_f64(f64::from(a.z) * f64::from(b.z)) / r2.sqrt();
        }
    }
    value
}

// The point-nucleus attraction kernel has no error channel, so a scalar nested
// deeper than the Boys ladder is certified to is refused before any integral.
fn assemble<R: Real + SampleScalar>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &NuclearModel,
    positions: &[[R; 3]],
) -> Result<[Matrix<R>; 4]> {
    crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
    let n = basis.n_functions();
    let mut matrices = std::array::from_fn(|_| Matrix::square(n));
    let offsets = basis.shell_offsets();
    let nuclei: Vec<_> = mol
        .atoms
        .iter()
        .zip(positions)
        .map(|(a, &p)| (f64::from(a.z), p))
        .collect();
    let gaussian: Vec<_> = match model {
        NuclearModel::Point => Vec::new(),
        NuclearModel::Gaussian(g) => nuclei
            .iter()
            .zip(g.exponents())
            .map(|(&(z, p), &exponent)| (z, p, exponent))
            .collect(),
    };
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells[..=i].iter().enumerate() {
            ctx.check_cancelled()?;
            let ai = positions[si.atom];
            let bj = positions[sj.atom];
            let (s, t) = md::overlap_kinetic_at(si, sj, ai, bj);
            let (v, w) = match model {
                NuclearModel::Point => (
                    md::nuclear_at(si, sj, ai, bj, &nuclei),
                    md::momentum_potential_at(ctx, si, sj, ai, bj, &nuclei)?,
                ),
                NuclearModel::Gaussian(_) => {
                    md::gaussian_nuclear_at(ctx, si, sj, ai, bj, &gaussian)?
                }
            };
            for (matrix, block) in matrices.iter_mut().zip([s, t, v, w]) {
                for mu in 0..si.size() {
                    for nu in 0..sj.size() {
                        let value = block[mu * sj.size() + nu];
                        if !value.is_finite() {
                            return Err(numeric("nonfinite nuclear integral response"));
                        }
                        matrix.set(offsets[i] + mu, offsets[j] + nu, value);
                        matrix.set(offsets[j] + nu, offsets[i] + mu, value);
                    }
                }
            }
        }
    }
    Ok(matrices)
}

#[cfg(test)]
mod tests;
