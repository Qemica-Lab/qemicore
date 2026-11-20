//! Native integer-ion ROHF references and analytic spherical density averages.
use super::{invalid, numeric, rounded};
use qemicore_basis::{
    BasisSet, Shell, ordering::cartesian_components, shell::double_factorial_odd,
};
use qemicore_common::{Result, ctx::Ctx, schema::hirshfeld_i::IonicReference};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::{driver::ScfSettings, guess::InitialGuess, rhf, rohf};
use qemicore_tensor::{dense::Matrix, dual::Real, workspace::Reservation};

pub(super) const MAX_FUNCTIONS: usize = 128;

pub(super) struct Reference {
    basis: BasisSet,
    angular: Matrix<f64>,
    pub metadata: IonicReference,
}

pub(super) fn workspace_bytes(ctx: &Ctx, basis: &BasisSet) -> Result<u64> {
    ctx.check_cancelled()?;
    let n = basis.n_functions();
    if n == 0 || n > MAX_FUNCTIONS {
        return Err(invalid("atomic references require 1..128 basis functions"));
    }
    numerical_bytes(
        n,
        // The kernels of the running pool, not every quartet's at once: the
        // all-quartet ceiling overstates an atom's dense build by orders of
        // magnitude in a quadruple-zeta basis.
        MdEngine::eri_dense_execution_bytes(ctx, basis)?,
        MdEngine::core_one_electron_workspace_bytes(ctx, basis, 1)?,
    )
}

fn numerical_bytes(n: usize, eri: u64, core: u64) -> Result<u64> {
    // Inventory in full n*n f64 matrices, above native provider peaks:
    // 96: SCF/guesses/DIIS (including its ninth transient Fock/error pair);
    // 96: second-order frames, ROHF embeddings, response products and dense
    //     Fock flat densities/all parallel rows/returned matrices;
    // 128: <=24 Davidson basis vectors plus products (each Rotation <=2*n*n),
    //      diagonal/Ritz/residual/correction and orthogonalization temporaries;
    // 32: Newton vectors, including its final Hessian call with loop state live;
    // 64: eigensolvers, exponential rotations and angular-average transforms;
    // 96: soft-coordinate records/stable-sort/seed candidates and capacity slack.
    // Stability classes run sequentially; even summing their worst live branch
    // with Newton is conservative. Dense Incremental retains no extra history.
    // 1024*n and a fixed MiB cover vector/row/descriptors, the <=24 dimensional
    // projected solve and small bookkeeping. These are logical buffer bounds,
    // not allocator/RSS bounds. Input basis preparation/storage is additional.
    let bytes = n
        .checked_mul(n)
        .and_then(|v| v.checked_mul(512 * 8))
        .and_then(|v| v.checked_add(n.checked_mul(1024)?))
        .and_then(|v| v.checked_add(1 << 20))
        .and_then(|v| u64::try_from(v).ok())
        .and_then(|v| v.checked_add(eri))
        .and_then(|v| v.checked_add(core))
        .and_then(|v| usize::try_from(v).ok());
    rounded(bytes)
}

/// Actual immutable ionic input; preparation performs no integral or SCF work.
/// Basis parsing and retained plan storage need a separate whole-workflow owner.
#[derive(Debug)]
pub(super) struct Plan {
    mol: Molecule,
    basis: BasisSet,
    z: u32,
    electrons: u32,
    bytes: u64,
}

impl Plan {
    pub(super) fn basis(&self) -> &BasisSet {
        &self.basis
    }

    pub(super) fn workspace_bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn new(ctx: &Ctx, z: u32, electrons: u32, basis_name: &str) -> Result<Self> {
        ctx.check_cancelled()?;
        let multiplicity = multiplicity(electrons)?;
        let charge = i32::try_from(z).map_err(|_| invalid("nuclear charge overflow"))?
            - i32::try_from(electrons).map_err(|_| invalid("electron count overflow"))?;
        let mol = Molecule::new(
            vec![Atom::new(
                qemicore_mol::element::symbol(z)?,
                Point::bohr(0.0, 0.0, 0.0),
            )?],
            charge,
            multiplicity,
        )?;
        let basis = BasisSet::build(basis_name, &mol)?;
        let bytes = workspace_bytes(ctx, &basis)?;
        ctx.check_cancelled()?;
        Ok(Self {
            mol,
            basis,
            z,
            electrons,
            bytes,
        })
    }

    pub(super) fn run(self, ctx: &Ctx) -> Result<Reference> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, self.bytes)?;
        let work = ctx.child("hirshfeld-i/ion").with_memory_limit(self.bytes);
        let stage = work.stage("evaluate");
        stage.ctx().check_cancelled()?;
        produce(stage.ctx(), &self.mol, self.basis, self.z, self.electrons)
    }
}

#[cfg(test)]
pub(super) fn build(ctx: &Ctx, z: u32, electrons: u32, basis_name: &str) -> Result<Reference> {
    Plan::new(ctx, z, electrons, basis_name)?.run(ctx)
}

fn settings() -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        max_iterations: 256,
        guess: InitialGuess::Core,
        ..ScfSettings::default()
    }
}

fn produce(
    ctx: &Ctx,
    mol: &Molecule,
    basis: BasisSet,
    z: u32,
    electrons: u32,
) -> Result<Reference> {
    let n = basis.n_functions();
    let multiplicity = multiplicity(electrons)?;
    let engine = MdEngine::new();
    let settings = settings();
    let (density, energy, iterations, residual) = if electrons == 0 {
        (Matrix::square(n), 0.0, 0, None)
    } else if multiplicity == 1 {
        let result = rhf::run(ctx, mol, &basis, &engine, settings)?;
        (
            result.density,
            result.energy_total,
            result.iterations,
            Some(result.residual),
        )
    } else {
        let result = rohf::run(ctx, mol, &basis, &engine, settings)?;
        (
            result.density_total()?,
            result.energy_total,
            result.iterations,
            Some(result.residual),
        )
    };
    let overlap = engine.one_electron(
        ctx,
        mol,
        &basis,
        OneElectronOperator::Overlap,
        Derivative::Value,
    )?;
    let mut count = 0.0;
    for i in 0..n {
        for j in 0..n {
            count += density.get(i, j) * overlap.get(j, i);
        }
    }
    if !count.is_finite()
        || (count - f64::from(electrons)).abs() > 1e-7 * f64::from(electrons).max(1.0)
    {
        return Err(numeric(
            "ionic density does not retain the requested electron count",
        ));
    }
    let angular = average(ctx, &basis, &density)?;
    Ok(Reference {
        basis,
        angular,
        metadata: IonicReference {
            z,
            electrons,
            multiplicity,
            energy_hartree: energy,
            iterations,
            residual,
            density_electrons: count,
        },
    })
}

/// The last electron count of the ionic reference sequence: krypton's.
pub(super) const MAX_ELECTRONS: u32 = 36;

// Explicit Aufbau/Hund occupations 1s 2s 2p 3s 3p 4s 3d 4p, through 36
// electrons. This is not a search over atomic terms or a free-anion binding
// certificate. From 21 electrons it is 4s² 3dⁿ high spin, which is the
// NIST ground multiplicity of every neutral 3d atom except chromium
// (3d⁵ 4s¹, a septet, where this gives a quintet); copper's 3d¹⁰ 4s¹ and
// this rule's 4s² 3d⁹ are both doublets. Ions take the same count whatever
// their charge, so a reference is the high-spin state of its electron count,
// not a claimed ionic ground term.
pub(super) fn multiplicity(mut electrons: u32) -> Result<u32> {
    if electrons > MAX_ELECTRONS {
        return Err(invalid("ionic reference sequence ends at 36 electrons"));
    }
    let mut unpaired = 0;
    for degeneracy in [1, 1, 3, 1, 3, 1, 5, 3] {
        let taken = electrons.min(2 * degeneracy);
        unpaired += taken.min(2 * degeneracy - taken);
        electrons -= taken;
    }
    Ok(unpaired + 1)
}

// <x^i y^j z^k> on the unit sphere. Radial powers and contractions are
// handled separately; pure/Cartesian normalization follows basis_eval exactly.
fn moment(i: u32, j: u32, k: u32) -> f64 {
    if !i.is_multiple_of(2) || !j.is_multiple_of(2) || !k.is_multiple_of(2) {
        return 0.0;
    }
    double_factorial_odd(i / 2) * double_factorial_odd(j / 2) * double_factorial_odd(k / 2)
        / double_factorial_odd((i + j + k) / 2 + 1)
}

fn average(ctx: &Ctx, basis: &BasisSet, density: &Matrix<f64>) -> Result<Matrix<f64>> {
    let offsets = basis.shell_offsets();
    let mut out = Matrix::square(basis.shells.len());
    for (a, left) in basis.shells.iter().enumerate() {
        for (b, right) in basis.shells.iter().enumerate() {
            ctx.check_cancelled()?;
            if !(left.l + right.l).is_multiple_of(2) {
                continue;
            }
            let left_components = cartesian_components(left.l);
            let right_components = cartesian_components(right.l);
            let lt = left.transform();
            let rt = right.transform();
            let mut value = 0.0;
            for mu in 0..left.size() {
                for nu in 0..right.size() {
                    let mut angular = 0.0;
                    for (i, &(ix, iy, iz)) in left_components.iter().enumerate() {
                        for (j, &(jx, jy, jz)) in right_components.iter().enumerate() {
                            angular += lt[i * left.size() + mu]
                                * rt[j * right.size() + nu]
                                * left.component_norm(ix, iy, iz)
                                * right.component_norm(jx, jy, jz)
                                * moment(ix + jx, iy + jy, iz + jz);
                        }
                    }
                    value += density.get(offsets[a] + mu, offsets[b] + nu) * angular;
                }
            }
            out.set(a, b, value);
        }
    }
    if !out.all_finite() {
        return Err(numeric("nonfinite spherical density coefficients"));
    }
    Ok(out)
}

impl Reference {
    pub(super) fn samples(
        &self,
        ctx: &Ctx,
        squared_distances: &[f64],
        output: &mut [f64],
    ) -> Result<()> {
        if squared_distances.len() != output.len() {
            return Err(invalid("radial output dimension mismatch"));
        }
        let mut scratch = vec![0.0; self.basis.shells.len()];
        for (i, (&r2, value)) in squared_distances.iter().zip(output).enumerate() {
            if i % 256 == 0 {
                ctx.check_cancelled()?;
            }
            if !r2.is_finite() || r2 < 0.0 {
                return Err(invalid("radial distances must be finite and nonnegative"));
            }
            *value = self.sample(r2, &mut scratch);
            if !value.is_finite() || *value < 0.0 {
                return Err(numeric("spherical density is nonfinite or negative"));
            }
        }
        Ok(())
    }

    fn sample<T: Real>(&self, r2: T, scratch: &mut [T]) -> T {
        for (value, shell) in scratch.iter_mut().zip(&self.basis.shells) {
            *value = radial(shell, r2);
        }
        let mut sum = T::from_f64(0.0);
        for (a, left) in self.basis.shells.iter().enumerate() {
            for (b, right) in self.basis.shells.iter().enumerate() {
                let power = left.l + right.l;
                if !power.is_multiple_of(2) {
                    continue;
                }
                sum += T::from_f64(self.angular.get(a, b))
                    * scratch[a]
                    * scratch[b]
                    * r2.powi(
                        i32::try_from(power / 2).expect("validated Gaussian angular momentum"),
                    );
            }
        }
        sum
    }
}

fn radial<T: Real>(shell: &Shell, r2: T) -> T {
    let mut sum = T::from_f64(0.0);
    for (&exponent, &coefficient) in shell.exponents.iter().zip(&shell.coefficients) {
        sum += T::from_f64(coefficient) * (-T::from_f64(exponent) * r2).exp();
    }
    sum
}

#[cfg(test)]
mod tests;
