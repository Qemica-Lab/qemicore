//! Shared fixtures for the supplied-interaction tests.
#![allow(dead_code)]

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use qemicore_scf::provider::{Capabilities, Exchange, Interaction};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{SpinPair, TwoElectron};

pub(crate) fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(s, r)| Atom::new(s, Point::angstrom(r[0], r[1], r[2])).expect("atom"))
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

pub(crate) const WATER: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.0]),
    ("H", [0.0, 0.757, 0.587]),
    ("H", [0.0, -0.757, 0.587]),
];

pub(crate) fn water(charge: i32, multiplicity: u32) -> Molecule {
    molecule(&WATER, charge, multiplicity)
}

/// The native dense integrals, as the native preparation builds them: in the
/// engine's packed storage, which is what a `FockBuild::Dense` run contracts.
pub(crate) fn dense(basis: &BasisSet) -> Repulsion {
    Repulsion::Packed(
        MdEngine::new()
            .eri_packed(&Ctx::new(), basis, Screening::default(), Derivative::Value)
            .expect("integrals")
            .expect("the native engine has packed storage"),
    )
}

/// A provider that is the native kernel, with every capability.
pub(crate) fn native<'a>(provider: &'a Repulsion, identity: &'a str) -> Interaction<'a> {
    Interaction {
        provider,
        identity,
        capabilities: Capabilities {
            exchange: Exchange::Bare,
            response: true,
            native_kernel: true,
        },
        workspace_bytes: 0,
    }
}

/// A provider that states nothing beyond how its exchange is scaled.
pub(crate) fn opaque<'a>(
    provider: &'a dyn TwoElectron<Value = f64>,
    identity: &'a str,
    exchange: Exchange,
) -> Interaction<'a> {
    Interaction {
        provider,
        identity,
        capabilities: Capabilities {
            exchange,
            response: false,
            native_kernel: false,
        },
        workspace_bytes: 0,
    }
}

/// `T + V`.
pub(crate) fn core_hamiltonian(mol: &Molecule, basis: &BasisSet) -> Matrix<f64> {
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&Ctx::new(), mol, basis, operator, Derivative::Value)
            .expect("one-electron")
    };
    one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core")
}

/// The closed-shell energy of a spin-summed density with exchange fraction
/// `fraction`, from four-index sums over the dense array: nothing of the
/// driver's assembly is reused.
pub(crate) fn closed_shell_energy(
    mol: &Molecule,
    basis: &BasisSet,
    eri: &[f64],
    p: &Matrix<f64>,
    fraction: f64,
) -> f64 {
    let n = basis.n_functions();
    let h = core_hamiltonian(mol, basis);
    let mut energy = mol.nuclear_repulsion().expect("repulsion");
    for a in 0..n {
        for b in 0..n {
            energy += p.get(a, b) * h.get(a, b);
            for c in 0..n {
                for d in 0..n {
                    energy += (0.5 * p.get(a, b) * p.get(c, d)
                        - 0.25 * fraction * p.get(a, c) * p.get(b, d))
                        * eri[((a * n + b) * n + c) * n + d];
                }
            }
        }
    }
    energy
}

/// The same for spin densities: Coulomb sees the total, exchange each spin.
pub(crate) fn open_shell_energy(
    mol: &Molecule,
    basis: &BasisSet,
    eri: &[f64],
    spins: [&Matrix<f64>; 2],
    fraction: f64,
) -> f64 {
    let n = basis.n_functions();
    let h = core_hamiltonian(mol, basis);
    let total = spins[0].axpy(1.0, spins[1]).expect("total");
    let mut energy = mol.nuclear_repulsion().expect("repulsion");
    for a in 0..n {
        for b in 0..n {
            energy += total.get(a, b) * h.get(a, b);
            for c in 0..n {
                for d in 0..n {
                    let exchange = spins[0].get(a, c) * spins[0].get(b, d)
                        + spins[1].get(a, c) * spins[1].get(b, d);
                    energy += 0.5
                        * (total.get(a, b) * total.get(c, d) - fraction * exchange)
                        * eri[((a * n + b) * n + c) * n + d];
                }
            }
        }
    }
    energy
}

/// A term with no potential and no energy that asks for a fraction of exact
/// exchange: the energy functional `h + J − fraction·K` and nothing else.
pub(crate) struct Fraction(pub(crate) f64);

impl FockContribution for Fraction {
    fn name(&self) -> &'static str {
        "test-exchange-fraction"
    }
    fn exact_exchange(&self) -> f64 {
        self.0
    }
    fn evaluate(&self, _ctx: &Ctx, _density: &Density<'_>) -> Result<Evaluated> {
        Ok(Evaluated {
            energy: 0.0,
            fock: None,
        })
    }
}

/// A density functional simple enough to differentiate by hand,
/// `E = ½ λ (tr P S)²`, `V = λ (tr P S) S`, beside a fraction of exchange.
pub(crate) struct Quadratic {
    pub(crate) overlap: Matrix<f64>,
    pub(crate) strength: f64,
    pub(crate) fraction: f64,
}

impl FockContribution for Quadratic {
    fn name(&self) -> &'static str {
        "test-quadratic"
    }
    fn exact_exchange(&self) -> f64 {
        self.fraction
    }
    fn evaluate(&self, _ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        let total = density.total()?;
        let mut electrons = 0.0;
        for (p, s) in total.as_slice().iter().zip(self.overlap.as_slice()) {
            electrons += p * s;
        }
        let scale = self.strength * electrons;
        let potential = Matrix::from_col_major(
            self.overlap.rows(),
            self.overlap.cols(),
            self.overlap.as_slice().iter().map(|s| scale * s).collect(),
        )?;
        Ok(Evaluated {
            energy: 0.5 * self.strength * electrons * electrons,
            fock: Some(Contribution::Restricted(potential)),
        })
    }
}

/// The native integrals with the exchange weight already inside: what a
/// range-separated provider looks like to the driver.
pub(crate) struct Weighted<'a> {
    pub(crate) inner: &'a Repulsion,
    pub(crate) weight: f64,
}

impl Weighted<'_> {
    fn scale(&self, k: &Matrix<f64>) -> Result<Matrix<f64>> {
        Matrix::from_col_major(
            k.rows(),
            k.cols(),
            k.as_slice().iter().map(|v| self.weight * v).collect(),
        )
    }
}

impl TwoElectron for Weighted<'_> {
    type Value = f64;

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, density)?;
        j.axpy(-0.5, &k)
    }
    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        TwoElectron::build_j(self.inner, ctx, density)
    }
    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let (j, k) = TwoElectron::build_jk(self.inner, ctx, density)?;
        Ok((j, self.scale(&k)?))
    }
    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        let (ja, ka, jb, kb) = TwoElectron::build_jk_pair(self.inner, ctx, alpha, beta)?;
        Ok((ja, self.scale(&ka)?, jb, self.scale(&kb)?))
    }
    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.scale(&TwoElectron::build_exchange_general(
            self.inner, ctx, density,
        )?)
    }
}
