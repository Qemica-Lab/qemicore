//! The continuum's response on a cavity, solved for one solute potential at a
//! time, with the intermediate vectors the derivative and post-processing
//! modules need.
//!
//! # Why a second solver
//!
//! [`crate::cpcm::Cpcm`] and [`crate::smd::Smd`] are Fock contributions: they
//! are built once per geometry and asked for charges every SCF iteration, so
//! they keep exactly what that needs and nothing more. The work that happens
//! *after* an SCF — radius and dielectric sensitivities
//! ([`crate::sensitivity`]), the ideal-conductor surface and its export
//! ([`crate::conductor`]), the outlying-charge correction
//! ([`crate::outlying`]) — needs the potential split into its nuclear and
//! electronic parts, its gradient at each element, and for IEF-PCM the
//! solutions of the *transposed* system. Those are cheap to form once and
//! wasteful to keep for the SCF, so they live here, on a solver that is
//! built for one density and dropped.
//!
//! # The equations solved
//!
//! For the conductor-like models (C-PCM and COSMO,
//! [`Response::Conductor`]), with `S` the surface Coulomb matrix of
//! [`crate::cpcm::coulomb_matrix`]:
//!
//! ```text
//! s = S⁻¹ V      q = −f(ε) s      E = ½ qᵀV
//! ```
//!
//! For isotropic IEF-PCM ([`Response::Ief`]), with `Y = c(ε) I − DA`,
//! `X = 2π I − DA`, `c(ε) = 2π(ε+1)/(ε−1)` and `DA` the double-layer matrix
//! of [`crate::ief`]:
//!
//! ```text
//! s = S⁻¹ V     g = Y⁻¹ X V     q_ns = −S⁻¹ g     t = Y⁻ᵀ s
//! E = ½ Vᵀ q_ns                  q = ½(q_ns − Xᵀ t)
//! ```
//!
//! `q_ns = Q V` with the unsymmetrised response `Q = −S⁻¹Y⁻¹X`, and
//! `−Xᵀ t = Qᵀ V`, so `q` is `½(Q + Qᵀ) V`: the same charges
//! [`crate::ief::IefField`] returns from its explicitly symmetrised matrix,
//! formed here without the `K` right-hand sides that matrix costs. The energy
//! depends only on the symmetric part, so both routes give one energy, and a
//! test holds them equal.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::site_potential::{self, Kernel};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use std::f64::consts::PI;

use crate::cavity::Cavity;
use crate::cpcm::{Screening, SoluteCharge, coulomb_matrix, validate_solute};
use crate::ief;
use crate::linear::{Cholesky, Lu};
use crate::potential::{Held, bytes_of};

/// Which continuum responds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Response {
    /// A scaled conductor: C-PCM or COSMO at dielectric constant `epsilon`.
    Conductor {
        /// The scaling function.
        screening: Screening,
        /// Static dielectric constant, at least 1.
        epsilon: f64,
    },
    /// Isotropic IEF-PCM at dielectric constant `epsilon`, above 1.
    Ief {
        /// Static dielectric constant, above 1.
        epsilon: f64,
    },
}

impl Response {
    /// The dielectric constant.
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        match self {
            Self::Conductor { epsilon, .. } | Self::Ief { epsilon } => *epsilon,
        }
    }

    /// Name recorded in provenance: `cpcm`, `cosmo` or `iefpcm`.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Conductor { screening, .. } => screening.name(),
            Self::Ief { .. } => "iefpcm",
        }
    }

    /// The fraction of a solute charge wholly inside the cavity that the
    /// surface carries with the opposite sign: `f(ε)` for the conductor-like
    /// models, and `(ε − 1)/ε` for IEF-PCM, whose monopole response is
    /// Born's (see [`crate::ief`]).
    ///
    /// # Errors
    /// As [`Screening::factor`].
    pub fn monopole_factor(&self) -> Result<f64> {
        match self {
            Self::Conductor { screening, epsilon } => screening.factor(*epsilon),
            Self::Ief { epsilon } => Screening::Cpcm.factor(*epsilon),
        }
    }

    fn validate(&self) -> Result<()> {
        self.monopole_factor()?;
        if let Self::Ief { epsilon } = self
            && *epsilon <= 1.0
        {
            return Err(QError::InvalidInput {
                field: "solvent.epsilon".into(),
                message: "the IEF-PCM post-processing solver needs a dielectric constant above \
                          1; at exactly 1 there is no continuum to respond"
                    .into(),
            });
        }
        Ok(())
    }
}

/// The solute's electrostatic potential at every surface element, and its
/// gradient there, split into the nuclear and electronic parts.
///
/// Potentials are in Hartree per elementary charge, gradients in Hartree per
/// elementary charge per Bohr. The electronic part carries the electron's
/// sign: it is `−Σ_μν P_μν ⟨μ|1/|r − r_k||ν⟩`.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfacePotential {
    /// Nuclear (or classical-charge) potential, one per element.
    pub nuclear: Vec<f64>,
    /// Electronic potential, one per element; zeros for a classical solute.
    pub electronic: Vec<f64>,
    /// `∇V_nuc` at each element; empty when gradients were not asked for.
    pub nuclear_gradient: Vec<[f64; 3]>,
    /// `∇V_el` at each element; empty when gradients were not asked for.
    pub electronic_gradient: Vec<[f64; 3]>,
}

fn point_field(position: [f64; 3], centre: [f64; 3], charge: f64) -> (f64, [f64; 3]) {
    let delta = [
        position[0] - centre[0],
        position[1] - centre[1],
        position[2] - centre[2],
    ];
    let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let cube = distance * distance * distance;
    (
        charge / distance,
        [
            -charge * delta[0] / cube,
            -charge * delta[1] / cube,
            -charge * delta[2] / cube,
        ],
    )
}

impl SurfacePotential {
    /// The potential of a molecule's nuclei and electrons at the elements of
    /// `cavity`, for the total density of `density` in `basis`.
    ///
    /// With `gradients`, the field is evaluated too: one batched derivative
    /// sweep of the potential integrals over the surface
    /// ([`site_potential::gradient`] with unit weights, whose site part is
    /// `∇_r Σ_μν P_μν A_μν(r)` at each element).
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if a nucleus sits on a surface
    /// element, [`QError::Numeric`] for a density of the wrong shape, and the
    /// integral layer's refusals.
    pub fn quantum(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        density: &Density<'_>,
        cavity: &Cavity,
        gradients: bool,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let total = density.total()?;
        let positions = cavity.positions();
        let nuclei: Vec<SoluteCharge> = mol
            .atoms
            .iter()
            .map(|atom| SoluteCharge {
                position: [atom.position.x, atom.position.y, atom.position.z],
                charge: f64::from(atom.z),
            })
            .collect();
        let mut out = Self::classical_inner(positions, &nuclei, gradients)?;
        let magnitude = site_potential::potentials(ctx, basis, &total, positions, Kernel::Point)?;
        out.electronic = magnitude.iter().map(|v| -v).collect();
        if gradients {
            let ones = vec![1.0; positions.len()];
            let sweep = site_potential::gradient(
                ctx,
                basis,
                mol.len(),
                &total,
                positions,
                Kernel::Point,
                &ones,
            )?;
            out.electronic_gradient = sweep
                .sites
                .iter()
                .map(|site| [-site[0], -site[1], -site[2]])
                .collect();
        }
        Ok(out)
    }

    /// The potential of classical point charges at the elements of `cavity`,
    /// stored as the nuclear part, with its gradient.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an empty or non-finite solute or
    /// a charge on a surface element.
    pub fn classical(cavity: &Cavity, solute: &[SoluteCharge]) -> Result<Self> {
        validate_solute(solute)?;
        Self::classical_inner(cavity.positions(), solute, true)
    }

    fn classical_inner(
        positions: &[[f64; 3]],
        solute: &[SoluteCharge],
        gradients: bool,
    ) -> Result<Self> {
        let mut nuclear = Vec::with_capacity(positions.len());
        let mut nuclear_gradient = Vec::with_capacity(if gradients { positions.len() } else { 0 });
        for position in positions {
            let mut value = 0.0;
            let mut field = [0.0; 3];
            for charge in solute {
                let (v, g) = point_field(*position, charge.position, charge.charge);
                if !v.is_finite() {
                    return Err(QError::InvalidInput {
                        field: "solute".into(),
                        message: "a solute charge coincides with a surface element".into(),
                    });
                }
                value += v;
                for axis in 0..3 {
                    field[axis] += g[axis];
                }
            }
            nuclear.push(value);
            if gradients {
                nuclear_gradient.push(field);
            }
        }
        let n = positions.len();
        Ok(Self {
            nuclear,
            electronic: vec![0.0; n],
            electronic_gradient: if gradients {
                vec![[0.0; 3]; n]
            } else {
                Vec::new()
            },
            nuclear_gradient,
        })
    }

    /// Number of surface elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nuclear.len()
    }

    /// Whether there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nuclear.is_empty()
    }

    /// Whether the gradient was evaluated.
    #[must_use]
    pub fn has_gradient(&self) -> bool {
        self.nuclear_gradient.len() == self.nuclear.len()
            && self.electronic_gradient.len() == self.nuclear.len()
    }

    /// The total potential `V = V_nuc + V_el`.
    #[must_use]
    pub fn total(&self) -> Vec<f64> {
        self.nuclear
            .iter()
            .zip(&self.electronic)
            .map(|(n, e)| n + e)
            .collect()
    }

    /// The total gradient `∇V`; empty when gradients were not asked for.
    #[must_use]
    pub fn total_gradient(&self) -> Vec<[f64; 3]> {
        self.nuclear_gradient
            .iter()
            .zip(&self.electronic_gradient)
            .map(|(n, e)| [n[0] + e[0], n[1] + e[1], n[2] + e[2]])
            .collect()
    }
}

/// The IEF-PCM factors kept for the post-processing solves.
#[derive(Debug)]
pub(crate) struct IefParts {
    /// `DA`, row-major, diagonal from the row-sum identity.
    pub(crate) layer: Vec<f64>,
    /// `Y = c I − DA`.
    pub(crate) forward: Lu,
    /// `Yᵀ`.
    pub(crate) adjoint: Lu,
}

/// A factorised continuum on one cavity.
#[derive(Debug)]
pub struct SurfaceSolver {
    pub(crate) cavity: Cavity,
    pub(crate) response: Response,
    pub(crate) coulomb: Cholesky,
    pub(crate) ief: Option<IefParts>,
    /// `f(ε)` for a conductor-like model, `(ε − 1)/ε` for IEF-PCM.
    pub(crate) monopole: f64,
    _held: Held,
}

/// One solve: the charges, the energy and the intermediate vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// The potential solved for.
    pub potential: Vec<f64>,
    /// Surface charges `∂E/∂V`: the symmetric response's.
    pub charges: Vec<f64>,
    /// Reaction-field energy `½ Vᵀ Q V`, Hartree.
    pub energy: f64,
    /// `S⁻¹ V`.
    pub(crate) coulomb_solve: Vec<f64>,
    /// IEF-PCM only: `g = Y⁻¹ X V`, `q_ns = −S⁻¹ g` and `t = Y⁻ᵀ S⁻¹ V`.
    pub(crate) ief: Option<IefSolution>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct IefSolution {
    pub(crate) forward: Vec<f64>,
    pub(crate) unsymmetric: Vec<f64>,
    pub(crate) adjoint: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl SurfaceSolver {
    /// Factorise the continuum `response` on `cavity`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an inadmissible dielectric
    /// constant (IEF-PCM needs one above 1); [`QError::Unsupported`] for an
    /// IEF-PCM surface above [`ief::MAX_ELEMENTS`]; [`QError::MemoryExceeded`]
    /// if the matrices do not fit the budget; [`QError::Numeric`] if a
    /// factorisation fails; [`QError::Cancelled`] on cancellation.
    pub fn new(ctx: &Ctx, cavity: Cavity, response: Response) -> Result<Self> {
        ctx.check_cancelled()?;
        response.validate()?;
        let monopole = response.monopole_factor()?;
        let n = cavity.len();
        match response {
            Response::Conductor { .. } => {
                let held = Held::new(ctx, bytes_of(n, n)?)?;
                let coulomb = Cholesky::factor(ctx, coulomb_matrix(ctx, &cavity)?, n)?;
                Ok(Self {
                    cavity,
                    response,
                    coulomb,
                    ief: None,
                    monopole,
                    _held: held,
                })
            }
            Response::Ief { epsilon } => {
                if n > ief::MAX_ELEMENTS {
                    return Err(QError::Unsupported {
                        what: format!(
                            "an IEF-PCM post-processing solve for {n} surface elements (at most \
                             {})",
                            ief::MAX_ELEMENTS
                        ),
                        hint: Some("lower the cavity frequency".into()),
                    });
                }
                // S, DA, Y and Yᵀ are alive together.
                let held = Held::new(ctx, bytes_of(4 * n, n)?)?;
                let coulomb = Cholesky::factor(ctx, coulomb_matrix(ctx, &cavity)?, n)?;
                let layer = ief::double_layer(ctx, &cavity)?;
                let diagonal = 2.0 * PI * (epsilon + 1.0) / (epsilon - 1.0);
                let mut system: Vec<f64> = layer.iter().map(|v| -v).collect();
                let mut transpose = vec![0.0; n * n];
                for i in 0..n {
                    system[i * n + i] += diagonal;
                }
                for i in 0..n {
                    for j in 0..n {
                        transpose[j * n + i] = system[i * n + j];
                    }
                }
                let forward = Lu::factor(ctx, system, n)?;
                let adjoint = Lu::factor(ctx, transpose, n)?;
                Ok(Self {
                    cavity,
                    response,
                    coulomb,
                    ief: Some(IefParts {
                        layer,
                        forward,
                        adjoint,
                    }),
                    monopole,
                    _held: held,
                })
            }
        }
    }

    /// The cavity.
    #[must_use]
    pub fn cavity(&self) -> &Cavity {
        &self.cavity
    }

    /// The response.
    #[must_use]
    pub fn response(&self) -> Response {
        self.response
    }

    /// The monopole factor: `f(ε)` for a conductor-like model, `(ε − 1)/ε`
    /// for IEF-PCM.
    #[must_use]
    pub fn monopole_factor(&self) -> f64 {
        self.monopole
    }

    /// Solve for one potential.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if `potential` has the wrong length or a
    /// non-finite entry.
    pub fn solve(&self, potential: &[f64]) -> Result<Solution> {
        let n = self.cavity.len();
        if potential.len() != n || potential.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "surface::solve".into(),
                message: format!(
                    "the solute potential must be {n} finite values, one per surface element"
                ),
            });
        }
        let mut s = potential.to_vec();
        self.coulomb.solve(&mut s);
        match &self.ief {
            None => {
                let charges: Vec<f64> = s.iter().map(|x| -self.monopole * x).collect();
                let energy = 0.5 * dot(&charges, potential);
                Ok(Solution {
                    potential: potential.to_vec(),
                    charges,
                    energy,
                    coulomb_solve: s,
                    ief: None,
                })
            }
            Some(parts) => {
                // g = Y⁻¹ (2π V − DA V).
                let mut forward: Vec<f64> = (0..n)
                    .map(|i| {
                        2.0 * PI * potential[i] - dot(&parts.layer[i * n..(i + 1) * n], potential)
                    })
                    .collect();
                parts.forward.solve(&mut forward);
                let mut unsymmetric = forward.clone();
                self.coulomb.solve(&mut unsymmetric);
                for value in &mut unsymmetric {
                    *value = -*value;
                }
                let mut adjoint = s.clone();
                parts.adjoint.solve(&mut adjoint);
                // Xᵀ t = 2π t − (DA)ᵀ t.
                let mut transposed = vec![0.0; n];
                for (i, row) in parts.layer.chunks_exact(n).enumerate() {
                    let weight = adjoint[i];
                    for (out, value) in transposed.iter_mut().zip(row) {
                        *out += weight * value;
                    }
                }
                let charges: Vec<f64> = (0..n)
                    .map(|i| 0.5 * (unsymmetric[i] - (2.0 * PI * adjoint[i] - transposed[i])))
                    .collect();
                let energy = 0.5 * dot(&unsymmetric, potential);
                Ok(Solution {
                    potential: potential.to_vec(),
                    charges,
                    energy,
                    coulomb_solve: s,
                    ief: Some(IefSolution {
                        forward,
                        unsymmetric,
                        adjoint,
                    }),
                })
            }
        }
    }

    /// The charges induced by `potential`, without the intermediate vectors:
    /// `∂E/∂V` of the symmetric response. Linear in `potential`.
    ///
    /// # Errors
    /// As [`Self::solve`].
    pub fn charges(&self, potential: &[f64]) -> Result<Vec<f64>> {
        Ok(self.solve(potential)?.charges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::{self, Sphere};
    use crate::cpcm::{ReactionField, classical};
    use crate::ief::IefField;

    fn three_spheres() -> Cavity {
        cavity::from_spheres(
            &Ctx::new(),
            &[
                Sphere {
                    centre: [0.0, 0.0, 0.0],
                    radius: 2.6,
                },
                Sphere {
                    centre: [0.0, 1.9, 1.5],
                    radius: 2.1,
                },
                Sphere {
                    centre: [0.3, -1.8, 1.2],
                    radius: 1.9,
                },
            ],
            3,
        )
        .unwrap()
    }

    fn solute() -> Vec<SoluteCharge> {
        vec![
            SoluteCharge {
                position: [0.0, 0.0, 0.1],
                charge: -0.8,
            },
            SoluteCharge {
                position: [0.0, 1.6, 1.3],
                charge: 0.45,
            },
            SoluteCharge {
                position: [0.2, -1.5, 1.0],
                charge: 0.35,
            },
        ]
    }

    #[test]
    fn both_solvers_reproduce_the_scf_solvers_charges_and_energies() {
        let ctx = Ctx::new();
        let cavity = three_spheres();
        let potential = SurfacePotential::classical(&cavity, &solute()).unwrap();
        let v = potential.total();
        for screening in [Screening::Cpcm, Screening::Cosmo] {
            let reference = classical(
                &ctx,
                &ReactionField::new(&ctx, cavity.clone(), 36.6, screening).unwrap(),
                &solute(),
            )
            .unwrap();
            let solver = SurfaceSolver::new(
                &ctx,
                cavity.clone(),
                Response::Conductor {
                    screening,
                    epsilon: 36.6,
                },
            )
            .unwrap();
            let solution = solver.solve(&v).unwrap();
            assert!((solution.energy - reference.energy).abs() < 1e-14);
            for (a, b) in solution.charges.iter().zip(&reference.charges) {
                assert!((a - b).abs() < 1e-14);
            }
        }
        let field = IefField::new(&ctx, cavity.clone(), 4.7).unwrap();
        let reference = ief::classical(&ctx, &field, &solute()).unwrap();
        let solver = SurfaceSolver::new(&ctx, cavity, Response::Ief { epsilon: 4.7 }).unwrap();
        let solution = solver.solve(&v).unwrap();
        assert!(
            (solution.energy - reference.energy).abs() < 1e-12 * reference.energy.abs(),
            "{} vs {}",
            solution.energy,
            reference.energy
        );
        for (a, b) in solution.charges.iter().zip(&reference.charges) {
            assert!((a - b).abs() < 1e-11, "{a} vs {b}");
        }
    }

    #[test]
    fn ief_at_unit_dielectric_and_bad_potentials_are_refused() {
        let ctx = Ctx::new();
        assert_eq!(
            SurfaceSolver::new(&ctx, three_spheres(), Response::Ief { epsilon: 1.0 })
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let solver = SurfaceSolver::new(
            &ctx,
            three_spheres(),
            Response::Conductor {
                screening: Screening::Cpcm,
                epsilon: 1.0,
            },
        )
        .unwrap();
        let n = solver.cavity().len();
        let solution = solver.solve(&vec![0.3; n]).unwrap();
        assert!(solution.charges.iter().all(|q| *q == 0.0));
        assert_eq!(solver.solve(&[1.0]).unwrap_err().code(), "NUMERIC");
    }
}
