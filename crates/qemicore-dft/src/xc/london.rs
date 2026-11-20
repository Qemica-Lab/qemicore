//! The London-orbital (GIAO) field derivative of the closed-shell
//! exchange-correlation matrix, for NMR shieldings.
//!
//! London orbitals carry a field-dependent phase,
//! `ω_μ = exp(−½ i (B × A_μ)·r) χ_μ` with `A_μ` the centre of `χ_μ` and `r`
//! from the coordinate origin (the convention of
//! [`qemicore_ints::magnetic`]), so the product of a bra and a ket orbital
//! picks up `exp(½ i B·g)`, `g = (A_μ − A_ν) × r`. A closed shell built from
//! real orbitals has no first-order density, and so no first-order `ρ` or
//! `∇ρ`: the potential's derivatives `v_ρ = ∂e/∂ρ_α` and
//! `v_σ = ∂e/∂σ_αα` stay put and only the orbital products move. At `B = 0`
//!
//! ```text
//! ∂V^xc_μν/∂B_k = i V^B_k[μν]
//! V^B_k[μν] = ½ Σ_p w_p [ v_ρ g_k χ_μχ_ν + 𝐯 · ∇(g_k χ_μχ_ν) ]
//! 𝐯 = 2 v_σαα ∇ρ_α + v_σαβ ∇ρ_β
//! ```
//!
//! and since `g_k = ε_kab (A_μ − A_ν)_a r_b` is linear in `r`, with
//! `∇(r_b f) = r_b ∇f + e_b f`, the whole matrix is three first-moment
//! XC matrices recombined:
//!
//! ```text
//! V^B_k[μν] = ½ ε_kab (A_μ − A_ν)_a M^b_μν
//! M^b_μν   = Σ_p w_p { r_b [v_ρ χ_μχ_ν + 𝐯·∇(χ_μχ_ν)] + 𝐯_b χ_μχ_ν }
//! ```
//!
//! `M^b` is symmetric and `A_μ − A_ν` antisymmetric, so `V^B_k` is
//! antisymmetric, the shape of every London derivative in
//! [`qemicore_ints::magnetic`]. With a potential of one everywhere the
//! formula collapses to the London overlap `S^B_k`. The `𝐯_b` term is the
//! gradient correction acting on the phase itself; it is PySCF's
//! `GTOval_ipig` contribution in `pyscf/prop/nmr/rks.py::get_vxc_giao`
//! (properties extension, read for this module), reached here through the
//! moments instead of through differentiated London basis values.
//!
//! The quadrature reuses the energy's two passes unchanged — pass one records
//! the same per-point terms [`XcIntegrator::evaluate_closed`] does, pass two
//! sweeps every point per block of columns — so each element accumulates in
//! point order and the result is bitwise independent of the thread count.
//!
//! # What is not here
//!
//! - **Meta-GGAs**: `τ` built from London orbitals has a first-order
//!   (current-density) part; refused by name.
//! - **Range-separated hybrids and nonlocal correlation**: the integrator
//!   holds only their semilocal part; refused by name.
//! - **Open shells**: only the restricted closed-shell potential is built.
//!   The unrestricted matrix is the same formula per spin, but no consumer
//!   needs it yet.

use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};
use rayon::prelude::*;

use super::{
    BasisValues, CANCEL_STRIDE, Densities, POINT_CHUNK, PointTerm, Scratch, XcIntegrator, dot3,
    quadrature_workspace_bytes,
};

/// What a refusal names.
const CONSUMER: &str = "the London (GIAO) exchange-correlation matrix";

impl XcIntegrator {
    /// Whether [`Self::london_potential`] takes this functional: LDA and GGA
    /// functionals and global hybrids.
    ///
    /// # Errors
    /// [`QError::Unsupported`] naming a meta-GGA, a range-separated hybrid or
    /// a functional with nonlocal correlation.
    pub fn admit_london(&self) -> Result<()> {
        crate::functional::kinetic::refuse(self.functional.as_ref(), CONSUMER)?;
        crate::functional::composite::refuse(self.functional.as_ref(), CONSUMER)
    }

    /// `V^B_k`, the imaginary part of the London-orbital field derivative of
    /// the closed-shell exchange-correlation matrix, `∂V^xc/∂B_k = i V^B_k`,
    /// one antisymmetric `n × n` matrix per field direction (see the module
    /// docs). `half` is one spin's density, half the spin-summed total.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a meta-GGA, a range-separated hybrid or a
    /// functional with nonlocal correlation, named;
    /// [`QError::InvalidInput`] for a basis that is not the integrator's or a
    /// density that is not a finite symmetric matrix of its size;
    /// [`QError::Numeric`] for a non-finite result; memory admission and
    /// cancellation.
    pub fn london_potential(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        half: &Matrix<f64>,
    ) -> Result<[Matrix<f64>; 3]> {
        ctx.check_cancelled()?;
        self.admit_london()?;
        let nbf = self.functions();
        if basis.n_functions() != nbf {
            return Err(QError::InvalidInput {
                field: "xc.london.basis".into(),
                message: format!(
                    "the basis has {} functions; the integrator was built on {nbf}",
                    basis.n_functions()
                ),
            });
        }
        if nbf == 0
            || half.rows() != nbf
            || half.cols() != nbf
            || half.as_slice().iter().any(|x| !x.is_finite())
            || !half.is_symmetric(1e-12)
        {
            return Err(QError::InvalidInput {
                field: "xc.london.density".into(),
                message: format!("need a finite symmetric {nbf} x {nbf} density"),
            });
        }

        // Pass one: exactly the energy quadrature's per-point terms.
        let points = self.grid.len();
        let _reserved = Reservation::new(ctx, quadrature_workspace_bytes(points)?)?;
        let values = self.table(ctx)?;
        let kernel = self.kernel(values);
        let densities = Densities::Closed(half);
        let mut terms = vec![PointTerm::default(); points];
        terms.par_chunks_mut(POINT_CHUNK).enumerate().try_for_each(
            |(index, chunk)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = Scratch::new(nbf);
                let start = index * POINT_CHUNK;
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    *slot = kernel.point_term(start + offset, densities, &mut scratch)?;
                }
                Ok(())
            },
        )?;

        let moments = self.first_moments(ctx, values, &terms)?;

        let mut centres = Vec::with_capacity(nbf);
        for shell in &basis.shells {
            for _ in 0..shell.size() {
                centres.push([shell.center.x, shell.center.y, shell.center.z]);
            }
        }
        let mut out: [Matrix<f64>; 3] = std::array::from_fn(|_| Matrix::zeros(nbf, nbf));
        for nu in 0..nbf {
            for mu in 0..nbf {
                let d = [
                    centres[mu][0] - centres[nu][0],
                    centres[mu][1] - centres[nu][1],
                    centres[mu][2] - centres[nu][2],
                ];
                let m = [
                    moments[0].get(mu, nu),
                    moments[1].get(mu, nu),
                    moments[2].get(mu, nu),
                ];
                // ½ (d × M)_k
                out[0].set(mu, nu, 0.5 * (d[1] * m[2] - d[2] * m[1]));
                out[1].set(mu, nu, 0.5 * (d[2] * m[0] - d[0] * m[2]));
                out[2].set(mu, nu, 0.5 * (d[0] * m[1] - d[1] * m[0]));
            }
        }
        if out
            .iter()
            .any(|m| m.as_slice().iter().any(|x| !x.is_finite()))
        {
            return Err(QError::Numeric {
                operation: "xc.london".into(),
                message: "non-finite London exchange-correlation matrix".into(),
            });
        }
        Ok(out)
    }

    /// Pass two: `M^b`, `b = x, y, z`, one task per block of columns. The
    /// three matrices are interleaved per column (`[ν][b][μ]`) so a block of
    /// columns of all three is one contiguous, disjoint slice.
    fn first_moments(
        &self,
        ctx: &Ctx,
        values: &BasisValues,
        terms: &[PointTerm],
    ) -> Result<[Matrix<f64>; 3]> {
        let nbf = values.nbf;
        let mut data = vec![0.0; 3 * nbf * nbf];
        let blocks = rayon::current_num_threads().clamp(1, nbf.max(1));
        let block = nbf.div_ceil(blocks).max(1);
        data.par_chunks_mut(3 * nbf * block)
            .enumerate()
            .try_for_each(|(index, columns)| -> Result<()> {
                ctx.check_cancelled()?;
                let first = index * block;
                for (p, term) in terms.iter().enumerate() {
                    if !term.active {
                        continue;
                    }
                    if p.is_multiple_of(CANCEL_STRIDE) {
                        ctx.check_cancelled()?;
                    }
                    self.accumulate_moments(values, p, term, first, columns);
                }
                Ok(())
            })?;
        let mut out: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(nbf * nbf));
        for column in data.chunks(3 * nbf) {
            for (b, part) in column.chunks(nbf).enumerate() {
                out[b].extend_from_slice(part);
            }
        }
        let [x, y, z] = out;
        Ok([
            Matrix::from_col_major(nbf, nbf, x)?,
            Matrix::from_col_major(nbf, nbf, y)?,
            Matrix::from_col_major(nbf, nbf, z)?,
        ])
    }

    /// Point `p`'s contribution to a block of interleaved columns of `M^b`.
    fn accumulate_moments(
        &self,
        values: &BasisValues,
        p: usize,
        term: &PointTerm,
        first: usize,
        columns: &mut [f64],
    ) {
        let nbf = values.nbf;
        let phi = values.row(p);
        let weight = self.grid.weights[p];
        let point = self.grid.points[p];
        let r = [point.x, point.y, point.z];
        let scale = term.scale_alpha;
        let vector = term.vector_alpha;
        let grads = values.gradients_at(p);
        for (offset, column) in columns.chunks_mut(3 * nbf).enumerate() {
            let nu = first + offset;
            let phi_nu = phi[nu];
            let (mx, rest) = column.split_at_mut(nbf);
            let (my, mz) = rest.split_at_mut(nbf);
            match grads {
                None => {
                    for mu in 0..nbf {
                        if phi[mu] == 0.0 {
                            continue;
                        }
                        let local = scale * (phi[mu] * phi_nu);
                        mx[mu] += r[0] * local;
                        my[mu] += r[1] * local;
                        mz[mu] += r[2] * local;
                    }
                }
                Some(grads) => {
                    let grad_nu = [grads[nu * 3], grads[nu * 3 + 1], grads[nu * 3 + 2]];
                    for mu in 0..nbf {
                        let grad_mu = &grads[mu * 3..mu * 3 + 3];
                        let product = phi[mu] * phi_nu;
                        let combined = [
                            phi[mu] * grad_nu[0] + phi_nu * grad_mu[0],
                            phi[mu] * grad_nu[1] + phi_nu * grad_mu[1],
                            phi[mu] * grad_nu[2] + phi_nu * grad_mu[2],
                        ];
                        let potential = scale * product + weight * dot3(vector, combined);
                        let phase = weight * product;
                        mx[mu] += r[0] * potential + phase * vector[0];
                        my[mu] += r[1] * potential + phase * vector[1];
                        mz[mu] += r[2] * potential + phase * vector[2];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use qemicore_basis::BasisSet;
    use qemicore_common::QError;
    use qemicore_common::ctx::Ctx;
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_scf::rhf::{self, ScfSettings};
    use qemicore_tensor::dense::Matrix;

    use crate::functional::pbe::Pbe;
    use crate::functional::scan::Scan;
    use crate::functional::{Density, Functional, RangeSeparation, Value};
    use crate::grid::{GridSettings, MolecularGrid};
    use crate::xc::XcIntegrator;

    fn water(shift: [f64; 3]) -> Molecule {
        let at = |s: &str, x: f64, y: f64, z: f64| {
            Atom::new(s, Point::bohr(x + shift[0], y + shift[1], z + shift[2])).expect("atom")
        };
        Molecule::new(
            vec![
                at("O", 0.1, -0.2, 0.15),
                at("H", 0.3, 1.43, 1.11),
                at("H", -0.2, -1.43, 1.3),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// One spin's converged Hartree–Fock density in 6-31G: real, and with
    /// more than one function per centre.
    fn half_density(mol: &Molecule) -> (BasisSet, Matrix<f64>) {
        let basis = BasisSet::build("6-31G", mol).expect("basis");
        let scf = rhf::run(
            &Ctx::new(),
            mol,
            &basis,
            &MdEngine::new(),
            ScfSettings::default(),
        )
        .expect("scf");
        let d = scf.density.axpy(-0.5, &scf.density).expect("half");
        (basis, d)
    }

    fn integrator(
        mol: &Molecule,
        basis: &BasisSet,
        functional: Box<dyn Functional>,
        settings: GridSettings,
    ) -> XcIntegrator {
        let grid = MolecularGrid::build(&Ctx::new(), mol, settings).expect("grid");
        XcIntegrator::semilocal_part(&Ctx::new(), functional, grid, basis).expect("integrator")
    }

    /// `e = ρ`: a potential of one everywhere, optionally routed through the
    /// gradient path.
    #[derive(Debug)]
    struct Unit {
        gradient: bool,
    }

    impl Functional for Unit {
        fn name(&self) -> &'static str {
            "unit"
        }
        fn needs_gradient(&self) -> bool {
            self.gradient
        }
        fn evaluate(&self, density: &Density) -> Value {
            Value {
                e: density.rho_alpha + density.rho_beta,
                v_rho_alpha: 1.0,
                v_rho_beta: 1.0,
                ..Value::default()
            }
        }
    }

    /// PBE with a range separation it does not have, to reach the refusal
    /// without a meta-GGA in front of it.
    #[derive(Debug)]
    struct Separated;

    impl Functional for Separated {
        fn name(&self) -> &'static str {
            "separated"
        }
        fn needs_gradient(&self) -> bool {
            true
        }
        fn range_separation(&self) -> Option<RangeSeparation> {
            Some(RangeSeparation {
                omega: 0.3,
                short_range: 0.0,
                long_range: 1.0,
            })
        }
        fn evaluate(&self, density: &Density) -> Value {
            Pbe.evaluate(density)
        }
    }

    fn largest(m: &Matrix<f64>) -> f64 {
        m.as_slice().iter().fold(0.0_f64, |a, x| a.max(x.abs()))
    }

    #[test]
    fn a_unit_potential_gives_the_london_overlap() {
        // With v = 1 the London XC matrix is the quadrature of
        // ½ (A − B) × ⟨μ|r|ν⟩: the analytic London overlap, to grid accuracy.
        let ctx = Ctx::new();
        let mol = water([0.0; 3]);
        let (basis, half) = half_density(&mol);
        let exact = qemicore_ints::magnetic::london_overlap(&ctx, &basis).expect("S^B");
        // Measured largest relative errors: 3e-4 (coarse), 1e-5 (medium),
        // 8e-8 (fine) — the grid's, converging.
        for gradient in [false, true] {
            let xc = integrator(
                &mol,
                &basis,
                Box::new(Unit { gradient }),
                GridSettings::fine(),
            );
            let v = xc.london_potential(&ctx, &basis, &half).expect("V^B");
            for k in 0..3 {
                let error = largest(&v[k].axpy(-1.0, &exact[k]).expect("difference"));
                assert!(
                    error < 1e-6 * largest(&exact[k]),
                    "component {k}, gradient path {gradient}: {error:e}"
                );
                let asymmetry = largest(&v[k].axpy(1.0, &v[k].transpose()).expect("sum"));
                assert!(asymmetry < 1e-14, "antisymmetric; got {asymmetry:e}");
            }
        }
    }

    #[test]
    fn moving_the_molecule_adds_the_potential_times_the_shift() {
        // r → r + t turns M^b into M^b + t_b V, so V^B moves by
        // ½ (A − B) × t V — the ordinary XC matrix, from the energy quadrature.
        let ctx = Ctx::new();
        let t = [0.7, -1.1, 0.4];
        let mol = water([0.0; 3]);
        let moved = water(t);
        let (basis, half) = half_density(&mol);
        let moved_basis = BasisSet::build("6-31G", &moved).expect("basis");
        let here = integrator(&mol, &basis, Box::new(Pbe), GridSettings::coarse());
        let there = integrator(&moved, &moved_basis, Box::new(Pbe), GridSettings::coarse());
        let v0 = here.london_potential(&ctx, &basis, &half).expect("V^B");
        let v1 = there
            .london_potential(&ctx, &moved_basis, &half)
            .expect("V^B moved");
        let potential = here.evaluate_closed(&ctx, &half).expect("V").potential;
        let potential = potential.alpha();
        let mut centres = Vec::new();
        for shell in &basis.shells {
            for _ in 0..shell.size() {
                centres.push([shell.center.x, shell.center.y, shell.center.z]);
            }
        }
        let n = basis.n_functions();
        let mut worst = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                let d: Vec<f64> = (0..3).map(|a| centres[mu][a] - centres[nu][a]).collect();
                let cross = [
                    d[1] * t[2] - d[2] * t[1],
                    d[2] * t[0] - d[0] * t[2],
                    d[0] * t[1] - d[1] * t[0],
                ];
                for k in 0..3 {
                    let expected = 0.5 * cross[k] * potential.get(mu, nu);
                    let moved_by = v1[k].get(mu, nu) - v0[k].get(mu, nu);
                    worst = worst.max((moved_by - expected).abs());
                }
            }
        }
        assert!(worst < 1e-9, "translation identity off by {worst:e}");
    }

    #[test]
    fn the_london_matrix_is_the_same_bits_on_any_number_of_threads() {
        let mol = water([0.0; 3]);
        let (basis, half) = half_density(&mol);
        let xc = integrator(&mol, &basis, Box::new(Pbe), GridSettings::coarse());
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    xc.london_potential(&Ctx::new(), &basis, &half)
                        .expect("V^B")
                        .iter()
                        .flat_map(|m| m.as_slice().iter().map(|x| x.to_bits()))
                        .collect::<Vec<u64>>()
                })
        };
        assert_eq!(run(1), run(3));
    }

    #[test]
    fn refusals_are_named() {
        let ctx = Ctx::new();
        // SCAN's grid floor is 350 radial shells: H2, which it is refused on
        // before the density is read.
        let h2 = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("H2");
        let minimal = BasisSet::build("STO-3G", &h2).expect("basis");
        let floor = GridSettings {
            radial: 350,
            angular_degree: 29,
            prune: true,
        };
        let scan = integrator(&h2, &minimal, Box::new(Scan), floor);
        let identity = Matrix::identity(2);
        let Err(QError::Unsupported { what, .. }) =
            scan.london_potential(&ctx, &minimal, &identity)
        else {
            panic!("a meta-GGA must be refused");
        };
        assert!(what.contains("meta-GGA"), "{what}");
        let mol = water([0.0; 3]);
        let (basis, half) = half_density(&mol);
        let separated = integrator(&mol, &basis, Box::new(Separated), GridSettings::coarse());
        let Err(QError::Unsupported { what, .. }) = separated.admit_london() else {
            panic!("a range-separated hybrid must be refused");
        };
        assert!(what.contains("range-separated"), "{what}");
        let pbe = integrator(&mol, &basis, Box::new(Pbe), GridSettings::coarse());
        let other = BasisSet::build("STO-3G", &mol).expect("basis");
        assert!(matches!(
            pbe.london_potential(&ctx, &other, &half),
            Err(QError::InvalidInput { .. })
        ));
        let mut lopsided = half.clone();
        lopsided.set(0, 1, lopsided.get(0, 1) + 1e-3);
        assert!(matches!(
            pbe.london_potential(&ctx, &basis, &lopsided),
            Err(QError::InvalidInput { .. })
        ));
    }
}
