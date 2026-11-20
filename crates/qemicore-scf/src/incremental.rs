//! Density-difference Fock builds for the integral-direct path.
//!
//! An integral-direct build costs the kernel once per call, whatever the
//! density. But the two-electron part of the Fock matrix is linear in the
//! density, so `G(P_new) = G(P_old) + G(P_new − P_old)`, and the difference
//! shrinks as the SCF converges: after a few iterations most shell quartets
//! fall below the screening threshold against `max|ΔP|` and are never
//! evaluated. This is the standard incremental scheme, and it is what makes a
//! direct SCF cost a few full passes rather than one per iteration.
//!
//! [`Incremental`] wraps the representation-independent [`TwoElectron`] contract.
//! Native [`qemicore_ints::Repulsion`] opts in only for its direct variant. On a dense or fitted
//! handle it calls exactly the builder the driver called before — bit for bit,
//! since those pay nothing per call that a difference could save. On a direct
//! handle it keeps the last density and its matrices and builds from the
//! difference, rebuilding from scratch when the difference is not small
//! ([`JUMP_FACTOR`]: a stability kick, a Newton step from far away) and after
//! every [`REBUILD_EVERY`] difference builds, so rounding accumulated through
//! a chain of increments — each screened at the threshold — cannot drift the
//! answer. The driver also resets it wherever it restarts its own history.
//!
//! Real-valued providers from any basis family can use this wrapper; complex
//! SCF iteration is not implemented here. The caller must reset history whenever
//! it changes the provider's interaction or ordered basis, even at equal dimension.
//!
//! Every build is a pure function of the sequence of densities the wrapper
//! saw, so the determinism contract holds as before.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{Orbitals, TwoElectron};

/// Difference builds before a full rebuild.
///
/// Each increment is screened against its own `max|ΔP|`, so each contributes
/// a bounded rounding; ten of them stay below what a 1e-8 convergence can see,
/// and an SCF that has not converged in ten iterations is usually about to
/// change course anyway.
pub const REBUILD_EVERY: usize = 10;

/// A difference larger than this fraction of the density's largest element
/// is a jump — a kick, a restart — and gets a full build rather than an
/// increment whose screening would have nothing to save.
pub const JUMP_FACTOR: f64 = 0.5;

/// One density's last state: the density and what was built from it.
#[derive(Debug, Clone)]
struct Last {
    density: Matrix<f64>,
    j: Option<Matrix<f64>>,
    k: Option<Matrix<f64>>,
    g: Option<Matrix<f64>>,
}

/// The wrapper. One per driver run; `reset` wherever the driver restarts.
#[derive(Debug, Default)]
pub struct Incremental {
    last: Vec<Last>,
    steps: usize,
    /// How many difference builds were done, for tests and diagnostics.
    pub increments: usize,
    /// How many full builds were done.
    pub full_builds: usize,
}

impl Incremental {
    /// A wrapper with no history.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget the history: the next build is a full one.
    pub fn reset(&mut self) {
        self.last.clear();
        self.steps = 0;
    }

    /// Whether the next build of `densities` may be a difference build.
    fn can_increment(&self, densities: &[&Matrix<f64>]) -> bool {
        if self.last.len() != densities.len() || self.steps >= REBUILD_EVERY {
            return false;
        }
        self.last.iter().zip(densities).all(|(last, density)| {
            let scale = last.density.max_abs().max(f64::MIN_POSITIVE);
            let jump = density.axpy(-1.0, &last.density).map(|d| d.max_abs());
            matches!(jump, Ok(j) if j <= JUMP_FACTOR * scale)
        })
    }

    /// The last `G`, when the next build of `density` may increment from it.
    fn previous_g(&self, density: &Matrix<f64>) -> Option<Matrix<f64>> {
        if !self.can_increment(&[density]) {
            return None;
        }
        self.last.first().and_then(|last| last.g.clone())
    }

    /// The last `J`, when the next build of `density` may increment from it
    /// and the history is a `J`-only one.
    fn previous_j(&self, density: &Matrix<f64>) -> Option<Matrix<f64>> {
        if !self.can_increment(&[density]) {
            return None;
        }
        self.last
            .first()
            .filter(|last| last.k.is_none())
            .and_then(|last| last.j.clone())
    }

    /// `G = J − ½K` of a symmetric density.
    ///
    /// # Errors
    /// As [`TwoElectron::build_g`].
    pub fn build_g<E: TwoElectron<Value = f64> + ?Sized>(
        &mut self,
        ctx: &Ctx,
        eri: &E,
        density: &Matrix<f64>,
        orbitals: Option<Orbitals<'_>>,
    ) -> Result<Matrix<f64>> {
        if !eri.supports_density_differences() {
            return match orbitals {
                Some(orbitals) => eri.build_g_from_orbitals(ctx, density, orbitals),
                None => eri.build_g(ctx, density),
            };
        }
        if let Some(g_old) = self.previous_g(density) {
            let delta = density.axpy(-1.0, &self.last[0].density)?;
            let g_delta = eri.build_g(ctx, &delta)?;
            let g = g_old.axpy(1.0, &g_delta)?;
            self.remember(vec![Last {
                density: density.clone(),
                j: None,
                k: None,
                g: Some(g.clone()),
            }]);
            return Ok(g);
        }
        let g = eri.build_g(ctx, density)?;
        self.rebuilt(vec![Last {
            density: density.clone(),
            j: None,
            k: None,
            g: Some(g.clone()),
        }]);
        Ok(g)
    }

    /// `J` alone, of a symmetric density.
    ///
    /// # Errors
    /// As [`TwoElectron::build_j`].
    pub fn build_j<E: TwoElectron<Value = f64> + ?Sized>(
        &mut self,
        ctx: &Ctx,
        eri: &E,
        density: &Matrix<f64>,
    ) -> Result<Matrix<f64>> {
        if !eri.supports_density_differences() {
            return eri.build_j(ctx, density);
        }
        if let Some(j_old) = self.previous_j(density) {
            let delta = density.axpy(-1.0, &self.last[0].density)?;
            let j_delta = eri.build_j(ctx, &delta)?;
            let j = j_old.axpy(1.0, &j_delta)?;
            self.remember(vec![Last {
                density: density.clone(),
                j: Some(j.clone()),
                k: None,
                g: None,
            }]);
            return Ok(j);
        }
        let j = eri.build_j(ctx, density)?;
        self.rebuilt(vec![Last {
            density: density.clone(),
            j: Some(j.clone()),
            k: None,
            g: None,
        }]);
        Ok(j)
    }

    /// `J` and `K` of a symmetric density.
    ///
    /// # Errors
    /// As [`TwoElectron::build_jk`].
    pub fn build_jk<E: TwoElectron<Value = f64> + ?Sized>(
        &mut self,
        ctx: &Ctx,
        eri: &E,
        density: &Matrix<f64>,
        orbitals: Option<Orbitals<'_>>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        if !eri.supports_density_differences() {
            return match orbitals {
                Some(orbitals) => eri.build_jk_from_orbitals(ctx, density, orbitals),
                None => eri.build_jk(ctx, density),
            };
        }
        let mut out = self.build_jk_many(ctx, eri, &[density])?;
        one(out.pop())
    }

    /// `J` and `K` of two symmetric densities, as `(J_a, K_a, J_b, K_b)`.
    ///
    /// # Errors
    /// As [`TwoElectron::build_jk_pair`].
    #[allow(clippy::type_complexity)]
    pub fn build_jk_pair<E: TwoElectron<Value = f64> + ?Sized>(
        &mut self,
        ctx: &Ctx,
        eri: &E,
        density_a: &Matrix<f64>,
        density_b: &Matrix<f64>,
        orbitals: Option<(Orbitals<'_>, Orbitals<'_>)>,
    ) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>, Matrix<f64>)> {
        if !eri.supports_density_differences() {
            return match orbitals {
                Some((a, b)) => eri.build_jk_pair_from_orbitals(ctx, density_a, density_b, a, b),
                None => eri.build_jk_pair(ctx, density_a, density_b),
            };
        }
        let mut out = self.build_jk_many(ctx, eri, &[density_a, density_b])?;
        let (jb, kb) = one(out.pop())?;
        let (ja, ka) = one(out.pop())?;
        Ok((ja, ka, jb, kb))
    }

    /// `J` and `K` of one or two densities on a direct handle, incrementally
    /// when the history allows.
    fn build_jk_many<E: TwoElectron<Value = f64> + ?Sized>(
        &mut self,
        ctx: &Ctx,
        eri: &E,
        densities: &[&Matrix<f64>],
    ) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        let ready = self.can_increment(densities)
            && self
                .last
                .iter()
                .all(|last| last.j.is_some() && last.k.is_some());
        if ready {
            let deltas: Vec<Matrix<f64>> = densities
                .iter()
                .zip(&self.last)
                .map(|(d, last)| d.axpy(-1.0, &last.density))
                .collect::<Result<_>>()?;
            let built = jk_of(ctx, eri, &deltas.iter().collect::<Vec<_>>())?;
            let mut out = Vec::with_capacity(densities.len());
            let mut next = Vec::with_capacity(densities.len());
            for ((density, last), (j_delta, k_delta)) in densities.iter().zip(&self.last).zip(built)
            {
                // `ready` saw both present; a missing one would mean the
                // history was written by a different builder, and a full build
                // is the safe answer rather than a panic.
                let (Some(j_old), Some(k_old)) = (last.j.as_ref(), last.k.as_ref()) else {
                    self.reset();
                    return self.build_jk_many(ctx, eri, densities);
                };
                let j = j_old.axpy(1.0, &j_delta)?;
                let k = k_old.axpy(1.0, &k_delta)?;
                next.push(Last {
                    density: (*density).clone(),
                    j: Some(j.clone()),
                    k: Some(k.clone()),
                    g: None,
                });
                out.push((j, k));
            }
            self.remember(next);
            return Ok(out);
        }
        let built = jk_of(ctx, eri, densities)?;
        let next = densities
            .iter()
            .zip(&built)
            .map(|(density, (j, k))| Last {
                density: (*density).clone(),
                j: Some(j.clone()),
                k: Some(k.clone()),
                g: None,
            })
            .collect();
        self.rebuilt(next);
        Ok(built)
    }

    fn remember(&mut self, next: Vec<Last>) {
        self.last = next;
        self.steps += 1;
        self.increments += 1;
    }

    fn rebuilt(&mut self, next: Vec<Last>) {
        self.last = next;
        self.steps = 0;
        self.full_builds += 1;
    }
}

/// `J` and `K` of one or two densities through the handle's own builders.
fn jk_of<E: TwoElectron<Value = f64> + ?Sized>(
    ctx: &Ctx,
    eri: &E,
    densities: &[&Matrix<f64>],
) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
    match densities {
        [d] => Ok(vec![eri.build_jk(ctx, d)?]),
        [a, b] => {
            let (ja, ka, jb, kb) = eri.build_jk_pair(ctx, a, b)?;
            Ok(vec![(ja, ka), (jb, kb)])
        }
        other => Err(QError::Internal {
            location: "incremental::jk_of".into(),
            message: format!("{} densities; the drivers pass one or two", other.len()),
        }),
    }
}

/// The pair a build produced for one density.
fn one(pair: Option<(Matrix<f64>, Matrix<f64>)>) -> Result<(Matrix<f64>, Matrix<f64>)> {
    pair.ok_or_else(|| QError::Internal {
        location: "incremental::one".into(),
        message: "a build returned fewer pairs than densities".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::BasisSet;
    use qemicore_ints::Repulsion;
    use qemicore_ints::direct::Direct;
    use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
    use qemicore_mol::{Atom, Molecule, Point};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    /// A symmetric density and a small symmetric perturbation of it.
    fn densities(n: usize, seed: u64, scale: f64) -> Matrix<f64> {
        let mut state = seed;
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let v = scale * (((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
                m.set(i, j, v);
                m.set(j, i, v);
            }
        }
        m
    }

    fn handles() -> (Repulsion, Repulsion, usize) {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        let eri = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        (
            Repulsion::Dense(eri),
            Repulsion::Direct(direct),
            basis.n_functions(),
        )
    }

    /// On a dense handle the wrapper is the builder it wraps, bit for bit.
    #[test]
    fn a_dense_handle_is_untouched() {
        let ctx = Ctx::new();
        let (dense, _, n) = handles();
        let p = densities(n, 3, 1.0);
        let mut inc = Incremental::new();
        let a = inc.build_g(&ctx, &dense, &p, None).expect("g");
        let b = dense.build_g(&ctx, &p).expect("g");
        assert_eq!(a.as_slice(), b.as_slice());
        assert_eq!((inc.increments, inc.full_builds), (0, 0));
    }

    /// **Increments equal full builds** on a direct handle, through a chain
    /// of small changes, for G, J and the J/K pair; the policy rebuilds on a
    /// jump, after `REBUILD_EVERY`, and on reset.
    #[test]
    fn increments_equal_full_builds_and_the_policy_rebuilds_when_it_should() {
        let ctx = Ctx::new();
        let (_, direct, n) = handles();
        let base = densities(n, 5, 1.0);
        let mut inc = Incremental::new();
        let mut p = base.clone();
        for step in 1..=4 {
            p = p
                .axpy(1.0, &densities(n, 10 + step, 1e-3))
                .expect("perturb");
            let g = inc.build_g(&ctx, &direct, &p, None).expect("g");
            let full = direct.build_g(&ctx, &p).expect("g");
            let d = g.axpy(-1.0, &full).expect("axpy").max_abs();
            assert!(d < 1e-10, "step {step}: increment off by {d:.3e}");
        }
        assert_eq!((inc.full_builds, inc.increments), (1, 3));

        // A jump: a full build.
        let far = densities(n, 77, 3.0);
        inc.build_g(&ctx, &direct, &far, None).expect("g");
        assert_eq!(inc.full_builds, 2);

        // Reset: a full build even for a tiny change.
        inc.reset();
        let near = far.axpy(1.0, &densities(n, 78, 1e-4)).expect("perturb");
        inc.build_g(&ctx, &direct, &near, None).expect("g");
        assert_eq!(inc.full_builds, 3);

        // The pair path, and the periodic rebuild.
        let mut inc = Incremental::new();
        let (mut pa, mut pb) = (base.clone(), densities(n, 6, 1.0));
        for step in 1..=(REBUILD_EVERY + 2) {
            pa = pa
                .axpy(1.0, &densities(n, 100 + step as u64, 1e-3))
                .expect("perturb");
            pb = pb
                .axpy(1.0, &densities(n, 200 + step as u64, 1e-3))
                .expect("perturb");
            let (ja, ka, jb, kb) = inc
                .build_jk_pair(&ctx, &direct, &pa, &pb, None)
                .expect("pair");
            let (fa, fka, fb, fkb) = direct.build_jk_pair(&ctx, &pa, &pb).expect("pair");
            for (got, want) in [(&ja, &fa), (&ka, &fka), (&jb, &fb), (&kb, &fkb)] {
                let d = got.axpy(-1.0, want).expect("axpy").max_abs();
                assert!(d < 1e-10, "pair step {step}: off by {d:.3e}");
            }
        }
        assert_eq!(
            inc.full_builds, 2,
            "a rebuild after {REBUILD_EVERY} increments"
        );

        // J alone.
        let mut inc = Incremental::new();
        let j1 = inc.build_j(&ctx, &direct, &base).expect("j");
        let p2 = base.axpy(1.0, &densities(n, 9, 1e-3)).expect("perturb");
        let j2 = inc.build_j(&ctx, &direct, &p2).expect("j");
        let d = j2
            .axpy(-1.0, &direct.build_j(&ctx, &p2).expect("j"))
            .expect("axpy")
            .max_abs();
        assert!(d < 1e-10 && j1.max_abs() > 0.1);
        assert_eq!(inc.increments, 1);
    }
}
