//! The `⟨pe‖bc⟩` integrals of one occupied spin orbital, built from the
//! factors when a triple needs them.
//!
//! The unrestricted `(T)` kernel reads `⟨pe‖x₁x₂⟩` for the three occupied
//! spin orbitals `p` of a triple, in whichever spin pattern a term names.
//! The dense method slices the six stored `⟨ov‖vv⟩` blocks; here each
//! thread holds, for at most three occupied spin orbitals at a time, the
//! three arrays those slices are — for `p` of spin `σ` and the other spin
//! `σ̄`:
//!
//! ```text
//! same     [e_σ][x₁_σ][x₂_σ]   ⟨pe‖x₁x₂⟩ = (px₁|ex₂) − (px₂|ex₁)
//! direct   [e_σ̄][x₁_σ][x₂_σ̄]   ⟨pe‖x₁x₂⟩ = (px₁|ex₂)
//! exchange [e_σ̄][x₁_σ̄][x₂_σ]   ⟨pe‖x₁x₂⟩ = −(px₂|ex₁)
//! ```
//!
//! with `(px₁|ex₂) = Σ_Q B^Q_px₁ B^Q_ex₂`: one product of the tensor crate's
//! blocked kernel per summed virtual `e`, `B^Q_p·` for the slab's `p` as
//! `v × N` times that virtual's `N × v` block of the factor. A slab costs
//! `2 N v³` for equal α and β counts and holds `3 v³`.
//!
//! # Determinism
//!
//! A slab is a serial function of its occupied spin orbital — every element
//! one chain over the vector index ascending — the same numbers whichever
//! thread builds it and whenever; the cache decides only whether it is
//! rebuilt.

use qemicore_common::{QError, Result};
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op};

use super::super::blocks::Spaces;
use crate::cc::tensor::ORDER;

/// The factors the slabs are built from.
#[derive(Debug)]
pub(in crate::cc::unrestricted) struct SlabFactors {
    /// Correlated orbital counts per spin.
    spaces: Spaces,
    /// Vectors.
    vectors: usize,
    /// `B^Q_kc` per spin, layout `[Q][k][c]`.
    ov: [Vec<f64>; 2],
    /// `B^Q_bd` per spin, layout `[b][Q][d]`.
    vv: [Vec<f64>; 2],
}

/// One occupied spin orbital's integrals.
#[derive(Debug)]
struct Slab {
    /// The orbital — index among the correlated occupied orbitals of its
    /// spin, and the spin — or `None` for nothing yet.
    orbital: Option<(usize, usize)>,
    /// `[e][x₁][x₂]`, all of the orbital's spin.
    same: Vec<f64>,
    /// `[e][x₁][x₂]` with `x₁` of the orbital's spin and `e`, `x₂` of the
    /// other.
    direct: Vec<f64>,
    /// `[e][x₁][x₂]` with `x₂` of the orbital's spin and `e`, `x₁` of the
    /// other.
    exchange: Vec<f64>,
}

/// One thread's slabs: three, as a triple has three occupied spin orbitals.
#[derive(Debug)]
pub(in crate::cc::unrestricted) struct Cache {
    spaces: Spaces,
    slabs: [Slab; 3],
}

impl SlabFactors {
    /// From each spin's `B^Q_kc`, `[Q][k][c]`, and `B^Q_bd`, `[b][Q][d]`.
    pub(super) fn new(
        spaces: Spaces,
        vectors: usize,
        ov: [Vec<f64>; 2],
        vv: [Vec<f64>; 2],
    ) -> Self {
        Self {
            spaces,
            vectors,
            ov,
            vv,
        }
    }

    /// The integrals of the occupied spin orbital `(p, spin)` into `slab`.
    fn build(&self, (p, spin): (usize, usize), slab: &mut Slab) -> Result<()> {
        let n = self.vectors;
        let (o, v) = (self.spaces.o[spin], self.spaces.v[spin]);
        let other = 1 - spin;
        let w = self.spaces.v[other];
        slab.orbital = Some((p, spin));
        if v == 0 || n == 0 {
            return Ok(());
        }
        // B^Q_p· for this p as [Q][x₁]: a strided view of the [Q][k][c]
        // block.
        let left = MatRef::new(&self.ov[spin][p * v..], n, v, o * v)?;
        let plane = v * v;
        for (e, target) in slab.same[..v * plane].chunks_mut(plane).enumerate() {
            gemm::gemm(
                ORDER,
                Mode::Overwrite,
                Op::T,
                left,
                Op::N,
                MatRef::new(&self.vv[spin][e * n * v..(e + 1) * n * v], n, v, v)?,
                MatMut::new(target, v, v, v)?,
            )?;
            // (px₁|ex₂) − (px₂|ex₁), each pair once.
            for x1 in 0..v {
                target[x1 * v + x1] = 0.0;
                for x2 in x1 + 1..v {
                    let (upper, lower) = (target[x1 * v + x2], target[x2 * v + x1]);
                    target[x1 * v + x2] = upper - lower;
                    target[x2 * v + x1] = lower - upper;
                }
            }
        }
        let plane = v * w;
        if plane == 0 {
            return Ok(());
        }
        let Slab {
            direct, exchange, ..
        } = slab;
        for (e, (target, mirror)) in direct[..w * plane]
            .chunks_mut(plane)
            .zip(exchange[..w * plane].chunks_mut(plane))
            .enumerate()
        {
            gemm::gemm(
                ORDER,
                Mode::Overwrite,
                Op::T,
                left,
                Op::N,
                MatRef::new(&self.vv[other][e * n * w..(e + 1) * n * w], n, w, w)?,
                MatMut::new(target, v, w, w)?,
            )?;
            for x1 in 0..w {
                for x2 in 0..v {
                    mirror[x1 * v + x2] = -target[x2 * w + x1];
                }
            }
        }
        Ok(())
    }
}

impl Cache {
    /// Three empty slabs sized for either spin.
    pub(in crate::cc::unrestricted) fn new(factors: &SlabFactors) -> Self {
        let spaces = factors.spaces;
        let largest = spaces.v[0].max(spaces.v[1]);
        let cube = largest * largest * largest;
        let slab = || Slab {
            orbital: None,
            same: vec![0.0; cube],
            direct: vec![0.0; cube],
            exchange: vec![0.0; cube],
        };
        Self {
            spaces,
            slabs: [slab(), slab(), slab()],
        }
    }

    /// Make sure the slabs of the three occupied spin orbitals `wanted` are
    /// held.
    ///
    /// A slab already held is kept; one that is missing replaces a slab the
    /// triple does not need. With three places and three distinct orbitals
    /// wanted there is always such a place.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if no place is free, which three distinct
    /// orbitals cannot cause.
    pub(in crate::cc::unrestricted) fn load(
        &mut self,
        factors: &SlabFactors,
        wanted: [(usize, usize); 3],
    ) -> Result<()> {
        for orbital in wanted {
            if self.slabs.iter().any(|slab| slab.orbital == Some(orbital)) {
                continue;
            }
            let place = self
                .slabs
                .iter()
                .position(|slab| slab.orbital.is_none_or(|held| !wanted.contains(&held)))
                .ok_or_else(|| QError::Internal {
                    location: "corr/cc/unrestricted/factorized/slabs".into(),
                    message: format!(
                        "no place for the slab of orbital {orbital:?} for the triple {wanted:?}"
                    ),
                })?;
            factors.build(orbital, &mut self.slabs[place])?;
        }
        Ok(())
    }

    /// `⟨pe‖x₁x₂⟩` for the held occupied spin orbital `orbital`, as
    /// `[e][(x₁, x₂)]`, with `e`, `x₁`, `x₂` of the spins given; `None` when
    /// the orbital is not held, the pattern does not conserve `S_z`, or the
    /// block has no element.
    pub(in crate::cc::unrestricted) fn block(
        &self,
        orbital: (usize, usize),
        [se, s1, s2]: [usize; 3],
    ) -> Option<&[f64]> {
        let slab = self
            .slabs
            .iter()
            .find(|slab| slab.orbital == Some(orbital))?;
        let spin = orbital.1;
        let v = self.spaces.v;
        let len = v[se] * v[s1] * v[s2];
        if len == 0 || spin + se != s1 + s2 {
            return None;
        }
        let array = if se == spin {
            &slab.same
        } else if s1 == spin {
            &slab.direct
        } else {
            &slab.exchange
        };
        Some(&array[..len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACES: Spaces = Spaces {
        o: [3, 2],
        v: [2, 4],
    };
    const VECTORS: usize = 5;

    /// Factors with `B^Q_bd = B^Q_db`, as integrals have it.
    fn factors() -> SlabFactors {
        let n = VECTORS;
        let fill = |len: usize, seed: f64| -> Vec<f64> {
            (0..len).map(|k| (seed + 0.41 * k as f64).sin()).collect()
        };
        let ov = [0, 1].map(|s| fill(n * SPACES.o[s] * SPACES.v[s], 0.3 + s as f64));
        let vv = [0, 1].map(|s| {
            let v = SPACES.v[s];
            let raw = fill(v * n * v, 1.7 + s as f64);
            let mut out = vec![0.0; v * n * v];
            for b in 0..v {
                for q in 0..n {
                    for d in 0..v {
                        out[(b * n + q) * v + d] =
                            raw[(b * n + q) * v + d] + raw[(d * n + q) * v + b];
                    }
                }
            }
            out
        });
        SlabFactors::new(SPACES, n, ov, vv)
    }

    /// `(p x | e y)` with `p`, `x` of spin `s` and `e`, `y` of spin `t`.
    fn chemist(f: &SlabFactors, s: usize, t: usize, [p, x, e, y]: [usize; 4]) -> f64 {
        let n = VECTORS;
        let (o, v, w) = (SPACES.o[s], SPACES.v[s], SPACES.v[t]);
        (0..n)
            .map(|q| f.ov[s][(q * o + p) * v + x] * f.vv[t][(e * n + q) * w + y])
            .sum()
    }

    /// Every pattern of every occupied spin orbital against the
    /// antisymmetrised integral written out, whatever the cache held.
    #[test]
    fn a_slab_holds_the_antisymmetrised_integrals_of_its_orbital() {
        let factors = factors();
        let mut cache = Cache::new(&factors);
        let triples = [
            [(0, 0), (1, 0), (2, 0)],
            [(0, 0), (1, 0), (1, 1)],
            [(2, 0), (0, 1), (1, 1)],
            [(0, 0), (2, 0), (0, 1)],
        ];
        let mut checked = 0;
        for wanted in triples {
            let before: Vec<_> = cache.slabs.iter().map(|s| s.orbital).collect();
            cache.load(&factors, wanted).expect("load");
            for (place, held) in before.iter().enumerate() {
                if held.is_some_and(|held| wanted.contains(&held)) {
                    assert_eq!(cache.slabs[place].orbital, *held, "a held slab was moved");
                }
            }
            for (p, sp) in wanted {
                for se in 0..2 {
                    for s1 in 0..2 {
                        for s2 in 0..2 {
                            let block = cache.block((p, sp), [se, s1, s2]);
                            if sp + se != s1 + s2 {
                                assert!(block.is_none());
                                continue;
                            }
                            let block = block.expect("a conserving pattern");
                            let v = SPACES.v;
                            for e in 0..v[se] {
                                for x1 in 0..v[s1] {
                                    for x2 in 0..v[s2] {
                                        let mut want = 0.0;
                                        if sp == s1 && se == s2 {
                                            want += chemist(&factors, sp, se, [p, x1, e, x2]);
                                        }
                                        if sp == s2 && se == s1 {
                                            want -= chemist(&factors, sp, se, [p, x2, e, x1]);
                                        }
                                        let got = block[(e * v[s1] + x1) * v[s2] + x2];
                                        assert!((got - want).abs() < 1e-13, "{got} {want}");
                                        checked += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 500);
        // An orbital that is not held has no block.
        assert!(cache.block((1, 0), [0, 0, 0]).is_none());
    }
}
