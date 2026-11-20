//! Spin sectors: the coordinates an excited state of definite spin is
//! solved in, and the map between them and spin-orbital vectors.
//!
//! The transformed Hamiltonian of a closed-shell ground state commutes with
//! total spin, so its singlet and triplet eigenvectors can be found
//! separately, each in a space a fraction the size of the spin-orbital one.
//! A sector is a parametrisation of the `M_S = 0` vectors of one spin by
//! amplitudes over *spatial* orbitals; a product with `H̄` expands the
//! parameters to a spin-orbital vector, multiplies, and reads the parameters
//! of the result back out. Because `H̄` maps a spin sector into itself, that
//! round trip is the restriction of `H̄` to the sector — nothing is
//! projected away.
//!
//! # Singlets
//!
//! The parametrisation of closed-shell coupled cluster itself: `r_i^a` for
//! `iα → aα` (and equally `iβ → aβ`), and `r_ij^ab` for `iα jβ → aα bβ` with
//! `r_ij^ab = r_ji^ba`. The same-spin doubles are not independent: they are
//! `r_ij^ab − r_ij^ba`. (The one combination of the six `M_S = 0`
//! determinants of four open shells that this excludes on top of the
//! triplets is the quintet.)
//!
//! # Triplets
//!
//! The `M_S = 0` component, which is odd under exchanging α and β:
//! `r_i^a` for `iα → aα` with `iβ → aβ` carrying `−r_i^a`; an opposite-spin
//! block `c_ij^ab` for `iα jβ → aα bβ` with `c_ij^ab = −c_ji^ba`; and a
//! same-spin block `d_ij^ab` for `iα jα → aα bα`, antisymmetric in each
//! pair, with `iβ jβ → aβ bβ` carrying `−d_ij^ab`. Here the two blocks are
//! independent. Every `M_S = 0` vector odd under spin exchange that singles
//! and doubles can form is a triplet, so no further condition is needed.

use qemicore_common::Result;

use super::Spin;
use super::hbar::spin_doubles;
use crate::cc::tensor::Tensor;

/// One spin sector over `o` occupied and `v` virtual spatial orbitals.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sector {
    pub(super) spin: Spin,
    pub(super) o: usize,
    pub(super) v: usize,
}

/// Which stored block of a sector's coordinates an element is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Block {
    /// `r_i^a`.
    Singles,
    /// The opposite-spin doubles `iα jβ → aα bβ`.
    Opposite,
    /// The same-spin doubles `iα jα → aα bα` (triplets only).
    Same,
}

impl Sector {
    fn ov(&self) -> usize {
        self.o * self.v
    }

    fn doubles(&self) -> usize {
        self.ov() * self.ov()
    }

    /// Stored coordinates: the singles and one (singlet) or two (triplet)
    /// whole `o²v²` doubles blocks.
    pub(super) fn len(&self) -> usize {
        match self.spin {
            Spin::Singlet => self.ov() + self.doubles(),
            Spin::Triplet => self.ov() + 2 * self.doubles(),
        }
    }

    /// Independent parameters: the number of states of this spin that
    /// singles and doubles span.
    pub(super) fn dimension(&self) -> usize {
        let ov = self.ov();
        match self.spin {
            Spin::Singlet => ov + ov * (ov + 1) / 2,
            Spin::Triplet => {
                ov + ov * (ov - 1) / 2 + (self.o * (self.o - 1) / 2) * (self.v * (self.v - 1) / 2)
            }
        }
    }

    /// The block and the four orbital indices `[i, j, a, b]` of a stored
    /// coordinate (`j` and `b` are zero for a single).
    pub(super) fn locate(&self, index: usize) -> (Block, [usize; 4]) {
        let (o, v) = (self.o, self.v);
        if index < self.ov() {
            return (Block::Singles, [index / v, 0, index % v, 0]);
        }
        let rest = index - self.ov();
        let block = if rest < self.doubles() {
            Block::Opposite
        } else {
            Block::Same
        };
        let k = rest % self.doubles();
        let (ij, ab) = (k / (v * v), k % (v * v));
        (block, [ij / o, ij % o, ab / v, ab % v])
    }

    /// The spin-orbital vector these coordinates stand for: singles
    /// `[2o, 2v]` and antisymmetric doubles `[2o, 2o, 2v, 2v]`.
    pub(super) fn expand(&self, x: &[f64]) -> Result<(Tensor, Tensor)> {
        let (o, v) = (self.o, self.v);
        let (singles, doubles) = x.split_at(self.ov());
        let beta = match self.spin {
            Spin::Singlet => 1.0,
            Spin::Triplet => -1.0,
        };
        let mut r1 = Tensor::zeros(&[2 * o, 2 * v]);
        for (ia, value) in singles.iter().enumerate() {
            let (i, a) = (ia / v, ia % v);
            r1.data_mut()[(2 * i) * 2 * v + 2 * a] = *value;
            r1.data_mut()[(2 * i + 1) * 2 * v + 2 * a + 1] = beta * value;
        }
        if self.spin == Spin::Singlet {
            return Ok((r1, spin_doubles(doubles, o, v)?));
        }
        let (c, d) = doubles.split_at(self.doubles());
        let at = |block: &[f64], i: usize, j: usize, a: usize, b: usize| {
            block[((i * o + j) * v + a) * v + b]
        };
        let mut data = Vec::with_capacity(16 * self.doubles());
        for i in 0..2 * o {
            for j in 0..2 * o {
                for a in 0..2 * v {
                    for b in 0..2 * v {
                        let (si, sj, sa, sb) = (i / 2, j / 2, a / 2, b / 2);
                        data.push(match (i % 2, j % 2, a % 2, b % 2) {
                            (0, 1, 0, 1) => at(c, si, sj, sa, sb),
                            (0, 1, 1, 0) => -at(c, si, sj, sb, sa),
                            (1, 0, 0, 1) => -at(c, sj, si, sa, sb),
                            (1, 0, 1, 0) => at(c, sj, si, sb, sa),
                            (0, 0, 0, 0) => at(d, si, sj, sa, sb),
                            (1, 1, 1, 1) => -at(d, si, sj, sa, sb),
                            _ => 0.0,
                        });
                    }
                }
            }
        }
        Ok((r1, Tensor::from_data(&[2 * o, 2 * o, 2 * v, 2 * v], data)?))
    }

    /// The coordinates of a spin-orbital vector that lies in this sector.
    pub(super) fn extract(&self, r1: &Tensor, r2: &Tensor) -> Vec<f64> {
        let (o, v) = (self.o, self.v);
        let mut x = Vec::with_capacity(self.len());
        for i in 0..o {
            for a in 0..v {
                x.push(r1.data()[(2 * i) * 2 * v + 2 * a]);
            }
        }
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        x.push(r2.at4(2 * i, 2 * j + 1, 2 * a, 2 * b + 1));
                    }
                }
            }
        }
        if self.spin == Spin::Triplet {
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            x.push(r2.at4(2 * i, 2 * j, 2 * a, 2 * b));
                        }
                    }
                }
            }
        }
        x
    }

    /// Impose the sector's permutational symmetry on stored coordinates:
    /// the part of `x` that stands for a vector of this spin.
    pub(super) fn project(&self, x: &mut [f64]) {
        let (o, v) = (self.o, self.v);
        let ov = self.ov();
        let index = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
        let pair_sign = match self.spin {
            Spin::Singlet => 1.0,
            Spin::Triplet => -1.0,
        };
        let (opposite, same) = x[ov..].split_at_mut(self.doubles());
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let (p, q) = (index(i, j, a, b), index(j, i, b, a));
                        if p <= q {
                            let mean = 0.5 * (opposite[p] + pair_sign * opposite[q]);
                            opposite[p] = mean;
                            opposite[q] = pair_sign * mean;
                        }
                    }
                }
            }
        }
        if self.spin == Spin::Triplet {
            for i in 0..o {
                for j in 0..=i {
                    for a in 0..v {
                        for b in 0..=a {
                            let value = 0.25
                                * (same[index(i, j, a, b)]
                                    - same[index(j, i, a, b)]
                                    - same[index(i, j, b, a)]
                                    + same[index(j, i, b, a)]);
                            same[index(i, j, a, b)] = value;
                            same[index(j, i, b, a)] = value;
                            same[index(j, i, a, b)] = -value;
                            same[index(i, j, b, a)] = -value;
                        }
                    }
                }
            }
        }
    }

    /// Orbital-energy differences, the approximate diagonal of `H̄` in these
    /// coordinates: `ε_a − ε_i` and `ε_a + ε_b − ε_i − ε_j`.
    pub(super) fn diagonal(&self, eo: &[f64], ev: &[f64]) -> Vec<f64> {
        (0..self.len())
            .map(|index| match self.locate(index) {
                (Block::Singles, [i, _, a, _]) => ev[a] - eo[i],
                (_, [i, j, a, b]) => ev[a] + ev[b] - eo[i] - eo[j],
            })
            .collect()
    }

    /// One symmetry-adapted unit vector per independent doubles parameter,
    /// as the stored index of its representative element, ordered by the
    /// diagonal (ties by index): the doubles guesses, lowest first.
    pub(super) fn doubles_guesses(&self, diagonal: &[f64]) -> Vec<usize> {
        let ov = self.ov();
        let mut representatives: Vec<usize> = (ov..self.len())
            .filter(|&index| {
                let (block, [i, j, a, b]) = self.locate(index);
                let (ia, jb) = (i * self.v + a, j * self.v + b);
                match (self.spin, block) {
                    (Spin::Singlet, _) => ia <= jb,
                    (Spin::Triplet, Block::Same) => i < j && a < b,
                    (Spin::Triplet, _) => ia < jb,
                }
            })
            .collect();
        representatives.sort_by(|&p, &q| diagonal[p].total_cmp(&diagonal[q]).then(p.cmp(&q)));
        representatives
    }

    /// The unit vector with a one at `index`, projected onto the sector.
    pub(super) fn unit(&self, index: usize) -> Vec<f64> {
        let mut x = vec![0.0; self.len()];
        x[index] = 1.0;
        self.project(&mut x);
        x
    }

    /// The norm a vector of this sector has over the distinct spin-orbital
    /// excitations it stands for (`i < j`, `a < b` for the doubles), split
    /// into its singles and doubles parts: `(‖R₁‖², ‖R₂‖²)`.
    pub(super) fn weights(&self, x: &[f64]) -> Result<(f64, f64)> {
        let (r1, r2) = self.expand(x)?;
        let (mut singles, mut doubles) = (0.0, 0.0);
        for value in r1.data() {
            singles += value * value;
        }
        for value in r2.data() {
            doubles += value * value;
        }
        Ok((singles, 0.25 * doubles))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc::eom::hbar::dot;

    fn filled(n: usize, seed: f64) -> Vec<f64> {
        (0..n).map(|k| (seed + 0.731 * k as f64).sin()).collect()
    }

    #[test]
    fn a_projected_vector_expands_to_an_antisymmetric_one_and_comes_back() {
        for spin in [Spin::Singlet, Spin::Triplet] {
            for (o, v) in [(1, 1), (1, 3), (2, 2), (3, 2)] {
                let sector = Sector { spin, o, v };
                let mut x = filled(sector.len(), 0.4);
                sector.project(&mut x);
                let again = {
                    let mut y = x.clone();
                    sector.project(&mut y);
                    y
                };
                assert!(x.iter().zip(&again).all(|(p, q)| (p - q).abs() < 1e-15));
                let (r1, r2) = sector.expand(&x).expect("expand");
                for (from, sign) in [("jiab", 1.0), ("ijba", 1.0), ("jiba", -1.0)] {
                    let mut sum = r2.permuted(from, "ijab").expect("permute");
                    sum.add(sign, &r2).expect("add");
                    assert!(sum.max_abs() < 1e-15, "{spin:?} {o} {v} {from}");
                }
                let back = sector.extract(&r1, &r2);
                assert!(x.iter().zip(&back).all(|(p, q)| (p - q).abs() < 1e-15));
                // Spin exchange (every index 2p+σ → 2p+1−σ) is +1 on a
                // singlet and −1 on the M_S = 0 triplet.
                let parity = if spin == Spin::Singlet { 1.0 } else { -1.0 };
                for i in 0..2 * o {
                    for a in 0..2 * v {
                        let flipped = r1.data()[(i ^ 1) * 2 * v + (a ^ 1)];
                        assert!((r1.data()[i * 2 * v + a] - parity * flipped).abs() < 1e-15);
                        for j in 0..2 * o {
                            for b in 0..2 * v {
                                let flipped = r2.at4(i ^ 1, j ^ 1, a ^ 1, b ^ 1);
                                assert!((r2.at4(i, j, a, b) - parity * flipped).abs() < 1e-15);
                            }
                        }
                    }
                }
            }
        }
    }

    /// The independent parameters are counted by the rank of the projector:
    /// the unit guesses are orthogonal, non-zero, and as many as
    /// `dimension` says.
    #[test]
    fn the_guesses_are_a_basis_of_the_sector() {
        for spin in [Spin::Singlet, Spin::Triplet] {
            for (o, v) in [(1, 1), (1, 3), (2, 2), (2, 3)] {
                let sector = Sector { spin, o, v };
                let eo: Vec<f64> = (0..o).map(|i| -1.0 - 0.1 * i as f64).collect();
                let ev: Vec<f64> = (0..v).map(|a| 0.5 + 0.2 * a as f64).collect();
                let diagonal = sector.diagonal(&eo, &ev);
                let guesses = sector.doubles_guesses(&diagonal);
                assert_eq!(
                    guesses.len() + o * v,
                    sector.dimension(),
                    "{spin:?} {o} {v}"
                );
                assert!(guesses.windows(2).all(|w| diagonal[w[0]] <= diagonal[w[1]]));
                let units: Vec<Vec<f64>> = guesses.iter().map(|&g| sector.unit(g)).collect();
                for (p, u) in units.iter().enumerate() {
                    let norm: f64 = u.iter().map(|x| x * x).sum();
                    assert!(norm > 0.2, "{spin:?} {o} {v} guess {p} vanishes");
                    for w in &units[..p] {
                        let overlap: f64 = u.iter().zip(w).map(|(x, y)| x * y).sum();
                        assert!(overlap.abs() < 1e-15);
                    }
                }
                // A projected vector has no component outside their span
                // plus the singles.
                let mut x = filled(sector.len(), 1.9);
                sector.project(&mut x);
                for u in &units {
                    let norm: f64 = u.iter().map(|y| y * y).sum();
                    let overlap: f64 = u.iter().zip(&x).map(|(y, z)| y * z).sum();
                    for (z, y) in x.iter_mut().zip(u) {
                        *z -= overlap / norm * y;
                    }
                }
                assert!(x[o * v..].iter().all(|z| z.abs() < 1e-14));
            }
        }
    }

    #[test]
    fn weights_count_each_distinct_spin_orbital_excitation_once() {
        // One singlet single i → a is (iα→aα + iβ→aβ): two determinants.
        let sector = Sector {
            spin: Spin::Singlet,
            o: 2,
            v: 2,
        };
        let mut x = vec![0.0; sector.len()];
        x[1] = 1.0;
        assert_eq!(sector.weights(&x).expect("weights"), (2.0, 0.0));
        // The closed-shell double i i → a a is one determinant.
        let x = sector.unit(sector.ov());
        assert_eq!(sector.weights(&x).expect("weights"), (0.0, 1.0));
        // And the weight is the spin-orbital inner product with itself.
        let mut x = filled(sector.len(), 0.3);
        sector.project(&mut x);
        let (r1, r2) = sector.expand(&x).expect("expand");
        let (singles, doubles) = sector.weights(&x).expect("weights");
        assert!((singles - dot(&r1, &r1)).abs() < 1e-14);
        assert!((doubles - 0.25 * dot(&r2, &r2)).abs() < 1e-14);
    }
}
