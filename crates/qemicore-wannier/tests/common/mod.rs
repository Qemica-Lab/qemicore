//! Shared builders for the integration tests: lattices, and a tight-binding
//! model whose Bloch states are written directly in plane waves, so that the
//! exact Wannier gauge, hoppings and overlaps are known without any
//! electronic-structure calculation.
#![allow(
    dead_code,
    unreachable_pub,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "each integration test uses its own part of this module, on small fixed tables"
)]

use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::Lattice;
use qemicore_tensor::{complex::Complex, dense::Matrix, hermitian};
use qemicore_wannier::{CMatrix, bloch::Bloch};

/// Lattice from Cartesian rows in Bohr.
pub fn lattice(vectors: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap()
}

/// Simple cubic cell.
pub fn cubic(a: f64) -> Lattice {
    lattice([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]])
}

/// Face-centred-cubic primitive vectors for conventional constant `a`.
pub fn fcc(a: f64) -> Lattice {
    let h = 0.5 * a;
    lattice([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])
}

/// Body-centred-cubic primitive vectors for conventional constant `a`.
pub fn bcc(a: f64) -> Lattice {
    let h = 0.5 * a;
    lattice([[-h, h, h], [h, -h, h], [h, h, -h]])
}

/// Hexagonal primitive vectors.
pub fn hexagonal(a: f64, c: f64) -> Lattice {
    let r = 0.5 * a * 3.0_f64.sqrt();
    lattice([[0.5 * a, -r, 0.0], [0.5 * a, r, 0.0], [0.0, 0.0, c]])
}

/// A deterministic stream of numbers in `[0, 1)`.
pub struct Stream(pub u64);

impl Stream {
    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

/// A random unitary matrix: the eigenvectors of a random Hermitian matrix.
pub fn random_unitary(ctx: &Ctx, n: usize, stream: &mut Stream) -> CMatrix {
    let mut h = Matrix::<Complex>::zeros(n, n);
    for i in 0..n {
        h.set(i, i, Complex::real(stream.next()));
        for j in 0..i {
            let z = Complex::new(stream.next() - 0.5, stream.next() - 0.5);
            h.set(i, j, z);
            h.set(j, i, z.conj());
        }
    }
    hermitian::eigh(ctx, &h).unwrap().1
}

/// One s-like Gaussian orbital `exp(−r²/2σ²)` of the model.
#[derive(Clone, Copy)]
pub struct Orbital {
    /// Fractional centre.
    pub centre: [f64; 3],
    /// Width `σ` in Bohr.
    pub width: f64,
}

/// A tight-binding model on a simple cubic lattice.
pub struct Model {
    /// Lattice constant in Bohr.
    pub a: f64,
    /// Mesh divisions.
    pub mesh: [usize; 3],
    /// Plane waves `|n_i| ≤ nmax` at every mesh point.
    pub nmax: i32,
    /// The orbitals.
    pub orbitals: Vec<Orbital>,
    /// `t_ij(R)` as `(R, row-major J×J)`; the list must contain `−R` with the
    /// conjugate transpose for the Hamiltonian to be Hermitian.
    pub hoppings: Vec<([i32; 3], Vec<Complex>)>,
    /// Seed of the random phases given to the eigenstates.
    pub seed: u64,
    /// FFT box per axis; `None` takes the smallest that holds the plane waves.
    pub grid: Option<usize>,
}

/// What the model produces.
pub struct Built {
    /// The eigenstates, in a random phase gauge.
    pub bloch: Bloch,
    /// `C(k)`: eigenvectors of the model Hamiltonian in the orbital basis,
    /// including the random phases.
    pub eigenvectors: Vec<CMatrix>,
    /// Per mesh point and orbital: the Löwdin-orthonormalised Bloch sum.
    pub orbitals: Vec<Vec<Vec<Complex>>>,
}

impl Model {
    pub fn kpoint(&self, index: usize) -> [f64; 3] {
        let m = self.mesh;
        [
            (index / (m[1] * m[2])) as f64 / m[0] as f64,
            ((index / m[2]) % m[1]) as f64 / m[1] as f64,
            (index % m[2]) as f64 / m[2] as f64,
        ]
    }

    pub fn modes(&self) -> Vec<[i32; 3]> {
        let mut out = Vec::new();
        for n0 in -self.nmax..=self.nmax {
            for n1 in -self.nmax..=self.nmax {
                for n2 in -self.nmax..=self.nmax {
                    out.push([n0, n1, n2]);
                }
            }
        }
        out
    }

    /// The model Hamiltonian `H_ij(k) = Σ_R t_ij(R) exp(2πi k·R)`.
    pub fn hamiltonian(&self, k: [f64; 3]) -> CMatrix {
        let count = self.orbitals.len();
        let mut h = Matrix::<Complex>::zeros(count, count);
        for (r, block) in &self.hoppings {
            let angle = std::f64::consts::TAU
                * (k[0] * f64::from(r[0]) + k[1] * f64::from(r[1]) + k[2] * f64::from(r[2]));
            let phase = Complex::new(angle.cos(), angle.sin());
            for i in 0..count {
                for j in 0..count {
                    h.set(i, j, h.get(i, j) + block[i * count + j] * phase);
                }
            }
        }
        // Exactly Hermitian for the eigensolver.
        let mut exact = Matrix::<Complex>::zeros(count, count);
        for i in 0..count {
            exact.set(i, i, Complex::real(h.get(i, i).re));
            for j in 0..i {
                let z = (h.get(i, j) + h.get(j, i).conj()).scale(0.5);
                exact.set(i, j, z);
                exact.set(j, i, z.conj());
            }
        }
        exact
    }

    /// The model bands at `k`, ascending.
    pub fn bands(&self, ctx: &Ctx, k: [f64; 3]) -> Vec<f64> {
        hermitian::eigh(ctx, &self.hamiltonian(k)).unwrap().0
    }

    /// Unnormalised Bloch sum of orbital `j` at `k`: `exp(−σ²q²/2) exp(−i q·τ)`.
    pub fn bloch_sum(&self, k: [f64; 3], j: usize, modes: &[[i32; 3]]) -> Vec<Complex> {
        let orbital = self.orbitals[j];
        let unit = std::f64::consts::TAU / self.a;
        modes
            .iter()
            .map(|n| {
                let s: [f64; 3] = std::array::from_fn(|x| f64::from(n[x]) + k[x]);
                let q2 = unit * unit * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
                let angle = std::f64::consts::TAU
                    * (s[0] * orbital.centre[0]
                        + s[1] * orbital.centre[1]
                        + s[2] * orbital.centre[2]);
                Complex::new(angle.cos(), -angle.sin())
                    .scale((-0.5 * orbital.width * orbital.width * q2).exp())
            })
            .collect()
    }

    pub fn build(&self, ctx: &Ctx) -> Built {
        let modes = self.modes();
        self.build_on(ctx, |_| modes.clone())
    }

    /// The plane waves of mesh point `index` whose `k + n` lies in the box
    /// `[−nmax − ½, nmax + ½)` on every axis: as many at every mesh point,
    /// and, on a mesh with an odd number of divisions per axis (so that no
    /// `k + n` sits on the boundary), the set at `−k` is the negative of the
    /// set at `k`. With real hoppings the states then have time-reversal
    /// symmetry exactly, which the fixed box of [`Self::modes`] breaks.
    pub fn centred_modes(&self, index: usize) -> Vec<[i32; 3]> {
        assert!(
            self.mesh.iter().all(|n| n % 2 == 1),
            "an odd mesh is required"
        );
        let k = self.kpoint(index);
        let half = f64::from(self.nmax) + 0.5;
        let range = |axis: usize| -> Vec<i32> {
            (-self.nmax - 1..=self.nmax + 1)
                .filter(|&n| {
                    let p = k[axis] + f64::from(n);
                    -half <= p && p < half
                })
                .collect()
        };
        let mut out = Vec::new();
        for n0 in range(0) {
            for n1 in range(1) {
                for n2 in range(2) {
                    out.push([n0, n1, n2]);
                }
            }
        }
        out
    }

    /// [`Self::build`] on the centred plane waves of [`Self::centred_modes`];
    /// the grid must be given and hold `|n| ≤ nmax + 1`.
    pub fn build_centred(&self, ctx: &Ctx) -> Built {
        assert!(self.grid.is_some_and(|g| g > 2 * (self.nmax as usize + 1)));
        self.build_on(ctx, |index| self.centred_modes(index))
    }

    fn build_on(&self, ctx: &Ctx, modes_of: impl Fn(usize) -> Vec<[i32; 3]>) -> Built {
        let count = self.orbitals.len();
        let points = self.mesh[0] * self.mesh[1] * self.mesh[2];
        let mut stream = Stream(self.seed);
        let (mut eigenvalues, mut coefficients, mut eigenvectors, mut orbitals) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut all_modes = Vec::with_capacity(points);
        for index in 0..points {
            let k = self.kpoint(index);
            let modes = modes_of(index);
            let sums: Vec<Vec<Complex>> =
                (0..count).map(|j| self.bloch_sum(k, j, &modes)).collect();
            // S^{-1/2} of the overlap of the Bloch sums.
            let mut overlap = Matrix::<Complex>::zeros(count, count);
            for i in 0..count {
                for j in 0..=i {
                    let mut total = Complex::ZERO;
                    for (x, y) in sums[i].iter().zip(&sums[j]) {
                        total += x.conj() * *y;
                    }
                    if i == j {
                        overlap.set(i, i, Complex::real(total.re));
                    } else {
                        overlap.set(i, j, total);
                        overlap.set(j, i, total.conj());
                    }
                }
            }
            let (values, vectors) = hermitian::eigh(ctx, &overlap).unwrap();
            let mut inverse_root = Matrix::<Complex>::zeros(count, count);
            for i in 0..count {
                for j in 0..count {
                    let mut total = Complex::ZERO;
                    for (l, value) in values.iter().enumerate() {
                        total += (vectors.get(i, l) * vectors.get(j, l).conj())
                            .scale(1.0 / value.sqrt());
                    }
                    inverse_root.set(i, j, total);
                }
            }
            let orthonormal: Vec<Vec<Complex>> = (0..count)
                .map(|j| {
                    (0..modes.len())
                        .map(|g| {
                            let mut total = Complex::ZERO;
                            for i in 0..count {
                                total += sums[i][g] * inverse_root.get(i, j);
                            }
                            total
                        })
                        .collect()
                })
                .collect();
            let (energies, mut c) = hermitian::eigh(ctx, &self.hamiltonian(k)).unwrap();
            for n in 0..count {
                let theta = std::f64::consts::TAU * stream.next();
                let phase = Complex::new(theta.cos(), theta.sin());
                for i in 0..count {
                    c.set(i, n, c.get(i, n) * phase);
                }
            }
            let states: Vec<Vec<Complex>> = (0..count)
                .map(|n| {
                    (0..modes.len())
                        .map(|g| {
                            let mut total = Complex::ZERO;
                            for j in 0..count {
                                total += orthonormal[j][g] * c.get(j, n);
                            }
                            total
                        })
                        .collect()
                })
                .collect();
            eigenvalues.push(energies);
            coefficients.push(states);
            eigenvectors.push(c);
            orbitals.push(orthonormal);
            all_modes.push(modes);
        }
        let side = (2 * self.nmax + 2) as usize;
        // The next size with factors 2, 3, 5 only.
        let grid = (side..side + 64).find(|&n| {
            let mut m = n;
            for p in [2, 3, 5] {
                while m % p == 0 {
                    m /= p;
                }
            }
            m == 1
        });
        let grid = [self.grid.unwrap_or_else(|| grid.unwrap()); 3];
        let bloch = Bloch::new(
            ctx,
            cubic(self.a),
            self.mesh,
            grid,
            eigenvalues,
            vec![vec![1.0; count]; points],
            all_modes,
            coefficients,
        )
        .unwrap();
        Built {
            bloch,
            eigenvectors,
            orbitals,
        }
    }
}

/// `Bloch` states of `bloch` with a unitary applied to the bands at every mesh
/// point: new state `n` is `Σ_m old_m rotation[k](m, n)`. The eigenvalues are
/// kept only to satisfy the constructor.
pub fn rotated(ctx: &Ctx, bloch: &Bloch, rotations: &[CMatrix]) -> Bloch {
    let points = bloch.kpoints();
    let bands = bloch.bands();
    let coefficients = (0..points)
        .map(|k| {
            (0..bands)
                .map(|n| {
                    (0..bloch.modes(k).len())
                        .map(|g| {
                            let mut total = Complex::ZERO;
                            for m in 0..bands {
                                total += bloch.coefficients(k, m)[g] * rotations[k].get(m, n);
                            }
                            total
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    Bloch::new(
        ctx,
        *bloch.lattice(),
        bloch.mesh(),
        bloch.grid(),
        (0..points).map(|k| bloch.eigenvalues(k).to_vec()).collect(),
        (0..points).map(|k| bloch.occupations(k).to_vec()).collect(),
        (0..points).map(|k| bloch.modes(k).to_vec()).collect(),
        coefficients,
    )
    .unwrap()
}

/// The states of `bloch` with other occupations: `occupation(k, band)`.
pub fn occupied(ctx: &Ctx, bloch: &Bloch, occupation: impl Fn(usize, usize) -> f64) -> Bloch {
    let points = bloch.kpoints();
    let bands = bloch.bands();
    Bloch::new(
        ctx,
        *bloch.lattice(),
        bloch.mesh(),
        bloch.grid(),
        (0..points).map(|k| bloch.eigenvalues(k).to_vec()).collect(),
        (0..points)
            .map(|k| (0..bands).map(|n| occupation(k, n)).collect())
            .collect(),
        (0..points).map(|k| bloch.modes(k).to_vec()).collect(),
        (0..points)
            .map(|k| {
                (0..bands)
                    .map(|n| bloch.coefficients(k, n).to_vec())
                    .collect()
            })
            .collect(),
    )
    .unwrap()
}

/// Mesh point `k + q` and the reciprocal vector `G₀` with
/// `k + q = k' + G₀`, by integer arithmetic on the mesh coordinates.
pub fn folded(mesh: [usize; 3], k: usize, q: usize) -> (usize, [i32; 3]) {
    let split = |index: usize| {
        [
            index / (mesh[1] * mesh[2]),
            (index / mesh[2]) % mesh[1],
            index % mesh[2],
        ]
    };
    let (a, b) = (split(k), split(q));
    let mut index = 0;
    let mut shift = [0; 3];
    for axis in 0..3 {
        let total = a[axis] + b[axis];
        index = index * mesh[axis] + total % mesh[axis];
        shift[axis] = (total / mesh[axis]) as i32;
    }
    (index, shift)
}

/// Where every plane wave of every mesh point sits in its list.
pub fn mode_tables(bloch: &Bloch) -> Vec<std::collections::HashMap<[i32; 3], usize>> {
    (0..bloch.kpoints())
        .map(|k| {
            bloch
                .modes(k)
                .iter()
                .enumerate()
                .map(|(index, mode)| (*mode, index))
                .collect()
        })
        .collect()
}

/// `M^{nm}_G(k,q) = Σ_{G₁} c_nk(G₁)* c_m,k'(G₁ + G + G₀)`: the matrix element
/// of `exp(−i(q+G)·r)` by a direct sum over plane-wave coefficients, with
/// the tables of [`mode_tables`].
pub fn direct_element(
    bloch: &Bloch,
    tables: &[std::collections::HashMap<[i32; 3], usize>],
    (k, n): (usize, usize),
    (q, m): (usize, usize),
    g: [i32; 3],
) -> Complex {
    let (other, shift) = folded(bloch.mesh(), k, q);
    let (left, right) = (bloch.coefficients(k, n), bloch.coefficients(other, m));
    let mut total = Complex::ZERO;
    for (index, mode) in bloch.modes(k).iter().enumerate() {
        let moved = [
            mode[0] + g[0] + shift[0],
            mode[1] + g[1] + shift[1],
            mode[2] + g[2] + shift[2],
        ];
        if let Some(&partner) = tables[other].get(&moved) {
            total += left[index].conj() * right[partner];
        }
    }
    total
}

/// The static polarisation at mesh point `q` in the basis `vectors`, by the
/// textbook double sum over **all ordered pairs** of the lowest `bands`
/// states with different occupations, skipping pairs with both bands in
/// `target`: `(2/N_kΩ) Σ (f_i − f_j)/(ε_i − ε_j) M_G M_{G'}*`. Written without
/// transforms and without the forward/reverse identity of the crate.
pub fn dense_polarisation(
    bloch: &Bloch,
    bands: usize,
    target: &[usize],
    q: usize,
    vectors: &[[i32; 3]],
) -> CMatrix {
    let tables = mode_tables(bloch);
    let size = vectors.len();
    let mut out = Matrix::<Complex>::zeros(size, size);
    for k in 0..bloch.kpoints() {
        let (other, _) = folded(bloch.mesh(), k, q);
        for n in 0..bands {
            for m in 0..bands {
                if target.contains(&n) && target.contains(&m) {
                    continue;
                }
                let difference = bloch.occupations(k)[n] - bloch.occupations(other)[m];
                if difference == 0.0 {
                    continue;
                }
                let weight = difference / (bloch.eigenvalues(k)[n] - bloch.eigenvalues(other)[m]);
                let elements: Vec<Complex> = vectors
                    .iter()
                    .map(|g| direct_element(bloch, &tables, (k, n), (q, m), *g))
                    .collect();
                for column in 0..size {
                    for row in 0..size {
                        let term = (elements[row] * elements[column].conj()).scale(weight);
                        out.set(row, column, out.get(row, column) + term);
                    }
                }
            }
        }
    }
    let prefactor = 2.0 / (bloch.kpoints() as f64 * bloch.cell().volume());
    for column in 0..size {
        for row in 0..size {
            out.set(row, column, out.get(row, column).scale(prefactor));
        }
    }
    out
}

/// The projected constrained polarisation by the double sum over all ordered
/// pairs: every term weighted by `1 − p_{n,k} p_{m,k+q}` with the weights
/// `weights[k][n]` of the states in the subspace (Şaşıoğlu, Friedrich and
/// Blügel). Written from the definition, without the crate's forward pairs.
pub fn dense_projected_polarisation(
    bloch: &Bloch,
    bands: usize,
    weights: &[Vec<f64>],
    q: usize,
    vectors: &[[i32; 3]],
) -> CMatrix {
    let tables = mode_tables(bloch);
    let size = vectors.len();
    let mut out = Matrix::<Complex>::zeros(size, size);
    for k in 0..bloch.kpoints() {
        let (other, _) = folded(bloch.mesh(), k, q);
        for n in 0..bands {
            for m in 0..bands {
                let difference = bloch.occupations(k)[n] - bloch.occupations(other)[m];
                if difference == 0.0 {
                    continue;
                }
                let share = 1.0 - weights[k][n] * weights[other][m];
                let weight =
                    share * difference / (bloch.eigenvalues(k)[n] - bloch.eigenvalues(other)[m]);
                let elements: Vec<Complex> = vectors
                    .iter()
                    .map(|g| direct_element(bloch, &tables, (k, n), (q, m), *g))
                    .collect();
                for column in 0..size {
                    for row in 0..size {
                        let term = (elements[row] * elements[column].conj()).scale(weight);
                        out.set(row, column, out.get(row, column) + term);
                    }
                }
            }
        }
    }
    let prefactor = 2.0 / (bloch.kpoints() as f64 * bloch.cell().volume());
    for column in 0..size {
        for row in 0..size {
            out.set(row, column, out.get(row, column).scale(prefactor));
        }
    }
    out
}

/// `1/z`.
pub fn reciprocal(z: Complex) -> Complex {
    z.conj().scale(1.0 / z.norm_sqr())
}

/// Solve `a x = b` for a square complex `a` by Gaussian elimination with
/// partial pivoting: no symmetry of `a` is used.
pub fn solve(a: &CMatrix, b: &CMatrix) -> CMatrix {
    let n = a.rows();
    let columns = b.cols();
    let mut m: Vec<Vec<Complex>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| a.get(i, j))
                .chain((0..columns).map(|j| b.get(i, j)))
                .collect()
        })
        .collect();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&p, &q| m[p][column].abs().total_cmp(&m[q][column].abs()))
            .unwrap();
        m.swap(column, pivot);
        let inverse = reciprocal(m[column][column]);
        for row in column + 1..n {
            let factor = m[row][column] * inverse;
            for k in column..n + columns {
                let update = m[column][k] * factor;
                m[row][k] = m[row][k] - update;
            }
        }
    }
    let mut x = Matrix::<Complex>::zeros(n, columns);
    for j in 0..columns {
        for row in (0..n).rev() {
            let mut total = m[row][n + j];
            for k in row + 1..n {
                total = total - m[row][k] * x.get(k, j);
            }
            x.set(row, j, total * reciprocal(m[row][row]));
        }
    }
    x
}

/// The unsymmetrised dense route to a screened interaction at mesh point `q`:
/// `W = (1 − v P)⁻¹ v` with `v = 4π/|q+G|²` computed here from the cell, and
/// `v = 0` at `q + G = 0`, whose term is the Madelung term of the assembly.
/// Returns `(W, v)`.
pub fn dense_screened(
    bloch: &Bloch,
    q: usize,
    vectors: &[[i32; 3]],
    p: &CMatrix,
) -> (CMatrix, Vec<f64>) {
    let size = vectors.len();
    let cell = bloch.cell();
    let kq = bloch.kpoint(q);
    let v: Vec<f64> = vectors
        .iter()
        .map(|g| {
            let w = cell.reciprocal([
                kq[0] + f64::from(g[0]),
                kq[1] + f64::from(g[1]),
                kq[2] + f64::from(g[2]),
            ]);
            let square = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
            if square > 1e-12 {
                4.0 * std::f64::consts::PI / square
            } else {
                0.0
            }
        })
        .collect();
    let mut epsilon = Matrix::<Complex>::identity(size);
    let mut bare = Matrix::<Complex>::zeros(size, size);
    for i in 0..size {
        bare.set(i, i, Complex::real(v[i]));
        for j in 0..size {
            epsilon.set(i, j, epsilon.get(i, j) - p.get(i, j).scale(v[i]));
        }
    }
    (solve(&epsilon, &bare), v)
}

/// Five s orbitals in a cubic cell with complex hoppings, so that the model
/// has no time-reversal symmetry: two low bands separated by a gap from
/// three high ones. Plane waves `|n_i| ≤ nmax`, on the smallest cell grid
/// that holds products of two states.
pub fn five(mesh: [usize; 3], nmax: i32) -> Model {
    let count = 5;
    let mut stream = Stream(77);
    let onsite = [-1.0, -0.6, 0.4, 0.8, 1.5];
    let mut home = vec![Complex::ZERO; count * count];
    for i in 0..count {
        home[i * count + i] = Complex::real(onsite[i]);
        for j in 0..i {
            let z = Complex::new(stream.next() - 0.5, stream.next() - 0.5).scale(0.12);
            home[i * count + j] = z;
            home[j * count + i] = z.conj();
        }
    }
    let mut hoppings = vec![([0, 0, 0], home)];
    for r in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
        let block: Vec<Complex> = (0..count * count)
            .map(|_| Complex::new(stream.next() - 0.5, stream.next() - 0.5).scale(0.08))
            .collect();
        let mut adjoint = vec![Complex::ZERO; count * count];
        for i in 0..count {
            for j in 0..count {
                adjoint[i * count + j] = block[j * count + i].conj();
            }
        }
        hoppings.push((r, block));
        hoppings.push((r.map(|x: i32| -x), adjoint));
    }
    Model {
        a: 5.0,
        mesh,
        nmax,
        orbitals: [
            ([0.0, 0.0, 0.0], 0.8),
            ([0.5, 0.0, 0.0], 0.7),
            ([0.0, 0.5, 0.0], 0.9),
            ([0.0, 0.0, 0.5], 0.75),
            ([0.5, 0.5, 0.5], 0.85),
        ]
        .map(|(centre, width)| Orbital { centre, width })
        .to_vec(),
        hoppings,
        seed: 31,
        grid: Some(4 * nmax as usize + 4),
    }
}

/// The Fermi–Dirac occupation `1/(exp((ε − μ)/σ) + 1)`, written here.
pub fn fermi(energy: f64, mu: f64, width: f64) -> f64 {
    1.0 / (((energy - mu) / width).exp() + 1.0)
}

/// `∂f/∂ε = −f(1 − f)/σ` of [`fermi`].
pub fn fermi_slope(energy: f64, mu: f64, width: f64) -> f64 {
    let f = fermi(energy, mu, width);
    -f * (1.0 - f) / width
}

/// `P_{GG'}(q, iω)` by the double sum over **all ordered pairs** `i ≠ j`
/// of the lowest `bands` states, and at `q = 0` each state with itself, of
/// `(2/N_kΩ) (f_i − f_j)/(ε_i − ε_j + iω) M_G M_{G'}*`, skipping pairs with
/// both bands in `target` and pairs of two full or two empty states (to
/// `1e-8`, the documented class rule; a state with itself only when it is
/// partially filled). With a Fermi–Dirac smearing
/// `(μ, σ)`, a pair of equal energies (to `1e-9` Ha) and a state with itself
/// take the limit `∂f/∂ε` at `ω = 0` and zero at `ω > 0`; without one they
/// are skipped. A general complex matrix: no Hermiticity, no forward/reverse
/// identity, no time-reversal symmetry is assumed.
#[allow(clippy::too_many_arguments)] // One element of the definition: its inputs are these.
pub fn dense_response(
    bloch: &Bloch,
    bands: usize,
    target: &[usize],
    q: usize,
    vectors: &[[i32; 3]],
    omega: f64,
    smearing: Option<(f64, f64)>,
) -> CMatrix {
    let tables = mode_tables(bloch);
    let size = vectors.len();
    let class = |f: f64| {
        if f.abs() <= 1e-8 {
            0
        } else if (f - 1.0).abs() <= 1e-8 {
            2
        } else {
            1
        }
    };
    let mut out = Matrix::<Complex>::zeros(size, size);
    for k in 0..bloch.kpoints() {
        let (other, _) = folded(bloch.mesh(), k, q);
        for n in 0..bands {
            for m in 0..bands {
                if target.contains(&n) && target.contains(&m) {
                    continue;
                }
                let (f_n, f_m) = (bloch.occupations(k)[n], bloch.occupations(other)[m]);
                let (e_n, e_m) = (bloch.eigenvalues(k)[n], bloch.eigenvalues(other)[m]);
                let itself = k == other && n == m;
                // Two full or two empty states, or a full or empty state
                // with itself, form no pair.
                if class(f_n) == class(f_m) && class(f_n) != 1 {
                    continue;
                }
                let weight = match smearing {
                    Some((mu, width)) if itself || (e_n - e_m).abs() < 1e-9 => {
                        if omega == 0.0 {
                            Complex::real(fermi_slope(0.5 * (e_n + e_m), mu, width))
                        } else {
                            Complex::ZERO
                        }
                    }
                    None if itself || f_n == f_m => continue,
                    _ => Complex::real(f_n - f_m) * reciprocal(Complex::new(e_n - e_m, omega)),
                };
                let elements: Vec<Complex> = vectors
                    .iter()
                    .map(|g| direct_element(bloch, &tables, (k, n), (q, m), *g))
                    .collect();
                for column in 0..size {
                    for row in 0..size {
                        let term = elements[row] * elements[column].conj() * weight;
                        out.set(row, column, out.get(row, column) + term);
                    }
                }
            }
        }
    }
    let prefactor = 2.0 / (bloch.kpoints() as f64 * bloch.cell().volume());
    for column in 0..size {
        for row in 0..size {
            out.set(row, column, out.get(row, column).scale(prefactor));
        }
    }
    out
}

/// The Hermitian and anti-Hermitian parts `(A + A†)/2`, `(A − A†)/2` of a
/// square matrix.
pub fn split_hermitian(a: &CMatrix) -> (CMatrix, CMatrix) {
    let n = a.rows();
    let (mut even, mut odd) = (
        Matrix::<Complex>::zeros(n, n),
        Matrix::<Complex>::zeros(n, n),
    );
    for column in 0..n {
        for row in 0..n {
            let (x, y) = (a.get(row, column), a.get(column, row).conj());
            even.set(row, column, (x + y).scale(0.5));
            odd.set(row, column, (x - y).scale(0.5));
        }
    }
    (even, odd)
}

/// Largest modulus of an element of `a − b` and of `b`.
pub fn deviation(a: &CMatrix, b: &CMatrix) -> (f64, f64) {
    let (mut worst, mut largest) = (0.0_f64, 0.0_f64);
    for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
        worst = worst.max((*x - *y).abs());
        largest = largest.max(y.abs());
    }
    (worst, largest)
}
