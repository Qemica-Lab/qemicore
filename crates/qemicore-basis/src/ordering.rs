//! Canonical AO ordering, normalization, and frozen-core conventions.
//!
//! **This is the single most common source of multi-week debugging in a new
//! quantum chemistry code.** Cartesian vs spherical functions, the ordering of
//! components within a shell, and contraction normalization each look like an
//! implementation detail, and each silently permutes or rescales every
//! downstream number when wrong — while making the bug appear to live somewhere
//! else entirely.
//!
//! # The conventions, fixed
//!
//! 1. **Shell order follows atom order, then the library's shell order within an
//!    atom.** Atom order is the input order, which is why
//!    [`qemicore_mol::Molecule::atoms`] is documented as significant.
//! 2. **Cartesian components within a shell** are ordered by decreasing power of
//!    x, then y, then z (`xx, xy, xz, yy, yz, zz` for d). Declared before the
//!    first p shell existed and exercised ever since — the integrals engine and
//!    the DFT basis evaluation both walk this order for every `l` they support.
//! 3. **Normalization is applied once**, in [`crate::shell::Shell::new`]:
//!    primitives individually, then the contraction as a whole.
//! 4. **Spherical vs Cartesian**: both, decided by the basis set, which records
//!    which it was fitted for. See below.
//! 5. **Pure component order** is ascending `m`, from `-l` to `+l`; see
//!    [`pure_components`], which also explains why `l ≤ 1` is the identity.
//!
//! # Conventions 4 and 5, in full
//!
//! This note once said "s-only for now, decide before the first p shell". The
//! p shells arrived, the decision fell to Cartesian by default, and the note
//! outlived both. Then spherical sets arrived and the decision had to be made
//! properly.
//!
//! Above `l = 1` the two conventions are different function *spaces*, not
//! different spellings of one. Six Cartesian `d` monomials span the five real
//! solid harmonics **plus** an `r²`-shaped s function. The exponents and
//! coefficients are identical in both conventions, so a spherical basis run in
//! Cartesian components loads cleanly, converges cleanly, and lands *below*
//! every published reference for that basis — a lower energy, which reads as a
//! better result. That is the worst failure shape this codebase has.
//!
//! So [`crate::format`] records the convention in the file — it is inside the
//! content hash — and [`cart_to_pure`] carries the transformation. The Pople
//! family (STO-3G, 6-31G, 6-31G\*, 6-31G\*\*) is published Cartesian, which is
//! what "6d" means; the correlation-consistent family (cc-pVDZ/TZ/QZ) is
//! spherical. Both are vendored and both are evaluated as published.
//!
//! Two things had to be decided *here* rather than in the kernels that use them:
//!
//! - The **order of the `2l+1` pure components** — convention 5 above, with the
//!   same blast radius as the four before it.
//! - The **normalization the transform assumes**. Published real-solid-harmonic
//!   tables are written against bare monomials, while [`crate::shell::Shell`]
//!   normalizes each Cartesian component individually (see
//!   [`crate::shell::Shell::component_norm`]). Applying published coefficients
//!   directly would over-weight every component by that factor — `1` on `xx`,
//!   `√3` on `xy`. The trap is that such an error is a nonsingular recombination
//!   *within* the correct span, so the variational energy is bitwise unchanged
//!   and only the orbitals, populations and exported files are wrong. No golden
//!   energy test can see it; `Tᵀ S_cart T == I` can, and is the first test in
//!   this module for that reason.
//!
//! Correctness rests on three independent checks, in three crates, because any
//! one of them alone has a blind spot: orthonormality and harmonicity here (the
//! matrix is right), a pure shell's self-overlap in `qemicore-ints` and a
//! grid-rebuilt overlap in `qemicore-dft` (both paths apply it right), and BH /
//! cc-pVQZ against psi4 to `1.4e-11` in `tests/golden_spherical.rs` (all three
//! do not agree on the same wrong convention).
//!
//! # The rule that matters
//!
//! Every external boundary converts *explicitly*: libcint, PySCF golden values,
//! molden, fchk, FCIDUMP. In particular, "whatever libcint returns" must not
//! become Qemicore's convention by default — that would couple the core to a
//! backend that is meant to be replaced.

/// Number of Cartesian components in a shell of angular momentum `l`.
#[must_use]
pub fn cartesian_size(l: u32) -> usize {
    ((l + 1) * (l + 2) / 2) as usize
}

/// Cartesian exponent triples for shell `l`, in canonical order.
///
/// Ordered by decreasing power of x, then y, then z.
#[must_use]
pub fn cartesian_components(l: u32) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::with_capacity(cartesian_size(l));
    for i in (0..=l).rev() {
        for j in (0..=(l - i)).rev() {
            out.push((i, j, l - i - j));
        }
    }
    out
}

/// Number of pure (real solid harmonic) functions in a shell: `2l + 1`.
#[must_use]
pub fn pure_size(l: u32) -> usize {
    2 * l as usize + 1
}

/// The `m` values of a pure shell, in the **frozen** canonical order.
///
/// **Ascending `m`, from `-l` to `+l`.** This is convention 5, and it has the
/// same blast radius as the Cartesian component order above: choosing it and not
/// writing it down permutes every column of every downstream matrix, silently.
///
/// There are at least two live conventions in the field. libcint and PySCF order
/// ascending `m` — for `d`: `xy, yz, z², xz, x²−y²`. Gaussian and the molden
/// format order `0, +1, −1, +2, −2` — for `d`: `z², xz, yz, x²−y², xy`. Neither
/// is more correct; they are different sort keys on the same set.
///
/// Ascending `m` is chosen because it is a *rule* rather than a memorized
/// permutation: it can be restated from scratch by anyone, and a reviewer can
/// check a matrix column against it without a table. The molden and fchk writers
/// will permute on the way out, which is what
/// [the module header](self#the-rule-that-matters) requires of every external
/// boundary anyway.
///
/// # The `l ≤ 1` exception, which is not really one
///
/// For `s` and `p` the two conventions describe the *same functions*, not merely
/// the same space, so a transformation has nothing to do — except reorder. Taken
/// literally, ascending `m` would order `p` as `y, z, x`, which would mean one
/// basis set produced differently-ordered AOs depending only on which convention
/// its file happened to declare. That is a permutation with no content, and it
/// would make an orbital coefficient impossible to compare between a Cartesian
/// and a spherical run of identical data.
///
/// So [`cart_to_pure`] is the identity below `l = 2`, and the `m` labels this
/// function returns for `l ≤ 1` are nominal. libcint and PySCF do the same, and
/// matching them means AO order agrees with PySCF exactly for a spherical basis
/// — which is what makes cross-code orbital comparison possible at all.
#[must_use]
pub fn pure_components(l: u32) -> Vec<i32> {
    let l = i32::try_from(l).unwrap_or(i32::MAX);
    (-l..=l).collect()
}

/// Self-overlap of one shell's normalized Cartesian components, `ncart × ncart`.
///
/// Row-major, indexed `[a * ncart + b]` over [`cartesian_components`].
///
/// # Why this is exact, and free of the exponents
///
/// For two components of *one* shell on *one* centre, the overlap integral
/// factorizes per axis, and the total degree is `2l` no matter which pair is
/// taken — so every pair shares the same radial factor and it cancels against
/// the normalization. What survives is combinatorial:
///
/// ```text
/// S[ijk][i'j'k'] = N_ijk · N_i'j'k' · (a−1)!!(b−1)!!(c−1)!! / (2l−1)!!
/// ```
///
/// with `a = i+i'`, `b = j+j'`, `c = k+k'`, and zero unless all three are even —
/// an odd power integrates to zero against a symmetric Gaussian. `N` is
/// [`crate::shell::Shell::component_norm`], reproduced here as a free function
/// because this module must not need a `Shell` to state a convention about
/// shells.
///
/// The diagonal is exactly `1`, and `⟨d_xx|d_yy⟩ = 1/3` — both pinned below.
/// Nothing here depends on a basis set, so this is the matrix that decides
/// whether a candidate transformation is orthonormal.
#[must_use]
pub fn cartesian_overlap(l: u32) -> Vec<f64> {
    use crate::shell::double_factorial_odd;
    let comps = cartesian_components(l);
    let n = comps.len();
    let norm = |(i, j, k): (u32, u32, u32)| {
        (double_factorial_odd(l)
            / (double_factorial_odd(i) * double_factorial_odd(j) * double_factorial_odd(k)))
        .sqrt()
    };

    let mut out = vec![0.0; n * n];
    for (a, &(i, j, k)) in comps.iter().enumerate() {
        for (b, &(i2, j2, k2)) in comps.iter().enumerate() {
            let (x, y, z) = (i + i2, j + j2, k + k2);
            if x % 2 != 0 || y % 2 != 0 || z % 2 != 0 {
                continue;
            }
            out[a * n + b] = norm((i, j, k))
                * norm((i2, j2, k2))
                * (double_factorial_odd(x / 2) * double_factorial_odd(y / 2)
                    / double_factorial_odd(l))
                * double_factorial_odd(z / 2);
        }
    }
    out
}

/// Cartesian-to-pure transformation for shell `l`: `ncart × npure`, row-major.
///
/// Column `m` holds the coefficients that build the `m`-th pure function (in
/// [`pure_components`] order) out of this shell's **normalized Cartesian**
/// components (in [`cartesian_components`] order):
///
/// ```text
/// ψ_m = Σ_ijk  T[ijk][m] · φ_ijk
/// ```
///
/// # The normalization trap
///
/// Every published real-solid-harmonic table gives coefficients against **bare
/// monomials** `x^i y^j z^k`. This engine's AOs are not bare monomials: each
/// carries [`crate::shell::Shell::component_norm`], so that every Cartesian
/// component is individually unit-normalized. Applying published coefficients
/// directly therefore over-weights every component by exactly that factor — `1`
/// on `xx`, `√3` on `xy` for `d`; `1`, `√5`, `√15` for `f`.
///
/// The correction is a division, and it is applied here rather than left to the
/// caller, because the caller cannot see which convention the numbers arrived
/// in. What makes the whole thing checkable is that the error is invisible in an
/// energy: a wrong transform that is still a nonsingular recombination *within*
/// the correct span leaves the variational minimum bitwise unchanged — the SCF
/// orthogonalizes through the overlap anyway — and corrupts only orbitals,
/// populations and exported files. So the test that matters is
/// `Tᵀ S T = I`, not a golden energy.
#[must_use]
pub fn cart_to_pure(l: u32) -> Vec<f64> {
    use std::sync::OnceLock;
    // A function of `l` alone, asked for once per grid point and once per
    // integral block, so each `l` through 6 is derived once per process and
    // copied out after that. The copy is the derived matrix bit for bit; a
    // higher `l` is derived on every call.
    static DERIVED: [OnceLock<Vec<f64>>; 7] = [const { OnceLock::new() }; 7];
    match DERIVED.get(l as usize) {
        Some(slot) => slot.get_or_init(|| derive_cart_to_pure(l)).clone(),
        None => derive_cart_to_pure(l),
    }
}

/// [`cart_to_pure`] from the formula, with nothing remembered.
fn derive_cart_to_pure(l: u32) -> Vec<f64> {
    use crate::shell::double_factorial_odd;
    // Below l = 2 the conventions coincide function-for-function, so the only
    // thing a transformation could do is permute. See `pure_components` for why
    // that permutation is deliberately not applied.
    if l <= 1 {
        let n = cartesian_size(l);
        let mut identity = vec![0.0; n * n];
        for a in 0..n {
            identity[a * n + a] = 1.0;
        }
        return identity;
    }
    let comps = cartesian_components(l);
    let (ncart, npure) = (comps.len(), pure_size(l));
    let mut t = vec![0.0; ncart * npure];

    for (column, &m) in pure_components(l).iter().enumerate() {
        for (row, &(lx, ly, lz)) in comps.iter().enumerate() {
            let bare = solid_harmonic_coefficient(l, m, lx, ly, lz);
            if bare == 0.0 {
                continue;
            }
            // Undo the per-component normalization the engine's AOs carry.
            let component_norm = (double_factorial_odd(l)
                / (double_factorial_odd(lx) * double_factorial_odd(ly) * double_factorial_odd(lz)))
            .sqrt();
            t[row * npure + column] = bare / component_norm;
        }
    }

    // Scale each column to unit self-overlap. The columns are already mutually
    // orthogonal — that is a property of the harmonics, not of this code, and
    // `the_transformation_is_orthonormal` checks it rather than assuming it.
    let s = cartesian_overlap(l);
    for column in 0..npure {
        let mut norm_sq = 0.0;
        for a in 0..ncart {
            for b in 0..ncart {
                norm_sq += t[a * npure + column] * s[a * ncart + b] * t[b * npure + column];
            }
        }
        let scale = 1.0 / norm_sq.sqrt();
        for a in 0..ncart {
            t[a * npure + column] *= scale;
        }
    }
    t
}

/// Coefficient of `x^lx y^ly z^lz` in the real solid harmonic `S_{l,m}`, against
/// **bare monomials**.
///
/// Schlegel and Frisch, *Transformation between Cartesian and pure spherical
/// harmonic Gaussians*, Int. J. Quantum Chem. **54**, 83 (1995), eq. 15.
///
/// The overall scale of what this returns does not matter — [`cart_to_pure`]
/// renormalizes every column — so only the *relative* coefficients within one
/// `m`, and the relative sign structure, are load-bearing. That is deliberate:
/// it removes the one part of a published formula most often transcribed wrong
/// from the set of things that can go undetected.
fn solid_harmonic_coefficient(l: u32, m: i32, lx: u32, ly: u32, lz: u32) -> f64 {
    if lx + ly + lz != l {
        return 0.0;
    }
    let abs_m = m.unsigned_abs();
    // `j` indexes the binomial that mixes x and y; a half-integer means this
    // monomial cannot appear in this harmonic at all.
    if (lx + ly) < abs_m || !(lx + ly - abs_m).is_multiple_of(2) {
        return 0.0;
    }
    let j = (lx + ly - abs_m) / 2;

    let mut radial = 0.0;
    let i_max = (l - abs_m) / 2;
    for i in 0..=i_max {
        if 2 * i > l || j > i {
            continue;
        }
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        radial += sign * binomial(l, i) * binomial(i, j) * factorial(2 * l - 2 * i)
            / factorial(l - abs_m - 2 * i);
    }
    if radial == 0.0 {
        return 0.0;
    }

    let mut angular = 0.0;
    for k in 0..=j {
        if 2 * k > lx {
            continue;
        }
        let rest =
            i32::try_from(abs_m).unwrap_or(i32::MAX) - i32::try_from(lx - 2 * k).unwrap_or(0);
        // The real and imaginary parts of `(x + iy)^|m|` split the terms by the
        // parity of `|m| - lx + 2k`: cosine-type harmonics (`m >= 0`) keep the
        // even ones, sine-type (`m < 0`) the odd ones.
        let wanted_odd = m < 0;
        if (rest.rem_euclid(2) == 1) != wanted_odd {
            continue;
        }
        let half = if wanted_odd {
            (rest - 1).div_euclid(2)
        } else {
            rest.div_euclid(2)
        };
        let sign = if half.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        angular += sign * binomial(j, k) * binomial(abs_m, lx - 2 * k);
    }

    let delta = u32::from(m == 0);
    let normalization =
        (2.0 * factorial(l + abs_m) * factorial(l - abs_m) / f64::from(1_u32 << delta)).sqrt()
            / (f64::from(1_u32 << abs_m) * factorial(l));

    normalization * radial * angular / factorial(l)
}

/// `n!` as a float. Exact well past `l = 6`, where `(2l)! = 12!`.
fn factorial(n: u32) -> f64 {
    (1..=n).map(f64::from).product::<f64>().max(1.0)
}

/// `binom(n, k)`, zero outside the triangle.
fn binomial(n: u32, k: u32) -> f64 {
    if k > n {
        return 0.0;
    }
    factorial(n) / (factorial(k) * factorial(n - k))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Cartesian self-overlap is exactly what the closed form says.
    ///
    /// Two anchors, both checkable by hand: every component is unit-normalized,
    /// and `⟨d_xx|d_yy⟩ = 1/3` — the number that makes the `r²` contaminant
    /// visible, since `d_xx + d_yy + d_zz` is proportional to `r²` and has
    /// nonzero overlap with everything.
    #[test]
    fn the_cartesian_overlap_is_the_closed_form() {
        for l in 0..=6 {
            let n = cartesian_size(l);
            let s = cartesian_overlap(l);
            for a in 0..n {
                assert!(
                    (s[a * n + a] - 1.0).abs() < 1e-12,
                    "l={l} component {a} is not unit-normalized: {}",
                    s[a * n + a]
                );
                for b in 0..n {
                    assert!(
                        (s[a * n + b] - s[b * n + a]).abs() < 1e-12,
                        "l={l} overlap is not symmetric at ({a},{b})"
                    );
                }
            }
        }
        // d: components are xx, xy, xz, yy, yz, zz. Row 0 is d_xx, so ⟨xx|yy⟩
        // is s[3] and ⟨xx|xy⟩ is s[1].
        let s = cartesian_overlap(2);
        assert!((s[3] - 1.0 / 3.0).abs() < 1e-12, "⟨d_xx|d_yy⟩ must be 1/3");
        assert!(s[1].abs() < 1e-12, "⟨d_xx|d_xy⟩ must vanish by parity");
    }

    /// **The test the whole transform exists to pass.**
    ///
    /// `Tᵀ S T = I`: the pure functions built from normalized Cartesian
    /// components are orthonormal. This is the check that catches the
    /// normalization trap, because that error is a nonsingular recombination
    /// inside the correct span — it leaves the variational energy bitwise
    /// unchanged, so no golden energy test anywhere can see it.
    ///
    /// The off-diagonal half is not decoration: it is what proves the columns
    /// really are different harmonics rather than five copies of a subspace.
    #[test]
    fn the_transformation_is_orthonormal() {
        for l in 0..=6 {
            let (ncart, npure) = (cartesian_size(l), pure_size(l));
            let (s, t) = (cartesian_overlap(l), cart_to_pure(l));
            for p in 0..npure {
                for q in 0..npure {
                    let mut acc = 0.0;
                    for a in 0..ncart {
                        for b in 0..ncart {
                            acc += t[a * npure + p] * s[a * ncart + b] * t[b * npure + q];
                        }
                    }
                    let want = f64::from(u8::from(p == q));
                    assert!(
                        (acc - want).abs() < 1e-10,
                        "l={l}: (TᵀST)[{p},{q}] = {acc:.12}, expected {want}"
                    );
                }
            }
        }
    }

    /// **Every pure function is harmonic**, i.e. annihilated by the Laplacian.
    ///
    /// This is the half of correctness that orthonormality does not cover.
    /// Orthonormality is about the *basis within* a subspace; this is about
    /// which subspace. The six Cartesian `d` monomials span the five harmonics
    /// plus `r² = x²+y²+z²`, and a transform that failed to remove that
    /// contaminant would still be orthonormalizable — it would simply describe a
    /// larger space, which is precisely the "converges below every published
    /// reference" failure.
    ///
    /// `Δ(x^i y^j z^k) = i(i−1)x^{i−2}… + …`, evaluated on the **bare monomial**
    /// coefficients, so the per-component normalization is multiplied back in
    /// first.
    #[test]
    fn every_pure_function_is_harmonic() {
        use crate::shell::double_factorial_odd;
        for l in 2..=6 {
            let comps = cartesian_components(l);
            let npure = pure_size(l);
            let t = cart_to_pure(l);
            let lower = cartesian_components(l.saturating_sub(2));

            for p in 0..npure {
                let mut laplacian = vec![0.0; lower.len()];
                for (a, &(i, j, k)) in comps.iter().enumerate() {
                    let norm = (double_factorial_odd(l)
                        / (double_factorial_odd(i)
                            * double_factorial_odd(j)
                            * double_factorial_odd(k)))
                    .sqrt();
                    let bare = t[a * npure + p] * norm;
                    if bare == 0.0 {
                        continue;
                    }
                    for (axis, (di, dj, dk)) in
                        [(2, 0, 0), (0, 2, 0), (0, 0, 2)].into_iter().enumerate()
                    {
                        let power = [i, j, k][axis];
                        if power < 2 {
                            continue;
                        }
                        let target = (i - di, j - dj, k - dk);
                        let index = lower
                            .iter()
                            .position(|c| *c == target)
                            .expect("the second derivative lands in degree l-2");
                        laplacian[index] += bare * f64::from(power * (power - 1));
                    }
                }
                for (index, value) in laplacian.iter().enumerate() {
                    assert!(
                        value.abs() < 1e-9,
                        "l={l}, m index {p}: the Laplacian is nonzero on {:?} ({value:e}); \
                         this function still contains an r² contaminant",
                        lower[index]
                    );
                }
            }
        }
    }

    /// The `d` shell, spelled out against the functions everyone recognizes.
    ///
    /// Orthonormality and harmonicity together fix the transform up to a signed
    /// permutation within each `l`; this pins which column is which, and the
    /// sign. Coefficients are compared as *ratios* within a column, because the
    /// column normalization is an implementation detail and the identity of the
    /// function is not.
    #[test]
    fn the_d_shell_is_the_familiar_five() {
        // Cartesian order: xx, xy, xz, yy, yz, zz.
        // Pure order: m = -2, -1, 0, +1, +2  ->  xy, yz, z², xz, x²−y².
        let t = cart_to_pure(2);
        let column = |m: usize| (0..6).map(|a| t[a * 5 + m]).collect::<Vec<_>>();

        let xy = column(0);
        assert!(xy[1].abs() > 0.1, "m=-2 must be d_xy");
        assert!(
            [0, 2, 3, 4, 5].iter().all(|&a| xy[a].abs() < 1e-12),
            "m=-2 must be pure xy, got {xy:?}"
        );

        let yz = column(1);
        assert!(yz[4].abs() > 0.1, "m=-1 must be d_yz");
        assert!(
            [0, 1, 2, 3, 5].iter().all(|&a| yz[a].abs() < 1e-12),
            "{yz:?}"
        );

        let xz = column(3);
        assert!(xz[2].abs() > 0.1, "m=+1 must be d_xz");
        assert!(
            [0, 1, 3, 4, 5].iter().all(|&a| xz[a].abs() < 1e-12),
            "{xz:?}"
        );

        // m = 0 is d_z² ∝ 2z² − x² − y²: equal negative xx and yy, positive zz,
        // in the ratio −1 : −1 : 2 against bare monomials (all three have
        // component_norm 1, so the ratio survives).
        let z2 = column(2);
        assert!(z2[5] > 0.0, "d_z² must have positive zz: {z2:?}");
        assert!(
            (z2[0] - z2[3]).abs() < 1e-12,
            "xx and yy must match: {z2:?}"
        );
        assert!(
            (z2[5] / z2[0] + 2.0).abs() < 1e-10,
            "d_z² must be 2z² − x² − y², got zz/xx = {}",
            z2[5] / z2[0]
        );

        // m = +2 is d_x²−y²: equal and opposite xx and yy, nothing else.
        let x2y2 = column(4);
        assert!(
            (x2y2[0] + x2y2[3]).abs() < 1e-12,
            "xx and yy must cancel: {x2y2:?}"
        );
        assert!(x2y2[0] > 0.0, "d_x²−y² must have positive xx: {x2y2:?}");
        assert!(
            [1, 2, 4, 5].iter().all(|&a| x2y2[a].abs() < 1e-12),
            "{x2y2:?}"
        );
    }

    /// `s` and `p` shells transform as the identity, and that is load-bearing.
    ///
    /// Below `l = 2` the two conventions describe the same *functions*, so the
    /// only thing a transform could do is reorder them. Taken literally,
    /// ascending `m` would order `p` as `y, z, x`; this asserts it does not,
    /// because the same basis data must give the same AO order whichever
    /// convention its file declares — and because libcint and PySCF do the same,
    /// which is what lets orbital coefficients be compared across codes.
    #[test]
    fn s_and_p_shells_transform_as_the_identity() {
        for l in 0..=1 {
            let n = cartesian_size(l);
            assert_eq!(pure_size(l), n);
            let t = cart_to_pure(l);
            for a in 0..n {
                for b in 0..n {
                    let want = f64::from(u8::from(a == b));
                    assert!(
                        (t[a * n + b].abs() - want).abs() < 1e-12,
                        "l={l}: T[{a},{b}] = {} is not ±identity",
                        t[a * n + b]
                    );
                }
            }
        }
    }

    #[test]
    fn sizes_follow_the_triangular_rule() {
        assert_eq!(cartesian_size(0), 1);
        assert_eq!(cartesian_size(1), 3);
        assert_eq!(cartesian_size(2), 6);
        assert_eq!(cartesian_size(3), 10);
    }

    #[test]
    fn components_are_in_the_declared_order() {
        assert_eq!(
            cartesian_components(1),
            vec![(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        );
        assert_eq!(
            cartesian_components(2),
            vec![
                (2, 0, 0),
                (1, 1, 0),
                (1, 0, 1),
                (0, 2, 0),
                (0, 1, 1),
                (0, 0, 2)
            ]
        );
    }

    #[test]
    fn every_component_sums_to_l() {
        for l in 0..=4 {
            let comps = cartesian_components(l);
            assert_eq!(comps.len(), cartesian_size(l));
            assert!(comps.iter().all(|(i, j, k)| i + j + k == l));
        }
    }
}
