//! Independent complex integral and fermionic-action oracles.
use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_corr::active::{ActiveSpace, complex as active, operators as real};
use qemicore_ops::{
    PauliSum,
    fock::{self, complex as sector},
    jordan_wigner::{self, complex as jw},
};
use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
use qemicore_scf::finite_basis::{self, complex as scf};
use qemicore_tensor::{
    basis::Basis,
    complex::Complex as C,
    dense::Matrix,
    hermitian as h, linalg,
    mean_field::{SpinPair, TwoElectron},
    operator::OneBody,
};
use std::f64::consts::{PI, TAU};
use std::sync::Mutex;

struct Factor {
    b: Matrix<C>,
    mode: usize,
    held: Mutex<Option<Ctx>>,
}
impl Factor {
    fn new(b: Matrix<C>) -> Self {
        Self {
            b,
            mode: 0,
            held: Mutex::new(None),
        }
    }
    fn j(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        h::validate(ctx, p)?;
        if self.mode == 5 {
            ctx.cancel_token().cancel();
            ctx.check_cancelled()?;
        }
        if self.mode == 6 {
            let _held = ctx.reserve_memory(ctx.memory().limit() + 1)?;
        }
        if self.mode == 7 {
            *self.held.lock().unwrap() = Some(ctx.clone());
        }
        if self.mode == 1 {
            return Ok(Matrix::zeros(1, 1));
        }
        let t = trace(p, if self.mode == 4 { p } else { &self.b });
        let mut out = scale(&self.b, 0.3 * t);
        if self.mode == 2 {
            out.set(0, 0, C::I);
        }
        if self.mode == 3 {
            out.set(0, 0, C::real(f64::NAN));
        }
        Ok(out)
    }
}
impl TwoElectron for Factor {
    type Value = C;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        let (j, k) = self.build_jk(ctx, p)?;
        Ok(add(&j, &k, -0.5))
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        self.j(ctx, p)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<(Matrix<C>, Matrix<C>)> {
        Ok((
            self.j(ctx, p)?,
            scale(&h::congruence(ctx, p, &self.b)?, 0.3),
        ))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<C>, b: &Matrix<C>) -> Result<SpinPair<C>> {
        let (ja, ka) = self.build_jk(ctx, a)?;
        let (jb, kb) = self.build_jk(ctx, b)?;
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        Ok(scale(
            &h::matmul(ctx, &h::matmul(ctx, &self.b, p)?, &self.b)?,
            0.3,
        ))
    }
}
fn scale(a: &Matrix<C>, s: f64) -> Matrix<C> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|z| z.scale(s)).collect(),
    )
    .unwrap()
}
fn add(a: &Matrix<C>, b: &Matrix<C>, s: f64) -> Matrix<C> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&a, &b)| a + b.scale(s))
            .collect(),
    )
    .unwrap()
}
fn trace(p: &Matrix<C>, a: &Matrix<C>) -> f64 {
    let mut z = C::ZERO;
    for i in 0..p.rows() {
        for j in 0..p.cols() {
            z += p.get(i, j) * a.get(j, i);
        }
    }
    assert!(z.im.abs() < 1e-12);
    z.re
}
fn close(a: C, b: C, tol: f64) {
    let d = a - b;
    assert!(d.re.hypot(d.im) < tol, "{a:?} vs {b:?}");
}
fn data() -> (Matrix<C>, Matrix<C>, Matrix<C>, Matrix<C>) {
    let mut s = Matrix::zeros(3, 3);
    let mut core = Matrix::zeros(3, 3);
    let mut b = Matrix::zeros(3, 3);
    let mut c = Matrix::zeros(3, 3);
    for (i, d) in [1.3_f64, 0.9, 1.1].into_iter().enumerate() {
        s.set(i, i, C::real(d));
        core.set(i, i, C::real(i as f64 - 1.2));
        b.set(i, i, C::real(0.4 - 0.2 * i as f64));
        for j in 0..3 {
            let (si, co) = (std::f64::consts::TAU * (i * j) as f64 / 3.).sin_cos();
            c.set(i, j, C::new(co, si).scale(1. / (3. * d).sqrt()));
        }
    }
    core.set(0, 1, C::new(0.1, 0.2));
    core.set(1, 0, core.get(0, 1).conj());
    b.set(0, 2, C::new(0.07, -0.09));
    b.set(2, 0, b.get(0, 2).conj());
    (s, core, b, c)
}
fn ham<'a>(s: &'a Matrix<C>, core: &'a Matrix<C>, factor: &'a Factor) -> scf::Hamiltonian<'a> {
    scf::Hamiltonian {
        overlap: s,
        core,
        interaction: factor,
        constant: Energy::hartree(0.17),
    }
}
fn space() -> ActiveSpace {
    ActiveSpace {
        core: vec![0],
        active: vec![1, 2],
        electrons: 2,
    }
}
fn literal(core: &Matrix<C>, b: &Matrix<C>, c: &Matrix<C>) -> (Matrix<C>, Vec<C>) {
    let (n, m) = (c.rows(), c.cols());
    let mut one = Matrix::zeros(m, m);
    let mut two = vec![C::ZERO; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            let mut z = C::ZERO;
            for mu in 0..n {
                for nu in 0..n {
                    z += c.get(mu, p).conj() * c.get(nu, q) * core.get(mu, nu);
                }
            }
            one.set(p, q, z);
            for r in 0..m {
                for s in 0..m {
                    let mut z = C::ZERO;
                    for mu in 0..n {
                        for nu in 0..n {
                            for la in 0..n {
                                for si in 0..n {
                                    z += c.get(mu, p).conj()
                                        * c.get(nu, q)
                                        * c.get(la, r).conj()
                                        * c.get(si, s)
                                        * (b.get(mu, nu) * b.get(la, si)).scale(0.3);
                                }
                            }
                        }
                    }
                    two[((p * m + q) * m + r) * m + s] = z;
                }
            }
        }
    }
    (one, two)
}
// Direct bit-string anticommutation signs, independent of Pauli/JW products.
fn act(mut bits: usize, ops: &[(usize, bool)]) -> Option<(usize, f64)> {
    let mut sign = 1.;
    for &(j, create) in ops {
        let mask = 1 << j;
        let occupied = bits & mask != 0;
        if occupied == create {
            return None;
        }
        if (bits & (mask - 1)).count_ones() % 2 == 1 {
            sign = -sign;
        }
        bits ^= mask;
    }
    Some((bits, sign))
}
fn fermion(one: &Matrix<C>, two: &[C], constant: f64) -> Matrix<C> {
    let n = one.rows();
    let dim = 1 << (2 * n);
    let mut out = Matrix::zeros(dim, dim);
    for bits in 0..dim {
        out.set(bits, bits, C::real(constant));
        for p in 0..n {
            for q in 0..n {
                for spin in 0..2 {
                    if let Some((row, sign)) =
                        act(bits, &[(2 * q + spin, false), (2 * p + spin, true)])
                    {
                        out.set(row, bits, out.get(row, bits) + one.get(p, q).scale(sign));
                    }
                }
                for r in 0..n {
                    for s in 0..n {
                        for sigma in 0..2 {
                            for tau in 0..2 {
                                if let Some((row, sign)) = act(
                                    bits,
                                    &[
                                        (2 * q + sigma, false),
                                        (2 * s + tau, false),
                                        (2 * r + tau, true),
                                        (2 * p + sigma, true),
                                    ],
                                ) {
                                    out.set(
                                        row,
                                        bits,
                                        out.get(row, bits)
                                            + two[((p * n + q) * n + r) * n + s].scale(0.5 * sign),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}
// The production complex matrix of a mapped operator. Every caller compares it
// with `fermion`, which never forms a Pauli string.
fn matrix(sum: &PauliSum) -> Matrix<C> {
    sum.to_hermitian_matrix(&Ctx::new()).unwrap()
}
// Lowest eigenvalue of the sector block of a bit-string reference matrix, by
// the real symmetric embedding [[A, -B], [B, A]] of A + iB and the real
// eigensolver: neither the Pauli route nor the complex eigensolver is involved.
fn sector_reference(ctx: &Ctx, full: &Matrix<C>, electrons: usize, excess: usize) -> f64 {
    let qubits = full.rows().trailing_zeros() as usize;
    let alpha_mask: usize = (0..qubits).step_by(2).map(|q| 1 << q).sum();
    let members: Vec<_> = (0..full.rows())
        .filter(|bits| {
            let alpha = (bits & alpha_mask).count_ones() as usize;
            bits.count_ones() as usize == electrons && 2 * alpha == electrons + excess
        })
        .collect();
    let n = members.len();
    assert!(n > 0);
    let mut embedded = Matrix::zeros(2 * n, 2 * n);
    for (i, &row) in members.iter().enumerate() {
        for (j, &col) in members.iter().enumerate().take(i + 1) {
            let (z, w) = (full.get(row, col), full.get(col, row).conj());
            close(z, w, 1e-12);
            let z = (z + w).scale(0.5);
            for (r, c, x) in [(i, j, z.re), (n + i, n + j, z.re)] {
                embedded.set(r, c, x);
                embedded.set(c, r, x);
            }
            // B is antisymmetric: B_ij below the diagonal block, -B_ij = B_ji above.
            for (r, c, x) in [(n + i, j, z.im), (n + j, i, -z.im)] {
                embedded.set(r, c, x);
                embedded.set(c, r, x);
            }
        }
    }
    linalg::eigh(ctx, &embedded).unwrap().0[0]
}

#[test]
fn projection_matches_literal_complex_tensor_and_frozen_core_fermion_block() {
    let ctx = Ctx::new();
    let (s, core, b, c) = data();
    let factor = Factor::new(b.clone());
    let projected = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &c,
        &space(),
        active::Settings::default(),
    )
    .unwrap();
    let (one, two) = literal(&core, &b, &c);
    let at = |p, q, r, s| two[((p * 3 + q) * 3 + r) * 3 + s];
    close(
        C::real(projected.core_energy()),
        one.get(0, 0).scale(2.) + at(0, 0, 0, 0),
        2e-13,
    );
    for p in 0..2 {
        for q in 0..2 {
            close(
                projected.one_body().get(p, q),
                one.get(p + 1, q + 1) + at(p + 1, q + 1, 0, 0).scale(2.) - at(p + 1, 0, 0, q + 1),
                2e-13,
            );
            for r in 0..2 {
                for s in 0..2 {
                    close(
                        projected.two_body()[((p * 2 + q) * 2 + r) * 2 + s],
                        at(p + 1, q + 1, r + 1, s + 1),
                        2e-13,
                    );
                }
            }
        }
    }
    assert!(projected.two_body().iter().any(|z| z.im.abs() > 1e-4));
    let mapped = jw::hamiltonian(
        &ctx,
        projected.one_body(),
        projected.two_body(),
        projected.constant(),
    )
    .unwrap();
    let actual = matrix(mapped.view());
    let full = fermion(&one, &two, 0.17);
    for i in 0..16 {
        for j in 0..16 {
            close(
                actual.get(i, j),
                full.get(3 | (i << 2), 3 | (j << 2)),
                4e-13,
            );
            close(actual.get(i, j), actual.get(j, i).conj(), 4e-13);
        }
    }
    assert_eq!(projected.electrons(), 2);
}

#[test]
fn complex_scf_orbitals_flow_to_active_pauli_hamiltonian_without_realification() {
    let ctx = Ctx::new();
    let (s, core, b, _) = data();
    let factor = Factor::new(b);
    let state = scf::run_rhf(
        &ctx,
        ham(&s, &core, &factor),
        1,
        scf::Settings {
            convergence: 1e-11,
            ..Default::default()
        },
        None,
        None,
    )
    .unwrap();
    let space = ActiveSpace {
        core: vec![],
        active: vec![0, 1, 2],
        electrons: 2,
    };
    let p = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &state.channels[0].coefficients,
        &space,
        active::Settings::default(),
    )
    .unwrap();
    let mapped = jw::hamiltonian(&ctx, p.one_body(), p.two_body(), p.constant()).unwrap();
    let reference = qemicore_ops::fock::hartree_fock_state(6, 2).unwrap();
    let energy = qemicore_ops::fock::expectation(mapped.view(), &reference).unwrap();
    assert!((energy - state.energy_total).abs() < 3e-12);
    assert!(p.one_body().as_slice().iter().any(|z| z.im.abs() > 1e-5));
}

#[test]
fn metric_basis_changes_and_active_orbital_phases_are_covariant() {
    let ctx = Ctx::new();
    let (s, core, b, c) = data();
    let factor = Factor::new(b.clone());
    let first = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &c,
        &space(),
        active::Settings::default(),
    )
    .unwrap();
    let mut t = Matrix::zeros(3, 3);
    let mut moved = c.clone();
    for (i, x) in [0.8, 1.4, 1.1].into_iter().enumerate() {
        t.set(i, i, C::real(x));
        for j in 0..3 {
            moved.set(i, j, c.get(i, j).scale(1. / x));
        }
    }
    let s = h::congruence(&ctx, &s, &t).unwrap();
    let core = h::congruence(&ctx, &core, &t).unwrap();
    let factor = Factor::new(h::congruence(&ctx, &b, &t).unwrap());
    let phases = [C::ONE, C::I, C::new(0.6, -0.8)];
    for (j, phase) in phases.iter().enumerate() {
        for i in 0..3 {
            moved.set(i, j, moved.get(i, j) * *phase);
        }
    }
    let second = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &moved,
        &space(),
        active::Settings::default(),
    )
    .unwrap();
    assert!((first.constant().as_hartree() - second.constant().as_hartree()).abs() < 2e-13);
    for p in 0..2 {
        for q in 0..2 {
            let pq = phases[p + 1].conj() * phases[q + 1];
            close(
                second.one_body().get(p, q),
                first.one_body().get(p, q) * pq,
                2e-13,
            );
            for r in 0..2 {
                for s in 0..2 {
                    let idx = ((p * 2 + q) * 2 + r) * 2 + s;
                    close(
                        second.two_body()[idx],
                        first.two_body()[idx] * pq * phases[r + 1].conj() * phases[s + 1],
                        2e-13,
                    );
                }
            }
        }
    }
}

#[test]
fn real_limit_and_empty_active_space_preserve_native_constants() {
    let ctx = Ctx::new();
    let (_, core, b, _) = data();
    let core =
        Matrix::from_col_major(3, 3, core.as_slice().iter().map(|z| z.re).collect()).unwrap();
    let b =
        Matrix::from_col_major(3, 3, b.as_slice().iter().map(|z| C::real(z.re)).collect()).unwrap();
    let factor = Factor::new(b.clone());
    let eri = (0..81)
        .map(|i| 0.3 * b.get(i / 27, (i / 9) % 3).re * b.get((i / 3) % 3, i % 3).re)
        .collect();
    let rep = qemicore_ints::Repulsion::Dense(eri);
    let s = Matrix::identity(3);
    let real = real::run(
        &ctx,
        finite_basis::Hamiltonian {
            overlap: &s,
            core: &core,
            interaction: &rep,
            constant: Energy::hartree(0.17),
        },
        &s,
        &space(),
        real::Settings::default(),
    )
    .unwrap();
    let core = Matrix::from_col_major(3, 3, core.as_slice().iter().map(|&z| C::real(z)).collect())
        .unwrap();
    let s = Matrix::identity(3);
    let p = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &s,
        &space(),
        active::Settings::default(),
    )
    .unwrap();
    for (&a, &b) in p
        .one_body()
        .as_slice()
        .iter()
        .zip(real.hamiltonian.one_body.as_slice())
    {
        close(a, C::real(b), 2e-13);
    }
    for (&a, &b) in p.two_body().iter().zip(&real.hamiltonian.two_body) {
        close(a, C::real(b), 2e-13);
    }
    let old =
        jordan_wigner::hamiltonian(&real.hamiltonian.one_body, &real.hamiltonian.two_body).unwrap();
    let new = jw::hamiltonian(&ctx, p.one_body(), p.two_body(), Energy::hartree(0.)).unwrap();
    for (a, b) in matrix(&old)
        .as_slice()
        .iter()
        .zip(matrix(new.view()).as_slice())
    {
        close(*a, *b, 2e-13);
    }
    let empty = ActiveSpace {
        core: vec![0, 1, 2],
        active: vec![],
        electrons: 0,
    };
    let p = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &s,
        &empty,
        active::Settings::default(),
    )
    .unwrap();
    let mapped = jw::hamiltonian(&ctx, p.one_body(), p.two_body(), p.constant()).unwrap();
    close(
        matrix(mapped.view()).get(0, 0),
        C::real(p.constant().as_hartree()),
        1e-14,
    );
}

#[test]
fn exact_quotes_and_retained_provider_and_output_ownership_are_independent() {
    let (s, core, b, c) = data();
    let mut factor = Factor::new(b);
    factor.mode = 7;
    let quote = active::workspace_bytes(3, 2, active::Settings::default()).unwrap();
    let ctx = Ctx::new().with_memory_limit(quote);
    let p = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &c,
        &space(),
        active::Settings::default(),
    )
    .unwrap();
    let provider = factor.held.lock().unwrap().take().unwrap();
    assert_eq!(
        ctx.memory().used(),
        active::output_bytes(2).unwrap() + provider.memory().limit()
    );
    drop(p);
    assert_eq!(ctx.memory().used(), provider.memory().limit());
    drop(provider);
    assert_eq!(ctx.memory().used(), 0);
    for limit in [quote - 1, quote] {
        let short = Ctx::new().with_memory_limit(limit);
        let _held = if limit == quote {
            Some(short.reserve_memory(1).unwrap())
        } else {
            None
        };
        assert_eq!(
            active::run(
                &short,
                ham(&s, &core, &factor),
                &c,
                &space(),
                active::Settings::default()
            )
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
    }
    factor.mode = 0;
    let p = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &c,
        &space(),
        active::Settings::default(),
    )
    .unwrap();
    let jwquote = jw::workspace_bytes(2).unwrap();
    let mapctx = Ctx::new().with_memory_limit(jwquote);
    let mapped = jw::hamiltonian(&mapctx, p.one_body(), p.two_body(), p.constant()).unwrap();
    assert_eq!(mapctx.memory().used(), jw::output_bytes(2).unwrap());
    drop(mapped);
    assert_eq!(mapctx.memory().used(), 0);
    let held = mapctx.reserve_memory(1).unwrap();
    assert_eq!(
        jw::hamiltonian(&mapctx, p.one_body(), p.two_body(), p.constant())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(
        jw::hamiltonian(
            &Ctx::new().with_memory_limit(jwquote - 1),
            p.one_body(),
            p.two_body(),
            p.constant()
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
}

#[test]
fn malformed_providers_inputs_and_live_cancellation_return_no_partial_projection() {
    let (s, core, b, c) = data();
    for mode in 1..=6 {
        let ctx = Ctx::new();
        let mut factor = Factor::new(b.clone());
        factor.mode = mode;
        let result = active::run(
            &ctx,
            ham(&s, &core, &factor),
            &c,
            &space(),
            active::Settings::default(),
        );
        assert!(result.is_err(), "mode {mode}");
        if mode == 5 {
            assert_eq!(result.unwrap_err().code(), "CANCELLED");
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let factor = Factor::new(b);
    let mut badspace = space();
    badspace.active = vec![0, 2];
    assert!(
        active::run(
            &ctx,
            ham(&s, &core, &factor),
            &c,
            &badspace,
            active::Settings::default()
        )
        .is_err()
    );
    assert!(
        active::run(
            &ctx,
            ham(&s, &core, &factor),
            &Matrix::identity(3),
            &space(),
            active::Settings::default()
        )
        .is_err()
    );
    assert!(active::workspace_bytes(usize::MAX, usize::MAX, active::Settings::default()).is_err());
    assert!(jw::workspace_bytes(usize::MAX).is_err());
    let mut g = vec![C::ZERO; 16];
    g[1] = C::I;
    assert!(jw::hamiltonian(&ctx, &Matrix::identity(2), &g, Energy::hartree(0.)).is_err());
    assert!(jw::hamiltonian(&ctx, &Matrix::identity(2), &[], Energy::hartree(0.)).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        jw::hamiltonian(
            &ctx,
            &Matrix::identity(2),
            &vec![C::ZERO; 16],
            Energy::hartree(0.)
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
}

#[test]
fn complex_projection_and_pauli_bits_do_not_depend_on_worker_count() {
    let (s, core, b, c) = data();
    let factor = Factor::new(b);
    let run = || {
        let ctx = Ctx::new();
        let p = active::run(
            &ctx,
            ham(&s, &core, &factor),
            &c,
            &space(),
            active::Settings::default(),
        )
        .unwrap();
        let mapped = jw::hamiltonian(&ctx, p.one_body(), p.two_body(), p.constant()).unwrap();
        let mut bits = vec![p.constant().as_hartree().to_bits()];
        bits.extend(
            p.one_body()
                .as_slice()
                .iter()
                .chain(p.two_body())
                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
        );
        bits.extend(
            mapped
                .view()
                .terms()
                .flat_map(|(p, z)| [p.x, p.z, z.re.to_bits(), z.im.to_bits()]),
        );
        for (electrons, excess) in [(2, 0), (1, 1), (3, 1)] {
            let (energy, vector) =
                sector::ground_state_in_sector(&ctx, mapped.view(), electrons, excess).unwrap();
            bits.push(energy.to_bits());
            bits.extend(vector.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]));
        }
        bits.extend(
            matrix(mapped.view())
                .as_slice()
                .iter()
                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
        );
        bits
    };
    let expected = run();
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(run);
        assert_eq!(expected, actual);
    }
}

#[test]
fn complex_mapping_keeps_subthreshold_imaginary_hopping_and_refuses_overflow() {
    let ctx = Ctx::new();
    let mut one = Matrix::zeros(2, 2);
    one.set(0, 1, C::new(2e-15, -3e-15));
    one.set(1, 0, one.get(0, 1).conj());
    let two = vec![C::ZERO; 16];
    let mapped = jw::hamiltonian(&ctx, &one, &two, Energy::hartree(0.)).unwrap();
    let actual = matrix(mapped.view());
    let expected = fermion(&one, &two, 0.);
    assert!(actual.as_slice().iter().any(|z| z.im.abs() > 1e-15));
    for (&a, &b) in actual.as_slice().iter().zip(expected.as_slice()) {
        close(a, b, 1e-28);
    }
    let mut huge = Matrix::zeros(2, 2);
    huge.set(0, 0, C::real(f64::MAX));
    huge.set(1, 1, C::real(f64::MAX));
    assert!(jw::hamiltonian(&ctx, &huge, &two, Energy::hartree(0.)).is_err());
    drop(mapped);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn rectangular_metric_frame_and_nonleading_core_match_all_active_sectors() {
    let ctx = Ctx::new();
    let (mut s, core, b, _) = data();
    s.set(2, 2, C::ZERO);
    let mut c = Matrix::zeros(3, 2);
    c.set(0, 0, C::real(1. / 1.3_f64.sqrt()));
    c.set(1, 1, C::I.scale(1. / 0.9_f64.sqrt()));
    let factor = Factor::new(b.clone());
    let space = ActiveSpace {
        core: vec![1],
        active: vec![0],
        electrons: 1,
    };
    let p = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &c,
        &space,
        active::Settings::default(),
    )
    .unwrap();
    let mapped = jw::hamiltonian(&ctx, p.one_body(), p.two_body(), p.constant()).unwrap();
    let (one, two) = literal(&core, &b, &c);
    let full = fermion(&one, &two, 0.17);
    let actual = matrix(mapped.view());
    for i in 0..4 {
        for j in 0..4 {
            close(actual.get(i, j), full.get(0b1100 | i, 0b1100 | j), 3e-13);
        }
    }
    s.set(2, 2, C::real(-0.1));
    assert!(
        active::run(
            &ctx,
            ham(&s, &core, &factor),
            &c,
            &space,
            active::Settings::default()
        )
        .is_err()
    );
}

/// The complex path reaches full CI through production code: scf-shaped complex
/// integrals, the active projection, the complex Jordan-Wigner map and the
/// complex sector solver. The reference is the bit-string fermion matrix of the
/// literally transformed integrals, restricted to the sector by hand.
#[test]
fn complex_sector_full_ci_matches_the_bit_string_fermion_block() {
    let ctx = Ctx::new();
    let (s, core, b, c) = data();
    let factor = Factor::new(b.clone());
    let all = ActiveSpace {
        core: vec![],
        active: vec![0, 1, 2],
        electrons: 2,
    };
    let p = active::run(
        &ctx,
        ham(&s, &core, &factor),
        &c,
        &all,
        active::Settings::default(),
    )
    .unwrap();
    assert!(p.two_body().iter().any(|z| z.im.abs() > 1e-4));
    let mapped = jw::hamiltonian(&ctx, p.one_body(), p.two_body(), p.constant()).unwrap();
    // The real route refuses this operator instead of dropping its imaginary part.
    assert_eq!(
        fock::ground_state_in_sector(&ctx, mapped.view(), 2, 0)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    let (one, two) = literal(&core, &b, &c);
    let full = fermion(&one, &two, 0.17);
    let mut energies = Vec::new();
    for (electrons, excess) in [
        (0, 0),
        (1, 1),
        (2, 0),
        (2, 2),
        (3, 1),
        (3, 3),
        (4, 0),
        (4, 2),
        (5, 1),
        (6, 0),
    ] {
        let reference = sector_reference(&ctx, &full, electrons, excess);
        let (energy, vector) =
            sector::ground_state_in_sector(&ctx, mapped.view(), electrons, excess).unwrap();
        assert!(
            (energy - reference).abs() < 1e-11,
            "({electrons}, {excess}): {energy} vs {reference}"
        );
        // The vector is an eigenvector of the independent matrix, not only of
        // the block it came from.
        let mut residual = 0_f64;
        for row in 0..64 {
            let z = (0..64).fold(C::ZERO, |sum, col| sum + full.get(row, col) * vector[col]);
            residual = residual.max((z - vector[row].scale(energy)).abs());
        }
        assert!(residual < 1e-10, "({electrons}, {excess}): {residual}");
        energies.push(energy);
    }
    // The empty sector is the scalar offset alone; the sectors are distinct problems.
    assert!((energies[0] - 0.17).abs() < 1e-14);
    assert!((energies[2] - energies[3]).abs() > 1e-3);
}

/// Lowest eigenvalue of a real symmetric 3x3 matrix by the trigonometric
/// solution of its characteristic cubic.
fn lowest(a: [[f64; 3]; 3]) -> f64 {
    let q = (a[0][0] + a[1][1] + a[2][2]) / 3.;
    let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    let p = (((0..3).fold(0., |sum, i| sum + (a[i][i] - q).powi(2)) + 2. * off) / 6.).sqrt();
    let b: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| (a[i][j] - q * f64::from(i == j)) / p));
    let determinant = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let angle = (determinant / 2.).clamp(-1., 1.).acos() / 3.;
    q + 2. * p * (angle + TAU / 3.).cos()
}

/// The two-electron plane-wave Coulomb problem of `representation_coulomb.rs`
/// (five plane waves of a 6 x 2.5 x 2.5 Bohr cell), in a frame the real sector
/// solver cannot serve: each degenerate +/-k pair is mixed into
/// `(|k> +/- e^{i theta}|-k>)/sqrt(2)` and every orbital carries its own phase.
/// The kinetic operator stays diagonal, the Coulomb integrals become complex,
/// and the ground-state energy must still be the lowest root of the hand-built
/// zero-momentum singlet configuration matrix.
#[test]
fn plane_wave_coulomb_ground_state_survives_a_phase_rotated_degenerate_frame() {
    let ctx = Ctx::new();
    let (a, b) = (6., 2.5);
    let lattice =
        Lattice::new([[a, 0., 0.], [0., b, 0.], [0., 0., b]].map(|v| v.map(Length::bohr))).unwrap();
    let waves = PlaneWaves::from_cutoff(&ctx, lattice, Energy::hartree(2.5)).unwrap();
    let n = waves.dimension();
    assert_eq!(n, 5);
    let at = |m: i64| {
        waves
            .modes()
            .iter()
            .position(|mode| *mode == [m, 0, 0])
            .unwrap()
    };
    let phase = |angle: f64| C::new(angle.cos(), angle.sin());
    let mut frame = Matrix::zeros(n, n);
    frame.set(at(0), 0, phase(0.4));
    for (shell, (theta, plus, minus)) in [(1, (0.7, 1.9, -0.6)), (2, (-1.3, 0.25, 2.2))] {
        let m = i64::try_from(shell).unwrap();
        let root = 0.5_f64.sqrt();
        for (column, sign, own) in [(2 * shell - 1, 1., plus), (2 * shell, -1., minus)] {
            frame.set(at(m), column, phase(own).scale(root));
            frame.set(at(-m), column, phase(own + theta).scale(sign * root));
        }
    }

    let k1 = TAU / a;
    let v = |transfer: i64| 4. * PI / (a * b * b * (transfer as f64 * k1).powi(2));
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let core = waves.kinetic_operator().matrix(&ctx).unwrap();
    let coulomb = waves.coulomb(&ctx).unwrap();
    let hamiltonian = scf::Hamiltonian {
        overlap: &metric,
        core: &core,
        interaction: &coulomb,
        constant: Energy::hartree(0.),
    };
    let space = ActiveSpace {
        core: vec![],
        active: (0..n).collect(),
        electrons: 2,
    };
    let settings = active::Settings {
        provider_workspace_bytes: coulomb.workspace_bytes(),
    };
    let solve = |frame: &Matrix<C>| {
        let projected = active::run(&ctx, hamiltonian, frame, &space, settings).unwrap();
        let mapped = jw::hamiltonian(
            &ctx,
            projected.one_body(),
            projected.two_body(),
            projected.constant(),
        )
        .unwrap();
        assert_eq!(mapped.view().qubits(), 10);
        let real = fock::ground_state_in_sector(&ctx, mapped.view(), 2, 0).map(|(e, _)| e);
        let (energy, vector) = sector::ground_state_in_sector(&ctx, mapped.view(), 2, 0).unwrap();
        let largest = projected
            .two_body()
            .iter()
            .fold(0_f64, |m, z| m.max(z.im.abs()));
        let kinetic: Vec<_> = (0..n).map(|p| projected.one_body().get(p, p).re).collect();
        let off_diagonal = (0..n * n).filter(|i| i / n != i % n).fold(0_f64, |m, i| {
            m.max(projected.one_body().get(i / n, i % n).abs())
        });
        (energy, vector, real, largest, kinetic, off_diagonal)
    };

    // Zero-momentum singlets |0 0>, |k1 -k1>, |k2 -k2>, as in the momentum frame.
    let root = 2_f64.sqrt();
    let reference = lowest([
        [0., root * v(1), root * v(2)],
        [root * v(1), k1 * k1 + v(2), v(1) + v(3)],
        [root * v(2), v(1) + v(3), 4. * k1 * k1 + v(4)],
    ]);
    assert!(reference < -0.05);

    let (energy, vector, real, imaginary, kinetic, off_diagonal) = solve(&frame);
    // The frame is degenerate, not arbitrary: kinetic energy is still diagonal ...
    assert!(off_diagonal < 1e-13, "{off_diagonal}");
    for (p, expected) in [0., 0.5, 0.5, 2., 2.].into_iter().enumerate() {
        assert!((kinetic[p] - expected * k1 * k1).abs() < 1e-13);
    }
    // ... while the interaction is complex at the scale of the integrals,
    assert!(imaginary > 0.1 * v(1), "{imaginary} vs {}", v(1));
    // which the real solver refuses and the complex one diagonalises.
    assert_eq!(real.unwrap_err().code(), "NUMERIC");
    assert!(
        (energy - reference).abs() < 1e-11,
        "{energy} vs {reference}"
    );
    // The constant mode only changed phase, so the closed-shell determinant
    // keeps its weight; it leads the sector, so the gauge makes it real.
    let closed_shell = vector[0b11];
    assert!(closed_shell.re > 0.9 && closed_shell.re < 1. - 1e-4);
    assert!(closed_shell.im.abs() < f64::MIN_POSITIVE);

    // The momentum frame through the same complex solver: one eigenvalue, and
    // there the real solver agrees.
    let (plain, plain_vector, real, imaginary, _, _) = solve(&Matrix::identity(n));
    assert!(imaginary < 1e-14);
    assert!((plain - reference).abs() < 1e-11);
    assert!((real.unwrap() - plain).abs() < 1e-12);
    assert!((plain_vector[0b11].re - closed_shell.re).abs() < 1e-10);
}
