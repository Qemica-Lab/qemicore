//! The enclosed orbital-orthonormality correction against references that owe
//! nothing to it.
//!
//! `transformed::metric::run` takes an AO overlap matrix, AO integrals and a
//! coefficient frame, all read as exact binary64 values, and returns four upper
//! bounds and their composition: the defect `δ ≥ ‖CᵀSC − 1‖∞`, the
//! orthonormalizer shift `ε ≥ ‖(CᵀSC)^(−1/2) − 1‖∞`, the spin-summed one-norms
//! of the transformed integrals, and `b`, a bound on the spectral norm between
//! the operator that reads those integrals as orthonormal and the operator of
//! the Löwdin-orthonormalized frame. Each is labelled `Bound`, so each is held
//! here on every member, for the converged frame and for a deliberately
//! non-orthonormal one:
//!
//! * `δ`, `ε` and both one-norms against a double-double evaluation of the same
//!   polynomials and of the inverse square root, about 104 significant bits
//!   against the 53 of the endpoints, with the reference's own residual checked;
//! * `b` against the double-double one-norm of the actual integral difference
//!   `X h̃ X − h̃`, `X⊗⁴ g̃ − g̃`, which is what the two inequalities bound;
//! * `b` against the change of the lowest energy between the two frames, found
//!   by the determinant solver of another crate in orbitals orthonormalized by
//!   the dense symmetric eigensolver — in the whole frame and in a core/active
//!   restriction of it. That shift is far from zero, and is printed with the
//!   ratio `b` exceeds it by: this is a one-norm bound and a loose one.
//!
//! What this does not establish: that the overlap matrix handed in is the
//! overlap of the functions the integrals were taken over. It is the engine's
//! here, but the API is told so by nobody and checks it against nothing.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::io;
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;
use qemicore_resource::budget::active_subspace::determinants::transformed::{
    comparison::Source, metric,
};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::{dense::Matrix, linalg};

/// What the determinant solver and two f64 integral transforms are trusted
/// to, in Hartree. Every energy comparison allows this much and no more.
const REFERENCE_TOLERANCE: f64 = 1e-9;

/// Double-double arithmetic from error-free transformations: the sum of two
/// binary64 numbers, the first carrying the value and the second its rounding.
#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);

fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    Dd(s, (a - (s - v)) + (b - v))
}

impl Dd {
    const ZERO: Self = Self(0.0, 0.0);

    fn of(x: f64) -> Self {
        Self(x, 0.0)
    }

    fn plus(self, o: Self) -> Self {
        let (s, t) = (two_sum(self.0, o.0), two_sum(self.1, o.1));
        let c = two_sum(s.0, s.1 + t.0);
        two_sum(c.0, c.1 + t.1)
    }

    fn minus(self, o: Self) -> Self {
        self.plus(Self(-o.0, -o.1))
    }

    fn times(self, o: Self) -> Self {
        let p = self.0 * o.0;
        two_sum(p, self.0.mul_add(o.0, -p) + (self.0 * o.1 + self.1 * o.0))
    }

    fn half(self) -> Self {
        Self(self.0 * 0.5, self.1 * 0.5)
    }

    fn sign(self) -> f64 {
        if self.0 == 0.0 { self.1 } else { self.0 }
    }

    fn abs(self) -> Self {
        if self.sign() < 0.0 {
            Self(-self.0, -self.1)
        } else {
            self
        }
    }

    /// Whether the binary64 `x` is at least this value.
    fn at_most(self, x: f64) -> bool {
        Self::of(x).minus(self).sign() >= 0.0
    }
}

/// A dense matrix as rows, `m[old][new]` when it transforms an index.
type Rows = Vec<Vec<Dd>>;

fn rows(matrix: &Matrix<f64>) -> Rows {
    (0..matrix.rows())
        .map(|i| {
            (0..matrix.cols())
                .map(|j| Dd::of(matrix.get(i, j)))
                .collect()
        })
        .collect()
}

fn unit(n: usize) -> Rows {
    (0..n)
        .map(|p| {
            (0..n)
                .map(|q| Dd::of(f64::from(u8::from(p == q))))
                .collect()
        })
        .collect()
}

/// Replace one axis of a row-major array by its contraction with `m`.
fn contract(values: &[Dd], dims: &mut [usize], axis: usize, m: &Rows) -> Vec<Dd> {
    let (old, new) = (dims[axis], m[0].len());
    let stride: usize = dims[axis + 1..].iter().product();
    let outer: usize = dims[..axis].iter().product();
    let mut out = vec![Dd::ZERO; outer * new * stride];
    for o in 0..outer {
        for k in 0..new {
            for t in 0..stride {
                let mut sum = Dd::ZERO;
                for (j, row) in m.iter().enumerate().take(old) {
                    sum = sum.plus(values[(o * old + j) * stride + t].times(row[k]));
                }
                out[(o * new + k) * stride + t] = sum;
            }
        }
    }
    dims[axis] = new;
    out
}

/// Every axis of a rank-`rank` array transformed by the same matrix.
fn transform(values: &[Dd], rank: usize, m: &Rows) -> Vec<Dd> {
    let mut dims = vec![m.len(); rank];
    let mut out = values.to_vec();
    for axis in 0..rank {
        out = contract(&out, &mut dims, axis, m);
    }
    out
}

fn product(a: &Rows, b: &Rows) -> Rows {
    let n = a.len();
    let flat: Vec<Dd> = a.iter().flatten().copied().collect();
    contract(&flat, &mut [n, n], 1, b)
        .chunks(n)
        .map(<[Dd]>::to_vec)
        .collect()
}

/// `G^(−1/2)` by Newton–Schulz, `X ← X (3 − G X²) / 2` from the identity,
/// which converges quadratically for `‖G − 1‖ < 1`; and the largest entry of
/// its own residual `X G X − 1`.
fn inverse_root(g: &Rows) -> (Rows, f64) {
    let n = g.len();
    let mut x = unit(n);
    for _ in 0..8 {
        let gxx = product(g, &product(&x, &x));
        let mut step = unit(n);
        for p in 0..n {
            for q in 0..n {
                let three = Dd::of(3.0 * f64::from(u8::from(p == q)));
                step[p][q] = three.minus(gxx[p][q]).half();
            }
        }
        x = product(&x, &step);
    }
    let residual = product(&x, &product(g, &x));
    let mut worst = 0.0_f64;
    for (p, row) in residual.iter().enumerate() {
        for (q, &v) in row.iter().enumerate() {
            let off = v.minus(Dd::of(f64::from(u8::from(p == q))));
            worst = worst.max(off.abs().0);
        }
    }
    (x, worst)
}

/// The largest absolute row sum of `m − 1`.
fn defect(m: &Rows) -> Dd {
    let mut worst = Dd::ZERO;
    for (p, row) in m.iter().enumerate() {
        let mut sum = Dd::ZERO;
        for (q, &v) in row.iter().enumerate() {
            sum = sum.plus(v.minus(Dd::of(f64::from(u8::from(p == q)))).abs());
        }
        if sum.minus(worst).sign() > 0.0 {
            worst = sum;
        }
    }
    worst
}

/// Twice the sum of magnitudes: both spins of every operator string.
fn weight(values: &[Dd]) -> Dd {
    let sum = values.iter().fold(Dd::ZERO, |s, v| s.plus(v.abs()));
    sum.plus(sum)
}

fn differences(a: &[Dd], b: &[Dd]) -> Vec<Dd> {
    a.iter().zip(b).map(|(x, y)| x.minus(*y)).collect()
}

/// The double-double side of one frame.
struct Exact {
    delta: Dd,
    eps: Dd,
    one_body: Dd,
    two_body: Dd,
    /// `2 Σ|X h̃ X − h̃| + 2 Σ|X⊗⁴ g̃ − g̃|`: the one-norm of the coefficients of
    /// the operator difference itself, which bounds its spectral norm.
    difference: Dd,
    /// `((1+ε)² − 1) W₁ + ((1+ε)⁴ − 1) W₂` at the exact `ε`, `W₁`, `W₂`.
    composed: Dd,
}

fn exact(overlap: &Matrix<f64>, h: &Matrix<f64>, eri: &[f64], c: &Matrix<f64>) -> Exact {
    let a = h.rows();
    let frame = rows(c);
    let flat =
        |m: &Matrix<f64>| -> Vec<Dd> { (0..a * a).map(|i| Dd::of(m.get(i / a, i % a))).collect() };
    let gram: Rows = transform(&flat(overlap), 2, &frame)
        .chunks(c.cols())
        .map(<[Dd]>::to_vec)
        .collect();
    let delta = defect(&gram);
    let (x, residual) = inverse_root(&gram);
    assert!(
        residual < 1e-27,
        "the reference inverse square root has residual {residual:e}"
    );
    let eps = defect(&x);
    let one = transform(&flat(h), 2, &frame);
    let two = transform(
        &eri.iter().copied().map(Dd::of).collect::<Vec<_>>(),
        4,
        &frame,
    );
    let (one_body, two_body) = (weight(&one), weight(&two));
    let difference = weight(&differences(&transform(&one, 2, &x), &one))
        .plus(weight(&differences(&transform(&two, 4, &x), &two)));
    let grown = Dd::of(1.0).plus(eps);
    let square = grown.times(grown);
    let composed = square
        .minus(Dd::of(1.0))
        .times(one_body)
        .plus(square.times(square).minus(Dd::of(1.0)).times(two_body));
    Exact {
        delta,
        eps,
        one_body,
        two_body,
        difference,
        composed,
    }
}

/// A neutral closed-shell molecule (xyz, Å) in STO-3G and one core/active
/// restriction of its frame that cuts no degenerate shell.
struct Member {
    name: &'static str,
    geom: &'static str,
    core: &'static [usize],
    active: &'static [usize],
}

const MEMBERS: &[Member] = &[
    Member {
        name: "H2",
        geom: "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
        core: &[],
        active: &[0],
    },
    Member {
        name: "LiH",
        geom: "2\nLiH\nLi 0 0 0\nH 0 0 1.6\n",
        // The 1s core frozen; σ and σ*, below the 2p π pair.
        core: &[0],
        active: &[1, 2],
    },
    Member {
        name: "H2O",
        geom: "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n",
        core: &[0],
        active: &[1, 2, 3, 4, 5, 6],
    },
];

struct Frame {
    ctx: Ctx,
    overlap: Matrix<f64>,
    h_core: Matrix<f64>,
    eri: Vec<f64>,
    scf: rhf::RhfResult,
}

fn frame(member: &Member) -> Frame {
    let ctx = Ctx::new();
    let mol = io::parse(member.geom, io::Format::Xyz, 0, 1).expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let overlap = one(OneElectronOperator::Overlap);
    let h_core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("h");
    let scf = rhf::run(&ctx, &mol, &basis, &engine, ScfSettings::default()).expect("rhf");
    Frame {
        ctx,
        overlap,
        h_core,
        eri,
        scf,
    }
}

/// The converged frame times `1 + P`, with `P` a fixed dense unsymmetric
/// pattern of multiples of 2⁻¹⁶: every orbital mixed with every other and
/// rescaled, by about one part in ten thousand.
fn perturbed(coefficients: &Matrix<f64>) -> Matrix<f64> {
    let n = coefficients.cols();
    let mut mix = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            let pattern = ((3 * p + 5 * q) % 7) as f64 - 3.0;
            mix.set(p, q, f64::from(u8::from(p == q)) + pattern / 65_536.0);
        }
    }
    coefficients.matmul(&mix).expect("mixed frame")
}

/// The frame `C (CᵀSC)^(−1/2)` by the dense symmetric eigensolver, and how far
/// from orthonormal that leaves it.
fn lowdin(ctx: &Ctx, overlap: &Matrix<f64>, c: &Matrix<f64>) -> (Matrix<f64>, f64) {
    let metric = |c: &Matrix<f64>| {
        c.transpose()
            .matmul(overlap)
            .and_then(|sc| sc.matmul(c))
            .expect("metric")
    };
    let n = c.cols();
    let (values, vectors) = linalg::eigh(ctx, &metric(c)).expect("metric eigenvectors");
    let mut x = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            let entry: f64 = (0..n)
                .map(|k| vectors.get(p, k) * vectors.get(q, k) / values[k].sqrt())
                .sum();
            x.set(p, q, entry);
        }
    }
    let frame = c.matmul(&x).expect("orthonormalized frame");
    let off = metric(&frame)
        .axpy(-1.0, &Matrix::identity(n))
        .expect("defect")
        .max_abs();
    (frame, off)
}

/// The lowest electronic energy of a space in a frame, by the determinant
/// solver; for a Hamiltonian the operator crate can hold densely, by its
/// Jordan–Wigner matrix too.
fn lowest(frame: &Frame, c: &Matrix<f64>, space: &ActiveSpace, what: &str) -> f64 {
    let ctx = &frame.ctx;
    let h = active::hamiltonian(ctx, &frame.h_core, &frame.eri, c, space).expect("hamiltonian");
    let sector = Sector {
        alpha: space.electrons / 2,
        beta: space.electrons / 2,
    };
    let reference = casci::run(ctx, &h, sector).expect("determinant solve");
    assert!(
        reference.residual_norm < REFERENCE_TOLERANCE && reference.norm_error < 1e-12,
        "{what}: the reference eigenpair is not converged: residual {:.3e}",
        reference.residual_norm
    );
    if h.one_body.rows() <= 2 {
        let mapped = jordan_wigner::hamiltonian(&h.one_body, &h.two_body).expect("jw");
        let (e0, _) = ground_state_in_sector(ctx, &mapped, space.electrons, 0).expect("jw ground");
        assert!(
            (e0 - reference.active_energy).abs() < REFERENCE_TOLERANCE,
            "{what}: determinant solver {:.12}, mapped matrix {e0:.12}",
            reference.active_energy
        );
    }
    reference.energy
}

fn evidence(frame: &Frame, c: &Matrix<f64>) -> metric::Evidence {
    metric::run(
        &frame.ctx,
        &frame.overlap,
        Source {
            one_body: &frame.h_core,
            two_body: &frame.eri,
            coefficients: c,
        },
    )
    .expect("enclosed metric")
}

/// Every reported upper bound is at least its double-double value, and no
/// more than `slack` (relative) plus `floor` (absolute) above it.
fn covers(what: &str, r: &metric::Evidence, x: &Exact, slack: f64, floor: f64) {
    for (label, bound, value) in [
        ("defect", r.metric_defect_upper(), x.delta),
        ("shift", r.orthonormalizer_shift_upper(), x.eps),
        ("one-body weight", r.one_body_weight_upper_ha(), x.one_body),
        ("two-body weight", r.two_body_weight_upper_ha(), x.two_body),
        ("composition", r.correction_upper_ha(), x.composed),
    ] {
        assert!(
            value.at_most(bound),
            "{what}: {label} {bound:e} is below the exact {:e}",
            value.0
        );
        assert!(
            bound <= value.0 * (1.0 + slack) + floor,
            "{what}: {label} {bound:e} is far above the exact {:e}",
            value.0
        );
    }
    assert!(
        x.difference.at_most(r.correction_upper_ha()),
        "{what}: b {:e} is below the one-norm of the integral difference {:e}",
        r.correction_upper_ha(),
        x.difference.0
    );
}

#[test]
fn converged_frames_pay_only_for_rounding() {
    for member in MEMBERS {
        let frame = frame(member);
        let c = &frame.scf.coefficients;
        let r = evidence(&frame, c);
        let x = exact(&frame.overlap, &frame.h_core, &frame.eri, c);
        eprintln!(
            "{:<4} converged: defect <= {:.3e} (exact {:.3e}), shift <= {:.3e}, weights {:.4} + \
             {:.4} Ha, b {:.3e} Ha (exact integral-difference one-norm {:.3e})",
            member.name,
            r.metric_defect_upper(),
            x.delta.0,
            r.orthonormalizer_shift_upper(),
            r.one_body_weight_upper_ha(),
            r.two_body_weight_upper_ha(),
            r.correction_upper_ha(),
            x.difference.0
        );
        // The enclosure's own width is of the order of the frame's true
        // defect here, so no relative tightness is asked of the small ones.
        covers(member.name, &r, &x, 1e-9, 1e-9);
        assert_eq!((r.ao_functions(), r.orbitals()), (c.rows(), c.cols()));
        assert!(r.metric_defect_upper() < 1e-12, "{}", member.name);
        assert!(r.correction_upper_ha() < 1e-9, "{}", member.name);
        let term = r.term();
        assert_eq!(term.kind, TermKind::Numeric);
        assert_eq!(term.basis, ConfidenceBasis::Bound);
        assert_eq!(term.plus.to_bits(), r.correction_upper_ha().to_bits());
        assert_eq!(term.minus.to_bits(), r.correction_upper_ha().to_bits());
    }
}

#[test]
fn a_frame_that_is_not_orthonormal_is_bounded_in_energy() {
    for member in MEMBERS {
        let frame = frame(member);
        let converged = &frame.scf.coefficients;
        let n = converged.cols();
        let c = perturbed(converged);
        let r = evidence(&frame, &c);
        let x = exact(&frame.overlap, &frame.h_core, &frame.eri, &c);
        covers(member.name, &r, &x, 1e-8, 0.0);
        let b = r.correction_upper_ha();
        assert!(
            x.delta.0 > 1e-4 && r.metric_defect_upper() < metric::MAX_DEFECT,
            "{}: defect {:e}",
            member.name,
            x.delta.0
        );

        let (orthonormal, off) = lowdin(&frame.ctx, &frame.overlap, &c);
        assert!(off < 1e-13, "{}: Löwdin frame defect {off:e}", member.name);
        let whole = ActiveSpace {
            core: Vec::new(),
            active: (0..n).collect(),
            electrons: 2 * frame.scf.n_occupied,
        };
        let part = ActiveSpace {
            core: member.core.to_vec(),
            active: member.active.to_vec(),
            electrons: 2 * (frame.scf.n_occupied - member.core.len()),
        };
        let label = |which: &str| format!("{} {which}", member.name);
        let model = lowest(&frame, &c, &whole, &label("model"));
        let actual = lowest(&frame, &orthonormal, &whole, &label("orthonormalized"));
        // The whole-frame energy does not depend on the orbitals spanning it:
        // the orthonormalized frame gives the converged frame's full CI.
        let canonical = lowest(&frame, converged, &whole, &label("converged"));
        assert!(
            (actual - canonical).abs() < REFERENCE_TOLERANCE,
            "{}: full CI {actual:.12} in the orthonormalized frame, {canonical:.12} in the \
             converged one",
            member.name
        );
        let shift = (model - actual).abs();
        let restricted = (lowest(&frame, &c, &part, &label("model space"))
            - lowest(&frame, &orthonormal, &part, &label("orthonormalized space")))
        .abs();
        eprintln!(
            "{:<4} perturbed: defect <= {:.4e}, shift <= {:.4e}, b {b:.4e} Ha; integral-difference \
             one-norm {:.4e} Ha; lowest energy moves {shift:.4e} Ha in the frame ({:.0} times \
             under b) and {restricted:.4e} Ha in ({}, {})",
            member.name,
            r.metric_defect_upper(),
            r.orthonormalizer_shift_upper(),
            x.difference.0,
            b / shift,
            part.electrons,
            part.active.len()
        );
        // Not vacuous: treating this frame as orthonormal moves the energy
        // by far more than the reference's own arithmetic.
        assert!(shift > 1e-6, "{}: shift {shift:e}", member.name);
        assert!(shift + REFERENCE_TOLERANCE <= b, "{}", member.name);
        assert!(restricted + REFERENCE_TOLERANCE <= b, "{}", member.name);
    }
}

#[test]
fn the_same_evidence_at_one_two_and_eight_workers() {
    let member = &MEMBERS[1];
    let frame = frame(member);
    let c = perturbed(&frame.scf.coefficients);
    let bits = |r: metric::Evidence| {
        [
            r.metric_defect_upper(),
            r.orthonormalizer_shift_upper(),
            r.one_body_weight_upper_ha(),
            r.two_body_weight_upper_ha(),
            r.correction_upper_ha(),
        ]
        .map(f64::to_bits)
    };
    let expected = bits(evidence(&frame, &c));
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("pool");
        assert_eq!(
            pool.install(|| bits(evidence(&frame, &c))),
            expected,
            "{workers} workers"
        );
    }
}
