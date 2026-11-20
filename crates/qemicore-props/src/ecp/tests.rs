use super::*;
use qemicore_basis::ecp_library;
use qemicore_common::ctx::{Detail, Progress, ProgressSink};
use qemicore_ints::{Derivative, IntegralEngine};
use qemicore_mol::{Atom, Molecule};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn molecule(charge: i32, transform: impl Fn(Point) -> Point) -> Molecule {
    Molecule {
        atoms: vec![
            Atom {
                z: 11,
                position: transform(Point::bohr(0.3, -0.2, 0.7)),
            },
            Atom {
                z: 17,
                position: transform(Point::bohr(1.1, 0.4, 4.5)),
            },
        ],
        charge,
        multiplicity: if charge == 0 { 1 } else { 2 },
    }
}

fn spherical_density(pair: &PairedBasis) -> Matrix<f64> {
    // Deliberately supplied spherical charge densities, not HF determinants.
    let mut p = Matrix::zeros(pair.basis().n_functions(), pair.basis().n_functions());
    p.set(0, 0, 0.5);
    p.set(8, 8, 7.5 - f64::from(pair.molecule().charge));
    p
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-10, "{a:.15} != {b:.15}");
}

#[test]
fn spherical_densities_reduce_to_independent_effective_point_charges() {
    let ctx = Ctx::new();
    for charge in [0, 1] {
        let mol = molecule(charge, |p| p);
        let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
        let p = spherical_density(&pair);
        let out = moments(&ctx, &pair, &p).unwrap();
        let a = mol.atoms[0].position;
        let b = mol.atoms[1].position;
        let origin = [
            (11. * a.x + 17. * b.x) / 28.,
            (11. * a.y + 17. * b.y) / 28.,
            (11. * a.z + 17. * b.z) / 28.,
        ];
        assert_eq!(
            out.dipole.origin.map(f64::to_bits),
            origin.map(f64::to_bits)
        );
        assert_eq!(
            out.quadrupole.origin.map(f64::to_bits),
            origin.map(f64::to_bits)
        );
        close(out.electron_count, 8. - f64::from(charge));
        let mut dip = [0.; 3];
        let mut quad = [[0.; 3]; 3];
        for (atom, q) in mol.atoms.iter().zip([0.5, -0.5 + f64::from(charge)]) {
            let r = [
                atom.position.x - origin[0],
                atom.position.y - origin[1],
                atom.position.z - origin[2],
            ];
            let r2 = r.iter().map(|v| v * v).sum::<f64>();
            for i in 0..3 {
                dip[i] += q * r[i];
                for j in 0..3 {
                    quad[i][j] += 0.5 * q * (3. * r[i] * r[j] - if i == j { r2 } else { 0. });
                }
            }
        }
        for (i, expected) in quad.iter().enumerate() {
            close(out.dipole.au[i], dip[i]);
            for (actual, expected) in out.quadrupole.traceless_au[i].iter().zip(expected) {
                close(*actual, *expected);
            }
        }
        assert_eq!(pair.molecule(), &mol);
        // Explicitly restore ten spherical core electrons at each site in two
        // different radial contractions. Their intrinsic quadrupole is purely
        // isotropic, so legacy all-electron moments must reduce to this model.
        for (na, cl) in [(0, 8), (1, 9)] {
            let mut restored = p.clone();
            restored.set(na, na, restored.get(na, na) + 10.);
            restored.set(cl, cl, restored.get(cl, cl) + 10.);
            let d = crate::native_moments::dipole(&ctx, &mol, pair.basis(), &restored).unwrap();
            let q = crate::native_moments::quadrupole(&ctx, &mol, pair.basis(), &restored).unwrap();
            for i in 0..3 {
                close(d.au[i], out.dipole.au[i]);
                for j in 0..3 {
                    close(q.traceless_au[i][j], out.quadrupole.traceless_au[i][j]);
                }
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn charged_translation_rotation_and_atom_order_preserve_the_expected_tensors() {
    let ctx = Ctx::new();
    for charge in [0, 1] {
        let pair = ecp_library::build(&ctx, "LANL2DZ", &molecule(charge, |p| p)).unwrap();
        let p = spherical_density(&pair);
        let original = moments(&ctx, &pair, &p).unwrap();
        let shifted = ecp_library::build(
            &ctx,
            "LANL2DZ",
            &molecule(charge, |p| Point::bohr(p.x + 13., p.y - 7., p.z + 5.)),
        )
        .unwrap();
        let shifted = moments(&ctx, &shifted, &p).unwrap();
        let rotated = ecp_library::build(
            &ctx,
            "LANL2DZ",
            &molecule(charge, |p| Point::bohr(-p.y, p.x, p.z)),
        )
        .unwrap();
        let rotated = moments(&ctx, &rotated, &p).unwrap();
        let indices = [1, 0, 2];
        let signs = [-1., 1., 1.];
        for i in 0..3 {
            close(shifted.dipole.au[i], original.dipole.au[i]);
            close(
                rotated.dipole.au[i],
                signs[i] * original.dipole.au[indices[i]],
            );
            for j in 0..3 {
                close(
                    shifted.quadrupole.traceless_au[i][j],
                    original.quadrupole.traceless_au[i][j],
                );
                close(
                    rotated.quadrupole.traceless_au[i][j],
                    signs[i] * signs[j] * original.quadrupole.traceless_au[indices[i]][indices[j]],
                );
            }
        }
        let mut reversed = pair.molecule().clone();
        reversed.atoms.reverse();
        let reversed = ecp_library::build(&ctx, "LANL2DZ", &reversed).unwrap();
        let mut pp = Matrix::zeros(16, 16);
        pp.set(0, 0, p.get(8, 8));
        pp.set(8, 8, p.get(0, 0));
        let reversed = moments(&ctx, &reversed, &pp).unwrap();
        for i in 0..3 {
            close(reversed.dipole.au[i], original.dipole.au[i]);
            for j in 0..3 {
                close(
                    reversed.quadrupole.traceless_au[i][j],
                    original.quadrupole.traceless_au[i][j],
                );
            }
        }
    }
}

#[test]
fn iron_d_and_off_diagonal_density_matches_unshifted_integral_translation() {
    let ctx = Ctx::new();
    let mut mol = molecule(1, |p| p);
    mol.atoms[0].z = 26;
    mol.multiplicity = 1;
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let n = pair.basis().n_functions();
    let mut p = Matrix::identity(n);
    p.set(0, 1, 0.07);
    p.set(1, 0, 0.07);
    p.set(12, 14, -0.03);
    p.set(14, 12, -0.03);
    let matrix = |op| {
        MdEngine
            .one_electron(&ctx, &mol, pair.basis(), op, Derivative::Value)
            .unwrap()
    };
    let overlap = matrix(OneElectronOperator::Overlap);
    let count = crate::expectation::density_matrix(&ctx, &p, &overlap).unwrap();
    let expected = (pair.occupation().alpha + pair.occupation().beta) as f64;
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, p.get(i, j) * expected / count);
        }
    }
    let result = moments(&ctx, &pair, &p).unwrap();
    let origin = result.dipole.origin;
    let mut dip = [0.; 3];
    let mut second = [[0.; 3]; 3];
    for (atom, z) in mol.atoms.iter().zip([16., 7.]) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for i in 0..3 {
            dip[i] += z * r[i];
            for j in 0..3 {
                second[i][j] += z * r[i] * r[j];
            }
        }
    }
    for a in Axis::ALL {
        dip[a.index()] -=
            crate::expectation::density_matrix(&ctx, &p, &matrix(OneElectronOperator::Dipole(a)))
                .unwrap();
    }
    for (a, b) in Axis::PAIRS {
        let (i, j) = (a.index(), b.index());
        second[i][j] -= crate::expectation::density_matrix(
            &ctx,
            &p,
            &matrix(OneElectronOperator::SecondMoment(a, b)),
        )
        .unwrap();
        second[j][i] = second[i][j];
    }
    let mut shifted = [[0.; 3]; 3];
    for i in 0..3 {
        close(result.dipole.au[i], dip[i] - origin[i]);
        for j in 0..3 {
            shifted[i][j] =
                second[i][j] - origin[i] * dip[j] - dip[i] * origin[j] + origin[i] * origin[j];
        }
    }
    let trace = shifted[0][0] + shifted[1][1] + shifted[2][2];
    for (i, row) in shifted.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            close(
                result.quadrupole.traceless_au[i][j],
                0.5 * (3. * value - if i == j { trace } else { 0. }),
            );
        }
    }
}

#[test]
fn rejects_wrong_valence_counts_shapes_symmetry_and_nonfinite_density() {
    let ctx = Ctx::new();
    let pair = ecp_library::build(&ctx, "LANL2DZ", &molecule(0, |p| p)).unwrap();
    let base = spherical_density(&pair);
    let held = ctx.memory().used();
    for p in [
        Matrix::zeros(1, 1),
        Matrix::zeros(16, 15),
        Matrix::identity(16),
    ] {
        assert_eq!(
            moments(&ctx, &pair, &p).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    for (i, j, value) in [
        (0, 1, 0.1),
        (0, 0, f64::NAN),
        (0, 0, f64::INFINITY),
        (0, 0, 20.5),
    ] {
        let mut p = base.clone();
        p.set(i, j, value);
        assert_eq!(
            moments(&ctx, &pair, &p).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let mut overflow = base.clone();
    overflow.set(0, 0, f64::MAX);
    overflow.set(1, 1, f64::MAX);
    assert!(moments(&ctx, &pair, &overflow).is_err());
    assert_eq!(ctx.memory().used(), held);
}

struct Watch {
    root: Ctx,
    bytes: u64,
    leave: bool,
    seen: AtomicUsize,
}
impl ProgressSink for Watch {
    fn emit(&self, p: &Progress) {
        if !p.stage.contains("ecp-moments/") {
            return;
        }
        let leave = match p.detail {
            Detail::Enter => false,
            Detail::Leave { .. } => true,
            _ => return,
        };
        assert_eq!(self.root.memory().used(), self.bytes);
        self.seen.fetch_add(1, Ordering::SeqCst);
        if leave == self.leave {
            self.root.cancel_token().cancel();
        }
    }
}

#[test]
fn exact_short_live_parent_and_staged_cancellation_refund_complete_workspace() {
    let pair = ecp_library::build(&Ctx::new(), "LANL2DZ", &molecule(0, |p| p)).unwrap();
    let p = spherical_density(&pair);
    let bytes = workspace_bytes(&Ctx::new(), &pair).unwrap();
    let expected = moments(&Ctx::new(), &pair, &p).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        moments(&short, &pair, &p).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let held = exact.reserve_memory(1).unwrap();
    assert_eq!(
        moments(&exact, &pair, &p).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(moments(&exact, &pair, &p).unwrap(), expected);
    assert_eq!(exact.memory().used(), 0);
    for leave in [false, true] {
        let root = Ctx::new().with_memory_limit(bytes);
        let watch = Arc::new(Watch {
            root: root.clone(),
            bytes,
            leave,
            seen: AtomicUsize::new(0),
        });
        let ctx = root.with_progress(watch.clone());
        assert_eq!(moments(&ctx, &pair, &p).unwrap_err().code(), "CANCELLED");
        assert!(watch.seen.load(Ordering::SeqCst) > 0);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(moments(&ctx, &pair, &p).unwrap_err().code(), "CANCELLED");
}

/// `⟨μ|r − O|ν⟩ = ⟨μ|r|ν⟩ − O S`: the centred matrices against unshifted
/// native integrals and the overlap, for a charged pair whose centre is off
/// every atom, and against the electronic part of the dipole they must give.
#[test]
fn field_operators_are_the_unshifted_positions_less_origin_times_overlap() {
    let ctx = Ctx::new();
    let mol = molecule(1, |p| p);
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let held = ctx.memory().used();
    let field = field_operators(&ctx, &pair).unwrap();
    assert_eq!(ctx.memory().used(), held);
    let (a, b) = (mol.atoms[0].position, mol.atoms[1].position);
    let origin = [
        (11. * a.x + 17. * b.x) / 28.,
        (11. * a.y + 17. * b.y) / 28.,
        (11. * a.z + 17. * b.z) / 28.,
    ];
    assert_eq!(field.origin.map(f64::to_bits), origin.map(f64::to_bits));
    let matrix = |operator| {
        MdEngine
            .one_electron(
                &ctx,
                pair.molecule(),
                pair.basis(),
                operator,
                Derivative::Value,
            )
            .unwrap()
    };
    let overlap = matrix(OneElectronOperator::Overlap);
    let p = spherical_density(&pair);
    let reported = moments(&ctx, &pair, &p).unwrap().dipole;
    for axis in Axis::ALL {
        let k = axis.index();
        let expected = matrix(OneElectronOperator::Dipole(axis))
            .axpy(-origin[k], &overlap)
            .unwrap();
        let got = &field.position[k];
        assert!(got.is_symmetric(1e-13));
        assert!(got.axpy(-1., &expected).unwrap().max_abs() < 2e-12);
        // Effective ions (Na 1, Cl 7) less the electrons these matrices place.
        let ions = (a.x - origin[0], b.x - origin[0]);
        let ions = [
            ions,
            (a.y - origin[1], b.y - origin[1]),
            (a.z - origin[2], b.z - origin[2]),
        ][k];
        let electrons = crate::expectation::density_matrix(&ctx, &p, got).unwrap();
        close(reported.au[k], ions.0 + 7. * ions.1 - electrons);
    }
    // Admission is complete, exact, and refunded on refusal and cancellation.
    let bytes = field_operators_bytes(&Ctx::new(), &pair).unwrap();
    assert!(bytes > workspace_bytes(&Ctx::new(), &pair).unwrap());
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(field_operators(&exact, &pair).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        field_operators(&short, &pair).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        field_operators(&cancelled, &pair).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn valence_polarizability_symmetrizes_reports_asymmetry_and_refuses_nonfinite() {
    let raw = [[4., 1., -2.], [1.5, 5., 0.25], [-2., 0.75, 9.]];
    let got = valence_polarizability(&raw).unwrap();
    assert_eq!(
        got.tensor_au,
        [[4., 1.25, -2.], [1.25, 5., 0.5], [-2., 0.5, 9.]]
    );
    assert_eq!(got.asymmetry.to_bits(), 0.5_f64.to_bits());
    assert_eq!(got.field.to_bits(), 0.0_f64.to_bits());
    assert_eq!(got.isotropic().to_bits(), 6.0_f64.to_bits());
    // Δα² = ½[(Δ_xy)² + (Δ_yz)² + (Δ_zx)²] + 3 Σ α_ij², written out.
    let expected: f64 = 0.5 * (1. + 16. + 25.) + 3. * (1.25 * 1.25 + 4. + 0.25);
    assert!((got.anisotropy() - expected.sqrt()).abs() < 1e-14);
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        for (i, j) in [(0, 0), (1, 2)] {
            let mut broken = raw;
            broken[i][j] = bad;
            // The finite case: entries whose sums overflow.
            if bad.is_finite() {
                broken[j][i] = bad;
                broken[2][2] = bad;
            }
            assert_eq!(
                valence_polarizability(&broken).unwrap_err().code(),
                "NUMERIC"
            );
        }
    }
}
