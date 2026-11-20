//! Native numerical validation of one test-only physical basis/ECP candidate.
//! Not public ECP jobs, SCF validation or physical-accuracy certification.

#[path = "fixtures/sbkjc_li.rs"]
mod fixture;

use qemicore_basis::{BasisSet, ecp::SemilocalEcp};
use qemicore_common::{QError, ctx::Ctx};
use qemicore_ints::relativistic::{ecp, semilocal};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dense::Matrix;

fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    model: &SemilocalEcp,
    tolerance: f64,
) -> qemicore_common::Result<semilocal::Terms> {
    semilocal::terms(
        ctx,
        mol,
        basis,
        &[semilocal::Site {
            atom: 0,
            potential: model,
        }],
        semilocal::Settings {
            tolerance,
            max_rounds: 2,
        },
    )
}

fn compare(left: &Matrix<f64>, right: &Matrix<f64>, tolerance: f64) {
    assert_eq!((left.rows(), left.cols()), (right.rows(), right.cols()));
    assert!(left.all_finite() && right.all_finite());
    for (index, (&a, &b)) in left.as_slice().iter().zip(right.as_slice()).enumerate() {
        assert!((a - b).abs() < tolerance, "element {index}: {a} != {b}");
    }
}

#[test]
fn fixture_retains_notice_source_and_raw_radial_conventions() {
    assert!(fixture::NOTICE.contains("Copyright (c) 2020"));
    assert!(fixture::NOTICE.contains("POSSIBILITY OF SUCH DAMAGE."));
    assert!(fixture::PROVENANCE.contains("4adaf1372c7101620ca1a9f3130be9ae97fb8f30"));
    assert!(fixture::PROVENANCE.contains("10.1063/1.447604"));
    assert!(fixture::PROVENANCE.contains("10.1021/ja00523a008"));
    let model = fixture::potential();
    assert_eq!(model.local().atomic_number(), 3);
    assert_eq!(model.local().core_electrons(), 2);
    let local = model.local().terms()[0];
    assert_eq!(local.power(), -1);
    assert_eq!(local.coefficient().to_bits(), (-0.730_630_0_f64).to_bits());
    assert_eq!(model.channels().len(), 1);
    assert_eq!(model.channels()[0].l(), 0);
    let terms = model.channels()[0].corrections();
    assert_eq!([terms[0].power(), terms[1].power()], [-2, 0]);
    assert_eq!(terms[0].coefficient().to_bits(), 1.801_310_0_f64.to_bits());
    assert_eq!(terms[1].coefficient().to_bits(), 3.549_710_0_f64.to_bits());
}

#[test]
fn lithium_quadrature_matches_native_analytic_one_center_integrals() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::molecule(None, Point::bohr(0.0, 0.0, 0.0));
    assert_eq!(basis.n_functions(), 8);
    let model = fixture::potential();
    let exact = ecp::one_center_terms(&ctx, &mol, &basis, &model).unwrap();
    let quadrature = run(&ctx, &mol, &basis, &model, 1e-11).unwrap();
    compare(&quadrature.hamiltonian.attraction, &exact.attraction, 2e-11);
    assert_eq!(quadrature.hamiltonian.effective_charges, [1]);
    assert_eq!(quadrature.hamiltonian.removed_core_electrons, 2);
    assert_eq!(quadrature.hamiltonian.occupation.alpha, 1);
    assert_eq!(quadrature.hamiltonian.occupation.beta, 0);
    assert_eq!(mol.atoms[0].z, 3, "physical identity must not be rewritten");
    assert_eq!(quadrature.refinement.len(), 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn lih_refinements_agree_and_keep_effective_charge_bookkeeping() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::molecule(Some(3.0), Point::bohr(0.0, 0.0, 0.0));
    assert_eq!(basis.n_functions(), 10);
    let model = fixture::potential();
    let ordinary = run(&ctx, &mol, &basis, &model, 1e-10).unwrap();
    let tighter = run(&ctx, &mol, &basis, &model, 1e-11).unwrap();
    compare(
        &ordinary.hamiltonian.attraction,
        &tighter.hamiltonian.attraction,
        2e-10,
    );
    let h = &tighter.hamiltonian;
    assert_eq!(h.effective_charges, [1, 1]);
    assert_eq!(h.removed_core_electrons, 2);
    assert_eq!((h.occupation.alpha, h.occupation.beta), (1, 1));
    assert_eq!(h.nuclear_repulsion.to_bits(), (1.0_f64 / 3.0).to_bits());
    assert_eq!(tighter.refinement.len(), 1);
    let report = &tighter.refinement[0];
    assert!(report.radial_change_sum <= 1e-11);
    assert!(report.angular_change_sum <= 1e-11);
    assert_eq!(report.terms.len(), 2);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn translated_lih_preserves_the_complete_attraction_matrix() {
    let ctx = Ctx::new();
    let model = fixture::potential();
    let (mol, basis) = fixture::molecule(Some(3.0), Point::bohr(0.0, 0.0, 0.0));
    let original = run(&ctx, &mol, &basis, &model, 1e-10).unwrap();
    let (mol, basis) = fixture::molecule(Some(3.0), Point::bohr(1.0, -2.0, 0.5));
    let translated = run(&ctx, &mol, &basis, &model, 1e-10).unwrap();
    compare(
        &original.hamiltonian.attraction,
        &translated.hamiltonian.attraction,
        2e-11,
    );
    assert_eq!(
        original.hamiltonian.occupation,
        translated.hamiltonian.occupation
    );
    assert_eq!(
        original.hamiltonian.nuclear_repulsion.to_bits(),
        translated.hamiltonian.nuclear_repulsion.to_bits()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fixture_does_not_bypass_cancellation_or_workspace_admission() {
    let (mol, basis) = fixture::molecule(None, Point::bohr(0.0, 0.0, 0.0));
    let model = fixture::potential();
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        run(&cancelled, &mol, &basis, &model, 1e-10)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let limited = Ctx::new().with_memory_limit((8 << 20) - 1);
    assert_eq!(
        run(&limited, &mol, &basis, &model, 1e-10)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(cancelled.memory().used(), 0);
    assert_eq!(limited.memory().used(), 0);
}

#[test]
fn candidate_does_not_relax_the_existing_displacement_domain() {
    let ctx = Ctx::new();
    let (mol, basis) = fixture::molecule(Some(5.0), Point::bohr(0.0, 0.0, 0.0));
    let error = run(&ctx, &mol, &basis, &fixture::potential(), 1e-10).unwrap_err();
    assert!(matches!(error, QError::InvalidInput { .. }), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}
