//! The job's operator, factors and source comparison rebuilt from the native
//! SCF frame and the bare AO source, without the workflow.
use super::{Active, Ctx, JobSpec};
use qemicore_corr::ao2mo::x2c::source;
use qemicore_resource::{
    budget::active_subspace::determinants::{
        Sector, Space,
        transformed::{comparison, projection},
    },
    encoding, thc,
};
use qemicore_tensor::dense::Matrix;

pub(super) struct Reference {
    /// Constructed active one-body operator.
    pub one: Matrix<f64>,
    /// Constructed active integrals, the exact enclosed tensor.
    pub two: Vec<f64>,
    /// Doubly occupied electronic-core scalar.
    pub core: f64,
    /// Common nuclear pair energy.
    pub nuclear: f64,
    /// Normal-ordered one-body operator at the dense target.
    pub corrected: Matrix<f64>,
    /// Hermitian-projected Cholesky factors of `two` at 1e-8.
    pub vectors: Vec<Matrix<f64>>,
    /// AO-to-active comparison, lower and upper.
    pub bound: [f64; 2],
}

impl Reference {
    /// X2C-RHF with point nuclei and the canonical window of the request.
    pub(super) fn of(s: &JobSpec) -> Self {
        use qemicore_scf::x2c as scf;
        assert_eq!(s.method.method, "X2C-RHF");
        let ctx = Ctx::new();
        let m = qemicore_mol::io::xyz::parse(&s.mol.geom, s.mol.charge, s.mol.mult).unwrap();
        let b = qemicore_basis::BasisSet::build(&s.method.basis, &m).unwrap();
        let nuclei = scf::NuclearModel::Point;
        let settings = scf::Settings {
            convergence: 1e-12,
            max_iterations: 256,
            direct: true,
            ..Default::default()
        };
        let c = scf::run_rhf_with_nuclei(&ctx, &m, &b, settings, &nuclei)
            .unwrap()
            .coefficients()
            .clone();
        let ao = source::assemble(&ctx, &m, &b, &nuclei).unwrap();
        let input = comparison::Source {
            one_body: ao.one_body(),
            two_body: ao.two_body(),
            coefficients: &c,
        };
        let a = s.task.active_space.as_ref().unwrap();
        let occupied = m.occupation().unwrap().alpha;
        let (n, folded) = (a.orbitals as usize, occupied - a.electrons as usize / 2);
        let space = Space {
            core: (1 << folded) - 1,
            active: ((1 << n) - 1) << folded,
        };
        let sector = Sector {
            alpha: occupied,
            beta: occupied,
        };
        let target = projection::run(&ctx, input, space).unwrap();
        let plan = comparison::work_plan(c.rows(), c.cols(), sector, space).unwrap();
        let mut trial = vec![0.; plan.selected_dimension];
        trial[0] = 1.;
        let evidence = comparison::run(
            &ctx,
            input,
            sector,
            space,
            &trial,
            comparison::Active {
                one_body: &target.one_body,
                two_body: &target.two_body,
                scalar_ha: target.core_energy,
            },
        )
        .unwrap();
        let raw = qemicore_ints::cholesky::decompose(&ctx, &target.two_body, n, 1e-8).unwrap();
        // The explicit Hermitian part of each native factor.
        let vectors = raw
            .vectors
            .chunks_exact(n * n)
            .map(|values| {
                let mut w = Matrix::from_col_major(n, n, values.to_vec()).unwrap();
                for p in 0..n {
                    for q in 0..p {
                        let value = 0.5 * w.get(p, q) + 0.5 * w.get(q, p);
                        w.set(p, q, value);
                        w.set(q, p, value);
                    }
                }
                w
            })
            .collect();
        Self {
            corrected: encoding::corrected_one_body(&target.one_body, &target.two_body).unwrap(),
            one: target.one_body.clone(),
            two: target.two_body.clone(),
            core: target.core_energy,
            nuclear: ao.nuclear_repulsion(),
            vectors,
            bound: [evidence.minus_ha(), evidence.plus_ha()],
        }
    }

    pub(super) fn n(&self) -> usize {
        self.one.rows()
    }

    /// The complete original source every family is compared with.
    pub(super) fn active(&self) -> Active<'_> {
        Active {
            one_body: &self.one,
            factors: &self.vectors,
            scalar_ha: self.core,
        }
    }

    /// Restored SF and DF totals of `vectors` at a DF threshold.
    pub(super) fn restored(&self, ctx: &Ctx, vectors: &[Matrix<f64>], threshold: f64) -> [f64; 2] {
        let errors = qemicore_resource::budget::encoding_errors(
            ctx,
            &self.one,
            &self.corrected,
            vectors,
            threshold,
        )
        .unwrap();
        let offsets = encoding::energy_offsets(
            ctx,
            &self.corrected,
            vectors,
            &errors.double,
            qemicore_common::units::Energy::hartree(self.nuclear),
            qemicore_common::units::Energy::hartree(self.core),
        )
        .unwrap();
        [offsets[0].total, offsets[1].total]
    }

    /// A native fixed-rank integral fit: its reported relative residual, and
    /// the four-index tensor rebuilt by brute force from leaves and core,
    /// `(pq|rs) = sum_uv X_pu X_qu Z_uv X_rv X_sv`.
    pub(super) fn thc(&self, rank: usize, iterations: usize) -> (f64, Vec<f64>) {
        let ctx = Ctx::new();
        let n = self.n();
        let initial = thc::pair_leaves(&ctx, n, rank).unwrap();
        let fit = thc::fit_thc(
            &ctx,
            &self.vectors,
            &initial,
            thc::Settings {
                objective: thc::Objective::Integrals,
                max_iterations: iterations,
                ..Default::default()
            },
        )
        .unwrap();
        let (x, z) = (fit.leaves(), fit.core());
        let mut tensor = Vec::with_capacity(n.pow(4));
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let mut value = 0.;
                        for u in 0..rank {
                            for v in 0..rank {
                                value += x.get(p, u)
                                    * x.get(q, u)
                                    * z.get(u, v)
                                    * x.get(r, v)
                                    * x.get(s, v);
                            }
                        }
                        tensor.push(value);
                    }
                }
            }
        }
        (fit.relative_residual, tensor)
    }
}
