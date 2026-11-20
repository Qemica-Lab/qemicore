//! The multireference baseline doing what it is for: staying close to the
//! exact energy where single-reference theories leave it.
//!
//! Every exact energy here is full configuration interaction by `casci` in
//! the same basis — an eigensolve over all determinants. No selected-CI
//! reference is needed: each system is chosen to fit the dense solver.

mod cc_support;
mod mrpt_support;

use cc_support::{Molecular, molecular, molecule, tight};
use mrpt_support::{Stream, dense_theory, set_symmetric};
use qemicore_common::ctx::Ctx;
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, CasscfResult};
use qemicore_corr::cc::ccsd;
use qemicore_corr::mp2::{self, Mp2Settings};
use qemicore_corr::mrpt::{self, Baseline, Reference, caspt2, nevpt2};
use qemicore_tensor::dense::Matrix;

fn casscf_settings() -> casscf::Settings {
    casscf::Settings {
        energy_tolerance: 1e-11,
        gradient_tolerance: 1e-8,
        ..casscf::Settings::default()
    }
}

fn everything() -> mrpt::Settings {
    mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            partially_contracted: true,
            uncontracted: true,
            ..nevpt2::Settings::default()
        }),
        caspt2: Some(caspt2::Settings::default()),
    }
}

fn optimise(ctx: &Ctx, mol: &Molecular, space: &ActiveSpace, sector: Sector) -> CasscfResult {
    let reference = casscf::Reference {
        core_hamiltonian: &mol.core,
        overlap: &mol.overlap,
        eri: &mol.eri,
        coefficients: &mol.coefficients,
        electrons: 2 * mol.occupied,
        nuclear_repulsion: mol.nuclear,
    };
    casscf::run(ctx, &reference, space, sector, casscf_settings()).expect("casscf")
}

/// The molecular orbital that is one atomic orbital and nothing else.
fn pure(mol: &Molecular, basis_function: usize) -> usize {
    (0..mol.nmo())
        .find(|&p| mol.coefficients.get(basis_function, p).abs() > 0.99)
        .expect("a symmetry-pure orbital")
}

/// Exact total energy in a sector with every orbital active.
fn full_ci(ctx: &Ctx, mol: &Molecular, sector: Sector) -> f64 {
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..mol.nmo()).collect(),
        electrons: sector.alpha + sector.beta,
    };
    let h = active::hamiltonian(ctx, &mol.core, &mol.eri, &mol.coefficients, &space).expect("h");
    casci::run(ctx, &h, sector).expect("full CI").energy + mol.nuclear
}

struct Row {
    label: String,
    exact: f64,
    hf: f64,
    mp2: f64,
    ccsd: Option<f64>,
    baseline: Baseline,
}

impl Row {
    fn error(&self, method: &str) -> f64 {
        self.baseline
            .entries
            .iter()
            .find(|entry| entry.method == method)
            .unwrap_or_else(|| panic!("no {method} entry"))
            .energy_total
            - self.exact
    }

    fn print(&self) {
        println!(
            "{:>22}  FCI {:.8}   errors (mEh): RHF {:8.3}  MP2 {:8.3}  CCSD {}",
            self.label,
            self.exact,
            1e3 * (self.hf - self.exact),
            1e3 * (self.mp2 - self.exact),
            self.ccsd.map_or("no convergence".into(), |e| format!(
                "{:8.3}",
                1e3 * (e - self.exact)
            )),
        );
        for entry in &self.baseline.entries {
            println!(
                "{:>46} {:8.3}",
                entry.method,
                1e3 * (entry.energy_total - self.exact)
            );
        }
        if let Some(n) = &self.baseline.nevpt2 {
            println!(
                "{:>46} {:?}",
                "SC-NEVPT2 by class", n.strongly_contracted.classes
            );
        }
        if let Some(c) = &self.baseline.caspt2 {
            println!(
                "{:>46} {:?}; weight {:.4}, smallest denominator {:?}",
                "CASPT2 by class", c.classes, c.reference_weight, c.smallest_denominator
            );
        }
    }
}

fn row(ctx: &Ctx, label: String, mol: &Molecular, space: &ActiveSpace, sector: Sector) -> Row {
    let exact = mol.full_ci_electronic(ctx, 0) + mol.nuclear;
    let mp2 = mp2::run(
        ctx,
        &mol.eri,
        &mol.coefficients,
        &mol.orbital_energies,
        mol.occupied,
        Mp2Settings::default(),
    )
    .expect("mp2");
    let ccsd = ccsd::run(ctx, &mol.reference(), tight())
        .ok()
        .map(|result| mol.scf_total + result.correlation);
    let casscf = optimise(ctx, mol, space, sector);
    assert!(casscf.spin_squared.abs() < 1e-6, "a singlet reference");
    let baseline = mrpt::run(ctx, &casscf, &everything()).expect("baseline");
    Row {
        label,
        exact,
        hf: mol.scf_total,
        mp2: mol.scf_total + mp2.correlation,
        ccsd,
        baseline,
    }
}

/// Water with both bonds at `bond` bohr, in the xy plane.
fn water(ctx: &Ctx, bond: f64) -> Molecular {
    let half = 0.5 * 104.5_f64.to_radians();
    let (x, y) = (bond * half.sin(), bond * half.cos());
    let atoms = [("O", [0.0; 3]), ("H", [x, y, 0.0]), ("H", [-x, y, 0.0])];
    molecular(ctx, &molecule(&atoms, 0), "STO-3G")
}

#[test]
fn stretching_both_bonds_of_water_the_baseline_tracks_full_ci() {
    let ctx = Ctx::new();
    let equilibrium = 1.811;
    let sector = Sector { alpha: 2, beta: 2 };
    let mut rows = Vec::new();
    for factor in [1.0, 2.0] {
        let mol = water(&ctx, factor * equilibrium);
        // CAS(4,4): the two bonds and their antibonds. The oxygen 1s, the
        // lowest valence orbital and the out-of-plane lone pair (the one
        // orbital that is pure O 2p_z, basis function 4) stay in the core.
        let lone = pure(&mol, 4);
        assert!(lone < mol.occupied);
        let core = vec![0, 1, lone];
        let active: Vec<usize> = (0..mol.nmo()).filter(|p| !core.contains(p)).collect();
        let mut core = core;
        core.sort_unstable();
        let space = ActiveSpace {
            core,
            active,
            electrons: 4,
        };
        let row = row(&ctx, format!("H2O R = {factor} Re"), &mol, &space, sector);
        row.print();
        rows.push(row);
    }
    let stretched = &rows[1];
    for method in ["SC-NEVPT2", "PC-NEVPT2", "uncontracted NEVPT2", "CASPT2"] {
        let error = stretched.error(method).abs();
        assert!(
            error < stretched.error("CASSCF").abs(),
            "{method} improves on CASSCF"
        );
        assert!(
            error < (stretched.mp2 - stretched.exact).abs() / 10.0,
            "{method} against MP2"
        );
        if let Some(ccsd) = stretched.ccsd {
            assert!(
                error < (ccsd - stretched.exact).abs(),
                "{method} against CCSD"
            );
        }
        // And it stays uniformly good: the error barely moves along the
        // curve, where the single-reference ones grow by an order.
        let drift = (stretched.error(method) - rows[0].error(method)).abs();
        assert!(drift < 2e-3, "{method} drift {drift}");
    }
}

#[test]
fn stretching_a_hydrogen_chain_exercises_every_class() {
    let ctx = Ctx::new();
    let sector = Sector { alpha: 2, beta: 2 };
    let mut rows = Vec::new();
    for spacing in [1.8, 3.0] {
        let atoms: Vec<_> = (0..6)
            .map(|k| ("H", [0.0, 0.0, spacing * f64::from(k)]))
            .collect();
        let mol = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
        // CAS(4,4) of six orbitals: one core, one external.
        let space = active::window(mol.occupied, mol.nmo(), 4, 4).expect("window");
        let row = row(&ctx, format!("H6 spacing {spacing}"), &mol, &space, sector);
        row.print();
        let n = row.baseline.nevpt2.as_ref().expect("nevpt2");
        assert!(
            n.strongly_contracted.classes.iter().all(|&e| e < -1e-7),
            "all eight classes contribute"
        );
        let pc = n.partially_contracted.as_ref().expect("pc").correction;
        let uc = n.uncontracted.as_ref().expect("uc").correction;
        let sc = n.strongly_contracted.correction;
        assert!(
            uc < pc && pc < sc && sc < 0.0,
            "strict bound: {uc} {pc} {sc}"
        );
        println!("{:>46} SC/UC {:.5}  PC/UC {:.5}", "", sc / uc, pc / uc);
        assert!(sc / uc > 0.95);
        rows.push(row);
    }
    // Four active orbitals are not enough for six stretched hydrogens, and
    // second-order theory does not repair an inadequate active space: at the
    // stretched geometry the corrected energies are tens of mEh from full
    // CI. What holds at both geometries is that the correction recovers a
    // large part of what CASSCF misses and beats MP2; no claim against
    // CCSD is made here.
    for method in ["SC-NEVPT2", "PC-NEVPT2", "uncontracted NEVPT2", "CASPT2"] {
        for row in &rows {
            assert!(
                row.error(method).abs() < 0.6 * row.error("CASSCF").abs(),
                "{method}"
            );
            assert!(
                row.error(method).abs() < (row.mp2 - row.exact).abs(),
                "{method} vs MP2"
            );
        }
    }
}

#[test]
fn the_singlet_triplet_gap_of_a_hydrogen_chain_moves_towards_full_ci() {
    let ctx = Ctx::new();
    let atoms: Vec<_> = (0..4)
        .map(|k| ("H", [0.0, 0.0, 2.0 * f64::from(k)]))
        .collect();
    let mol = molecular(&ctx, &molecule(&atoms, 0), "STO-3G");
    let space = active::window(mol.occupied, mol.nmo(), 2, 2).expect("window");
    let singlet = Sector { alpha: 1, beta: 1 };
    let triplet = Sector { alpha: 2, beta: 0 };
    let exact = full_ci(&ctx, &mol, Sector { alpha: 3, beta: 1 })
        - full_ci(&ctx, &mol, Sector { alpha: 2, beta: 2 });
    let low = optimise(&ctx, &mol, &space, singlet);
    let high = optimise(&ctx, &mol, &space, triplet);
    assert!(low.spin_squared.abs() < 1e-6 && (high.spin_squared - 2.0).abs() < 1e-6);
    let low = mrpt::run(&ctx, &low, &everything()).expect("singlet");
    let high = mrpt::run(&ctx, &high, &everything()).expect("triplet");
    println!("H4/STO-3G singlet-triplet gap, FCI {:.3} mEh", 1e3 * exact);
    let mut errors = Vec::new();
    for (s, t) in low.entries.iter().zip(&high.entries) {
        assert_eq!(s.method, t.method);
        let gap = t.energy_total - s.energy_total;
        println!(
            "{:>24} {:9.3} mEh, error {:8.3}",
            s.method,
            1e3 * gap,
            1e3 * (gap - exact)
        );
        errors.push((s.method.clone(), (gap - exact).abs()));
    }
    let casscf = errors[0].1;
    for (method, error) in &errors[1..] {
        assert!(*error < casscf, "{method}: {error} against CASSCF {casscf}");
    }
}

/// Two half-filled sites with a strong on-site repulsion and one external
/// orbital at `level`: the Fock operator puts an active electron at about
/// `U/2`, the Dyall Hamiltonian at its true removal energy near zero.
fn two_sites_and_a_level(level: f64) -> ActiveHamiltonian {
    let n = 3;
    let mut h = Matrix::square(n);
    let mut g = vec![0.0; n.pow(4)];
    let mut stream = Stream(5);
    h.set(0, 1, -0.1);
    h.set(1, 0, -0.1);
    h.set(2, 2, level);
    for site in 0..2 {
        set_symmetric(&mut g, n, [site, site, site, site], 1.0);
        let coupling = 0.05 + 0.02 * stream.next();
        h.set(2, site, coupling);
        h.set(site, 2, coupling);
        set_symmetric(&mut g, n, [2, site, site, site], 0.03 * stream.next());
    }
    ActiveHamiltonian {
        one_body: h,
        two_body: g,
        core_energy: 0.0,
    }
}

#[test]
fn an_intruder_state_is_detected_and_a_level_shift_restores_a_finite_energy() {
    let ctx = Ctx::new();
    let space = ActiveSpace {
        core: Vec::new(),
        active: vec![0, 1],
        electrons: 2,
    };
    let sector = Sector { alpha: 1, beta: 1 };
    let at = |level: f64, shift: caspt2::Shift| {
        let h = two_sites_and_a_level(level);
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector,
        };
        let c = caspt2::run(
            &ctx,
            &reference,
            &caspt2::Settings {
                shift,
                ..caspt2::Settings::default()
            },
        );
        let n = nevpt2::run(&ctx, &reference, &nevpt2::Settings::default()).expect("nevpt2");
        (h, c, n)
    };
    // At 0.6 the smallest CASPT2 denominator is a few hundredths of a
    // Hartree: the energy is dominated by one state and the reference has
    // lost most of its weight. NEVPT2, whose denominator holds the true
    // removal energy of an active electron, sees nothing unusual.
    let (h, plain, n) = at(0.6, caspt2::Shift::None);
    let plain = plain.expect("still defined");
    let dense = dense_theory(&h, &space, sector, 0, 1e-7);
    println!(
        "plain CASPT2 {:.6} (dense {:.6}), smallest denominator {:?}, weight {:.4}; SC-NEVPT2 \
         {:.6}, smallest {:?}",
        plain.correction,
        dense.caspt2,
        plain.smallest_denominator,
        plain.reference_weight,
        n.strongly_contracted.correction,
        n.strongly_contracted.smallest_denominator
    );
    assert!((plain.correction - dense.caspt2).abs() < 1e-9);
    let smallest = plain.intruder().expect("detected");
    assert!(smallest > 0.0 && smallest < 0.05);
    assert_eq!(
        plain.small_denominators[0].value.to_bits(),
        smallest.to_bits()
    );
    assert_eq!(plain.small_denominators[0].class, mrpt::Class::External);
    assert!(plain.small_denominators[0].contribution < 0.5 * plain.correction);
    assert!(plain.reference_weight < 0.2);
    assert_eq!(n.small_denominator(), None);
    assert!(n.strongly_contracted.smallest_denominator.expect("gap") > 0.5);
    assert!(n.strongly_contracted.reference_weight > 0.9);
    assert!(plain.correction < 10.0 * n.strongly_contracted.correction);

    // A real shift: finite, back-corrected, and the reference is back.
    let (_, real, _) = at(0.6, caspt2::Shift::Real(0.3));
    let real = real.expect("shifted");
    let (uncorrected, norm) = dense.real_shifted(0.3);
    println!(
        "real shift 0.3: {:.6} = {uncorrected:.6} - 0.3 * {norm:.6}; weight {:.4}",
        real.correction, real.reference_weight
    );
    assert!((real.correction - (uncorrected - 0.3 * norm)).abs() < 1e-10);
    assert!((real.first_order_norm - norm).abs() < 1e-10);
    assert!(real.reference_weight > 0.9);
    assert!(real.correction > 0.2 * plain.correction && real.correction < 0.0);
    assert_eq!(real.label(), "CASPT2 (real shift 0.3)");
    // The shift does not hide the intruder: the denominators reported are
    // the unshifted ones.
    assert_eq!(real.intruder(), Some(smallest));

    let (_, imaginary, _) = at(0.6, caspt2::Shift::Imaginary(0.2));
    let imaginary = imaginary.expect("shifted");
    println!("imaginary shift 0.2: {:.6}", imaginary.correction);
    assert!((imaginary.correction - dense.imaginary_shifted(0.2)).abs() < 1e-10);
    assert!(imaginary.reference_weight > 0.9 && imaginary.correction < 0.0);

    // Lower the level and the intruder crosses the reference: there is no
    // plain CASPT2 energy to report, and none is.
    let (h, crossed, n) = at(0.55, caspt2::Shift::None);
    let error = crossed.expect_err("an intruder below the reference");
    assert_eq!(error.code(), "NUMERIC");
    assert!(error.to_string().contains("intruder state"), "{error}");
    assert!(n.strongly_contracted.smallest_denominator.expect("gap") > 0.45);
    let dense = dense_theory(&h, &space, sector, 0, 1e-7);
    let (_, real, _) = at(0.55, caspt2::Shift::Real(0.3));
    let real = real.expect("shifted past the intruder");
    let (uncorrected, norm) = dense.real_shifted(0.3);
    assert!((real.correction - (uncorrected - 0.3 * norm)).abs() < 1e-10);
    assert!(real.smallest_denominator.expect("reported") < 0.0);
    let (_, small, _) = at(0.55, caspt2::Shift::Real(0.01));
    assert_eq!(small.expect_err("shift too small").code(), "NUMERIC");
    let (_, imaginary, _) = at(0.55, caspt2::Shift::Imaginary(0.2));
    let imaginary = imaginary.expect("always defined");
    assert!((imaginary.correction - dense.imaginary_shifted(0.2)).abs() < 1e-10);
}
