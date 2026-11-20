//! Electrostatic embedding against closed forms, the multipole expansion and
//! finite differences of the SCF energy.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::ScfSettings;
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::{rhf, uhf};
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm;
use qemicore_solv::embedding::{
    self, CONTRACT_SCHEMA, EmbeddingRequest, EmbeddingResponse, PointCharge, SelfEnergy,
};
use qemicore_solv::sum::Sum;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::special::erfc;

fn molecule(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
    Molecule::new(
        atoms
            .iter()
            .map(|(symbol, r)| Atom::new(symbol, Point::bohr(r[0], r[1], r[2])).unwrap())
            .collect(),
        charge,
        multiplicity,
    )
    .unwrap()
}

fn water_atoms() -> Vec<(&'static str, [f64; 3])> {
    vec![
        ("O", [0.0, 0.0, 0.2217]),
        ("H", [0.0, 1.4309, -0.8867]),
        ("H", [0.0, -1.4309, -0.8867]),
    ]
}

fn tight() -> ScfSettings {
    ScfSettings {
        convergence: 1e-10,
        ..ScfSettings::default()
    }
}

fn two_charges() -> Vec<PointCharge> {
    vec![
        PointCharge {
            position: [3.6, 1.1, -2.3],
            charge: 0.45,
        },
        PointCharge {
            position: [-2.9, -3.3, 2.6],
            charge: -0.6,
        },
    ]
}

/// Total RHF energy of water in `charges`, with the basis rebuilt for the
/// geometry given: what a finite difference of the energy must displace.
fn embedded_energy(atoms: &[(&str, [f64; 3])], charges: &[PointCharge]) -> f64 {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(atoms, 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let term = embedding::run(&ctx, &mol, &basis, &engine, charges).unwrap();
    rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term))
        .unwrap()
        .energy_total
}

/// A hydrogen atom in a one-function basis has a density that cannot respond,
/// so its energy in the field of a charge `q` at distance `R` is exactly
///
/// ```text
/// E(q) − E(0) = q [ 1/R − ⟨φ| 1/|r − R| |φ⟩ ],
/// ⟨φ| 1/|r − R| |φ⟩ = Σ_ij c_i c_j (π/p_ij)^{3/2} erf(√p_ij R)/R,   p_ij = a_i + a_j
/// ```
///
/// for the contracted s function `φ = Σ c_i exp(−a_i r²)`. The first term is
/// the proton, the second the electron; the closed form shares nothing with
/// the integral engine. This pins the sign and the magnitude of both terms,
/// at a distance where the electron cloud is penetrated and one where the
/// atom looks neutral.
#[test]
fn a_one_function_hydrogen_atom_feels_exactly_the_penetrated_potential() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&[("H", [0.2, -0.1, 0.4])], 0, 2);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    assert_eq!(basis.n_functions(), 1);
    let shell = &basis.shells[0];
    let gas = uhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();

    let attraction = |r: f64| {
        let (mut value, mut norm) = (0.0, 0.0);
        for (a, ca) in shell.exponents.iter().zip(&shell.coefficients) {
            for (b, cb) in shell.exponents.iter().zip(&shell.coefficients) {
                let p = a + b;
                let weight = ca * cb * (std::f64::consts::PI / p).powf(1.5);
                norm += weight;
                value += weight * (1.0 - erfc(p.sqrt() * r)) / r;
            }
        }
        value / norm
    };

    let direction = [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0];
    for (distance, charge) in [(1.5, 0.5), (1.5, -0.8), (4.0, 1.0), (25.0, -1.0)] {
        let site = PointCharge {
            position: [
                0.2 + distance * direction[0],
                -0.1 + distance * direction[1],
                0.4 + distance * direction[2],
            ],
            charge,
        };
        let term = embedding::run(&ctx, &mol, &basis, &engine, &[site]).unwrap();
        let embedded = uhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
        let shift = embedded.energy_total - gas.energy_total;
        let exact = charge * (1.0 / distance - attraction(distance));
        assert!(
            (shift - exact).abs() < 1e-11,
            "R = {distance}, q = {charge}: {shift} against {exact}"
        );
        // The parts, separately: nuclei repel a positive charge, electrons
        // attract it.
        let alpha = &embedded.alpha.density;
        let beta = &embedded.beta.density;
        let energy = term.energy(&Density::Unrestricted { alpha, beta }).unwrap();
        assert!((energy.nuclear - charge / distance).abs() < 1e-13);
        assert!((energy.electronic + charge * attraction(distance)).abs() < 1e-11);
        assert_eq!(energy.charge_self_energy, SelfEnergy::Excluded);
        if distance > 20.0 {
            // A neutral atom far away: the two terms cancel to the tail of
            // the Gaussian, which a wrong relative sign would turn into 2q/R.
            assert!(shift.abs() < 1e-13, "{shift}");
        }
    }
}

/// Far from a neutral molecule its potential is a multipole series,
///
/// ```text
/// φ(R) = μ·n/R² + (3 n·M·n − tr M)/(2R³) + O(1/R⁴),      n = R/|R|
/// ```
///
/// with `μ` the dipole and `M` the second-moment tensor of the charge
/// distribution. The embedding energy of the *gas-phase* density is exactly
/// `q φ(R)`. Both moments come from the engine's moment integrals, not from
/// this crate, and the expansion is tested to the order it claims: the
/// remainder after the dipole falls as `1/R³`, the remainder after the
/// quadrupole as `1/R⁴`, measured at two distances a factor of two apart.
#[test]
fn a_distant_charge_sees_the_scf_dipole_and_quadrupole() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("6-31g", &mol).unwrap();
    let gas = rhf::run(&ctx, &mol, &basis, &engine, tight()).unwrap();
    let position = |atom: &Atom| [atom.position.x, atom.position.y, atom.position.z];
    let moment = |operator: OneElectronOperator| {
        let integrals = engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .unwrap();
        -trace_product(&gas.density, &integrals)
    };

    let mut dipole = [0.0; 3];
    let mut second = [[0.0; 3]; 3];
    for a in Axis::ALL {
        let i = a.index();
        dipole[i] = moment(OneElectronOperator::Dipole(a));
        for atom in &mol.atoms {
            dipole[i] += f64::from(atom.z) * position(atom)[i];
        }
        for b in Axis::ALL {
            let j = b.index();
            second[i][j] = moment(OneElectronOperator::SecondMoment(a, b));
            for atom in &mol.atoms {
                second[i][j] += f64::from(atom.z) * position(atom)[i] * position(atom)[j];
            }
        }
    }
    // Water's dipole points from the oxygen toward the hydrogens: −z here.
    assert!(dipole[2] < -0.5 && dipole[0].abs() < 1e-9 && dipole[1].abs() < 1e-9);

    // The expansion is about the origin, so the charge is placed relative to
    // it, along a direction that is not a symmetry axis.
    let n = [0.36, 0.48, -0.8];
    let projection: f64 = (0..3).map(|i| dipole[i] * n[i]).sum();
    let trace = second[0][0] + second[1][1] + second[2][2];
    let quadratic: f64 = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| n[i] * second[i][j] * n[j])
        .sum();
    let charge = 0.7;
    let (mut after_dipole, mut after_quadrupole) = (Vec::new(), Vec::new());
    for distance in [30.0_f64, 60.0] {
        let site = PointCharge {
            position: [distance * n[0], distance * n[1], distance * n[2]],
            charge,
        };
        let term = embedding::run(&ctx, &mol, &basis, &engine, &[site]).unwrap();
        let first_order = term
            .energy(&Density::Restricted(&gas.density))
            .unwrap()
            .total;
        let dipole_term = charge * projection / distance.powi(2);
        let quadrupole_term = charge * (3.0 * quadratic - trace) / (2.0 * distance.powi(3));
        after_dipole.push((first_order - dipole_term).abs());
        after_quadrupole.push((first_order - dipole_term - quadrupole_term).abs());
        assert!(
            (first_order / dipole_term - 1.0).abs() < 2.0 / distance,
            "R = {distance}: {first_order} against {dipole_term}"
        );

        // The relaxed SCF lies below the first-order energy (the density
        // polarises), by an amount of second order in the field.
        let embedded = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
        let relaxation = embedded.energy_total - gas.energy_total - first_order;
        assert!(relaxation < 0.0, "{relaxation}");
        assert!(relaxation.abs() < 1e-2 * first_order.abs());
    }
    let (dipole_order, quadrupole_order) = (
        after_dipole[0] / after_dipole[1],
        after_quadrupole[0] / after_quadrupole[1],
    );
    println!(
        "remainders after the dipole {after_dipole:?} (ratio {dipole_order:.3}), after the \
         quadrupole {after_quadrupole:?} (ratio {quadrupole_order:.3})"
    );
    // 1/R³ doubles to an eighth, with the next order pushing the ratio up;
    // 1/R⁴ doubles to a sixteenth.
    assert!((8.0..12.0).contains(&dipole_order), "{dipole_order}");
    assert!(
        (14.0..20.0).contains(&quadrupole_order),
        "{quadrupole_order}"
    );
    assert!(after_quadrupole[0] < 0.5 * after_dipole[0]);
}

/// The force on an external charge is Hellmann–Feynman and therefore exact
/// for a converged SCF: checked against central differences of the *total*
/// SCF energy with the charge displaced. The potential at each charge is
/// `∂E/∂q`, checked the same way and against the energy's own linearity.
#[test]
fn forces_and_potentials_at_the_charges_match_finite_differences() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let atoms = water_atoms();
    let mol = molecule(&atoms, 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let charges = two_charges();
    let term = embedding::run(&ctx, &mol, &basis, &engine, &charges).unwrap();
    let embedded = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let density = Density::Restricted(&embedded.density);
    let response = term.sites(&ctx, &mol, &basis, &density).unwrap();
    assert_eq!(response.schema, CONTRACT_SCHEMA);

    // E^emb = Σ_k q_k φ_k: the energy assembled from the engine's matrices
    // against the potentials from the engine's density-contracted routine.
    let from_potentials: f64 = charges
        .iter()
        .zip(&response.potential)
        .map(|(c, v)| c.charge * v)
        .sum();
    assert!((from_potentials - response.energy.total).abs() < 1e-12);
    assert!(
        (response.energy.total - response.energy.electronic - response.energy.nuclear).abs()
            < 1e-15
    );

    let step = 2e-3;
    for (k, charge) in charges.iter().enumerate() {
        for axis in 0..3 {
            let displaced = |sign: f64| {
                let mut moved = charges.clone();
                moved[k].position[axis] += sign * step;
                embedded_energy(&atoms, &moved)
            };
            let numerical = -(displaced(1.0) - displaced(-1.0)) / (2.0 * step);
            let analytic = response.forces_on_charges[k][axis];
            assert!(
                (numerical - analytic).abs() < 2e-8,
                "charge {k} axis {axis}: {numerical} against {analytic}"
            );
            assert!((analytic - charge.charge * response.field[k][axis]).abs() < 1e-16);
        }
        // ∂E/∂q_k at fixed positions is the potential (Hellmann–Feynman in q).
        let dq = 1e-3;
        let varied = |sign: f64| {
            let mut changed = charges.clone();
            changed[k].charge += sign * dq;
            embedded_energy(&atoms, &changed)
        };
        let numerical = (varied(1.0) - varied(-1.0)) / (2.0 * dq);
        assert!(
            (numerical - response.potential[k]).abs() < 2e-8,
            "potential {k}: {numerical} against {}",
            response.potential[k]
        );
    }
}

/// The force on a quantum atom is the ordinary SCF gradient on the embedded
/// solution plus the embedding's own term; the sum is checked against central
/// differences of the total SCF energy with the atom (and its basis
/// functions) displaced. Newton's third law then closes the books: the forces
/// on the atoms and on the charges sum to zero.
#[test]
fn forces_on_the_atoms_match_finite_differences_and_balance_the_charges() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let atoms = water_atoms();
    let mol = molecule(&atoms, 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let charges = two_charges();
    let term = embedding::run(&ctx, &mol, &basis, &engine, &charges).unwrap();
    let embedded = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let density = Density::Restricted(&embedded.density);

    let own = term.forces_on_atoms(&ctx, &mol, &basis, &density).unwrap();
    let scf = qemicore_scf::grad::analytic::gradient(&ctx, &mol, &basis, &embedded).unwrap();
    let on_charges = term
        .sites(&ctx, &mol, &basis, &density)
        .unwrap()
        .forces_on_charges;

    // The step is small because the comparison is limited by the difference
    // formula, not by the forces: at 2e-3 Bohr the largest disagreement was
    // 5.8e-7, the size of the h² term for a bond stretch.
    let step = 5e-4;
    let mut largest: f64 = 0.0;
    for atom in 0..atoms.len() {
        for axis in 0..3 {
            let displaced = |sign: f64| {
                let mut moved = atoms.clone();
                moved[atom].1[axis] += sign * step;
                embedded_energy(&moved, &charges)
            };
            let numerical = -(displaced(1.0) - displaced(-1.0)) / (2.0 * step);
            let analytic = -scf[atom][axis] + own[atom][axis];
            largest = largest.max((numerical - analytic).abs());
            assert!(
                (numerical - analytic).abs() < 1e-7,
                "atom {atom} axis {axis}: {numerical} against {analytic}"
            );
        }
    }
    println!("largest analytic/numerical force difference {largest:.3e}");

    for axis in 0..3 {
        // The embedding's own terms are equal and opposite on their own …
        let embedding_only: f64 = own.iter().map(|f| f[axis]).sum::<f64>()
            + on_charges.iter().map(|f| f[axis]).sum::<f64>();
        assert!(
            embedding_only.abs() < 1e-11,
            "axis {axis}: {embedding_only}"
        );
        // … and so are the total forces, because the SCF gradient of an
        // isolated-molecule expression sums to zero for any density.
        let scf_sum: f64 = scf.iter().map(|g| g[axis]).sum();
        assert!(scf_sum.abs() < 1e-9, "axis {axis}: {scf_sum}");
    }
    // The charges do push on the molecule: this is not zero equal to zero.
    assert!(on_charges.iter().any(|f| f.iter().any(|c| c.abs() > 1e-3)));
}

/// The data contract survives a round trip through JSON, refuses fields it
/// does not define, and its reply carries per-charge arrays in request order.
#[test]
fn the_contract_round_trips_through_json() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let text = r#"{
        "schema": "qemicore.embedding/1",
        "charges": [
            {"position": [3.6, 1.1, -2.3], "charge": 0.45},
            {"position": [-2.9, -3.3, 2.6], "charge": -0.6}
        ]
    }"#;
    let request: EmbeddingRequest = serde_json::from_str(text).unwrap();
    request.validate().unwrap();
    assert_eq!(request, EmbeddingRequest::new(two_charges()));

    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let term = embedding::run(&ctx, &mol, &basis, &engine, &request.charges).unwrap();
    let embedded = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&term)).unwrap();
    let response = term
        .sites(&ctx, &mol, &basis, &Density::Restricted(&embedded.density))
        .unwrap();
    assert_eq!(response.potential.len(), 2);
    assert_eq!(response.field.len(), 2);
    assert_eq!(response.forces_on_charges.len(), 2);
    let json = serde_json::to_string(&response).unwrap();
    assert!(json.contains(r#""charge_self_energy":"excluded""#));
    let back: EmbeddingResponse = serde_json::from_str(&json).unwrap();
    assert_eq!(back, response);

    // A width, or any other field the contract does not define, is refused
    // at the boundary rather than dropped.
    let smeared = r#"{"schema": "qemicore.embedding/1",
        "charges": [{"position": [1.0, 0.0, 0.0], "charge": 1.0, "width": 0.5}]}"#;
    assert!(serde_json::from_str::<EmbeddingRequest>(smeared).is_err());
    let foreign: EmbeddingRequest =
        serde_json::from_str(r#"{"schema": "other/2", "charges": []}"#).unwrap();
    assert_eq!(foreign.validate().unwrap_err().code(), "INVALID_INPUT");
}

/// Contributions combine through [`Sum`]: a sum of one is that one to the
/// bit, and a vacuum continuum added to an embedding changes nothing.
#[test]
fn a_sum_of_contributions_is_what_its_members_add_to() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let embedding = embedding::run(&ctx, &mol, &basis, &engine, &two_charges()).unwrap();
    let alone = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&embedding)).unwrap();

    let single = Sum::new(vec![&embedding]).unwrap();
    let wrapped = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&single)).unwrap();
    assert_eq!(wrapped.energy_total.to_bits(), alone.energy_total.to_bits());

    let vacuum = cpcm::run(&ctx, &mol, &basis, &engine, cpcm::Settings::new(1.0)).unwrap();
    let both = Sum::new(vec![&vacuum, &embedding]).unwrap();
    assert_eq!(both.names(), ["cpcm", "point-charge-embedding"]);
    let combined = rhf::run_with(&ctx, &mol, &basis, &engine, tight(), Some(&both)).unwrap();
    assert_eq!(
        combined.energy_total.to_bits(),
        alone.energy_total.to_bits()
    );

    // With a real dielectric the sum's energy is the members' energies added.
    let solvent = cpcm::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        cpcm::Settings {
            cavity: CavitySettings {
                radius_scale: 1.2,
                frequency: 2,
            },
            ..cpcm::Settings::new(78.39)
        },
    )
    .unwrap();
    let density = Density::Restricted(&alone.density);
    let sum = Sum::new(vec![&solvent, &embedding]).unwrap();
    let total = sum.evaluate(&ctx, &density).unwrap();
    let (a, b) = (
        solvent.evaluate(&ctx, &density).unwrap(),
        embedding.evaluate(&ctx, &density).unwrap(),
    );
    assert!((total.energy - a.energy - b.energy).abs() < 1e-13);
    let expected = a
        .fock
        .unwrap()
        .alpha()
        .axpy(1.0, b.fock.unwrap().alpha())
        .unwrap();
    assert!(
        total
            .fock
            .unwrap()
            .alpha()
            .axpy(-1.0, &expected)
            .unwrap()
            .max_abs()
            < 1e-14
    );
}

#[test]
fn the_embedding_is_bitwise_identical_at_one_two_and_eight_threads() {
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    // More charges than one batch, so the batched fold is exercised.
    let charges: Vec<PointCharge> = (0..70)
        .map(|k| {
            let t = f64::from(k);
            PointCharge {
                position: [6.0 + (t * 0.7).sin(), 4.0 * (t * 0.3).cos(), -5.0 + 0.1 * t],
                charge: 0.3 * (t * 1.3).sin(),
            }
        })
        .collect();
    let n = basis.n_functions();
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, 0.1 + 0.05 * ((i + j) % 5) as f64);
        }
    }
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let term = embedding::run(&ctx, &mol, &basis, &MdEngine::new(), &charges).unwrap();
                let forces = term
                    .forces_on_atoms(&ctx, &mol, &basis, &Density::Restricted(&p))
                    .unwrap();
                let mut bits: Vec<u64> = term
                    .one_electron()
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                bits.extend(forces.iter().flatten().map(|v| v.to_bits()));
                bits
            })
    };
    let reference = run(1);
    assert_eq!(reference, run(2));
    assert_eq!(reference, run(8));
}

#[test]
fn malformed_charges_memory_and_cancellation_are_refused() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule(&water_atoms(), 0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let good = PointCharge {
        position: [4.0, 0.0, 0.0],
        charge: 1.0,
    };

    assert_eq!(
        embedding::run(&ctx, &mol, &basis, &engine, &[])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    // On top of the oxygen nucleus, and within rounding of a hydrogen.
    for position in [[0.0, 0.0, 0.2217], [0.0, 1.4309 + 1e-9, -0.8867]] {
        let error = embedding::run(
            &ctx,
            &mol,
            &basis,
            &engine,
            &[
                good,
                PointCharge {
                    position,
                    charge: 0.5,
                },
            ],
        )
        .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("nucleus"));
    }
    for bad in [
        PointCharge {
            position: [f64::INFINITY, 0.0, 0.0],
            charge: 1.0,
        },
        PointCharge {
            position: [4.0, 0.0, 0.0],
            charge: f64::NAN,
        },
    ] {
        assert_eq!(
            embedding::run(&ctx, &mol, &basis, &engine, &[bad])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }

    let term = embedding::run(&ctx, &mol, &basis, &engine, &[good]).unwrap();
    assert_eq!(term.name(), "point-charge-embedding");
    assert_eq!(term.charges(), &[good]);
    let wrong = Matrix::zeros(2, 2);
    assert_eq!(
        term.evaluate(&ctx, &Density::Restricted(&wrong))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );

    // The batch of matrices is admitted before an integral is evaluated: 65
    // matrices of 58² in cc-pVTZ are 1.7 MB.
    let large = BasisSet::build("cc-pvtz", &mol).unwrap();
    let many = vec![good; 64];
    let tight = Ctx::new().with_memory_limit(1 << 20);
    let error = embedding::run(&tight, &mol, &large, &engine, &many).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tight.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        embedding::run(&cancelled, &mol, &basis, &engine, &[good])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let n = basis.n_functions();
    let p = Matrix::identity(n);
    for error in [
        term.evaluate(&cancelled, &Density::Restricted(&p))
            .map(|_| ())
            .unwrap_err(),
        term.sites(&cancelled, &mol, &basis, &Density::Restricted(&p))
            .map(|_| ())
            .unwrap_err(),
        term.forces_on_atoms(&cancelled, &mol, &basis, &Density::Restricted(&p))
            .map(|_| ())
            .unwrap_err(),
    ] {
        assert_eq!(error.code(), "CANCELLED");
    }
}
