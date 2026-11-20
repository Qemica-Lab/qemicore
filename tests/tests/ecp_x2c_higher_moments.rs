//! Octupole and hexadecapole moments on the paired-ECP and X2C routes.
//!
//! What each number is, and what it is held against here:
//!
//! * **ECP**: the Buckingham moment of the explicit valence pseudo-density plus
//!   effective point ions of charge Z minus the replaced core, about the
//!   physical nuclear-charge centre. The property API is held against raw
//!   monomial moments about the coordinate origin, shifted by the binomial
//!   theorem and detraced in Legendre form in this file; the jobs of all five
//!   methods against the ordinary all-electron route for molecules that
//!   replace no core.
//! * **X2C**: the same tensors with the electronic moment picture-changed, a
//!   fixed-decoupling expectation. The property API is held against the
//!   ordinary moments when the lifts are replaced by their nonrelativistic
//!   limit; the jobs against the ordinary route for light molecules, a closed
//!   shell and a doublet with a beta electron, from which they may differ
//!   only by a correction of order (Zα)². The operator
//!   itself is held against quadrature, field-gradient energy derivatives and
//!   the speed-of-light limit beside its definition in `qemicore-ints`.
use qemicore_basis::{BasisSet, Shell, ecp_library, view::GaussianBasis};
use qemicore_common::{
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{CalcResult, Status},
    },
};
use qemicore_ints::{
    MdEngine, OneElectronOperator,
    operator::MolecularOperator,
    relativistic::{
        semilocal::{Site, analytic::extended::Envelope},
        x2c,
    },
};
use qemicore_mol::{Atom, Molecule, Point, io};
use qemicore_scf::model::{self, extended};
use qemicore_tensor::{dense::Matrix, operator::OneBody};
use qemicore_workflow::{
    capabilities::capabilities_document,
    execute,
    plan::plan_with_ctx,
    settings::canonical_spec,
    store::{self, CacheKey, ResultStore, SqliteStore},
};
use serde_json::{Value, json};

const COMPOSITE: &str = "LANL2DZ+6-31G";
const RANKS: [(&str, usize); 2] = [("octupole", 3), ("hexadecapole", 4)];

// ---------------------------------------------------------------------------
// Tensors of either rank, flattened row-major over x, y, z.
// ---------------------------------------------------------------------------

fn indices(mut flat: usize, rank: usize) -> Vec<usize> {
    let mut out = vec![0; rank];
    for slot in out.iter_mut().rev() {
        *slot = flat % 3;
        flat /= 3;
    }
    out
}

fn position(index: &[usize]) -> usize {
    index.iter().fold(0, |flat, i| 3 * flat + i)
}

fn flat3(t: &[[[f64; 3]; 3]; 3]) -> Vec<f64> {
    t.iter().flatten().flatten().copied().collect()
}

fn flat4(t: &[[[[f64; 3]; 3]; 3]; 3]) -> Vec<f64> {
    t.iter().flatten().flatten().flatten().copied().collect()
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0_f64, |m, v| m.max(v.abs()))
}

/// `Σ t_{i..} n_i ..`, the tensor contracted with one direction in every index.
fn contracted(t: &[f64], rank: usize, n: [f64; 3]) -> f64 {
    t.iter()
        .enumerate()
        .map(|(flat, v)| v * indices(flat, rank).iter().map(|&d| n[d]).product::<f64>())
        .sum()
}

/// Every permutation of the indices is the same number, bit for bit, and
/// every contracted index pair vanishes.
fn assert_symmetric_traceless(t: &[f64], rank: usize, label: &str) {
    assert_eq!(t.len(), 3_usize.pow(u32::try_from(rank).unwrap()));
    assert!(t.iter().all(|v| v.is_finite()), "{label}");
    let scale = largest(t).max(1.);
    for (flat, value) in t.iter().enumerate() {
        let mut sorted = indices(flat, rank);
        sorted.sort_unstable();
        assert_eq!(value.to_bits(), t[position(&sorted)].to_bits(), "{label}");
    }
    for rest in 0..3_usize.pow(u32::try_from(rank - 2).unwrap()) {
        let tail = indices(rest, rank - 2);
        let trace: f64 = (0..3)
            .map(|d| t[position(&[&[d, d][..], &tail[..]].concat())])
            .sum();
        assert!(trace.abs() < 1e-10 * scale, "{label}: trace {trace}");
    }
}

/// The tensor of the same charge distribution after the quarter turn
/// `(x, y, z) -> (-y, x, z)`.
fn quarter_turn(t: &[f64], rank: usize) -> Vec<f64> {
    let source = [1, 0, 2];
    let sign = [-1., 1., 1.];
    (0..t.len())
        .map(|flat| {
            let index = indices(flat, rank);
            let from: Vec<_> = index.iter().map(|&i| source[i]).collect();
            index.iter().map(|&i| sign[i]).product::<f64>() * t[position(&from)]
        })
        .collect()
}

fn turned(geom: &str, shift: [f64; 3]) -> String {
    geom.lines()
        .map(|line| {
            let mut parts = line.split_whitespace();
            let symbol = parts.next().unwrap();
            let r: Vec<f64> = parts.map(|v| v.parse().unwrap()).collect();
            format!(
                "{symbol} {:.17} {:.17} {:.17}",
                -r[1] + shift[0],
                r[0] + shift[1],
                r[2] + shift[2]
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn directions() -> Vec<[f64; 3]> {
    (0..16)
        .map(|k| {
            let k = f64::from(k);
            let v = [
                (1.3 * k + 0.2).sin(),
                (0.7 * k + 1.1).cos(),
                (2.1 * k - 0.4).sin() + 0.25,
            ];
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.map(|x| x / norm)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// An independent evaluation from monomial moments about the coordinate origin.
// ---------------------------------------------------------------------------

type Monomials = [[[f64; 5]; 5]; 5];

fn trace(density: &Matrix<f64>, operator: &Matrix<f64>) -> f64 {
    let n = density.rows();
    let mut total = 0.;
    for mu in 0..n {
        for nu in 0..n {
            total += density.get(mu, nu) * operator.get(nu, mu);
        }
    }
    total
}

fn one_electron(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    operator: OneElectronOperator,
) -> Matrix<f64> {
    MolecularOperator::new(
        GaussianBasis::new(ctx, basis).unwrap(),
        mol,
        &MdEngine,
        operator,
    )
    .matrix(ctx)
    .unwrap()
}

/// `Σ q x^a y^b z^c` of point charges at the atoms minus the electrons of
/// `density`, for every degree up to four, in the unshifted input frame.
fn monomials(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    charges: &[f64],
    density: &Matrix<f64>,
) -> Monomials {
    let mut out = [[[0.; 5]; 5]; 5];
    for a in 0..5_u8 {
        for b in 0..5 - a {
            for c in 0..5 - a - b {
                let mut value = 0.;
                for (atom, charge) in mol.atoms.iter().zip(charges) {
                    value += charge
                        * atom.position.x.powi(i32::from(a))
                        * atom.position.y.powi(i32::from(b))
                        * atom.position.z.powi(i32::from(c));
                }
                let matrix = one_electron(
                    ctx,
                    mol,
                    basis,
                    OneElectronOperator::CartesianMoment([a, b, c]),
                );
                out[usize::from(a)][usize::from(b)][usize::from(c)] =
                    value - trace(density, &matrix);
            }
        }
    }
    out
}

fn binomial(n: usize, k: usize) -> f64 {
    (0..k).fold(1., |value, i| value * (n - i) as f64 / (i + 1) as f64)
}

/// `Σ q Π_d (r_d - O_d)^{p_d}` from the monomials about zero.
fn about(m: &Monomials, origin: [f64; 3], p: [usize; 3]) -> f64 {
    let mut total = 0.;
    for (i, plane) in m.iter().enumerate().take(p[0] + 1) {
        for (j, row) in plane.iter().enumerate().take(p[1] + 1) {
            for (k, value) in row.iter().enumerate().take(p[2] + 1) {
                total += binomial(p[0], i)
                    * binomial(p[1], j)
                    * binomial(p[2], k)
                    * (-origin[0]).powi(i32::try_from(p[0] - i).unwrap())
                    * (-origin[1]).powi(i32::try_from(p[1] - j).unwrap())
                    * (-origin[2]).powi(i32::try_from(p[2] - k).unwrap())
                    * value;
            }
        }
    }
    total
}

/// `Σ q s^{2 pairs} (s.n)^{linear}` with `s = r - O`, from the raw moments.
fn radial_projection(
    m: &Monomials,
    origin: [f64; 3],
    n: [f64; 3],
    pairs: usize,
    linear: usize,
) -> f64 {
    let rank = 2 * pairs + linear;
    (0..3_usize.pow(u32::try_from(pairs + linear).unwrap()))
        .map(|flat| {
            let index = indices(flat, pairs + linear);
            let mut power = [0; 3];
            let mut weight = 1.;
            for (slot, &d) in index.iter().enumerate() {
                if slot < pairs {
                    power[d] += 2;
                } else {
                    power[d] += 1;
                    weight *= n[d];
                }
            }
            assert_eq!(power.iter().sum::<usize>(), rank);
            weight * about(m, origin, power)
        })
        .sum()
}

/// The traceless moment along `n`, `Σ q s^l P_l(ŝ.n)`: the Legendre form of
/// Buckingham's octupole (l = 3) and hexadecapole (l = 4).
fn legendre(m: &Monomials, origin: [f64; 3], n: [f64; 3], rank: usize) -> f64 {
    if rank == 3 {
        (5. * radial_projection(m, origin, n, 0, 3) - 3. * radial_projection(m, origin, n, 1, 1))
            / 2.
    } else {
        (35. * radial_projection(m, origin, n, 0, 4) - 30. * radial_projection(m, origin, n, 1, 2)
            + 3. * radial_projection(m, origin, n, 2, 0))
            / 8.
    }
}

/// A symmetric matrix that is no SCF solution, scaled to `electrons` in the
/// supplied metric: the property APIs take any density with the right count.
fn synthetic(overlap: &Matrix<f64>, electrons: f64) -> Matrix<f64> {
    let n = overlap.rows();
    let mut p = Matrix::square(n);
    for i in 0..n {
        for j in 0..n {
            let (lo, hi) = (i.min(j) as f64, i.max(j) as f64);
            p.set(i, j, 1. / (1. + hi - lo) + 0.2 * (lo + 2. * hi + 1.).sin());
        }
    }
    let count = trace(&p, overlap);
    assert!(count.abs() > 0.1, "{count}");
    for i in 0..n {
        for j in 0..n {
            p.set(i, j, p.get(i, j) * electrons / count);
        }
    }
    p
}

fn charge_centre(mol: &Molecule) -> [f64; 3] {
    let total: f64 = mol.atoms.iter().map(|a| f64::from(a.z)).sum();
    let mut out = [0.; 3];
    for atom in &mol.atoms {
        for (slot, x) in out
            .iter_mut()
            .zip([atom.position.x, atom.position.y, atom.position.z])
        {
            *slot += f64::from(atom.z) * x / total;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// ECP: the property API.
// ---------------------------------------------------------------------------

/// The ions of the valence model, written out here rather than read from the
/// pair: LANL2DZ replaces ten electrons of Na, Cl and Fe; H and He keep all.
fn effective_charge(z: u32) -> f64 {
    f64::from(if z > 2 { z - 10 } else { z })
}

#[test]
fn ecp_property_api_matches_shifted_raw_moments_of_valence_electrons_and_effective_ions() {
    let ctx = Ctx::new();
    for (name, geom, charge, mult) in [
        ("LANL2DZ", "Na 0.3 -0.2 0.1\nCl 0.7 0.4 2.5", 0, 1),
        ("LANL2DZ", "Fe 0.1 0.2 -0.3\nCl -0.4 0.6 2.2", 0, 6),
        (
            COMPOSITE,
            "Na 0.2 0.1 0\nH 1.1 0.45 1.3\nHe -1.4 0.8 -0.9\nCl 0.3 -2.1 0.6",
            1,
            1,
        ),
    ] {
        let mol = io::parse(geom, io::Format::Xyz, charge, mult).unwrap();
        let pair = ecp_library::build(&ctx, name, &mol).unwrap();
        let overlap = one_electron(&ctx, &mol, pair.basis(), OneElectronOperator::Overlap);
        let valence = (pair.occupation().alpha + pair.occupation().beta) as f64;
        let density = synthetic(&overlap, valence);
        let charges: Vec<_> = mol.atoms.iter().map(|a| effective_charge(a.z)).collect();
        // Charge bookkeeping of the model itself.
        assert!(
            (charges.iter().sum::<f64>() - valence - f64::from(charge)).abs() < 1e-12,
            "{geom}"
        );
        let raw = monomials(&ctx, &mol, pair.basis(), &charges, &density);
        let origin = charge_centre(&mol);
        let octupole = qemicore_props::ecp::octupole(&ctx, &pair, &density).unwrap();
        let hexadecapole = qemicore_props::ecp::hexadecapole(&ctx, &pair, &density).unwrap();
        for (tensor, rank, got_origin, count) in [
            (
                flat3(&octupole.octupole.traceless_au),
                3,
                octupole.octupole.origin,
                octupole.electron_count,
            ),
            (
                flat4(&hexadecapole.hexadecapole.traceless_au),
                4,
                hexadecapole.hexadecapole.origin,
                hexadecapole.electron_count,
            ),
        ] {
            assert_symmetric_traceless(&tensor, rank, geom);
            assert!((count - valence).abs() < 1e-10 * valence);
            for k in 0..3 {
                // The physical nuclear charges place the origin, not the ions.
                assert!((got_origin[k] - origin[k]).abs() < 1e-13);
            }
            let scale = largest(&tensor);
            assert!(scale > 0.1, "{geom}: rank {rank} is not a test of zero");
            for n in directions() {
                let got = contracted(&tensor, rank, n);
                let expected = legendre(&raw, origin, n, rank);
                assert!(
                    (got - expected).abs() < 1e-9 * scale.max(1.),
                    "{geom} rank {rank}: {got} != {expected}"
                );
            }
        }
        // With the ions' own charge centre the reference would differ: the
        // comparison above distinguishes the two origins.
        let ionic: f64 = charges.iter().sum();
        let mut ion_centre = [0.; 3];
        for (atom, q) in mol.atoms.iter().zip(&charges) {
            ion_centre[0] += q * atom.position.x / ionic;
            ion_centre[1] += q * atom.position.y / ionic;
            ion_centre[2] += q * atom.position.z / ionic;
        }
        let n = directions()[3];
        assert!(
            (legendre(&raw, ion_centre, n, 3) - legendre(&raw, origin, n, 3)).abs() > 1e-3,
            "{geom}"
        );
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn ecp_property_api_refuses_wrong_densities_short_memory_and_cancellation() {
    let ctx = Ctx::new();
    let mol = io::parse("Na 0 0 0\nCl 0 0 2.38", io::Format::Xyz, 0, 1).unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let overlap = one_electron(&ctx, &mol, pair.basis(), OneElectronOperator::Overlap);
    let density = synthetic(&overlap, 8.);
    let n = overlap.rows();
    let mut skew = density.clone();
    skew.set(0, 1, skew.get(0, 1) + 1e-3);
    let mut nonfinite = density.clone();
    nonfinite.set(0, 0, f64::NAN);
    for bad in [
        synthetic(&overlap, 18.),
        Matrix::square(n + 1),
        skew,
        nonfinite,
    ] {
        assert_eq!(
            qemicore_props::ecp::octupole(&ctx, &pair, &bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            qemicore_props::ecp::hexadecapole(&ctx, &pair, &bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let bytes = qemicore_props::ecp::workspace_bytes(&ctx, &pair).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    assert!(qemicore_props::ecp::octupole(&exact, &pair, &density).is_ok());
    assert!(qemicore_props::ecp::hexadecapole(&exact, &pair, &density).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        qemicore_props::ecp::hexadecapole(&short, &pair, &density)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        qemicore_props::ecp::octupole(&cancelled, &pair, &density)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(cancelled.memory().used(), 0);
}

// ---------------------------------------------------------------------------
// ECP: jobs.
// ---------------------------------------------------------------------------

fn request(method: &str, basis: &str, geom: &str, charge: i32, mult: u32, prop: &str) -> Value {
    json!({
        "mol": {"geom": geom, "charge": charge, "mult": mult},
        "method": {"method": method, "basis": basis},
        "task": {"prop": prop}
    })
}

fn job(value: &Value) -> JobSpec {
    serde_json::from_value(value.clone()).unwrap()
}

/// The request is refused as invalid input before any work, and the refusal
/// carries every one of `needles`: the field it names and what it says.
fn assert_refused(value: &Value, needles: &[&str]) {
    let error = canonical_spec(&job(value)).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let text = error.to_string();
    for needle in needles {
        assert!(text.contains(needle), "{needle:?} missing from {text:?}");
    }
}

/// What a higher-moment request may not carry, on either route; each refusal
/// names its field and says why. `make` builds the route's request for a
/// method and a property, and `methods` are a Hartree-Fock and a Kohn-Sham one.
fn assert_named_refusals(route: &str, methods: [&str; 2], make: &dyn Fn(&str, &str) -> Value) {
    let hartree_fock = methods[0];
    for (prop, _) in RANKS {
        // A field-relaxed moment is refused by its own name, through either
        // control that would ask for one, on Hartree-Fock and Kohn-Sham alike.
        for method in methods {
            for (control, value) in [
                ("response", json!("analytic")),
                ("response", json!("finite-field")),
                ("field", json!(0.002)),
            ] {
                let mut relaxed = make(method, prop);
                relaxed["engine"][control] = value;
                assert_refused(
                    &relaxed,
                    &[&format!("{route}.engine.{control}:"), "field-relaxed"],
                );
            }
        }
        // Files and the stability analysis stay with the lower ranks.
        let mut cubes = make(hartree_fock, prop);
        cubes["task"]["cubes"] = json!(["density"]);
        assert_refused(&cubes, &["task.cubes:", prop, "does not export files"]);
        let mut molden = make(hartree_fock, prop);
        molden["task"]["molden"] = json!(true);
        assert_refused(&molden, &["task.molden:", prop, "does not export files"]);
        let mut stability = make(hartree_fock, prop);
        stability["engine"]["stability"] = json!({"mode": "check"});
        assert_refused(
            &stability,
            &[
                &format!("{route}.engine.stability.mode:"),
                "energy, dipole and quadrupole jobs only",
            ],
        );
    }
    // No rank above four exists on either route: such a property is refused
    // with the list of the ranks that do.
    for refused in ["dotriacontapole", "multipoles", "raman"] {
        for method in methods {
            assert_refused(
                &make(method, refused),
                &[&format!("{route}.task.prop:"), "octupole, hexadecapole"],
            );
        }
    }
}

/// A paired moment job leaves the reference alone: its energy is the energy
/// job's bit for bit. The plan and Hamiltonian hash are the energy job's for
/// Hartree-Fock. A Kohn-Sham moment job carries the moment request convention,
/// so its plan and hash are those of `dipole`, the lower rank, instead.
fn assert_paired_reference(
    moment: &CalcResult,
    energy: &CalcResult,
    dipole: Option<&CalcResult>,
    label: &str,
) {
    let (block, plain) = (moment.ecp.as_ref().unwrap(), energy.ecp.as_ref().unwrap());
    assert_eq!(
        moment.energy.total.to_bits(),
        energy.energy.total.to_bits(),
        "{label}"
    );
    assert_eq!(block.ks.is_some(), dipole.is_some(), "{label}");
    let Some(dipole) = dipole else {
        assert_eq!(block.hamiltonian_hash, plain.hamiltonian_hash, "{label}");
        assert_eq!(block.plan, plain.plan, "{label}");
        return;
    };
    let lower = dipole.ecp.as_ref().unwrap();
    assert_eq!(dipole.energy.total.to_bits(), energy.energy.total.to_bits());
    assert_eq!(block.hamiltonian_hash, lower.hamiltonian_hash, "{label}");
    assert_eq!(block.plan, lower.plan, "{label}");
    assert_ne!(block.hamiltonian_hash, plain.hamiltonian_hash, "{label}");
    assert_eq!(
        block.plan.identity.convention,
        "native-paired-valence-ks-moments/1"
    );
    assert_eq!(plain.plan.identity.convention, "native-paired-valence-ks/1");
    // The raw grid diagnostics of the one converged Kohn-Sham reference.
    assert_eq!(block.ks, plain.ks, "{label}");
}

/// Paired method, ordinary method, functional, geometry, charge, multiplicity:
/// H/He molecules through the composite pair, which replaces no core.
const LIGHT: [(&str, &str, Option<&str>, &str, i32, u32); 6] = [
    (
        "ECP-RHF",
        "RHF",
        None,
        "He 0 0 0\nH 0.9 -0.4 1.1\nH -0.7 0.8 0.3",
        0,
        1,
    ),
    ("ECP-RHF", "RHF", None, "He 0 0 0\nH 0.2 0.3 0.9", 1, 1),
    ("ECP-UHF", "UHF", None, "He 0 0 0\nH 0.2 0.3 1.1", 0, 2),
    ("ECP-ROHF", "ROHF", None, "He 0 0 0\nH 0.2 0.3 1.1", 0, 2),
    (
        "ECP-RKS",
        "RHF",
        Some("PBE"),
        "He 0 0 0\nH 0.2 0.3 0.9",
        1,
        1,
    ),
    (
        "ECP-UKS",
        "UHF",
        Some("PBE"),
        "He 0 0 0\nH 0.2 0.3 1.1",
        0,
        2,
    ),
];

/// The published tensor of the requested rank, after the checks every paired
/// higher-moment result must pass.
fn ecp_tensor(result: &CalcResult, rank: usize) -> (Vec<f64>, [f64; 3], f64) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.diag.converged);
    // The ordinary all-electron slot stays empty: this is not that quantity.
    assert!(result.props.is_none() && result.gradient.is_none());
    let ecp = result.ecp.as_ref().unwrap();
    assert!(!ecp.physical_accuracy_certified);
    assert!(ecp.dipole.is_none() && ecp.quadrupole.is_none() && ecp.polarizability.is_none());
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|s| s.contains("energy budget does not bound these moments"))
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "ECP_ACCURACY_UNCALIBRATED")
    );
    let valence = (ecp.plan.alpha_electrons + ecp.plan.beta_electrons) as f64;
    let (tensor, converted, origin, count, replaced, flags, convention) = if rank == 3 {
        assert!(ecp.hexadecapole.is_none());
        let o = ecp.octupole.as_ref().unwrap();
        let moment = qemicore_props::Octupole {
            traceless_au: o.traceless_au,
            origin: o.origin_bohr,
        };
        (
            flat3(&o.traceless_au),
            bits(&flat3(&o.debye_angstrom_squared))
                == bits(&flat3(&moment.debye_angstrom_squared())),
            o.origin_bohr,
            o.electron_count,
            o.replaced_core_electrons,
            (o.core_density, o.property_operator_correction),
            &o.convention,
        )
    } else {
        assert!(ecp.octupole.is_none());
        let h = ecp.hexadecapole.as_ref().unwrap();
        let moment = qemicore_props::Hexadecapole {
            traceless_au: h.traceless_au,
            origin: h.origin_bohr,
        };
        (
            flat4(&h.traceless_au),
            bits(&flat4(&h.debye_angstrom_cubed)) == bits(&flat4(&moment.debye_angstrom_cubed())),
            h.origin_bohr,
            h.electron_count,
            h.replaced_core_electrons,
            (h.core_density, h.property_operator_correction),
            &h.convention,
        )
    };
    assert!(converted);
    assert_eq!(convention, qemicore_props::ecp::CONVENTION);
    assert_eq!(replaced, ecp.plan.removed_core_electrons);
    assert_eq!(flags, (false, false));
    assert!((count - valence).abs() < 1e-7 * valence.max(1.));
    assert_symmetric_traceless(&tensor, rank, "paired job");
    (tensor, origin, count)
}

/// Hydrogen and helium through the composite pair carry no potential: the
/// paired job is then an all-electron 6-31G calculation, and its moments have
/// to be the ones the ordinary route publishes for the same molecule. The
/// Kohn-Sham rows use one functional and one grid on both routes, so the
/// ordinary Kohn-Sham job is their all-electron reference in the same way.
///
/// Each row also holds the reference fixed, as `assert_paired_reference` says.
#[test]
fn composite_light_atom_jobs_equal_the_ordinary_all_electron_moments() {
    for (method, ordinary_method, functional, geom, charge, mult) in LIGHT {
        let with_functional = |mut value: Value| {
            if let Some(name) = functional {
                value["method"]["functional"] = json!(name);
                value["engine"]["grid"] = json!({"preset": "coarse"});
            }
            value
        };
        let mut ordinary = request(ordinary_method, "6-31G", geom, charge, mult, "energy");
        ordinary["engine"] = json!({"convergence": 1e-11});
        let ordinary = execute(&Ctx::new(), &job(&with_functional(ordinary))).unwrap();
        assert_ne!(ordinary.status, Status::Fail, "{:?}", ordinary.error);
        assert!(ordinary.ecp.is_none());
        let props = ordinary.props.unwrap();
        let reference_octupole = props.octupole.unwrap();
        let reference_hexadecapole = props.hexadecapole.unwrap();
        let paired_job = |prop: &str| {
            let value = with_functional(request(method, COMPOSITE, geom, charge, mult, prop));
            let result = execute(&Ctx::new(), &job(&value)).unwrap();
            assert_eq!(result.status, Status::Warn, "{method}: {:?}", result.error);
            result
        };
        let energy = paired_job("energy");
        // The lower rank a Kohn-Sham moment job shares its identity with.
        let dipole = functional.map(|_| paired_job("dipole"));
        // No core is replaced, so every electron of the molecule is explicit.
        let valence = f64::from(
            io::parse(geom, io::Format::Xyz, charge, mult)
                .unwrap()
                .n_electrons()
                .unwrap(),
        );
        for (prop, rank) in RANKS {
            let paired = paired_job(prop);
            let (tensor, origin, count) = ecp_tensor(&paired, rank);
            assert_eq!(paired.ecp.as_ref().unwrap().plan.removed_core_electrons, 0);
            assert!((count - valence).abs() < 1e-7, "{method} {prop}: {count}");
            assert!((paired.energy.total - ordinary.energy.total).abs() < 1e-9);
            assert_paired_reference(&paired, &energy, dipole.as_ref(), method);
            let (reference, reference_origin) = if rank == 3 {
                (
                    flat3(&reference_octupole.au),
                    reference_octupole.origin_bohr,
                )
            } else {
                (
                    flat4(&reference_hexadecapole.au),
                    reference_hexadecapole.origin_bohr,
                )
            };
            assert!(largest(&reference) > 0.05, "{method} {geom:?} {prop}");
            for k in 0..3 {
                assert!((origin[k] - reference_origin[k]).abs() < 1e-12);
            }
            // Measured at 2e-11 or below on every row, Kohn-Sham included.
            for (got, expected) in tensor.iter().zip(&reference) {
                assert!(
                    (got - expected).abs() < 1e-8,
                    "{method} {geom:?} {prop}: {got} vs {expected}"
                );
            }
        }
    }
}

/// The job publishes the property API's value for its own converged density,
/// reproduced here by the native solver, and nothing else changes.
#[test]
fn paired_jobs_publish_the_native_moment_of_their_own_density_for_the_requested_rank_only() {
    let ctx = Ctx::new();
    let geom = "Na 0 0 0\nCl 0.4 -0.3 2.3";
    let mol = io::parse(geom, io::Format::Xyz, 0, 1).unwrap();
    let pair = ecp_library::build(&ctx, "LANL2DZ", &mol).unwrap();
    let sites: Vec<_> = pair
        .potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect();
    let settings = extended::Settings {
        envelope: Envelope {
            exponent_ratio: 65536,
            scaled_displacement: 256,
        },
        scf: model::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            ..Default::default()
        },
    };
    let native = extended::run_rhf(&ctx, &mol, pair.basis(), &sites, settings)
        .unwrap()
        .result;
    let density = native.scf.density.clone();
    let energy = execute(
        &ctx,
        &job(&request("ECP-RHF", "LANL2DZ", geom, 0, 1, "energy")),
    )
    .unwrap();
    assert_eq!(energy.status, Status::Warn, "{:?}", energy.error);
    let plain = serde_json::to_value(&energy).unwrap();
    for absent in ["octupole", "hexadecapole"] {
        assert!(plain["ecp"].get(absent).is_none(), "{absent}");
    }
    let mut ids = vec![energy.run.id.clone()];
    for (prop, rank) in RANKS {
        let spec = job(&request("ECP-RHF", "LANL2DZ", geom, 0, 1, prop));
        let plan = plan_with_ctx(&ctx, &spec).unwrap();
        let result = execute(&ctx, &spec).unwrap();
        let (tensor, origin, count) = ecp_tensor(&result, rank);
        assert_eq!(result.run.id, plan.run_id);
        assert_eq!(
            result.energy.total.to_bits(),
            native.scf.energy_total.to_bits()
        );
        assert_eq!(result.energy.total.to_bits(), energy.energy.total.to_bits());
        let (e, plain_e) = (result.ecp.as_ref().unwrap(), energy.ecp.as_ref().unwrap());
        assert_eq!(e.hamiltonian_hash, plain_e.hamiltonian_hash);
        assert_eq!(e.plan, plain_e.plan);
        assert_eq!(e.plan.removed_core_electrons, 20);
        let (expected, expected_origin, expected_count) = if rank == 3 {
            let got = qemicore_props::ecp::octupole(&ctx, &pair, &density).unwrap();
            (
                flat3(&got.octupole.traceless_au),
                got.octupole.origin,
                got.electron_count,
            )
        } else {
            let got = qemicore_props::ecp::hexadecapole(&ctx, &pair, &density).unwrap();
            (
                flat4(&got.hexadecapole.traceless_au),
                got.hexadecapole.origin,
                got.electron_count,
            )
        };
        assert_eq!(bits(&tensor), bits(&expected), "{prop}");
        assert_eq!(bits(&origin), bits(&expected_origin));
        assert_eq!(count.to_bits(), expected_count.to_bits());
        assert!(largest(&tensor) > 1., "{prop}: {tensor:?}");
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains(&format!("Valence-model ECP electric {prop}")));
        assert!(
            report.contains("valence pseudo-density plus effective point ions")
                && report.contains("not an all-electron moment")
                && report.contains("energy budget does not bound these moments")
        );
        assert_eq!(
            CalcResult::from_json(&result.to_json().unwrap())
                .unwrap()
                .ecp,
            result.ecp
        );
        ids.push(result.run.id.clone());
    }
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 3);
    drop(native);
    drop(pair);
    assert_eq!(ctx.memory().used(), 0);
}

/// A charged species is origin-dependent in every rank, and the reporting
/// origin moves with the nuclei: the tensors turn and translate covariantly.
/// A closed-shell atom at its own nucleus has no moment of either rank.
#[test]
fn paired_job_moments_are_covariant_for_an_ion_and_vanish_for_a_spherical_atom() {
    let geom = "Na 0.1 0.2 0\nH 1.1 0.45 1.3";
    let shift = [0.7, -0.5, 0.3];
    for (prop, rank) in RANKS {
        let run = |geom: &str| {
            let result = execute(
                &Ctx::new(),
                &job(&request("ECP-UHF", COMPOSITE, geom, 1, 2, prop)),
            )
            .unwrap();
            ecp_tensor(&result, rank)
        };
        let (base, origin, _) = run(geom);
        let (moved, moved_origin, _) = run(&turned(geom, shift));
        assert!(largest(&base) > 0.1, "{prop}");
        let expected = quarter_turn(&base, rank);
        for (got, want) in moved.iter().zip(&expected) {
            assert!((got - want).abs() < 2e-7, "{prop}: {got} vs {want}");
        }
        let bohr = qemicore_common::units::BOHR_PER_ANGSTROM;
        let turned_origin = [
            -origin[1] + shift[0] * bohr,
            origin[0] + shift[1] * bohr,
            origin[2] + shift[2] * bohr,
        ];
        for k in 0..3 {
            assert!((moved_origin[k] - turned_origin[k]).abs() < 1e-11);
        }
        let atom = execute(
            &Ctx::new(),
            &job(&request(
                "ECP-RHF",
                "LANL2DZ",
                "Cl 0.3 -0.2 0.5",
                -1,
                1,
                prop,
            )),
        )
        .unwrap();
        let (tensor, _, count) = ecp_tensor(&atom, rank);
        assert!((count - 8.).abs() < 1e-9);
        assert!(largest(&tensor) < 1e-8, "{prop}: {tensor:?}");
    }
}

#[test]
fn paired_requests_keep_other_identities_and_refuse_what_is_absent_by_name() {
    let atom = |method: &str, prop: &str| {
        let mut value = request(method, "LANL2DZ", "Na 0.1 -0.2 0.3", 0, 2, prop);
        if method.ends_with("KS") {
            value = request(method, COMPOSITE, "Na 0 0 0\nH 0.3 0.2 1.8", 0, 1, prop);
            value["method"]["functional"] = json!("PBE");
            value["engine"] = json!({"grid": {"preset": "coarse"}});
        }
        value
    };
    // The numerical-route identity of the paired request.
    let convention = |method: &str, prop: &str| {
        canonical_spec(&job(&atom(method, prop)))
            .unwrap()
            .method
            .ecp
            .unwrap()
            .convention
    };
    for prop in ["energy", "dipole", "quadrupole", "octupole", "hexadecapole"] {
        assert_eq!(convention("ECP-UHF", prop), "native-paired-hf/1");
    }
    assert_eq!(
        convention("ECP-RKS", "energy"),
        "native-paired-valence-ks/1"
    );
    for prop in ["dipole", "quadrupole", "octupole", "hexadecapole"] {
        assert_eq!(
            convention("ECP-RKS", prop),
            "native-paired-valence-ks-moments/1"
        );
    }
    for (prop, _) in RANKS {
        let spec = job(&atom("ECP-UHF", prop));
        let mut alias = spec.clone();
        alias.task.prop = prop.to_ascii_uppercase();
        assert_eq!(
            canonical_spec(&spec).unwrap(),
            canonical_spec(&alias).unwrap()
        );
        let mut energy = spec.clone();
        energy.task.prop = "energy".into();
        assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&energy).unwrap());
        // The same admission as the lower ranks: one native moment workspace.
        let mut dipole = spec.clone();
        dipole.task.prop = "dipole".into();
        let ctx = Ctx::new();
        assert_eq!(
            plan_with_ctx(&ctx, &spec).unwrap().memory.required_bytes,
            plan_with_ctx(&ctx, &dipole).unwrap().memory.required_bytes
        );
    }
    assert_named_refusals("ecp", ["ECP-UHF", "ECP-RKS"], &atom);
    // A Kohn-Sham job contracts its own density; no Hartree-Fock fallback.
    let ks = execute(&Ctx::new(), &job(&atom("ECP-RKS", "octupole"))).unwrap();
    let (tensor, _, count) = ecp_tensor(&ks, 3);
    assert!((count - 2.).abs() < 1e-7 && largest(&tensor) > 0.1);
    assert!(ks.ecp.as_ref().unwrap().ks.is_some());
    let hf = execute(
        &Ctx::new(),
        &job(&request(
            "ECP-RHF",
            COMPOSITE,
            "Na 0 0 0\nH 0.3 0.2 1.8",
            0,
            1,
            "octupole",
        )),
    )
    .unwrap();
    let (hf_tensor, _, _) = ecp_tensor(&hf, 3);
    assert!(
        tensor
            .iter()
            .zip(&hf_tensor)
            .any(|(a, b)| (a - b).abs() > 1e-4)
    );
}

#[test]
fn paired_cache_replays_the_moment_and_rejects_a_changed_or_unrequested_one() {
    for (prop, rank) in RANKS {
        let spec = job(&request(
            "ECP-UHF",
            "LANL2DZ",
            "Na 0.1 -0.2 0.3",
            0,
            2,
            prop,
        ));
        let bytes = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        let ctx = Ctx::new().with_memory_limit(bytes);
        let mut db = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        ecp_tensor(&clean, rank);
        assert!(!clean.run.cached);
        let hit = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        assert!(hit.run.cached);
        assert_eq!(hit.ecp, clean.ecp);
        let pointer = if rank == 3 {
            "/ecp/octupole/traceless_au/0/0/2"
        } else {
            "/ecp/hexadecapole/traceless_au/0/0/2/2"
        };
        for (pointer, changed) in [
            (pointer.to_string(), json!(0.123)),
            (format!("/ecp/{prop}/convention"), json!("stale")),
            (format!("/ecp/{prop}/origin_bohr/1"), json!(9.)),
            (format!("/ecp/{prop}/replaced_core_electrons"), json!(0)),
            (format!("/ecp/{prop}/core_density"), json!(true)),
            (format!("/ecp/{prop}"), Value::Null),
        ] {
            let mut value = serde_json::to_value(&clean).unwrap();
            *value.pointer_mut(&pointer).unwrap() = changed;
            db.record(&key, &serde_json::from_value(value).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached, "{pointer}");
            assert_eq!(fresh.ecp, clean.ecp, "{pointer}");
        }
        // An energy job never inherits a moment it did not ask for.
        let mut energy = spec.clone();
        energy.task.prop = "energy".into();
        let mut unsolicited = execute(&Ctx::new(), &energy).unwrap();
        let block = clean.ecp.as_ref().unwrap();
        let slot = unsolicited.ecp.as_mut().unwrap();
        slot.octupole.clone_from(&block.octupole);
        slot.hexadecapole.clone_from(&block.hexadecapole);
        db.record(&CacheKey::of(&energy).unwrap(), &unsolicited, None)
            .unwrap();
        let fresh = store::execute_cached(&Ctx::new(), &energy, Some(&mut db)).unwrap();
        assert!(!fresh.run.cached);
        let fresh = fresh.ecp.unwrap();
        assert!(fresh.octupole.is_none() && fresh.hexadecapole.is_none());
        // One byte short of the plan is refused before any number is formed.
        let low = Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            execute(&low, &spec).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(low.memory().used(), 0);
    }
}

// ---------------------------------------------------------------------------
// X2C: the property API.
// ---------------------------------------------------------------------------

/// Uncontracted s and p functions on an off-axis pair: the contracted and
/// primitive spaces coincide, so identity/zero lifts are the ordinary limit.
fn x2c_system(transform: impl Fn([f64; 3]) -> [f64; 3]) -> (Molecule, BasisSet) {
    let atoms = [("He", [-0.3, 0.1, -0.8]), ("H", [0.2, -0.2, 0.7])]
        .into_iter()
        .map(|(name, r)| {
            let r = transform(r);
            Atom::new(name, Point::bohr(r[0], r[1], r[2])).unwrap()
        })
        .collect();
    let mol = Molecule::new(atoms, 1, 1).unwrap();
    let mut basis = BasisSet::build("STO-3G", &mol).unwrap();
    basis.shells = vec![
        Shell::new(0, vec![1.1], &[1.], mol.atoms[0].position, 0).unwrap(),
        Shell::new(1, vec![1.4], &[1.], mol.atoms[0].position, 0).unwrap(),
        Shell::new(0, vec![0.7], &[1.], mol.atoms[1].position, 1).unwrap(),
        Shell::new(1, vec![0.9], &[1.], mol.atoms[1].position, 1).unwrap(),
    ];
    (mol, basis)
}

/// Replacing the lifts by the identity and zero removes the picture change,
/// and what is left has to be the ordinary Buckingham moment of the same
/// density: the same nuclear terms, origin, sign and traceless form.
#[test]
fn x2c_property_api_reduces_to_the_ordinary_moments_in_the_nonrelativistic_lift_limit() {
    let ctx = Ctx::new();
    let (mol, basis) = x2c_system(|r| r);
    let mut h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let n = basis.n_functions();
    assert_eq!(h.expansion.basis().n_functions(), n);
    let relativistic_density = synthetic(&h.overlap, 2.);
    let relativistic = (
        qemicore_props::x2c::octupole(&ctx, &mol, &h, &relativistic_density).unwrap(),
        qemicore_props::x2c::hexadecapole(&ctx, &mol, &h, &relativistic_density).unwrap(),
    );
    let ordering = one_electron(
        &ctx,
        &mol,
        h.expansion.basis(),
        OneElectronOperator::Overlap,
    );
    let ordinary_overlap = one_electron(&ctx, &mol, &basis, OneElectronOperator::Overlap);
    // The expansion keeps the supplied uncontracted order.
    assert!(ordering.axpy(-1., &ordinary_overlap).unwrap().max_abs() < 1e-14);
    h.large_component = Matrix::identity(n);
    h.small_component = Matrix::square(n);
    h.overlap = ordinary_overlap.clone();
    let p = synthetic(&ordinary_overlap, 2.);
    let engine = MdEngine::new();
    let octupole = qemicore_props::x2c::octupole(&ctx, &mol, &h, &p).unwrap();
    let ordinary = qemicore_props::octupole(&ctx, &engine, &mol, &basis, &p).unwrap();
    let (got, expected) = (
        flat3(&octupole.octupole.traceless_au),
        flat3(&ordinary.traceless_au),
    );
    assert!(largest(&expected) > 0.1);
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b).abs() < 2e-12, "{a} != {b}");
    }
    let hexadecapole = qemicore_props::x2c::hexadecapole(&ctx, &mol, &h, &p).unwrap();
    let ordinary = qemicore_props::hexadecapole(&ctx, &engine, &mol, &basis, &p).unwrap();
    let (got, expected) = (
        flat4(&hexadecapole.hexadecapole.traceless_au),
        flat4(&ordinary.traceless_au),
    );
    assert!(largest(&expected) > 0.1);
    for (a, b) in got.iter().zip(&expected) {
        assert!((a - b).abs() < 2e-12, "{a} != {b}");
    }
    for k in 0..3 {
        assert!((octupole.octupole.origin[k] - ordinary.origin[k]).abs() < 1e-14);
    }
    assert!((octupole.electron_count - 2.).abs() < 1e-13);
    // The actual lifts do change the numbers: the limit above is not vacuous.
    assert_symmetric_traceless(&flat3(&relativistic.0.octupole.traceless_au), 3, "x2c");
    assert_symmetric_traceless(&flat4(&relativistic.1.hexadecapole.traceless_au), 4, "x2c");
    let change = flat3(&relativistic.0.octupole.traceless_au)
        .iter()
        .zip(&flat3(&octupole.octupole.traceless_au))
        .fold(0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(change > 1e-7, "{change}");
}

#[test]
fn x2c_property_api_is_covariant_for_an_ion_with_point_and_gaussian_nuclei_and_guards_input() {
    let ctx = Ctx::new();
    let shift = [0.7, -0.5, 0.3];
    for finite in [false, true] {
        // The second argument is the density of the unturned system, to be
        // carried into the turned AO frame; `None` builds that density.
        let run = |transform: fn([f64; 3]) -> [f64; 3], carried: Option<&Matrix<f64>>| {
            let (mol, basis) = x2c_system(transform);
            let nuclei = x2c::GaussianNuclei::from_rms_radii(&[
                qemicore_common::units::Length::bohr(0.02),
                qemicore_common::units::Length::bohr(0.03),
            ])
            .unwrap();
            let h = if finite {
                x2c::gaussian_nuclear_hamiltonian(&ctx, &mol, &basis, &nuclei).unwrap()
            } else {
                x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap()
            };
            let p = carried.map_or_else(
                || synthetic(&h.overlap, 2.),
                |p| quarter_turned_density(&basis, p),
            );
            let o = qemicore_props::x2c::octupole(&ctx, &mol, &h, &p).unwrap();
            let x = qemicore_props::x2c::hexadecapole(&ctx, &mol, &h, &p).unwrap();
            assert_eq!(bits(&o.octupole.origin), bits(&x.hexadecapole.origin));
            assert!((o.electron_count - 2.).abs() < 1e-12);
            (
                flat3(&o.octupole.traceless_au),
                flat4(&x.hexadecapole.traceless_au),
                o.octupole.origin,
                p,
            )
        };
        let base = run(|r| r, None);
        let moved = run(|r| [-r[1] + 0.7, r[0] - 0.5, r[2] + 0.3], Some(&base.3));
        for (rank, got, reference) in [(3, &moved.0, &base.0), (4, &moved.1, &base.1)] {
            assert_symmetric_traceless(reference, rank, "x2c");
            assert!(largest(reference) > 0.1);
            for (a, b) in got.iter().zip(&quarter_turn(reference, rank)) {
                assert!((a - b).abs() < 5e-10, "rank {rank}: {a} != {b}");
            }
        }
        let expected = [
            -base.2[1] + shift[0],
            base.2[0] + shift[1],
            base.2[2] + shift[2],
        ];
        for (got, want) in moved.2.iter().zip(expected) {
            assert!((got - want).abs() < 1e-14);
        }
    }
    let (mol, basis) = x2c_system(|r| r);
    let h = x2c::point_nuclear_hamiltonian(&ctx, &mol, &basis).unwrap();
    let p = synthetic(&h.overlap, 2.);
    let held = ctx.memory().used();
    for bad in [
        synthetic(&h.overlap, 3.),
        Matrix::square(basis.n_functions() + 1),
    ] {
        assert_eq!(
            qemicore_props::x2c::octupole(&ctx, &mol, &h, &bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            qemicore_props::x2c::hexadecapole(&ctx, &mol, &h, &bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    assert_eq!(ctx.memory().used(), held);
    let exact = Ctx::new().with_memory_limit(qemicore_props::x2c::WORKSPACE_BYTES);
    assert!(qemicore_props::x2c::octupole(&exact, &mol, &h, &p).is_ok());
    assert!(qemicore_props::x2c::hexadecapole(&exact, &mol, &h, &p).is_ok());
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(qemicore_props::x2c::WORKSPACE_BYTES - 1);
    assert_eq!(
        qemicore_props::x2c::octupole(&short, &mol, &h, &p)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        qemicore_props::x2c::hexadecapole(&cancelled, &mol, &h, &p)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

/// The AO matrix of the same density after the quarter turn
/// `(x, y, z) -> (-y, x, z)` of the whole system, for Cartesian s and p
/// shells: a p_x function becomes p_y and a p_y function becomes -p_x.
fn quarter_turned_density(basis: &BasisSet, p: &Matrix<f64>) -> Matrix<f64> {
    let n = basis.n_functions();
    let mut turn = Matrix::square(n);
    let order = qemicore_basis::ordering::cartesian_components(1);
    let slot = |axis: (u32, u32, u32)| order.iter().position(|c| *c == axis).unwrap();
    let (x, y, z) = (slot((1, 0, 0)), slot((0, 1, 0)), slot((0, 0, 1)));
    for (shell, offset) in basis.shells.iter().zip(basis.shell_offsets()) {
        assert!(!shell.pure && shell.l <= 1);
        if shell.l == 0 {
            turn.set(offset, offset, 1.);
        } else {
            turn.set(offset + y, offset + x, 1.);
            turn.set(offset + x, offset + y, -1.);
            turn.set(offset + z, offset + z, 1.);
        }
    }
    turn.matmul(p).unwrap().matmul(&turn.transpose()).unwrap()
}

// ---------------------------------------------------------------------------
// X2C: jobs.
// ---------------------------------------------------------------------------

const WATER: &str = "O 0.1 -0.2 0.05\nH 0.8586 -0.2 0.5543\nH -0.6586 -0.05 0.4543";
const HEH: &str = "He 0.1 -0.2 -0.4\nH 0.3 0.1 0.7";
const LIH: &str = "Li 0.1 -0.2 0.05\nH 0.6 0.4 1.5";
const X2C_METHODS: [&str; 5] = ["X2C-RHF", "X2C-UHF", "X2C-ROHF", "X2C-RKS", "X2C-UKS"];

fn x2c_request(method: &str, geom: &str, charge: i32, mult: u32, prop: &str) -> Value {
    let mut value = request(method, "STO-3G", geom, charge, mult, prop);
    value["engine"] = json!({"max_iterations": 256, "fock": "dense"});
    if method.ends_with("KS") {
        value["method"]["functional"] = json!("PBE0");
        value["engine"]["grid"] = json!({"preset": "coarse"});
    }
    value
}

/// The HeH fixture of a family: the closed-shell cation or the doublet dication.
fn heh(method: &str, prop: &str) -> Value {
    let open = ["X2C-UHF", "X2C-ROHF", "X2C-UKS"].contains(&method);
    x2c_request(
        method,
        HEH,
        if open { 2 } else { 1 },
        if open { 2 } else { 1 },
        prop,
    )
}

fn x2c_tensor(result: &CalcResult, rank: usize) -> (Vec<f64>, [f64; 3], f64) {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.props.is_none() && result.gradient.is_none());
    let x = result.x2c.as_ref().unwrap();
    assert!(x.dipole.is_none() && x.quadrupole.is_none());
    let (tensor, converted, origin, count, convention, interpretation) = if rank == 3 {
        assert!(x.hexadecapole.is_none());
        let o = x.octupole.as_ref().unwrap();
        let moment = qemicore_props::Octupole {
            traceless_au: o.moment.au,
            origin: o.moment.origin_bohr,
        };
        (
            flat3(&o.moment.au),
            bits(&flat3(&o.moment.debye_angstrom_squared))
                == bits(&flat3(&moment.debye_angstrom_squared())),
            o.moment.origin_bohr,
            o.electron_count,
            &o.convention,
            &o.interpretation,
        )
    } else {
        assert!(x.octupole.is_none());
        let h = x.hexadecapole.as_ref().unwrap();
        let moment = qemicore_props::Hexadecapole {
            traceless_au: h.moment.au,
            origin: h.moment.origin_bohr,
        };
        (
            flat4(&h.moment.au),
            bits(&flat4(&h.moment.debye_angstrom_cubed))
                == bits(&flat4(&moment.debye_angstrom_cubed())),
            h.moment.origin_bohr,
            h.electron_count,
            &h.convention,
            &h.interpretation,
        )
    };
    assert!(converted);
    assert_eq!(convention, "sf-x2c-rkb-higher-moment/1");
    assert_eq!(interpretation, "fixed-decoupling-expectation");
    assert!(count.is_finite());
    assert_symmetric_traceless(&tensor, rank, "x2c job");
    (tensor, origin, count)
}

/// Water in a minimal basis: the picture-changed moments are the ordinary
/// ones up to a correction of the order (Zα)², as the dipole and quadrupole
/// already published on this route are, and the correction is actually there.
#[test]
fn x2c_jobs_differ_from_the_ordinary_route_by_a_correction_of_order_z_alpha_squared() {
    let ctx = Ctx::new();
    let mut ordinary = request("RHF", "STO-3G", WATER, 0, 1, "energy");
    ordinary["engine"] = json!({"convergence": 1e-10});
    let ordinary = execute(&ctx, &job(&ordinary)).unwrap();
    assert_ne!(ordinary.status, Status::Fail, "{:?}", ordinary.error);
    let props = ordinary.props.unwrap();
    let z_alpha_squared = (8. / qemicore_common::units::SPEED_OF_LIGHT_AU).powi(2);
    let mut relative = Vec::new();
    for prop in ["quadrupole", "octupole", "hexadecapole"] {
        let mut value = x2c_request("X2C-RHF", WATER, 0, 1, prop);
        value["engine"]["convergence"] = json!(1e-10);
        let result = execute(&ctx, &job(&value)).unwrap();
        let (got, origin, reference, reference_origin) = match prop {
            "quadrupole" => {
                assert_eq!(result.status, Status::Warn, "{:?}", result.error);
                let q = result.x2c.as_ref().unwrap().quadrupole.as_ref().unwrap();
                let r = props.quadrupole.as_ref().unwrap();
                (
                    q.moment.au.iter().flatten().copied().collect::<Vec<_>>(),
                    q.moment.origin_bohr,
                    r.au.iter().flatten().copied().collect::<Vec<_>>(),
                    r.origin_bohr,
                )
            }
            "octupole" => {
                let (tensor, origin, count) = x2c_tensor(&result, 3);
                assert!((count - 10.).abs() < 1e-7);
                let r = props.octupole.as_ref().unwrap();
                (tensor, origin, flat3(&r.au), r.origin_bohr)
            }
            _ => {
                let (tensor, origin, count) = x2c_tensor(&result, 4);
                assert!((count - 10.).abs() < 1e-7);
                let r = props.hexadecapole.as_ref().unwrap();
                (tensor, origin, flat4(&r.au), r.origin_bohr)
            }
        };
        for k in 0..3 {
            assert!((origin[k] - reference_origin[k]).abs() < 1e-12, "{prop}");
        }
        let scale = largest(&reference);
        assert!(scale > 0.1, "{prop}");
        let change = got
            .iter()
            .zip(&reference)
            .fold(0_f64, |m, (a, b)| m.max((a - b).abs()));
        // Present, and a fraction of (Zα)² of the moment itself: measured at
        // about 0.3 (Zα)² for all three ranks in this basis.
        assert!(
            change > 0.05 * z_alpha_squared * scale,
            "{prop}: {change} of {scale}"
        );
        assert!(
            change < z_alpha_squared * scale,
            "{prop}: {change} of {scale}"
        );
        relative.push(change / scale);
    }
    // The higher ranks carry a correction of the same order as the
    // quadrupole's, not one of another magnitude.
    for higher in &relative[1..] {
        assert!(
            *higher < 3. * relative[0] && *higher > relative[0] / 3.,
            "{relative:?}"
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// The three open-shell families on a doublet with a beta electron, LiH+ in a
/// basis with p functions: the spin-summed density, not the alpha one alone,
/// is contracted. Each is held against the ordinary open-shell moment of the
/// same family, functional and grid, inside the same (Zα)² window as water.
#[test]
fn x2c_open_shell_jobs_with_beta_electrons_stay_within_z_alpha_squared_of_the_ordinary_route() {
    let z_alpha_squared = (3. / qemicore_common::units::SPEED_OF_LIGHT_AU).powi(2);
    for (method, ordinary_method) in [("X2C-UHF", "UHF"), ("X2C-ROHF", "ROHF"), ("X2C-UKS", "UHF")]
    {
        let ctx = Ctx::new();
        let mut ordinary = request(ordinary_method, "STO-3G", LIH, 1, 2, "energy");
        ordinary["engine"] = json!({"convergence": 1e-10});
        if method.ends_with("KS") {
            ordinary["method"]["functional"] = json!("PBE0");
            ordinary["engine"]["grid"] = json!({"preset": "coarse"});
        }
        let ordinary = execute(&ctx, &job(&ordinary)).unwrap();
        assert_ne!(ordinary.status, Status::Fail, "{:?}", ordinary.error);
        let props = ordinary.props.unwrap();
        for (prop, rank) in RANKS {
            let mut value = x2c_request(method, LIH, 1, 2, prop);
            value["engine"]["convergence"] = json!(1e-10);
            let result = execute(&ctx, &job(&value)).unwrap();
            let (got, origin, count) = x2c_tensor(&result, rank);
            // Two alpha electrons and one beta electron.
            assert!((count - 3.).abs() < 1e-7, "{method} {prop}: {count}");
            let (reference, reference_origin) = if rank == 3 {
                let r = props.octupole.as_ref().unwrap();
                (flat3(&r.au), r.origin_bohr)
            } else {
                let r = props.hexadecapole.as_ref().unwrap();
                (flat4(&r.au), r.origin_bohr)
            };
            for k in 0..3 {
                assert!(
                    (origin[k] - reference_origin[k]).abs() < 1e-12,
                    "{method} {prop}"
                );
            }
            let scale = largest(&reference);
            assert!(scale > 0.1, "{method} {prop}");
            let change = got
                .iter()
                .zip(&reference)
                .fold(0_f64, |m, (a, b)| m.max((a - b).abs()));
            // Present, and a fraction of (Zα)² of the moment itself: measured
            // at about 0.3 (Zα)² for the octupoles and 0.1 to 0.16 (Zα)² for the
            // hexadecapoles, Z being lithium's.
            assert!(
                change > 0.05 * z_alpha_squared * scale,
                "{method} {prop}: {change} of {scale}"
            );
            assert!(
                change < z_alpha_squared * scale,
                "{method} {prop}: {change} of {scale}"
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn x2c_jobs_of_every_family_publish_only_the_requested_rank_on_an_unchanged_reference() {
    for method in X2C_METHODS {
        let ctx = Ctx::new();
        let energy = execute(&ctx, &job(&heh(method, "energy"))).unwrap();
        assert_eq!(energy.status, Status::Warn, "{method}: {:?}", energy.error);
        let plain = serde_json::to_value(&energy).unwrap();
        for absent in ["octupole", "hexadecapole"] {
            assert!(plain["x2c"].get(absent).is_none(), "{method} {absent}");
        }
        for (prop, rank) in RANKS {
            for finite in [false, true] {
                let mut value = heh(method, prop);
                if finite {
                    value["method"]["nuclei"] =
                        json!({"model": "gaussian", "rms_radii_bohr": [0.1, 0.2]});
                }
                let spec = job(&value);
                let result = execute(&ctx, &spec).unwrap();
                let (tensor, origin, count) = x2c_tensor(&result, rank);
                assert!((count - f64::from(3 - spec.mol.charge)).abs() < 1e-7);
                assert!(largest(&tensor) > 1e-3, "{method} {prop}");
                let mol = io::parse(HEH, io::Format::Xyz, spec.mol.charge, spec.mol.mult).unwrap();
                assert_eq!(bits(&origin), bits(&charge_centre_of(&mol)));
                let x = result.x2c.as_ref().unwrap();
                if !finite {
                    let old = energy.x2c.as_ref().unwrap();
                    assert_eq!(result.energy.total.to_bits(), energy.energy.total.to_bits());
                    assert_eq!(x.hamiltonian_hash, old.hamiltonian_hash);
                    assert_eq!(x.plan, old.plan);
                }
                assert_eq!(
                    CalcResult::from_json(&result.to_json().unwrap())
                        .unwrap()
                        .x2c,
                    result.x2c
                );
                let report = qemicore_common::report::markdown::render(&result).unwrap();
                assert!(report.contains(&format!("Picture-changed electric {prop}")));
                assert!(
                    report.contains("fixed-decoupling-expectation")
                        && report.contains("not a relaxed field-gradient response")
                        && report.contains("does not bound this moment")
                );
                assert!(!report.contains("no relativistic property or gradient"));
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn charge_centre_of(mol: &Molecule) -> [f64; 3] {
    qemicore_props::x2c::charge_centre(mol).unwrap()
}

/// A molecule with p functions: the job's tensor is the property API's value
/// for the density the native solver converges to, bit for bit.
#[test]
fn x2c_restricted_job_publishes_the_native_moment_of_its_own_density() {
    let ctx = Ctx::new();
    let geom = "Li 0.1 -0.2 0.05\nH 0.6 0.4 1.5";
    let mol = io::parse(geom, io::Format::Xyz, 0, 1).unwrap();
    let basis = BasisSet::build("STO-3G", &mol).unwrap();
    let settings = qemicore_scf::x2c::Settings {
        direct: false,
        max_iterations: 256,
        ..qemicore_scf::x2c::Settings::default()
    };
    let state = qemicore_scf::x2c::run_rhf(&ctx, &mol, &basis, settings).unwrap();
    for (prop, rank) in RANKS {
        let result = execute(&ctx, &job(&x2c_request("X2C-RHF", geom, 0, 1, prop))).unwrap();
        let (tensor, origin, count) = x2c_tensor(&result, rank);
        let (expected, expected_origin, expected_count) = if rank == 3 {
            let got =
                qemicore_props::x2c::octupole(&ctx, &mol, &state.hamiltonian, state.density())
                    .unwrap();
            (
                flat3(&got.octupole.traceless_au),
                got.octupole.origin,
                got.electron_count,
            )
        } else {
            let got =
                qemicore_props::x2c::hexadecapole(&ctx, &mol, &state.hamiltonian, state.density())
                    .unwrap();
            (
                flat4(&got.hexadecapole.traceless_au),
                got.hexadecapole.origin,
                got.electron_count,
            )
        };
        assert_eq!(bits(&tensor), bits(&expected), "{prop}");
        assert_eq!(bits(&origin), bits(&expected_origin));
        assert_eq!(count.to_bits(), expected_count.to_bits());
        assert!(largest(&tensor) > 0.1, "{prop}: {tensor:?}");
    }
    drop(state);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn x2c_requests_admission_cache_freshness_and_named_refusals_are_explicit() {
    for (prop, rank) in RANKS {
        let spec = job(&heh("X2C-RHF", prop));
        let mut alias = spec.clone();
        alias.task.prop = prop.to_ascii_uppercase();
        assert_eq!(
            canonical_spec(&spec).unwrap(),
            canonical_spec(&alias).unwrap()
        );
        let energy = job(&heh("X2C-RHF", "energy"));
        assert_ne!(CacheKey::of(&spec).unwrap(), CacheKey::of(&energy).unwrap());
        let required = plan_with_ctx(&Ctx::new(), &spec)
            .unwrap()
            .memory
            .required_bytes;
        assert_eq!(
            required
                - plan_with_ctx(&Ctx::new(), &energy)
                    .unwrap()
                    .memory
                    .required_bytes,
            qemicore_props::x2c::WORKSPACE_BYTES
        );
        let ctx = Ctx::new().with_memory_limit(required);
        let mut db = SqliteStore::in_memory().unwrap();
        let key = CacheKey::of(&spec).unwrap();
        let clean = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
        x2c_tensor(&clean, rank);
        assert!(!clean.run.cached);
        assert!(
            store::execute_cached(&ctx, &spec, Some(&mut db))
                .unwrap()
                .run
                .cached
        );
        let component = if rank == 3 {
            "/x2c/octupole/moment/au/0/0/2"
        } else {
            "/x2c/hexadecapole/moment/au/0/0/2/2"
        };
        for (pointer, changed) in [
            // Breaks permutation symmetry; the unit copy alone no longer matches.
            (component.to_string(), json!(0.123)),
            (format!("/x2c/{prop}/convention"), json!("stale")),
            (
                format!("/x2c/{prop}/interpretation"),
                json!("field-gradient-response"),
            ),
            (format!("/x2c/{prop}/electron_count"), json!(3.)),
            (format!("/x2c/{prop}/moment/origin_bohr/0"), json!(9.)),
            (format!("/x2c/{prop}"), Value::Null),
        ] {
            let mut value = serde_json::to_value(&clean).unwrap();
            *value.pointer_mut(&pointer).unwrap() = changed;
            db.record(&key, &serde_json::from_value(value).unwrap(), None)
                .unwrap();
            let fresh = store::execute_cached(&ctx, &spec, Some(&mut db)).unwrap();
            assert!(!fresh.run.cached, "{pointer}");
            assert_eq!(fresh.x2c, clean.x2c, "{pointer}");
        }
        let mut unsolicited = execute(&Ctx::new(), &energy).unwrap();
        let block = clean.x2c.as_ref().unwrap();
        let slot = unsolicited.x2c.as_mut().unwrap();
        slot.octupole.clone_from(&block.octupole);
        slot.hexadecapole.clone_from(&block.hexadecapole);
        db.record(&CacheKey::of(&energy).unwrap(), &unsolicited, None)
            .unwrap();
        let fresh = store::execute_cached(&Ctx::new(), &energy, Some(&mut db)).unwrap();
        assert!(!fresh.run.cached);
        let fresh = fresh.x2c.unwrap();
        assert!(fresh.octupole.is_none() && fresh.hexadecapole.is_none());
        let low = Ctx::new().with_memory_limit(required - 1);
        assert_eq!(
            execute(&low, &spec).unwrap().error.unwrap().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_named_refusals("x2c", ["X2C-RHF", "X2C-UKS"], &heh);
}

// ---------------------------------------------------------------------------
// Both routes: the documented requests, what is declared, and thread-count
// independence.
// ---------------------------------------------------------------------------

#[test]
fn documented_example_requests_run_and_publish_their_rank() {
    let paired: JobSpec =
        serde_json::from_str(include_str!("../../doc/examples/ecp-nacl-octupole.json")).unwrap();
    assert_eq!(
        canonical_spec(&paired).unwrap(),
        canonical_spec(&job(&request(
            "ECP-RHF",
            "LANL2DZ",
            "Na 0 0 0\nCl 0 0 2.38",
            0,
            1,
            "octupole"
        )))
        .unwrap()
    );
    let result = execute(&Ctx::new(), &paired).unwrap();
    let (tensor, origin, count) = ecp_tensor(&result, 3);
    assert!((count - 8.).abs() < 1e-9);
    // A linear molecule on z: the tensor is axial about the bond.
    assert!(origin[0] == 0. && origin[1] == 0. && origin[2] > 0.);
    let zzz = tensor[position(&[2, 2, 2])];
    assert!(zzz.abs() > 1.);
    for transverse in [[0, 0, 2], [1, 1, 2]] {
        assert!((tensor[position(&transverse)] + zzz / 2.).abs() < 1e-8 * zzz.abs());
    }
    assert!(tensor[position(&[0, 1, 2])].abs() < 1e-9 && tensor[position(&[0, 0, 0])].abs() < 1e-9);

    let relativistic =
        JobSpec::from_toml(include_str!("../../doc/examples/x2c-hexadecapole.toml")).unwrap();
    let result = execute(&Ctx::new(), &relativistic).unwrap();
    let (tensor, _, count) = x2c_tensor(&result, 4);
    assert!((count - 2.).abs() < 1e-7);
    assert!(largest(&tensor) > 1e-3);
    assert_eq!(result.x2c.as_ref().unwrap().fock, "direct");
}

#[test]
fn capabilities_declare_both_ranks_their_meaning_and_what_is_absent() {
    let document = capabilities_document().unwrap();
    let ecp = &document["ecp"];
    let x2c = &document["x2c"];
    for (route, block) in [("ecp", ecp), ("x2c", x2c)] {
        let properties = block["properties"].as_array().unwrap();
        for prop in ["octupole", "hexadecapole"] {
            assert!(properties.contains(&json!(prop)), "{route} {prop}");
        }
    }
    let higher = &ecp["electric_moments"]["higher_moments"];
    assert_eq!(
        higher["results"],
        json!(["ecp.octupole", "ecp.hexadecapole"])
    );
    assert_eq!(higher["convention"], qemicore_props::ecp::CONVENTION);
    assert_eq!(higher["published"], "the requested rank only");
    for flag in [
        "core_density",
        "core_polarization",
        "property_operator_correction",
        "field_relaxed",
        "exports",
        "stability_analysis",
        "additional_scf",
        "physical_accuracy_certified",
    ] {
        assert_eq!(higher[flag], false, "{flag}");
    }
    assert!(
        higher["model"]
            .as_str()
            .unwrap()
            .contains("not an all-electron moment")
    );
    assert!(ecp["unsupported"].as_array().unwrap().contains(&json!(
        "moments above the hexadecapole and field-relaxed moments"
    )));
    assert!(
        ecp["ks"]["properties"]
            .as_array()
            .unwrap()
            .contains(&json!("hexadecapole"))
    );
    let higher = &x2c["electric_higher_moments"];
    assert_eq!(
        higher["results"],
        json!(["x2c.octupole", "x2c.hexadecapole"])
    );
    assert_eq!(higher["convention"], "sf-x2c-rkb-higher-moment/1");
    assert_eq!(higher["interpretation"], "fixed-decoupling-expectation");
    assert_eq!(higher["origin"], "centre of nuclear charge");
    assert_eq!(
        higher["additional_memory_bytes"],
        qemicore_props::x2c::WORKSPACE_BYTES
    );
    for flag in [
        "relaxed_field_gradient_response",
        "two_electron_picture_change",
        "exports",
        "stability_analysis",
        "accuracy_certified",
    ] {
        assert_eq!(higher[flag], false, "{flag}");
    }
    assert_eq!(higher["additional_scf_solves"], 0);
}

#[test]
fn higher_moment_jobs_are_bitwise_identical_at_one_two_and_eight_workers() {
    for (prop, rank) in RANKS {
        let paired = job(&request(
            "ECP-RHF",
            COMPOSITE,
            "Na 0.1 0.2 0\nH 1.1 0.45 1.3",
            0,
            1,
            prop,
        ));
        let relativistic = job(&x2c_request(
            "X2C-UHF",
            "Li 0.1 -0.2 0.05\nH 0.6 0.4 1.5",
            1,
            2,
            prop,
        ));
        let run = || {
            let a = execute(&Ctx::new(), &paired).unwrap();
            let b = execute(&Ctx::new(), &relativistic).unwrap();
            let (ecp, ecp_origin, ecp_count) = ecp_tensor(&a, rank);
            let (x2c, x2c_origin, x2c_count) = x2c_tensor(&b, rank);
            assert!(largest(&ecp) > 0.1 && largest(&x2c) > 0.1);
            [a.energy.total, b.energy.total, ecp_count, x2c_count]
                .into_iter()
                .chain(ecp)
                .chain(ecp_origin)
                .chain(x2c)
                .chain(x2c_origin)
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };
        let expected = run();
        for workers in [1, 2, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(run);
            assert_eq!(got, expected, "{prop} at {workers} workers");
        }
    }
}
