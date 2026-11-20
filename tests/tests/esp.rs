//! Charges fitted to the electrostatic potential: what the fit must satisfy by
//! construction, what it must beat, and the pathology it is famous for.
//!
//! An atomic charge is not an observable, so — as with the population analysis
//! — no tabulated value is asserted. But an ESP charge is answerable in a way a
//! Mulliken charge is not, because it was fitted to something measurable. Three
//! kinds of check follow from that:
//!
//! * **Constraints.** The charges sum to the molecular charge exactly, and
//!   symmetry-equivalent atoms come out equal without symmetry being imposed.
//! * **Comparisons the fit must win.** These charges are chosen to reproduce
//!   the potential, so they must reproduce it better than Mulliken's do — on
//!   Mulliken's own molecule, at the same points — and they must reproduce the
//!   quantum-mechanical dipole better too, which nothing in the fit asked for.
//! * **The pathology, measured.** A buried atom's charge is barely determined
//!   by a surface fit. Methane's carbon is the standard demonstration, and the
//!   conditioning number on the result is asserted to show it.

use std::path::PathBuf;
use std::process::Command;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_ints::MdEngine;
use qemicore_mol::io::Format;
use qemicore_mol::{Molecule, Point};
use qemicore_props::esp::{Esp, Scheme, esp};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

#[path = "esp/cache.rs"]
mod cache;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.117\nH 0.0 0.757 -0.469\nH 0.0 -0.757 -0.469\n";
/// Methane at `r(CH) = 1.087` Å, the hydrogens on alternate corners of a cube.
const METHANE: &str = "5\nmethane\nC 0 0 0\nH 0.62758 0.62758 0.62758\n\
                       H 0.62758 -0.62758 -0.62758\nH -0.62758 0.62758 -0.62758\n\
                       H -0.62758 -0.62758 0.62758\n";
const HEH: &str = "2\nHeH+\nHe 0 0 0\nH 0 0 0.77\n";

fn molecule(xyz: &str, charge: i32) -> Molecule {
    qemicore_mol::io::parse(xyz, Format::Xyz, charge, 1).expect("molecule")
}

/// A converged RHF density, and the basis it was computed in.
fn converged(mol: &Molecule, basis_name: &str) -> (BasisSet, Matrix<f64>) {
    let basis = BasisSet::build(basis_name, mol).expect("basis");
    let result = rhf::run(
        &Ctx::new(),
        mol,
        &basis,
        &MdEngine::new(),
        ScfSettings::default(),
    )
    .expect("scf");
    (basis, result.density)
}

fn fit(mol: &Molecule, basis_name: &str, scheme: Scheme) -> Esp {
    let (basis, density) = converged(mol, basis_name);
    esp(&Ctx::new(), mol, &basis, &density, scheme).expect("esp")
}

/// The potential a set of point charges produces at a point.
fn modelled(mol: &Molecule, charges: &[f64], point: [f64; 3]) -> f64 {
    mol.atoms
        .iter()
        .zip(charges)
        .map(|(atom, q)| {
            let d = [
                point[0] - atom.position.x,
                point[1] - atom.position.y,
                point[2] - atom.position.z,
            ];
            q / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        })
        .sum()
}

/// **The constraint is exact, for a neutral molecule and for an ion.**
///
/// The total charge enters as a Lagrange multiplier rather than by eliminating
/// one atom, so it should hold to rounding and not to the fit's accuracy. An
/// ion is included because a scheme that quietly assumed neutrality — by
/// dropping the constraint row, or by taking the molecular charge from the
/// electron count and getting its sign wrong — passes on water and fails here.
#[test]
fn the_charges_sum_to_the_molecular_charge() {
    for (name, xyz, charge) in [("water", WATER, 0), ("HeH+", HEH, 1)] {
        for scheme in [Scheme::Chelpg, Scheme::MerzKollman, Scheme::Resp] {
            let mol = molecule(xyz, charge);
            let fitted = fit(&mol, "STO-3G", scheme);
            let sum: f64 = fitted.charges.iter().sum();
            assert!(
                (sum - f64::from(charge)).abs() < 1e-10,
                "{name} under {}: the charges sum to {sum:.12} rather than {charge}",
                scheme.name()
            );
            assert_eq!(fitted.charges.len(), mol.atoms.len());
        }
    }
}

/// **Equivalent atoms come out equal when the sampling can see that they are.**
///
/// Water's two hydrogens are related by its `C₂` axis and methane's four by
/// `T_d`. Nothing in the fit knows that: the surface is built atom by atom, the
/// normal equations are assembled point by point, and the solver treats every
/// atom as independent. Equality is therefore evidence about the whole chain,
/// and a grid offset by half a spacing or a point charged to the wrong atom's
/// column breaks it.
///
/// It holds **exactly** for CHELPG on both molecules, and that is not free: the
/// lattice is centred in its box precisely so that it inherits a mirror plane
/// the molecule has. Water's hydrogens came out `2e-4` apart when the lattice
/// was anchored at the box's low corner instead, because the leftover gap at
/// the far face broke the plane. Methane's bounding box is a cube and its `T_d`
/// operations are symmetries of the axis-aligned lattice too, so the same
/// argument covers all four hydrogens.
///
/// It does **not** hold exactly on the Connolly surface, and
/// [`the_connolly_sampling_costs_a_little_symmetry`] measures what it costs
/// instead of this test quietly loosening a tolerance to cover it.
#[test]
fn symmetry_equivalent_atoms_get_equal_charges() {
    let water = fit(&molecule(WATER, 0), "STO-3G", Scheme::Chelpg);
    assert!(
        (water.charges[1] - water.charges[2]).abs() < 1e-8,
        "water's hydrogens differ: {:?}",
        water.charges
    );
    // Oxygen is the negative end, as every partitioning must agree.
    assert!(
        water.charges[0] < 0.0 && water.charges[1] > 0.0,
        "the oxygen must carry the negative charge: {:?}",
        water.charges
    );

    let methane = fit(&molecule(METHANE, 0), "STO-3G", Scheme::Chelpg);
    let spread = methane.charges[1..].iter().fold(0.0_f64, |worst, q| {
        worst.max((q - methane.charges[1]).abs())
    });
    assert!(
        spread < 1e-8,
        "methane's four hydrogens differ by {spread:.2e}: {:?}",
        methane.charges
    );
}

/// **What the Connolly sampling costs in symmetry, measured.**
///
/// The Merz–Kollman shells are sampled by a golden-angle spiral laid down in
/// the *global* frame, so every atom's sphere carries the same pattern in the
/// same orientation. Methane's four hydrogens are equivalent under `T_d`, but
/// each one's spiral meets its three neighbours differently, so the points that
/// survive the buried-point test are not related by the molecule's symmetry and
/// the charges come out slightly unequal.
///
/// This is a property of surface sampling rather than of this implementation —
/// the original scheme's subdivided icosahedron has the same issue in a
/// different pattern — and the honest response is to bound it rather than to
/// claim an equality that is not there. A tenth of a millielectron is far below
/// anything a charge is used for and far above zero, and both facts matter: the
/// first says the number is usable, the second says CHELPG is the scheme to
/// reach for when symmetry is the point.
#[test]
fn the_connolly_sampling_costs_a_little_symmetry() {
    let methane = fit(&molecule(METHANE, 0), "STO-3G", Scheme::MerzKollman);
    let spread = methane.charges[1..].iter().fold(0.0_f64, |worst, q| {
        worst.max((q - methane.charges[1]).abs())
    });
    assert!(
        spread > 0.0,
        "the spiral is not symmetry-adapted, so exact equality here would mean the buried- \
         point test is not running at all: {:?}",
        methane.charges
    );
    assert!(
        spread < 1e-3,
        "the Connolly surface's symmetry breaking must stay below a millielectron; it is \
         {spread:.2e}: {:?}",
        methane.charges
    );
    eprintln!("methane MK: the four hydrogens spread by {spread:.2e} e");
}

/// **The fit wins at the job it was fitted for, and at one it was not.**
///
/// The first half is a check on the solver: least squares must beat any other
/// charge set on its own objective, so a Mulliken set scoring lower would mean
/// the normal equations or the solve are wrong. It cannot be satisfied by a
/// fit that merely agrees with itself.
///
/// The second half is the claim that makes these charges worth computing. The
/// dipole was not an input — no term in the fit mentions it — and a set of
/// monopoles chosen to reproduce the potential reproduces the molecule's dipole
/// as a consequence, where the population charges do not. That is the whole
/// argument for parameterizing a force field this way, and it is measured here
/// rather than asserted.
#[test]
fn the_fit_beats_the_population_charges_at_the_potential_and_at_the_dipole() {
    let mol = molecule(WATER, 0);
    let (basis, density) = converged(&mol, "cc-pVDZ");
    let ctx = Ctx::new();
    let engine = MdEngine::new();

    let fitted = esp(&ctx, &mol, &basis, &density, Scheme::Chelpg).expect("esp");
    let overlap = qemicore_ints::IntegralEngine::one_electron(
        &engine,
        &ctx,
        &mol,
        &basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )
    .expect("overlap");
    let mulliken = qemicore_props::mulliken(&density, &overlap, &basis, &mol)
        .expect("mulliken")
        .charges;

    // The same points, scored two ways. `Esp` reports its own residual; the
    // comparison needs Mulliken's on the identical surface, so the potential is
    // rebuilt here rather than taken from the block.
    let radii: Vec<f64> = mol
        .atoms
        .iter()
        .map(|a| qemicore_mol::radii::van_der_waals(a.z).expect("radius"))
        .collect();
    let points = sample_points(&mol, &radii);
    assert_eq!(
        points.len(),
        fitted.points,
        "the rebuilt surface is not the one the charges were fitted on"
    );
    let electronic =
        qemicore_ints::esp::electron_potential(&ctx, &basis, &density, &points).expect("potential");
    let truth: Vec<f64> = points
        .iter()
        .zip(&electronic)
        .map(|(point, electron)| {
            let nuclear: f64 = mol
                .atoms
                .iter()
                .map(|atom| {
                    let d = [
                        point[0] - atom.position.x,
                        point[1] - atom.position.y,
                        point[2] - atom.position.z,
                    ];
                    f64::from(atom.z) / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                })
                .sum();
            nuclear - electron
        })
        .collect();

    let score = |charges: &[f64]| -> f64 {
        let squared: f64 = points
            .iter()
            .zip(&truth)
            .map(|(point, v)| (v - modelled(&mol, charges, *point)).powi(2))
            .sum();
        (squared / points.len() as f64).sqrt()
    };
    let fitted_rms = score(&fitted.charges);
    let mulliken_rms = score(&mulliken);
    assert!(
        fitted_rms < mulliken_rms,
        "the least-squares charges score {fitted_rms:.3e} against Mulliken's \
         {mulliken_rms:.3e}; a fit that loses on its own objective is not a fit"
    );

    // The dipole, which the fit never saw.
    let reference = qemicore_props::dipole(&ctx, &engine, &mol, &basis, &density).expect("dipole");
    let mulliken_dipole = point_charge_dipole(&mol, &mulliken);
    let gap = |d: [f64; 3]| -> f64 {
        (0..3)
            .map(|k| (d[k] - reference.au[k]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let fitted_gap = gap(fitted.dipole_au);
    let mulliken_gap = gap(mulliken_dipole);
    assert!(
        fitted_gap < mulliken_gap,
        "the fitted charges miss the dipole by {fitted_gap:.4} a.u. and Mulliken's by \
         {mulliken_gap:.4}; reproducing the dipole is the consequence these charges exist for"
    );
    eprintln!(
        "water RHF/cc-pVDZ: potential residual {fitted_rms:.3e} against Mulliken's \
         {mulliken_rms:.3e}; dipole miss {fitted_gap:.4} against {mulliken_gap:.4} a.u."
    );
}

/// **The buried atom is ill-determined, and the restraint is what answers it.**
///
/// Methane's carbon is enclosed by four hydrogens: no point on the sampling
/// surface is much nearer to it than to them, so the columns of the fit matrix
/// are nearly dependent and the carbon's charge is nearly free. That is the
/// reason RESP was invented, and both halves of it are asserted — methane's
/// system is worse conditioned than water's, where the oxygen is exposed, and
/// the restrained fit gives the carbon a smaller charge than the unrestrained
/// one does.
///
/// The restraint must also leave the constraint alone: the charges still sum
/// exactly, checked above for every scheme.
#[test]
fn a_buried_atom_is_ill_conditioned_and_the_restraint_pulls_it_in() {
    let water = fit(&molecule(WATER, 0), "STO-3G", Scheme::MerzKollman);
    let methane = fit(&molecule(METHANE, 0), "STO-3G", Scheme::MerzKollman);
    assert!(
        methane.conditioning > water.conditioning,
        "methane's buried carbon must make a worse-conditioned fit than water's exposed \
         oxygen: {:.2e} against {:.2e}",
        methane.conditioning,
        water.conditioning
    );

    let restrained = fit(&molecule(METHANE, 0), "STO-3G", Scheme::Resp);
    assert!(
        restrained.charges[0].abs() < methane.charges[0].abs(),
        "the restraint must pull the carbon toward zero: {:.4} restrained against {:.4} \
         unrestrained",
        restrained.charges[0],
        methane.charges[0]
    );
    // And it must cost something: a restraint that changed nothing but the
    // charges would be free, which would mean it was not restraining.
    assert!(
        restrained.rms >= methane.rms,
        "a restrained fit cannot reproduce the potential better than the unrestrained one \
         it is a penalized version of: {:.3e} against {:.3e}",
        restrained.rms,
        methane.rms
    );
    eprintln!(
        "methane conditioning {:.2e} vs water {:.2e}; carbon {:.4} unrestrained, {:.4} \
         restrained",
        methane.conditioning, water.conditioning, methane.charges[0], restrained.charges[0]
    );
}

/// **Moving the molecule does not move its charges; turning it barely does.**
///
/// Translation is exact: both sampling surfaces are built from the atom
/// positions, so they travel with the molecule and the fit is unchanged. That
/// is worth asserting because it is the invariance a grid built about the
/// coordinate origin — an easy mistake — would fail outright.
///
/// Rotation is **not** exact, and this measures rather than hides it. The
/// CHELPG grid is an axis-aligned cube and the Connolly sampling is laid down
/// in the global frame, so turning the molecule inside them changes which
/// points are sampled. The effect is a property of grid-based fitting rather
/// than of this implementation, and the test's job is to bound it: a few
/// millielectrons, not a few hundredths.
#[test]
fn the_charges_travel_with_the_molecule_and_barely_notice_a_rotation() {
    let base = fit(&molecule(WATER, 0), "STO-3G", Scheme::Chelpg);

    let shifted = molecule(WATER, 0);
    let moved = Molecule::new(
        shifted
            .atoms
            .iter()
            .map(|a| qemicore_mol::Atom {
                z: a.z,
                position: Point::bohr(a.position.x + 3.7, a.position.y - 1.3, a.position.z + 0.9),
            })
            .collect(),
        0,
        1,
    )
    .expect("translated");
    let translated = fit(&moved, "STO-3G", Scheme::Chelpg);
    for (i, (before, after)) in base.charges.iter().zip(&translated.charges).enumerate() {
        assert!(
            (before - after).abs() < 1e-9,
            "atom {i}: {before:.10} became {after:.10} under a pure translation"
        );
    }
    assert_eq!(
        base.points, translated.points,
        "a translated molecule must keep its grid"
    );

    // A 30° rotation about z, which the axis-aligned grid does see.
    let angle: f64 = std::f64::consts::PI / 6.0;
    let turned = Molecule::new(
        shifted
            .atoms
            .iter()
            .map(|a| qemicore_mol::Atom {
                z: a.z,
                position: Point::bohr(
                    a.position.x * angle.cos() - a.position.y * angle.sin(),
                    a.position.x * angle.sin() + a.position.y * angle.cos(),
                    a.position.z,
                ),
            })
            .collect(),
        0,
        1,
    )
    .expect("rotated");
    let rotated = fit(&turned, "STO-3G", Scheme::Chelpg);
    let worst = base
        .charges
        .iter()
        .zip(&rotated.charges)
        .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
    assert!(
        worst < 5e-3,
        "a rotation moved a charge by {worst:.2e} e; the grid's orientation dependence is \
         real but must stay in the third decimal"
    );
    eprintln!("water CHELPG: rotation moves a charge by {worst:.2e} e");
}

/// **Reachable, and the scheme is inside the job's identity.**
///
/// The rule: implemented but not callable is partial. The scheme is part of
/// the run id because the three of them give three different sets of charges,
/// and its spelling is canonicalised so that `"merz-kollman"` and `"mk"` are
/// one calculation rather than two entries in a store.
#[test]
fn the_job_spec_reaches_it_and_the_scheme_is_identity() {
    let ctx = Ctx::new();
    let plain = JobSpec::from_json(&request("")).expect("spec");
    let bare = qemicore::workflow::execute(&ctx, &plain).expect("run");
    assert!(
        bare.props.as_ref().expect("props").esp.is_none(),
        "a job that never asked must not pay for a fit"
    );

    let asked = JobSpec::from_json(&request(",\"charges\":\"chelpg\"")).expect("spec");
    let result = qemicore::workflow::execute(&ctx, &asked).expect("run");
    let block = result
        .props
        .as_ref()
        .expect("props")
        .esp
        .as_ref()
        .expect("esp");
    assert_eq!(block.scheme, "chelpg");
    assert_eq!(block.charges.len(), 2);
    assert!(block.points > 100, "only {} points", block.points);
    assert!(block.conditioning >= 1.0);
    assert_ne!(
        result.run.id, bare.run.id,
        "a fitted job is not the same calculation as one without"
    );

    let mk = qemicore::workflow::execute(
        &ctx,
        &JobSpec::from_json(&request(",\"charges\":\"mk\"")).expect("spec"),
    )
    .expect("run");
    let spelled = qemicore::workflow::execute(
        &ctx,
        &JobSpec::from_json(&request(",\"charges\":\"merz-kollman\"")).expect("spec"),
    )
    .expect("run");
    assert_eq!(
        mk.run.id, spelled.run.id,
        "two spellings of one scheme are one calculation"
    );
    assert_ne!(
        mk.run.id, result.run.id,
        "two schemes are two calculations and must not share a run id"
    );

    let refused = qemicore::workflow::execute(
        &ctx,
        &JobSpec::from_json(&request(",\"charges\":\"mulliken\"")).expect("spec"),
    )
    .expect_err("must refuse");
    assert_eq!(refused.code(), "INVALID_INPUT");
    assert!(refused.to_string().contains("chelpg"), "{refused}");
}

/// The command line reaches it, and the report says what it computed.
#[test]
fn the_command_line_reaches_it() {
    let Some(bin) = binary() else { return };
    let dir = std::env::temp_dir().join("qemicore-esp-test");
    std::fs::create_dir_all(&dir).expect("dir");
    let job = dir.join("job.json");
    let out = dir.join("result.json");
    let report = dir.join("report.md");
    std::fs::write(&job, request(",\"charges\":\"chelpg\"")).expect("write");

    let run = Command::new(&bin)
        .arg("run")
        .args(["--request".as_ref(), job.as_os_str()])
        .args(["--output".as_ref(), out.as_os_str()])
        .args(["--report".as_ref(), report.as_os_str()])
        .output()
        .expect("run");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&out).expect("result")).expect("json");
    assert_eq!(document["props"]["esp"]["scheme"], "chelpg");
    let charges = document["props"]["esp"]["charges"]
        .as_array()
        .expect("charges");
    assert_eq!(charges.len(), 2);
    let rendered = std::fs::read_to_string(&report).expect("report");
    assert!(
        rendered.contains("Electrostatic-potential charges"),
        "the report must say what it computed: {rendered}"
    );
    for path in [&job, &out, &report] {
        let _ = std::fs::remove_file(path);
    }
}

/// The CHELPG surface, rebuilt here so a comparison can score two charge sets
/// on identical points. Deliberately a second implementation of the rule rather
/// than a call into the crate: if the two disagree the comparison is
/// meaningless, and the tests above already pin the crate's version.
fn sample_points(mol: &Molecule, radii: &[f64]) -> Vec<[f64; 3]> {
    let spacing = qemicore_common::units::Length::angstrom(0.3).as_bohr();
    let head = qemicore_common::units::Length::angstrom(2.8).as_bohr();
    let mut low = [f64::MAX; 3];
    let mut high = [f64::MIN; 3];
    for atom in &mol.atoms {
        for (k, c) in [atom.position.x, atom.position.y, atom.position.z]
            .into_iter()
            .enumerate()
        {
            low[k] = low[k].min(c - head);
            high[k] = high[k].max(c + head);
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "as in the crate this mirrors: a widened bounding box over a 0.3 A spacing"
    )]
    let counts: Vec<usize> = (0..3)
        .map(|k| ((high[k] - low[k]) / spacing).floor() as usize + 1)
        .collect();
    // Centred, as the crate centres it: the spacing rarely divides the box, and
    // a lattice hung from the low corner sits a fraction of a step off the
    // fitted one.
    let origin: Vec<f64> = (0..3)
        .map(|k| {
            let span = high[k] - low[k];
            let used = spacing * (counts[k] - 1) as f64;
            low[k] + (span - used) / 2.0
        })
        .collect();

    let mut out = Vec::new();
    for ix in 0..counts[0] {
        for iy in 0..counts[1] {
            for iz in 0..counts[2] {
                let point = [
                    origin[0] + spacing * ix as f64,
                    origin[1] + spacing * iy as f64,
                    origin[2] + spacing * iz as f64,
                ];
                let mut nearest = f64::MAX;
                let mut inside = false;
                for (atom, radius) in mol.atoms.iter().zip(radii) {
                    let d = [
                        point[0] - atom.position.x,
                        point[1] - atom.position.y,
                        point[2] - atom.position.z,
                    ];
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    inside |= r < *radius;
                    nearest = nearest.min(r);
                }
                if !inside && nearest <= head {
                    out.push(point);
                }
            }
        }
    }
    out
}

/// A point-charge dipole about the centre of nuclear charge.
fn point_charge_dipole(mol: &Molecule, charges: &[f64]) -> [f64; 3] {
    let mut nuclear = [0.0; 3];
    let mut sum = 0.0;
    for atom in &mol.atoms {
        let z = f64::from(atom.z);
        nuclear[0] += z * atom.position.x;
        nuclear[1] += z * atom.position.y;
        nuclear[2] += z * atom.position.z;
        sum += z;
    }
    let origin = nuclear.map(|c| c / sum);
    let mut out = [0.0; 3];
    for (atom, q) in mol.atoms.iter().zip(charges) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        for k in 0..3 {
            out[k] += q * (r[k] - origin[k]);
        }
    }
    out
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn request(extra: &str) -> String {
    format!(
        "{{\"mol\":{{\"geom\":\"H 0 0 0\\nF 0 0 0.917\\n\"}},\
          \"method\":{{\"method\":\"RHF\",\"basis\":\"STO-3G\"}},\
          \"task\":{{\"prop\":\"energy\"{extra}}}}}"
    )
}
