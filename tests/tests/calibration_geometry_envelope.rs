//! The geometry envelope: a bonded-distance screen of a job against the
//! molecules a benchmark statistic was fitted on.
//!
//! What these tests hold it to is narrow on purpose. Outside the envelope is
//! a finding and the term is `out_of_domain`, before anything runs. Inside is
//! a necessary condition passed and nothing more: the status stays
//! `unverified`, the width is not touched and `coverage_verified` is false.
//! The envelope itself is checked against the vendored geometries by an
//! algorithm the product does not use.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::PathBuf;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{CalibrationStatus, ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::units::Length;
use qemicore::mol::io;
use qemicore::workflow;
use qemicore::workflow::contract::envelope::{self, FULL_CI, Verdict, W4_11};
use qemicore::workflow::store::{CacheKey, ResultStore, SqliteStore, execute_cached};

const SCREEN: &str = "bonded-distance screen";

fn vendored(file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(file)
}

fn spec(value: &serde_json::Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).expect("job")
}

fn mp2(geom: &str, basis: &str, charge: i32) -> JobSpec {
    spec(&serde_json::json!({
        "mol": {"geom": geom, "charge": charge},
        "method": {"method": "MP2", "basis": basis}
    }))
}

fn h2(angstrom: f64) -> String {
    format!("H 0 0 0\nH 0 0 {angstrom}\n")
}

const SQUARE_H4: &str = "H 0 0 0\nH 1.23 0 0\nH 1.23 1.23 0\nH 0 1.23 0\n";

/// One atom as the benchmark file writes it, read here and not by the engine.
struct Site {
    symbol: String,
    z: u32,
    angstrom: [f64; 3],
}

fn sites(xyz: &str) -> Vec<Site> {
    let mut lines = xyz.lines();
    let count: usize = lines.next().expect("count").trim().parse().expect("count");
    lines.next().expect("comment");
    let sites: Vec<Site> = lines
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut fields = line.split_whitespace();
            let symbol = fields.next().expect("symbol").to_owned();
            let mut coordinate = || fields.next().expect("coordinate").parse().expect("number");
            let angstrom = [coordinate(), coordinate(), coordinate()];
            let z = qemicore::mol::element::atomic_number(&symbol).expect("element");
            Site {
                symbol,
                z,
                angstrom,
            }
        })
        .collect();
    assert_eq!(sites.len(), count);
    sites
}

/// One spanning-tree edge as Kruskal finds it: ratio, separation, atoms.
type Edge = (f64, f64, usize, usize);

/// The piece an atom belongs to, with path halving.
fn find(root: &mut [usize], mut at: usize) -> usize {
    while root[at] != at {
        root[at] = root[root[at]];
        at = root[at];
    }
    at
}

/// Kruskal's algorithm in Ångström, with a union-find: every pair sorted by
/// its ratio, taken when it joins two pieces. The product uses Prim's
/// algorithm in Bohr; the two share the radius table and nothing else.
fn kruskal(sites: &[Site]) -> Vec<Edge> {
    let radii = qemicore::mol::radii::cordero();
    let radius = |z: u32| Length::bohr(radii.get(z).expect("radius")).as_angstrom();
    let mut pairs: Vec<Edge> = Vec::new();
    for i in 0..sites.len() {
        for j in 0..i {
            let d = (0..3)
                .map(|k| (sites[i].angstrom[k] - sites[j].angstrom[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            pairs.push((d / (radius(sites[i].z) + radius(sites[j].z)), d, j, i));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.2, a.3).cmp(&(b.2, b.3))));
    let mut root: Vec<usize> = (0..sites.len()).collect();
    let mut tree = Vec::new();
    for edge in pairs {
        let (a, b) = (find(&mut root, edge.2), find(&mut root, edge.3));
        if a != b {
            root[a] = b;
            tree.push(edge);
        }
    }
    tree
}

fn pair_name(a: &Site, b: &Site) -> String {
    let (light, heavy) = if a.z <= b.z { (a, b) } else { (b, a) };
    format!("{}-{}", light.symbol, heavy.symbol)
}

fn w4_species() -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(vendored("data/benchmarks/w4-11.json")).expect("W4-11");
    let set: serde_json::Value = serde_json::from_str(&text).expect("json");
    set["species"].as_array().expect("species").clone()
}

/// Whether the W4-11 set is absent. It is fetched, not redistributed with the
/// repository (`tools/calibrate/fetch-w4-11.py`), so a test that needs it
/// returns early, with a note, where it is missing.
fn w4_11_absent() -> bool {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/benchmarks/w4-11.json");
    let absent = !std::path::Path::new(path).is_file();
    if absent {
        eprintln!("skipped: {path} is absent; python3 tools/calibrate/fetch-w4-11.py fetches it");
    }
    absent
}

/// **The vendored W4-11 envelope is the range of the vendored geometries.**
/// Recomputed here from the benchmark file with Kruskal's algorithm in
/// Ångström: the counts and the element pairs exactly, the two ratios and the
/// species and pairs that set them to round-off.
#[test]
fn the_w4_envelope_is_the_range_of_the_vendored_geometries() {
    if w4_11_absent() {
        return;
    }
    let population = envelope::population(W4_11).expect("the W4-11 envelope");
    let (mut molecules, mut monatomic, mut edges, mut atoms_max) = (0, 0, 0, 0);
    let mut pairs = BTreeSet::new();
    let mut closest: Option<(Edge, String, String)> = None;
    let mut widest: Option<(Edge, String, String)> = None;
    let species = w4_species();
    for entry in &species {
        let name = entry["name"].as_str().expect("name");
        let sites = sites(entry["xyz"].as_str().expect("xyz"));
        atoms_max = atoms_max.max(sites.len());
        if sites.len() < 2 {
            monatomic += 1;
            continue;
        }
        molecules += 1;
        let tree = kruskal(&sites);
        assert_eq!(tree.len(), sites.len() - 1, "{name} is one piece");
        edges += tree.len();
        for edge in &tree {
            let pair = pair_name(&sites[edge.2], &sites[edge.3]);
            if closest.as_ref().is_none_or(|(least, ..)| edge.0 < least.0) {
                closest = Some((*edge, name.to_owned(), pair.clone()));
            }
            if widest.as_ref().is_none_or(|(most, ..)| edge.0 > most.0) {
                widest = Some((*edge, name.to_owned(), pair.clone()));
            }
            pairs.insert(pair);
        }
    }
    assert_eq!(species.len(), molecules + monatomic);
    assert_eq!(population.molecules, molecules);
    assert_eq!(population.monatomic, monatomic);
    assert_eq!(population.edges, edges);
    assert_eq!(population.atoms_max, atoms_max);
    assert_eq!(
        population.pairs.iter().cloned().collect::<BTreeSet<_>>(),
        pairs
    );
    for (vendored, (edge, name, pair)) in [
        (&population.closest, closest.expect("an edge")),
        (&population.widest, widest.expect("an edge")),
    ] {
        assert!((vendored.ratio - edge.0).abs() < 1e-12, "{vendored:?}");
        assert!((vendored.distance_angstrom - edge.1).abs() < 1e-12);
        assert_eq!(vendored.species, name);
        assert_eq!(vendored.pair, pair);
    }
    assert_eq!(
        population.ratio_min.to_bits(),
        population.closest.ratio.to_bits()
    );
    assert_eq!(
        population.ratio_max.to_bits(),
        population.widest.ratio.to_bits()
    );
}

/// **Every W4-11 molecule is inside its own envelope, as vendored and
/// turned.** All of them, not a sample: the screen is a necessary condition,
/// so a member it flagged would be a member its own statistic disowned. The
/// turned copy is what round-off does to the two that set the range.
#[test]
fn every_w4_molecule_is_inside_its_own_envelope() {
    if w4_11_absent() {
        return;
    }
    let population = envelope::population(W4_11).expect("the W4-11 envelope");
    let (sin, cos) = 0.6_f64.sin_cos();
    let (mut inside, mut atoms) = (0, 0);
    for entry in w4_species() {
        let name = entry["name"].as_str().expect("name");
        let xyz = entry["xyz"].as_str().expect("xyz");
        let charge = i32::try_from(entry["charge"].as_i64().expect("charge")).expect("charge");
        let multiplicity =
            u32::try_from(entry["multiplicity"].as_u64().expect("mult")).expect("mult");
        let mut turned = String::new();
        for site in sites(xyz) {
            let [x, y, z] = site.angstrom;
            let (x, y) = (cos * x - sin * y, sin * x + cos * y);
            let (x, z) = (cos * x - sin * z, sin * x + cos * z);
            let _ = writeln!(
                turned,
                "{} {} {} {}",
                site.symbol,
                x + 0.7,
                y - 2.3,
                z + 1.1
            );
        }
        for geometry in [
            io::parse(xyz, io::Format::Xyz, charge, multiplicity),
            io::parse(
                &turned,
                io::Format::classify(&turned).expect("format"),
                charge,
                multiplicity,
            ),
        ] {
            let mol = geometry.expect(name);
            let assessment = envelope::assess(W4_11, Some(&mol), envelope::THIS_GEOMETRY);
            if mol.len() < 2 {
                assert_eq!(assessment.verdict, Verdict::NotScreened, "{name}");
                atoms += 1;
            } else {
                assert_eq!(
                    assessment.verdict,
                    Verdict::Inside,
                    "{name}: {}",
                    assessment.reason
                );
                inside += 1;
            }
        }
    }
    assert_eq!(inside, 2 * population.molecules);
    assert_eq!(atoms, 2 * population.monatomic);
}

/// **A plan screens MP2's term before anything runs.** Equilibrium H2 passes
/// the necessary condition and stays unverified; H2 at 2.5 Å becomes out of
/// domain, and square H4 at 1.23 Å, which its composition already put out of
/// domain, has the pair, its separation and the range named as well.
#[test]
fn a_plan_screens_the_mp2_term_before_anything_runs() {
    let plan = workflow::plan(&mp2(&h2(0.74), "STO-3G", 0), 1 << 30).expect("plan");
    let info = &plan.calibration[0];
    assert_eq!(info.status, CalibrationStatus::Unverified);
    let screen = info
        .reasons
        .iter()
        .find(|r| r.starts_with(SCREEN))
        .expect("the screen is recorded");
    for part in ["necessary condition", "does not validate", FULL_CI] {
        assert!(screen.contains(part), "{part}: {screen}");
    }

    let range = envelope::population(FULL_CI).expect("the full-CI envelope");
    // Six decimals, as the geometries are vendored: at three, a ratio just
    // past an end printed as that end.
    let quoted = format!("{:.6} to {:.6}", range.ratio_min, range.ratio_max);
    for (geom, separation) in [
        (h2(2.5), "2.500000 Å"),
        (SQUARE_H4.to_owned(), "1.230000 Å"),
    ] {
        let plan = workflow::plan(&mp2(&geom, "STO-3G", 0), 1 << 30).expect("plan");
        let info = &plan.calibration[0];
        assert_eq!(info.status, CalibrationStatus::OutOfDomain);
        let screen = info
            .reasons
            .iter()
            .find(|r| r.starts_with(SCREEN))
            .expect("the screen is recorded");
        for part in [
            "(H) and",
            separation,
            "above the measured range",
            &quoted,
            "out of domain",
        ] {
            assert!(screen.contains(part), "{part}: {screen}");
        }
        // The width is the benchmark's, untouched: the screen restricts the
        // claim and does not move the number.
        assert_eq!(info.sample_count, 11);
        assert_eq!(info.nominal_coverage.to_bits(), 0.9_f64.to_bits());
        // H2 is a fitted family, so only the screen puts it out of domain;
        // H4 is not, and the composition screen says so beside it.
        let by_composition = info
            .reasons
            .iter()
            .any(|r| r.contains("not represented among the fitted system families"));
        assert_eq!(by_composition, geom == SQUARE_H4);
    }

    // Just past the widest fitted bond the ratio and the range's upper end
    // agree to three decimals. The reason quotes a ratio that differs from
    // the end it is past, and it is the separation over twice the tabulated
    // hydrogen radius, taken here in Ångström.
    let radius =
        Length::bohr(qemicore::mol::radii::cordero().get(1).expect("H radius")).as_angstrom();
    let ratio = 0.8701 / (2.0 * radius);
    assert!(ratio > range.ratio_max);
    assert_eq!(format!("{ratio:.3}"), format!("{:.3}", range.ratio_max));
    let plan = workflow::plan(&mp2(&h2(0.8701), "STO-3G", 0), 1 << 30).expect("plan");
    let info = &plan.calibration[0];
    assert_eq!(info.status, CalibrationStatus::OutOfDomain);
    let screen = info
        .reasons
        .iter()
        .find(|r| r.starts_with(SCREEN))
        .expect("the screen is recorded");
    let shown = format!("{ratio:.6} of their covalent-radius sum, above the measured range");
    assert!(screen.contains(&shown), "{shown}: {screen}");
    assert!(screen.contains(&quoted), "{quoted}: {screen}");
    assert!(!quoted.ends_with(&format!("{ratio:.6}")), "{screen}");
}

/// **A contract that lands on a DFT rung is screened too, before the run.**
/// Stability analysis is declined for a functional, so this is the one
/// applicability check a DFT rung gets: the W4-11 reference term is out of
/// domain for stretched H2 and unverified at equilibrium, with the same width
/// either way, and the level term says no envelope is derived for the
/// ladder's own reference.
#[test]
fn a_dft_rung_contract_is_screened_before_the_run() {
    if !w4_11_absent() {
        dft_rung_contract_screen();
    }
}

/// The body of the test above, which needs the W4-11 set.
fn dft_rung_contract_screen() {
    let contract = |angstrom: f64| {
        let job = spec(&serde_json::json!({
            "mol": {"geom": h2(angstrom)},
            "task": {"target": "40 kcal/mol"},
            "engine": {"grid": {}}
        }));
        workflow::plan(&job, 1 << 30).expect("plan").plan
    };
    let (near, far) = (contract(0.74), contract(2.5));
    assert_eq!(
        near.level, far.level,
        "the level does not depend on the screen"
    );
    assert!(near.level.ends_with("/6-31G*"), "{}", near.level);
    let (near_block, far_block) = (
        near.contract.as_ref().expect("contract"),
        far.contract.as_ref().expect("contract"),
    );
    for block in [near_block, far_block] {
        assert!(block.met, "the numerical planning verdict is unchanged");
        assert!(!block.coverage_verified);
        let level = block.level.calibration.as_ref().expect("level record");
        assert_eq!(
            level.dataset.as_deref(),
            Some("data/benchmarks/dft-ladder-reactions.json")
        );
        assert_eq!(level.status, CalibrationStatus::Unverified);
        assert!(
            level
                .reasons
                .iter()
                .any(|r| r.starts_with(SCREEN) && r.contains("derives no geometry envelope")),
            "{:?}",
            level.reasons
        );
        for term in std::iter::once(&block.level).chain(block.reference.iter()) {
            assert_eq!(term.basis, ConfidenceBasis::Heuristic);
            assert_eq!(term.coverage, None);
        }
    }
    let reference = |block: &qemicore::common::schema::result::ContractInfo| {
        block.reference.clone().expect("the W4-11 reference term")
    };
    let (near_term, far_term) = (reference(near_block), reference(far_block));
    assert_eq!(near_term.minus.to_bits(), far_term.minus.to_bits());
    assert_eq!(near_term.plus.to_bits(), far_term.plus.to_bits());
    let near_info = near_term.calibration.expect("record");
    let far_info = far_term.calibration.expect("record");
    assert_eq!(near_info.reference, W4_11);
    assert_eq!(near_info.status, CalibrationStatus::Unverified);
    assert_eq!(far_info.status, CalibrationStatus::OutOfDomain);
    assert!(
        far_info
            .reasons
            .iter()
            .any(|r| r.starts_with(SCREEN) && r.contains("atoms 1 (H) and 2 (H)")),
        "{:?}",
        far_info.reasons
    );
    // The range a contract's reason quotes is W4-11's and no other: the
    // molecule count is the benchmark file's own, counted here.
    let molecules = w4_species()
        .iter()
        .filter(|entry| sites(entry["xyz"].as_str().expect("xyz")).len() >= 2)
        .count();
    let range = envelope::population(W4_11).expect("the W4-11 envelope");
    let quoted = format!(
        "the measured range {:.6} to {:.6} of the W4-11 population's {molecules} molecules",
        range.ratio_min, range.ratio_max
    );
    for info in [&near_info, &far_info] {
        assert!(
            info.reasons
                .iter()
                .any(|r| r.starts_with(SCREEN) && r.contains(&quoted)),
            "{quoted}: {:?}",
            info.reasons
        );
        assert!(
            info.reasons
                .iter()
                .any(|r| r.starts_with(SCREEN) && r.contains(envelope::INPUT_GEOMETRY)),
            "a contract screens the input geometry and says so: {:?}",
            info.reasons
        );
        // Inside or outside, the record says which structure was looked at.
        assert!(
            info.reasons
                .iter()
                .any(|r| r.starts_with(SCREEN) && r.contains(envelope::INPUT_ONLY)),
            "{:?}",
            info.reasons
        );
    }
    assert!(near.rationale.contains("job applicability is unverified"));
    assert!(far.rationale.contains("job applicability is out of domain"));
    for rationale in [&near.rationale, &far.rationale] {
        assert!(
            rationale.contains("no coverage is certified"),
            "{rationale}"
        );
    }
}

/// The W4-11 reference term of a contract's plan and the rationale beside it.
fn contract_reference(geom: &str) -> (qemicore::common::schema::error_term::ErrorTerm, String) {
    let job = spec(&serde_json::json!({
        "mol": {"geom": geom},
        "task": {"target": "100 kcal/mol"}
    }));
    let plan = workflow::plan(&job, 1 << 30).expect("plan").plan;
    let block = plan.contract.expect("contract");
    assert!(!block.coverage_verified);
    let reference = block.reference.expect("the W4-11 reference term");
    assert_eq!(
        reference.calibration.as_ref().expect("record").reference,
        W4_11
    );
    (reference, plan.rationale)
}

/// **One edge outside is enough.** Two waters with ordinary O–H bonds, their
/// oxygens 2.9 Å apart and their hydrogens turned away: four of the five
/// spanning-tree edges are inside the W4-11 range and the fifth, the link
/// that makes the pair one piece, is far above it. The tree is found here by
/// Kruskal's algorithm from the coordinates; the plan's reference term is out
/// of domain and names that link and no other. A screen that wanted every
/// edge outside would pass this job.
#[test]
fn a_contract_is_out_of_domain_when_one_edge_is_outside() {
    const DIMER: &str = "O 0 0 0\nH -0.586 0.757 0\nH -0.586 -0.757 0\n\
                         O 2.9 0 0\nH 3.486 0.757 0\nH 3.486 -0.757 0\n";
    let range = envelope::population(W4_11).expect("the W4-11 envelope");
    let mut tree = kruskal(&sites(&format!("6\ndimer\n{DIMER}")));
    tree.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(tree.len(), 5);
    let (bonds, link) = tree.split_at(4);
    for bond in bonds {
        assert!(
            range.ratio_min < bond.0 && bond.0 < range.ratio_max,
            "an ordinary O-H bond, inside the range: {bond:?}"
        );
    }
    let (ratio, separation, first, second) = link[0];
    assert!(ratio > 1.5 * range.ratio_max);
    assert_eq!((first, second), (0, 3), "the two oxygens");
    assert!((separation - 2.9).abs() < 1e-12);

    let (reference, rationale) = contract_reference(DIMER);
    let info = reference.calibration.as_ref().expect("record");
    assert_eq!(info.status, CalibrationStatus::OutOfDomain);
    let screen = info
        .reasons
        .iter()
        .find(|r| r.starts_with(SCREEN))
        .expect("the screen is recorded");
    for part in [
        "atoms 1 (O) and 4 (O) are 2.900000 Å apart".to_owned(),
        format!("{ratio:.6} of their covalent-radius sum, above the measured range"),
        format!(
            "by {:.1e} of its upper end",
            (ratio - range.ratio_max) / range.ratio_max
        ),
    ] {
        assert!(screen.contains(&part), "{part}: {screen}");
    }
    assert!(!screen.contains("below"), "{screen}");
    assert!(
        rationale.contains("job applicability is out of domain"),
        "{rationale}"
    );
}

/// **A contract is screened against W4-11 and not against the full-CI
/// molecules.** N2 at 1.11 Å has one edge, whose ratio — the separation over
/// twice the tabulated nitrogen radius — is inside the W4-11 range and well
/// below the full-CI one, so the two populations disagree about it. The
/// contract's reference term stays unverified and quotes the W4-11 range.
#[test]
fn a_contract_is_screened_against_the_w4_molecules() {
    let radius =
        Length::bohr(qemicore::mol::radii::cordero().get(7).expect("N radius")).as_angstrom();
    let ratio = 1.11 / (2.0 * radius);
    let (w4, full_ci) = (
        envelope::population(W4_11).expect("the W4-11 envelope"),
        envelope::population(FULL_CI).expect("the full-CI envelope"),
    );
    assert!(w4.ratio_min < ratio && ratio < w4.ratio_max);
    assert!(ratio < 0.9 * full_ci.ratio_min);

    let (reference, rationale) = contract_reference("N 0 0 0\nN 0 0 1.11\n");
    let info = reference.calibration.as_ref().expect("record");
    assert_eq!(info.status, CalibrationStatus::Unverified);
    let screen = info
        .reasons
        .iter()
        .find(|r| r.starts_with(SCREEN))
        .expect("the screen is recorded");
    for part in [
        format!("{ratio:.6} to {ratio:.6}, lie in the measured range"),
        format!(
            "{:.6} to {:.6} of the W4-11 population's",
            w4.ratio_min, w4.ratio_max
        ),
        "necessary condition".to_owned(),
    ] {
        assert!(screen.contains(&part), "{part}: {screen}");
    }
    assert!(!screen.contains("out of domain"), "{screen}");
    assert!(
        rationale.contains("job applicability is unverified"),
        "{rationale}"
    );
}

/// **The run reports what the plan promised**, with the warning code an
/// agent dispatches on: an out-of-domain contract still runs and still
/// returns its number, marked.
#[test]
fn an_out_of_domain_contract_runs_and_says_so() {
    let job = spec(&serde_json::json!({
        "mol": {"geom": h2(2.5)},
        "task": {"target": "100 kcal/mol"}
    }));
    let plan = workflow::plan(&job, 1 << 30).expect("plan");
    let result = workflow::execute(&Ctx::new(), &job).expect("run");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(plan.plan, result.plan);
    assert_eq!(plan.run_id, result.run.id);
    let block = result.plan.contract.as_ref().expect("contract");
    assert!(!block.coverage_verified);
    let statuses: Vec<CalibrationStatus> = std::iter::once(&block.level)
        .chain(block.reference.iter())
        .map(|term| term.calibration.as_ref().expect("record").status)
        .collect();
    assert!(
        statuses.contains(&CalibrationStatus::OutOfDomain),
        "{statuses:?}"
    );
    let codes: Vec<&str> = result.warnings.iter().map(|w| w.code.as_str()).collect();
    assert!(codes.contains(&"CALIBRATION_OUT_OF_DOMAIN"), "{codes:?}");
    assert!(!codes.contains(&"CALIBRATION_UNVERIFIED"), "{codes:?}");
}

/// **A contract on an optimization screens the starting structure, and the
/// record says that is all it screened.** H2 started at 1.2 Å relaxes to a
/// bond inside the W4-11 range — measured here from the coordinates the
/// result reports — and the reference term is out of domain all the same,
/// because the structure compared was the request's. That is a false alarm in
/// this direction and a miss in the other, so for a job that moves the atoms
/// the screen is not a condition on the structure the energy belongs to; the
/// reason, the capabilities document and the manual each say so.
#[test]
fn a_contract_on_an_optimization_screens_only_the_starting_structure() {
    let job = spec(&serde_json::json!({
        "mol": {"geom": h2(1.2)},
        "task": {"target": "100 kcal/mol", "prop": "optimize"}
    }));
    let result = workflow::execute(&Ctx::new(), &job).expect("run");
    assert!(result.error.is_none(), "{:?}", result.error);
    let range = envelope::population(W4_11).expect("the W4-11 envelope");
    let radius = qemicore::mol::radii::cordero().get(1).expect("H radius");
    let ratio = |bohr: f64| bohr / (2.0 * radius);
    let relaxed = &result.opt.as_ref().expect("optimization").geometry;
    let bond = (0..3)
        .map(|k| (relaxed[0][k] - relaxed[1][k]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        range.ratio_min < ratio(bond) && ratio(bond) < range.ratio_max,
        "the relaxed bond, {bond} Bohr, is inside the range"
    );
    assert!(ratio(Length::angstrom(1.2).as_bohr()) > range.ratio_max);

    let block = result.plan.contract.as_ref().expect("contract");
    let reference = block.reference.as_ref().expect("the W4-11 reference term");
    let info = reference.calibration.as_ref().expect("record");
    assert_eq!(info.reference, W4_11);
    assert_eq!(info.status, CalibrationStatus::OutOfDomain);
    let screen = info
        .reasons
        .iter()
        .find(|r| r.starts_with(SCREEN))
        .expect("the screen is recorded");
    for part in [
        envelope::INPUT_GEOMETRY,
        "1.200000 Å apart",
        "is not screened, so for such a job this is a statement about the starting structure \
         and not about the one the energy is reported at",
    ] {
        assert!(screen.contains(part), "{part}: {screen}");
    }
    assert!(!block.coverage_verified);
}

/// **A job with no bonded distance is reported as not screened**, for both
/// populations, and keeps the status it had: an atom has passed nothing.
#[test]
fn an_atom_is_reported_as_not_screened() {
    let plan = workflow::plan(&mp2("He 0 0 0\n", "6-31G", 0), 1 << 30).expect("plan");
    let info = &plan.calibration[0];
    assert_eq!(info.status, CalibrationStatus::Unverified);
    assert!(
        info.reasons.iter().any(|r| r.starts_with(SCREEN)
            && r.contains("not applied")
            && r.contains("single atom")),
        "{:?}",
        info.reasons
    );

    let job = spec(&serde_json::json!({
        "mol": {"geom": "He 0 0 0\n"},
        "task": {"target": "100 kcal/mol"}
    }));
    let plan = workflow::plan(&job, 1 << 30).expect("plan");
    let block = plan.plan.contract.expect("contract");
    let w4: Vec<_> = std::iter::once(&block.level)
        .chain(block.reference.iter())
        .filter_map(|term| term.calibration.as_ref())
        .filter(|info| info.reference == W4_11)
        .collect();
    assert_eq!(w4.len(), 1);
    assert_eq!(w4[0].status, CalibrationStatus::Unverified);
    assert!(
        w4[0]
            .reasons
            .iter()
            .any(|r| r.contains("not applied") && r.contains("single atom")),
        "{:?}",
        w4[0].reasons
    );
    assert!(
        plan.plan
            .rationale
            .contains("job applicability is unverified")
    );
}

fn without_screen(term: &mut qemicore::common::schema::error_term::ErrorTerm) -> usize {
    let reasons = &mut term.calibration.as_mut().expect("record").reasons;
    let before = reasons.len();
    reasons.retain(|r| !r.starts_with(SCREEN));
    before - reasons.len()
}

/// **A stored result from before the screen is recomputed, under the same
/// identity.** The run id is the spec's and the spec did not change; what is
/// stale is the assessment, so the cache guard refuses the old document and
/// the fresh one replaces it.
#[test]
fn a_result_stored_before_the_screen_is_recomputed() {
    // MP2's own term, on a geometry the screen now flags.
    let job = mp2(&h2(2.5), "STO-3G", 0);
    let mut store = SqliteStore::in_memory().expect("store");
    let fresh = workflow::execute(&Ctx::new(), &job).expect("run");
    assert!(fresh.error.is_none(), "{:?}", fresh.error);
    let mut older = fresh.clone();
    let method = older
        .unc
        .terms
        .iter_mut()
        .find(|t| t.kind == TermKind::Method)
        .expect("method");
    assert_eq!(without_screen(method), 1);
    method.calibration.as_mut().expect("record").status = CalibrationStatus::Unverified;
    store
        .record(&CacheKey::of(&job).expect("key"), &older, None)
        .expect("record the older document");
    let recomputed = execute_cached(&Ctx::new(), &job, Some(&mut store)).expect("refresh");
    assert!(!recomputed.run.cached);
    assert_eq!(recomputed.run.id, older.run.id, "the identity is unchanged");
    assert_eq!(recomputed.unc, fresh.unc);
    let hit = execute_cached(&Ctx::new(), &job, Some(&mut store)).expect("hit");
    assert!(hit.run.cached);
    assert_eq!(hit.unc, fresh.unc);

    // The same document with the screen's record left in place and only the
    // status changed: the record says out of domain and the status says
    // unverified, which no build wrote, so it is recomputed and not served.
    let mut edited = fresh.clone();
    let method = edited
        .unc
        .terms
        .iter_mut()
        .find(|t| t.kind == TermKind::Method)
        .expect("method");
    let info = method.calibration.as_mut().expect("record");
    assert_eq!(info.status, CalibrationStatus::OutOfDomain);
    assert!(info.reasons.iter().any(|r| r.starts_with(SCREEN)));
    info.status = CalibrationStatus::Unverified;
    let mut store = SqliteStore::in_memory().expect("store");
    store
        .record(&CacheKey::of(&job).expect("key"), &edited, None)
        .expect("record the edited document");
    let recomputed = execute_cached(&Ctx::new(), &job, Some(&mut store)).expect("refresh");
    assert!(!recomputed.run.cached);
    assert_eq!(recomputed.run.id, edited.run.id);
    assert_eq!(recomputed.unc, fresh.unc);
    assert!(
        execute_cached(&Ctx::new(), &job, Some(&mut store))
            .expect("hit")
            .run
            .cached
    );

    // A contract's block, likewise.
    let job = spec(&serde_json::json!({
        "mol": {"geom": h2(0.74)},
        "task": {"target": "100 kcal/mol"}
    }));
    let mut store = SqliteStore::in_memory().expect("store");
    let fresh = workflow::execute(&Ctx::new(), &job).expect("run");
    assert!(fresh.error.is_none(), "{:?}", fresh.error);
    let mut older = fresh.clone();
    let block = older.plan.contract.as_mut().expect("contract");
    let removed =
        without_screen(&mut block.level) + block.reference.as_mut().map_or(0, without_screen);
    assert!(removed >= 1);
    store
        .record(&CacheKey::of(&job).expect("key"), &older, None)
        .expect("record the older document");
    let recomputed = execute_cached(&Ctx::new(), &job, Some(&mut store)).expect("refresh");
    assert!(!recomputed.run.cached);
    assert_eq!(recomputed.run.id, older.run.id);
    assert_eq!(recomputed.plan, fresh.plan);
    assert!(
        execute_cached(&Ctx::new(), &job, Some(&mut store))
            .expect("hit")
            .run
            .cached
    );
}

/// The screen is serial arithmetic on the geometry: one, two and eight
/// workers report the same assessment to the byte, for MP2's term and for a
/// contract's block.
#[test]
fn worker_counts_do_not_change_the_assessment() {
    let jobs = vec![
        mp2(&h2(2.5), "STO-3G", 0),
        spec(&serde_json::json!({
            "mol": {"geom": h2(2.5)},
            "task": {"target": "100 kcal/mol"}
        })),
    ];
    for job in &jobs {
        let mut reference = None;
        for workers in [1, 2, 8] {
            let document = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .expect("pool")
                .install(|| {
                    let plan = workflow::plan(job, 1 << 30).expect("plan");
                    let result = workflow::execute(&Ctx::new(), job).expect("run");
                    assert!(result.error.is_none(), "{:?}", result.error);
                    serde_json::to_string(&(plan.calibration, result.plan, result.unc))
                        .expect("json")
                });
            assert!(document.contains(SCREEN));
            if let Some(expected) = &reference {
                assert_eq!(&document, expected, "{workers} workers");
            }
            reference = Some(document);
        }
    }
}

/// **The fitted full-CI model is the one the envelope was derived beside.**
/// This slice adds an envelope and leaves the calibration alone: its median
/// is the middle residual and its half-width the largest distance from it —
/// the 90% rank over eleven residuals is the eleventh — recomputed here from
/// the file's own residuals, to the bit.
#[test]
fn the_fitted_full_ci_model_is_unchanged() {
    let text = std::fs::read_to_string(vendored("data/benchmarks/fci-mp2-calibration.json"))
        .expect("the full-CI calibration");
    let file: serde_json::Value = serde_json::from_str(&text).expect("json");
    let model = &file["models"]["MP2/any"];
    let mut residuals: Vec<f64> = model["residuals"]
        .as_array()
        .expect("residuals")
        .iter()
        .map(|r| r.as_f64().expect("number"))
        .collect();
    residuals.sort_by(f64::total_cmp);
    assert_eq!(residuals.len() % 2, 1);
    let median = residuals[residuals.len() / 2];
    let farthest = residuals
        .iter()
        .map(|r| (r - median).abs())
        .max_by(f64::total_cmp)
        .expect("a residual");
    assert_eq!(
        model["median"].as_f64().expect("median").to_bits(),
        median.to_bits()
    );
    assert_eq!(
        model["half_width"].as_f64().expect("half-width").to_bits(),
        farthest.to_bits()
    );
    // And the term a job receives is that model's, screen or no screen.
    let term = workflow::contract::mp2_method_term(1.0).expect("model");
    assert_eq!(term.minus.to_bits(), (median + farthest).to_bits());
    assert_eq!(term.plus.to_bits(), (farthest - median).max(0.0).to_bits());
    assert_eq!(
        envelope::population(FULL_CI)
            .expect("the full-CI envelope")
            .geometries
            .iter()
            .map(|g| g.bases.len())
            .sum::<usize>(),
        residuals.len()
    );
}
