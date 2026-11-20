//! Regular reciprocal meshes through ordinary periodic jobs. Orbit counts and
//! index maps are checked against explicit integer images written here, never
//! against the mesh builder itself.
use super::*;
use qemicore_common::schema::cell::KmeshCentering;
use qemicore_pbc::{
    kpoints::{self, Centering, MeshSpec},
    pseudo::{self, library},
    spacegroup::SearchLimits,
};

/// Rock salt in its face-centred cubic primitive cell, cube edge 4 Angstrom:
/// direct vectors (a/2)(0,1,1), (a/2)(1,0,1), (a/2)(1,1,0) and all 48 cubic
/// operations.
const ROCK_SALT: &str = "rock salt\n1\n0 2 2\n2 0 2\n2 2 0\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n";
/// Two different elements at general positions of a triclinic cell: identity only.
const TRICLINIC: &str =
    "general\n1\n3 0 0\n0.4 3.5 0\n0.3 0.7 4\nNa Cl\n1 1\nDirect\n0 0 0\n.31 .42 .57\n";

fn mesh(divisions: [u32; 3], centering: &str) -> Value {
    json!({"divisions":divisions,"centering":centering,"time_reversal":false,
        "tolerance_bohr":1e-7,"max_vector_trials":1_000_000,
        "max_rotation_trials":1_000_000,"max_site_tests":100_000})
}

fn rock_salt(divisions: [u32; 3], centering: &str) -> Value {
    let mut v = document();
    v["mol"]["geom"] = json!(ROCK_SALT);
    v["cell"]["kmesh"] = mesh(divisions, centering);
    v
}

/// The sheet of the slab tests with its open vector along the plane normal.
fn flat_sheet() -> String {
    SHEET.replace("0.3 -0.2 9", "0 0 9")
}

// Cheaper sums than the Madelung test: these jobs assert the mesh, and the
// Ewald block only against the same job without a mesh.
fn slab(geometry: &str, divisions: [u32; 3], centering: &str) -> Value {
    let mut v = slab_document();
    v["mol"]["geom"] = json!(geometry);
    v["cell"]["ewald"]["real_cutoff_bohr"] = json!(6.);
    v["cell"]["ewald"]["reciprocal_cutoff_hartree"] = json!(12.);
    v["cell"]["kmesh"] = mesh(divisions, centering);
    v
}

fn diagnostic(result: &CalcResult) -> &qemicore_common::schema::cell::CellKmeshResult {
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    result.cell.as_ref().unwrap().kmesh.as_ref().unwrap()
}

/// Orbit index of every full-grid address under explicit images, orbits
/// numbered by their lowest address: the order the result documents.
fn labels(count: usize, images: impl Fn(usize) -> Vec<usize>) -> Vec<u64> {
    let mut orbit = vec![u64::MAX; count];
    let mut next = 0;
    for start in 0..count {
        if orbit[start] != u64::MAX {
            continue;
        }
        orbit[start] = next;
        let mut stack = vec![start];
        while let Some(address) = stack.pop() {
            for image in images(address) {
                if orbit[image] == u64::MAX {
                    orbit[image] = next;
                    stack.push(image);
                }
            }
        }
        next += 1;
    }
    orbit
}

fn unsigned(value: u64) -> usize {
    usize::try_from(value).unwrap()
}

fn sizes(labels: &[u64]) -> Vec<u64> {
    let mut sizes = vec![0; labels.iter().max().map_or(0, |last| unsigned(*last) + 1)];
    for &label in labels {
        sizes[unsigned(label)] += 1;
    }
    sizes
}

/// Images of a Gamma-centred fcc mesh point under the 48 Cartesian signed
/// permutations. With K = (i b1 + j b2 + l b3)/n and the reciprocal vectors
/// (2 pi/a)(-1,1,1), (1,-1,1), (1,1,-1), the Cartesian vector n a K/(2 pi) is
/// the integer triple below, and the grid index along direct vector m of the
/// rotated point is half the sum of its two other Cartesian components.
fn fcc_images(n: i64, address: usize) -> Vec<usize> {
    let address = i64::try_from(address).unwrap();
    let (i, j, l) = (address / (n * n), address / n % n, address % n);
    let cartesian = [-i + j + l, i - j + l, i + j - l];
    let mut images = Vec::with_capacity(48);
    for permutation in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for signs in 0..8 {
            let rotated: [i64; 3] = std::array::from_fn(|axis| {
                let value = cartesian[permutation[axis]];
                if signs >> axis & 1 == 0 {
                    value
                } else {
                    -value
                }
            });
            let index = [
                rotated[1] + rotated[2],
                rotated[0] + rotated[2],
                rotated[0] + rotated[1],
            ]
            .map(|doubled| {
                assert_eq!(doubled.rem_euclid(2), 0);
                (doubled / 2).rem_euclid(n)
            });
            images.push(usize::try_from((index[0] * n + index[1]) * n + index[2]).unwrap());
        }
    }
    images
}

/// Images of an n x n square-lattice mesh point under the eight operations of
/// 4mm, in doubled grid coordinates so that a half-step offset stays integer.
fn square_images(n: i64, offset: i64, address: usize) -> Vec<usize> {
    let address = i64::try_from(address).unwrap();
    let (u, v) = (2 * (address / n) + offset, 2 * (address % n) + offset);
    let mut images = Vec::with_capacity(8);
    for (a, b) in [(u, v), (v, u)] {
        for (sign_a, sign_b) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let x = (sign_a * a).rem_euclid(2 * n);
            let y = (sign_b * b).rem_euclid(2 * n);
            images.push(usize::try_from(((x - offset) / 2) * n + (y - offset) / 2).unwrap());
        }
    }
    images
}

/// A cell whose third vector is normal to the first two, written out so that
/// the reference below never reads the parsed crystal or its detected group.
struct Layer {
    /// In-plane Cartesian components of the two periodic vectors.
    a: [[f64; 2]; 2],
    height: f64,
    /// Element and fractional coordinates, equal elements adjacent.
    sites: Vec<(&'static str, [f64; 3])>,
}

impl Layer {
    fn poscar(&self) -> String {
        let mut elements: Vec<(&str, usize)> = Vec::new();
        for (element, _) in &self.sites {
            match elements.last_mut() {
                Some((last, count)) if last == element => *count += 1,
                _ => elements.push((element, 1)),
            }
        }
        let [a, b] = self.a;
        let names: Vec<&str> = elements.iter().map(|(name, _)| *name).collect();
        let counts: Vec<String> = elements.iter().map(|(_, n)| n.to_string()).collect();
        let rows: Vec<String> = self
            .sites
            .iter()
            .map(|(_, f)| format!("{} {} {}", f[0], f[1], f[2]))
            .collect();
        format!(
            "layer\n1\n{} {} 0\n{} {} 0\n0 0 {}\n{}\n{}\nDirect\n{}\n",
            a[0],
            a[1],
            b[0],
            b[1],
            self.height,
            names.join(" "),
            counts.join(" "),
            rows.join("\n")
        )
    }

    /// Every Cartesian isometry `r -> R r + t`, `z -> s z + t_z` that maps the
    /// sites onto sites of the same element, found by trying the 24 planar
    /// rotations and reflections by multiples of 30 degrees with either sign
    /// `s`, and every translation that carries the first site onto another.
    /// One entry per operation: the integer matrix `W` with `k'_m = sum_l
    /// W[m][l] k_l` on in-plane reciprocal coordinates, from `R^-1 a_m = sum_l
    /// W[m][l] a_l`. `stacked` makes the normal vector a period; an open normal
    /// requires heights to match as they are.
    fn operations(&self, stacked: bool) -> Vec<[[i64; 2]; 2]> {
        let [a, b] = self.a;
        let determinant = a[0] * b[1] - b[0] * a[1];
        let fractional = |v: [f64; 2]| {
            [
                (v[0] * b[1] - b[0] * v[1]) / determinant,
                (a[0] * v[1] - v[0] * a[1]) / determinant,
            ]
        };
        let whole = |x: f64| (x - x.round()).abs() < 1e-9;
        // Matrix entries of a lattice-preserving isometry in these reduced
        // cells; a candidate with any other entry does not preserve the lattice.
        let integer = |x: f64| {
            (-4_i32..=4)
                .find(|&w| (x - f64::from(w)).abs() < 1e-9)
                .map(i64::from)
        };
        let cartesian: Vec<([f64; 2], f64)> = self
            .sites
            .iter()
            .map(|(_, f)| {
                (
                    [f[0] * a[0] + f[1] * b[0], f[0] * a[1] + f[1] * b[1]],
                    f[2] * self.height,
                )
            })
            .collect();
        let mut found = Vec::new();
        for step in 0..12 {
            let (sin, cos) = (f64::from(step) * std::f64::consts::PI / 6.).sin_cos();
            for mirror in [1., -1.] {
                let rotate = |v: [f64; 2]| {
                    [
                        cos * v[0] - mirror * sin * v[1],
                        sin * v[0] + mirror * cos * v[1],
                    ]
                };
                let inverse =
                    |v: [f64; 2]| [cos * v[0] + sin * v[1], mirror * (cos * v[1] - sin * v[0])];
                let images = [fractional(inverse(a)), fractional(inverse(b))];
                let entries: Vec<i64> = images
                    .iter()
                    .flatten()
                    .filter_map(|&x| integer(x))
                    .collect();
                if entries.len() != 4 {
                    continue;
                }
                let matrix = [[entries[0], entries[1]], [entries[2], entries[3]]];
                for flip in [1., -1.] {
                    for target in 0..self.sites.len() {
                        if self.sites[target].0 != self.sites[0].0 {
                            continue;
                        }
                        let first = rotate(cartesian[0].0);
                        let shift = [
                            cartesian[target].0[0] - first[0],
                            cartesian[target].0[1] - first[1],
                        ];
                        let lift = cartesian[target].1 - flip * cartesian[0].1;
                        let maps = (0..self.sites.len()).all(|from| {
                            let moved = rotate(cartesian[from].0);
                            let z = flip * cartesian[from].1 + lift;
                            (0..self.sites.len()).any(|to| {
                                let d = fractional([
                                    moved[0] + shift[0] - cartesian[to].0[0],
                                    moved[1] + shift[1] - cartesian[to].0[1],
                                ]);
                                let dz = (z - cartesian[to].1) / self.height;
                                self.sites[to].0 == self.sites[from].0
                                    && whole(d[0])
                                    && whole(d[1])
                                    && if stacked { whole(dz) } else { dz.abs() < 1e-9 }
                            })
                        });
                        if maps {
                            found.push(matrix);
                        }
                    }
                }
            }
        }
        found
    }

    fn job(&self, periodic: [bool; 3], divisions: [u32; 3], centering: &str) -> Value {
        let mut v = slab(&self.poscar(), divisions, centering);
        v["cell"]["periodic"] = json!(periodic);
        let charges: Vec<f64> = (0..self.sites.len())
            .map(|site| if site % 2 == 0 { 1. } else { -1. })
            .collect();
        v["cell"]["charges_e"] = json!(charges);
        v
    }
}

/// Images of an `n x n x 1` Gamma-centred mesh point under integer matrices
/// acting on the two in-plane reciprocal coordinates.
fn layer_images(n: i64, operations: &[[[i64; 2]; 2]], address: usize) -> Vec<usize> {
    let address = i64::try_from(address).unwrap();
    let k = [address / n, address % n];
    operations
        .iter()
        .map(|w| {
            let image = w.map(|row| (row[0] * k[0] + row[1] * k[1]).rem_euclid(n));
            usize::try_from(image[0] * n + image[1]).unwrap()
        })
        .collect()
}

fn sorted_multiplicities(k: &qemicore_common::schema::cell::CellKmeshResult) -> Vec<u64> {
    let mut multiplicities: Vec<u64> = k.points.iter().map(|p| p.multiplicity).collect();
    multiplicities.sort_unstable();
    multiplicities
}

fn limits() -> SearchLimits {
    SearchLimits {
        vector_trials: 1_000_000,
        rotation_trials: 1_000_000,
        site_tests: 100_000,
    }
}

#[test]
fn fcc_gamma_meshes_reach_the_special_point_counts_through_an_ordinary_job() {
    let mut ordinary = document();
    ordinary["mol"]["geom"] = json!(ROCK_SALT);
    let ordinary = run(&ordinary);
    // Irreducible points of the Gamma-centred fcc mesh: 3, 8 and 29.
    for (n, expected) in [(2_u32, 3_usize), (4, 8), (8, 29)] {
        let ctx = Ctx::new();
        let result = execute(&ctx, &spec(&rock_salt([n; 3], "gamma"))).unwrap();
        let k = diagnostic(&result);
        assert_eq!(k.points.len(), expected, "n = {n}");
        assert_eq!(k.operations, 48);
        assert_eq!(k.full_points, u64::from(n).pow(3));
        assert_eq!(k.method, periodic::KMESH_METHOD);
        assert_eq!(k.mesh_schema, periodic::KMESH_SCHEMA);
        let reference = labels(unsigned(k.full_points), |a| fcc_images(i64::from(n), a));
        assert_eq!(k.full_to_irreducible.as_deref(), Some(reference.as_slice()));
        let multiplicities: Vec<u64> = k.points.iter().map(|p| p.multiplicity).collect();
        assert_eq!(multiplicities, sizes(&reference));
        assert_eq!(multiplicities.iter().sum::<u64>(), k.full_points);
        let weight: f64 = k.points.iter().map(|p| p.weight).sum();
        assert!((weight - 1.).abs() < 1e-12, "{weight}");
        for point in &k.points {
            assert_eq!(
                point.weight.to_bits(),
                (point.multiplicity as f64 / k.full_points as f64).to_bits()
            );
            assert!(point.fractional.iter().all(|x| (0. ..1.).contains(x)));
        }
        // The first representative of each orbit is its lowest grid address.
        for (index, point) in k.points.iter().enumerate() {
            let address = reference.iter().position(|&l| l == index as u64).unwrap();
            let n = n as usize;
            let grid = [address / (n * n), address / n % n, address % n];
            for (fractional, index) in point.fractional.iter().zip(grid) {
                assert_eq!(fractional.to_bits(), (index as f64 / n as f64).to_bits());
            }
        }
        // The calculation is the same job without the mesh.
        let cell = result.cell.as_ref().unwrap();
        assert_eq!(cell.ewald, ordinary.cell.as_ref().unwrap().ewald);
        assert_eq!(cell.sites, ordinary.cell.as_ref().unwrap().sites);
        assert_eq!(k.input_crystal_hash, cell.crystal_hash);
        assert_eq!(
            result.energy.total.to_bits(),
            ordinary.energy.total.to_bits()
        );
        assert_eq!(result.unc, ordinary.unc);
        assert_eq!(result.warnings, ordinary.warnings);
        assert_eq!(ctx.memory().used(), 0);
    }
    // Gamma, the three X points and the four L points.
    let result = run(&rock_salt([2; 3], "gamma"));
    let mut orbits: Vec<u64> = diagnostic(&result)
        .points
        .iter()
        .map(|p| p.multiplicity)
        .collect();
    orbits.sort_unstable();
    assert_eq!(orbits, [1, 3, 4]);
    // An odd Monkhorst-Pack mesh is the Gamma-centred point set, and the same
    // job: one run id, one cache key and one mesh document.
    let gamma = run(&rock_salt([3; 3], "gamma"));
    let odd = run(&rock_salt([3; 3], "monkhorst_pack"));
    assert_eq!(diagnostic(&gamma).points, diagnostic(&odd).points);
    assert_eq!(
        diagnostic(&gamma).full_to_irreducible.as_deref(),
        Some(labels(27, |a| fcc_images(3, a)).as_slice())
    );
    assert_eq!(diagnostic(&gamma).mesh_hash, diagnostic(&odd).mesh_hash);
    assert_eq!(gamma.run.id, odd.run.id);
    assert_eq!(gamma.cell, odd.cell);
    assert_eq!(
        CacheKey::of(&spec(&rock_salt([3; 3], "gamma"))).unwrap(),
        CacheKey::of(&spec(&rock_salt([3; 3], "monkhorst_pack"))).unwrap()
    );
}

fn spelled(divisions: [u32; 3], centering: &str, half_shift: [bool; 3]) -> Value {
    let mut v = document();
    v["mol"]["geom"] = json!(TRICLINIC);
    v["cell"]["kmesh"] = mesh(divisions, centering);
    v["cell"]["kmesh"]["half_shift"] = json!(half_shift);
    v
}

#[test]
fn equivalent_centering_and_shift_spellings_resolve_to_one_identity() {
    // The reference for "the same mesh" is the point list the native builder
    // returns for each spelling as written, which never passes through job
    // resolution. Two spellings share a job identity exactly when those lists
    // are equal, for every centering and shift of an all-odd, an all-even and a
    // mixed mesh.
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, TRICLINIC, [true; 3]).unwrap();
    let shifts: Vec<[bool; 3]> = (0..8)
        .map(|bits| std::array::from_fn(|axis| bits >> axis & 1 == 1))
        .collect();
    for divisions in [[3_u32, 3, 3], [2, 4, 2], [4, 3, 2]] {
        let mut spellings = Vec::new();
        for (name, centering) in [
            ("gamma", Centering::Gamma),
            ("monkhorst_pack", Centering::MonkhorstPack),
        ] {
            for &half_shift in &shifts {
                let native = kpoints::build(
                    &ctx,
                    &crystal,
                    MeshSpec {
                        divisions,
                        centering,
                        half_shift,
                    },
                    &[],
                    false,
                    Length::bohr(1e-7),
                )
                .unwrap();
                let points: Vec<[u64; 3]> = native
                    .points()
                    .iter()
                    .map(|p| p.fractional.map(f64::to_bits))
                    .collect();
                assert_eq!(points.len(), divisions.iter().product::<u32>() as usize);
                let s = spec(&spelled(divisions, name, half_shift));
                let resolved = settings::canonical_spec(&s).unwrap();
                spellings.push((points, CacheKey::of(&s).unwrap(), resolved, s));
            }
        }
        let mut classes = 0;
        for (index, (points, key, resolved, _)) in spellings.iter().enumerate() {
            for (other_points, other_key, other_resolved, _) in &spellings {
                assert_eq!(
                    points == other_points,
                    key == other_key,
                    "{divisions:?} {index}"
                );
                assert_eq!(points == other_points, resolved == other_resolved);
            }
            // The resolved request is itself one of the spellings of this mesh,
            // and resolving it again changes nothing.
            let (resolved_points, _, _, _) = spellings
                .iter()
                .find(|(_, _, _, written)| written == resolved)
                .unwrap();
            assert_eq!(resolved_points, points);
            assert_eq!(&settings::canonical_spec(resolved).unwrap(), resolved);
            classes += usize::from(
                spellings[..index]
                    .iter()
                    .all(|(earlier, _, _, _)| earlier != points),
            );
        }
        // Eight distinct offsets, each written twice.
        assert_eq!(classes, 8, "{divisions:?}");
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn equivalent_spellings_run_as_one_job_reported_under_the_resolved_spelling() {
    // The spelling kept for each kind of mesh.
    let (gamma, pack) = (KmeshCentering::Gamma, KmeshCentering::MonkhorstPack);
    for (divisions, centering, half_shift, kept, kept_shift) in [
        (
            [3_u32, 3, 3],
            "monkhorst_pack",
            [false; 3],
            gamma,
            [false; 3],
        ),
        ([2, 4, 2], "monkhorst_pack", [true; 3], gamma, [false; 3]),
        ([2, 4, 2], "gamma", [true; 3], pack, [false; 3]),
        ([4, 3, 2], "gamma", [true, false, true], pack, [false; 3]),
        (
            [4, 3, 2],
            "monkhorst_pack",
            [false, true, true],
            gamma,
            [true, true, false],
        ),
    ] {
        let resolved = settings::canonical_spec(&spec(&spelled(divisions, centering, half_shift)))
            .unwrap()
            .cell
            .unwrap()
            .kmesh
            .unwrap();
        assert_eq!(resolved.centering, kept, "{divisions:?} {centering}");
        assert_eq!(resolved.half_shift, kept_shift);
    }
    // Through the run: both spellings give the documents of one job, reported
    // under the resolved spelling, and the points are those the native builder
    // returns for the spelling that was written.
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, TRICLINIC, [true; 3]).unwrap();
    let first = run(&spelled([4, 3, 2], "gamma", [true, false, true]));
    let second = run(&spelled([4, 3, 2], "monkhorst_pack", [false; 3]));
    assert_eq!(first.run.id, second.run.id);
    assert_eq!(first.cell, second.cell);
    let k = diagnostic(&first);
    assert_eq!(k.settings.centering, pack);
    assert_eq!(k.settings.half_shift, [false; 3]);
    let native = kpoints::build(
        &ctx,
        &crystal,
        MeshSpec {
            divisions: [4, 3, 2],
            centering: Centering::Gamma,
            half_shift: [true, false, true],
        },
        &[],
        false,
        Length::bohr(1e-7),
    )
    .unwrap();
    assert_eq!(k.points.len(), 24);
    for (point, reference) in k.points.iter().zip(native.points()) {
        assert_eq!(
            point.fractional.map(f64::to_bits),
            reference.fractional.map(f64::to_bits)
        );
    }
    // A different offset is a different job.
    let other = run(&spelled([4, 3, 2], "gamma", [false; 3]));
    assert_ne!(other.run.id, first.run.id);
    assert_ne!(diagnostic(&other).mesh_hash, k.mesh_hash);
    drop(native);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn job_mesh_identity_is_the_native_detected_mesh_document() {
    let example =
        JobSpec::from_toml(include_str!("../../../../doc/examples/periodic-kmesh.toml")).unwrap();
    let ctx = Ctx::new();
    let result = execute(&ctx, &example).unwrap();
    let k = diagnostic(&result);
    assert_eq!(k.points.len(), 8);
    assert_eq!(k.full_points, 64);
    let crystal = poscar::parse(&ctx, &example.mol.geom, [true; 3]).unwrap();
    let native = kpoints::build_detected(
        &ctx,
        &crystal,
        MeshSpec {
            divisions: [4; 3],
            centering: Centering::Gamma,
            half_shift: [false; 3],
        },
        false,
        Length::bohr(1e-7),
        limits(),
    )
    .unwrap();
    assert_eq!(k.mesh_hash, native.content_hash(&ctx).unwrap().to_string());
    let document: Value = serde_json::from_str(&native.to_json(&ctx).unwrap()).unwrap();
    assert_eq!(document["schema"], periodic::KMESH_SCHEMA);
    assert_eq!(document["crystal_hash"], json!(k.input_crystal_hash));
    assert_eq!(
        document["operations"].as_array().unwrap().len() as u64,
        k.operations
    );
    assert_eq!(document["points"], serde_json::to_value(&k.points).unwrap());
    assert_eq!(
        document["full_to_irreducible"],
        json!(k.full_to_irreducible.as_ref().unwrap())
    );
    let detection =
        qemicore_pbc::spacegroup::detect(&ctx, &crystal, Length::bohr(1e-7), limits()).unwrap();
    assert_eq!(k.work.vector_trials, detection.vector_trials());
    assert_eq!(k.work.rotation_trials, detection.rotation_trials());
    assert_eq!(k.work.site_tests, detection.site_tests());
    drop(native);
    assert_eq!(ctx.memory().used(), 0);
    // Plan and run share the identity, and planning leaves the search to the run.
    let p = plan(&example, 1 << 28).unwrap();
    assert_eq!(p.run_id, result.run.id);
    assert_eq!(p.plan, result.plan);
}

#[test]
fn even_monkhorst_pack_on_the_fcc_primitive_cell_is_refused_as_incompatible() {
    for n in [2_u32, 4, 8] {
        let s = spec(&rock_salt([n; 3], "monkhorst_pack"));
        let ctx = Ctx::new();
        let result = execute(&ctx, &s).unwrap();
        assert_eq!(result.status, Status::Fail, "n = {n}");
        let error = result.error.as_ref().unwrap();
        assert_eq!(error.code(), "INVALID_INPUT");
        let text = error.to_string();
        assert!(text.contains("kmesh.symmetry"), "{text}");
        assert!(
            text.contains("a supplied symmetry does not preserve this grid/shift"),
            "{text}"
        );
        // No partial mesh, no energy, and the failure is never cached.
        let cell = result.cell.as_ref().unwrap();
        assert!(cell.kmesh.is_none());
        assert!(cell.ewald.is_none());
        assert_eq!(ctx.memory().used(), 0);
        let mut store = SqliteStore::in_memory().unwrap();
        let failed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap_err();
        assert_eq!(failed.to_string(), text);
        assert!(store.lookup(&CacheKey::of(&s).unwrap()).unwrap().is_none());
        // Planning builds the mesh under the identity only; the search that
        // finds the incompatible rotations belongs to the run.
        plan(&s, 1 << 28).unwrap();
    }
    // The same request is compatible once the half step is shifted back.
    let mut v = rock_salt([4; 3], "monkhorst_pack");
    v["cell"]["kmesh"]["half_shift"] = json!([true, true, true]);
    let shifted = run(&v);
    assert_eq!(
        diagnostic(&shifted).points,
        diagnostic(&run(&rock_salt([4; 3], "gamma"))).points
    );
}

#[test]
fn time_reversal_reduces_only_when_asserted() {
    // Identity is the only structural operation, so k -> -k is the whole
    // reduction: of the 24 points of a 4 x 3 x 2 Gamma-centred mesh the four
    // with every component 0 or 1/2 are their own images and the rest pair up.
    let mut v = document();
    v["mol"]["geom"] = json!(TRICLINIC);
    v["cell"]["kmesh"] = mesh([4, 3, 2], "gamma");
    let plain = run(&v);
    let k = diagnostic(&plain);
    assert_eq!(k.operations, 1);
    assert_eq!(k.points.len(), 24);
    assert!(k.points.iter().all(|p| p.multiplicity == 1));
    assert_eq!(
        k.full_to_irreducible.as_deref(),
        Some((0..24).collect::<Vec<u64>>().as_slice())
    );
    v["cell"]["kmesh"]["time_reversal"] = json!(true);
    let reversed = run(&v);
    let r = diagnostic(&reversed);
    assert_eq!(r.operations, 1);
    assert_eq!(r.points.len(), 14);
    let inverse = |address: usize| {
        let (i, j, l) = (address / 6, address / 2 % 3, address % 2);
        vec![((4 - i) % 4 * 3 + (3 - j) % 3) * 2 + (2 - l) % 2]
    };
    assert_eq!(
        r.full_to_irreducible.as_deref(),
        Some(labels(24, inverse).as_slice())
    );
    assert_eq!(r.points.iter().filter(|p| p.multiplicity == 1).count(), 4);
    assert_ne!(k.mesh_hash, r.mesh_hash);
    assert_eq!(
        plain.energy.total.to_bits(),
        reversed.energy.total.to_bits()
    );
}

#[test]
fn mesh_controls_are_identity_and_absence_leaves_every_legacy_identity_unchanged() {
    let ordinary = spec(&document());
    assert!(!ordinary.to_json().unwrap().contains("kmesh"));
    assert!(!ordinary.to_toml().unwrap().contains("kmesh"));
    let mut absent = document();
    absent["cell"]["kmesh"] = Value::Null;
    assert_eq!(
        CacheKey::of(&ordinary).unwrap(),
        CacheKey::of(&spec(&absent)).unwrap()
    );
    assert_eq!(
        ordinary.content_hash().unwrap(),
        spec(&absent).content_hash().unwrap()
    );
    // Run ids of two jobs without the block as a build that predates
    // `cell.kmesh` reports them: the schema addition moved neither.
    assert_eq!(plan(&ordinary, 1 << 28).unwrap().run_id, "dd4d4fbb");
    let mut salt = document();
    salt["mol"]["geom"] = json!(ROCK_SALT);
    assert_eq!(plan(&spec(&salt), 1 << 28).unwrap().run_id, "f6caaf76");
    // The documented example, block included.
    let example =
        JobSpec::from_toml(include_str!("../../../../doc/examples/periodic-kmesh.toml")).unwrap();
    assert_eq!(plan(&example, 1 << 28).unwrap().run_id, "4013723c");
    // A result without the block serializes without it as well.
    assert!(!run(&document()).to_json().unwrap().contains("kmesh"));
    let mut v = document();
    v["cell"]["kmesh"] = mesh([4; 3], "gamma");
    let s = spec(&v);
    let key = CacheKey::of(&s).unwrap();
    assert_ne!(key, CacheKey::of(&ordinary).unwrap());
    assert_ne!(
        plan(&s, 1 << 28).unwrap().run_id,
        plan(&ordinary, 1 << 28).unwrap().run_id
    );
    // The default half shift is no shift, written or not.
    v["cell"]["kmesh"]["half_shift"] = json!([false, false, false]);
    assert_eq!(key, CacheKey::of(&spec(&v)).unwrap());
    for (field, value) in [
        ("divisions", json!([4, 4, 2])),
        ("centering", json!("monkhorst_pack")),
        ("half_shift", json!([true, false, false])),
        ("time_reversal", json!(true)),
        ("tolerance_bohr", json!(2e-7)),
        ("max_vector_trials", json!(2_000_000)),
        ("max_rotation_trials", json!(2_000_000)),
        ("max_site_tests", json!(200_000)),
    ] {
        let mut changed = serde_json::to_value(&s).unwrap();
        changed["cell"]["kmesh"][field] = value;
        assert_ne!(key, CacheKey::of(&spec(&changed)).unwrap(), "{field}");
    }
    // Strict input: every control but the half shift is required.
    for field in [
        "divisions",
        "centering",
        "time_reversal",
        "tolerance_bohr",
        "max_vector_trials",
        "max_rotation_trials",
        "max_site_tests",
    ] {
        let mut missing = v.clone();
        missing["cell"]["kmesh"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(JobSpec::from_json(&missing.to_string()).is_err(), "{field}");
    }
    let mut typo = v.clone();
    typo["cell"]["kmesh"]["typo"] = json!(1);
    assert!(JobSpec::from_json(&typo.to_string()).is_err());
    let mut centering = v;
    centering["cell"]["kmesh"]["centering"] = json!("automatic");
    assert!(JobSpec::from_json(&centering.to_string()).is_err());
}

#[test]
fn mesh_results_round_trip_containers_and_store_the_map_only_up_to_the_cap() {
    let mut v = rock_salt([4; 3], "gamma");
    v["cell"]["kmesh"]["half_shift"] = json!([false, false, false]);
    let s = spec(&v);
    assert_eq!(s, JobSpec::from_json(&s.to_json().unwrap()).unwrap());
    let toml = s.to_toml().unwrap();
    assert!(toml.contains("[cell.kmesh]"));
    assert_eq!(s, JobSpec::from_toml(&toml).unwrap());
    let mut db = Campaign::in_memory().unwrap();
    let id = db.add(&s).unwrap();
    assert_eq!(db.get(id).unwrap().unwrap().spec, s);
    db.claim(id).unwrap();
    let result = execute(&Ctx::new(), &s).unwrap();
    db.finish(id, &result).unwrap();
    assert_eq!(db.result(id).unwrap().unwrap().cell, result.cell);
    assert_eq!(
        CalcResult::from_json(&result.to_json().unwrap())
            .unwrap()
            .cell,
        result.cell
    );
    // Results accept additive fields; the strict surface is the request.
    let mut value = serde_json::to_value(&result).unwrap();
    value["cell"]["kmesh"]["future_field"] = json!(true);
    value["cell"]["kmesh"]["settings"]["future_field"] = json!(true);
    value["cell"]["kmesh"]["points"][0]["future_field"] = json!(true);
    assert_eq!(
        CalcResult::from_json(&value.to_string()).unwrap().cell,
        result.cell
    );

    // 16 cubed is the largest stored map; 17 cubed is covered by the hash alone.
    assert_eq!(periodic::KMESH_FULL_MAP_LIMIT, 4096);
    let at = run(&rock_salt([16; 3], "gamma"));
    let k = diagnostic(&at);
    assert_eq!(k.full_points, 4096);
    assert_eq!(k.full_to_irreducible_limit, 4096);
    let reference = labels(4096, |a| fcc_images(16, a));
    assert_eq!(k.full_to_irreducible.as_deref(), Some(reference.as_slice()));
    assert_eq!(k.points.len(), sizes(&reference).len());
    let above = run(&rock_salt([17; 3], "gamma"));
    let k = diagnostic(&above);
    assert_eq!(k.full_points, 4913);
    assert!(k.full_to_irreducible.is_none());
    assert!(
        !above
            .to_json()
            .unwrap()
            .contains("\"full_to_irreducible\":")
    );
    let reference = sizes(&labels(4913, |a| fcc_images(17, a)));
    assert_eq!(
        k.points.iter().map(|p| p.multiplicity).collect::<Vec<_>>(),
        reference
    );
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, ROCK_SALT, [true; 3]).unwrap();
    let native = kpoints::build_detected(
        &ctx,
        &crystal,
        MeshSpec {
            divisions: [17; 3],
            centering: Centering::Gamma,
            half_shift: [false; 3],
        },
        false,
        Length::bohr(1e-7),
        limits(),
    )
    .unwrap();
    assert_eq!(k.mesh_hash, native.content_hash(&ctx).unwrap().to_string());
    assert_eq!(
        CalcResult::from_json(&above.to_json().unwrap())
            .unwrap()
            .cell,
        above.cell
    );
}

#[test]
fn cached_meshes_are_recomputed_and_altered_documents_are_replaced() {
    let s = spec(&rock_salt([4; 3], "gamma"));
    let fresh = execute(&Ctx::new(), &s).unwrap();
    assert_eq!(fresh.status, Status::Warn);
    let key = CacheKey::of(&s).unwrap();
    let mut store = SqliteStore::in_memory().unwrap();
    for mutation in 0..13 {
        let mut value = serde_json::to_value(&fresh).unwrap();
        let k = &mut value["cell"]["kmesh"];
        match mutation {
            0 => *k = Value::Null,
            1 => k["method"] = json!("old"),
            2 => k["mesh_hash"] = json!("altered"),
            3 => k["points"][1]["multiplicity"] = json!(7),
            4 => k["points"][0]["weight"] = json!(0.5),
            5 => k["points"][1]["fractional"][2] = json!(0.125),
            6 => k["full_to_irreducible"][1] = json!(0),
            7 => {
                k.as_object_mut().unwrap().remove("full_to_irreducible");
            }
            8 => k["operations"] = json!(1),
            9 => k["settings"]["time_reversal"] = json!(true),
            10 => k["work"]["site_tests"] = json!(1),
            11 => k["full_points"] = json!(65),
            _ => k["input_crystal_hash"] = json!("another_cell"),
        }
        store
            .record(&key, &serde_json::from_value(value).unwrap(), None)
            .unwrap();
        let computed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
        assert!(!computed.run.cached, "mutation {mutation}");
        assert_eq!(computed.cell, fresh.cell);
    }
    let ctx = Ctx::new();
    let hit = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
    assert!(hit.run.cached);
    assert_eq!(hit.cell, fresh.cell);
    assert_eq!(ctx.memory().used(), 0);
    // A stored result of the same cell without a mesh never answers the request.
    let mut ordinary = serde_json::to_value(&s).unwrap();
    ordinary["cell"].as_object_mut().unwrap().remove("kmesh");
    let ordinary = spec(&ordinary);
    let mut other = SqliteStore::in_memory().unwrap();
    execute_cached(&Ctx::new(), &ordinary, Some(&mut other)).unwrap();
    assert!(other.lookup(&key).unwrap().is_none());
}

#[test]
fn mesh_admission_ceiling_admits_the_job_and_obeys_memory_and_cancellation() {
    let mut ordinary = document();
    ordinary["mol"]["geom"] = json!(ROCK_SALT);
    let base = plan(&spec(&ordinary), 1 << 28)
        .unwrap()
        .memory
        .required_bytes;
    for divisions in [[4_u32; 3], [16; 3]] {
        let s = spec(&rock_salt(divisions, "gamma"));
        let p = plan(&s, 1 << 28).unwrap();
        let points = u64::from(divisions[0]).pow(3);
        // The search ceiling and the native per-point reservations are admitted.
        assert!(p.memory.required_bytes > base + 64_000_000 + points * 2176);
        let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
        let mut store = SqliteStore::in_memory().unwrap();
        let result = execute_cached(&ctx, &s, Some(&mut store)).unwrap();
        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
        assert_eq!(p.run_id, result.run.id);
        assert!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap()
                .run
                .cached
        );
        assert_eq!(ctx.memory().used(), 0);
        let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
        assert_eq!(
            execute_cached(&low, &s, Some(&mut store))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(execute(&low, &s).unwrap_err().code(), "MEM_EXCEEDED");
        assert!(plan(&s, p.memory.required_bytes - 1).is_err());
        assert_eq!(low.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            execute_cached(&ctx, &s, Some(&mut store))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(execute(&ctx, &s).unwrap_err().code(), "CANCELLED");
    }
    // The largest admitted mesh plans under a ceiling that funds it and is an
    // admission failure, not a silent truncation, under one that does not.
    assert_eq!(periodic::KMESH_MAX_FULL_POINTS, 262_144);
    let largest = spec(&rock_salt([64; 3], "gamma"));
    settings::canonical_spec(&largest).unwrap();
    assert_eq!(plan(&largest, 1 << 28).unwrap_err().code(), "MEM_EXCEEDED");
    let funded = plan(&largest, 1 << 31).unwrap();
    assert!(funded.memory.required_bytes > 262_144 * 2176);
}

#[test]
fn malformed_oversized_or_exhausted_mesh_requests_refuse_without_a_partial_mesh() {
    let refused = |v: &Value, field: &str, message: &str| {
        let s = spec(v);
        let resolved = settings::canonical_spec(&s).unwrap_err();
        assert_eq!(resolved.code(), "INVALID_INPUT", "{resolved}");
        let text = resolved.to_string();
        assert!(text.contains(field), "{text}");
        assert!(text.contains(message), "{text}");
        // Resolution refuses before admission, so the named refusal is what the
        // caller sees from every entry point, whatever the mesh would have cost.
        assert_eq!(plan(&s, 1 << 28).unwrap_err().to_string(), text);
        assert_eq!(execute(&Ctx::new(), &s).unwrap_err().to_string(), text);
        let mut store = SqliteStore::in_memory().unwrap();
        assert_eq!(
            execute_cached(&Ctx::new(), &s, Some(&mut store))
                .unwrap_err()
                .to_string(),
            text
        );
        assert!(CacheKey::of(&s).is_err());
    };
    for divisions in [[65, 64, 64], [1_000_000; 3], [u32::MAX; 3], [0, 4, 4]] {
        refused(
            &rock_salt(divisions, "gamma"),
            "cell.kmesh.divisions",
            "limited to 262144 points",
        );
    }
    for (field, value) in [
        ("tolerance_bohr", json!(0.)),
        ("tolerance_bohr", json!(-1.)),
        ("max_vector_trials", json!(0)),
        ("max_rotation_trials", json!(0)),
        ("max_site_tests", json!(0)),
    ] {
        let mut v = rock_salt([4; 3], "gamma");
        v["cell"]["kmesh"][field] = value;
        refused(&v, "cell.kmesh", "positive finite tolerance");
    }
    // A tolerance that cannot resolve unique periodic images is a native
    // geometry refusal: planning reports it and the run fails without a mesh.
    let mut coarse = rock_salt([4; 3], "gamma");
    coarse["cell"]["kmesh"]["tolerance_bohr"] = json!(100.);
    assert!(plan(&spec(&coarse), 1 << 28).is_err());
    let result = run(&coarse);
    assert_eq!(result.status, Status::Fail);
    assert!(result.cell.unwrap().kmesh.is_none());
    for field in ["max_vector_trials", "max_rotation_trials", "max_site_tests"] {
        let mut v = rock_salt([4; 3], "gamma");
        v["cell"]["kmesh"][field] = json!(1);
        let s = spec(&v);
        // Planning is structural admission, not a completed symmetry search.
        plan(&s, 1 << 28).unwrap();
        let ctx = Ctx::new();
        let result = execute(&ctx, &s).unwrap();
        assert_eq!(result.status, Status::Fail, "{field}");
        assert_eq!(result.error.as_ref().unwrap().code(), "UNSUPPORTED");
        let cell = result.cell.unwrap();
        assert!(cell.kmesh.is_none());
        assert!(cell.ewald.is_none());
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut overflow = rock_salt([4; 3], "gamma");
    overflow["cell"]["kmesh"]["max_vector_trials"] = json!(u64::MAX);
    assert!(plan(&spec(&overflow), 1 << 28).is_err());
}

#[test]
fn each_search_ceiling_bounds_the_native_limit_it_names() {
    let example =
        JobSpec::from_toml(include_str!("../../../../doc/examples/periodic-kmesh.toml")).unwrap();
    let complete = execute(&Ctx::new(), &example).unwrap();
    let work = diagnostic(&complete).work.clone();
    let counts = [work.vector_trials, work.rotation_trials, work.site_tests];
    assert!(counts.iter().all(|&count| count > 1), "{counts:?}");
    let bounded = |ceilings: [u64; 3]| {
        let mut s = example.clone();
        let k = s.cell.as_mut().unwrap().kmesh.as_mut().unwrap();
        k.max_vector_trials = ceilings[0];
        k.max_rotation_trials = ceilings[1];
        k.max_site_tests = ceilings[2];
        s
    };
    // Ceilings equal to the work of the completed search admit the same mesh.
    let exact = execute(&Ctx::new(), &bounded(counts)).unwrap();
    let k = diagnostic(&exact);
    assert_eq!(k.work, work);
    assert_eq!(k.points, diagnostic(&complete).points);
    assert_eq!(k.mesh_hash, diagnostic(&complete).mesh_hash);
    assert_ne!(exact.run.id, complete.run.id);
    // One short on a single control exhausts exactly the limit of that name,
    // with the refusal the native search gives for the same single limit.
    let ctx = Ctx::new();
    let crystal = poscar::parse(&ctx, &example.mol.geom, [true; 3]).unwrap();
    for (control, limit) in [
        "vector trial limit exceeded",
        "rotation trial limit exceeded",
        "site-test limit exceeded",
    ]
    .into_iter()
    .enumerate()
    {
        let mut ceilings = counts;
        ceilings[control] -= 1;
        let result = execute(&Ctx::new(), &bounded(ceilings)).unwrap();
        assert_eq!(result.status, Status::Fail, "{limit}");
        let error = result.error.as_ref().unwrap();
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(text.contains(limit), "{text}");
        let native = qemicore_pbc::spacegroup::detect(
            &ctx,
            &crystal,
            Length::bohr(1e-7),
            SearchLimits {
                vector_trials: ceilings[0],
                rotation_trials: ceilings[1],
                site_tests: ceilings[2],
            },
        )
        .unwrap_err();
        assert_eq!(text, native.to_string());
        let cell = result.cell.unwrap();
        assert!(cell.kmesh.is_none());
        assert!(cell.ewald.is_none());
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mesh_refusals_precede_the_searches_of_the_other_diagnostics() {
    let symmetry = json!({"tolerance_bohr":1e-7,"primitive":false,
        "max_vector_trials":1_000_000,"max_rotation_trials":1_000_000,"max_site_tests":100_000});
    // A mesh tolerance that cannot resolve unique periodic images is the
    // refusal planning reports, and the run reports it before the detector of
    // `cell.symmetry` has produced anything.
    let mut v = rock_salt([4; 3], "gamma");
    v["cell"]["symmetry"] = symmetry;
    let searched = run(&v);
    assert_eq!(searched.status, Status::Warn, "{:?}", searched.error);
    assert!(searched.cell.as_ref().unwrap().symmetry.is_some());
    v["cell"]["kmesh"]["tolerance_bohr"] = json!(100.);
    let s = spec(&v);
    let planned = plan(&s, 1 << 28).unwrap_err();
    assert_eq!(planned.code(), "INVALID_INPUT");
    let ctx = Ctx::new();
    let result = execute(&ctx, &s).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(
        result.error.as_ref().unwrap().to_string(),
        planned.to_string()
    );
    let cell = result.cell.as_ref().unwrap();
    assert!(cell.symmetry.is_none());
    assert!(cell.kmesh.is_none());
    assert!(cell.ewald.is_none());
    assert_eq!(ctx.memory().used(), 0);
    let mut store = SqliteStore::in_memory().unwrap();
    assert_eq!(
        execute_cached(&Ctx::new(), &s, Some(&mut store))
            .unwrap_err()
            .to_string(),
        planned.to_string()
    );

    // A search the mesh ceiling exhausts fails before the automatic history is
    // computed: the failed result carries none.
    let automatic = JobSpec::from_toml(include_str!(
        "../../../../doc/examples/automatic-symmetry.toml"
    ))
    .unwrap();
    let mut exhausted = automatic.clone();
    let mut controls = mesh([4, 3, 2], "gamma");
    controls["max_site_tests"] = json!(1);
    exhausted.cell.as_mut().unwrap().kmesh = Some(serde_json::from_value(controls).unwrap());
    let ctx = Ctx::new();
    let result = execute(&ctx, &exhausted).unwrap();
    assert_eq!(result.status, Status::Fail);
    let text = result.error.as_ref().unwrap().to_string();
    assert!(text.contains("site-test limit exceeded"), "{text}");
    let cell = result.cell.as_ref().unwrap();
    assert!(cell.automatic_symmetry.is_none());
    assert!(cell.kmesh.is_none());
    assert!(result.warnings.is_empty());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mesh_documents_are_thread_identical() {
    let outputs: Vec<_> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    [
                        rock_salt([8; 3], "gamma"),
                        slab(&flat_sheet(), [8, 8, 1], "monkhorst_pack"),
                    ]
                    .map(|v| {
                        let result = run(&v);
                        assert_eq!(result.status, Status::Warn, "{:?}", result.error);
                        serde_json::to_string(&result.cell).unwrap()
                    })
                })
        })
        .collect();
    assert!(outputs.windows(2).all(|p| p[0] == p[1]));
}

#[test]
fn flat_slab_meshes_reduce_by_the_layer_group_along_the_periodic_axes_only() {
    let mut ordinary = slab(&flat_sheet(), [1; 3], "gamma");
    ordinary["cell"].as_object_mut().unwrap().remove("kmesh");
    let ordinary = run(&ordinary);
    assert_eq!(ordinary.status, Status::Warn, "{:?}", ordinary.error);
    // Square lattice under 4mm: (n/2 + 1)(n/2 + 2)/2 points of an even
    // Gamma-centred mesh lie in the wedge 0 <= i <= j <= n/2, and
    // (n/2)(n/2 + 1)/2 of an even Monkhorst-Pack mesh in 0 < i <= j < n/2.
    for (n, centering, offset, expected) in [
        (2_u32, "gamma", 0, 3_usize),
        (4, "gamma", 0, 6),
        (8, "gamma", 0, 15),
        (3, "gamma", 0, 3),
        (2, "monkhorst_pack", 1, 1),
        (4, "monkhorst_pack", 1, 3),
        (8, "monkhorst_pack", 1, 10),
        (3, "monkhorst_pack", 0, 3),
    ] {
        let ctx = Ctx::new();
        let s = spec(&slab(&flat_sheet(), [n, n, 1], centering));
        let result = execute(&ctx, &s).unwrap();
        let k = diagnostic(&result);
        assert_eq!(k.points.len(), expected, "{n} {centering}");
        // Eight in-plane operations, each with and without the mirror through
        // the sheet, which leaves every in-plane wave vector where it is.
        assert_eq!(k.operations, 16);
        assert_eq!(k.full_points, u64::from(n * n));
        let reference = labels((n * n) as usize, |a| square_images(i64::from(n), offset, a));
        assert_eq!(k.full_to_irreducible.as_deref(), Some(reference.as_slice()));
        assert_eq!(
            k.points.iter().map(|p| p.multiplicity).collect::<Vec<_>>(),
            sizes(&reference)
        );
        // Nothing is sampled along the open vector.
        assert!(
            k.points
                .iter()
                .all(|p| p.fractional[2].to_bits() == 0.0_f64.to_bits())
        );
        let cell = result.cell.as_ref().unwrap();
        assert_eq!(cell.periodic, [true, true, false]);
        assert_eq!(cell.ewald, ordinary.cell.as_ref().unwrap().ewald);
        assert_eq!(cell.ewald.as_ref().unwrap().boundary, "2d_vacuum");
        assert_eq!(
            result.energy.total.to_bits(),
            ordinary.energy.total.to_bits()
        );
        assert_eq!(ctx.memory().used(), 0);
        let p = plan(&s, 1 << 28).unwrap();
        assert_eq!(p.run_id, result.run.id);
        assert_eq!(p.plan, result.plan);
    }
    // The same sheet with the open vector listed second: the mesh follows the
    // periodic flags, not a fixed axis.
    let reordered = "sheet\n1\n2 0 0\n0 0 9\n0 -2 0\nNa Cl\n1 1\nDirect\n0 .5 0\n.5 .5 .5\n";
    let mut v = slab(reordered, [4, 1, 4], "gamma");
    v["cell"]["periodic"] = json!([true, false, true]);
    let result = run(&v);
    let k = diagnostic(&result);
    assert_eq!(k.operations, 16);
    assert_eq!(k.points.len(), 6);
    assert_eq!(
        k.full_to_irreducible.as_deref(),
        Some(labels(16, |a| square_images(4, 0, a)).as_slice())
    );
    assert!(k.points.iter().all(|p| p.fractional[1].to_bits() == 0));
    assert!(
        (result.energy.total - ordinary.energy.total).abs() < 1e-12,
        "{} != {}",
        result.energy.total,
        ordinary.energy.total
    );
    // Cache reuse recomputes the slab mesh like any other.
    let s = spec(&slab(&flat_sheet(), [4, 4, 1], "gamma"));
    let mut store = SqliteStore::in_memory().unwrap();
    let fresh = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    let mut altered = serde_json::to_value(&fresh).unwrap();
    altered["cell"]["kmesh"]["points"][0]["multiplicity"] = json!(2);
    store
        .record(
            &CacheKey::of(&s).unwrap(),
            &serde_json::from_value(altered).unwrap(),
            None,
        )
        .unwrap();
    let computed = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap();
    assert!(!computed.run.cached);
    assert_eq!(computed.cell, fresh.cell);
    assert!(
        execute_cached(&Ctx::new(), &s, Some(&mut store))
            .unwrap()
            .run
            .cached
    );
}

#[test]
fn slab_meshes_follow_the_layer_group_and_not_the_group_of_the_stacked_crystal() {
    // Four atoms on a fourfold helix about the normal of a square cell. Stacked
    // along the normal, the 4_1 screw axis and four twofold axes across it give
    // eight operations, which act on in-plane wave vectors as 4mm. As a slab
    // the screw has no period to close on, and the one twofold axis that
    // survives lies at mid-height along (1,-1,0): it exchanges the first atom
    // with the last and the second with the third, and takes the in-plane wave
    // vector (k1, k2) to (-k2, -k1).
    let helix = Layer {
        a: [[2., 0.], [0., 2.]],
        height: 9.,
        sites: vec![
            ("Na", [0.2, 0., 0.125]),
            ("Na", [0., 0.2, 0.375]),
            ("Na", [0.8, 0., 0.625]),
            ("Na", [0., 0.8, 0.875]),
        ],
    };
    let open = helix.operations(false);
    let stacked = helix.operations(true);
    assert_eq!(open.len(), 2);
    assert_eq!(stacked.len(), 8);

    let slab = run(&helix.job([true, true, false], [4, 4, 1], "gamma"));
    let k = diagnostic(&slab);
    assert_eq!(k.operations, 2);
    assert_eq!(k.points.len(), 10);
    assert_eq!(sorted_multiplicities(k), [1, 1, 1, 1, 2, 2, 2, 2, 2, 2]);
    let axis = labels(16, |a| vec![((4 - a % 4) % 4) * 4 + (4 - a / 4) % 4]);
    assert_eq!(k.full_to_irreducible.as_deref(), Some(axis.as_slice()));
    assert_eq!(axis, labels(16, |a| layer_images(4, &open, a)));
    let cell = slab.cell.as_ref().unwrap();
    assert_eq!(cell.periodic, [true, true, false]);
    assert_eq!(cell.ewald.as_ref().unwrap().boundary, "2d_vacuum");

    // The same cell and mesh with the normal declared periodic.
    let bulk = run(&helix.job([true; 3], [4, 4, 1], "gamma"));
    let k = diagnostic(&bulk);
    assert_eq!(k.operations, 8);
    assert_eq!(k.points.len(), 6);
    let wedge = labels(16, |a| square_images(4, 0, a));
    assert_eq!(k.full_to_irreducible.as_deref(), Some(wedge.as_slice()));
    assert_eq!(wedge, labels(16, |a| layer_images(4, &stacked, a)));
    assert_eq!(
        bulk.cell.as_ref().unwrap().ewald.as_ref().unwrap().boundary,
        "3d_tin_foil"
    );
    assert_ne!(slab.run.id, bulk.run.id);
}

#[test]
fn hexagonal_sheets_reduce_by_their_own_layer_groups_with_and_without_time_reversal() {
    let sheet = |elements: [&'static str; 2]| Layer {
        a: [[2., 0.], [-1., 3.0_f64.sqrt()]],
        height: 9.,
        sites: vec![
            (elements[0], [1. / 3., 2. / 3., 0.5]),
            (elements[1], [2. / 3., 1. / 3., 0.5]),
        ],
    };
    let check = |layer: &Layer, n: u32, time_reversal: bool, operations: usize| {
        let mut v = layer.job([true, true, false], [n, n, 1], "gamma");
        v["cell"]["kmesh"]["time_reversal"] = json!(time_reversal);
        let result = run(&v);
        let k = diagnostic(&result).clone();
        let mut group = layer.operations(false);
        assert_eq!(group.len(), operations);
        assert_eq!(k.operations, operations as u64);
        if time_reversal {
            group.push([[-1, 0], [0, -1]]);
        }
        let reference = labels((n * n) as usize, |a| layer_images(i64::from(n), &group, a));
        assert_eq!(k.full_to_irreducible.as_deref(), Some(reference.as_slice()));
        assert_eq!(
            k.points.iter().map(|p| p.multiplicity).collect::<Vec<_>>(),
            sizes(&reference)
        );
        assert!(k.points.iter().all(|p| p.fractional[2].to_bits() == 0));
        sorted_multiplicities(&k)
    };
    // Two different elements: the threefold axis and three mirror lines, each
    // with and without the mirror through the sheet. No operation inverts an
    // in-plane wave vector, so asserting time reversal reduces further.
    let boron_nitride = sheet(["B", "N"]);
    assert_eq!(check(&boron_nitride, 3, false, 12), [1, 2, 3, 3]);
    assert_eq!(check(&boron_nitride, 3, true, 12), [1, 2, 6]);
    // Equal elements add the twofold axis: the sixfold group of the honeycomb.
    let honeycomb = sheet(["C", "C"]);
    assert_eq!(check(&honeycomb, 4, false, 24), [1, 3, 6, 6]);
    assert_eq!(check(&honeycomb, 6, false, 24), [1, 2, 3, 6, 6, 6, 12]);
    assert_eq!(check(&honeycomb, 6, true, 24), [1, 2, 3, 6, 6, 6, 12]);

    // An even Monkhorst-Pack mesh is offset by half a step on both axes. An
    // operation with a row of even sum sends such a point onto a whole step,
    // off the mesh; the threefold rotation is one, so both sheets refuse it.
    for layer in [&boron_nitride, &honeycomb] {
        assert!(
            layer
                .operations(false)
                .iter()
                .flatten()
                .any(|row| (row[0] + row[1]).rem_euclid(2) == 0)
        );
        let result = run(&layer.job([true, true, false], [2, 2, 1], "monkhorst_pack"));
        assert_eq!(result.status, Status::Fail);
        let error = result.error.as_ref().unwrap();
        assert_eq!(error.code(), "INVALID_INPUT");
        let text = error.to_string();
        assert!(text.contains("kmesh.symmetry"), "{text}");
        assert!(text.contains("does not preserve this grid/shift"), "{text}");
        assert!(result.cell.unwrap().kmesh.is_none());
    }
}

#[test]
fn tilted_slabs_open_axis_sampling_and_wires_are_refused_by_name() {
    // The sheet of the slab tests has a tilted open vector. The native search
    // finds two of its sixteen operations there, so the mesh is refused rather
    // than reduced by a group that follows a vector no slab quantity depends on.
    let s = spec(&slab(SHEET, [4, 4, 1], "gamma"));
    let planned = plan(&s, 1 << 28).unwrap_err();
    assert_eq!(planned.code(), "INVALID_INPUT");
    let text = planned.to_string();
    assert!(text.contains("cell.kmesh"), "{text}");
    assert!(
        text.contains(periodic::KMESH_SLAB_NEEDS_NORMAL_OPEN_VECTOR),
        "{text}"
    );
    assert!(text.contains("perpendicular to both periodic vectors"));
    let ctx = Ctx::new();
    let result = execute(&ctx, &s).unwrap();
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.error.as_ref().unwrap().to_string(), text);
    let cell = result.cell.as_ref().unwrap();
    assert!(cell.kmesh.is_none());
    assert!(cell.ewald.is_none());
    assert_eq!(ctx.memory().used(), 0);
    let mut store = SqliteStore::in_memory().unwrap();
    assert_eq!(
        execute_cached(&Ctx::new(), &s, Some(&mut store))
            .unwrap_err()
            .to_string(),
        text
    );
    // A tilt far below any geometric meaning is still a tilt; the same sheet
    // without the block runs, and so does the flat one with it.
    let slight = SHEET.replace("0.3 -0.2 9", "1e-9 0 9");
    assert_eq!(
        plan(&spec(&slab(&slight, [4, 4, 1], "gamma")), 1 << 28)
            .unwrap_err()
            .to_string(),
        text
    );
    // Below the stated bound the vector counts as perpendicular, and the search
    // then finds the whole group of the sheet.
    assert_eq!(
        periodic::KMESH_OPEN_VECTOR_RELATIVE_TOLERANCE.to_bits(),
        1e-12_f64.to_bits()
    );
    let negligible = SHEET.replace("0.3 -0.2 9", "1e-13 0 9");
    let admitted = run(&slab(&negligible, [4, 4, 1], "gamma"));
    assert_eq!(diagnostic(&admitted).operations, 16);
    assert_eq!(diagnostic(&admitted).points.len(), 6);
    let mut without = slab(SHEET, [4, 4, 1], "gamma");
    without["cell"].as_object_mut().unwrap().remove("kmesh");
    assert_eq!(run(&without).status, Status::Warn);
    assert_eq!(
        run(&slab(&flat_sheet(), [4, 4, 1], "gamma")).status,
        Status::Warn
    );

    // Requests that need no geometry to refuse are refused during resolution.
    let refused = |v: &Value, field: &str, message: &str| {
        let s = spec(v);
        let planned = plan(&s, 1 << 28).unwrap_err();
        let executed = execute(&Ctx::new(), &s).unwrap_err();
        let mut store = SqliteStore::in_memory().unwrap();
        let cached = execute_cached(&Ctx::new(), &s, Some(&mut store)).unwrap_err();
        for error in [&planned, &executed, &cached] {
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
            assert_eq!(error.to_string(), planned.to_string());
        }
        let text = planned.to_string();
        assert!(text.contains(field), "{text}");
        assert!(text.contains(message), "{text}");
        assert!(CacheKey::of(&s).is_err());
    };
    refused(
        &slab(&flat_sheet(), [4, 4, 2], "gamma"),
        "cell.kmesh.divisions",
        periodic::KMESH_OPEN_AXIS_SAMPLING,
    );
    let mut shifted = slab(&flat_sheet(), [4, 4, 1], "gamma");
    shifted["cell"]["kmesh"]["half_shift"] = json!([false, false, true]);
    refused(
        &shifted,
        "cell.kmesh.divisions",
        periodic::KMESH_OPEN_AXIS_SAMPLING,
    );
    for flags in [[true, false, false], [false, false, true], [false; 3]] {
        let mut v = slab(&flat_sheet(), [1; 3], "gamma");
        v["cell"]["periodic"] = json!(flags);
        refused(&v, "cell.kmesh", periodic::KMESH_NEEDS_PLANE);
    }
    // The slab refusals of the other geometry diagnostics are untouched: a
    // mesh beside them does not open a path around the first refusal.
    let mut both = slab(&flat_sheet(), [4, 4, 1], "gamma");
    both["cell"]["symmetry"] = json!({"tolerance_bohr":1e-7,"primitive":false,
        "max_vector_trials":1_000_000,"max_rotation_trials":1_000_000,"max_site_tests":100_000});
    refused(&both, "cell.symmetry", periodic::DIAGNOSTICS_NEED_BULK);
}

#[test]
fn mesh_coexists_with_the_other_bulk_diagnostics_and_supplied_density_jobs_refuse_it() {
    // Beside the plain detector on the same cell.
    let mut v = rock_salt([4; 3], "gamma");
    let alone = run(&v);
    v["cell"]["symmetry"] = json!({"tolerance_bohr":1e-7,"primitive":false,
        "max_vector_trials":1_000_000,"max_rotation_trials":1_000_000,"max_site_tests":100_000});
    let s = spec(&v);
    let p = plan(&s, 1 << 28).unwrap();
    let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
    let combined = execute(&ctx, &s).unwrap();
    assert_eq!(combined.status, Status::Warn, "{:?}", combined.error);
    assert_eq!(ctx.memory().used(), 0);
    let cell = combined.cell.as_ref().unwrap();
    assert_eq!(cell.kmesh, alone.cell.as_ref().unwrap().kmesh);
    let symmetry = cell.symmetry.as_ref().unwrap();
    assert_eq!(
        symmetry.operations.len() as u64,
        cell.kmesh.as_ref().unwrap().operations
    );
    assert_eq!(symmetry.point_group.symbol, "m-3m");
    assert_eq!(
        combined.energy.total.to_bits(),
        alone.energy.total.to_bits()
    );

    // Beside the automatic history: each block equals its own job, and the
    // reported ceiling admits the combination.
    let automatic = JobSpec::from_toml(include_str!(
        "../../../../doc/examples/automatic-symmetry.toml"
    ))
    .unwrap();
    let mut with_mesh = automatic.clone();
    with_mesh.cell.as_mut().unwrap().kmesh =
        Some(serde_json::from_value(mesh([4, 3, 2], "gamma")).unwrap());
    let mut only_mesh = with_mesh.clone();
    only_mesh.cell.as_mut().unwrap().automatic_symmetry = None;
    let p = plan(&with_mesh, 1 << 30).unwrap();
    let ctx = Ctx::new().with_memory_limit(p.memory.required_bytes);
    let combined = execute(&ctx, &with_mesh).unwrap();
    assert_eq!(combined.status, Status::Warn, "{:?}", combined.error);
    assert_eq!(ctx.memory().used(), 0);
    let low = Ctx::new().with_memory_limit(p.memory.required_bytes - 1);
    assert_eq!(
        execute(&low, &with_mesh).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    let cell = combined.cell.as_ref().unwrap();
    let reference = execute(&Ctx::new(), &automatic).unwrap();
    assert_eq!(
        cell.automatic_symmetry,
        reference.cell.as_ref().unwrap().automatic_symmetry
    );
    assert!(cell.automatic_symmetry.is_some());
    let mesh_only = execute(&Ctx::new(), &only_mesh).unwrap();
    assert_eq!(cell.kmesh, mesh_only.cell.as_ref().unwrap().kmesh);
    assert_eq!(cell.kmesh.as_ref().unwrap().full_points, 24);
    assert_eq!(cell.ewald, reference.cell.as_ref().unwrap().ewald);

    // The supplied-density population method keeps refusing diagnostic blocks.
    let mut bader = JobSpec::from_toml(include_str!(
        "../../../../doc/examples/periodic-density.toml"
    ))
    .unwrap();
    plan(&bader, 1 << 30).unwrap();
    bader.cell.as_mut().unwrap().kmesh =
        Some(serde_json::from_value(mesh([2; 3], "gamma")).unwrap());
    let planned = plan(&bader, 1 << 30).unwrap_err();
    assert_eq!(planned.code(), "INVALID_INPUT");
    assert!(
        planned
            .to_string()
            .contains(periodic::KMESH_REFUSED_FOR_BADER)
    );
    assert_eq!(
        execute(&Ctx::new(), &bader).unwrap_err().to_string(),
        planned.to_string()
    );
    assert!(CacheKey::of(&bader).is_err());
}

#[test]
fn report_renders_the_mesh_summary_without_claiming_sampling() {
    let result = run(&rock_salt([4; 3], "gamma"));
    let k = diagnostic(&result);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("## Reciprocal mesh diagnostic"));
    assert!(report.contains("Gamma-centred mesh `4 x 4 x 4`"));
    assert!(report.contains(
        "`64` points reduce to `8` irreducible representatives under `48` detected structural operations; time reversal was not asserted"
    ));
    assert!(report.contains(&format!("Mesh identity `{}` (`kmesh/0.1`)", k.mesh_hash)));
    assert!(report.contains("| 1 | 0.000000 | 0.000000 | 0.000000 | 1 | 0.01562500 |"));
    assert!(report.contains("no electronic calculation samples these points"));
    assert!(report.contains("no k-point convergence is implied"));
    assert!(!report.contains("stored only up to"));
    // One table row per representative here; a long list is cut and says so.
    assert_eq!(
        report.matches("\n| ").count() - ordinary_rows(&result),
        8 + 1
    );
    // An odd Monkhorst-Pack request is reported under its resolved spelling.
    let mut v = rock_salt([17; 3], "monkhorst_pack");
    v["cell"]["kmesh"]["time_reversal"] = json!(true);
    v["cell"]["kmesh"]["half_shift"] = json!([false, false, false]);
    let large = run(&v);
    let k = diagnostic(&large);
    let report = qemicore_common::report::markdown::render(&large).unwrap();
    assert!(report.contains("Gamma-centred mesh `17 x 17 x 17`:"));
    assert!(report.contains("and the asserted time reversal `k -> -k`"));
    assert!(report.contains(&format!(
        "First `32` of `{}` representatives",
        k.points.len()
    )));
    assert!(report.contains("stored only up to `4096` points"));
    let pack = run(&slab(&flat_sheet(), [4, 4, 1], "monkhorst_pack"));
    let report = qemicore_common::report::markdown::render(&pack).unwrap();
    assert!(report.contains("Monkhorst-Pack mesh `4 x 4 x 1`:"));
    // Offsets that are neither spelling without shifts are listed by axis.
    let shifted = run(&spelled([4, 3, 2], "gamma", [true; 3]));
    let report = qemicore_common::report::markdown::render(&shifted).unwrap();
    assert!(report.contains(
        "Gamma-centred mesh `4 x 3 x 2`, additional half-step shift on axis 1 and 2 and 3:"
    ));
    // A job without the block has no such section.
    let mut ordinary = document();
    ordinary["mol"]["geom"] = json!(ROCK_SALT);
    let report = qemicore_common::report::markdown::render(&run(&ordinary)).unwrap();
    assert!(!report.contains("Reciprocal mesh diagnostic"));
}

// Table rows of the same report without the mesh section.
fn ordinary_rows(result: &CalcResult) -> usize {
    let mut without = result.clone();
    without.cell.as_mut().unwrap().kmesh = None;
    qemicore_common::report::markdown::render(&without)
        .unwrap()
        .matches("\n| ")
        .count()
}

#[test]
fn capabilities_list_the_mesh_contract_and_the_bundled_pseudopotential_registry() {
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let k = &caps["periodic"]["kmesh"];
    assert_eq!(k["request"], "cell.kmesh");
    assert_eq!(k["result"], "cell.kmesh");
    assert_eq!(k["method"], periodic::KMESH_METHOD);
    assert_eq!(k["mesh_schema"], periodic::KMESH_SCHEMA);
    assert_eq!(k["methods"], json!(["EWALD"]));
    assert_eq!(k["max_full_points"], periodic::KMESH_MAX_FULL_POINTS);
    assert_eq!(
        k["full_to_irreducible_limit"],
        periodic::KMESH_FULL_MAP_LIMIT
    );
    assert_eq!(k["boundaries"][0]["boundary"], "3d_tin_foil");
    assert_eq!(k["boundaries"][1]["boundary"], "2d_vacuum");
    assert_eq!(
        k["boundaries"][1]["open_vector_relative_tolerance"],
        periodic::KMESH_OPEN_VECTOR_RELATIVE_TOLERANCE
    );
    assert_eq!(
        k["refusals"]["tilted_slab"],
        periodic::KMESH_SLAB_NEEDS_NORMAL_OPEN_VECTOR
    );
    assert_eq!(
        k["refusals"]["wire_or_isolated"],
        periodic::KMESH_NEEDS_PLANE
    );
    assert_eq!(
        k["refusals"]["supplied_density_job"],
        periodic::KMESH_REFUSED_FOR_BADER
    );
    for flag in [
        "electronic_sampling",
        "k_paths",
        "generalized_shifts",
        "convergence_certified",
        "magnetic_symmetry",
        "external_resources_required",
    ] {
        assert_eq!(k[flag], false, "{flag}");
    }
    // Every required control of the strict request is listed, and no other.
    let mut request = mesh([2; 3], "gamma");
    for name in k["requires"].as_array().unwrap() {
        assert!(
            request
                .as_object_mut()
                .unwrap()
                .remove(name.as_str().unwrap())
                .is_some(),
            "{name}"
        );
    }
    assert!(request.as_object().unwrap().is_empty());
    // The other diagnostics keep their bulk-only entry.
    assert_eq!(
        caps["periodic"]["ewald_boundaries"]["geometry_diagnostics"]["requests"],
        json!(["cell.symmetry", "cell.automatic_symmetry"])
    );
    assert_eq!(caps["periodic"]["electronic_engine"], true);

    // The registry repeats what the loader verifies, element by element.
    let p = &caps["periodic"]["pseudopotentials"];
    assert_eq!(p["format"], pseudo::SCHEMA);
    assert_eq!(p["manifest_schema"], "qemicore-pseudo-manifest/0.1");
    assert_eq!(p["collection"], library::COLLECTION);
    assert_eq!(p["symbols"], json!(library::SYMBOLS));
    assert_eq!(p["licenses"], json!(["CC-BY-4.0"]));
    assert_eq!(p["license_text_embedded"], true);
    assert_eq!(p["electronic_engine"], true);
    assert!(p["job_request"].as_str().unwrap().contains("PW-DFT"));
    assert!(
        p["consumed_by"]
            .as_str()
            .unwrap()
            .contains("plane-wave engine")
    );
    let elements = p["elements"].as_array().unwrap();
    assert_eq!(elements.len(), 18);
    let ctx = Ctx::new();
    for (element, symbol) in elements.iter().zip(library::SYMBOLS) {
        let loaded = library::load(&ctx, library::COLLECTION, symbol).unwrap();
        let document = loaded.document();
        assert_eq!(element["symbol"], symbol);
        assert_eq!(element["recorded_hash"], json!(document.recorded_hash));
        assert_eq!(element["recorded_hash"].as_str().unwrap().len(), 64);
        assert_eq!(
            element["source_hash"],
            json!(document.payload.provenance.source_hash)
        );
        assert_eq!(
            element["license"],
            json!(document.payload.provenance.license)
        );
    }
    let hashes: std::collections::BTreeSet<&str> = elements
        .iter()
        .map(|e| e["recorded_hash"].as_str().unwrap())
        .collect();
    assert_eq!(hashes.len(), 18);
    // A pure function of the build: two calls give the same bytes.
    assert_eq!(
        serde_json::to_string(&caps).unwrap(),
        serde_json::to_string(&qemicore_workflow::capabilities_document().unwrap()).unwrap()
    );
}

#[test]
fn capabilities_state_the_spelling_rule_and_the_uncapped_point_list() {
    let caps = qemicore_workflow::capabilities_document().unwrap();
    let k = &caps["periodic"]["kmesh"];
    assert_eq!(k["centerings"], json!(["gamma", "monkhorst_pack"]));
    let rule = k["equivalent_spellings"].as_str().unwrap();
    assert!(rule.starts_with("resolved to one identity"), "{rule}");
    assert!(rule.contains("run id, cache key, mesh_hash and the reported settings"));
    let points = k["points"].as_str().unwrap();
    assert!(points.contains("without a cap"), "{points}");
    assert!(points.contains("about 50 MB"), "{points}");
}
