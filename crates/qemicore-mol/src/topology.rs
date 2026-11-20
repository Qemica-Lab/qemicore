//! Explicit labelled bond graphs, separate from electronic geometry.
//!
//! No distance-based bonds, valence inference, aromaticity perception or
//! stereochemistry are supplied. Graph automorphism orbits are exact within
//! a bounded search: color refinement only prunes candidates, and every merge
//! requires an adjacency-preserving bijection. Exhaustion returns an error,
//! never an approximate equivalence class.

use crate::Molecule;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;
use std::collections::BTreeMap;

/// Versioned exact labelled-graph orbit algorithm.
pub const ORBIT_METHOD: &str = "labelled-bond-automorphisms/1";
/// Dense reference graph limit.
pub const MAX_ATOMS: usize = 256;
/// Default total backtracking-node ceiling for a complete orbit partition.
pub const DEFAULT_SEARCH_NODES: u64 = 1_000_000;

/// An undirected bond in zero-based input atom order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bond {
    /// Endpoints, distinct and in range.
    pub atoms: [usize; 2],
    /// 1=single, 2=double, 3=triple, 4=explicit aromatic edge.
    pub order: u8,
}

/// Canonical graph tied to an ordered list of atomic numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology {
    elements: Vec<u32>,
    formal_charges: Vec<i8>,
    isotopes: Vec<u16>,
    bonds: Vec<Bond>,
}

impl Topology {
    /// Validate an explicit H-Rn graph and canonicalize bond order/endpoints.
    /// Empty charge/isotope arrays mean zero formal charges/unspecified isotopes.
    /// Formal charges must sum to the molecular charge. An isotope is zero or
    /// a mass number at least Z; no isotope-abundance or stability claim is made.
    /// Isotope labels stay H-Ar, like [`crate::isotope`]: a nonzero label on a
    /// K-Rn atom is refused.
    ///
    /// # Errors
    /// Refuses bad counts, indices, duplicate/self bonds, unsupported edge
    /// labels, malformed atoms, charge mismatch or more than 256 atoms, and
    /// returns [`QError::Unsupported`] for an isotope label beyond argon.
    pub fn new(
        mol: &Molecule,
        bonds: &[Bond],
        formal_charges: &[i8],
        isotopes: &[u16],
    ) -> Result<Self> {
        let n = mol.atoms.len();
        if n == 0 || n > MAX_ATOMS || bonds.len() > n * (n - 1) / 2 {
            return Err(invalid(
                "expected 1..=256 atoms and at most one edge per atom pair",
            ));
        }
        mol.validate()?;
        if mol.atoms.iter().any(|a| {
            !(1..=crate::element::MAX_Z).contains(&a.z)
                || [a.position.x, a.position.y, a.position.z]
                    .iter()
                    .any(|v| !v.is_finite())
        }) {
            return Err(invalid("expected finite H-Rn atoms"));
        }
        if (!formal_charges.is_empty() && formal_charges.len() != n)
            || (!isotopes.is_empty() && isotopes.len() != n)
        {
            return Err(invalid(
                "charge and isotope arrays must be empty or have one value per atom",
            ));
        }
        let formal_charges = if formal_charges.is_empty() {
            vec![0; n]
        } else {
            formal_charges.to_vec()
        };
        let isotopes = if isotopes.is_empty() {
            vec![0; n]
        } else {
            isotopes.to_vec()
        };
        if formal_charges.iter().map(|&q| i32::from(q)).sum::<i32>() != mol.charge {
            return Err(invalid("formal charges must sum to the molecular charge"));
        }
        if isotopes
            .iter()
            .zip(&mol.atoms)
            .any(|(&a, atom)| a != 0 && u32::from(a) < atom.z)
        {
            return Err(invalid(
                "isotopes must be zero or mass numbers at least the atomic number",
            ));
        }
        if let Some(atom) = isotopes
            .iter()
            .zip(&mol.atoms)
            .find(|(a, atom)| **a != 0 && atom.z > crate::isotope::MAX_Z)
            .map(|(_, atom)| atom)
        {
            return Err(QError::Unsupported {
                what: format!(
                    "an isotope label on {} (Z = {}): isotope data beyond Ar not vendored",
                    crate::element::symbol(atom.z).unwrap_or("?"),
                    atom.z
                ),
                hint: Some("leave the isotope unspecified (zero) for K-Rn atoms".into()),
            });
        }
        let mut bonds = bonds.to_vec();
        for b in &mut bonds {
            b.atoms.sort_unstable();
            if b.atoms[0] == b.atoms[1] || b.atoms[1] >= n || !(1..=4).contains(&b.order) {
                return Err(invalid(
                    "bond endpoints must be distinct and in range; orders are 1, 2, 3 or 4",
                ));
            }
        }
        bonds.sort_unstable();
        if bonds.windows(2).any(|w| w[0].atoms == w[1].atoms) {
            return Err(invalid(
                "duplicate bonds, including conflicting orders, are not allowed",
            ));
        }
        Ok(Self {
            elements: mol.atoms.iter().map(|a| a.z).collect(),
            formal_charges,
            isotopes,
            bonds,
        })
    }

    /// Canonical undirected bonds, sorted by atom pair.
    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }
    /// Formal charges in atom order.
    pub fn formal_charges(&self) -> &[i8] {
        &self.formal_charges
    }
    /// Isotope labels in atom order, zero meaning unspecified.
    pub fn isotopes(&self) -> &[u16] {
        &self.isotopes
    }
    /// Atomic numbers defining the graph's identity.
    pub fn elements(&self) -> &[u32] {
        &self.elements
    }

    /// Select neutral, four-single-bond CH2/CH3 carbons and their terminal H.
    /// This is a classification of supplied bonds, not a chemical validity test.
    /// Methane (CH4), vinyl CH2 and charged carbons are not methyl/methylene.
    #[must_use]
    pub fn methyl_methylene(&self) -> Vec<usize> {
        let n = self.elements.len();
        let mut degree = vec![0; n];
        for b in &self.bonds {
            for &i in &b.atoms {
                degree[i] += 1;
            }
        }
        let mut selected = vec![false; n];
        for i in 0..n {
            if self.elements[i] != 6 || self.formal_charges[i] != 0 || degree[i] != 4 {
                continue;
            }
            let neighbours: Vec<_> = self.bonds.iter().filter(|b| b.atoms.contains(&i)).collect();
            if neighbours.iter().any(|b| b.order != 1) {
                continue;
            }
            let hydrogen: Vec<_> = neighbours
                .iter()
                .map(|b| {
                    if b.atoms[0] == i {
                        b.atoms[1]
                    } else {
                        b.atoms[0]
                    }
                })
                .filter(|&j| self.elements[j] == 1)
                .collect();
            if !(2..=3).contains(&hydrogen.len())
                || hydrogen
                    .iter()
                    .any(|&j| degree[j] != 1 || self.formal_charges[j] != 0)
            {
                continue;
            }
            selected[i] = true;
            for j in hydrogen {
                selected[j] = true;
            }
        }
        (0..n).filter(|&i| selected[i]).collect()
    }

    /// Exact automorphism orbits, including singleton classes.
    ///
    /// # Errors
    /// Propagates cancellation/memory refusal and a typed numeric refusal if
    /// the positive search-node ceiling is exhausted. No partial result escapes.
    pub fn orbits(&self, ctx: &Ctx, max_search_nodes: u64) -> Result<Orbits> {
        ctx.check_cancelled()?;
        if max_search_nodes == 0 {
            return Err(invalid("the search-node ceiling must be positive"));
        }
        let n = self.elements.len();
        let _workspace = Reservation::new(ctx, (1 << 20) + 32 * (n as u64).pow(2))?;
        let mut edges = vec![0; n * n];
        for b in &self.bonds {
            edges[b.atoms[0] * n + b.atoms[1]] = b.order;
            edges[b.atoms[1] * n + b.atoms[0]] = b.order;
        }
        let colors = refine(ctx, self, &edges)?;
        let mut search = Search {
            ctx,
            n,
            edges: &edges,
            colors: &colors,
            nodes: 0,
            maximum: max_search_nodes,
        };
        let mut classes: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            let mut matched = false;
            for class in &mut classes {
                let j = class[0];
                if colors[i] != colors[j] {
                    continue;
                }
                let mut map = vec![None; n];
                let mut used = vec![false; n];
                map[i] = Some(j);
                used[j] = true;
                if search.complete(&mut map, &mut used, 1)? {
                    class.push(i);
                    matched = true;
                    break;
                }
            }
            if !matched {
                classes.push(vec![i]);
            }
        }
        Ok(Orbits {
            classes,
            search_nodes: search.nodes,
        })
    }
}

/// Complete orbit partition, never just the color-refinement partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Orbits {
    /// Sorted disjoint classes, in ascending first-atom order.
    pub classes: Vec<Vec<usize>>,
    /// Actual number of search nodes visited; input-order dependent work count.
    pub search_nodes: u64,
}

fn labels<T: Ord>(signatures: &[T]) -> Vec<usize> {
    let mut ordered: Vec<_> = signatures.iter().collect();
    ordered.sort();
    ordered.dedup();
    signatures
        .iter()
        .map(|s| ordered.binary_search(&s).expect("signature is present"))
        .collect()
}
fn refine(ctx: &Ctx, graph: &Topology, edges: &[u8]) -> Result<Vec<usize>> {
    let n = graph.elements.len();
    let initial: Vec<_> = (0..n)
        .map(|i| {
            (
                graph.elements[i],
                graph.formal_charges[i],
                graph.isotopes[i],
            )
        })
        .collect();
    let mut colors = labels(&initial);
    loop {
        ctx.check_cancelled()?;
        let signatures: Vec<_> = (0..n)
            .map(|i| {
                let mut neighbours = BTreeMap::<(u8, usize), usize>::new();
                for j in 0..n {
                    if edges[i * n + j] != 0 {
                        *neighbours.entry((edges[i * n + j], colors[j])).or_default() += 1;
                    }
                }
                (colors[i], neighbours.into_iter().collect::<Vec<_>>())
            })
            .collect();
        let next = labels(&signatures);
        if next == colors {
            return Ok(colors);
        }
        colors = next;
    }
}

struct Search<'a> {
    ctx: &'a Ctx,
    n: usize,
    edges: &'a [u8],
    colors: &'a [usize],
    nodes: u64,
    maximum: u64,
}
impl Search<'_> {
    fn compatible(
        &self,
        source: usize,
        target: usize,
        map: &[Option<usize>],
        used: &[bool],
    ) -> bool {
        !used[target]
            && self.colors[source] == self.colors[target]
            && map.iter().enumerate().all(|(i, m)| {
                m.is_none_or(|j| self.edges[source * self.n + i] == self.edges[target * self.n + j])
            })
    }
    fn complete(
        &mut self,
        map: &mut [Option<usize>],
        used: &mut [bool],
        mapped: usize,
    ) -> Result<bool> {
        self.ctx.check_cancelled()?;
        if self.nodes >= self.maximum {
            return Err(QError::Numeric { operation: "topology::orbits".into(), message: "exact graph symmetry exhausted its search-node ceiling; no approximate classes are returned".into() });
        }
        self.nodes += 1;
        if mapped == self.n {
            return Ok(true);
        }
        let mut source = 0;
        let mut candidates = Vec::new();
        let mut best = self.n + 1;
        for i in 0..self.n {
            self.ctx.check_cancelled()?;
            if map[i].is_some() {
                continue;
            }
            let choices: Vec<_> = (0..self.n)
                .filter(|&j| self.compatible(i, j, map, used))
                .collect();
            if choices.is_empty() {
                return Ok(false);
            }
            if choices.len() < best {
                source = i;
                best = choices.len();
                candidates = choices;
            }
            if best == 1 {
                break;
            }
        }
        for target in candidates {
            map[source] = Some(target);
            used[target] = true;
            if self.complete(map, used, mapped + 1)? {
                return Ok(true);
            }
            map[source] = None;
            used[target] = false;
        }
        Ok(false)
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "topology".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Atom, Point};

    fn molecule(elements: &[u32]) -> Molecule {
        let odd = elements.iter().sum::<u32>() % 2;
        Molecule::new(
            elements
                .iter()
                .enumerate()
                .map(|(i, &z)| Atom {
                    z,
                    position: Point::bohr(i as f64, 0.0, 0.0),
                })
                .collect(),
            0,
            1 + odd,
        )
        .unwrap()
    }
    fn graph(n: usize, pairs: &[[usize; 2]]) -> Topology {
        Topology::new(
            &molecule(&vec![10; n]),
            &pairs
                .iter()
                .map(|&atoms| Bond { atoms, order: 1 })
                .collect::<Vec<_>>(),
            &[],
            &[],
        )
        .unwrap()
    }

    #[test]
    fn regular_nonisomorphic_components_are_not_merged_by_color_refinement() {
        let graph = graph(7, &[[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 6], [6, 3]]);
        let result = graph.orbits(&Ctx::new(), DEFAULT_SEARCH_NODES).unwrap();
        assert_eq!(result.classes, vec![vec![0, 1, 2], vec![3, 4, 5, 6]]);
    }

    fn permutations(at: usize, permutation: &mut [usize], edges: &[u8], equal: &mut [bool]) {
        let n = permutation.len();
        if at == n {
            if (0..n).all(|i| {
                (0..n).all(|j| edges[i * n + j] == edges[permutation[i] * n + permutation[j]])
            }) {
                for i in 0..n {
                    equal[i * n + permutation[i]] = true;
                }
            }
            return;
        }
        for i in at..n {
            permutation.swap(i, at);
            permutations(at + 1, permutation, edges, equal);
            permutation.swap(i, at);
        }
    }

    #[test]
    fn exact_orbits_match_exhaustive_permutations_for_small_labelled_graphs() {
        let n = 6;
        let mol = molecule(&[10; 6]);
        let ctx = Ctx::new();
        let mut random = 27_u64;
        for _ in 0..24 {
            let mut bonds = Vec::new();
            let mut edges = vec![0; n * n];
            for i in 0..n {
                for j in i + 1..n {
                    random = random
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let order = u8::try_from((random >> 60) % 3).unwrap();
                    if order != 0 {
                        bonds.push(Bond {
                            atoms: [i, j],
                            order,
                        });
                        edges[i * n + j] = order;
                        edges[j * n + i] = order;
                    }
                }
            }
            let topology = Topology::new(&mol, &bonds, &[], &[]).unwrap();
            let actual = topology.orbits(&ctx, DEFAULT_SEARCH_NODES).unwrap();
            let mut equal = vec![false; n * n];
            permutations(0, &mut (0..n).collect::<Vec<_>>(), &edges, &mut equal);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(
                        equal[i * n + j],
                        actual
                            .classes
                            .iter()
                            .any(|g| g.contains(&i) && g.contains(&j)),
                        "{bonds:?}"
                    );
                }
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn formal_charges_isotopes_and_bond_labels_split_orbits() {
        let mol = molecule(&[10; 4]);
        let graph = Topology::new(&mol, &[], &[1, -1, 0, 0], &[0, 0, 20, 22]).unwrap();
        assert_eq!(
            graph.orbits(&Ctx::new(), 100).unwrap().classes,
            vec![vec![0], vec![1], vec![2], vec![3]]
        );
        let bonds = [
            Bond {
                atoms: [0, 1],
                order: 1,
            },
            Bond {
                atoms: [2, 3],
                order: 2,
            },
        ];
        let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
        assert_eq!(
            graph.orbits(&Ctx::new(), 100).unwrap().classes,
            vec![vec![0, 1], vec![2, 3]]
        );
    }

    #[test]
    fn atom_permutation_and_edge_order_preserve_the_graph_partition() {
        let pairs = [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 6], [6, 3]];
        let permutation = [4, 2, 6, 0, 3, 1, 5];
        let renamed: Vec<_> = pairs
            .iter()
            .rev()
            .map(|p| [permutation[p[1]], permutation[p[0]]])
            .collect();
        let actual = graph(7, &renamed)
            .orbits(&Ctx::new(), DEFAULT_SEARCH_NODES)
            .unwrap();
        let mut expected = vec![vec![4, 2, 6], vec![0, 3, 1, 5]];
        for group in &mut expected {
            group.sort_unstable();
        }
        expected.sort();
        assert_eq!(actual.classes, expected);
    }

    #[test]
    fn methyl_classification_requires_neutral_four_single_bond_ch2_or_ch3() {
        let mol = molecule(&[6, 8, 1, 1, 1, 1]);
        let bonds = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5]].map(|atoms| Bond { atoms, order: 1 });
        let graph = Topology::new(&mol, &bonds, &[], &[]).unwrap();
        assert_eq!(graph.methyl_methylene(), vec![0, 2, 3, 4]);
        let mut changed = bonds;
        changed[0].order = 2;
        assert!(
            Topology::new(&mol, &changed, &[], &[])
                .unwrap()
                .methyl_methylene()
                .is_empty()
        );
        assert!(
            Topology::new(&mol, &bonds, &[1, -1, 0, 0, 0, 0], &[])
                .unwrap()
                .methyl_methylene()
                .is_empty()
        );
        let methane = molecule(&[6, 1, 1, 1, 1]);
        let bonds = (1..5)
            .map(|i| Bond {
                atoms: [0, i],
                order: 1,
            })
            .collect::<Vec<_>>();
        assert!(
            Topology::new(&methane, &bonds, &[], &[])
                .unwrap()
                .methyl_methylene()
                .is_empty()
        );
    }

    /// Element identity reaches radon, so a K-Rn graph is accepted; an
    /// isotope label on one of its atoms is not, because the isotope data stop
    /// at argon, and the refusal says so by name.
    #[test]
    fn fourth_row_atoms_are_accepted_and_their_isotope_labels_refused() {
        let mol = molecule(&[35, 1]);
        let bond = [Bond {
            atoms: [0, 1],
            order: 1,
        }];
        assert!(Topology::new(&mol, &bond, &[], &[]).is_ok());
        assert!(Topology::new(&mol, &bond, &[], &[0, 2]).is_ok());
        let error = Topology::new(&mol, &bond, &[], &[79, 0]).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(
            format!("{error}").contains("isotope data beyond Ar not vendored"),
            "{error}"
        );
        assert!(format!("{error}").contains("Br"), "{error}");
        let iodide = molecule(&[53, 1]);
        assert!(Topology::new(&iodide, &bond, &[], &[]).is_ok());
        let error = Topology::new(&iodide, &bond, &[], &[127, 0]).unwrap_err();
        assert!(
            format!("{error}").contains("I (Z = 53): isotope data beyond Ar"),
            "{error}"
        );
        let beyond = molecule(&[87, 1]);
        assert!(Topology::new(&beyond, &bond, &[], &[]).is_err());
    }

    #[test]
    fn malformed_topologies_are_refused_before_search() {
        let mol = molecule(&[10; 3]);
        for bonds in [
            vec![Bond {
                atoms: [0, 0],
                order: 1,
            }],
            vec![Bond {
                atoms: [0, 3],
                order: 1,
            }],
            vec![Bond {
                atoms: [0, 1],
                order: 0,
            }],
            vec![Bond {
                atoms: [0, 1],
                order: 5,
            }],
            vec![
                Bond {
                    atoms: [0, 1],
                    order: 1,
                },
                Bond {
                    atoms: [1, 0],
                    order: 2,
                },
            ],
        ] {
            assert!(Topology::new(&mol, &bonds, &[], &[]).is_err());
        }
        assert!(Topology::new(&mol, &[], &[0], &[]).is_err());
        assert!(Topology::new(&mol, &[], &[1, 0, 0], &[]).is_err());
        assert!(Topology::new(&mol, &[], &[], &[1, 0, 0]).is_err());
        let mut malformed = mol;
        malformed.atoms[0].position.x = f64::NAN;
        assert!(Topology::new(&malformed, &[], &[], &[]).is_err());
    }

    #[test]
    fn search_exhaustion_memory_and_cancellation_never_return_partial_classes() {
        let graph = graph(4, &[[0, 1], [1, 2], [2, 3], [3, 0]]);
        let ctx = Ctx::new().with_memory_limit(4 << 20);
        assert_eq!(graph.orbits(&ctx, 1).unwrap_err().code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(graph.orbits(&ctx, 0).unwrap_err().code(), "INVALID_INPUT");
        let low = Ctx::new().with_memory_limit(1);
        assert_eq!(graph.orbits(&low, 1000).unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(low.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(graph.orbits(&ctx, 1000).unwrap_err().code(), "CANCELLED");
    }
}
