//! Native periodic structure foundations, independent of molecular engines.
//!
//! Lattice vectors are ordered `[a, b, c]`, each in Cartesian Bohr. Fractional
//! coordinates satisfy `r = f[0] a + f[1] b + f[2] c`. Periodic flags refer to
//! these lattice directions, not Cartesian axes. A full nondegenerate 3D cell
//! is required even for slabs, wires and isolated structures.
//!
//! This is a periodic foundation API, not an electronic engine: no periodic SCF
//! is supplied. Native [`voronoi`] supplies bounded Bravais face geometry and
//! closest-image displacements for fully periodic cells.
//! Native [`ewald`] point-charge sums, [`fftgrid`] plans/transforms and a bounded [`poscar`]
//! reader and [`cif`] importer are available. The workflow dispatches native Ewald
//! jobs through this crate; molecular electronic engines stay independent.
//!
//! ```
//! use qemicore_common::{ctx::Ctx, units::Length};
//! use qemicore_pbc::{Crystal, Lattice, Site};
//!
//! # fn main() -> qemicore_common::Result<()> {
//! let ctx = Ctx::new();
//! let lattice = Lattice::new([
//!     [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0],
//! ].map(|v| v.map(Length::angstrom)))?;
//! let crystal = Crystal::new(&ctx, lattice, [true, true, false], vec![
//!     Site { z: 14, fractional: [0.0, 0.0, 0.5] },
//! ])?;
//! let json = crystal.to_json(&ctx)?;
//! let restored = Crystal::from_json(&ctx, &json)?;
//! assert_eq!(crystal.content_hash(&ctx)?, restored.content_hash(&ctx)?);
//! # Ok(())
//! # }
//! ```

pub mod cif;
pub mod conventional;
pub mod crystal;
pub mod ewald;
pub mod fftgrid;
pub mod hall;
pub mod kpoints;
pub mod lattice;
pub mod niggli;
pub mod origin;
pub mod plane_wave;
pub mod point_group;
pub mod poscar;
pub mod primitive;
pub mod pseudo;
pub mod spacegroup;
pub mod symmetry;
pub mod voronoi;
pub mod wyckoff;

pub use crystal::{Crystal, Site};
pub use lattice::Lattice;
