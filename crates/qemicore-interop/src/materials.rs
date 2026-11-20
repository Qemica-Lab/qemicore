//! Materials interop: ground states computed by other periodic codes, read
//! from their documented text and XML files.
//!
//! # Conventions
//!
//! Every reader here returns a plain record of one file. Numbers stay in the
//! file's own units, and each field's name or documentation says which —
//! ångström and electronvolt for VASP and Wannier90, Hartree atomic units for
//! the Quantum ESPRESSO schema — so that a record written back is the text it
//! was read from and no conversion factor is applied where nobody can see it.
//! Elements are kept as the file's symbols: these files hold elements
//! `qemicore_mol` does not, and a record of a file must not refuse a
//! structure the file is entitled to hold.
//!
//! Only documented text and XML are read. `WAVECAR` and every other
//! undocumented binary are outside this module by policy. `POSCAR` and
//! `CONTCAR` are native inputs, read by `qemicore_pbc::poscar`.
//!
//! | module        | file                                   | reads | writes |
//! |---------------|----------------------------------------|-------|--------|
//! | [`vasprun`]   | VASP `vasprun.xml`                     | yes   | no     |
//! | [`outcar`]    | VASP `OUTCAR`: last energies, forces, stress | yes | no  |
//! | [`chgcar`]    | VASP `CHGCAR`: structure and total charge density | yes | no |
//! | [`qe_xml`]    | Quantum ESPRESSO `data-file-schema.xml` | yes  | no     |
//! | [`wannier90`] | `.win`, `.eig`, `.mmn`, `.amn`, `_hr.dat` | yes | yes    |
//! | [`xml`]       | the strict XML subset the two XML readers share | — | —  |
//!
//! Each module names the page and section of the public documentation
//! behind every layout rule it relies on, and lists separately what that
//! documentation does not say. A field whose layout or unit could not be
//! found there is left unread or kept as written under a name that claims
//! no unit, and none of the readers was run on a file written by the
//! program it reads.

pub mod chgcar;
pub mod outcar;
pub mod qe_xml;
pub mod vasprun;
pub mod wannier90;
pub mod xml;
