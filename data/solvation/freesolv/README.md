# FreeSolv hydration free energies (vendored subset)

Experimental hydration free energies of small neutral molecules, the
reference data of the SMD residual model
(`qemicore_uq::learned::residual`, trained by
`crates/qemicore-uq/examples/freesolv_delta_gp.rs`; the trained model and
its features are in `../delta-gp/`).

| File | Content | Modification |
|---|---|---|
| `database.txt` | FreeSolv v0.52 text database: compound id, SMILES, name, experimental ΔG_hyd and uncertainty (kcal/mol), the GAFF calculated value, references, notes. | none (upstream file, byte for byte) |
| `groups.txt` | checkmol functional groups per compound. | none (upstream file, byte for byte) |
| `geometries.xyz` | One XYZ block per compound (atom count, compound id, then `element x y z` in Å), all 642 compounds sorted by id. | **derived**: the element symbol and the three coordinate fields of each atom line of the upstream `sdffiles/<id>.sdf` (OEChem V2000 molfiles), copied as text, character for character; bonds, formal charges, partial charges, bond orders and atom types dropped. |
| `LICENSE-CC-BY-4.0.txt` | The upstream `LICENSE`, unchanged. | none |

## Source

- **MobleyLab/FreeSolv**, <https://github.com/MobleyLab/FreeSolv>, branch
  `master`, commit `6c7d19b4b565537365ffd22006aa2cd4643200c6` (committed
  2026-04-03, from the GitHub API), files fetched on 2026-11-09 from
  `https://raw.githubusercontent.com/MobleyLab/FreeSolv/<commit>/<file>`
  with plain `curl`. The data are database version 0.52 (header of
  `database.txt`: "Hydration free energy datbase v0.52, 6/11/17"; README:
  "Version 0.52 (Jan. 26, 2018, but changes made in Aug. 2017)",
  doi:10.5281/zenodo.1161245).
- Please cite, as the upstream README asks: Mobley, David L. (2013).
  *Experimental and Calculated Small Molecule Hydration Free Energies.* UC
  Irvine: Department of Pharmaceutical Sciences, UCI.
  <http://www.escholarship.org/uc/item/6sd403pz>.
- The downloads were treated as untrusted data: fetched into an empty
  scratch directory, the SDF archive listed and unpacked there (642
  `sdffiles/mobley_*.sdf`, no other members), and parsed only by a script
  kept elsewhere run with `python3 -I`. No upstream code was run or
  vendored.

## Licence

The upstream README: "To the extent possible/allowable by law, the data here
is covered by the enclosed LICENSE file, specifying CC-BY 4.0, and the code
covered by LICENSE_code, an MIT license. However, it is worth attaching
caveats to the data, as the authors of this repository are not lawyers, and
the data is derived from various sources and may be subject to other
licenses that we are not aware of. To the extent that the data is ours to
license, we make it available under the attached license; to the extent that
it is not, it is subject to any original licensing restrictions."

CC BY 4.0 permits copying, redistribution and adaptation with attribution, a
link to the licence and an indication of changes. This directory gives the
attribution and citation above, the licence text (`LICENSE-CC-BY-4.0.txt`)
and the modification column of the table; `geometries.xyz` is an adaptation.
No endorsement by the FreeSolv authors is implied. The caveat about
third-party rights in the underlying experimental values is the upstream
authors' and is repeated here, not resolved. No upstream code (MIT,
`LICENSE_code`) is vendored.

## Hashes

| File | BLAKE3 | SHA-256 of the upstream file |
|---|---|---|
| `database.txt` | `ddf183d2891f9acadcf9d1744e7b5948cd0ea59c1aea38ce9696fdd80009560f` | `2d13f095713bc39b85f85dd7b4e5483fbb12fc694bf253bb1d92a4c4d484f260` |
| `groups.txt` | `b445dfdec7d9dd43b6091e75311de699d85f576c4e4e6ede960783d4dbebd6df` | `337ba6e984ead4442533db8421a48f7a9b940ecfeb9cec485b23f5b8af9103c1` |
| `geometries.xyz` | `077bffe7fb266f220f48c3803d16c3b10aa4a80d7ef6aa826a4b7d2e8ea5224b` | (derived; upstream `sdffiles.tar.gz` SHA-256 `b8ae36f71a698a6feaf07cc03ed2e218d53d100b6bdb26cfca84af6e1f173f2f`, BLAKE3 `bdc7e8f98b58381e9e4d6efe9be6acb98c31f402c1c4f5c472a0d27802ddefa5`) |
| `LICENSE-CC-BY-4.0.txt` | `1ff2703776dd0ba3a6968cb04aae1c8bb5b09417807da18642c335501c35d2a2` | `cce5d01fa4a83b794271bd2c28cffdf99afd43c803e6ddefddae39b591ea7448` |

## Notes on the data

- 642 compounds; elements C, H, O, N, Cl, S, F, Br, P, I. Twelve contain
  iodine, which SMD's tables do not cover; they stay in the files and are
  skipped by the driver.
- 37 SDF files carry `M  CHG` formal charges (nitro and nitrate groups
  written as charge-separated structures); every compound is a neutral
  closed-shell molecule and is computed with charge 0, singlet.
- The geometries are OEChem conformers as distributed, not optimised at any
  level of theory; the residual model is trained on exactly these.
- The experimental uncertainties are FreeSolv's: 0.6 kcal/mol where none was
  available ("assigned a default value"), 0.2 for the Abraham et al. subset,
  and per-compound values elsewhere.
