#!/usr/bin/env python3
"""Fetch the W4-11 benchmark set and write `data/benchmarks/w4-11.json`.

The set is not redistributed with this repository: the GMTKN55 pages it comes
from state no licence. This script downloads the three upstream files (the
geometry archive, the reference table and the charge/multiplicity list),
builds the `benchmark/0.1` document the calibration tool and its tests read,
and refuses to write it unless its SHA-256 is the one recorded below, which is
the hash of the file the vendored calibrations were measured from.

    python3 tools/calibrate/fetch-w4-11.py            # writes data/benchmarks/w4-11.json
    python3 tools/calibrate/fetch-w4-11.py --out PATH
    python3 tools/calibrate/fetch-w4-11.py --from DIR # use already-downloaded files

Standard library only. Nothing in the build runs this; the engine never reads
the set (it embeds calibrations derived from it). Tests that need the set skip
when the file is absent.

References:
  A. Karton, S. Daon, J. M. L. Martin, B. Ruscic, Chem. Phys. Lett. 510, 165
  (2011), doi:10.1016/j.cplett.2011.05.007 (W4 reference values).
  L. Goerigk, A. Hansen, C. Bauer, S. Ehrlich, A. Najibi, S. Grimme, Phys.
  Chem. Chem. Phys. 19, 32184 (2017), doi:10.1039/C7CP04913G (GMTKN55,
  geometries and reference table).
"""

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "http://www.thch.uni-bonn.de/tc.old/downloads/GMTKN/GMTKN55/"
FILES = ("W4-11.tar", "W4-11ref.html", "CHARGE_MULTIPLICITY_W4-11.txt")
# SHA-256 of the document this script must produce.
SHA256 = "213ae6f1e042dd8361d7fa3b21f481c61a3c1c03af04cfad94d66893f620d955"
SPECIES = 152
REACTIONS = 140

HEADER = {
    "schema": "benchmark/0.1",
    "name": "W4-11",
    "quantity": "total atomization energy",
    "units": "kcal/mol",
    "upstream": "GMTKN55 database, W4-11 subset (Grimme group, University of Bonn), "
    + BASE
    + "W4-11.html",
    "retrieved": "2026-09-03",
    "citation": [
        "A. Karton, S. Daon, J. M. L. Martin, B. Ruscic, Chem. Phys. Lett. 510, 165 (2011), "
        "doi:10.1016/j.cplett.2011.05.007 (W4 reference values)",
        "L. Goerigk, A. Hansen, C. Bauer, S. Ehrlich, A. Najibi, S. Grimme, Phys. Chem. Chem. "
        "Phys. 19, 32184 (2017), doi:10.1039/C7CP04913G (GMTKN55, geometries and reference table)",
    ],
    "license_note": "No license text is stated on the GMTKN55 pages. The reference values are "
    "published data cited above and the geometries are the database's; vendored for calibration "
    "with citation, to be removed on request of the authors.",
}


def load(source):
    """The three upstream files as bytes, from a directory or the network."""
    out = {}
    for name in FILES:
        if source is not None:
            out[name] = (Path(source) / name).read_bytes()
        else:
            print(f"fetching {BASE}{name}", file=sys.stderr)
            with urllib.request.urlopen(BASE + name, timeout=120) as reply:
                out[name] = reply.read()
    return out


def geometries(archive):
    """Species name -> the lines of its `struc.xyz`, read without extracting."""
    found = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            parts = member.name.split("/")
            if member.isfile() and len(parts) == 3 and parts[2] == "struc.xyz":
                found[parts[1]] = tar.extractfile(member).read().decode("ascii").splitlines()
    return found


def species(files):
    structures = geometries(files["W4-11.tar"])
    out = []
    for line in files["CHARGE_MULTIPLICITY_W4-11.txt"].decode("ascii").splitlines():
        if not line.strip():
            continue
        name, charge, multiplicity = line.split()
        lines = structures[name]
        count = int(lines[0])
        atoms = [row.split() for row in lines[2 : 2 + count]]
        if len(atoms) != count or any(len(atom) != 4 for atom in atoms):
            raise SystemExit(f"{name}: unexpected geometry layout")
        xyz = f"{count}\n{name}\n" + "".join(" ".join(atom) + "\n" for atom in atoms)
        out.append(
            {
                "name": name,
                "charge": int(charge),
                "multiplicity": int(multiplicity),
                "atoms": count,
                "xyz": xyz,
            }
        )
    return out


def reactions(files):
    out = []
    text = files["W4-11ref.html"].decode("utf-8", "replace")
    for row in re.findall(r"<tr align=right>(.*?)</tr>", text, flags=re.S):
        cells = [cell.strip() for cell in re.findall(r"<td>(.*?)</td>", row, flags=re.S)]
        if len(cells) != 12:
            raise SystemExit(f"unexpected reference row: {row!r}")
        systems = [cell for cell in cells[1:6] if cell]
        stoichiometry = [int(cell) for cell in cells[6:11] if cell]
        if len(systems) != len(stoichiometry):
            raise SystemExit(f"reaction {cells[0]}: systems and stoichiometry disagree")
        out.append(
            {
                "index": int(cells[0]),
                "systems": systems,
                "stoichiometry": stoichiometry,
                "reference_kcal_mol": float(cells[11]),
            }
        )
    return out


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(root / "data" / "benchmarks" / "w4-11.json"))
    parser.add_argument("--from", dest="source", help="directory holding the three upstream files")
    args = parser.parse_args()

    files = load(args.source)
    document = dict(HEADER, species=species(files), reactions=reactions(files))
    if len(document["species"]) != SPECIES or len(document["reactions"]) != REACTIONS:
        raise SystemExit(
            f"expected {SPECIES} species and {REACTIONS} reactions, built "
            f"{len(document['species'])} and {len(document['reactions'])}"
        )
    data = json.dumps(document, indent=1).encode("ascii")
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(
            f"built document has SHA-256 {digest}, expected {SHA256}: upstream changed, "
            "or this is not the set the vendored calibrations were measured from. Nothing written."
        )
    Path(args.out).write_bytes(data)
    print(f"wrote {args.out} (sha256 {digest})", file=sys.stderr)


if __name__ == "__main__":
    main()
