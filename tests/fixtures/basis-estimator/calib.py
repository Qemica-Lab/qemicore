"""Rung energies for calibrating basis-set error estimators.

HF, MP2 (all-electron and frozen-core) in cc-pV{D,T,Q,5}Z, and frozen-core
CCSD(T) for the smallest molecules, with PySCF. Writes est/rungs.json.
"""
import json, sys, time
from pyscf import gto, scf, mp, cc

MOLECULES = {
    "H2": "H 0 0 0; H 0 0 0.741",
    "Ne": "Ne 0 0 0",
    "HF": "H 0 0 0; F 0 0 0.917",
    "H2O": "O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467",
    "NH3": "N 0 0 0.116; H 0 0.939 -0.271; H 0.813 -0.470 -0.271; H -0.813 -0.470 -0.271",
    "N2": "N 0 0 0; N 0 0 1.098",
    "CO": "C 0 0 0; O 0 0 1.128",
}
CC = {"Ne", "HF", "H2O"}
out = {}
for name, geom in MOLECULES.items():
    for x, basis in ((2, "cc-pVDZ"), (3, "cc-pVTZ"), (4, "cc-pVQZ"), (5, "cc-pV5Z")):
        t = time.time()
        mol = gto.M(atom=geom, basis=basis, verbose=0, max_memory=12000)
        mf = scf.RHF(mol).run(conv_tol=1e-10)
        row = {"hf": mf.e_tot, "mp2_ae": mp.MP2(mf).run().e_corr}
        core = 0 if name == "H2" else (2 if name in ("N2", "CO") else 1)
        row["mp2_fc"] = mp.MP2(mf, frozen=core).run().e_corr if core else row["mp2_ae"]
        if name in CC:
            c = cc.CCSD(mf, frozen=core).run(conv_tol=1e-9)
            row["ccsdt_fc"] = c.e_corr + c.ccsd_t()
        out[f"{name}|{x}"] = row
        print(name, basis, mol.nao, row, f"{time.time()-t:.1f}s", flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
