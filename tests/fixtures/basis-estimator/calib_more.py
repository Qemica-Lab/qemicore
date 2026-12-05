"""More molecules for the frozen-core estimate: He, BH, F2, HCl, Ar in
cc-pV{D,T,Q,5}Z with PySCF (RHF, MP2 all-electron and frozen-core), merged
into rungs.json. Frozen cores as ORCA's default: 1s for B-Ne, 1s2s2p for Cl
and Ar."""
import json, sys, time
from pyscf import gto, scf, mp
MOLECULES = {
    "He": ("He 0 0 0", 0),
    "BH": ("B 0 0 0; H 0 0 1.232", 1),
    "F2": ("F 0 0 0; F 0 0 1.412", 2),
    "HCl": ("H 0 0 0; Cl 0 0 1.275", 5),
    "Ar": ("Ar 0 0 0", 5),
}
out = json.load(open(sys.argv[1]))
for name, (geom, core) in MOLECULES.items():
    for x, basis in ((2, "cc-pVDZ"), (3, "cc-pVTZ"), (4, "cc-pVQZ"), (5, "cc-pV5Z")):
        t = time.time()
        mol = gto.M(atom=geom, basis=basis, verbose=0, max_memory=12000)
        mf = scf.RHF(mol).run(conv_tol=1e-10)
        row = {"hf": mf.e_tot, "mp2_ae": mp.MP2(mf).run().e_corr}
        row["mp2_fc"] = mp.MP2(mf, frozen=core).run().e_corr if core else row["mp2_ae"]
        out[f"{name}|{x}"] = row
        print(name, basis, mol.nao, row, f"{time.time()-t:.1f}s", flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
