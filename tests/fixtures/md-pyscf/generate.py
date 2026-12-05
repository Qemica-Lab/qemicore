"""One-time reference: PySCF NVE trajectories for the qemicore MD cross-check.

Velocity Verlet from stated positions and velocities, 0.5 fs, 20 steps.
The integrator's first frame is the starting state, so 21 frames.
Run: python -I generate.py > /dev/null   (writes md-reference.json)
"""
import json
import numpy as np
import pyscf
from pyscf import gto, scf, dft, md, data

FS = 1e-15 * data.nist.HARTREE2J / data.nist.HBAR  # atomic units of time per femtosecond
DT = 0.5 * FS
STEPS = 20
GEOM = "O 0.0 0.0 0.1173; H 0.0 0.7572 -0.4692; H 0.0 -0.7572 -0.4692"
# bohr per atomic unit of time; net momentum is not removed by either program.
VELOC = np.array([[1.0e-4, -2.0e-4, 1.5e-4], [-8.0e-4, 6.0e-4, 4.0e-4], [5.0e-4, 9.0e-4, -7.0e-4]])

def run(label, build):
    mol = gto.M(atom=GEOM, basis="def2-svp", unit="Angstrom", verbose=0)
    mf = build(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    frames = []
    def record(env):
        it = env["self"]
        frames.append({"positions": it.mol.atom_coords().tolist(), "potential": float(it.epot),
                       "kinetic": float(it.ekin), "velocities": np.asarray(it.veloc).tolist()})
    gradient = mf.nuc_grad_method()
    if hasattr(gradient, "grid_response"):
        # PySCF leaves the quadrature's own derivative out unless asked.
        gradient.grid_response = True
    integ = md.NVE(mf, dt=DT, steps=STEPS + 1, veloc=VELOC.copy(), callback=record)
    integ.scanner = gradient.as_scanner()
    integ.verbose = 0
    integ.kernel()
    return {"label": label, "frames": frames, "masses_au": integ._masses.tolist()}

out = {"pyscf": pyscf.__version__, "dt_au": DT, "steps": STEPS, "geometry_angstrom": GEOM,
       "basis": "def2-SVP", "velocities": VELOC.tolist(),
       "runs": [run("RHF", lambda m: scf.RHF(m)),
                run("PBE", lambda m: (lambda k: (setattr(k, "xc", "pbe"), setattr(k.grids, "level", 5), k)[2])(dft.RKS(m)))]}
json.dump(out, open("md-reference.json", "w"), indent=1)
