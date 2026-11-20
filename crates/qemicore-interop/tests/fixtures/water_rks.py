#!/usr/bin/env python
# Water with B3LYP, in the shape of the examples in the PySCF documentation.
from pyscf import gto, dft

mol = gto.M(
    atom='''
    O    0.000000    0.000000    0.117790
    H    0.000000    0.755453   -0.471161
    H    0.000000   -0.755453   -0.471161
    ''',
    basis='cc-pVDZ',  # a comment inside the call
    charge=0,
    spin=0,
    verbose=4,
)
mf = dft.RKS(mol)
mf.xc = 'B3LYP'
mf.conv_tol = 1e-10
energy = mf.kernel()
print(energy)
