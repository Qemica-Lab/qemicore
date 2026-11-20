#!/usr/bin/env python
'''
Hydronium with B3LYP, the functional name whose meaning depends on the program.
'''

from pyscf import gto, dft

mol = gto.M(atom='''
O   0.0000   0.0000   0.1000
H   0.0000   0.9400  -0.2000
H   0.8141  -0.4700  -0.2000
H  -0.8141  -0.4700  -0.2000
''', basis='sto-3g', charge=1, verbose=0)
mf = dft.RKS(mol)
mf.xc = 'b3lyp'
e = mf.kernel()
print('E(B3LYP) =', e)
