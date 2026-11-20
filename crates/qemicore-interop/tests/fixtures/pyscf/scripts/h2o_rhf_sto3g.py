#!/usr/bin/env python
'''
Restricted Hartree-Fock for water in a minimal basis, in the shape of
examples/scf/00-simple_hf.py.
'''

from pyscf import gto, scf

mol = gto.M(
    atom = '''
    O     0.000000    0.000000    0.117790
    H     0.000000    0.755453   -0.471161
    H     0.000000   -0.755453   -0.471161''',
    basis = 'sto-3g',
)

mf = scf.RHF(mol)
mf.kernel()
