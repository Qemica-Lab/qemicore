#!/usr/bin/env python
'''
Triplet methylene, restricted open-shell.
'''

from pyscf import gto, scf

mol = gto.M(atom='C 0 0 0; H 0 0.9867 0.6340; H 0 -0.9867 0.6340',
            basis='cc-pvdz', spin=2)
mf = scf.ROHF(mol).run()
