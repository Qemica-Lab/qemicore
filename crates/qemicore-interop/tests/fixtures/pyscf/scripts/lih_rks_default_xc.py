#!/usr/bin/env python
'''
Lithium hydride with Kohn-Sham and no functional named: the package default.
'''

from pyscf import gto, dft

mol = gto.M(atom=[['Li', 0, 0, 0], ['H', 0, 0, 1.5949]], basis='sto-3g')
mf = dft.RKS(mol)
mf.kernel()
