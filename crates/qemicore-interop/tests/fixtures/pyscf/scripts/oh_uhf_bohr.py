#!/usr/bin/env python
'''
The hydroxyl radical, unrestricted, with the geometry given in bohr and the
molecule built attribute by attribute.
'''

from pyscf import gto, scf

mol = gto.Mole()
mol.atom = [['O', (0.0, 0.0, 0.0)],
            ['H', (0.0, 0.0, 1.8324)]]
mol.unit = 'Bohr'
mol.basis = '6-31g'
mol.spin = 1  # one unpaired electron
mol.build()

mf = scf.UHF(mol).run()
