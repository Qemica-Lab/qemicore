#!/usr/bin/env python
'''
Ammonia with PBE0; 6-31G* carries d functions, which PySCF makes spherical.
'''

from pyscf import gto, dft

mol = gto.M(
    atom = '''
N   0.0000   0.0000   0.1173
H   0.0000   0.9377  -0.2737
H   0.8121  -0.4689  -0.2737
H  -0.8121  -0.4689  -0.2737
''',
    basis = '6-31g*',
    charge = 0,
)
mf = dft.RKS(mol)
mf.xc = 'pbe0'
mf.kernel()
