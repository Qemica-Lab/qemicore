"""Exact reference for the H2/STO-3G QPE runs: the Jordan-Wigner Hamiltonian of h2.fcidump
(in the working directory), its spectrum, the ideal QPE distribution under exact evolution,
and a conditional maximum-likelihood fit of the energy from a phase register.

    python -I ref.py [steps ...]   # compares sim<steps>.json in the working directory
"""
import json, math, itertools, sys
import numpy as np
# --- FCIDUMP -> second-quantised H on 4 spin orbitals (qubit 2p = alpha p, 2p+1 = beta p)
lines = open('h2.fcidump').read().split('&END')[1].split('\n')
norb = 2; h = np.zeros((norb, norb)); g = np.zeros((norb,)*4); core = 0.0
for l in lines:
    f = l.split()
    if len(f) != 5: continue
    v = float(f[0]); i, j, k, l_ = (int(x) for x in f[1:])
    if i == j == k == l_ == 0: core = v
    elif k == l_ == 0: h[i-1, j-1] = h[j-1, i-1] = v
    else:
        i, j, k, l_ = i-1, j-1, k-1, l_-1
        for a, b, c, d in {(i,j,k,l_),(j,i,k,l_),(i,j,l_,k),(j,i,l_,k),(k,l_,i,j),(l_,k,i,j),(k,l_,j,i),(l_,k,j,i)}:
            g[a, b, c, d] = v
n = 2*norb; dim = 2**n
def ann(j):  # JW annihilation, qubit j = bit j of index
    A = np.zeros((dim, dim))
    for s in range(dim):
        if s >> j & 1:
            sign = (-1)**bin(s & ((1 << j) - 1)).count('1')
            A[s ^ (1 << j), s] = sign
    return A
a = [ann(j) for j in range(n)]; ad = [x.T for x in a]
H = core*np.eye(dim)
so = lambda p, s: 2*p + s
for p, q in itertools.product(range(norb), repeat=2):
    for s in (0, 1): H += h[p, q] * ad[so(p,s)] @ a[so(q,s)]
for p, q, r, t in itertools.product(range(norb), repeat=4):
    for s, u in itertools.product((0, 1), repeat=2):
        H += 0.5*g[p, q, r, t] * ad[so(p,s)] @ ad[so(r,u)] @ a[so(t,u)] @ a[so(q,s)]
E, V = np.linalg.eigh(H)
hf = 0b0011  # qubits 0,1 occupied (initial basis '1100': character j is qubit j)
w = V[hf, :]**2
print("HF energy", H[hf, hf])
for e, ww in zip(E, w):
    if ww > 1e-12: print(f"  eigenvalue {e:+.12f}  |<HF|j>|^2 = {ww:.6f}")
# --- ideal QPE distribution, exact exp(-iHt), N = 2^bits
N, t = 256, 1.0
def F(x):
    s = math.sin(math.pi*x)
    return 1.0 if abs(s) < 1e-15 else (math.sin(math.pi*N*x)/(N*s))**2
ideal = np.zeros(N)
for e, ww in zip(E, w):
    if ww < 1e-14: continue
    phi = (-e*t/(2*math.pi)) % 1.0
    for m in range(N): ideal[m] += ww*F(phi - m/N)
for st in map(int, sys.argv[1:]):
    c = np.zeros(N)
    for r in json.load(open(f'sim{st}.json'))['data']['samples']['counts']: c[r['index']] = r['count']
    emp = c/c.sum()
    tv = 0.5*np.abs(emp - ideal).sum()
    noise = 0.5*np.sqrt(2/(math.pi*c.sum()))*np.sqrt(ideal*(1-ideal)).sum()  # expected TV from shots alone
    print(f"steps={st}: TV(sampled, exact-evolution QPE) = {tv:.4f}   (shot-noise level ~{noise:.4f});"
          f" p46 {emp[46]:.4f} vs {ideal[46]:.4f}, p47 {emp[47]:.4f} vs {ideal[47]:.4f}")
# --- energy from the sampled register: conditional ML over a window around the peak
def fit(counts, lo=40, hi=53):
    ms = range(lo, hi)
    def ll(ph):
        ps = np.array([F(ph - m/N) for m in ms]); ps /= ps.sum()
        return float(np.dot(counts[lo:hi], np.log(ps)))
    a, b = 0.178, 0.184
    for _ in range(100):
        x, y = a + (b-a)/3, b - (b-a)/3
        a, b = (x, b) if ll(x) < ll(y) else (a, y)
    return -2*math.pi*(a+b)/2/t
print(f"fit of the exact-evolution distribution itself: dE = {fit(ideal*1e6) - E[0]:+.1e}")
for st in map(int, sys.argv[1:]):
    c = np.zeros(N)
    for r in json.load(open(f'sim{st}.json'))['data']['samples']['counts']: c[r['index']] = r['count']
    print(f"steps={st}: E_QPE = {fit(c):.6f}  dE = {fit(c) - E[0]:+.2e}")
