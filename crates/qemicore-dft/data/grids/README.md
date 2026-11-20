# Vendored Lebedev–Laikov quadrature rules

`lebedev-laikov.txt` holds the 32 Lebedev rules on the unit sphere that
`qemicore_dft::grid::lebedev` builds its angular grids from: degrees 3 to 131,
6 to 5810 points. It is embedded in the executable at compile time.

## What is stored

A Lebedev rule is invariant under the octahedral group with inversion, so it
is determined by one generator and one weight per orbit of that group. The
file stores exactly that and nothing else: 1319 lines for 46 976 points.

```
rule <degree> <points>
vertex  <w>            6 points  (0, 0, 1)
edge    <w>           12 points  (0, 1, 1)/sqrt(2)
corner  <w>            8 points  (1, 1, 1)/sqrt(3)
face    <a> <w>       24 points  (a, a, sqrt(1 - 2a^2))
plane   <a> <w>       24 points  (0, a, sqrt(1 - a^2))
general <a> <b> <w>   48 points  (a, b, sqrt(1 - a^2 - b^2))
```

An orbit is every distinct signed permutation of its generator. Weights are
normalised to sum to one over a rule; the reader multiplies by 4π. Numbers are
the shortest decimal strings that parse back to the same binary64 value.

## Where the numbers come from

The rules are those of

- V. I. Lebedev and D. N. Laikov, "A quadrature formula for the sphere of the
  131st algebraic order of accuracy", Doklady Mathematics 59, 477–481 (1999),

and the earlier papers it collects, as the routines the numbers were read
through cite them: Lebedev, Comput. Math. Math. Phys. 15, 44–51 (1975) and
16, 10–24 (1976); Lebedev, Siberian Math. J. 18, 99–107 (1977); Lebedev and
Skorokhodov, Russian Acad. Sci. Dokl. Math. 45, 587–592 (1992); Lebedev,
Russian Acad. Sci. Dokl. Math. 50, 283–286 (1995). None of these papers was
opened for this file. The generators and weights are mathematical constants:
each rule is the solution of the moment equations for its orbit structure.

They were **not** transcribed from the paper or copied from a source file.
On 2026-11-16 each rule was built with PySCF 2.13.0's
`pyscf.dft.LebedevGrid.MakeAngularGrid(n)` — a Python port, by way of Gerald
Knizia's C++ and Christoph van Wüllen's Fortran, of Laikov's original C
routines, distributed with Laikov's permission to make them publicly available
(the header of that file; PySCF is Apache-2.0) — and the resulting point set
was reduced to one generator per orbit by `extract_lebedev.py` in this
directory: points are grouped by their sorted absolute coordinates, the orbit
type is read from the pattern of zeros and repeats, and the weight is checked
to be constant over the orbit. The script then re-expands every orbit with
its own code and requires the result to match the original point set to
`1e-15` in every coordinate and weight; all 32 rules pass (largest deviation
`1.1e-16`). It writes `lebedev-laikov-body.txt` beside itself, which is this
file without its comment header.

So the file contains no text from any other program: only the numbers the
published rules consist of, in a format of this project's own.

## What the code does not take on trust

`crates/qemicore-dft/src/grid/lebedev/tests.rs` expands every rule from this
file and checks, with no reference to PySCF:

- every real spherical harmonic of degree up to the rule's stated degree
  integrates to its exact value (√(4π) for Y₀₀, zero otherwise) to `2e-13`;
- some harmonic of the next degree does not, so the stated degree is exact;
- the point set is invariant, weights included, under the generators of the
  octahedral group;
- weights sum to 4π and directions are unit vectors;
- the point counts are the published ones.

A wrong digit in any generator or weight fails the first of these.

## Negative weights

Three of the rules carry a negative weight: degree 13 (74 points), degree 25
(230 points) and degree 27 (266 points). They are stored and verified like the
others, and the grid builder never selects them
(`qemicore_dft::grid::lebedev::at_least`).

## Regenerating

```
python extract_lebedev.py          # needs PySCF; writes lebedev-laikov-body.txt
```

and prepend the comment header of `lebedev-laikov.txt`.
