# COSMO-SAC data: a published worked example and a log P set

| File | Content |
|---|---|
| `ethanol-dmol3.cosmo` | A DMol3 (VWN-BP/DNP) ideal-conductor surface of ethanol: atoms, cavity area and volume, and 371 segments (position in Bohr, charge, area in Å², σ, potential). |
| `logp-set.xyz` | 18 H/C/O molecules (water as solvent, 17 with an experimental log K_ow): PubChem 3D conformer coordinates (Å), each frame tagged with name, PubChem CID, log K_ow, its primary source and the train/held-out split of the refit. |
| `LICENSE-NIST-COSMOSAC.txt` | The source repository's licence, unchanged. |
| `ethanol-dmol3.sigma` | The COSMO-SAC 2010 three-way σ-profile (NHB, OH, OT; 51 points each, Å²) that the benchmark implementation computes from that surface, with its JSON metadata header (Hsieh averaging, `r_av = √(7.25/π)` Å, `f_decay = 3.57`). |

Read by `crates/qemicore-solv/tests/cosmosac.rs`, which reproduces the
published profile from the published surface (worst deviation 1.3e-13 Å²)
with qemicore's clean-room implementation in `qemicore_solv::cosmosac`, and
refits two COSMO-SAC constants to the log P set (the ignored release test
`refit_sigma_scale_on_the_logp_set`). `logp-set.xyz` is also embedded by
`crates/qemicore-workflow/src/cosmosac.rs`: a COSMO-SAC job
(`method.continuum.conductor.cosmosac`) converges its water and 1-octanol
for `log_p`, and any of its molecules named as a mixture component, at the
job's own level from these coordinates.

## Source of the ethanol files

The NIST benchmark COSMO-SAC repository of I. H. Bell, E. Mickoleit,
C.-M. Hsieh, S.-T. Lin, J. Vrabec, C. Breitkopf and A. Jäger, "A Benchmark
Open-Source Implementation of COSMO-SAC", J. Chem. Theory Comput. 16, 2635
(2020).

- Repository: <https://github.com/usnistgov/COSMOSAC>, commit
  `1b82456be38026719b16cad4076109bef3fcb309` (master on 2026-11-09).
- Files: `profiles/DMol3_TEST/LFQSCWFLJHTTHZ-UHFFFAOYSA-N.cosmo` and
  `profiles/DMol3_TEST/LFQSCWFLJHTTHZ-UHFFFAOYSA-N.sigma` (LFQSCWFLJHTTHZ is
  ethanol's InChIKey), renamed here; contents unchanged.
- Downloaded 2026-11-09 from `raw.githubusercontent.com`.
- SHA-256 as downloaded and as committed:
  - `ethanol-dmol3.cosmo`: `dfc622dd5229fcb3c1a20332997d1afec6c2e641e051b1aa7e8d9f702409d826`
  - `ethanol-dmol3.sigma`: `9dec4d1a72f86a0ce6aff620bf90ab1f2fc2afbb626c4503c74780318326be6d`
- Licence: the repository's `LICENSE` (SHA-256
  `6d7ce940d10c2d4582fb1e5cba72cbaca4d91a0febf0237b21714cb06b8a112d`) is
  MIT-style, "Copyright 2018* United States Secretary of Commerce, NIST", and
  the README states the work is "not subject to copyright in the USA. Foreign
  Rights Reserved, Secretary of Commerce". The licence text is vendored
  unchanged beside the data as `LICENSE-NIST-COSMOSAC.txt`, as its terms
  require for copies.
- The repository's README excludes the `.cosmo` databases in `profiles/UD`
  and `profiles/VT2005` from that licence (academic, non-commercial use, no
  redistribution). Qemicore uses **none** of those files; the two files here
  are from `profiles/DMol3_TEST`, which the README does not exclude.
- No code from the repository was read, copied or vendored. The equations
  and constants were implemented from the paper (PMC full text,
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC7675222/>). Downloading
  public COSMO-RS parameter and validation data with provenance was approved
  on 2026-11-09.

## Source of `logp-set.xyz`

- Coordinates: PubChem's computed 3D conformer of each compound (one
  conformer, as PubChem serves it), from
  `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/<CID>/record/SDF?record_type=3d`,
  downloaded 2026-11-09. Only the atom block (element, x, y, z) is kept,
  rounded to 1e-4 Å; atom order is PubChem's. SHA-256 of each SDF as
  downloaded:
  - CID 962: `d2a461029bdb50b95d0c1cbf5e0e99b291650928814ea052a4325cd17986a725`
  - CID 957: `4eb740b2c44b3b48384fcc9004c772886c0fc47ca0367bca0c4be83fe0a578bb`
  - CID 887: `cb6dc7d13cca49cc0d8b2f538b50e7bca2de71795bfac9ddf4f504fa9a048a98`
  - CID 1031: `b806449e718a4d2238947a27cace84c0842cf329e28b627becf2eb690f75948e`
  - CID 263: `1249714bfa054eebbd2c61a1c7dfd7d07d68d73490ec1b905c710c6688f9652f`
  - CID 180: `5e5894889be6e682e40d9856c85e8c7bb9d4ca4363fc58ba592c6e9394097b1a`
  - CID 3283: `b5595351e78966f853db599610cfc4d2d9d98b85a6b6cf8f0fa0f82e83ae7e88`
  - CID 8857: `97cf5a209b3826a075dc1c7fe58e45608e1a2c15ca9bc0002f52857fed8b08b8`
  - CID 241: `9e7a466d5af292b9f14ca581ee00edf1d3a2902d6ecc9123bb9a8eb5137ae998`
  - CID 176: `eeba1d30cae5987faebf21712dbbfbebc357f94309e0652fd12841aaf85f257c`
  - CID 8028: `2cc66042f30c2da7a2e5c1cde7953e5acb2995a33d41453c48946c3002a674f3`
  - CID 702: `556629dd55a76e8a2487768493ea50275fe5aebdae41a42a6e70c85548b89a4d`
  - CID 3776: `d4d130bc911c02f7431d9049fc9e8c8e9983c76087954c2edd3cb6e0760f294f`
  - CID 6276: `36cb82a4763504cca26462619f03484935dfa677588100ef80b02dacb0db29ce`
  - CID 6569: `55f9d1226c2edfe52f487160a06585c0ffc3c6a619f05fd4748f476694f8d35b`
  - CID 6584: `e6004360aa8e9f54b6f6f5f63abe80edf47d834e3309b5b34795479923511a46`
  - CID 1140: `5802cdb25748f14ff35179a8f477a1f15e9a366a9f636d0a66bd3ccfc1bac1b2`
  - CID 996: `4bf43e1329cd7994f9ada1af5586d52a1377ea013d81858870cadb7ccc86415c`
- log K_ow: the Hazardous Substances Data Bank (HSDB) value shown on each
  compound's PubChem "LogP" section (PUG-View, heading `LogP`, downloaded
  2026-11-09). HSDB's primary source is C. Hansch, A. Leo and D. Hoekman,
  *Exploring QSAR: Hydrophobic, Electronic, and Steric Constants*, ACS
  (1995), for every value except 1-pentanol, whose HSDB entry cites J.
  Sangster's LOGKOW databank (1994); the tag `source=` records which. Water
  has no value in HSDB (its PubChem LogP entry is HMDB's, not used); its log
  P is not part of the fit.
- Terms: NCBI's policy page (<https://www.ncbi.nlm.nih.gov/home/about/policies/>,
  read 2026-11-09) states "NCBI itself places no restrictions on the use or
  distribution of the data contained therein", while noting that submitters
  may claim rights in parts of it; the computed conformers are NCBI's own, and HSDB
  is a U.S. National Library of Medicine database. The log K_ow numbers are
  measured physical constants with the attribution above.
- Split: nine training molecules (methanol, 1-propanol, 1-butanol, acetone,
  diethyl ether, ethyl acetate, benzene, acetic acid, tetrahydrofuran) and
  eight held out (1-octanol, ethanol, 2-propanol, 1-pentanol, butanone,
  methyl acetate, toluene, phenol), fixed before any fit was run.
- SHA-256 of `logp-set.xyz` as committed:
  `993e3435194e0c81e913a2c3f5ab66fff7cf57e2c3aee09883e8349fc737eca0`.
