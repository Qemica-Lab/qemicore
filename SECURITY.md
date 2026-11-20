# Security policy

## Supported versions

Qemicore has not cut a release yet. Fixes land on `main`; once releases exist,
the latest release is the supported one.

## Reporting a vulnerability

Report it privately through GitHub: on the repository page, **Security →
Report a vulnerability**
(<https://github.com/Qemica-Lab/qemicore/security/advisories/new>). Do not
open a public issue for a suspected vulnerability.

Include what you can of:

- the version or commit, the platform, and how the binary was built;
- the input that triggers the problem (a job file, a structure file, a
  database, a served request) or the steps to reproduce it;
- what you observed and what you expected.

You should get an acknowledgement within a week. A confirmed report is fixed
on `main`, and the advisory is published with the fix; you are credited unless
you ask not to be.

## What counts

Qemicore reads files and requests it did not write: job documents, structure
files (XYZ, POSCAR, CIF), basis and pseudopotential files, result databases,
replay capsules, and, under `qemicore serve` and `qemicore worker`, requests
from the network. A crash is a bug; these are security reports:

- memory unsafety, or code execution, from any input;
- a served or worker endpoint that reads or writes outside the directories it
  was given, or that acts for a caller its configuration should have refused;
- a result, replay capsule or provenance record that verifies although its
  content was altered;
- a vulnerable dependency reachable from the shipped binary (`qemicore sbom`
  lists what is compiled in).

The network surfaces state their own limits, and a report should say which
setting it concerns:

- `qemicore serve --http` listens on loopback only unless `--allow-remote` is
  given, and every request carries a bearer token. A way past either is a
  vulnerability.
- `qemicore worker` and its coordinator speak plain TCP. Their session token
  guards against accidental cross-talk between runs; it is not authentication
  and the traffic is not encrypted. They are meant for a trusted network, and
  reaching a worker on an untrusted one is outside what they were designed
  for.

A wrong number is not a security issue. Report it as an ordinary issue with
the job that produced it.
