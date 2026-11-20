OPENQASM 3.0;
include "stdgates.inc";
qubit[2] a;
qubit[1] b;
h a[0];
cx a[0], b[0];
ry(0.3) a[1];
cz a[1], b[0];
