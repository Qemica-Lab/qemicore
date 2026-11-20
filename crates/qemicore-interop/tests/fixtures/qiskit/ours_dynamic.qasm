OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c[0] = measure q[0];
reset q[0];
if (c[0] == 1) { x q[1]; }
if (c[0] == 1) { rz(0.25) q[0]; }
c[1] = measure q[1];
