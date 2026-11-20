OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h q[0];
h q[1];
cu(0.3, 0.5, 0.7, 0.9) q[0], q[1];
