OPENQASM 3.0;
include "stdgates.inc";
gate entangle _gate_q_0, _gate_q_1 {
  h _gate_q_0;
  cx _gate_q_0, _gate_q_1;
}
gate zzphase(_gate_p_0) _gate_q_0, _gate_q_1 {
  cx _gate_q_0, _gate_q_1;
  rz(0.37) _gate_q_1;
  cx _gate_q_0, _gate_q_1;
}
gate nested _gate_q_0, _gate_q_1, _gate_q_2 {
  entangle _gate_q_0, _gate_q_1;
  ccx _gate_q_0, _gate_q_1, _gate_q_2;
}
qubit[3] q;
entangle q[0], q[1];
zzphase(0.37) q[1], q[2];
nested q[2], q[0], q[1];
