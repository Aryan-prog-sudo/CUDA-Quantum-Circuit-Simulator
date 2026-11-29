#pragma once

//Templates so the exact same circuit runs on both GpuRegister and CpuRegister

//GHZ state: H on qubit 0, then CNOT from qubit 0 to every other qubit
template <typename Register>
void BuildGhz(Register& Reg){
    Reg.H(0);
    for(int q=1;q<Reg.NumQubits;q++) Reg.Cnot(0, q);
}

//Grover search for one marked state
template <typename Register>
void BuildGrover(Register& Reg, long long MarkedState, int Iterations){
    Reg.HAll();//Uniform superposition over all states
    for(int k=0;k<Iterations;k++){
        Reg.FlipPhase(MarkedState);//Oracle
        Reg.HAll();//Diffusion = H (2|0><0| - I) H
        Reg.FlipAllButZero();
        Reg.HAll();
    }
}

//Benchmark circuit: each layer is H on every qubit, a CNOT chain, and Z on even qubits
template <typename Register>
void BuildBenchmarkCircuit(Register& Reg, int Layers){
    for(int l=0;l<Layers;l++){
        for(int q=0;q<Reg.NumQubits;q++) Reg.H(q);
        for(int q=0;q+1<Reg.NumQubits;q++) Reg.Cnot(q, q+1);
        for(int q=0;q<Reg.NumQubits;q+=2) Reg.Z(q);
    }
}
