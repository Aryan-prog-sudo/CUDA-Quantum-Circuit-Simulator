#pragma once
#include <complex>
#include <vector>

//Single-threaded CPU version, used to check the GPU results and measure the speed-up
struct CpuRegister{
    std::vector<std::complex<float>> State;
    int NumQubits = 0;

    void ApplyGate(int Qubit, std::complex<float> m00, std::complex<float> m01, std::complex<float> m10, std::complex<float> m11);
    void H(int Qubit);
    void Z(int Qubit);
    void HAll();
    void Cnot(int Control, int Target);
    void FlipPhase(long long MarkedState);
    void FlipAllButZero();
};

CpuRegister CreateCpuRegister(int NumQubits);
