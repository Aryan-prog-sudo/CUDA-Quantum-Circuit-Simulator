#pragma once
#include <cuda_runtime.h>
#include <vector>

//Exits the program with a message if a CUDA call failed
void CheckCuda(cudaError_t Error, const char* Message);

//The amplitudes live in GPU memory for the whole circuit, every gate is one kernel launch
struct GpuRegister{
    float2* d_State = nullptr;
    int NumQubits = 0;
    long long Size = 0;

    void H(int Qubit);
    void Z(int Qubit);
    void HAll();
    void Cnot(int Control, int Target);
    void FlipPhase(long long MarkedState);
    void FlipAllButZero();
};

GpuRegister CreateGpuRegister(int NumQubits);
void FreeGpuRegister(GpuRegister& Reg);
std::vector<float2> CopyStateToHost(const GpuRegister& Reg);

//Simulates measuring all qubits Shots times and returns the measured state for every shot
std::vector<long long> SampleMeasurements(const GpuRegister& Reg, int Shots, unsigned long long Seed);
