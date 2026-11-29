#include "gpu_register.cuh"
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace std;

constexpr int BlockSize = 256;
constexpr float InvSqrt2 = 0.70710678118654752f;

void CheckCuda(cudaError_t Error, const char* Message){
    if(Error!=cudaSuccess){
        fprintf(stderr, "CUDA error in %s: %s\n", Message, cudaGetErrorString(Error));
        exit(EXIT_FAILURE);
    }
}

static int NumBlocks(long long NumThreads){
    return static_cast<int>((NumThreads+BlockSize-1)/BlockSize);
}

//==================== Device helpers ====================

__device__ float2 ComplexMul(float2 a, float2 b){
    return make_float2((a.x*b.x)-(a.y*b.y), (a.x*b.y)+(a.y*b.x));
}

__device__ float2 ComplexAdd(float2 a, float2 b){
    return make_float2(a.x+b.x, a.y+b.y);
}

//Inserts a 0 bit at position Bit of Value, e.g. Value=0b111, Bit=1 gives 0b1101
//Thread k uses this to find the first index of the k-th amplitude pair
__device__ long long InsertZeroBit(long long Value, int Bit){
    long long LowMask = (1LL<<Bit)-1;
    return ((Value>>Bit)<<(Bit+1))|(Value&LowMask);
}

//==================== Kernels ====================

//Sets the register to |00...0>, one thread per amplitude
__global__ void InitKernel(float2* State, long long Size){
    long long i = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=Size) return;
    if(i==0) State[i] = make_float2(1.0f, 0.0f);
    else State[i] = make_float2(0.0f, 0.0f);
}

//Applies the 2x2 gate [[m00, m01], [m10, m11]] to one qubit
//Each thread owns one pair (i0, i1) that differs only in that qubit,
//so no two threads ever touch the same amplitude
__global__ void SingleQubitGateKernel(float2* State, long long NumPairs, int Qubit, float2 m00, float2 m01, float2 m10, float2 m11){
    long long Pair = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(Pair>=NumPairs) return;
    long long i0 = InsertZeroBit(Pair, Qubit);
    long long i1 = i0|(1LL<<Qubit);
    float2 a0 = State[i0];
    float2 a1 = State[i1];
    State[i0] = ComplexAdd(ComplexMul(m00, a0), ComplexMul(m01, a1));
    State[i1] = ComplexAdd(ComplexMul(m10, a0), ComplexMul(m11, a1));
}

//CNOT: same pairing on the target qubit, swap the pair only if the control bit is 1
__global__ void CnotKernel(float2* State, long long NumPairs, int Control, int Target){
    long long Pair = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(Pair>=NumPairs) return;
    long long i0 = InsertZeroBit(Pair, Target);
    if(((i0>>Control)&1)==0) return;
    long long i1 = i0|(1LL<<Target);
    float2 Temp = State[i0];
    State[i0] = State[i1];
    State[i1] = Temp;
}

//Grover oracle: negates the amplitude of the marked state
__global__ void FlipPhaseKernel(float2* State, long long MarkedState){
    float2 a = State[MarkedState];
    State[MarkedState] = make_float2(-a.x, -a.y);
}

//Negates every amplitude except |00...0>, used in the Grover diffusion step
__global__ void FlipAllButZeroKernel(float2* State, long long Size){
    long long i = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i==0||i>=Size) return;
    float2 a = State[i];
    State[i] = make_float2(-a.x, -a.y);
}

//Probability of each basis state, |amplitude|^2
//Stored as double so the prefix sum over millions of values stays accurate
__global__ void ProbabilityKernel(const float2* State, double* Probabilities, long long Size){
    long long i = static_cast<long long>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=Size) return;
    float2 a = State[i];
    Probabilities[i] = (static_cast<double>(a.x)*a.x)+(static_cast<double>(a.y)*a.y);
}

//==================== GpuRegister ====================

void GpuRegister::H(int Qubit){
    float2 h = make_float2(InvSqrt2, 0.0f);
    float2 MinusH = make_float2(-InvSqrt2, 0.0f);
    SingleQubitGateKernel<<<NumBlocks(Size/2), BlockSize>>>(d_State, Size/2, Qubit, h, h, h, MinusH);
}

void GpuRegister::Z(int Qubit){
    float2 One = make_float2(1.0f, 0.0f);
    float2 Zero = make_float2(0.0f, 0.0f);
    float2 MinusOne = make_float2(-1.0f, 0.0f);
    SingleQubitGateKernel<<<NumBlocks(Size/2), BlockSize>>>(d_State, Size/2, Qubit, One, Zero, Zero, MinusOne);
}

void GpuRegister::HAll(){
    for(int q=0;q<NumQubits;q++) H(q);
}

void GpuRegister::Cnot(int Control, int Target){
    CnotKernel<<<NumBlocks(Size/2), BlockSize>>>(d_State, Size/2, Control, Target);
}

void GpuRegister::FlipPhase(long long MarkedState){
    FlipPhaseKernel<<<1, 1>>>(d_State, MarkedState);
}

void GpuRegister::FlipAllButZero(){
    FlipAllButZeroKernel<<<NumBlocks(Size), BlockSize>>>(d_State, Size);
}

GpuRegister CreateGpuRegister(int NumQubits){
    GpuRegister Reg;
    Reg.NumQubits = NumQubits;
    Reg.Size = 1LL<<NumQubits;
    CheckCuda(cudaMalloc(&Reg.d_State, Reg.Size*sizeof(float2)), "cudaMalloc state");
    InitKernel<<<NumBlocks(Reg.Size), BlockSize>>>(Reg.d_State, Reg.Size);
    CheckCuda(cudaGetLastError(), "InitKernel");
    return Reg;
}

void FreeGpuRegister(GpuRegister& Reg){
    cudaFree(Reg.d_State);
    Reg.d_State = nullptr;
}

vector<float2> CopyStateToHost(const GpuRegister& Reg){
    vector<float2> HostState(Reg.Size);
    CheckCuda(cudaMemcpy(HostState.data(), Reg.d_State, Reg.Size*sizeof(float2), cudaMemcpyDeviceToHost), "cudaMemcpy DeviceToHost");
    return HostState;
}

//Measurement entirely on the GPU:
//1) |amplitude|^2 per state  2) prefix sum with Thrust (CDF)
//3) binary search of each random number in the CDF with Thrust
vector<long long> SampleMeasurements(const GpuRegister& Reg, int Shots, unsigned long long Seed){
    thrust::device_vector<double> Cdf(Reg.Size);
    ProbabilityKernel<<<NumBlocks(Reg.Size), BlockSize>>>(Reg.d_State, thrust::raw_pointer_cast(Cdf.data()), Reg.Size);
    CheckCuda(cudaGetLastError(), "ProbabilityKernel");
    thrust::inclusive_scan(thrust::device, Cdf.begin(), Cdf.end(), Cdf.begin());

    double Total = Cdf.back();
    mt19937_64 Rng(Seed);
    uniform_real_distribution<double> Uniform(0.0, Total);
    vector<double> HostRandoms(Shots);
    for(double& r: HostRandoms) r = Uniform(Rng);

    thrust::device_vector<double> Randoms(HostRandoms.begin(), HostRandoms.end());
    thrust::device_vector<long long> Indices(Shots);
    thrust::upper_bound(thrust::device, Cdf.begin(), Cdf.end(), Randoms.begin(), Randoms.end(), Indices.begin());

    vector<long long> Samples(Shots);
    thrust::copy(Indices.begin(), Indices.end(), Samples.begin());
    for(long long& s: Samples){
        if(s>=Reg.Size) s = Reg.Size-1;//Guard against rounding at the very top of the CDF
    }
    return Samples;
}
