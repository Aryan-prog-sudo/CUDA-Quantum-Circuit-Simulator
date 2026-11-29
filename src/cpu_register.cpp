#include "cpu_register.h"
#include <utility>

using namespace std;

constexpr float InvSqrt2 = 0.70710678118654752f;

void CpuRegister::ApplyGate(int Qubit, complex<float> m00, complex<float> m01, complex<float> m10, complex<float> m11){
    long long Stride = 1LL<<Qubit;
    long long Size = static_cast<long long>(State.size());
    for(long long i0=0;i0<Size;i0++){
        if(i0&Stride) continue;//Visit each pair once, from its 0 side
        long long i1 = i0|Stride;
        complex<float> a0 = State[i0];
        complex<float> a1 = State[i1];
        State[i0] = (m00*a0)+(m01*a1);
        State[i1] = (m10*a0)+(m11*a1);
    }
}

void CpuRegister::H(int Qubit){
    ApplyGate(Qubit, InvSqrt2, InvSqrt2, InvSqrt2, -InvSqrt2);
}

void CpuRegister::Z(int Qubit){
    ApplyGate(Qubit, 1.0f, 0.0f, 0.0f, -1.0f);
}

void CpuRegister::HAll(){
    for(int q=0;q<NumQubits;q++) H(q);
}

void CpuRegister::Cnot(int Control, int Target){
    long long ControlBit = 1LL<<Control;
    long long TargetBit = 1LL<<Target;
    long long Size = static_cast<long long>(State.size());
    for(long long i0=0;i0<Size;i0++){
        if((i0&ControlBit) && !(i0&TargetBit)) swap(State[i0], State[i0|TargetBit]);
    }
}

void CpuRegister::FlipPhase(long long MarkedState){
    State[MarkedState] = -State[MarkedState];
}

void CpuRegister::FlipAllButZero(){
    for(size_t i=1;i<State.size();i++) State[i] = -State[i];
}

CpuRegister CreateCpuRegister(int NumQubits){
    CpuRegister Reg;
    Reg.NumQubits = NumQubits;
    Reg.State.assign(1LL<<NumQubits, complex<float>(0.0f, 0.0f));
    Reg.State[0] = 1.0f;
    return Reg;
}
