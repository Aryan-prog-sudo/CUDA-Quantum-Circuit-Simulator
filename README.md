# CUDA Quantum Circuit Simulator

## Project Description
This project simulates quantum circuits on an NVIDIA GPU using a
state-vector simulator written with custom CUDA kernels. A register of
n qubits is described by 2^n complex amplitudes. All of them are stored
in GPU memory for the whole run, and every quantum gate is a CUDA kernel
that updates all amplitudes in parallel. Simulating quantum circuits is
a very data-parallel problem: a 24-qubit register already has about
16.7 million amplitudes that every gate has to touch.

Three circuits are included:
1. GHZ state: H on qubit 0, then CNOT from qubit 0 to every other qubit.
   All qubits become entangled, so measuring gives only |00...0> or
   |11...1>, about 50% each.
2. Grover search: finds one marked state among 2^n states in about
   (pi/4)*sqrt(2^n) iterations, instead of checking every state.
3. Benchmark: layers of H on every qubit, a CNOT chain and Z gates,
   run for register sizes from 10 to 24 qubits in a single execution.
   Each size is also run on the CPU to measure the speed-up.

GPU kernels:
- SingleQubitGateKernel: applies a 2x2 gate matrix (H or Z) to one
  qubit. The two amplitudes a gate mixes differ only in that qubit's
  bit, so each thread takes one such pair. InsertZeroBit maps thread k
  to its pair, so no two threads touch the same amplitude and no
  atomics are needed. 2^(n-1) threads per gate.
- CnotKernel: same pairing on the target qubit, the pair is swapped only
  if the control bit is 1.
- FlipPhaseKernel: the Grover oracle, negates the marked state.
- FlipAllButZeroKernel: negates every amplitude except |00...0>. With
  H on all qubits before and after, this is the Grover diffusion step.
- ProbabilityKernel + Thrust: computes |amplitude|^2 for every state,
  then thrust::inclusive_scan builds the cumulative distribution and
  thrust::upper_bound picks a state for every simulated measurement,
  all on the GPU.

A single-threaded CPU version of the same simulator runs the same
circuits (the circuits are templates used by both). Every amplitude is
compared with the GPU result to check correctness. GPU time is measured
using CUDA events and CPU time using std::chrono.

## Development Environment
This project was developed and run on my own PC, not in the Coursera
lab environment.
- GPU: NVIDIA GeForce RTX 5070
- OS: Windows with WSL2 Ubuntu
- CUDA Toolkit 12.8 or newer (needed for RTX 50 series GPUs)
- Language: CUDA C++17. The only library used is Thrust, which comes
  with the CUDA Toolkit.

See INSTALL for setup steps.

## Code Organization
bin/ - Holds the compiled executable qsim.exe, built by make.

src/ - Holds the source code:
  main.cu            Command line argument parsing, timing, the CPU
                     check, CSV output and the three run modes
  gpu_register.cuh   GpuRegister struct and GPU function declarations
  gpu_register.cu    The CUDA kernels, the GpuRegister gates and the
                     GPU measurement step (Thrust)
  cpu_register.h     CpuRegister struct, the CPU reference simulator
  cpu_register.cpp   CPU versions of the same gates
  circuits.h         GHZ, Grover and benchmark circuits, written as
                     templates so the same code runs on GPU and CPU

results/ - Holds the output CSV files: ghz_counts.csv,
grover_counts.csv and benchmark.csv.

logs/ - Holds run_log.txt, the console output of run.sh.

README.md - Description of the project.

INSTALL - Instructions for installing and running the project.

Makefile - Builds the project using nvcc.

run.sh - Builds and runs all three circuits and saves the console
output to logs/run_log.txt.

## How to Run
    bash run.sh

Or run the executable directly:

    ./bin/qsim.exe --circuit ghz --qubits 20 --shots 2000
    ./bin/qsim.exe --circuit grover --qubits 12 --target 42 --shots 2000
    ./bin/qsim.exe --circuit bench --qubits 24 --layers 5 --cpu-max-qubits 22

Command line arguments:
--circuit NAME        ghz, grover or bench (default: ghz)
--qubits N            Number of qubits, for bench the largest size
                      (default: ghz 20, grover 12, bench 24)
--target K            Marked state for Grover search (default: 42)
--shots S             Number of simulated measurements (default: 1000)
--layers L            Layers in the benchmark circuit (default: 5)
--cpu-max-qubits N    Skip the CPU check above N qubits (default: 22)
--no-verify           Do not run the CPU reference
--seed X              Random seed for measurements (default: 2026)
--output DIR          Folder for the CSV files (default: results)
--help                Shows usage

## Proof of Execution
- logs/run_log.txt: console output of a full run, including the GPU
  name, measured states, GPU and CPU times and the PASS/FAIL check
- results/ghz_counts.csv: measured states of the GHZ circuit
- results/grover_counts.csv: measured states of the Grover search
- results/benchmark.csv: GPU time, CPU time, speed-up and maximum
  amplitude error for every register size, all from a single run

## Results
GPU: NVIDIA GeForce RTX 5070
GHZ (20 qubits) measured states:
Grover (12 qubits, target 42) P(target):
Benchmark speed-up at 22 qubits:
Largest register simulated (qubits):
CPU check:

## Lessons Learned
- Memory doubles with every qubit (8 bytes per amplitude), so 30 qubits
  already need 8 GB. Memory, not compute, is the real limit of
  state-vector simulation.
- Each gate is a separate kernel launch, so for small registers the
  launch overhead is larger than the actual work and the GPU gains
  little. The GPU only pulls ahead once the register has millions of
  amplitudes.
- A warm-up circuit is run before the main work so one-time CUDA
  initialisation is not counted in the timings.
- The cumulative distribution used for measurements is computed in
  double precision. A float prefix sum over millions of values loses
  accuracy near the end.

## Next Steps
- Fuse several gates into one kernel to cut down on kernel launches and
  memory traffic.
- Use shared memory for gates on the low qubits.
- Add rotation gates (RX, RY, RZ) and the Quantum Fourier Transform,
  and compare with NVIDIA cuQuantum (cuStateVec).
