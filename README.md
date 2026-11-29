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
   run for many register sizes in a single execution. Each size is
   also run on the CPU to measure the speed-up.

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
- GPU: NVIDIA GeForce RTX 5070 (Blackwell, compute capability 12.0,
  48 SMs, 12 GB GDDR7, 48 MB L2 cache, 672 GB/s memory bandwidth)
- OS: Windows with WSL2 Ubuntu
- CUDA Toolkit 13.3 (nvcc V13.3.73). RTX 50 series GPUs need CUDA 12.8
  or newer.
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

run_summary_screenshot.png - Screenshot of the full run on the RTX 5070.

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
- run_summary_screenshot.png: terminal screenshot showing nvidia-smi,
  nvcc --version, a full "bash run.sh" (build + all three circuits),
  then two extra runs: a 14-qubit Grover search and a benchmark up
  to 26 qubits.
- logs/run_log.txt: console output of "bash run.sh", including the GPU
  name, measured states, GPU and CPU times and the PASS/FAIL checks.
- results/ghz_counts.csv: measured states of the 20-qubit GHZ circuit
  (from run.sh).
- results/grover_counts.csv: measured states of the 14-qubit Grover
  search for state 1000 (from the extra run at the bottom of the
  screenshot, which overwrote the 12-qubit file from run.sh).
- results/benchmark.csv: GPU time, CPU time, speed-up and maximum
  amplitude error for 10 to 26 qubits, all from a single execution
  (from the extra benchmark run at the bottom of the screenshot).

## Results
GPU: NVIDIA GeForce RTX 5070. All CPU checks passed with a maximum
amplitude difference of 0.

GHZ state (20 qubits, 1,048,576 amplitudes, 2000 shots)
- Measured |00...0> 1033 times and |11...1> 967 times, nothing else
- GPU 0.220 ms, CPU 12.509 ms, speed-up 57x

Grover search
| Qubits | Target | Iterations | Gates | P(target) | Shots on target | GPU ms | CPU ms | Speed-up |
|---|---|---|---|---|---|---|---|---|
| 12 | 42 | 50 | 1312 | 0.999912 | 2000 / 2000 | 18.918 | 7.221 | 0.4x |
| 14 | 1000 | 100 | 3014 | 0.999917 | 5000 / 5000 | 22.968 | 75.198 | 3.3x |

Benchmark (5 layers, from run.sh)
| Qubits | Amplitudes | Gates | GPU ms | CPU ms | Speed-up |
|---|---|---|---|---|---|
| 10 | 1,024 | 120 | 1.801 | 0.160 | 0.1x |
| 12 | 4,096 | 145 | 1.919 | 0.669 | 0.3x |
| 14 | 16,384 | 170 | 4.038 | 2.925 | 0.7x |
| 16 | 65,536 | 195 | 1.331 | 13.835 | 10.4x |
| 18 | 262,144 | 220 | 2.013 | 66.239 | 32.9x |
| 20 | 1,048,576 | 245 | 3.284 | 297.230 | 90.5x |
| 22 | 4,194,304 | 270 | 5.443 | 1311.846 | 241.0x |
| 24 | 16,777,216 | 295 | 118.260 | skipped | - |

Largest register simulated: 26 qubits (67,108,864 amplitudes, 512 MB)
with 320 gates in 496.93 ms.

The speed-ups are measured against a single-threaded CPU version.

## Lessons Learned
- The GPU only pays off for large registers. Up to 14 qubits the GPU
  was slower than the CPU, but the speed-up grew to 10x at 16 qubits,
  90x at 20 qubits and 241x at 22 qubits.
- Small circuits are limited by kernel launch overhead, not by the
  maths. Every gate is a separate kernel launch, and the 12-qubit
  Grover search took about 14 microseconds per gate on the GPU, which
  is more than the CPU needs to update 4096 amplitudes. The same search
  at 14 qubits was already 3.3x faster on the GPU. Small-size timings
  also change from run to run (10 qubits took 1.8 ms in one run and
  2.9 ms in another) because launch overhead and GPU clock speeds
  dominate at that size.
- The L2 cache has a huge effect. At 22 qubits the state is 32 MB and
  fits in the 48 MB L2 cache, so the kernels moved about 14.6 GB in
  5.4 ms (about 2.7 TB/s). At 24 qubits the state is 128 MB and no
  longer fits, so every gate goes to GPU memory: the time jumped from
  5.4 ms to 118 ms for only 4x more data. At 24 and 26 qubits the
  kernels reached about 540-556 GB/s, which is around 80% of the
  RTX 5070's 672 GB/s peak memory bandwidth. The kernels are memory
  bound and already close to the hardware limit.
- The GPU and CPU results matched exactly (difference 0), because
  both do the same float operations in the same order.
- Memory doubles with every qubit (8 bytes per amplitude). 26 qubits
  needed 512 MB and 30 qubits would need 8 GB, close to the card's
  12 GB.
- A warm-up circuit is run before the main work so one-time CUDA
  initialisation is not counted in the timings.
- The cumulative distribution used for measurements is computed in
  double precision. A float prefix sum over millions of values loses
  accuracy near the end.

## Next Steps
- Reduce kernel launches with gate fusion (several gates in one kernel)
  or CUDA Graphs, which is the main bottleneck for small circuits.
- Use shared memory to apply several gates on the low qubits in one
  pass, so large registers read GPU memory fewer times.
- Add rotation gates (RX, RY, RZ) and the Quantum Fourier Transform,
  and compare with NVIDIA cuQuantum (cuStateVec).
- Compare against a multi-threaded CPU version for a fairer speed-up.
