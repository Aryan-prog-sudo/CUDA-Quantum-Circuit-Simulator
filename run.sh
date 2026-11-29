#!/usr/bin/env bash
#Builds the project and runs all three circuits (GHZ, Grover, benchmark) on the GPU.
set -euo pipefail

make
mkdir -p results logs

{
  ./bin/qsim.exe --circuit ghz --qubits 20 --shots 2000 --output results
  ./bin/qsim.exe --circuit grover --qubits 12 --target 42 --shots 2000 --output results
  ./bin/qsim.exe --circuit bench --qubits 24 --layers 5 --cpu-max-qubits 22 --output results
} 2>&1 | tee logs/run_log.txt
