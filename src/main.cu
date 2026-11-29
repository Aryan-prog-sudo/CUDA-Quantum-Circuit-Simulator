#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "circuits.h"
#include "cpu_register.h"
#include "gpu_register.cuh"

using namespace std;

constexpr double Pi = 3.14159265358979323846;
constexpr double Tolerance = 1e-3;//Max allowed difference between GPU and CPU amplitudes

struct Options{
    string Circuit = "ghz";
    int Qubits = 0;//0 means use the default for the chosen circuit
    long long Target = 42;
    int Shots = 1000;
    int Layers = 5;
    int CpuMaxQubits = 22;
    bool Verify = true;
    unsigned long long Seed = 2026;
    string OutputDirectory = "results";
};

//==================== Timing and checking ====================

//Runs Function (which launches kernels) and returns the GPU time in ms using CUDA events
template <typename Func>
float TimeGpu(Func Function){
    cudaEvent_t Start, Stop;
    CheckCuda(cudaEventCreate(&Start), "cudaEventCreate");
    CheckCuda(cudaEventCreate(&Stop), "cudaEventCreate");
    cudaEventRecord(Start);
    Function();
    cudaEventRecord(Stop);
    CheckCuda(cudaGetLastError(), "Kernel launch");
    CheckCuda(cudaEventSynchronize(Stop), "cudaEventSynchronize");
    float Elapsed_ms = 0.0f;
    cudaEventElapsedTime(&Elapsed_ms, Start, Stop);
    cudaEventDestroy(Start);
    cudaEventDestroy(Stop);
    return Elapsed_ms;
}

template <typename Func>
double TimeCpu(Func Function){
    auto Start = chrono::steady_clock::now();
    Function();
    return chrono::duration<double, milli>(chrono::steady_clock::now()-Start).count();
}

//Largest difference between any GPU amplitude and the matching CPU amplitude
double MaxError(const GpuRegister& Gpu, const CpuRegister& Cpu){
    vector<float2> GpuState = CopyStateToHost(Gpu);
    double MaxErr = 0.0;
    for(size_t i=0;i<GpuState.size();i++){
        double dx = GpuState[i].x-Cpu.State[i].real();
        double dy = GpuState[i].y-Cpu.State[i].imag();
        MaxErr = max(MaxErr, sqrt((dx*dx)+(dy*dy)));
    }
    return MaxErr;
}

//Runs the same circuit on the CPU and compares every amplitude with the GPU result
template <typename Func>
bool VerifyWithCpu(const Options& options, const GpuRegister& Gpu, Func BuildOnCpu, float Gpu_ms){
    if(!options.Verify) return true;
    if(Gpu.NumQubits>options.CpuMaxQubits){
        printf("CPU check skipped (more than %d qubits)\n", options.CpuMaxQubits);
        return true;
    }
    CpuRegister Cpu = CreateCpuRegister(Gpu.NumQubits);
    double Cpu_ms = TimeCpu([&]{ BuildOnCpu(Cpu); });
    double Error = MaxError(Gpu, Cpu);
    bool Passed = Error<Tolerance;
    printf("CPU time           : %.3f ms\n", Cpu_ms);
    printf("Speed-up           : %.1fx\n", Cpu_ms/Gpu_ms);
    printf("Max |GPU - CPU|    : %.2e -> %s\n", Error, Passed ? "PASS" : "FAIL");
    return Passed;
}

//==================== Output ====================

//Qubit 0 is the rightmost bit, same convention as Qiskit
string ToBitstring(long long Value, int NumQubits){
    string Bits(NumQubits, '0');
    for(int q=0;q<NumQubits;q++){
        if((Value>>q)&1) Bits[NumQubits-1-q] = '1';
    }
    return Bits;
}

void SaveCounts(const vector<long long>& Samples, int NumQubits, const string& FilePath){
    map<long long, int> Counts;
    for(long long s: Samples) Counts[s]++;
    vector<pair<long long, int>> Sorted(Counts.begin(), Counts.end());
    sort(Sorted.begin(), Sorted.end(), [](const pair<long long, int>& a, const pair<long long, int>& b){
        return a.second>b.second;
    });

    ofstream Csv(FilePath);
    Csv<<"basis_state,bitstring,count,frequency\n";
    for(const auto& Entry: Sorted){
        Csv<<Entry.first<<","<<ToBitstring(Entry.first, NumQubits)<<","<<Entry.second<<","<<static_cast<double>(Entry.second)/Samples.size()<<"\n";
    }

    printf("Top measured states (%zu shots):\n", Samples.size());
    size_t Shown = min<size_t>(5, Sorted.size());
    for(size_t i=0;i<Shown;i++){
        printf("  |%s>  %d\n", ToBitstring(Sorted[i].first, NumQubits).c_str(), Sorted[i].second);
    }
    printf("Saved %s\n", FilePath.c_str());
}

//==================== Modes ====================

int RunGhz(const Options& options){
    int n = options.Qubits;
    printf("\n===== GHZ state: %d qubits, %lld amplitudes =====\n", n, 1LL<<n);
    GpuRegister Gpu = CreateGpuRegister(n);
    float Gpu_ms = TimeGpu([&]{ BuildGhz(Gpu); });
    printf("Gates              : %d\n", n);
    printf("GPU time           : %.3f ms\n", Gpu_ms);
    SaveCounts(SampleMeasurements(Gpu, options.Shots, options.Seed), n, options.OutputDirectory+"/ghz_counts.csv");
    printf("Expected           : only |0...0> and |1...1>, about 50%% each\n");
    bool Passed = VerifyWithCpu(options, Gpu, [](CpuRegister& Cpu){ BuildGhz(Cpu); }, Gpu_ms);
    FreeGpuRegister(Gpu);
    return Passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

int RunGrover(const Options& options){
    int n = options.Qubits;
    long long Size = 1LL<<n;
    if(options.Target<0||options.Target>=Size){
        fprintf(stderr, "--target must be between 0 and %lld\n", Size-1);
        return EXIT_FAILURE;
    }
    int Iterations = static_cast<int>(floor(Pi/4.0*sqrt(static_cast<double>(Size))));
    long long Gates = n+(static_cast<long long>(Iterations)*((2*n)+2));
    long long Target = options.Target;

    printf("\n===== Grover search: %d qubits, looking for |%s> among %lld states =====\n", n, ToBitstring(Target, n).c_str(), Size);
    printf("Iterations         : %d\n", Iterations);
    printf("Gates              : %lld\n", Gates);

    GpuRegister Gpu = CreateGpuRegister(n);
    float Gpu_ms = TimeGpu([&]{ BuildGrover(Gpu, Target, Iterations); });
    printf("GPU time           : %.3f ms\n", Gpu_ms);

    vector<float2> HostState = CopyStateToHost(Gpu);
    float2 a = HostState[Target];
    double TargetProbability = (static_cast<double>(a.x)*a.x)+(static_cast<double>(a.y)*a.y);
    printf("P(target)          : %.6f (random guess would be %.6f)\n", TargetProbability, 1.0/Size);

    SaveCounts(SampleMeasurements(Gpu, options.Shots, options.Seed), n, options.OutputDirectory+"/grover_counts.csv");
    bool Passed = VerifyWithCpu(options, Gpu, [&](CpuRegister& Cpu){ BuildGrover(Cpu, Target, Iterations); }, Gpu_ms);
    FreeGpuRegister(Gpu);
    return Passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

//Runs the benchmark circuit for many register sizes in a single execution
int RunBenchmark(const Options& options){
    string FilePath = options.OutputDirectory+"/benchmark.csv";
    ofstream Csv(FilePath);
    Csv<<"qubits,amplitudes,gates,gpu_ms,cpu_ms,speedup,max_error\n";

    printf("\n===== Benchmark: %d layers of H + CNOT chain + Z =====\n", options.Layers);
    printf("%7s %12s %7s %11s %11s %9s %11s\n", "qubits", "amplitudes", "gates", "gpu_ms", "cpu_ms", "speedup", "max_error");

    int StartQubits = (options.Qubits%2==0) ? 10 : 11;
    if(StartQubits>options.Qubits) StartQubits = options.Qubits;
    bool AllPassed = true;

    for(int n=StartQubits;n<=options.Qubits;n+=2){
        long long Amplitudes = 1LL<<n;
        int Gates = options.Layers*(n+(n-1)+((n+1)/2));
        GpuRegister Gpu = CreateGpuRegister(n);
        float Gpu_ms = TimeGpu([&]{ BuildBenchmarkCircuit(Gpu, options.Layers); });
        Csv<<n<<","<<Amplitudes<<","<<Gates<<","<<Gpu_ms<<",";
        printf("%7d %12lld %7d %11.3f ", n, Amplitudes, Gates, Gpu_ms);

        if(options.Verify && n<=options.CpuMaxQubits){
            CpuRegister Cpu = CreateCpuRegister(n);
            double Cpu_ms = TimeCpu([&]{ BuildBenchmarkCircuit(Cpu, options.Layers); });
            double Error = MaxError(Gpu, Cpu);
            if(Error>=Tolerance) AllPassed = false;
            Csv<<Cpu_ms<<","<<Cpu_ms/Gpu_ms<<","<<Error<<"\n";
            printf("%11.3f %8.1fx %11.2e\n", Cpu_ms, Cpu_ms/Gpu_ms, Error);
        }
        else{
            Csv<<"NA,NA,NA\n";
            printf("%11s %9s %11s\n", "skipped", "-", "-");
        }
        FreeGpuRegister(Gpu);
    }
    printf("Saved %s\n", FilePath.c_str());
    printf("%s\n", AllPassed ? "All CPU checks PASS" : "Some CPU checks FAILED");
    return AllPassed ? EXIT_SUCCESS : EXIT_FAILURE;
}

//==================== Command line ====================

void PrintUsage(const char* ProgramName){
    printf("Usage %s [Options]\n", ProgramName);
    printf("--circuit NAME <ghz|grover|bench> : Circuit to simulate (default: ghz)\n");
    printf("--qubits N <int> : Number of qubits, for bench the largest size (default: ghz 20, grover 12, bench 24)\n");
    printf("--target K <int> : Marked state for Grover search (default: 42)\n");
    printf("--shots S <int> : Number of simulated measurements (default: 1000)\n");
    printf("--layers L <int> : Layers in the benchmark circuit (default: 5)\n");
    printf("--cpu-max-qubits N <int> : Skip the CPU check above N qubits (default: 22)\n");
    printf("--no-verify : Do not run the CPU reference\n");
    printf("--seed X <int> : Random seed for measurements (default: 2026)\n");
    printf("--output DIR <path> : Output directory for CSV files (default: results)\n");
    printf("--help : Show this help message\n");
}

bool ParseArguments(int argc, char** argv, Options* options){
    for(int i=1;i<argc;i++){
        string Argument = argv[i];
        if(Argument=="--circuit" && i+1<argc){
            options->Circuit = argv[++i];
        }
        else if(Argument=="--qubits" && i+1<argc){
            options->Qubits = atoi(argv[++i]);
        }
        else if(Argument=="--target" && i+1<argc){
            options->Target = atoll(argv[++i]);
        }
        else if(Argument=="--shots" && i+1<argc){
            options->Shots = atoi(argv[++i]);
        }
        else if(Argument=="--layers" && i+1<argc){
            options->Layers = atoi(argv[++i]);
        }
        else if(Argument=="--cpu-max-qubits" && i+1<argc){
            options->CpuMaxQubits = atoi(argv[++i]);
        }
        else if(Argument=="--seed" && i+1<argc){
            options->Seed = strtoull(argv[++i], nullptr, 10);
        }
        else if(Argument=="--output" && i+1<argc){
            options->OutputDirectory = argv[++i];
        }
        else if(Argument=="--no-verify"){
            options->Verify = false;
        }
        else if(Argument=="--help"){
            PrintUsage(argv[0]);
            return false;
        }
        else{
            fprintf(stderr, "Unknown argument: %s\n", Argument.c_str());
            PrintUsage(argv[0]);
            return false;
        }
    }

    if(options->Circuit!="ghz" && options->Circuit!="grover" && options->Circuit!="bench"){
        fprintf(stderr, "Unknown circuit: %s\n", options->Circuit.c_str());
        return false;
    }
    if(options->Qubits==0){
        if(options->Circuit=="ghz") options->Qubits = 20;
        else if(options->Circuit=="grover") options->Qubits = 12;
        else options->Qubits = 24;
    }
    if(options->Qubits<2||options->Qubits>30){
        fprintf(stderr, "--qubits must be between 2 and 30\n");
        return false;
    }
    if(options->Shots<1||options->Layers<1){
        fprintf(stderr, "--shots and --layers must be positive\n");
        return false;
    }
    return true;
}

int main(int argc, char** argv){
    Options options;
    if(!ParseArguments(argc, argv, &options)){
        return EXIT_FAILURE;
    }
    filesystem::create_directories(options.OutputDirectory);

    cudaDeviceProp DeviceProp;
    CheckCuda(cudaGetDeviceProperties(&DeviceProp, 0), "cudaGetDeviceProperties");
    printf("GPU: %s (compute capability %d.%d, %d SMs, %zu MB)\n", DeviceProp.name, DeviceProp.major, DeviceProp.minor, DeviceProp.multiProcessorCount, DeviceProp.totalGlobalMem/(1024*1024));

    //Warm-up circuit so one-time CUDA setup is not counted in the timings
    GpuRegister WarmUp = CreateGpuRegister(4);
    BuildBenchmarkCircuit(WarmUp, 1);
    CheckCuda(cudaDeviceSynchronize(), "Warm-up");
    FreeGpuRegister(WarmUp);

    if(options.Circuit=="ghz") return RunGhz(options);
    if(options.Circuit=="grover") return RunGrover(options);
    return RunBenchmark(options);
}
